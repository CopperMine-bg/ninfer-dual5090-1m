#include "core/decode_graph.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_parallel.h"
#include "core/gpu_socket.h"
#include "core/tensor_parallel.h"
#include "core/tensor_split.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ninfer {

std::vector<double> rank_delivery_shares(const DeviceContext& device, std::span<const double> room,
                                         double bytes) {
    return delivery_shares(room, bytes, [&](DeliveryBandwidth kind) {
        return kind == DeliveryBandwidth::Bus ? rank_host_copy_bandwidth(device)
                                               : rank_copy_bandwidth(device);
    });
}

namespace {

void create_fence(cudaEvent_t& event) {
    const auto error = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("expert exchange fence: ") +
                                 cudaGetErrorString(error));
    }
}

unsigned long long stream_capture_id(cudaStream_t stream) {
    unsigned long long id          = 0;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, &id));
    return status == cudaStreamCaptureStatusActive ? id : 0;
}

void destroy_ev(cudaEvent_t& ev) noexcept {
    if (ev != nullptr) {
        (void)cudaEventDestroy(ev);
        ev = nullptr;
    }
}

} // namespace

ExpertParallelExchange::ExpertParallelExchange(const DeviceContext& context,
                                               std::size_t input_bytes, std::size_t part_bytes,
                                               bool force_staged, bool graph_waits)
    : root_device_(context.size() > 0 ? context.rank(0).device : 0), input_bytes_(input_bytes),
      part_bytes_(part_bytes), graph_waits_(graph_waits) {
    if (context.size() < 2) {
        throw std::invalid_argument("expert parallelism needs at least two ranks");
    }
    if (input_bytes == 0 || part_bytes == 0) {
        throw std::invalid_argument(
            "an expert-parallel exchange carries a positive input and part");
    }
    std::vector<int> devices(context.size());
    for (std::size_t r = 0; r < devices.size(); ++r) { devices[r] = context.rank(r).device; }
    shared_ = force_staged ? devices.size() > 2 : share_expert_input(devices);
    // Rank 0 writes every input and reads every part, so the staging buffers sit beside it.
    const GpuSocketScope beside_root(root_device_);
    peers_.resize(context.size());
    for (std::size_t r = 1; r < context.size(); ++r) {
        Peer& peer  = peers_[r];
        peer.device = devices[r];
        if (!shared_ || (devices[r] == root_device_ && !force_staged)) {
            peer.down = std::make_unique<StageLink>(context, 0, r,
                                                    StageLinkOptions{.slot_bytes   = input_bytes,
                                                                     .slots        = 2,
                                                                     .force_staged = force_staged});
        }
        peer.up = std::make_unique<StageLink>(
            context, r, 0,
            StageLinkOptions{.slot_bytes = part_bytes, .slots = 2, .force_staged = force_staged});
        {
            RankBinding bind(context, r);
            peer.input = DeviceBuffer(input_bytes);
            peer.part  = DeviceBuffer(part_bytes);
        }
        RankBinding bind(context, 0);
        peer.received = DeviceBuffer(part_bytes);
    }
    try {
        DeviceBinding root(root_device_);
        CUDA_CHECK(cudaStreamCreateWithFlags(&receipt_, cudaStreamNonBlocking));
        create_fence(parts_ready_);
        // A rank that polls could hold the work queue that another rank of its card needs.
        auto cards = devices;
        std::ranges::sort(cards);
        if (std::ranges::adjacent_find(cards) == cards.end()) {
            std::vector<std::size_t> others(devices.size() - 1);
            std::iota(others.begin(), others.end(), std::size_t(1));
            const auto words = [&](std::size_t from, std::span<const std::size_t> to,
                                   std::size_t bytes) {
                const bool direct =
                    std::ranges::all_of(to, [&](auto r) { return context.peer_access(from, r); });
                return std::make_unique<WordLink>(
                    context, from, to, std::min(bytes, direct ? kPeerWordBytes : kWordBytes));
            };
            create_fence(forked_);
            down_words_ = words(0, others, input_bytes);
            for (const std::size_t r : others) {
                const std::array<std::size_t, 1> first{0};
                peers_[r].up_words = words(r, first, part_bytes);
                DeviceBinding bind(devices[r]);
                create_fence(peers_[r].joined);
            }
        }
        if (!shared_) { return; }
        for (DownSlot& slot : down_slots_) {
            const auto error = cudaHostAlloc(&slot.host, input_bytes, cudaHostAllocPortable);
            if (error != cudaSuccess) {
                throw std::runtime_error(std::string("expert exchange slot: ") +
                                         cudaGetErrorString(error));
            }
            for (auto& event : slot.filled) { create_fence(event); }
        }
        for (std::size_t r = 1; r < peers_.size(); ++r) {
            if (peers_[r].down) { continue; }
            DeviceBinding bind(peers_[r].device);
            for (auto& slot : peers_[r].drained) {
                for (auto& event : slot) { create_fence(event); }
            }
        }
    } catch (...) {
        release_words();
        release_download();
        release_receipt();
        throw;
    }
}

ExpertParallelExchange::~ExpertParallelExchange() {
    release_words();
    if (shared_) { release_download(); }
    release_receipt();
}

void ExpertParallelExchange::release_words() noexcept {
    for (Peer& peer : peers_) {
        peer.up_words.reset();
        if (!peer.joined) { continue; }
        DeviceBinding bind(peer.device);
        destroy_ev(peer.joined);
    }
    down_words_.reset();
    DeviceBinding bind(root_device_);
    destroy_ev(forked_);
}

void ExpertParallelExchange::stay_in_capture(Peer& peer, cudaStream_t stream) {
    if (peer.capture == capture_) { return; }
    peer.capture = capture_;
    join_at_capture_end([this, &peer, stream](cudaStream_t root) {
        {
            DeviceBinding bind(peer.device);
            CUDA_CHECK(cudaEventRecord(peer.joined, stream));
        }
        DeviceBinding bind(root_device_);
        CUDA_CHECK(cudaStreamWaitEvent(root, peer.joined, 0));
        peer.capture = 0;
    });
}

void ExpertParallelExchange::release_receipt() noexcept {
    DeviceBinding bind(root_device_);
    destroy_ev(parts_ready_);
    if (receipt_ != nullptr) {
        (void)cudaStreamDestroy(receipt_);
        receipt_ = nullptr;
    }
}

void ExpertParallelExchange::release_download() noexcept {
    for (std::size_t r = 1; r < peers_.size(); ++r) {
        DeviceBinding bind(peers_[r].device);
        for (std::size_t s = 0; s < 2; ++s) {
            for (cudaEvent_t& ev : peers_[r].drained[s]) { destroy_ev(ev); }
        }
    }
    for (DownSlot& slot : down_slots_) {
        {
            DeviceBinding bind(root_device_);
            for (cudaEvent_t& ev : slot.filled) { destroy_ev(ev); }
        }
        if (slot.host != nullptr) {
            (void)ninfer::free_host_memory(slot.host);
            slot.host = nullptr;
        }
    }
}

bool ExpertParallelExchange::records(cudaStream_t stream) const {
    return capture_takes_joins() && stream_capture_id(stream) != 0;
}

std::size_t ExpertParallelExchange::send(const void* source, std::size_t bytes,
                                         cudaStream_t stream) {
    if (bytes > input_bytes_) {
        throw std::invalid_argument("expert-parallel input exceeds its slot");
    }
    const std::size_t slot = next_slot_;
    next_slot_             = (next_slot_ + 1) % 2;
    {
        DeviceBinding bind(root_device_);
        capture_ = capture_takes_joins() ? stream_capture_id(stream) : 0;
    }
    slot_words_[slot] = down_words_ && capture_ != 0 && bytes <= down_words_->bytes();
    if (slot_words_[slot]) {
        DeviceBinding bind(root_device_);
        CUDA_CHECK(cudaEventRecord(forked_, stream));
        down_words_->send(source, bytes, stream);
        return slot;
    }
    for (std::size_t r = 1; r < peers_.size(); ++r) {
        if (peers_[r].down) { peers_[r].down->send(source, bytes, slot, stream); }
    }
    if (!shared_) { return slot; }
    DownSlot& target = down_slots_[slot];
    DeviceBinding bind(root_device_);
    const unsigned long long capture = stream_capture_id(stream);
    for (std::size_t r = 1; r < peers_.size(); ++r) {
        if (peers_[r].down) { continue; }
        for (std::size_t piece = 0; piece < target.pieces; ++piece) {
            if (peers_[r].drained_capture[slot][piece] != capture) { continue; }
            CUDA_CHECK(cudaStreamWaitEvent(stream, peers_[r].drained[slot][piece], 0));
        }
    }
    const std::size_t pieces      = bytes < kLinkMinimumPipelinedBytes ? 1 : kLinkPipelineDepth;
    target.pieces                 = pieces;
    const std::size_t piece_bytes = (bytes + pieces - 1) / pieces;
    for (std::size_t piece = 0; piece < pieces; ++piece) {
        const std::size_t offset = std::min(piece * piece_bytes, bytes);
        const std::size_t length = std::min(piece_bytes, bytes - offset);
        if (length != 0) {
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(target.host) + offset,
                                       static_cast<const std::byte*>(source) + offset, length,
                                       cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaEventRecord(target.filled[piece], stream));
    }
    return slot;
}

void* ExpertParallelExchange::receive(std::size_t rank, std::size_t bytes, std::size_t slot,
                                      cudaStream_t stream) {
    if (rank == 0 || bytes > input_bytes_) {
        throw std::invalid_argument("invalid expert-parallel receiver or input size");
    }
    Peer& peer = peers_.at(rank);
    if (slot_words_.at(slot)) {
        DeviceBinding bind(peer.device);
        if (stream_capture_id(stream) != capture_) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, forked_, 0));
        }
        stay_in_capture(peer, stream);
        down_words_->recv(rank, peer.input.p, bytes, stream);
        return peer.input.p;
    }
    if (peer.down) {
        peer.down->recv(peer.input.p, bytes, slot, stream);
        return peer.input.p;
    }
    const DownSlot& source        = down_slots_.at(slot);
    const std::size_t pieces      = source.pieces;
    const std::size_t piece_bytes = (bytes + pieces - 1) / pieces;
    DeviceBinding bind(peer.device);
    for (std::size_t piece = 0; piece < pieces; ++piece) {
        const std::size_t offset = std::min(piece * piece_bytes, bytes);
        const std::size_t length = std::min(piece_bytes, bytes - offset);
        CUDA_CHECK(cudaStreamWaitEvent(stream, source.filled[piece], 0));
        const unsigned long long capture = stream_capture_id(stream);
        if (length != 0) {
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(peer.input.p) + offset,
                                       static_cast<const std::byte*>(source.host) + offset, length,
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaEventRecord(peer.drained[slot][piece], stream));
        peer.drained_capture[slot][piece] = capture;
    }
    return peer.input.p;
}

void* ExpertParallelExchange::part(std::size_t rank) const { return peers_.at(rank).part.p; }

void ExpertParallelExchange::reply(std::size_t rank, std::size_t bytes, std::size_t slot,
                                   cudaStream_t stream) {
    if (bytes > part_bytes_) {
        throw std::invalid_argument("expert-parallel part exceeds its slot");
    }
    Peer& peer       = peers_.at(rank);
    peer.reply_words = peer.up_words && capture_ != 0 && bytes <= peer.up_words->bytes();
    if (peer.reply_words) {
        stay_in_capture(peer, stream);
        peer.up_words->send(peer.part.p, bytes, stream);
        peer.reply_bytes = bytes;
        return;
    }
    peer.up->send(peer.part.p, bytes, slot, stream);
    if (graph_waits_) {
        DeviceBinding bind(peer.device);
        peer.reply_waits = stream_capture_id(stream) != 0;
    }
    if (peer.reply_waits) {
        peer.reply_bytes = bytes;
        peer.reply_slot  = slot;
    } else {
        peer.up->recv(peer.received.p, bytes, slot, receipt_);
    }
}

std::vector<void*> ExpertParallelExchange::collect(cudaStream_t stream) {
    DeviceBinding bind(root_device_);
    bool receipts = false;
    for (std::size_t r = 1; r < peers_.size(); ++r) {
        const Peer& peer = peers_[r];
        if (peer.reply_words) {
            peer.up_words->recv(0, peer.received.p, peer.reply_bytes, stream);
        } else if (peer.reply_waits) {
            peer.up->recv(peer.received.p, peer.reply_bytes, peer.reply_slot, stream);
        } else {
            receipts = true;
        }
    }
    if (receipts) {
        CUDA_CHECK(cudaEventRecord(parts_ready_, receipt_));
        CUDA_CHECK(cudaStreamWaitEvent(stream, parts_ready_, 0));
    }
    std::vector<void*> out;
    out.reserve(peers_.size() - 1);
    for (std::size_t r = 1; r < peers_.size(); ++r) { out.push_back(peers_[r].received.p); }
    return out;
}

std::size_t ExpertParallelExchange::device_bytes(std::size_t rank) const {
    std::size_t words = down_words_ ? down_words_->device_bytes(rank) : 0;
    for (const Peer& peer : peers_) {
        if (peer.up_words) { words += peer.up_words->device_bytes(rank); }
    }
    if (rank == 0) { return (peers_.size() - 1) * part_bytes_ + words; }
    return input_bytes_ + part_bytes_ + words;
}

} // namespace ninfer
