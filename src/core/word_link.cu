#include "core/word_link.h"

#include "core/device_wait.h"
#include "core/epoch_words.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {

constexpr int kThreads = 256;
// The rows a transfer may have: one in host memory and one in every other card's.
constexpr int kTargets = 8;

struct Targets {
    unsigned long long* rows[kTargets];
    int count;
};

__global__ void word_send_kernel(const std::uint32_t* __restrict__ in, Targets targets,
                                 std::uint32_t* epoch, std::int64_t capacity, int values) {
    const std::uint32_t now = next_words_epoch(*reinterpret_cast<const volatile std::uint32_t*>(epoch));
    const std::int64_t base = static_cast<std::int64_t>(now & 1U) * capacity;
    const int stride        = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < values; i += stride) {
        const unsigned long long word = (static_cast<unsigned long long>(now) << 32U) | in[i];
        for (int t = 0; t < targets.count; ++t) {
            reinterpret_cast<volatile unsigned long long*>(targets.rows[t])[base + i] = word;
        }
    }
    finish_words(epoch, now);
}

__global__ void word_recv_kernel(std::uint32_t* __restrict__ out, const unsigned long long* rows,
                                 std::uint32_t* epoch, std::int64_t capacity, int values) {
    const std::uint32_t now = next_words_epoch(*reinterpret_cast<const volatile std::uint32_t*>(epoch));
    const std::int64_t base = static_cast<std::int64_t>(now & 1U) * capacity;
    const int stride        = static_cast<int>(gridDim.x * blockDim.x);
    const auto begun        = words_clock();
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < values; i += stride) {
        out[i] = await_word(rows + base + i, now, begun);
    }
    finish_words(epoch, now);
}

void check(cudaError_t error, const char* what) {
    if (error == cudaSuccess) { return; }
    throw std::runtime_error(std::string("WordLink ") + what + ": " + cudaGetErrorString(error));
}

// About two words a thread: a poll of host memory is a bus round trip, and the blocks' overlap.
unsigned blocks(int values) { return unsigned(std::clamp(values / (2 * kThreads), 1, 64)); }

DeviceBuffer counter() {
    DeviceBuffer out(2 * sizeof(std::uint32_t));
    CUDA_CHECK(ninfer::fill_and_wait(out.p, 0, out.bytes));
    return out;
}

} // namespace

WordLink::WordLink(const DeviceContext& context, std::size_t from, std::span<const std::size_t> to,
                   std::size_t bytes)
    : device_(context.rank(from).device), from_(from),
      capacity_((bytes + sizeof(std::uint32_t) - 1) / sizeof(std::uint32_t)) {
    if (to.empty() || to.size() >= std::size_t(kTargets) || capacity_ == 0) {
        throw std::invalid_argument("WordLink needs a payload and one to seven receivers");
    }
    const std::size_t rows = 2 * capacity_ * sizeof(unsigned long long);
    cudaFuncAttributes attributes{};
    {
        RankBinding bind(context, from);
        epoch_ = counter();
        // Loaded now, so that no first launch waits for a module while the other card spins.
        check(cudaFuncGetAttributes(&attributes, word_send_kernel), "send kernel");
    }
    try {
        for (const std::size_t rank : to) {
            Receiver& receiver = receivers_.emplace_back();
            receiver.rank      = rank;
            receiver.device    = context.rank(rank).device;
            if (receiver.device == device_) {
                throw std::invalid_argument("WordLink joins two cards");
            }
            RankBinding bind(context, rank);
            receiver.epoch = counter();
            check(cudaFuncGetAttributes(&attributes, word_recv_kernel), "receive kernel");
            if (context.peer_access(from, rank)) {
                receiver.rows = DeviceBuffer(rows);
                CUDA_CHECK(ninfer::fill_and_wait(receiver.rows.p, 0, rows));
                receiver.words = static_cast<const unsigned long long*>(receiver.rows.p);
                continue;
            }
            if (!host_) {
                check(cudaHostAlloc(reinterpret_cast<void**>(&host_), rows,
                                    cudaHostAllocMapped | cudaHostAllocPortable),
                      "host rows");
                std::fill_n(host_, 2 * capacity_, 0ULL);
            }
            receiver.words = host_;
        }
    } catch (...) {
        if (host_) { (void)ninfer::free_host_memory(host_); }
        throw;
    }
}

WordLink::~WordLink() {
    if (host_) { (void)ninfer::free_host_memory(host_); }
}

void WordLink::send(const void* source, std::size_t bytes, cudaStream_t from_stream) {
    if (bytes > this->bytes()) { throw std::invalid_argument("WordLink payload exceeds its row"); }
    const int values = int((bytes + sizeof(std::uint32_t) - 1) / sizeof(std::uint32_t));
    Targets targets{};
    if (host_) { targets.rows[targets.count++] = host_; }
    for (const Receiver& receiver : receivers_) {
        if (receiver.rows.p) {
            targets.rows[targets.count++] = static_cast<unsigned long long*>(receiver.rows.p);
        }
    }
    DeviceBinding bind(device_);
    word_send_kernel<<<blocks(values), kThreads, 0, from_stream>>>(
        static_cast<const std::uint32_t*>(source), targets, static_cast<std::uint32_t*>(epoch_.p),
        std::int64_t(capacity_), values);
    check(cudaGetLastError(), "send");
}

void WordLink::recv(std::size_t rank, void* destination, std::size_t bytes, cudaStream_t to_stream) {
    if (bytes > this->bytes()) { throw std::invalid_argument("WordLink payload exceeds its row"); }
    const auto at = std::ranges::find(receivers_, rank, &Receiver::rank);
    if (at == receivers_.end()) { throw std::out_of_range("WordLink has no such receiver"); }
    const int values = int((bytes + sizeof(std::uint32_t) - 1) / sizeof(std::uint32_t));
    DeviceBinding bind(at->device);
    word_recv_kernel<<<blocks(values), kThreads, 0, to_stream>>>(
        static_cast<std::uint32_t*>(destination), at->words,
        static_cast<std::uint32_t*>(at->epoch.p), std::int64_t(capacity_), values);
    check(cudaGetLastError(), "receive");
}

std::size_t WordLink::device_bytes(std::size_t rank) const noexcept {
    std::size_t bytes = rank == from_ ? epoch_.bytes : 0;
    for (const Receiver& receiver : receivers_) {
        if (receiver.rank == rank) { bytes += receiver.rows.bytes + receiver.epoch.bytes; }
    }
    return bytes;
}

} // namespace ninfer
