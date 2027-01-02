#pragma once

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/stage_link.h"
#include "core/word_link.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace ninfer {

// Assign host or disk experts after each rank has reserved its model and workspace.
[[nodiscard]] std::vector<double> rank_delivery_shares(const DeviceContext& device,
                                                       std::span<const double> room, double bytes);

// Whether one download of rank 0's input serves the ranks on other cards, `devices` by rank. A
// StageLink stages through the host between two cards, with or without peer access, and copies
// inside the card between two ranks of one, so from two ranks on other cards their links would
// download the same bytes more than once.
[[nodiscard]] inline bool share_expert_input(std::span<const int> devices) {
    return std::ranges::count_if(devices, [&](int device) { return device != devices[0]; }) > 1;
}

// The data path of expert parallelism. Rank 0 runs a MoE layer up to its routing; every rank holds
// a range of the layer's routed experts. For one MoE call rank 0 sends its input (whatever the
// experts read: activations, routes, weights) to every other rank, each other rank computes the
// part of the experts it holds and replies with it, and rank 0 collects the replies to add them to
// its own part.
//
// A call is `send` (rank 0's stream), then per peer `receive`, the peer's work into `part`, and
// `reply` (the peer's stream), then `collect` (rank 0's stream). Two or more ranks on other cards
// read one download of the input, which uses the same per-piece fences as StageLink with a separate
// drain per receiver; any other rank has a link of its own. Replies reach rank 0 on a stream of the
// exchange's own, beside whatever rank 0's stream runs between `send` and `collect`, which makes it
// wait for them; they land in the memory the call before filled, whose readers precede `send` on
// rank 0's stream and so every reply to it. During capture the peers' streams and the exchange's
// join rank 0's capture and rejoin it at `collect`. Calls alternate between two slots; a call
// reuses a slot only after rank 0 has collected the call before it, which is after every peer
// drained that call's input.
//
// In a graph that DecodeGraphDefinition captures, with every rank on its own card, an input or reply
// of up to kWordBytes (kPeerWordBytes between cards that reach each other's memory) goes as words
// that the receiver polls (WordLink), without a fence between the cards: a peer's stream forks from
// rank 0's at the pass's first call and rejoins it at the capture's end, and rank 0's stream reads
// the replies at `collect`. What follows describes the copies, which larger payloads, eager calls,
// other captures and ranks that share a card take.
//
// A call captured into a graph that also waits on the device for a host service (`graph_waits`)
// differs: rank 0's stream receives the replies itself, at `collect`. The driver spreads a graph's
// branches over a few work queues that every stream of the device shares, and the copies the graph
// waits for need one. With a branch for the receipts beside two of weight read-ahead
// (models::WeightReadAhead), Mistral 5 Nano's drafted rounds waited for their experts forever at 8
// to 24 queues and ran at 32 (experts in host memory over two RTX PRO 4000 Blackwell, Linux; the
// default is 8). Received on rank 0's stream, with lanes that rejoin it early, they ran at 4 too.
class ExpertParallelExchange {
public:
    // `input_bytes` and `part_bytes`: the largest input and part of one call. `force_staged` takes
    // every rank for one on another card, so that a test runs the shared download on one card.
    // `graph_waits`: whether a graph that holds the calls also waits on the device for a host
    // service while other branches of the pass may stay open (the divided host and disk experts of
    // Mistral 5 Nano, beside its weight read-ahead, and of Hy4-Flash).
    ExpertParallelExchange(const DeviceContext& context, std::size_t input_bytes,
                           std::size_t part_bytes, bool force_staged = false,
                           bool graph_waits = false);
    ~ExpertParallelExchange();

    ExpertParallelExchange(const ExpertParallelExchange&)            = delete;
    ExpertParallelExchange& operator=(const ExpertParallelExchange&) = delete;

    [[nodiscard]] std::size_t ranks() const noexcept { return peers_.size(); }

    // Rank 0: whether a decode graph records `stream`, whose calls may pass words.
    [[nodiscard]] bool records(cudaStream_t stream) const;

    // Rank 0: queues `bytes` of device memory at `source` to every other rank. Returns the call's
    // slot, which the other halves of the call take.
    std::size_t send(const void* source, std::size_t bytes, cudaStream_t stream);
    // Rank `rank` (> 0): queues the receipt of the call's input; returns where it lands, device
    // memory of that rank.
    void* receive(std::size_t rank, std::size_t bytes, std::size_t slot, cudaStream_t stream);
    // Rank `rank` (> 0): its part buffer (device memory of that rank, `part_bytes`), and the reply
    // of `bytes` of it, whose receipt at rank 0 it queues or leaves to `collect`. Ranks reply in
    // any order.
    [[nodiscard]] void* part(std::size_t rank) const;

    // Rank 0's receive buffer for this peer, also used by the mapped decode transport.
    [[nodiscard]] void* received(std::size_t rank) const { return peers_.at(rank).received.p; }

    void reply(std::size_t rank, std::size_t bytes, std::size_t slot, cudaStream_t stream);
    // Rank 0, after every other rank's reply: `stream`, the one `send` took or one that follows it,
    // waits for the replies. out[r - 1] is rank r's part, device memory of rank 0 that holds it
    // until the next call.
    [[nodiscard]] std::vector<void*> collect(cudaStream_t stream);

    // The largest input or reply that travels as words, through host memory and into the other
    // card's. They double its bytes on the bus and spare it two copies and the fences between the
    // cards: on two RTX A5000 with peer access a call with a 2 KiB input took 6 us against 15 with a
    // reply of 2 KiB, 10 against 35 with 64 KiB, 29 against 49 with 256 KiB and 53 against 61 with
    // 512 KiB. Inputs as large as the replies cost as much as the copies at 512 KiB, and at 64 KiB
    // where the words cross host memory.
    static constexpr std::size_t kWordBytes     = std::size_t(64) << 10;
    static constexpr std::size_t kPeerWordBytes = std::size_t(256) << 10;

    // Device bytes the exchange holds on `rank`.
    [[nodiscard]] std::size_t device_bytes(std::size_t rank) const;

private:
    struct DownSlot {
        void* host         = nullptr; // portable pinned host buffer
        std::size_t pieces = 1;
        std::array<cudaEvent_t, kLinkPipelineDepth> filled{};
    };

    struct Peer {
        int device = 0;
        std::unique_ptr<StageLink> down, up; // down is null where the rank reads down_slots_
        std::array<std::array<cudaEvent_t, kLinkPipelineDepth>, 2> drained{};
        std::array<std::array<unsigned long long, kLinkPipelineDepth>, 2> drained_capture{};
        DeviceBuffer input, part; // on the peer
        DeviceBuffer received;    // on rank 0
        std::unique_ptr<WordLink> up_words;
        cudaEvent_t joined         = nullptr; // the end of its work in a capture
        unsigned long long capture = 0;       // the one that joins it at its end
        bool reply_words           = false;   // the reply went as words
        bool reply_waits        = false;             // for `collect` to receive it
        std::size_t reply_bytes = 0, reply_slot = 0; // of that reply
    };

    // Keeps the rank's stream in rank 0's capture to its end.
    void stay_in_capture(Peer& peer, cudaStream_t stream);
    void release_words() noexcept;
    void release_download() noexcept;
    void release_receipt() noexcept;

    int root_device_         = 0;
    std::size_t input_bytes_ = 0, part_bytes_ = 0;
    bool graph_waits_ = false;
    bool shared_ = false; // two or more ranks read down_slots_
    std::array<DownSlot, 2> down_slots_{};
    std::vector<Peer> peers_; // by rank; rank 0's is empty
    std::size_t next_slot_ = 0;
    std::unique_ptr<WordLink> down_words_; // to every rank on another card
    std::array<bool, 2> slot_words_{};     // whether the slot's call sent its input as words
    cudaEvent_t forked_        = nullptr;  // rank 0's stream before the call's input
    unsigned long long capture_ = 0;       // the last call's, if it takes joins
    // Rank 0's receipt of the replies: its stream and the fence past a call's copies.
    cudaStream_t receipt_    = nullptr;
    cudaEvent_t parts_ready_ = nullptr;
};

} // namespace ninfer
