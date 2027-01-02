#pragma once

#include "core/device.h"
#include "core/device_buffer.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer {

// One-way transfer of a small payload from a rank to ranks on other cards, without a fence between
// the cards: each 4 bytes travel in one 8-byte store beside the transfer's epoch, into the
// receiver's memory where the sender reaches it, else into mapped host memory, and the receiver
// polls the words themselves. A StageLink's copies and cross-card fences cost 20 to 30 us however
// few the bytes; this costs a few.
//
// Every `send` has one `recv` on each receiver, in the order of the sends. The two ends count them
// in their own device memory, so a captured graph replays without new arguments. Transfers
// alternate between two rows: a transfer may be sent once every receiver has read the one two
// before it, which the caller's order guarantees. Both ends of a transfer belong into one graph, or
// both run eagerly: a receiver without its sender waits for the other card.
class WordLink {
public:
    // `bytes`: the largest payload.
    WordLink(const DeviceContext& context, std::size_t from, std::span<const std::size_t> to,
             std::size_t bytes);
    ~WordLink();

    WordLink(const WordLink&)            = delete;
    WordLink& operator=(const WordLink&) = delete;

    [[nodiscard]] std::size_t bytes() const noexcept { return capacity_ * sizeof(std::uint32_t); }

    // `source` and `destination` are aligned to 4 bytes; a payload that ends inside a word takes the
    // rest of the word along.
    void send(const void* source, std::size_t bytes, cudaStream_t from_stream);
    void recv(std::size_t rank, void* destination, std::size_t bytes, cudaStream_t to_stream);

    // Device bytes the link holds on `rank`.
    [[nodiscard]] std::size_t device_bytes(std::size_t rank) const noexcept;

private:
    struct Receiver {
        std::size_t rank = 0;
        int device       = 0;
        DeviceBuffer rows;  // in its memory, where the sender reaches it
        DeviceBuffer epoch; // its count of transfers
        const unsigned long long* words = nullptr;
    };

    int device_           = 0; // the sender's
    std::size_t from_     = 0;
    std::size_t capacity_ = 0; // words of a row
    std::vector<Receiver> receivers_;
    DeviceBuffer epoch_;                // the sender's count
    unsigned long long* host_ = nullptr; // the rows of the receivers out of reach
};

} // namespace ninfer
