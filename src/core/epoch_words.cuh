#pragma once

// Words that carry the epoch of the exchange that wrote them, which one device stores and another
// polls (core/tensor_parallel.cu, core/word_link.cu).

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace ninfer {

// A wait that outlasts this traps the context: the other device has failed.
inline constexpr unsigned long long kWordsTimeoutNs = 300'000'000'000ULL;

__device__ __forceinline__ unsigned long long words_clock() {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

// The value of a word once it carries `epoch`.
__device__ __forceinline__ std::uint32_t await_word(const unsigned long long* word,
                                                    std::uint32_t epoch,
                                                    unsigned long long begun) {
    unsigned long long seen = *reinterpret_cast<const volatile unsigned long long*>(word);
    for (std::uint32_t spins = 0; static_cast<std::uint32_t>(seen >> 32U) != epoch;) {
        if ((++spins & 1023U) == 0 && words_clock() - begun > kWordsTimeoutNs) {
            printf("ninfer: an exchange between devices waited %llu s for epoch %u\n",
                   kWordsTimeoutNs / 1'000'000'000ULL, epoch);
            __trap();
        }
        seen = *reinterpret_cast<const volatile unsigned long long*>(word);
    }
    return static_cast<std::uint32_t>(seen);
}

// The epoch of the exchange after one of `epoch`. Rows start zeroed, as if every word carried
// epoch 0, so after 2^32 - 1 exchanges the count goes on at 2: a word nobody stored never matches,
// and the parity, the row's slot, still alternates.
__device__ __forceinline__ std::uint32_t next_words_epoch(std::uint32_t epoch) {
    return epoch == 0xFFFFFFFFU ? 2U : epoch + 1U;
}

// The end of every thread of a kernel that read epoch[0] at its start: the last block to get here
// counts the exchange (epoch[1] counts the blocks).
__device__ __forceinline__ void finish_words(std::uint32_t* epoch, std::uint32_t now) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(epoch + 1, 1U) + 1U == gridDim.x) {
            epoch[1] = 0;
            epoch[0] = now;
        }
    }
}

} // namespace ninfer
