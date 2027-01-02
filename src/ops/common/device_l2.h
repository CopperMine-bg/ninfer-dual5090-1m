#pragma once

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>

namespace ninfer::ops::detail {

// Bytes of L2 on the calling thread's current device, for routes that size their blocks to stay in
// it. Cached per device index, because the parts of a model split over several GPUs need not match.
// Returns `fallback` when the device cannot be queried.
inline int current_device_l2_bytes(int fallback) noexcept {
    constexpr int kCachedDevices = 64;
    static std::array<std::atomic<int>, kCachedDevices> cache{};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kCachedDevices) {
        return fallback;
    }
    auto& slot = cache[static_cast<std::size_t>(device)];
    if (const int known = slot.load(std::memory_order_relaxed); known > 0) { return known; }
    int bytes = 0;
    if (cudaDeviceGetAttribute(&bytes, cudaDevAttrL2CacheSize, device) != cudaSuccess ||
        bytes <= 0) {
        return fallback;
    }
    slot.store(bytes, std::memory_order_relaxed);
    return bytes;
}

} // namespace ninfer::ops::detail
