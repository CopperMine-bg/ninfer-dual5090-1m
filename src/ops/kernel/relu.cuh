#pragma once

// Implements: include/ninfer/ops/relu.h
// A BF16 value is positive exactly where its bits, read as a signed integer, are.

#include <cstdint>

namespace ninfer::ops {

__global__ void relu_kernel(std::int16_t* x, std::int64_t count) {
    const auto start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const auto stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < count; i += stride) {
        if (x[i] < 0) { x[i] = 0; }
    }
}

} // namespace ninfer::ops
