#pragma once

// Implements: include/ninfer/ops/mean_pool_columns.h
// One thread owns two features of an output column: an FP32 sum over the group's columns, scaled
// and rounded once.

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

__global__ void mean_pool_columns_kernel(const __nv_bfloat162* __restrict__ x,
                                         __nv_bfloat162* __restrict__ out, std::int64_t pairs,
                                         int column_pairs, int group, float scale) {
    const auto start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const auto stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < pairs; i += stride) {
        const std::int64_t column = i / column_pairs;
        const std::int64_t row    = i - column * column_pairs;
        const __nv_bfloat162* in  = x + column * group * column_pairs + row;
        float low = 0.0F, high = 0.0F;
        for (int g = 0; g < group; ++g) {
            const __nv_bfloat162 value = in[static_cast<std::int64_t>(g) * column_pairs];
            low += __low2float(value);
            high += __high2float(value);
        }
        out[i] = __floats2bfloat162_rn(low * scale, high * scale);
    }
}

} // namespace ninfer::ops
