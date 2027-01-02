#pragma once

// Implements: include/ninfer/ops/conv1d.h
// A warp owns one output value: its lanes share the input channels of each column under the kernel,
// sum FP32 products and reduce once. A block's warps are consecutive output channels of one column.

#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kConv1dWarps = 4;

__device__ __forceinline__ float conv1d_load(float value) { return value; }

__device__ __forceinline__ float conv1d_load(__nv_bfloat16 value) { return __bfloat162float(value); }

__device__ __forceinline__ void conv1d_store(float* out, float value) { *out = value; }

__device__ __forceinline__ void conv1d_store(__nv_bfloat16* out, float value) {
    *out = __float2bfloat16_rn(value);
}

template <typename T>
__launch_bounds__(kConv1dWarps * 32) __global__
    void conv1d_kernel(const T* __restrict__ x, const T* __restrict__ weight,
                       const T* __restrict__ bias, T* __restrict__ out, int channels, int columns,
                       int kernel, int out_channels, int stride, int pad, int dilation) {
    const int lane   = static_cast<int>(threadIdx.x & 31U);
    const int column = static_cast<int>(blockIdx.x);
    const int row    = static_cast<int>(blockIdx.y * kConv1dWarps + (threadIdx.x >> 5));
    if (row >= out_channels) { return; }
    const T* const filter = weight + static_cast<std::int64_t>(row) * channels * kernel;
    const std::int64_t first = static_cast<std::int64_t>(column) * stride - pad;
    float sum                = 0.0F;
    for (int k = 0; k < kernel; ++k) {
        const std::int64_t at = first + static_cast<std::int64_t>(k) * dilation;
        if (at < 0 || at >= columns) { continue; }
        const T* const in = x + at * channels;
        for (int c = lane; c < channels; c += 32) {
            sum = __fmaf_rn(conv1d_load(in[c]),
                            conv1d_load(filter[static_cast<std::int64_t>(c) * kernel + k]), sum);
        }
    }
    sum = warp_sum<32>(sum, 0xffffffffU);
    if (lane == 0) {
        if (bias != nullptr) { sum += conv1d_load(bias[row]); }
        conv1d_store(out + static_cast<std::int64_t>(column) * out_channels + row, sum);
    }
}

} // namespace ninfer::ops
