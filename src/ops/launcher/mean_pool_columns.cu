// Implements: include/ninfer/ops/mean_pool_columns.h
#include "ops/launcher/mean_pool_columns.h"

#include "core/device_launch.h" // CUDA_CHECK
#include "ops/common/math.h"
#include "ops/kernel/mean_pool_columns.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {

void mean_pool_columns_launch(const Tensor& x, std::int32_t group, Tensor& out,
                              cudaStream_t stream) {
    constexpr int kBlock     = 256;
    constexpr int kMaxGrid   = 4096;
    const std::int64_t pairs = out.numel() / 2;
    const auto grid          = static_cast<int>(
        std::min<std::int64_t>(kMaxGrid, div_up(pairs, static_cast<std::int64_t>(kBlock))));
    mean_pool_columns_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat162*>(x.data), static_cast<__nv_bfloat162*>(out.data), pairs,
        x.ne[0] / 2, group, 1.0F / static_cast<float>(group));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
