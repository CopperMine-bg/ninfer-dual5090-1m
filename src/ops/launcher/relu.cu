// Implements: include/ninfer/ops/relu.h
#include "ops/launcher/relu.h"

#include "core/device_launch.h" // CUDA_CHECK
#include "ops/common/math.h"
#include "ops/kernel/relu.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {

void relu_launch(Tensor& x, cudaStream_t stream) {
    constexpr int kBlock     = 256;
    constexpr int kMaxGrid   = 4096;
    const std::int64_t count = x.numel();
    const auto grid          = static_cast<int>(
        std::min<std::int64_t>(kMaxGrid, div_up(count, static_cast<std::int64_t>(kBlock))));
    relu_kernel<<<grid, kBlock, 0, stream>>>(static_cast<std::int16_t*>(x.data), count);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
