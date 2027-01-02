// Implements: include/ninfer/ops/conv1d.h
#include "ops/launcher/conv1d.h"

#include "core/device_launch.h" // CUDA_CHECK
#include "ops/common/math.h"
#include "ops/kernel/conv1d.cuh"

namespace ninfer::ops::detail {
namespace {

template <typename T>
void launch(const Tensor& x, const Tensor& weight, const Tensor& bias, Tensor& out,
            const Conv1dOptions& options, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(out.ne[1]),
                    static_cast<unsigned>(div_up(out.ne[0], kConv1dWarps)));
    conv1d_kernel<T><<<grid, kConv1dWarps * 32, 0, stream>>>(
        static_cast<const T*>(x.data), static_cast<const T*>(weight.data),
        static_cast<const T*>(bias.data), static_cast<T*>(out.data), x.ne[0], x.ne[1], weight.ne[0],
        out.ne[0], options.stride, options.pad_left, options.dilation);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void conv1d_launch(const Tensor& x, const Tensor& weight, const Tensor& bias, Tensor& out,
                   const Conv1dOptions& options, cudaStream_t stream) {
    if (x.dtype == DType::BF16) {
        launch<__nv_bfloat16>(x, weight, bias, out, options, stream);
    } else {
        launch<float>(x, weight, bias, out, options, stream);
    }
}

} // namespace ninfer::ops::detail
