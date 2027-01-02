// ninfer::ops - conv1d wrapper: implements the public api, validates parameters, and dispatches to
// the launcher. Host-compiled; never includes the kernel header.
#include "ninfer/ops/conv1d.h"

#include "ops/launcher/conv1d.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {

void conv1d(const Tensor& x, const Tensor& weight, const Tensor& bias, Tensor& out,
            const Conv1dOptions& options, cudaStream_t stream) {
    const bool biased = bias.data != nullptr;
    if ((x.dtype != DType::BF16 && x.dtype != DType::FP32) || weight.dtype != x.dtype ||
        out.dtype != x.dtype || (biased && bias.dtype != x.dtype)) {
        throw std::invalid_argument("conv1d: the tensors must all be BF16 or all FP32");
    }
    if (options.stride <= 0 || options.dilation <= 0 || options.pad_left < 0 ||
        options.pad_right < 0) {
        throw std::invalid_argument("conv1d: invalid stride, dilation or padding");
    }
    if (x.ne[0] <= 0 || x.ne[1] <= 0 || x.ne[2] != 1 || x.ne[3] != 1 || weight.ne[0] <= 0 ||
        weight.ne[1] != x.ne[0] || weight.ne[2] <= 0 || weight.ne[3] != 1) {
        throw std::invalid_argument("conv1d: x must be [C,T] and weight [K,C,O]");
    }
    if (biased && bias.numel() != weight.ne[2]) {
        throw std::invalid_argument("conv1d: bias must be [O]");
    }
    const std::int64_t columns = conv1d_columns(x.ne[1], weight.ne[0], options);
    if (columns <= 0 || out.ne[0] != weight.ne[2] || out.ne[1] != columns || out.ne[2] != 1 ||
        out.ne[3] != 1) {
        throw std::invalid_argument("conv1d: out must be [O,T'] with the convolution's columns");
    }
    if (!x.is_contiguous() || !weight.is_contiguous() || !out.is_contiguous() ||
        (biased && !bias.is_contiguous())) {
        throw std::invalid_argument("conv1d: the tensors must be contiguous");
    }
    if (x.data == nullptr || weight.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("conv1d: data must be non-null");
    }
    detail::conv1d_launch(x, weight, bias, out, options, stream);
}

} // namespace ninfer::ops
