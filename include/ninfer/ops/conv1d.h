#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstdint>

namespace ninfer::ops {

struct Conv1dOptions {
    std::int32_t stride    = 1;
    std::int32_t pad_left  = 0;
    std::int32_t pad_right = 0;
    std::int32_t dilation  = 1;
};

// The output columns of T input columns under a kernel of K; not positive where none fits.
[[nodiscard]] constexpr std::int64_t conv1d_columns(std::int64_t columns, std::int64_t kernel,
                                                    const Conv1dOptions& options) noexcept {
    const std::int64_t room = columns + options.pad_left + options.pad_right -
                              std::int64_t{options.dilation} * (kernel - 1) - 1;
    return room < 0 ? 0 : room / options.stride + 1;
}

/**
 * Dense one-dimensional convolution over channel-major columns. With x[c,t] = 0 outside [0,T):
 *
 *   ideal[o,t] = bias[o] + sum_{c,k} weight[k,c,o] * x[c, t*stride - pad_left + k*dilation].
 *
 * `x` is contiguous [C,T], `weight` contiguous [K,C,O] (the bytes of a PyTorch Conv1d weight
 * [O,C,K]), `bias` contiguous [O] or an empty Tensor, `out` contiguous [O,conv1d_columns(T,K)]
 * with at least one column. All are BF16 or all FP32, and out overlaps no input. The oracle
 * evaluates `ideal` in FP64 from the represented inputs. The output is promoted and compared
 * directly with that result; products accumulate in FP32, and output storage rounding belongs to
 * the Op's numerical criterion, not the oracle. The Op uses no workspace or persistent state.
 */
void conv1d(const Tensor& x, const Tensor& weight, const Tensor& bias, Tensor& out,
            const Conv1dOptions& options, cudaStream_t stream);

} // namespace ninfer::ops
