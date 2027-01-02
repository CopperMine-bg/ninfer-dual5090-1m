#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstdint>

namespace ninfer::ops {

/**
 * Averages each `group` consecutive columns:
 *
 *   ideal[d,c] = (1/group) * sum_{g=0..group-1} x[d, c*group + g].
 *
 * `x` is contiguous BF16 [D,T] with D even and T divisible by the positive `group`; `out` is
 * contiguous BF16 [D,T/group] and does not overlap x. Both are aligned to four bytes. The oracle
 * evaluates `ideal` in FP64 from the represented inputs. The BF16 output is promoted and compared
 * directly with that result; output storage rounding belongs to the Op's numerical criterion, not
 * the oracle. The Op leaves x unchanged and uses no workspace or other persistent state.
 */
void mean_pool_columns(const Tensor& x, std::int32_t group, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
