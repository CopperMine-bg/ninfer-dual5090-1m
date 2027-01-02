#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Applies max(x, 0) elementwise in place. `x` is contiguous BF16 of any rank. The transform is
 * exact: a positive value keeps its bits and every other one, the negative zero among them,
 * becomes +0. The Op mutates only x and uses no workspace or persistent state.
 */
void relu(Tensor& x, cudaStream_t stream);

} // namespace ninfer::ops
