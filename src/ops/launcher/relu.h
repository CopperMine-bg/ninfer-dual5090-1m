#pragma once

// ninfer::ops::detail - private launch prototype for relu. Included by the wrapper (host) and
// defined by the launcher (.cu). Not part of the public api.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// Host entry; assumes inputs already validated by the wrapper.
void relu_launch(Tensor& x, cudaStream_t stream);

} // namespace ninfer::ops::detail
