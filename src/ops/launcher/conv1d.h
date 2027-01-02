#pragma once

// ninfer::ops::detail - private launch prototype for conv1d. Included by the wrapper (host) and
// defined by the launcher (.cu). Not part of the public api.

#include "ninfer/ops/conv1d.h"

namespace ninfer::ops::detail {

// Host entry; assumes inputs already validated by the wrapper.
void conv1d_launch(const Tensor& x, const Tensor& weight, const Tensor& bias, Tensor& out,
                   const Conv1dOptions& options, cudaStream_t stream);

} // namespace ninfer::ops::detail
