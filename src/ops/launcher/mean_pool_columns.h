#pragma once

// ninfer::ops::detail - private launch prototype for mean_pool_columns. Included by the wrapper
// (host) and defined by the launcher (.cu). Not part of the public api.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Host entry; assumes inputs already validated by the wrapper.
void mean_pool_columns_launch(const Tensor& x, std::int32_t group, Tensor& out,
                              cudaStream_t stream);

} // namespace ninfer::ops::detail
