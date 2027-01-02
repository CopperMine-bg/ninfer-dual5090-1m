#pragma once

// The native operands of an encoder tower's pre-norm block: attention over fused query, key and
// value rows, then an MLP, each with a norm before it and a residual around it.

#include "core/tensor.h"
#include "ninfer/ops/weight_input.h"

namespace ninfer::models {

struct TowerNorm {
    Tensor weight, bias;
};

struct TowerBlock {
    TowerNorm norm1, norm2;
    ops::SingleProjectionWeight qkv;
    Tensor qkv_bias; // the three projections' biases as one bank
    ops::SingleProjectionWeight output, fc1, fc2;
    Tensor output_bias, fc1_bias, fc2_bias;
};

} // namespace ninfer::models
