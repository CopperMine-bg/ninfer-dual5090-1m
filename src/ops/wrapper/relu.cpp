// ninfer::ops - relu wrapper: implements the public api, validates parameters, and dispatches to
// the launcher. Host-compiled; never includes the kernel header.
#include "ninfer/ops/relu.h"

#include "ops/launcher/relu.h"

#include <stdexcept>

namespace ninfer::ops {

void relu(Tensor& x, cudaStream_t stream) {
    if (x.dtype != DType::BF16) { throw std::invalid_argument("relu: x must be BF16"); }
    if (x.numel() <= 0 || !x.is_contiguous() || x.data == nullptr) {
        throw std::invalid_argument("relu: x must be contiguous, non-empty and non-null");
    }
    detail::relu_launch(x, stream);
}

} // namespace ninfer::ops
