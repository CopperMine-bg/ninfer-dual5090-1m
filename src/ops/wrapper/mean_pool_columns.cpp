// ninfer::ops - mean_pool_columns wrapper: implements the public api, validates parameters, and
// dispatches to the launcher. Host-compiled; never includes the kernel header.
#include "ninfer/ops/mean_pool_columns.h"

#include "ops/launcher/mean_pool_columns.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {

void mean_pool_columns(const Tensor& x, std::int32_t group, Tensor& out, cudaStream_t stream) {
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("mean_pool_columns: x and out must be BF16");
    }
    if (group <= 0 || x.ne[0] <= 0 || x.ne[0] % 2 != 0 || x.ne[1] <= 0 || x.ne[1] % group != 0 ||
        x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument(
            "mean_pool_columns: x must be [D,T] with D even and T divisible by the group");
    }
    if (out.ne[0] != x.ne[0] || out.ne[1] != x.ne[1] / group || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("mean_pool_columns: out must be [D,T/group]");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("mean_pool_columns: x and out must be contiguous");
    }
    const auto misaligned = [](const Tensor& tensor) {
        return tensor.data == nullptr || reinterpret_cast<std::uintptr_t>(tensor.data) % 4 != 0;
    };
    if (misaligned(x) || misaligned(out)) {
        throw std::invalid_argument("mean_pool_columns: data must be non-null and 4-byte aligned");
    }
    detail::mean_pool_columns_launch(x, group, out, stream);
}

} // namespace ninfer::ops
