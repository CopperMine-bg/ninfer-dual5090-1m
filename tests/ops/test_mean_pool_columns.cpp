#include "ninfer/ops/mean_pool_columns.h"
#include "ops/op_tester.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

int run_case(const char* label, std::int32_t rows, std::int32_t columns, std::int32_t group,
             std::uint32_t seed) {
    const auto count   = static_cast<std::size_t>(rows) * columns;
    const auto results = count / static_cast<std::size_t>(group);
    std::vector<float> x(count);
    fill_uniform(x, seed, -8.0F, 8.0F);
    round_to_bf16(x);
    std::vector<double> expected(results);
    for (std::int32_t c = 0; c < columns / group; ++c) {
        for (std::int32_t d = 0; d < rows; ++d) {
            double sum = 0.0;
            for (std::int32_t g = 0; g < group; ++g) {
                sum += x[static_cast<std::size_t>(c * group + g) * rows + d];
            }
            expected[static_cast<std::size_t>(c) * rows + d] = sum / group;
        }
    }
    std::vector<std::uint16_t> bits(count);
    for (std::size_t i = 0; i < count; ++i) { bits[i] = f32_to_bf16(x[i]); }
    GuardedDeviceBuffer device_x(count * 2), device_out(results * 2);
    device_x.copy_from_host(bits.data(), device_x.bytes());
    const Tensor in(device_x.data(), DType::BF16, {rows, columns});
    Tensor out(device_out.data(), DType::BF16, {rows, columns / group});
    ops::mean_pool_columns(in, group, out, nullptr);
    cuda_synchronize();
    // One BF16 rounding of the mean, and the FP32 sum's own error where the terms cancel.
    int failures = verify_pointwise(label, from_device_bf16(device_out.data(), results), expected,
                                    {/*absolute*/ 4.0e-6, /*relative*/ 3.95e-3});
    failures += verify_exact("mean_pool_columns x unchanged",
                             from_device<std::uint16_t>(device_x.data(), count), bits);
    failures += device_x.verify_guards("mean_pool_columns x");
    failures += device_out.verify_guards("mean_pool_columns out");
    return failures;
}

int run_refusals() {
    std::uint32_t storage[4]{};
    const auto refused = [&](std::int32_t rows, std::int32_t columns, std::int32_t group,
                             std::int32_t results) {
        const Tensor in(storage, DType::BF16, {rows, columns});
        Tensor out(storage, DType::BF16, {rows, results});
        try {
            ops::mean_pool_columns(in, group, out, nullptr);
        } catch (const std::invalid_argument&) { return 0; }
        std::cerr << "FAIL: mean_pool_columns accepted " << rows << "x" << columns << " / " << group
                  << '\n';
        return 1;
    };
    return refused(3, 4, 4, 1) + refused(2, 6, 4, 1) + refused(2, 4, 0, 1) + refused(2, 4, 2, 1);
}

} // namespace

int main() {
    int failures = run_refusals();
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return failures == 0 ? 77 : 1;
    }
    failures += run_case("mean_pool_columns [1152,16]/4", 1152, 16, 4, 11U);
    failures += run_case("mean_pool_columns [1152,1024]/4", 1152, 1024, 4, 12U);
    // 1,024 prompt positions, the tower's largest item: past one pass of the grid.
    failures += run_case("mean_pool_columns [1152,16384]/4", 1152, 16384, 4, 13U);
    failures += run_case("mean_pool_columns [1280,1500]/5", 1280, 1500, 5, 14U);
    failures += run_case("mean_pool_columns [2,3]/3", 2, 3, 3, 15U);
    failures += run_case("mean_pool_columns [64,7]/1", 64, 7, 1, 16U);
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
