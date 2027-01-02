#include "ninfer/ops/relu.h"
#include "ops/op_tester.h"

#include <cstdint>
#include <iostream>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

// Every finite BF16 value, signed zeros and infinities included, at a count that leaves a partial
// block.
int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::vector<std::uint16_t> bits, expected;
    for (std::uint32_t value = 0; value < 0x10000U; ++value) {
        if ((value & 0x7fffU) > 0x7f80U) { continue; }
        bits.push_back(static_cast<std::uint16_t>(value));
        expected.push_back(static_cast<std::uint16_t>(value < 0x8000U ? value : 0U));
    }
    GuardedDeviceBuffer device(bits.size() * sizeof(std::uint16_t));
    device.copy_from_host(bits.data(), device.bytes());
    Tensor x(device.data(), DType::BF16, {static_cast<std::int32_t>(bits.size())});
    ops::relu(x, nullptr);
    cuda_synchronize();
    std::vector<std::uint16_t> out(bits.size());
    device.copy_to_host(out.data(), device.bytes());
    int failures = verify_exact("relu", out, expected);
    failures += device.verify_guards("relu guards");
    std::cout << (failures ? "FAIL" : "OK") << " relu\n";
    return failures ? 1 : 0;
}
