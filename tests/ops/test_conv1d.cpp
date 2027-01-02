#include "ninfer/ops/conv1d.h"
#include "ops/op_tester.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

struct Case {
    const char* label;
    DType dtype;
    std::int32_t channels, columns, kernel, out_channels;
    ops::Conv1dOptions options;
    bool biased = true;
};

int run_case(const Case& c, std::uint32_t seed) {
    const bool bf16  = c.dtype == DType::BF16;
    const auto width = bf16 ? sizeof(std::uint16_t) : sizeof(float);
    const auto count = [](std::int64_t a, std::int64_t b) { return static_cast<std::size_t>(a * b); };
    const auto columns =
        static_cast<std::int32_t>(ops::conv1d_columns(c.columns, c.kernel, c.options));
    std::vector<float> x(count(c.channels, c.columns)),
        weight(count(c.kernel * std::int64_t{c.channels}, c.out_channels)),
        bias(static_cast<std::size_t>(c.out_channels));
    fill_uniform(x, seed, -2.0F, 2.0F);
    fill_uniform(weight, seed + 1, -0.5F, 0.5F);
    fill_uniform(bias, seed + 2, -1.0F, 1.0F);
    if (bf16) {
        round_to_bf16(x);
        round_to_bf16(weight);
        round_to_bf16(bias);
    }
    std::vector<double> expected(count(c.out_channels, columns));
    for (std::int32_t t = 0; t < columns; ++t) {
        for (std::int32_t o = 0; o < c.out_channels; ++o) {
            double sum = c.biased ? bias[static_cast<std::size_t>(o)] : 0.0;
            for (std::int32_t k = 0; k < c.kernel; ++k) {
                const std::int64_t at = std::int64_t{t} * c.options.stride - c.options.pad_left +
                                        std::int64_t{k} * c.options.dilation;
                if (at < 0 || at >= c.columns) { continue; }
                for (std::int32_t i = 0; i < c.channels; ++i) {
                    sum += static_cast<double>(x[static_cast<std::size_t>(at * c.channels + i)]) *
                           weight[(static_cast<std::size_t>(o) * static_cast<std::size_t>(c.channels) +
                                   static_cast<std::size_t>(i)) *
                                      static_cast<std::size_t>(c.kernel) +
                                  static_cast<std::size_t>(k)];
                }
            }
            expected[static_cast<std::size_t>(t) * static_cast<std::size_t>(c.out_channels) +
                     static_cast<std::size_t>(o)] = sum;
        }
    }
    const auto upload = [&](const std::vector<float>& values) {
        if (!bf16) { return to_device(values); }
        std::vector<std::uint16_t> bits(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
        return to_device(bits);
    };
    DeviceBuffer d_x = upload(x), d_weight = upload(weight), d_bias = upload(bias);
    GuardedDeviceBuffer d_out(expected.size() * width);
    d_out.fill(0x7f);
    const Tensor in(d_x.p, c.dtype, {c.channels, c.columns});
    const Tensor filter(d_weight.p, c.dtype, {c.kernel, c.channels, c.out_channels});
    const Tensor shift = c.biased ? Tensor(d_bias.p, c.dtype, {c.out_channels}) : Tensor{};
    Tensor out(d_out.data(), c.dtype, {c.out_channels, columns});
    ops::conv1d(in, filter, shift, out, c.options, nullptr);
    cuda_synchronize();
    std::vector<double> got;
    if (bf16) {
        got = from_device_bf16(d_out.data(), expected.size());
    } else {
        std::vector<float> values(expected.size());
        d_out.copy_to_host(values.data(), d_out.bytes());
        got.assign(values.begin(), values.end());
    }
    // FP32 sums of thousands of products of order one, then one storage rounding.
    int failures = verify_reduction(
        c.label, got, expected,
        bf16 ? ReductionCriterion{.relative_l2                     = 2.5e-3,
                                  .gross_absolute                  = 1e-3,
                                  .gross_relative_to_max_reference = kBf16GrossRelativeFloor}
             : ReductionCriterion{.relative_l2                     = 1e-6,
                                  .gross_absolute                  = 1e-4,
                                  .gross_relative_to_max_reference = 1e-5});
    failures += d_out.verify_guards((std::string(c.label) + " guards").c_str());
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    // Whisper's two convolutions over a whole window and over a short sound, then the general form.
    const Case cases[] = {
        {"conv1d mel [80,3000] -> 1024", DType::BF16, 80, 3000, 3, 1024, {1, 1, 1, 1}},
        {"conv1d stride 2 [1024,3000] -> 1024", DType::BF16, 1024, 3000, 3, 1024, {2, 1, 1, 1}},
        {"conv1d stride 2 [1024,11] -> 1024", DType::BF16, 1024, 11, 3, 1024, {2, 1, 1, 1}},
        {"conv1d one column [80,1] -> 6", DType::BF16, 80, 1, 3, 6, {1, 1, 1, 1}},
        {"conv1d causal dilated [33,40] -> 7", DType::BF16, 33, 40, 5, 7, {1, 12, 0, 3}, false},
        {"conv1d FP32 [256,257] -> 512", DType::FP32, 256, 257, 7, 512, {1, 6, 0, 1}},
        {"conv1d FP32 pointwise [80,77] -> 80", DType::FP32, 80, 77, 1, 80, {1, 0, 0, 1}, false},
    };
    int failures       = 0;
    std::uint32_t seed = 551;
    for (const Case& c : cases) { failures += run_case(c, seed += 7); }

    DeviceBuffer bytes = to_device(std::vector<std::uint16_t>(64));
    const Tensor x(bytes.p, DType::BF16, {4, 2});
    const Tensor weight(bytes.p, DType::BF16, {3, 4, 2});
    Tensor out(bytes.p, DType::BF16, {2, 1});
    try {
        ops::conv1d(x, weight, {}, out, {}, nullptr);
        std::cerr << "conv1d accepted a kernel wider than its input\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    std::cout << (failures ? "FAIL" : "OK") << " conv1d\n";
    return failures ? 1 : 0;
}
