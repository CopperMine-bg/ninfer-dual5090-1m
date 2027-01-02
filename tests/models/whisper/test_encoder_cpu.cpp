// The CPU audio tower against a naive FP64 transcription of Whisper's encoder over the same small
// random weights: whole windows, windows that end inside an attention block, and one that holds a
// single prompt position.

#include "models/whisper/encoder_cpu.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numbers>
#include <random>
#include <string>
#include <vector>

namespace {

using ninfer::models::whisper::Config;
using ninfer::models::whisper::CpuWeights;
using Values = std::vector<double>; // row-major

CpuWeights tower(std::uint32_t seed) {
    CpuWeights w;
    w.config = {.mel_bins          = 8,
                .hidden_size       = 32,
                .intermediate_size = 48,
                .num_layers        = 2,
                .num_heads         = 2,
                .num_positions     = 40,
                .output_hidden     = 24,
                .pool              = 5,
                .block_frames      = 10};
    std::mt19937 random(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    const auto fill = [&](std::size_t count, float scale, float offset = 0.0F) {
        std::vector<float> out(count);
        for (float& value : out) { value = offset + scale * normal(random); }
        return out;
    };
    const std::size_t m = w.config.mel_bins, h = w.config.hidden_size,
                      i = w.config.intermediate_size, o = w.config.output_hidden;
    w.conv1      = fill(h * m * 3, 0.15F);
    w.conv1_bias = fill(h, 0.1F);
    w.conv2      = fill(h * h * 3, 0.1F);
    w.conv2_bias = fill(h, 0.1F);
    w.positions  = fill(w.config.num_positions * h, 0.2F);
    for (std::uint32_t layer = 0; layer < w.config.num_layers; ++layer) {
        w.layers.push_back({.norm1_weight = fill(h, 0.1F, 1.0F),
                            .norm1_bias   = fill(h, 0.05F),
                            .qkv          = fill(3 * h * h, 0.15F),
                            .qkv_bias     = fill(3 * h, 0.05F),
                            .output       = fill(h * h, 0.1F),
                            .output_bias  = fill(h, 0.05F),
                            .norm2_weight = fill(h, 0.1F, 1.0F),
                            .norm2_bias   = fill(h, 0.05F),
                            .fc1          = fill(i * h, 0.1F),
                            .fc1_bias     = fill(i, 0.05F),
                            .fc2          = fill(h * i, 0.1F),
                            .fc2_bias     = fill(h, 0.05F)});
    }
    w.final_norm_weight = fill(h, 0.1F, 1.0F);
    w.final_norm_bias   = fill(h, 0.05F);
    w.projector1        = fill(o * h, 0.1F);
    w.projector1_bias   = fill(o, 0.05F);
    w.projector2        = fill(o * o, 0.15F);
    w.projector2_bias   = fill(o, 0.05F);
    w.validate();
    return w;
}

// y = W x + b for every row of x [rows, in].
Values linear(const std::vector<float>& weight, const std::vector<float>& bias, const Values& x,
              std::size_t in) {
    const std::size_t out = bias.size(), rows = x.size() / in;
    Values y(rows * out);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t o = 0; o < out; ++o) {
            double sum = bias[o];
            for (std::size_t c = 0; c < in; ++c) { sum += double(weight[o * in + c]) * x[row * in + c]; }
            y[row * out + o] = sum;
        }
    }
    return y;
}

double gelu(double x) { return 0.5 * x * (1.0 + std::erf(x / std::numbers::sqrt2)); }

// A convolution of kernel 3 with one frame of zeros on each side over x [frames, in].
Values convolve(const std::vector<float>& weight, const std::vector<float>& bias, const Values& x,
                std::size_t in, std::size_t stride) {
    const std::size_t out = bias.size(), frames = x.size() / in, made = (frames - 1) / stride + 1;
    Values y(made * out);
    for (std::size_t t = 0; t < made; ++t) {
        for (std::size_t o = 0; o < out; ++o) {
            double sum = bias[o];
            for (std::size_t c = 0; c < in; ++c) {
                for (std::size_t tap = 0; tap < 3; ++tap) {
                    const auto at = std::ptrdiff_t(t * stride + tap) - 1;
                    if (at < 0 || at >= std::ptrdiff_t(frames)) { continue; }
                    sum += double(weight[(o * in + c) * 3 + tap]) * x[std::size_t(at) * in + c];
                }
            }
            y[t * out + o] = gelu(sum);
        }
    }
    return y;
}

Values norm(const Values& x, const std::vector<float>& weight, const std::vector<float>& bias,
            double epsilon) {
    const std::size_t h = weight.size();
    Values y(x.size());
    for (std::size_t row = 0; row < x.size() / h; ++row) {
        double mean = 0.0, square = 0.0;
        for (std::size_t c = 0; c < h; ++c) { mean += x[row * h + c] / double(h); }
        for (std::size_t c = 0; c < h; ++c) {
            square += (x[row * h + c] - mean) * (x[row * h + c] - mean) / double(h);
        }
        for (std::size_t c = 0; c < h; ++c) {
            y[row * h + c] =
                (x[row * h + c] - mean) / std::sqrt(square + epsilon) * weight[c] + bias[c];
        }
    }
    return y;
}

Values attention(const Values& qkv, std::size_t h, std::size_t heads, std::size_t block) {
    const std::size_t rows = qkv.size() / (3 * h), d = h / heads;
    Values out(rows * h);
    for (std::size_t head = 0; head < heads; ++head) {
        for (std::size_t q = 0; q < rows; ++q) {
            // Its own block and every earlier one.
            const std::size_t seen = std::min(rows, (q / block + 1) * block);
            Values weights(seen);
            double largest = -1e300, total = 0.0;
            for (std::size_t k = 0; k < seen; ++k) {
                for (std::size_t c = 0; c < d; ++c) {
                    weights[k] += qkv[q * 3 * h + head * d + c] * qkv[k * 3 * h + h + head * d + c];
                }
                weights[k] /= std::sqrt(double(d));
                largest = std::max(largest, weights[k]);
            }
            for (double& weight : weights) { total += weight = std::exp(weight - largest); }
            for (std::size_t k = 0; k < seen; ++k) {
                for (std::size_t c = 0; c < d; ++c) {
                    out[q * h + head * d + c] +=
                        weights[k] / total * qkv[k * 3 * h + 2 * h + head * d + c];
                }
            }
        }
    }
    return out;
}

Values reference(const CpuWeights& w, const std::vector<std::uint16_t>& mel) {
    const Config& c     = w.config;
    const std::size_t h = c.hidden_size;
    Values x(mel.size());
    std::transform(mel.begin(), mel.end(), x.begin(), [](std::uint16_t word) {
        return double(std::bit_cast<float>(std::uint32_t{word} << 16U));
    });
    x = convolve(w.conv2, w.conv2_bias, convolve(w.conv1, w.conv1_bias, x, c.mel_bins, 1), h, 2);
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] += w.positions[i]; }
    const auto add = [&](const Values& y) {
        for (std::size_t i = 0; i < x.size(); ++i) { x[i] += y[i]; }
    };
    for (const CpuWeights::Layer& l : w.layers) {
        const Values qkv =
            linear(l.qkv, l.qkv_bias, norm(x, l.norm1_weight, l.norm1_bias, c.norm_epsilon), h);
        add(linear(l.output, l.output_bias, attention(qkv, h, c.num_heads, c.block_frames), h));
        Values up = linear(l.fc1, l.fc1_bias, norm(x, l.norm2_weight, l.norm2_bias, c.norm_epsilon), h);
        for (double& value : up) { value = gelu(value); }
        add(linear(l.fc2, l.fc2_bias, up, c.intermediate_size));
    }
    Values y = linear(w.projector1, w.projector1_bias,
                      norm(x, w.final_norm_weight, w.final_norm_bias, c.norm_epsilon), h);
    for (double& value : y) { value = std::max(value, 0.0); }
    y = linear(w.projector2, w.projector2_bias, y, c.output_hidden);
    const std::size_t o = c.output_hidden, positions = y.size() / o / c.pool;
    Values pooled(positions * o);
    for (std::size_t i = 0; i < positions * c.pool * o; ++i) {
        pooled[i / o / c.pool * o + i % o] += y[i] / c.pool;
    }
    return pooled;
}

} // namespace

int main() {
    int failures         = 0;
    const CpuWeights w   = tower(7);
    std::mt19937 random(11);
    std::normal_distribution<float> normal(0.0F, 0.7F);
    for (const std::size_t frames : {80UL, 79UL, 55UL, 41UL, 21UL, 10UL, 9UL}) {
        std::vector<std::uint16_t> mel(frames * w.config.mel_bins);
        for (std::uint16_t& word : mel) {
            word = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(normal(random)) >> 16U);
        }
        const Values want                    = reference(w, mel);
        const std::vector<std::uint16_t> got = encode_on_cpu(w, mel, 3);
        double error = 0.0, size = 0.0;
        for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
            const double value = std::bit_cast<float>(std::uint32_t{got[i]} << 16U);
            error += (value - want[i]) * (value - want[i]);
            size += want[i] * want[i];
        }
        // BF16 output rounds to 8 bits, 0.2% of a value on average.
        const double relative = std::sqrt(error / size);
        if (got.size() != want.size() || got.empty() || !(relative <= 0.004)) {
            std::cerr << "FAIL " << frames << " mel frames: " << got.size() << " values for "
                      << want.size() << ", relative RMS error " << relative << '\n';
            ++failures;
        }
        if (encode_on_cpu(w, mel, 1) != got) {
            std::cerr << "FAIL " << frames << " mel frames: another thread count, other values\n";
            ++failures;
        }
    }
    for (const std::size_t frames : {8UL, 81UL}) {
        try {
            (void)encode_on_cpu(w, std::vector<std::uint16_t>(frames * w.config.mel_bins));
            std::cerr << "FAIL accepted " << frames << " mel frames\n";
            ++failures;
        } catch (const std::invalid_argument&) {}
    }
    if (failures == 0) { std::cout << "ok (CPU audio tower)\n"; }
    return failures == 0 ? 0 : 1;
}
