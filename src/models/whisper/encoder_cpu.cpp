#include "models/whisper/encoder_cpu.h"

#include "models/tower_cpu.h"

#include <algorithm>
#include <stdexcept>
#include <thread>

namespace ninfer::models::whisper {
namespace {

using namespace tower_cpu;

// With one frame of padding on each side.
Matrix convolve(const std::vector<float>& weight, const std::vector<float>& bias,
                std::int32_t outputs, std::int32_t stride, const Matrix& x, Team& team) {
    const std::int32_t inputs = x.rows;
    // The three frames an output reads, as one vector in the kernel's own order.
    Matrix windows(inputs * kKernel, (x.cols - 1) / stride + 1);
    team.run(static_cast<std::size_t>(inputs), 16, [&](std::size_t begin, std::size_t end) {
        for (auto channel = static_cast<std::int32_t>(begin);
             channel < static_cast<std::int32_t>(end); ++channel) {
            const float* source = x.row(channel);
            for (std::int32_t tap = 0; tap < kKernel; ++tap) {
                float* target = windows.row(channel * kKernel + tap);
                for (std::int32_t t = 0; t < windows.cols; ++t) {
                    const std::int32_t at = t * stride + tap - 1;
                    target[t]             = at >= 0 && at < x.cols ? source[at] : 0.0F;
                }
            }
        }
    });
    Matrix out(outputs, windows.cols);
    linear(weight, bias, outputs, windows, out, team);
    return out;
}

} // namespace

std::vector<std::uint16_t> encode_on_cpu(const CpuWeights& weights,
                                         std::span<const std::uint16_t> mel, unsigned threads,
                                         const std::atomic<bool>* cancelled) {
    const Config& config = weights.config;
    const auto frames    = mel.size() / config.mel_bins;
    if (mel.size() % config.mel_bins != 0 || frames == 0 || frames > config.window_frames() ||
        config.tokens(static_cast<std::uint32_t>(frames)) == 0) {
        throw std::invalid_argument("the mel frames do not fit the audio encoder's window");
    }
    Team team(threads != 0 ? threads : std::max(1U, std::thread::hardware_concurrency()));
    const auto stop   = [&] { return cancelled != nullptr && cancelled->load(); };
    const auto hidden = static_cast<std::int32_t>(config.hidden_size);
    const auto inner  = static_cast<std::int32_t>(config.intermediate_size);
    const auto heads  = static_cast<std::int32_t>(config.num_heads);
    const auto output = static_cast<std::int32_t>(config.output_hidden);

    Matrix x = read_rows(mel, static_cast<std::int32_t>(config.mel_bins), team);
    x        = convolve(weights.conv1, weights.conv1_bias, hidden, 1, x, team);
    gelu_exact(x, team);
    x = convolve(weights.conv2, weights.conv2_bias, hidden, 2, x, team);
    gelu_exact(x, team);
    for (std::int32_t h = 0; h < hidden; ++h) {
        float* row = x.row(h);
        for (std::int32_t t = 0; t < x.cols; ++t) {
            row[t] += weights.positions[static_cast<std::size_t>(t) * hidden + h];
        }
    }
    const auto regions = block_causal_regions(x.cols, static_cast<std::int32_t>(config.block_frames));
    Matrix normed(hidden, x.cols), qkv(3 * hidden, x.cols), attended(hidden, x.cols),
        projected(hidden, x.cols), up(inner, x.cols);
    for (const CpuWeights::Layer& layer : weights.layers) {
        if (stop()) { return {}; }
        layer_norm(x, layer.norm1_weight, layer.norm1_bias, config.norm_epsilon, normed, team);
        linear(layer.qkv, layer.qkv_bias, 3 * hidden, normed, qkv, team);
        attention(qkv, hidden, heads, regions, attended, team);
        linear(layer.output, layer.output_bias, hidden, attended, projected, team);
        add_into(x, projected, team);
        layer_norm(x, layer.norm2_weight, layer.norm2_bias, config.norm_epsilon, normed, team);
        linear(layer.fc1, layer.fc1_bias, inner, normed, up, team);
        gelu_exact(up, team);
        linear(layer.fc2, layer.fc2_bias, hidden, up, projected, team);
        add_into(x, projected, team);
    }
    if (stop()) { return {}; }
    layer_norm(x, weights.final_norm_weight, weights.final_norm_bias, config.norm_epsilon, normed,
               team);
    Matrix between(output, x.cols), spoken(output, x.cols);
    linear(weights.projector1, weights.projector1_bias, output, normed, between, team);
    for (float& value : between.data) { value = std::max(value, 0.0F); }
    linear(weights.projector2, weights.projector2_bias, output, between, spoken, team);
    return write_rows(mean_columns(spoken, static_cast<std::int32_t>(config.pool)));
}

} // namespace ninfer::models::whisper
