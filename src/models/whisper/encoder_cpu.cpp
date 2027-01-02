#include "models/whisper/encoder_cpu.h"

#include "models/tower_cpu.h"

#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <thread>

namespace ninfer::models::whisper {
namespace {

using namespace tower_cpu;

// A convolution of kernel 3 with one frame of padding on each side.
constexpr std::int32_t kKernel = 3;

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

std::size_t CpuWeights::bytes() const noexcept {
    std::size_t total = 0;
    const auto add    = [&](std::initializer_list<const std::vector<float>*> tensors) {
        for (const auto* tensor : tensors) { total += tensor->size() * sizeof(float); }
    };
    add({&conv1, &conv1_bias, &conv2, &conv2_bias, &positions, &final_norm_weight,
         &final_norm_bias, &projector1, &projector1_bias, &projector2, &projector2_bias});
    for (const Layer& layer : layers) {
        add({&layer.norm1_weight, &layer.norm1_bias, &layer.qkv, &layer.qkv_bias, &layer.output,
             &layer.output_bias, &layer.norm2_weight, &layer.norm2_bias, &layer.fc1,
             &layer.fc1_bias, &layer.fc2, &layer.fc2_bias});
    }
    return total;
}

void CpuWeights::validate() const {
    const std::size_t m = config.mel_bins, h = config.hidden_size, i = config.intermediate_size,
                      o = config.output_hidden;
    bool valid = m != 0 && h != 0 && i != 0 && o != 0 && config.num_heads != 0 &&
                 h % config.num_heads == 0 && config.pool != 0 && config.block_frames != 0 &&
                 layers.size() == config.num_layers;
    const auto holds = [&](const std::vector<float>& tensor, std::size_t size) {
        valid = valid && tensor.size() == size;
    };
    holds(conv1, h * m * kKernel);
    holds(conv1_bias, h);
    holds(conv2, h * h * kKernel);
    holds(conv2_bias, h);
    holds(positions, std::size_t{config.num_positions} * h);
    for (const Layer& layer : layers) {
        for (const auto* norm : {&layer.norm1_weight, &layer.norm1_bias, &layer.norm2_weight,
                                 &layer.norm2_bias, &layer.output_bias, &layer.fc2_bias}) {
            holds(*norm, h);
        }
        holds(layer.qkv, 3 * h * h);
        holds(layer.qkv_bias, 3 * h);
        holds(layer.output, h * h);
        holds(layer.fc1, i * h);
        holds(layer.fc1_bias, i);
        holds(layer.fc2, h * i);
    }
    holds(final_norm_weight, h);
    holds(final_norm_bias, h);
    holds(projector1, o * h);
    holds(projector1_bias, o);
    holds(projector2, o * o);
    holds(projector2_bias, o);
    if (!valid) { throw std::invalid_argument("the CPU audio tower's weights do not fit its config"); }
}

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
