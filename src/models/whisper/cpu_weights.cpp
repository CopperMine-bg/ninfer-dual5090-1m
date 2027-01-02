#include "models/whisper/encoder_cpu.h"

#include <initializer_list>
#include <stdexcept>

namespace ninfer::models::whisper {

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

} // namespace ninfer::models::whisper
