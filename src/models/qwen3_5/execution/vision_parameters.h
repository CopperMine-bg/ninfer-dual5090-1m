#pragma once

// The towers' native operands from any family's Model that binds their weights:
// `model` has weight(WeightId) -> BoundWeight and input(WeightId) -> ops::WeightInput.

#include "core/weight_view.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/weights.h"
#include "models/whisper/encoder.h"
#include "ninfer/ops/weight_input.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5::execution {

// What both towers prepare their operands with.
template <class Model>
struct TowerPreparation {
    const Model& model;

    template <class Prepare>
    static auto in_context(const std::string& context, Prepare&& prepare) {
        try {
            return prepare();
        } catch (const std::invalid_argument& error) {
            throw std::invalid_argument(context + ": " + error.what());
        }
    }

    LinearParameters linear(WeightId id) const {
        return in_context(model.weight(id).name,
                          [&] { return ops::prepare_linear_weight(model.input(id)); });
    }

    Tensor tensor(WeightId id) const {
        return in_context(model.weight(id).name, [&] {
            const auto& view = model.weight(id).view;
            if (view.shape.size() == 1) {
                return weight_tensor(view, {static_cast<std::int32_t>(view.shape[0])});
            }
            if (view.shape.size() == 3) {
                return weight_tensor(view, {static_cast<std::int32_t>(view.shape[2]),
                                            static_cast<std::int32_t>(view.shape[1]),
                                            static_cast<std::int32_t>(view.shape[0])});
            }
            return weight_tensor(view, {static_cast<std::int32_t>(view.shape.at(1)),
                                        static_cast<std::int32_t>(view.shape.at(0))});
        });
    }

    NormParameters norm(const NormWeights& n) const {
        return NormParameters{tensor(n.weight), tensor(n.bias)};
    }

    // The query, key and value biases form one bank, as the fused QKV projection adds them.
    Tensor joined(const std::array<WeightId, 3>& ids) const {
        WeightView view;
        std::uint64_t count = 0;
        for (const WeightId id : ids) {
            const auto& input = model.weight(id).view;
            count += weight_element_count(input.shape);
            for (const auto& part : input.parts) {
                if (!view.parts.empty() && (view.parts.back().parent != part.parent ||
                                            view.parts.back().end != part.begin)) {
                    throw std::invalid_argument("a tower's QKV biases must be one contiguous bank");
                }
                view.parts.push_back(part);
            }
        }
        view.shape = {count};
        return weight_tensor(view, {static_cast<std::int32_t>(count)});
    }

    VisionBlockParameters block(const VisionBlockWeights& layer) const {
        const std::array qkv{model.input(layer.query), model.input(layer.key),
                             model.input(layer.value)};
        return VisionBlockParameters{norm(layer.norm1),
                                     norm(layer.norm2),
                                     ops::prepare_linear_weight(qkv),
                                     joined({layer.query_bias, layer.key_bias, layer.value_bias}),
                                     linear(layer.output),
                                     linear(layer.fc1),
                                     linear(layer.fc2),
                                     tensor(layer.output_bias),
                                     tensor(layer.fc1_bias),
                                     tensor(layer.fc2_bias)};
    }
};

template <class Model>
[[nodiscard]] VisionParameters prepare_vision_parameters(const Model& model,
                                                         const VisionWeights& w) {
    const TowerPreparation<Model> prepare{model};
    VisionParameters out;
    out.patch_embedding      = prepare.linear(w.patch_embedding);
    out.patch_embedding_bias = prepare.tensor(w.patch_embedding_bias);
    out.position_embedding   = prepare.tensor(w.position_embedding);
    out.layers.reserve(w.layers.size());
    for (std::size_t i = 0; i < w.layers.size(); ++i) {
        out.layers.push_back(prepare.in_context("vision/layers/" + std::to_string(i),
                                        [&] { return prepare.block(w.layers[i]); }));
    }
    if (w.window_merger) {
        out.window_merger = prepare.in_context("vision/vit_merger", [&] {
            return VisionWindowMergerParameters{w.window_merger->after_layer,
                                                prepare.block(w.window_merger->block)};
        });
    }
    if (w.post_norm) { out.post_norm = prepare.norm(*w.post_norm); }
    out.merger_norm     = prepare.norm(w.merger_norm);
    out.merger_fc1      = prepare.linear(w.merger_fc1);
    out.merger_fc2      = prepare.linear(w.merger_fc2);
    out.merger_fc1_bias = prepare.tensor(w.merger_fc1_bias);
    out.merger_fc2_bias = prepare.tensor(w.merger_fc2_bias);
    return out;
}

template <class Model>
[[nodiscard]] whisper::Parameters prepare_audio_parameters(const Model& model,
                                                           const AudioWeights& w) {
    const TowerPreparation<Model> prepare{model};
    whisper::Parameters out;
    out.conv1      = prepare.tensor(w.conv1);
    out.conv1_bias = prepare.tensor(w.conv1_bias);
    out.conv2      = prepare.tensor(w.conv2);
    out.conv2_bias = prepare.tensor(w.conv2_bias);
    out.positions  = prepare.tensor(w.positions);
    out.layers.reserve(w.layers.size());
    for (std::size_t i = 0; i < w.layers.size(); ++i) {
        out.layers.push_back(prepare.in_context("audio/layers/" + std::to_string(i),
                                                [&] { return prepare.block(w.layers[i]); }));
    }
    out.final_norm      = prepare.norm(w.final_norm);
    out.projector1      = prepare.linear(w.projector1);
    out.projector2      = prepare.linear(w.projector2);
    out.projector1_bias = prepare.tensor(w.projector1_bias);
    out.projector2_bias = prepare.tensor(w.projector2_bias);
    return out;
}

} // namespace ninfer::models::qwen3_5::execution
