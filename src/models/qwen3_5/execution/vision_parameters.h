#pragma once

// The Vision tower's native operands from any family's Model that binds the tower's weights:
// `model` has weight(WeightId) -> BoundWeight and input(WeightId) -> ops::WeightInput.

#include "core/weight_view.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/weights.h"
#include "ninfer/ops/weight_input.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5::execution {

template <class Model>
[[nodiscard]] VisionParameters prepare_vision_parameters(const Model& model,
                                                         const VisionWeights& w) {
    const auto in_context = [](const std::string& context, auto&& prepare) {
        try {
            return prepare();
        } catch (const std::invalid_argument& error) {
            throw std::invalid_argument(context + ": " + error.what());
        }
    };
    const auto linear = [&](WeightId id) {
        return in_context(model.weight(id).name,
                          [&] { return ops::prepare_linear_weight(model.input(id)); });
    };
    const auto tensor = [&](WeightId id) {
        return in_context(model.weight(id).name, [&] {
            const auto& view = model.weight(id).view;
            if (view.shape.size() == 1) {
                return weight_tensor(view, {static_cast<std::int32_t>(view.shape[0])});
            }
            return weight_tensor(view, {static_cast<std::int32_t>(view.shape.at(1)),
                                        static_cast<std::int32_t>(view.shape.at(0))});
        });
    };
    const auto norm = [&](const NormWeights& n) {
        return NormParameters{tensor(n.weight), tensor(n.bias)};
    };
    // The query, key and value biases form one bank, as the fused QKV projection adds them.
    const auto joined = [&](const std::array<WeightId, 3>& ids) {
        WeightView view;
        std::uint64_t count = 0;
        for (const WeightId id : ids) {
            const auto& input = model.weight(id).view;
            count += weight_element_count(input.shape);
            for (const auto& part : input.parts) {
                if (!view.parts.empty() && (view.parts.back().parent != part.parent ||
                                            view.parts.back().end != part.begin)) {
                    throw std::invalid_argument("Vision QKV biases must be one contiguous bank");
                }
                view.parts.push_back(part);
            }
        }
        view.shape = {count};
        return weight_tensor(view, {static_cast<std::int32_t>(count)});
    };
    const auto block = [&](const VisionBlockWeights& layer) {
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
    };
    VisionParameters out;
    out.patch_embedding      = linear(w.patch_embedding);
    out.patch_embedding_bias = tensor(w.patch_embedding_bias);
    out.position_embedding   = tensor(w.position_embedding);
    out.layers.reserve(w.layers.size());
    for (std::size_t i = 0; i < w.layers.size(); ++i) {
        out.layers.push_back(in_context("vision/layers/" + std::to_string(i),
                                        [&] { return block(w.layers[i]); }));
    }
    if (w.window_merger) {
        out.window_merger = in_context("vision/vit_merger", [&] {
            return VisionWindowMergerParameters{w.window_merger->after_layer,
                                                block(w.window_merger->block)};
        });
    }
    if (w.post_norm) { out.post_norm = norm(*w.post_norm); }
    out.merger_norm     = norm(w.merger_norm);
    out.merger_fc1      = linear(w.merger_fc1);
    out.merger_fc2      = linear(w.merger_fc2);
    out.merger_fc1_bias = tensor(w.merger_fc1_bias);
    out.merger_fc2_bias = tensor(w.merger_fc2_bias);
    return out;
}

} // namespace ninfer::models::qwen3_5::execution
