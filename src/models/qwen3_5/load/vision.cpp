#include "core/qtype.h"
#include "models/qwen3_5/load/bindings.h"

namespace ninfer::models::qwen3_5::loading {

VisionWeights bind_vision(Bindings& bindings, const VisionConfig& config,
                          std::uint64_t output_hidden, artifact::Residency residency) {
    const auto h            = config.hidden_size;
    const auto intermediate = config.intermediate_size;
    // Every Vision parameter shares one residency; binding order defines the pinned groups.
    struct {
        Bindings& bindings;
        artifact::Residency residency;
        QType direct_format;

        WeightId parameter(std::string name, artifact::Shape shape,
                           std::vector<std::string> inputs) const {
            return bindings.parameter(std::move(name), std::move(shape), std::move(inputs), {},
                                      residency);
        }

        WeightId direct(std::string name, artifact::Shape shape) const {
            return bindings.direct(std::move(name), std::move(shape), direct_format, residency);
        }
    } const b{bindings, residency, config.direct_format};
    VisionWeights out;
    out.patch_embedding =
        b.parameter("vision/patch_embedding", {h, config.patch_width()}, {"vision/patch_input"});
    out.patch_embedding_bias = b.direct("vision/patch_embedding_bias", {h});
    out.position_embedding =
        b.direct("vision/position_embedding", {config.num_position_embeddings, h});
    const auto attention = [&](const std::string& p, VisionBlockWeights& layer) {
        layer.query       = b.parameter(p + "attention/query", {h, h}, {p + "attention_input"});
        layer.key         = b.parameter(p + "attention/key", {h, h}, {p + "attention_input"});
        layer.value       = b.parameter(p + "attention/value", {h, h}, {p + "attention_input"});
        layer.query_bias  = b.direct(p + "attention/query_bias", {h});
        layer.key_bias    = b.direct(p + "attention/key_bias", {h});
        layer.value_bias  = b.direct(p + "attention/value_bias", {h});
        layer.output      = b.parameter(p + "attention/output", {h, h}, {p + "attention_output"});
        layer.output_bias = b.direct(p + "attention/output_bias", {h});
    };
    const auto mlp = [&](const std::string& activations, const std::string& p, std::uint64_t width,
                         std::uint64_t inner, VisionBlockWeights& layer) {
        layer.fc1      = b.parameter(p + "fc1", {inner, width}, {activations + "mlp_input"});
        layer.fc1_bias = b.direct(p + "fc1_bias", {inner});
        layer.fc2      = b.parameter(p + "fc2", {h, inner}, {activations + "mlp_activation"});
        layer.fc2_bias = b.direct(p + "fc2_bias", {h});
    };
    const auto norm = [&](const std::string& p, std::uint64_t width) {
        return NormWeights{b.direct(p + "_weight", {width}), b.direct(p + "_bias", {width})};
    };
    out.layers.reserve(config.depth);
    for (std::uint32_t i = 0; i < config.depth; ++i) {
        const auto p = "vision/layers/" + std::to_string(i) + "/";
        VisionBlockWeights layer;
        layer.norm1 = norm(p + "norm1", h);
        layer.norm2 = norm(p + "norm2", h);
        attention(p, layer);
        mlp(p, p + "mlp/", h, intermediate, layer);
        out.layers.push_back(layer);
        if (config.window_merger && i == config.window_merger->after_layer) {
            const std::string w = "vision/vit_merger/";
            VisionBlockWeights window;
            window.norm1 = norm(w + "norm1", h);
            attention(w, window);
            window.norm2 = norm(w + "pre_norm", 4 * std::uint64_t{h});
            mlp(w, w, 4 * std::uint64_t{h}, config.window_merger->intermediate_size, window);
            out.window_merger = VisionWindowMergerWeights{i, window};
        }
    }
    if (config.window_merger) { out.post_norm = norm("vision/post_layernorm", h); }
    const auto merger = config.merger_width();
    // The window merger's tower normalizes the merged square as one vector.
    out.merger_norm = norm("vision/merger/norm", config.window_merger ? merger : h);
    out.merger_fc1    = b.parameter("vision/merger/fc1", {merger, merger}, {"vision/merger/input"});
    out.merger_fc1_bias = b.direct("vision/merger/fc1_bias", {merger});
    out.merger_fc2      = b.parameter("vision/merger/fc2", {output_hidden, merger},
                                      {"vision/merger/activation"});
    out.merger_fc2_bias = b.direct("vision/merger/fc2_bias", {output_hidden});
    return out;
}

} // namespace ninfer::models::qwen3_5::loading
