#include "core/qtype.h"
#include "models/qwen3_5/load/bindings.h"

namespace ninfer::models::qwen3_5::loading {
namespace {

// A tower's parameters share one residency; the order in which they are bound defines the pinned
// groups.
struct TowerBindings {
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

    NormWeights norm(const std::string& p, std::uint64_t width) const {
        return {direct(p + "_weight", {width}), direct(p + "_bias", {width})};
    }

    void attention(const std::string& p, std::uint64_t h, VisionBlockWeights& layer) const {
        layer.query       = parameter(p + "attention/query", {h, h}, {p + "attention_input"});
        layer.key         = parameter(p + "attention/key", {h, h}, {p + "attention_input"});
        layer.value       = parameter(p + "attention/value", {h, h}, {p + "attention_input"});
        layer.query_bias  = direct(p + "attention/query_bias", {h});
        layer.key_bias    = direct(p + "attention/key_bias", {h});
        layer.value_bias  = direct(p + "attention/value_bias", {h});
        layer.output      = parameter(p + "attention/output", {h, h}, {p + "attention_output"});
        layer.output_bias = direct(p + "attention/output_bias", {h});
    }

    // `width` features enter, `inner` leave the first projection and `h` the second.
    void mlp(const std::string& activations, const std::string& p, std::uint64_t width,
             std::uint64_t inner, std::uint64_t h, VisionBlockWeights& layer) const {
        layer.fc1      = parameter(p + "fc1", {inner, width}, {activations + "mlp_input"});
        layer.fc1_bias = direct(p + "fc1_bias", {inner});
        layer.fc2      = parameter(p + "fc2", {h, inner}, {activations + "mlp_activation"});
        layer.fc2_bias = direct(p + "fc2_bias", {h});
    }
};

} // namespace

VisionWeights bind_vision(Bindings& bindings, const VisionConfig& config,
                          std::uint64_t output_hidden, artifact::Residency residency) {
    const auto h            = config.hidden_size;
    const auto intermediate = config.intermediate_size;
    const TowerBindings b{bindings, residency, config.direct_format};
    VisionWeights out;
    out.patch_embedding =
        b.parameter("vision/patch_embedding", {h, config.patch_width()}, {"vision/patch_input"});
    out.patch_embedding_bias = b.direct("vision/patch_embedding_bias", {h});
    out.position_embedding =
        b.direct("vision/position_embedding", {config.num_position_embeddings, h});
    out.layers.reserve(config.depth);
    for (std::uint32_t i = 0; i < config.depth; ++i) {
        const auto p = "vision/layers/" + std::to_string(i) + "/";
        VisionBlockWeights layer;
        layer.norm1 = b.norm(p + "norm1", h);
        layer.norm2 = b.norm(p + "norm2", h);
        b.attention(p, h, layer);
        b.mlp(p, p + "mlp/", h, intermediate, h, layer);
        out.layers.push_back(layer);
        if (config.window_merger && i == config.window_merger->after_layer) {
            const std::string w = "vision/vit_merger/";
            VisionBlockWeights window;
            window.norm1 = b.norm(w + "norm1", h);
            b.attention(w, h, window);
            window.norm2 = b.norm(w + "pre_norm", 4 * std::uint64_t{h});
            b.mlp(w, w, 4 * std::uint64_t{h}, config.window_merger->intermediate_size, h, window);
            out.window_merger = VisionWindowMergerWeights{i, window};
        }
    }
    if (config.window_merger) { out.post_norm = b.norm("vision/post_layernorm", h); }
    const auto merger = config.merger_width();
    // The window merger's tower normalizes the merged square as one vector.
    out.merger_norm = b.norm("vision/merger/norm", config.window_merger ? merger : h);
    out.merger_fc1    = b.parameter("vision/merger/fc1", {merger, merger}, {"vision/merger/input"});
    out.merger_fc1_bias = b.direct("vision/merger/fc1_bias", {merger});
    out.merger_fc2      = b.parameter("vision/merger/fc2", {output_hidden, merger},
                                      {"vision/merger/activation"});
    out.merger_fc2_bias = b.direct("vision/merger/fc2_bias", {output_hidden});
    return out;
}

AudioWeights bind_audio(Bindings& bindings, const whisper::Config& config,
                        artifact::Residency residency) {
    const TowerBindings b{bindings, residency, config.direct_format};
    const std::uint64_t h = config.hidden_size, o = config.output_hidden;
    AudioWeights out;
    out.conv1      = b.direct("audio/conv1/weight", {h, config.mel_bins, 3});
    out.conv1_bias = b.direct("audio/conv1/bias", {h});
    out.conv2      = b.direct("audio/conv2/weight", {h, h, 3});
    out.conv2_bias = b.direct("audio/conv2/bias", {h});
    out.positions  = b.direct("audio/position_embedding", {config.num_positions, h});
    out.layers.reserve(config.num_layers);
    for (std::uint32_t i = 0; i < config.num_layers; ++i) {
        const auto p = "audio/layers/" + std::to_string(i) + "/";
        VisionBlockWeights layer;
        layer.norm1 = b.norm(p + "self_attn_norm", h);
        layer.norm2 = b.norm(p + "final_norm", h);
        b.attention(p, h, layer);
        b.mlp(p, p + "mlp/", h, config.intermediate_size, h, layer);
        out.layers.push_back(layer);
    }
    out.final_norm      = b.norm("audio/post_norm", h);
    out.projector1      = b.parameter("audio/projector/linear1", {o, h}, {"audio/projector/input"});
    out.projector1_bias = b.direct("audio/projector/linear1_bias", {o});
    out.projector2 =
        b.parameter("audio/projector/linear2", {o, o}, {"audio/projector/activation"});
    out.projector2_bias = b.direct("audio/projector/linear2_bias", {o});
    return out;
}

} // namespace ninfer::models::qwen3_5::loading
