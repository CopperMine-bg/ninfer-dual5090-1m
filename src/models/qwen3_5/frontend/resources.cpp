#include "models/qwen3_5/frontend/resources.h"

#include "artifact/schema.h"

namespace ninfer::models::qwen3_5 {

void parse_resources(FrontendResources& resources, const Config& config) {
    resources.tokenizer = std::make_shared<const frontend::Tokenizer>(
        frontend::TokenizerResources{resources.tokenizer_json, resources.tokenizer_config_json,
                                     resources.generation_config_json});
    const auto count = resources.tokenizer->vocab_size();
    if (!count || count > config.text.vocab_size ||
        !resources.tokenizer->has_exact_token_domain(count)) {
        throw artifact::ArtifactError(
            "tokenizer must expose a contiguous public domain within embedding rows");
    }
    resources.public_token_count = static_cast<std::uint32_t>(count);
    for (const auto token : resources.tokenizer->default_stop_token_ids()) {
        if (!resources.tokenizer->is_valid_token(token)) {
            throw artifact::ArtifactError("stop token is outside the public token domain");
        }
    }
    resources.audio = config.audio;
    if (config.vision) {
        resources.vision_patch_features =
            static_cast<std::uint32_t>(config.vision->patch_width());
        const auto same = [](const artifact::Json& value, const char* name, std::uint64_t wanted) {
            return artifact::require_u64(value.at(name), name, true) == wanted;
        };
        // MiniCPM-o's processor, one resource for images and video, names no merge geometry.
        const bool sliced = config.vision->window_merger.has_value();
        for (const auto bytes :
             {resources.preprocessor_config_json, resources.video_preprocessor_config_json}) {
            if (sliced && bytes.empty()) { continue; }
            const auto value = artifact::parse_json(bytes, "Vision processor");
            if (!value.is_object() || !value.contains("patch_size") ||
                (!sliced &&
                 (!value.contains("temporal_patch_size") || !value.contains("merge_size")))) {
                throw artifact::ArtifactError("Vision processor is missing patch geometry");
            }
            if (!same(value, "patch_size", config.vision->patch_size) ||
                (!sliced &&
                 (!same(value, "temporal_patch_size", config.vision->temporal_patch_size) ||
                  !same(value, "merge_size", config.vision->spatial_merge_size)))) {
                throw artifact::ArtifactError(
                    "Vision processor geometry differs from component config");
            }
        }
    }
    if (config.draft && config.draft->dflash2 && config.draft->dflash2->selector_top_k > count) {
        throw artifact::ArtifactError("DFlash2 selector_top_k exceeds public token domain");
    }
}

} // namespace ninfer::models::qwen3_5
