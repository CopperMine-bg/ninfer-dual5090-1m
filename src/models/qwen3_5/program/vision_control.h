#pragma once

#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/config.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::models::qwen3_5 {

struct VisionItemControl {
    PromptModality modality = PromptModality::Image;
    VisionGrid grid;
    std::size_t patch_begin     = 0;
    std::size_t patch_count     = 0;
    std::size_t merged_count    = 0; // The prompt positions the item takes
    // The rows of its encode, of which it takes those from `row_begin` on.
    std::size_t encoded_count   = 0;
    std::size_t row_begin       = 0;
    std::int32_t segment_length = 0;
    std::int32_t segment_count  = 0;
    std::vector<std::int32_t> position_ids;
    std::vector<std::int32_t> scatter_indices;
    std::vector<std::int32_t> position_table_indices;
    std::vector<float> position_table_weights;
};

struct VisionControl {
    std::uint32_t prepared_item_begin = 0;
    std::vector<VisionItemControl> items;
};

struct VisionItemControlPlan {
    std::uint32_t token_begin = 0;
    std::uint32_t token_end   = 0;
    std::size_t merged_count  = 0;
    std::size_t encoded_count = 0;
};

struct VisionControlPlan {
    // Patches along a side of the square of one prompt position, and of the squares it consists of
    // in the order the tower merges them.
    std::int32_t token_side         = 0;
    std::int32_t square_side        = 0;
    std::int32_t position_grid_side = 0;
    VisionPositions positions       = VisionPositions::InterpolatedRotary;
    std::vector<VisionItemControlPlan> items;
};

// The towers that encode the prompt's items, null where it was loaded without one.
[[nodiscard]] VisionControlPlan plan_vision_control(const PreparedPromptData& prompt,
                                                    const VisionConfig* vision,
                                                    const whisper::Config* audio);

[[nodiscard]] inline VisionControlPlan plan_vision_control(const PreparedPromptData& prompt,
                                                           const VisionConfig& vision) {
    return plan_vision_control(prompt, &vision, nullptr);
}

// The values of one patch of a picture, or of one mel frame, of an item of `modality`.
[[nodiscard]] std::uint64_t item_features(const Config& config, PromptModality modality);

[[nodiscard]] VisionControl build_vision_control(const PreparedPromptData& prompt,
                                                 const VisionControlPlan& plan,
                                                 std::uint32_t prepared_item_begin);

// Only materialize the controls the next execution round will actually use.
struct VisionControlRound {
    std::uint32_t begin = 0;
    std::uint32_t end   = 0;
    std::uint32_t ready = 0;
};

[[nodiscard]] VisionControlRound select_vision_round(const VisionControlPlan& plan,
                                                     std::uint32_t position,
                                                     std::uint32_t max_merged_tokens,
                                                     std::uint32_t prompt_tokens);
[[nodiscard]] VisionControl build_vision_control(const PreparedPromptData& prompt,
                                                 const VisionControlPlan& plan, std::uint32_t begin,
                                                 std::uint32_t end);

} // namespace ninfer::models::qwen3_5
