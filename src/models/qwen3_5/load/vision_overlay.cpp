#include "models/qwen3_5/load/bindings.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ninfer::models::qwen3_5::loading {
namespace {

// Eviction ladder: a higher rank sits nearer the arena end and is borrowed first. Only the
// endpoint weights and the loaded speculative component are ranked, so the decoder layers are
// never touched. A ternary token table and output head are small enough that the drafter's
// adapter has to make up an encode window.
constexpr std::uint32_t kEvictRankDraft        = 300;
constexpr std::uint32_t kEvictRankMtp          = 400;
constexpr std::uint32_t kEvictRankProposalHead = 500;
constexpr std::uint32_t kEvictRankEmbedding    = 600;
constexpr std::uint32_t kEvictRankOutputHead   = 700;

constexpr std::size_t kStagingAlignment = 256;

std::size_t staging_align(std::size_t bytes) {
    return (bytes + kStagingAlignment - 1) / kStagingAlignment * kStagingAlignment;
}

// Pinned extent covering exactly the parents of one group. No foreign pinned parent may fall
// inside it, so uploading the extent stages the group and nothing else.
PinnedRange group_range(std::span<const WeightId> group, std::span<const BoundWeight> bound,
                        std::span<const std::byte> block) {
    const auto* const base = block.data();
    std::size_t begin      = std::numeric_limits<std::size_t>::max();
    std::size_t end        = 0;
    std::vector<const WeightParent*> members;
    for (const WeightId id : group) {
        for (const WeightRegion& part : bound[id.index].view.parts) {
            const auto* data = part.parent->data;
            if (data < base || data + part.parent->geometry.bytes > base + block.size()) {
                throw std::logic_error(bound[id.index].name +
                                       ": a tower's overlay weight is outside the pinned block");
            }
            const auto offset = static_cast<std::size_t>(data - base);
            begin             = std::min(begin, offset);
            end = std::max(end, offset + static_cast<std::size_t>(part.parent->geometry.bytes));
            members.push_back(part.parent);
        }
    }
    if (members.empty() || end <= begin) {
        throw std::logic_error("a tower's overlay group has no pinned weights");
    }
    for (const BoundWeight& weight : bound) {
        for (const WeightRegion& part : weight.view.parts) {
            const auto* data = part.parent->data;
            if (data < base || data >= base + block.size() ||
                std::find(members.begin(), members.end(), part.parent) != members.end()) {
                continue;
            }
            const auto offset = static_cast<std::size_t>(data - base);
            if (offset < end && offset + part.parent->geometry.bytes > begin) {
                throw std::logic_error("a tower's overlay group interleaves with " + weight.name);
            }
        }
    }
    return {begin, end - begin};
}

void add_block(VisionOverlayLayout& out, const VisionBlockWeights& layer,
               std::span<const BoundWeight> bound, std::span<const std::byte> pinned_block) {
    const std::array group{layer.norm1.weight, layer.norm1.bias, layer.norm2.weight,
                           layer.norm2.bias,   layer.query,      layer.key,
                           layer.value,        layer.query_bias, layer.key_bias,
                           layer.value_bias,   layer.output,     layer.output_bias,
                           layer.fc1,          layer.fc1_bias,   layer.fc2,
                           layer.fc2_bias};
    out.layers.push_back(group_range(group, bound, pinned_block));
    out.slot_bytes = std::max(out.slot_bytes, out.layers.back().bytes);
}

void finish_layout(VisionOverlayLayout& out) {
    out.staging_bytes = staging_align(out.prelude.bytes) + staging_align(out.merger.bytes) +
                        2 * staging_align(out.slot_bytes);
}

} // namespace

void apply_vision_overlay_placement(Bindings& bindings, const ModelWeights& weights,
                                    std::pair<std::size_t, std::size_t> mtp_parameters,
                                    std::pair<std::size_t, std::size_t> draft_parameters) {
    // A window borrows device memory only: DFlash2's selector codebooks, disk experts and a host
    // embedding hold none.
    const auto evict = [&](WeightId id, std::uint32_t rank) {
        if (bindings.at(id).reference.residency == artifact::Residency::Device) {
            bindings.evict(id, rank);
        }
    };
    for (std::size_t index = draft_parameters.first; index < draft_parameters.second; ++index) {
        evict(WeightId{index}, kEvictRankDraft);
    }
    for (std::size_t index = mtp_parameters.first; index < mtp_parameters.second; ++index) {
        evict(WeightId{index}, kEvictRankMtp);
    }
    // A proposal read from the head's rows goes with the head.
    if (weights.proposal && !weights.proposal->head_rows) {
        bindings.evict(weights.proposal->head, kEvictRankProposalHead);
    }
    evict(weights.text.token_embedding, kEvictRankEmbedding);
    bindings.evict(weights.text.output_head, kEvictRankOutputHead);
}

VisionOverlayLayout vision_overlay_layout(const VisionWeights& weights,
                                          std::span<const BoundWeight> bound,
                                          std::span<const std::byte> pinned_block) {
    VisionOverlayLayout out;
    const std::array prelude{weights.patch_embedding, weights.patch_embedding_bias,
                             weights.position_embedding};
    out.prelude = group_range(prelude, bound, pinned_block);
    out.layers.reserve(weights.layers.size() + 1);
    const auto add = [&](const VisionBlockWeights& layer) { add_block(out, layer, bound, pinned_block); };
    for (std::size_t index = 0; index < weights.layers.size(); ++index) {
        add(weights.layers[index]);
        if (weights.window_merger && index == weights.window_merger->after_layer) {
            add(weights.window_merger->block);
        }
    }
    std::vector<WeightId> merger{weights.merger_norm.weight, weights.merger_norm.bias,
                                 weights.merger_fc1,         weights.merger_fc1_bias,
                                 weights.merger_fc2,         weights.merger_fc2_bias};
    if (weights.post_norm) {
        merger.insert(merger.end(), {weights.post_norm->weight, weights.post_norm->bias});
    }
    out.merger = group_range(merger, bound, pinned_block);
    finish_layout(out);
    return out;
}

VisionOverlayLayout audio_overlay_layout(const AudioWeights& weights,
                                         std::span<const BoundWeight> bound,
                                         std::span<const std::byte> pinned_block) {
    VisionOverlayLayout out;
    const std::array prelude{weights.conv1, weights.conv1_bias, weights.conv2, weights.conv2_bias,
                             weights.positions};
    out.prelude = group_range(prelude, bound, pinned_block);
    out.layers.reserve(weights.layers.size());
    for (const VisionBlockWeights& layer : weights.layers) {
        add_block(out, layer, bound, pinned_block);
    }
    const std::array projector{weights.final_norm.weight, weights.final_norm.bias,
                               weights.projector1,        weights.projector1_bias,
                               weights.projector2,        weights.projector2_bias};
    out.merger = group_range(projector, bound, pinned_block);
    finish_layout(out);
    return out;
}

} // namespace ninfer::models::qwen3_5::loading
