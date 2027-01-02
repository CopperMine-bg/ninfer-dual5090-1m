#pragma once

#include "models/qwen3_5/program/internal.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/qwen3_5/execution/vision_cpu.h"
#include "models/qwen3_5/execution/vision_overlay.h"
#include "models/qwen3_5/program/vision_control.h"
#include "models/qwen3_5/program/vision_embedding_key.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/vision_prefill.h"
#include "runtime/prefix_cache/tap_planner.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_5::execution {

using detail::VisionWorkspacePlan;
using detail::VisionPrefillPlan;
using detail::VisionUseSpan;

struct VisionItemView {
    std::span<const std::uint16_t> patches;
    const qwen3_5::VisionItemControl* control = nullptr;
};

class VisionContext {
public:
    VisionContext(DeviceContext& device, const execution::Parameters& parameters);
    // Explicit operands on an explicit compute stream: an overlay window binds parameters rebased
    // onto its borrowed staging and may encode on the Vision stream beside other lanes' decode.
    VisionContext(DeviceContext& device, const VisionConfig& config,
                  const VisionParameters& parameters, cudaStream_t stream);

    [[nodiscard]] static std::size_t workspace_bytes(const VisionConfig& config,
                                                     const VisionParameters& parameters,
                                                     std::size_t patches, std::size_t merged_tokens,
                                                     const VisionWorkspacePlan& plan);
    [[nodiscard]] static VisionWorkspacePlan plan_workspace(const VisionConfig& config,
                                                            const VisionParameters& parameters,
                                                            std::uint32_t max_merged_tokens,
                                                            std::size_t general_capacity_bytes);

    [[nodiscard]] const VisionConfig& config() const noexcept { return config_; }

    [[nodiscard]] static Tensor bind_output(DeviceSpan backing, const VisionWorkspacePlan& plan,
                                            std::size_t merged_tokens);
    // weight_stream, when given, gates each stage on its streamed upload (overlay window).
    void encode(const VisionItemView& item, Tensor& output, DeviceSpan backing,
                const VisionWorkspacePlan& plan, VisionWeightStream* weight_stream = nullptr) const;

private:
    DeviceContext& ctx_;
    const VisionConfig& config_;
    const VisionParameters& parameters_;
    cudaStream_t stream_ = nullptr;
};

// One workspace for the items of every loaded tower: pictures of at most `max_merged_tokens` prompt
// positions and whole windows of sound. The handoff lies past general_capacity_bytes.
[[nodiscard]] VisionWorkspacePlan plan_media_workspace(const Parameters& parameters,
                                                       std::uint32_t max_merged_tokens,
                                                       std::size_t general_capacity_bytes);
// The workspace of one window of sound of `mel_frames`, its handoff likewise.
[[nodiscard]] VisionWorkspacePlan plan_audio_workspace(const whisper::Config& config,
                                                       const whisper::Parameters& parameters,
                                                       std::uint32_t mel_frames,
                                                       std::size_t general_capacity_bytes);
// Encodes one item of sound into `output`, the handoff of `plan` (VisionContext::bind_output).
// weight_stream, when given, brings the tower's weights as the encoder reaches them.
void encode_audio(const whisper::Config& config, const whisper::Parameters& parameters,
                  std::span<const std::uint16_t> mel, Tensor& output, DeviceSpan backing,
                  const VisionWorkspacePlan& plan, cudaStream_t stream,
                  VisionWeightStream* weight_stream = nullptr);

// CPU residency: no device encode scratch; the plan carries the merged-embedding extent a host
// result may reach.
[[nodiscard]] VisionWorkspacePlan plan_cpu_vision_workspace(std::int32_t output_hidden,
                                                            std::uint32_t max_merged_tokens);

struct VisionChunk {
    std::int32_t length                       = 0;
    const qwen3_5::VisionItemControl* control = nullptr;
    // Resident residency: the item's device handoff [output_hidden, merged].
    Tensor embeddings;
    // Overlay residency: the item's pinned BF16 embeddings; prefill stages the columns it uses.
    std::span<const std::byte> host_embeddings;
};

class VisionPrefillSession {
public:
    VisionPrefillSession(DeviceContext& device, const execution::Parameters& parameters,
                         DeviceSpan workspace, const VisionWorkspacePlan& workspace_plan,
                         qwen3_5::PreparedPromptData& prompt, const VisionPrefillPlan& plan,
                         std::size_t& handoff_peak_bytes);
    // Overlay residency: items are encoded inside windows brokered by the Program. The bridge
    // staging holds the one visual column an MTP bridge composes outside a prefill chunk.
    VisionPrefillSession(DeviceContext& device, const execution::Parameters& parameters,
                         const VisionWorkspacePlan& window_plan,
                         qwen3_5::PreparedPromptData& prompt, const VisionPrefillPlan& plan,
                         std::size_t& handoff_peak_bytes, VisionResidencyBroker& broker,
                         PinnedResultPool::Handle result, DeviceSpan bridge_staging);
    // CPU residency: items are encoded on CPU threads, the next one beside other lanes' decode, and
    // staged from host memory like overlay results.
    VisionPrefillSession(DeviceContext& device, const execution::Parameters& parameters,
                         const VisionWorkspacePlan& cpu_plan, qwen3_5::PreparedPromptData& prompt,
                         const VisionPrefillPlan& plan, std::size_t& handoff_peak_bytes,
                         DeviceSpan bridge_staging);
    ~VisionPrefillSession();

    // Takes the embeddings of items the cache holds from there and gives it those the session
    // encodes. Before the first item is submitted or prepared.
    void reuse_embeddings(const VisionEmbeddings& embeddings) { embeddings_ = embeddings; }

    // The chunk ends where the next item begins, or at the last whole piece before it.
    [[nodiscard]] std::uint32_t chunk_end(std::uint32_t begin, std::uint32_t end,
                                          runtime::prefix_cache::PieceGrid pieces) const {
        return detail::vision_chunk_end(std::span(plan_.uses).subspan(next_use_), begin, end, pieces);
    }

    [[nodiscard]] VisionChunk prepare_chunk(std::uint32_t begin, std::uint32_t nominal_length,
                                            runtime::prefix_cache::PieceGrid pieces = {});
    // Whether prepare_chunk of these tokens holds a media item's columns, and so its encode.
    [[nodiscard]] bool touches_item(std::uint32_t begin,
                                    std::uint32_t nominal_length) const noexcept;
    // One visual column of an encoded chunk on the device, for an MTP bridge.
    [[nodiscard]] Tensor bridge_column(const VisionChunk& chunk, std::int32_t column);
    // Overlay residency: starts the encode of the next item ahead of its prefill unit so its window
    // overlaps other lanes' decode. A no-op when a window is open, the item is already active, free
    // KV cannot fund the window or the residency is resident; the synchronous path then stands.
    void submit_next_item();
    // True while a submitted item is still encoding: the lane must not be given a prefill unit.
    [[nodiscard]] bool vision_pending() const;
    [[nodiscard]] VisionOverlayWindowStats overlay_stats() const noexcept;
    void release_encoded_media_payloads() noexcept;
    void retire_handoff() noexcept;
    [[nodiscard]] double elapsed_seconds() const;

    [[nodiscard]] std::size_t active_handoff_bytes() const noexcept {
        return active_handoff_bytes_;
    }

private:
    void validate_plan() const;
    void encode_resident(const PreparedMediaPayload& payload,
                         const qwen3_5::VisionItemControl& control, Tensor& output);
    void submit_cpu_item(std::size_t use_index);
    [[nodiscard]] runtime::VisionEmbeddingKey embedding_key(const VisionUseSpan& use) const;
    [[nodiscard]] runtime::VisionEmbeddingLease kept_embeddings(const VisionUseSpan& use) const;
    void keep_embeddings(const VisionUseSpan& use, std::span<const std::byte> encoded);
    // The rows of an encode that later items take too, and those of it that `control` takes.
    [[nodiscard]] bool holds(const qwen3_5::VisionItemControl& control) const noexcept;
    void hold(const qwen3_5::VisionItemControl& control, std::span<const std::byte> encoded);
    [[nodiscard]] std::span<const std::byte>
    own_rows(const qwen3_5::VisionItemControl& control, std::span<const std::byte> encoded) const;

    DeviceContext& device_;
    const execution::Parameters& parameters_;
    DeviceSpan workspace_;
    const VisionWorkspacePlan& workspace_plan_;
    qwen3_5::PreparedPromptData& prompt_;
    const VisionPrefillPlan& plan_;
    std::size_t& handoff_peak_bytes_;
    std::optional<VisionContext> context_;
    std::unique_ptr<VisionOverlaySession> overlay_;
    std::unique_ptr<CpuVisionSession> cpu_;
    DeviceSpan bridge_staging_;
    std::span<const std::byte> host_result_;
    std::vector<std::byte> held_rows_;
    std::optional<std::size_t> held_patches_; // The first patch of their encode
    VisionEmbeddings embeddings_;
    // The cached embeddings of the active item and of the submitted one, empty for encoded ones.
    runtime::VisionEmbeddingLease active_lease_, submitted_lease_;
    std::size_t next_use_ = 0;
    std::optional<std::uint32_t> active_item_;
    std::optional<std::uint32_t> submitted_item_;
    // End of the last prepared chunk and of the active item's span, for the CPU look-ahead.
    std::uint32_t prepared_end_       = 0;
    std::uint32_t active_use_end_     = 0;
    std::size_t active_handoff_bytes_ = 0;
    std::vector<std::uint32_t> encoded_payloads_pending_release_;
    std::vector<CudaEventTimer> timers_;
};

} // namespace ninfer::models::qwen3_5::execution
