#include "models/whisper/encoder.h"

#include "core/device.h"
#include "core/layout.h"
#include "core/nvtx.h"
#include "ninfer/ops/add_bias.h"
#include "ninfer/ops/conv1d.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/mean_pool_columns.h"
#include "ninfer/ops/relu.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/softmax_attention.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace ninfer::models::whisper {
namespace {

using Linear = ops::SingleProjectionWeight;

constexpr std::size_t kAlignment = 256;
constexpr ops::Conv1dOptions kFirstConvolution{.stride = 1, .pad_left = 1, .pad_right = 1};
constexpr ops::Conv1dOptions kSecondConvolution{.stride = 2, .pad_left = 1, .pad_right = 1};

// The regions of one call. Phases that never overlap in time share memory.
struct Layout {
    TensorRegion x; // the residual; the projector's output takes its place at the end
    TensorRegion mel, convolved;
    TensorRegion qkv, normed, attended, projected;
    LayoutRegion qkv_scratch, output_scratch;
    TensorRegion up, down;
    LayoutRegion up_scratch, down_scratch;
    TensorRegion last, hidden, spoken;
    LayoutRegion first_scratch, second_scratch;
    std::size_t floor = 0, bytes = 0;
};

Layout layout_of(const Config& config, const Parameters& parameters, std::uint32_t mel_frames) {
    const auto frames = static_cast<std::int32_t>(mel_frames);
    const auto t      = static_cast<std::int32_t>(Config::encoder_frames(mel_frames));
    if (frames <= 0 || mel_frames > config.window_frames() || config.tokens(mel_frames) == 0) {
        throw std::invalid_argument("the sound's mel frames do not fit the encoder's window");
    }
    const auto h     = static_cast<std::int32_t>(config.hidden_size);
    const auto out_h = static_cast<std::int32_t>(config.output_hidden);
    LayoutBuilder builder;
    const auto tensor = [&](std::int32_t rows, std::int32_t columns, const char* label) {
        return builder.add_tensor(DType::BF16, {rows, columns}, kAlignment, label);
    };
    // A borrowed WorkspaceArena needs backing even when the Op takes none.
    const auto scratch = [&](auto&& projection, const char* label) {
        std::size_t bytes = 1;
        const auto take   = [&](const Linear& p) {
            bytes = std::max(bytes, ops::linear_workspace_capacity_bytes(
                                        p.weight.qtype, p.weight.n, p.weight.k, p.policy, t, t));
        };
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(projection)>, Linear>) {
            take(projection);
        } else {
            for (const TowerBlock& layer : parameters.layers) { take(layer.*projection); }
        }
        auto scope = builder.scope();
        return builder.add(bytes, kAlignment, label);
    };
    Layout out;
    out.x      = tensor(std::max(h, out_h), t, "encoder residual");
    out.floor  = out.x.region.offset + out.x.region.bytes;
    out.spoken = out.x;
    out.spoken.shape = {out_h, t, 1, 1};
    out.x.shape      = {h, t, 1, 1};
    {
        auto scope    = builder.scope();
        out.mel       = tensor(static_cast<std::int32_t>(config.mel_bins), frames, "mel frames");
        out.convolved = tensor(h, frames, "first convolution");
    }
    {
        auto scope         = builder.scope();
        out.qkv            = tensor(3 * h, t, "attention QKV");
        out.normed         = tensor(h, t, "attention norm");
        out.attended       = out.normed;
        out.projected      = out.qkv;
        out.projected.shape = {h, t, 1, 1};
        out.qkv_scratch    = scratch(&TowerBlock::qkv, "QKV scratch");
        out.output_scratch = scratch(&TowerBlock::output, "attention output scratch");
    }
    {
        auto scope       = builder.scope();
        out.up           = tensor(static_cast<std::int32_t>(config.intermediate_size), t, "MLP up");
        out.down         = tensor(h, t, "MLP norm and down");
        out.up_scratch   = scratch(&TowerBlock::fc1, "MLP up scratch");
        out.down_scratch = scratch(&TowerBlock::fc2, "MLP down scratch");
    }
    {
        auto scope         = builder.scope();
        out.last           = tensor(h, t, "final norm");
        out.hidden         = tensor(out_h, t, "projector hidden");
        out.first_scratch  = scratch(parameters.projector1, "projector first scratch");
        out.second_scratch = scratch(parameters.projector2, "projector second scratch");
    }
    out.bytes = builder.finish(1, "audio encoder workspace");
    // A region whose shape became narrower keeps its extent.
    for (TensorRegion* region : {&out.x, &out.spoken, &out.projected}) {
        region->region.bytes = Tensor(nullptr, DType::BF16, {region->shape[0], t}).bytes();
    }
    return out;
}

} // namespace

std::size_t Encoder::workspace_bytes(const Config& config, const Parameters& parameters,
                                     std::uint32_t mel_frames) {
    return layout_of(config, parameters, mel_frames).bytes;
}

std::size_t Encoder::output_floor_bytes(const Config& config, std::uint32_t mel_frames) {
    return std::size_t{2} * std::max(config.hidden_size, config.output_hidden) *
           Config::encoder_frames(mel_frames);
}

void Encoder::encode(std::span<const std::uint16_t> mel, Tensor& output, DeviceSpan workspace,
                     cudaStream_t stream, WeightArrival* arrival) const {
    if (mel.empty() || mel.size() % config_.mel_bins != 0 ||
        mel.size() / config_.mel_bins > config_.window_frames()) {
        throw std::invalid_argument("the mel frames do not fit the encoder's window");
    }
    const auto frames   = static_cast<std::uint32_t>(mel.size() / config_.mel_bins);
    const Layout layout = layout_of(config_, parameters_, frames);
    const auto tokens   = static_cast<std::int32_t>(config_.tokens(frames));
    if (workspace.data == nullptr || workspace.bytes < layout.bytes) {
        throw std::invalid_argument("the audio encoder's workspace is too small");
    }
    if (output.dtype != DType::BF16 || !output.is_contiguous() || output.data == nullptr ||
        output.ne[0] != static_cast<std::int32_t>(config_.output_hidden) ||
        output.ne[1] != tokens || output.ne[2] != 1 || output.ne[3] != 1) {
        throw std::invalid_argument("the audio encoder's output must be contiguous BF16 [H,tokens]");
    }
    nvtx::ScopedRange range(nvtx::Name::AudioEncode, nvtx::Category::Audio, frames);

    const auto project = [&](const Tensor& in, const Linear& p, const Tensor& bias, Tensor& out,
                             const LayoutRegion& region) {
        WorkspaceArena scratch(region.bind(workspace));
        ops::linear(in, p.weight, out, p.policy, scratch, stream);
        ops::add_bias(bias, out, stream);
    };
    const auto norm = [&](const Tensor& in, const TowerNorm& p, Tensor& out) {
        ops::layer_norm(in, p.weight, p.bias, config_.norm_epsilon, out, stream);
    };
    Tensor x     = layout.x.bind(workspace);
    const auto t = x.ne[1];
    {
        Tensor input = layout.mel.bind(workspace), convolved = layout.convolved.bind(workspace);
        CUDA_CHECK(cudaMemcpyAsync(input.data, mel.data(), input.bytes(), cudaMemcpyHostToDevice,
                                   stream));
        if (arrival != nullptr) { arrival->stem(stream); }
        ops::conv1d(input, parameters_.conv1, parameters_.conv1_bias, convolved, kFirstConvolution,
                    stream);
        ops::gelu(convolved, ops::GeluMode::Exact, stream);
        ops::conv1d(convolved, parameters_.conv2, parameters_.conv2_bias, x, kSecondConvolution,
                    stream);
        ops::gelu(x, ops::GeluMode::Exact, stream);
        ops::residual_add(parameters_.positions.slice(1, 0, t), x, stream);
    }
    const auto heads    = static_cast<std::int32_t>(config_.num_heads);
    const auto head_dim = static_cast<std::int32_t>(config_.hidden_size) / heads;
    for (std::uint32_t index = 0; index < parameters_.layers.size(); ++index) {
        const TowerBlock& block = parameters_.layers[index];
        if (arrival != nullptr) { arrival->layer(index, stream); }
        {
            Tensor normed = layout.normed.bind(workspace), qkv = layout.qkv.bind(workspace);
            norm(x, block.norm1, normed);
            project(normed, block.qkv, block.qkv_bias, qkv, layout.qkv_scratch);
            // Q, K and V of a frame are consecutive; each keeps the fused rows' stride.
            const auto part = [&](std::int64_t which) {
                Tensor out(static_cast<std::byte*>(qkv.data) + which * x.nb[1], DType::BF16,
                           {head_dim, heads, t});
                out.nb[2] = qkv.nb[1];
                return out;
            };
            Tensor attended    = layout.attended.bind(workspace);
            Tensor by_head     = attended.view({head_dim, heads, t});
            ops::block_causal_softmax_attention(
                part(0), part(1), part(2), {head_dim, heads, heads},
                static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim))),
                static_cast<std::int32_t>(config_.block_frames), 0, by_head, stream);
            Tensor projected = layout.projected.bind(workspace);
            project(attended, block.output, block.output_bias, projected, layout.output_scratch);
            ops::residual_add(projected, x, stream);
        }
        Tensor down = layout.down.bind(workspace), up = layout.up.bind(workspace);
        norm(x, block.norm2, down);
        project(down, block.fc1, block.fc1_bias, up, layout.up_scratch);
        ops::gelu(up, ops::GeluMode::Exact, stream);
        project(up, block.fc2, block.fc2_bias, down, layout.down_scratch);
        ops::residual_add(down, x, stream);
    }
    if (arrival != nullptr) { arrival->head(stream); }
    Tensor last = layout.last.bind(workspace), hidden = layout.hidden.bind(workspace);
    norm(x, parameters_.final_norm, last);
    project(last, parameters_.projector1, parameters_.projector1_bias, hidden,
            layout.first_scratch);
    ops::relu(hidden, stream);
    Tensor spoken = layout.spoken.bind(workspace);
    project(hidden, parameters_.projector2, parameters_.projector2_bias, spoken,
            layout.second_scratch);
    const auto pool = static_cast<std::int32_t>(config_.pool);
    ops::mean_pool_columns(spoken.slice(1, 0, tokens * pool), pool, output, stream);
}

} // namespace ninfer::models::whisper
