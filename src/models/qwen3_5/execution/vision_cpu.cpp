#include "models/qwen3_5/execution/vision_cpu.h"

#include "models/tower_cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen3_5::execution {
namespace {

using namespace tower_cpu;

constexpr float kNormEpsilon = 1.0e-6F;

// The two-axis rotary schedule of the Qwen3.5 towers. A head of width R rotates R/2 pairs, the
// first half by the patch row and the rest by its column, at 10000^(-i/P) for i = pair % P and
// P = R/4: the device kernel's constant tables (ops/kernel/rope.cuh), so both encoders rotate by
// the same angles.
std::vector<float> rope_inverse_frequency(std::int32_t axis_pairs) {
    std::vector<float> out(static_cast<std::size_t>(axis_pairs));
    for (std::int32_t i = 0; i < axis_pairs; ++i) {
        out[static_cast<std::size_t>(i)] =
            static_cast<float>(std::pow(10'000.0, -static_cast<double>(i) / axis_pairs));
    }
    return out;
}

// Rotates the query and key rows of every head in place: element i of a head of width R pairs with
// i + R/2, by the patch row for i < R/4 and by its column otherwise.
void rope(Matrix& qkv, std::int32_t hidden, std::int32_t heads,
          const std::vector<std::int32_t>& ids, Team& team) {
    const std::int32_t tokens     = qkv.cols;
    const std::int32_t head_dim   = hidden / heads;
    const std::int32_t pairs      = head_dim / 2;
    const std::int32_t axis_pairs = head_dim / 4;
    const auto frequencies        = rope_inverse_frequency(axis_pairs);
    std::vector<float> cosine(static_cast<std::size_t>(pairs) * tokens);
    std::vector<float> sine(cosine.size());
    for (std::int32_t pair = 0; pair < pairs; ++pair) {
        const std::int32_t axis = pair / axis_pairs;
        const float frequency   = frequencies[static_cast<std::size_t>(pair % axis_pairs)];
        for (std::int32_t t = 0; t < tokens; ++t) {
            const float angle =
                static_cast<float>(ids[static_cast<std::size_t>(axis) * tokens + t]) * frequency;
            cosine[static_cast<std::size_t>(pair) * tokens + t] = std::cos(angle);
            sine[static_cast<std::size_t>(pair) * tokens + t]   = std::sin(angle);
        }
    }
    // Queries occupy rows [0, hidden) and keys [hidden, 2 * hidden).
    team.run(static_cast<std::size_t>(2 * heads), 1, [&](std::size_t begin, std::size_t end) {
        for (auto head = static_cast<std::int32_t>(begin); head < static_cast<std::int32_t>(end);
             ++head) {
            const std::int32_t base = (head / heads) * hidden + (head % heads) * head_dim;
            for (std::int32_t pair = 0; pair < pairs; ++pair) {
                float* first         = qkv.row(base + pair);
                float* second        = qkv.row(base + pair + pairs);
                const float* cosines = cosine.data() + static_cast<std::size_t>(pair) * tokens;
                const float* sines   = sine.data() + static_cast<std::size_t>(pair) * tokens;
                for (std::int32_t t = 0; t < tokens; ++t) {
                    const float a = first[t];
                    const float b = second[t];
                    first[t]      = a * cosines[t] - b * sines[t];
                    second[t]     = b * cosines[t] + a * sines[t];
                }
            }
        }
    });
}

} // namespace

std::vector<std::uint16_t> encode_vision_on_cpu(const CpuVisionWeights& weights,
                                                std::span<const std::uint16_t> patches,
                                                const VisionItemControl& control, unsigned threads,
                                                const std::atomic<bool>* cancelled) {
    const auto count   = static_cast<std::int32_t>(control.patch_count);
    const auto merged  = static_cast<std::int32_t>(control.merged_count);
    const auto hidden  = weights.hidden;
    std::int32_t segment = control.segment_length;
    if (count <= 0 || merged <= 0 || count != merged * weights.patches_per_token() ||
        segment <= 0 || count % segment != 0 || segment % weights.patches_per_token() != 0 ||
        patches.size() != static_cast<std::size_t>(count) * weights.patch_width ||
        control.position_ids.size() != static_cast<std::size_t>(count) * 2 ||
        control.position_table_indices.size() != static_cast<std::size_t>(count) * 4 ||
        control.position_table_weights.size() != static_cast<std::size_t>(count) * 4) {
        throw std::invalid_argument("CPU Vision item does not match its control");
    }
    Team team(threads != 0 ? threads : std::max(1U, std::thread::hardware_concurrency()));
    const auto stop = [&] { return cancelled != nullptr && cancelled->load(); };

    Matrix input = read_rows(patches, weights.patch_width, team);
    Matrix x(hidden, count);
    linear(weights.patch_embedding, weights.patch_embedding_bias, hidden, input, x, team);
    input = {};
    team.run(static_cast<std::size_t>(hidden), 16, [&](std::size_t begin, std::size_t end) {
        for (std::size_t h = begin; h < end; ++h) {
            float* xs = x.row(static_cast<std::int32_t>(h));
            for (std::int32_t p = 0; p < count; ++p) {
                float sum = 0.0F;
                for (int corner = 0; corner < 4; ++corner) {
                    const std::int32_t index = control.position_table_indices[p * 4 + corner];
                    if (index >= 0 && index < weights.position_rows) {
                        sum +=
                            weights
                                .position_embedding[static_cast<std::size_t>(index) * hidden + h] *
                            control.position_table_weights[p * 4 + corner];
                    }
                }
                xs[p] += sum;
            }
        }
    });

    Matrix normed(hidden, count);
    Matrix qkv(3 * hidden, count);
    Matrix attended(hidden, count);
    Matrix projected(hidden, count);
    Matrix up(weights.intermediate, count);
    const auto add_attention = [&](const CpuVisionWeights::Layer& layer, std::int32_t length) {
        layer_norm(x, layer.norm1_weight, layer.norm1_bias, kNormEpsilon, normed, team);
        linear(layer.qkv, layer.qkv_bias, 3 * hidden, normed, qkv, team);
        if (weights.rotary) { rope(qkv, hidden, weights.heads, control.position_ids, team); }
        attention(qkv, hidden, weights.heads, segment_regions(qkv.cols, length), attended, team);
        linear(layer.output, layer.output_bias, hidden, attended, projected, team);
        add_into(x, projected, team);
    };
    // Consecutive patches form a square, as consecutive squares form a prompt position, so neither
    // merge moves a column.
    const auto merge_windows = [&](const CpuVisionWeights::WindowMerger& window) {
        constexpr std::int32_t group         = CpuVisionWeights::kWindowPatches;
        const CpuVisionWeights::Layer& block = window.block;
        add_attention(block, group);
        const std::int32_t squares = x.cols / group;
        const Matrix mean          = mean_columns(x, group);
        const Matrix gathered      = gather(x, group);
        Matrix square(gathered.rows, squares);
        layer_norm(gathered, block.norm2_weight, block.norm2_bias, kNormEpsilon, square, team);
        Matrix wide(window.intermediate, squares);
        linear(block.fc1, block.fc1_bias, window.intermediate, square, wide, team);
        gelu_tanh(wide, team);
        x = Matrix(hidden, squares);
        linear(block.fc2, block.fc2_bias, hidden, wide, x, team);
        add_into(x, mean, team);
        normed    = Matrix(hidden, squares);
        qkv       = Matrix(3 * hidden, squares);
        attended  = Matrix(hidden, squares);
        projected = Matrix(hidden, squares);
        up        = Matrix(weights.intermediate, squares);
        segment /= group;
    };
    for (std::size_t index = 0; index < weights.layers.size(); ++index) {
        const CpuVisionWeights::Layer& layer = weights.layers[index];
        if (stop()) { return {}; }
        add_attention(layer, segment);
        layer_norm(x, layer.norm2_weight, layer.norm2_bias, kNormEpsilon, normed, team);
        linear(layer.fc1, layer.fc1_bias, weights.intermediate, normed, up, team);
        gelu_tanh(up, team);
        linear(layer.fc2, layer.fc2_bias, hidden, up, projected, team);
        add_into(x, projected, team);
        if (weights.window_merger &&
            index == static_cast<std::size_t>(weights.window_merger->after_layer)) {
            merge_windows(*weights.window_merger);
        }
    }
    if (stop()) { return {}; }

    if (weights.window_merger) {
        layer_norm(x, weights.post_norm_weight, weights.post_norm_bias, kNormEpsilon, normed, team);
    } else {
        layer_norm(x, weights.merger_norm_weight, weights.merger_norm_bias, kNormEpsilon, normed, team);
    }
    // The merger reads merge_unit consecutive columns' features as one prompt position's.
    Matrix gathered = gather(normed, weights.merge_unit);
    if (weights.window_merger) {
        Matrix square(gathered.rows, gathered.cols);
        layer_norm(gathered, weights.merger_norm_weight, weights.merger_norm_bias, kNormEpsilon, square, team);
        gathered = std::move(square);
    }
    Matrix merger_hidden(weights.merger_width(), merged);
    linear(weights.merger_fc1, weights.merger_fc1_bias, weights.merger_width(), gathered,
           merger_hidden, team);
    gelu_exact(merger_hidden, team);
    Matrix result(weights.output_hidden, merged);
    linear(weights.merger_fc2, weights.merger_fc2_bias, weights.output_hidden, merger_hidden,
           result, team);

    return write_rows(result);
}

CpuVisionSession::CpuVisionSession(std::shared_ptr<const CpuVisionWeights> vision,
                                   std::shared_ptr<const whisper::CpuWeights> audio)
    : vision_(std::move(vision)), audio_(std::move(audio)) {}

CpuVisionSession::~CpuVisionSession() {
    if (worker_.joinable()) {
        cancelled_.store(true, std::memory_order_release);
        worker_.join();
    }
}

void CpuVisionSession::submit_item(std::shared_ptr<const PreparedMediaPayload> payload,
                                   const VisionItemControl& control) {
    if (worker_.joinable()) { throw std::logic_error("CPU Vision item is already in flight"); }
    if (!payload) { throw std::invalid_argument("CPU Vision item has no patches"); }
    const bool sound = control.modality == PromptModality::Audio;
    if (sound ? audio_ == nullptr : vision_ == nullptr) {
        throw std::invalid_argument("a CPU encode session without the item's tower");
    }
    finished_.store(false, std::memory_order_relaxed);
    error_ = nullptr;
    slot_ ^= 1U;
    worker_ = std::thread([this, sound, payload = std::move(payload), control, slot = slot_] {
        try {
            const std::lock_guard turn(encode_turn());
            const auto started = std::chrono::steady_clock::now();
            results_[slot] =
                sound ? whisper::encode_on_cpu(*audio_, payload->span(), 0, &cancelled_)
                      : encode_vision_on_cpu(*vision_, payload->span(), control, 0, &cancelled_);
            worker_seconds_ =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        } catch (...) { error_ = std::current_exception(); }
        finished_.store(true, std::memory_order_release);
    });
}

std::span<const std::byte> CpuVisionSession::complete_item() {
    if (!worker_.joinable()) { throw std::logic_error("no CPU Vision item is in flight"); }
    worker_.join();
    if (error_) { std::rethrow_exception(std::exchange(error_, nullptr)); }
    encode_seconds_ += worker_seconds_;
    return std::as_bytes(std::span<const std::uint16_t>(results_[slot_]));
}

std::span<const std::byte>
CpuVisionSession::encode_item(std::shared_ptr<const PreparedMediaPayload> payload,
                              const VisionItemControl& control) {
    submit_item(std::move(payload), control);
    return complete_item();
}

} // namespace ninfer::models::qwen3_5::execution
