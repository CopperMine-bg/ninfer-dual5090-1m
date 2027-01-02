#pragma once

// Whisper's audio encoder as a tower over log-mel frames: two convolutions, learned positions,
// pre-norm blocks whose attention sees whole blocks of the past, and a projector that averages the
// columns of each `pool` frames into one prompt position.

#include "core/qtype.h"

#include <cstdint>

namespace ninfer::models::whisper {

struct Config {
    std::uint32_t mel_bins          = 0;
    std::uint32_t hidden_size       = 0;
    std::uint32_t intermediate_size = 0;
    std::uint32_t num_layers        = 0;
    std::uint32_t num_heads         = 0;
    // Learned positions: the encoder frames of one window of sound.
    std::uint32_t num_positions = 0;
    std::uint32_t output_hidden = 0;
    std::uint32_t pool          = 0;
    // Encoder frames of an attention block, which sees itself and every earlier one; the window's
    // where every frame sees every other.
    std::uint32_t block_frames = 0;
    float norm_epsilon         = 1.0e-5F;
    // Norms, biases, convolutions and positions; the matrices retain their own formats.
    QType direct_format = QType::BF16;

    // The second convolution halves the mel frames.
    [[nodiscard]] static constexpr std::uint32_t encoder_frames(std::uint32_t mel_frames) noexcept {
        return mel_frames == 0 ? 0 : (mel_frames - 1) / 2 + 1;
    }
    // The prompt positions of a window's mel frames.
    [[nodiscard]] constexpr std::uint32_t tokens(std::uint32_t mel_frames) const noexcept {
        return encoder_frames(mel_frames) / pool;
    }
    // One window of sound: its mel frames and prompt positions.
    [[nodiscard]] constexpr std::uint32_t window_frames() const noexcept { return 2 * num_positions; }
    [[nodiscard]] constexpr std::uint32_t window_tokens() const noexcept {
        return num_positions / pool;
    }

    bool operator==(const Config&) const = default;
};

} // namespace ninfer::models::whisper
