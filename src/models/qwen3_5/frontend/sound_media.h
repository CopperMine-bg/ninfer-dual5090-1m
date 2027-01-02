#pragma once

#include "models/whisper/config.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {

// Sound as a Whisper tower reads it: one channel at 16 kHz, its log-mel frames, windows of at most
// the tower's positions that it encodes apart.
inline constexpr int kSoundRate = 16'000;

// How a prompt holds a sound. The tower reads it in windows, whatever the prompt puts between its
// parts, and the runs of soft tokens take the windows' rows one after another: a sound is one run,
// and a video's track one behind each picture.
struct SoundLayout {
    std::size_t samples = 0;            // With the silence that fills the last run
    std::vector<std::uint32_t> windows; // The mel frames of each
    std::vector<std::uint32_t> runs;    // The prompt positions of each

    [[nodiscard]] bool empty() const noexcept { return windows.empty(); }

    [[nodiscard]] std::uint64_t frames() const noexcept;
    [[nodiscard]] std::uint32_t tokens() const noexcept;
};

// The layout of `samples` samples. A run behind a picture holds the sound from its instant in
// `picture_times` to the next one's, the last one the rest. Sample 0 is the first picture's; no
// times give one run. Less than a prompt position is silence up to one, and a last window without a
// position of its own is left out.
[[nodiscard]] SoundLayout sound_layout(std::size_t samples, std::span<const double> picture_times,
                                       const whisper::Config& tower);

// The mel frames [frames][mel_bins] of every window, as BF16.
void write_sound(std::span<const float> samples, const SoundLayout& layout,
                 const whisper::Config& tower, std::span<std::uint16_t> out);

} // namespace ninfer::models::qwen3_5::frontend
