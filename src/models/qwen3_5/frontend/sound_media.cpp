#include "models/qwen3_5/frontend/sound_media.h"

#include "media/audio/mel.h"
#include "models/qwen3_5/frontend/pixel_values.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ninfer::models::qwen3_5::frontend {
namespace {

constexpr std::size_t kHop = 160;

// The samples of a prompt position, a whole number of mel frames.
std::size_t position_samples(const whisper::Config& tower) {
    return std::size_t{2} * tower.pool * kHop;
}

// The prompt position where the sound behind each picture begins.
std::vector<std::uint32_t> run_begins(std::span<const double> picture_times,
                                      const whisper::Config& tower) {
    std::vector<std::uint32_t> out{0};
    const double positions = double(kSoundRate) / double(position_samples(tower));
    for (std::size_t index = 1; index < picture_times.size(); ++index) {
        const double seconds = picture_times[index] - picture_times.front();
        out.push_back(std::max(out.back() + 1, static_cast<std::uint32_t>(std::lround(
                                                   std::max(0.0, seconds) * positions))));
    }
    return out;
}

} // namespace

std::uint64_t SoundLayout::frames() const noexcept {
    return std::accumulate(windows.begin(), windows.end(), std::uint64_t{0});
}

std::uint32_t SoundLayout::tokens() const noexcept {
    return std::accumulate(runs.begin(), runs.end(), std::uint32_t{0});
}

SoundLayout sound_layout(std::size_t samples, std::span<const double> picture_times,
                         const whisper::Config& tower) {
    const std::vector<std::uint32_t> begins = run_begins(picture_times, tower);
    SoundLayout out;
    out.samples =
        std::max(samples, (std::size_t{begins.back()} + 1) * position_samples(tower));
    std::uint32_t tokens = 0;
    for (std::uint64_t frames = (out.samples + kHop - 1) / kHop; frames != 0;) {
        const auto window = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(frames, tower.window_frames()));
        frames -= window;
        if (tower.tokens(window) == 0) { break; }
        out.windows.push_back(window);
        tokens += tower.tokens(window);
    }
    if (tokens <= begins.back()) {
        throw std::logic_error("a picture's sound takes no prompt position");
    }
    for (std::size_t run = 0; run < begins.size(); ++run) {
        out.runs.push_back((run + 1 < begins.size() ? begins[run + 1] : tokens) - begins[run]);
    }
    return out;
}

void write_sound(std::span<const float> samples, const SoundLayout& layout,
                 const whisper::Config& tower, std::span<std::uint16_t> out) {
    const std::size_t mels = tower.mel_bins;
    if (out.size() != layout.frames() * mels) {
        throw std::logic_error("a sound's mel frames do not fit their payload");
    }
    const media::audio::MelSpectrogram spectrogram(
        {.sample_rate = kSoundRate, .hop = static_cast<int>(kHop), .mels = static_cast<int>(mels)});
    std::vector<float> padded;
    if (samples.size() < layout.samples) {
        padded.assign(samples.begin(), samples.end());
        padded.resize(layout.samples);
        samples = padded;
    }
    for (const std::uint32_t frames : layout.windows) {
        const std::size_t count = std::min(samples.size(), std::size_t{frames} * kHop);
        const std::vector<float> values =
            media::audio::whisper_features(spectrogram, samples.first(count));
        if (values.size() != frames * mels) {
            throw std::logic_error("a window's mel frames do not match its layout");
        }
        std::transform(values.begin(), values.end(), out.begin(), to_bf16);
        samples = samples.subspan(count);
        out     = out.subspan(values.size());
    }
}

} // namespace ninfer::models::qwen3_5::frontend
