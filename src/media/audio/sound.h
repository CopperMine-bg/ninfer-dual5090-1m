#pragma once

#include "media/decode/decode.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::media::audio {

// One channel of samples from -1 to 1.
struct Sound {
    int sample_rate = 0;
    std::vector<float> samples;

    [[nodiscard]] double seconds() const noexcept {
        return sample_rate > 0 ? static_cast<double>(samples.size()) / sample_rate : 0.0;
    }
};

// The sound of an audio file, or of a file with video, as one channel at `sample_rate`: the mean of
// its channels, resampled. Throws decode::Error for a file without sound, a codec or format this
// build lacks, and a sound longer than the policy's limit.
Sound decode_sound(std::span<const std::uint8_t> bytes, const decode::Policy& policy,
                   int sample_rate);

// The sound of a video on the clock of its pictures: sample 0 is the instant of the first one, so a
// track that starts later begins with silence and one that starts earlier loses its start. Empty for
// a video without sound.
std::optional<Sound> decode_soundtrack(std::span<const std::uint8_t> bytes,
                                       const decode::Policy& policy, int sample_rate);

// Whether a file has sound.
[[nodiscard]] bool has_sound(std::span<const std::uint8_t> bytes);

// Samples of one channel from one rate to another, in pieces of any size. After finish() the output
// holds ceil(samples * to / from) samples, aligned with the input from the first one on.
class Resampler {
public:
    Resampler(int from, int to);
    ~Resampler();

    Resampler(const Resampler&)            = delete;
    Resampler& operator=(const Resampler&) = delete;

    void push(std::span<const float> samples, std::vector<float>& out);
    void finish(std::vector<float>& out);

private:
    struct State;
    void convert(const float* samples, int count, std::vector<float>& out);

    std::unique_ptr<State> state_;
    std::int64_t from_ = 0, to_ = 0, taken_ = 0, given_ = 0;
};

Sound resampled(Sound sound, int sample_rate);

} // namespace ninfer::media::audio
