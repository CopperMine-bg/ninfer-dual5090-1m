#pragma once

#include "media/audio/fft.h"

#include <cstddef>
#include <span>
#include <vector>

namespace ninfer::media::audio {

// A mel spectrogram as Whisper and its relatives take it: Hann windows of `window` samples every
// `hop`, their power spectrum through triangular filters on Slaney's mel scale, each of unit area.
struct MelGeometry {
    int sample_rate = 16'000;
    int window      = 400;
    int hop         = 160;
    int mels        = 80;
    double low_hz   = 0.0;
    double high_hz  = 8'000.0;
};

class MelSpectrogram {
public:
    explicit MelSpectrogram(const MelGeometry& geometry);

    [[nodiscard]] const MelGeometry& geometry() const noexcept { return geometry_; }

    // The base-10 logarithm of the mel power, at least -10, of `count` frames from `first` on, into
    // out[count][mels]. Frame t is centered on sample t * hop of a signal of `length` samples:
    // `samples`, then silence. The signal is mirrored at both of its ends.
    void log10_frames(std::span<const float> samples, std::size_t length, std::size_t first,
                      std::size_t count, std::span<float> out) const;

private:
    struct Filter {
        int first = 0; // The first bin
        std::vector<double> weights;
    };

    MelGeometry geometry_;
    Fft fft_;
    std::vector<double> hann_;
    std::vector<Filter> filters_;
};

// What Whisper's feature extractor makes of up to 30 seconds at 16 kHz (`samples`, silence behind
// them): floored 8 below the piece's largest value, then (x + 4) / 4. [frames][mels] for the
// ceil(samples / hop) frames that begin within the sound.
std::vector<float> whisper_features(const MelSpectrogram& mel, std::span<const float> samples);

inline constexpr int kWhisperSeconds = 30;

} // namespace ninfer::media::audio
