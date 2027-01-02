#include "media/audio/mel.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <complex>
#include <numbers>
#include <stdexcept>

namespace ninfer::media::audio {
namespace {

// Slaney's scale: linear below 1 kHz, 27 steps of a factor 6.4 above.
constexpr double kLinearHz  = 200.0 / 3.0;
constexpr double kBendHz    = 1'000.0;
constexpr double kBendMel   = kBendHz / kLinearHz;
const double kLogStep       = std::log(6.4) / 27.0;

double mel_of(double hz) {
    return hz < kBendHz ? hz / kLinearHz : kBendMel + std::log(hz / kBendHz) / kLogStep;
}

double hz_of(double mel) {
    return mel < kBendMel ? mel * kLinearHz : kBendHz * std::exp(kLogStep * (mel - kBendMel));
}

} // namespace

MelSpectrogram::MelSpectrogram(const MelGeometry& geometry)
    : geometry_(geometry), fft_(geometry.window) {
    if (geometry.hop <= 0 || geometry.mels <= 0 || geometry.sample_rate <= 0 ||
        !(geometry.low_hz >= 0.0) || !(geometry.high_hz > geometry.low_hz)) {
        throw std::invalid_argument("invalid mel spectrogram geometry");
    }
    hann_.resize(static_cast<std::size_t>(geometry.window));
    for (int n = 0; n < geometry.window; ++n) {
        hann_[static_cast<std::size_t>(n)] =
            0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * n / geometry.window);
    }
    const double low = mel_of(geometry.low_hz), high = mel_of(geometry.high_hz);
    const auto edge = [&](int i) { return hz_of(low + (high - low) * i / (geometry.mels + 1)); };
    filters_.resize(static_cast<std::size_t>(geometry.mels));
    for (int m = 0; m < geometry.mels; ++m) {
        const double left = edge(m), center = edge(m + 1), right = edge(m + 2);
        Filter& filter = filters_[static_cast<std::size_t>(m)];
        for (int k = 0; k < fft_.bins(); ++k) {
            const double hz     = static_cast<double>(k) * geometry.sample_rate / geometry.window;
            const double weight = std::min((hz - left) / (center - left), (right - hz) / (right - center));
            if (weight <= 0.0) {
                if (!filter.weights.empty()) { break; }
                continue;
            }
            if (filter.weights.empty()) { filter.first = k; }
            filter.weights.push_back(weight * 2.0 / (right - left));
        }
    }
}

void MelSpectrogram::log10_frames(std::span<const float> samples, std::size_t length,
                                  std::size_t first, std::size_t count, std::span<float> out) const {
    const auto mels = static_cast<std::size_t>(geometry_.mels);
    const auto half = static_cast<std::int64_t>(geometry_.window / 2);
    if (out.size() != count * mels || samples.size() > length ||
        length <= static_cast<std::size_t>(half)) {
        throw std::invalid_argument("mel frames do not fit the signal");
    }
    const auto end = static_cast<std::int64_t>(length);
    std::vector<double> frame(hann_.size());
    std::vector<std::complex<double>> bins(static_cast<std::size_t>(fft_.bins()));
    std::vector<std::complex<double>> scratch(static_cast<std::size_t>(fft_.scratch()));
    for (std::size_t t = 0; t < count; ++t) {
        const std::int64_t begin = static_cast<std::int64_t>(first + t) * geometry_.hop - half;
        for (std::size_t n = 0; n < frame.size(); ++n) {
            std::int64_t at = begin + static_cast<std::int64_t>(n);
            if (at < 0) { at = -at; }
            if (at >= end) { at = 2 * (end - 1) - at; }
            frame[n] = at >= 0 && at < std::ssize(samples)
                           ? hann_[n] * static_cast<double>(samples[static_cast<std::size_t>(at)])
                           : 0.0;
        }
        fft_.forward(frame, bins, scratch);
        for (std::size_t m = 0; m < mels; ++m) {
            const Filter& filter = filters_[m];
            double power         = 0.0;
            for (std::size_t k = 0; k < filter.weights.size(); ++k) {
                power += filter.weights[k] * std::norm(bins[static_cast<std::size_t>(filter.first) + k]);
            }
            out[t * mels + m] = static_cast<float>(std::log10(std::max(power, 1e-10)));
        }
    }
}

std::vector<float> whisper_features(const MelSpectrogram& mel, std::span<const float> samples) {
    const MelGeometry& geometry = mel.geometry();
    const auto length = static_cast<std::size_t>(kWhisperSeconds) * static_cast<std::size_t>(geometry.sample_rate);
    const auto hop = static_cast<std::size_t>(geometry.hop), mels = static_cast<std::size_t>(geometry.mels);
    if (samples.empty() || samples.size() > length) {
        throw std::invalid_argument("Whisper features take a piece of 1 sample to 30 seconds");
    }
    const std::size_t kept = (samples.size() + hop - 1) / hop;
    // The windows of the frames behind the sound's end that still reach into it count for the floor.
    const std::size_t reached =
        std::min((samples.size() + static_cast<std::size_t>(geometry.window / 2) + hop - 1) / hop, length / hop);
    std::vector<float> out(std::max(kept, reached) * mels);
    mel.log10_frames(samples, length, 0, out.size() / mels, out);
    const float floor = *std::ranges::max_element(out) - 8.0F;
    out.resize(kept * mels);
    for (float& value : out) { value = (std::max(value, floor) + 4.0F) / 4.0F; }
    return out;
}

} // namespace ninfer::media::audio
