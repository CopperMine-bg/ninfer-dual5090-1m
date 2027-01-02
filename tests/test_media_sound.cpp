// Sound decoding, resampling and the mel spectrogram of Whisper's feature extractor.
// tests/fixtures/media/generate.sh writes the sound files, whisper_features.py the golden features.

#include "media/audio/fft.h"
#include "media/audio/mel.h"
#include "media/audio/sound.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace audio  = ninfer::media::audio;
namespace decode = ninfer::media::decode;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

std::vector<std::uint8_t> read_fixture(std::string_view name) {
    const std::string path = std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/media/" + std::string(name);
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error("cannot read media fixture " + path); }
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

// The mean of the fixture's two channels at second t.
double tone(double t) {
    constexpr double turn = 2.0 * std::numbers::pi;
    return 0.5 * (0.5 * std::sin(turn * 300.0 * t) + 0.25 * std::sin(turn * 1'200.0 * t));
}

// The relative RMS difference from the tone of the samples from `first` to `last`, the tone begun
// `delay` samples late.
double difference(const std::vector<float>& samples, int rate, std::size_t first, std::size_t last,
                  std::int64_t delay = 0) {
    double error = 0.0, power = 0.0;
    for (std::size_t n = first; n < std::min(last, samples.size()); ++n) {
        const double want = tone(static_cast<double>(static_cast<std::int64_t>(n) - delay) / rate);
        error += (samples[n] - want) * (samples[n] - want);
        power += want * want;
    }
    return std::sqrt(error / power);
}

struct File {
    std::string_view name;
    double tolerance;       // Relative RMS error
    bool padded = false;    // The codec's last frame may run past the sound
    std::int64_t delay = 0; // Samples of the codec's delay that the file does not announce
};

// Lossless formats decode to the samples written, half a step of their own off at most; the lossy
// ones keep two tones within a few percent and start on time where their container says how. AMR, a
// speech codec, keeps the tones' shape at a third of their amplitude; its delay is the one within the
// tones' period of 10 ms.
constexpr File kFiles[] = {
    {"tone-s16.wav", 1e-4},       {"tone-s24.wav", 1e-6},        {"tone-f32.wav", 1e-6},
    {"tone-u8.wav", 2e-2},        {"tone-alaw.wav", 2e-2},       {"tone-mulaw.au", 2e-2},
    {"tone-s16be.aiff", 1e-4},    {"tone-alac.m4a", 1e-4},       {"tone.caf", 1e-4},
    {"tone.w64", 1e-4},           {"tone.flac", 1e-4},           {"tone.mp3", 6e-2, true, 529},
    {"tone.aac", 3e-2, true, 1'024}, {"tone.m4a", 3e-2, true},   {"tone-vorbis.ogg", 3e-2, true},
    {"tone-opus.ogg", 5e-2, true}, {"tone-opus.webm", 5e-2, true}, {"tone.amr", 7e-1, true, 38},
};

void test_listed_formats() {
    for (const File& file : kFiles) {
        const std::string name(file.name);
        const audio::Sound sound = audio::decode_sound(read_fixture(file.name), {}, 24'000);
        expect(sound.sample_rate == 24'000, name + ": rate");
        const std::size_t size = sound.samples.size(), want = 12'000;
        expect(file.padded ? size >= want && size <= want + 4'096 : size == want,
               name + ": " + std::to_string(size) + " samples");
        const double off = difference(sound.samples, 24'000, 1'200, 10'800, file.delay);
        expect(off <= file.tolerance, name + ": relative error " + std::to_string(off));
    }
}

void test_resampling() {
    const std::vector<std::uint8_t> file = read_fixture("tone-f32.wav");
    for (const int rate : {8'000, 16'000, 22'050, 24'000, 44'100, 48'000}) {
        const audio::Sound sound = audio::decode_sound(file, {}, rate);
        const std::string what   = "tone at " + std::to_string(rate);
        const std::size_t want = static_cast<std::size_t>((12'000LL * rate + 23'999) / 24'000);
        expect(sound.samples.size() == want, what + ": " + std::to_string(sound.samples.size()) + " samples");
        const auto edge  = static_cast<std::size_t>(rate / 100);
        const double off = difference(sound.samples, rate, edge, want - edge);
        expect(off < 2e-3, what + ": relative error " + std::to_string(off));
    }
    // What lies above the new rate's half goes away.
    std::vector<float> high(48'000), low;
    for (std::size_t n = 0; n < high.size(); ++n) {
        high[n] = static_cast<float>(std::sin(2.0 * std::numbers::pi * 11'000.0 * static_cast<double>(n) / 48'000.0));
    }
    audio::Resampler filter(48'000, 16'000);
    filter.push(high, low);
    filter.finish(low);
    double power = 0.0;
    for (std::size_t n = 200; n + 200 < low.size(); ++n) { power += static_cast<double>(low[n]) * low[n]; }
    expect(std::sqrt(power / static_cast<double>(low.size())) < 1e-3, "11 kHz folds back at 16 kHz");
    // Pieces of any size give the same samples as the whole.
    std::mt19937 random(7);
    std::vector<float> whole, pieces;
    audio::Resampler one(48'000, 16'000), many(48'000, 16'000);
    one.push(high, whole);
    one.finish(whole);
    for (std::size_t at = 0; at < high.size();) {
        const std::size_t size = std::min<std::size_t>(high.size() - at, 1 + random() % 2'000);
        many.push(std::span(high).subspan(at, size), pieces);
        at += size;
    }
    many.finish(pieces);
    expect(whole.size() == 16'000 && pieces.size() == whole.size(), "resampled pieces: length");
    double worst = 0.0;
    for (std::size_t n = 0; n < std::min(whole.size(), pieces.size()); ++n) {
        worst = std::max(worst, std::abs(static_cast<double>(whole[n]) - pieces[n]));
    }
    expect(worst < 1e-6, "resampled pieces: difference " + std::to_string(worst));
}

void test_soundtracks() {
    expect(!audio::decode_soundtrack(read_fixture("mpeg4.mp4"), {}, 16'000), "a clip without sound");
    const auto late = audio::decode_soundtrack(read_fixture("late.mp4"), {}, 24'000);
    expect(late.has_value(), "late.mp4 has sound");
    if (late) {
        // The container's clock rounds a start to its own ticks.
        double quiet = 0.0;
        for (std::size_t n = 0; n < 11'900; ++n) { quiet = std::max(quiet, std::abs(static_cast<double>(late->samples.at(n)))); }
        expect(quiet < 1e-2, "late.mp4 begins with " + std::to_string(quiet));
        double best = 1.0;
        for (std::int64_t delay = 11'950; delay <= 12'050; ++delay) {
            best = std::min(best, difference(late->samples, 24'000, 13'200, 22'800, delay));
        }
        expect(best < 3e-2, "late.mp4's tone begins at 0.5 s: " + std::to_string(best));
    }
    try {
        (void)audio::decode_sound(read_fixture("mpeg4.mp4"), {}, 16'000);
        expect(false, "a clip without sound is no sound");
    } catch (const decode::Error& error) {
        expect(error.kind() == decode::ErrorKind::InvalidInput, "a clip without sound: kind");
    }
}

void test_refusals() {
    const auto refused = [](std::vector<std::uint8_t> bytes, const decode::Policy& policy,
                            decode::ErrorKind kind, const std::string& what) {
        try {
            (void)audio::decode_sound(bytes, policy, 16'000);
            expect(false, what + " decoded");
        } catch (const decode::Error& error) { expect(error.kind() == kind, what + ": kind"); }
    };
    const std::string_view list = "#EXTM3U\n#EXTINF:1,\ntone.mp3\n";
    refused({list.begin(), list.end()}, {}, decode::ErrorKind::InvalidInput, "a playlist");
    refused({}, {}, decode::ErrorKind::InvalidInput, "an empty file");
    decode::Policy brief;
    brief.max_sound_duration_seconds = 0.4;
    refused(read_fixture("tone-s16.wav"), brief, decode::ErrorKind::BudgetExceeded, "a long sound");
#ifndef _WIN32
    refused(read_fixture("tone-adpcm.wav"), {}, decode::ErrorKind::InvalidInput, "an unlisted codec");
#endif
}

void test_fft() {
    std::mt19937 random(3);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    for (const int size : {1, 2, 7, 154, 400, 512, 1'920}) {
        std::vector<double> values(static_cast<std::size_t>(size));
        for (double& value : values) { value = uniform(random); }
        const audio::Fft fft(size);
        std::vector<std::complex<double>> bins(static_cast<std::size_t>(fft.bins())), scratch(static_cast<std::size_t>(fft.scratch()));
        fft.forward(values, bins, scratch);
        double worst = 0.0;
        for (int k = 0; k < fft.bins(); ++k) {
            std::complex<double> sum = 0.0;
            for (int n = 0; n < size; ++n) {
                sum += values[static_cast<std::size_t>(n)] *
                       std::polar(1.0, -2.0 * std::numbers::pi * (static_cast<std::int64_t>(k) * n % size) / size);
            }
            worst = std::max(worst, std::abs(sum - bins[static_cast<std::size_t>(k)]));
        }
        expect(worst < 1e-10 * size, "FFT of " + std::to_string(size) + ": " + std::to_string(worst));
    }
}

void test_whisper_features() {
    std::vector<float> samples;
    std::int64_t state = 1;
    for (int n = 0; n < 8'100; ++n) {
        state          = state * 48'271 % 2'147'483'647;
        const double t = n / 16'000.0;
        samples.push_back(static_cast<float>(0.4 * std::sin(2.0 * std::numbers::pi * (200.0 * t + 1'500.0 * t * t)) +
                                             0.05 * (2.0 * static_cast<double>(state) / 2'147'483'647.0 - 1.0)));
    }
    const audio::MelSpectrogram mel(audio::MelGeometry{});
    const std::vector<float> got          = audio::whisper_features(mel, samples);
    const std::vector<std::uint8_t> bytes = read_fixture("whisper-features.f32");
    std::vector<float> want(bytes.size() / sizeof(float));
    std::memcpy(want.data(), bytes.data(), want.size() * sizeof(float));
    expect(got.size() == want.size() && want.size() == 51 * 80, "Whisper features: size");
    double worst = 0.0;
    for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
        worst = std::max(worst, std::abs(static_cast<double>(got[i]) - want[i]));
    }
    // The release's extractor rounds to FP32 on the way.
    expect(worst < 2e-5, "Whisper features: difference " + std::to_string(worst));
    // Any frames computed alone are those of the whole.
    std::vector<float> whole(51 * 80), part(7 * 80);
    mel.log10_frames(samples, 480'000, 0, 51, whole);
    mel.log10_frames(samples, 480'000, 20, 7, part);
    expect(std::equal(part.begin(), part.end(), whole.begin() + 20 * 80), "mel frames from the middle");
}

} // namespace

int main() {
    try {
        test_listed_formats();
        test_resampling();
        test_soundtracks();
        test_refusals();
        test_fft();
        test_whisper_features();
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
