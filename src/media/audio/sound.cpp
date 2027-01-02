#include "media/audio/sound.h"

#include "media/decode/stream_decoder.h"

extern "C" {
#include <libavutil/channel_layout.h>
#include <libavutil/samplefmt.h>
#include <libswresample/swresample.h>
}

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::media::audio {
namespace {

using decode::av_error;
using decode::Error;
using decode::ErrorKind;
using decode::throw_invalid_media;

template <typename T>
double amplitude(T value) {
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        return (static_cast<double>(value) - 128.0) / 128.0;
    } else if constexpr (std::is_integral_v<T>) {
        return static_cast<double>(value) / -static_cast<double>(std::numeric_limits<T>::min());
    } else {
        return std::isfinite(value) ? static_cast<double>(value) : 0.0;
    }
}

template <typename T>
void append_mean(const AVFrame& frame, int channels, bool planar, std::vector<float>& out) {
    const std::size_t count = static_cast<std::size_t>(frame.nb_samples);
    const std::size_t width = static_cast<std::size_t>(channels);
    for (std::size_t i = 0; i < count; ++i) {
        double sum = 0.0;
        for (std::size_t c = 0; c < width; ++c) {
            sum += amplitude(planar ? reinterpret_cast<const T*>(frame.extended_data[c])[i]
                                    : reinterpret_cast<const T*>(frame.extended_data[0])[i * width + c]);
        }
        out.push_back(static_cast<float>(sum / channels));
    }
}

// The mean of a frame's channels, as librosa and torchaudio make one channel of several.
void append_frame(const AVFrame& frame, std::vector<float>& out) {
    const auto format  = static_cast<AVSampleFormat>(frame.format);
    const int channels = frame.ch_layout.nb_channels;
    if (channels <= 0) { throw_invalid_media("sound has no channels"); }
    const bool planar = av_sample_fmt_is_planar(format) != 0;
    switch (av_get_packed_sample_fmt(format)) {
    case AV_SAMPLE_FMT_U8:
        return append_mean<std::uint8_t>(frame, channels, planar, out);
    case AV_SAMPLE_FMT_S16:
        return append_mean<std::int16_t>(frame, channels, planar, out);
    case AV_SAMPLE_FMT_S32:
        return append_mean<std::int32_t>(frame, channels, planar, out);
    case AV_SAMPLE_FMT_S64:
        return append_mean<std::int64_t>(frame, channels, planar, out);
    case AV_SAMPLE_FMT_FLT:
        return append_mean<float>(frame, channels, planar, out);
    case AV_SAMPLE_FMT_DBL:
        return append_mean<double>(frame, channels, planar, out);
    default:
        throw_invalid_media("sound has an unknown sample format");
    }
}

// The decoded samples at the wanted rate and the second of the first one.
Sound decode_stream(decode::StreamDecoder& decoder, const decode::Policy& policy, int sample_rate,
                    double* start) {
    const double limit = policy.max_sound_duration_seconds;
    Sound sound{.sample_rate = sample_rate, .samples = {}};
    std::unique_ptr<Resampler> resampler;
    std::vector<float> mono;
    int rate    = 0;
    double read = 0.0;
    decoder.frames([&](int, const AVFrame* frame) {
        if (policy.checkpoint) { policy.checkpoint(); }
        if (frame->nb_samples <= 0) { return true; }
        if (frame->sample_rate <= 0) { throw_invalid_media("sound has no sample rate"); }
        if (rate == 0 && start != nullptr) {
            const std::int64_t time = frame->best_effort_timestamp;
            *start = time == AV_NOPTS_VALUE
                         ? 0.0
                         : static_cast<double>(time) * av_q2d(decoder.stream()->time_base);
        }
        if (frame->sample_rate != rate) {
            if (resampler) { resampler->finish(sound.samples); }
            rate      = frame->sample_rate;
            resampler = std::make_unique<Resampler>(rate, sample_rate);
        }
        read += static_cast<double>(frame->nb_samples) / rate;
        if (read > limit) {
            throw Error(ErrorKind::BudgetExceeded, "sound duration exceeds processor limit");
        }
        mono.clear();
        append_frame(*frame, mono);
        resampler->push(mono, sound.samples);
        return true;
    });
    if (resampler) { resampler->finish(sound.samples); }
    return sound;
}

void validate(std::span<const std::uint8_t> bytes, const decode::Policy& policy, int sample_rate) {
    decode::validate_input(bytes, policy);
    if (sample_rate <= 0) { throw std::invalid_argument("sound sample rate must be positive"); }
    if (policy.checkpoint) { policy.checkpoint(); }
}

} // namespace

struct Resampler::State {
    SwrContext* context = nullptr;
    ~State() { swr_free(&context); }
};

Resampler::Resampler(int from, int to) : from_(from), to_(to) {
    if (from <= 0 || to <= 0) { throw std::invalid_argument("sample rates must be positive"); }
    if (from == to) { return; }
    state_                     = std::make_unique<State>();
    const AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
    int rc = swr_alloc_set_opts2(&state_->context, &mono, AV_SAMPLE_FMT_FLT, to, &mono,
                                 AV_SAMPLE_FMT_FLT, from, 0, nullptr);
    if (rc < 0 || (rc = swr_init(state_->context)) < 0) {
        throw_invalid_media("sound cannot be resampled from " + std::to_string(from) + " Hz: " +
                            av_error(rc));
    }
}

Resampler::~Resampler() = default;

void Resampler::convert(const float* samples, int count, std::vector<float>& out) {
    const int room = swr_get_out_samples(state_->context, count);
    if (room < 0) { throw std::runtime_error("failed to resample sound: " + av_error(room)); }
    const std::size_t before = out.size();
    out.resize(before + static_cast<std::size_t>(room));
    auto* target       = reinterpret_cast<std::uint8_t*>(out.data() + before);
    const auto* source = reinterpret_cast<const std::uint8_t*>(samples);
    const int written  = swr_convert(state_->context, &target, room, samples ? &source : nullptr, count);
    if (written < 0) { throw std::runtime_error("failed to resample sound: " + av_error(written)); }
    out.resize(before + static_cast<std::size_t>(written));
    given_ += written;
}

void Resampler::push(std::span<const float> samples, std::vector<float>& out) {
    taken_ += static_cast<std::int64_t>(samples.size());
    if (!state_) {
        out.insert(out.end(), samples.begin(), samples.end());
        return;
    }
    while (!samples.empty()) {
        const std::size_t piece = std::min<std::size_t>(samples.size(), 1U << 16);
        convert(samples.data(), static_cast<int>(piece), out);
        samples = samples.subspan(piece);
    }
}

void Resampler::finish(std::vector<float>& out) {
    if (!state_ || taken_ == 0) { return; }
    convert(nullptr, 0, out);
    const std::int64_t whole = (taken_ * to_ + from_ - 1) / from_;
    if (given_ > whole) { out.resize(out.size() - static_cast<std::size_t>(given_ - whole)); }
    if (given_ < whole) { out.resize(out.size() + static_cast<std::size_t>(whole - given_), 0.0F); }
    given_ = whole;
}

Sound resampled(Sound sound, int sample_rate) {
    if (sound.sample_rate == sample_rate) { return sound; }
    Sound out{.sample_rate = sample_rate, .samples = {}};
    Resampler resampler(sound.sample_rate, sample_rate);
    resampler.push(sound.samples, out.samples);
    resampler.finish(out.samples);
    return out;
}

Sound decode_sound(std::span<const std::uint8_t> bytes, const decode::Policy& policy,
                   int sample_rate) {
    validate(bytes, policy, sample_rate);
    decode::StreamDecoder decoder(bytes, AVMEDIA_TYPE_AUDIO);
    Sound sound = decode_stream(decoder, policy, sample_rate, nullptr);
    if (sound.samples.empty()) { throw_invalid_media("sound contains no decoded samples"); }
    return sound;
}

bool has_sound(std::span<const std::uint8_t> bytes) {
    return !bytes.empty() &&
           decode::StreamDecoder(bytes, AVMEDIA_TYPE_AUDIO, true).stream() != nullptr;
}

std::optional<Sound> decode_soundtrack(std::span<const std::uint8_t> bytes,
                                       const decode::Policy& policy, int sample_rate) {
    validate(bytes, policy, sample_rate);
    decode::StreamDecoder decoder(bytes, AVMEDIA_TYPE_AUDIO, true);
    if (decoder.stream() == nullptr) { return std::nullopt; }
    double start = 0.0;
    Sound sound  = decode_stream(decoder, policy, sample_rate, &start);
    if (sound.samples.empty()) { return std::nullopt; }
    const double late = start - decoder.start_seconds(AVMEDIA_TYPE_VIDEO);
    if (std::abs(late) > policy.max_sound_duration_seconds) {
        throw_invalid_media("sound starts too far from its video");
    }
    const auto shift = static_cast<std::ptrdiff_t>(std::llround(late * sample_rate));
    if (shift > 0) {
        sound.samples.insert(sound.samples.begin(), static_cast<std::size_t>(shift), 0.0F);
    } else if (shift < 0) {
        sound.samples.erase(sound.samples.begin(),
                            sound.samples.begin() +
                                std::min<std::ptrdiff_t>(-shift, std::ssize(sound.samples)));
    }
    return sound;
}

} // namespace ninfer::media::audio
