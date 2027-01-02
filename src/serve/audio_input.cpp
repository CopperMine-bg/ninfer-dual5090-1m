#include "serve/audio_input.h"

#include "product/media_acquire/acquire.h"
#include "serve/request_validation.h"

#include <stdexcept>

namespace ninfer::serve {
namespace {

using Source     = product::media_acquire::Source;
using SourceKind = product::media_acquire::SourceKind;

constexpr std::uint32_t kPcmRate = 24'000; // OpenAI's pcm16

std::string text_field(const RequestJson& value, const char* name, const std::string& param) {
    const auto found = value.find(name);
    if (found == value.end() || found->is_null()) { return {}; }
    if (!found->is_string()) {
        bad_request(param + "." + name + " must be a string", param);
    }
    return found->get<std::string>();
}

bool pcm_format(std::string_view format) {
    return format == "pcm16" || format == "pcm" || format == "audio/pcm";
}

// A base64 payload becomes a data URL, which the acquisition bounds and decodes; raw samples
// become a WAV file first.
Source encoded_source(std::string data, std::string_view format, std::uint32_t rate,
                      const std::string& param) {
    Source source;
    if (!pcm_format(format)) {
        source.kind  = SourceKind::Data;
        source.value = data.starts_with("data:") ? std::move(data)
                                                 : "data:audio/" + std::string(format) +
                                                       ";base64," + data;
        return source;
    }
    const std::size_t comma = data.starts_with("data:") ? data.find(',') : std::string::npos;
    Source raw{.kind = SourceKind::Data, .value = {}, .media_type = {}, .bytes = {}};
    raw.value = comma == std::string::npos ? "data:audio/pcm;base64," + data : std::move(data);
    std::vector<std::uint8_t> samples;
    try {
        samples = product::media_acquire::acquire_bytes(raw);
    } catch (const std::invalid_argument& error) { bad_request(error.what(), param, "invalid_audio"); }
    if (samples.size() % 2 != 0) {
        bad_request("pcm16 audio must hold whole 16-bit samples", param, "invalid_audio");
    }
    source.kind       = SourceKind::Bytes;
    source.media_type = "audio/wav";
    source.bytes      = wav_file(samples, rate);
    return source;
}

Source located_source(std::string url, const std::string& param) {
    Source source;
    if (url.starts_with("data:")) {
        source.kind = SourceKind::Data;
    } else if (url.starts_with("http://") || url.starts_with("https://")) {
        source.kind = SourceKind::Url;
    } else {
        bad_request(param + " must use HTTP(S) or a data URI", param);
    }
    source.value = std::move(url);
    return source;
}

} // namespace

Source parse_input_audio(const RequestJson& value, const std::string& param) {
    if (value.is_string()) { return located_source(value.get<std::string>(), param); }
    if (!value.is_object()) { bad_request(param + " must be an object", param); }
    std::string url = text_field(value, "audio_url", param);
    if (url.empty()) { url = text_field(value, "url", param); }
    std::string format;
    std::uint32_t rate = kPcmRate;
    if (const auto found = value.find("format"); found != value.end() && found->is_object()) {
        format = text_field(*found, "type", param + ".format");
        for (const char* name : {"sample_rate", "rate"}) {
            const auto wanted = found->find(name);
            if (wanted == found->end() || wanted->is_null()) { continue; }
            if (!wanted->is_number_integer() || *wanted < 8000 || *wanted > 192000) {
                bad_request(param + ".format." + name + " must be in [8000,192000]", param);
            }
            rate = wanted->get<std::uint32_t>();
        }
    } else {
        format = text_field(value, "format", param);
    }
    std::string data = text_field(value, "data", param);
    if (!url.empty() && !data.empty()) {
        bad_request(param + " takes data or a URL, not both", param);
    }
    if (!url.empty()) {
        return url.starts_with("data:") && pcm_format(format)
                   ? encoded_source(std::move(url), format, rate, param)
                   : located_source(std::move(url), param);
    }
    if (data.empty()) { bad_request(param + " must contain data or a URL", param); }
    // Alibaba's Qwen-Omni puts a URL or a data URL into `data`.
    if (data.starts_with("http://") || data.starts_with("https://")) {
        return located_source(std::move(data), param);
    }
    if (format.empty() && !data.starts_with("data:")) {
        bad_request(param + " must name the format of its data", param);
    }
    return encoded_source(std::move(data), format, rate, param);
}

std::vector<std::uint8_t> wav_file(std::span<const std::uint8_t> pcm, std::uint32_t sample_rate) {
    std::vector<std::uint8_t> out;
    out.reserve(44 + pcm.size());
    const auto text   = [&](const char* value) { out.insert(out.end(), value, value + 4); };
    const auto number = [&](std::uint32_t value, int bytes) {
        for (int byte = 0; byte < bytes; ++byte) {
            out.push_back(static_cast<std::uint8_t>(value >> (8 * byte)));
        }
    };
    text("RIFF");
    number(static_cast<std::uint32_t>(36 + pcm.size()), 4);
    text("WAVE");
    text("fmt ");
    number(16, 4);
    number(1, 2); // PCM
    number(1, 2); // One channel
    number(sample_rate, 4);
    number(sample_rate * 2, 4);
    number(2, 2);
    number(16, 2);
    text("data");
    number(static_cast<std::uint32_t>(pcm.size()), 4);
    out.insert(out.end(), pcm.begin(), pcm.end());
    return out;
}

} // namespace ninfer::serve
