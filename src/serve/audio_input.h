#pragma once

// Sound in requests: the source of an audio part as the OpenAI formats, Alibaba's Qwen-Omni and
// vLLM write it.

#include "product/media_acquire/source.h"
#include "serve/request_json.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

// Chat Completions' `input_audio`: base64 `data` in `format` (wav, mp3 and the other formats the
// server decodes; pcm16 is 24 kHz), or a URL or data URL in `data`; the Responses form is
// `audio_url` with `format{type, sample_rate}`. `param` names the field in errors.
[[nodiscard]] product::media_acquire::Source parse_input_audio(const RequestJson& value,
                                                               const std::string& param);

// A WAV file of one channel of 16-bit samples, `pcm` their little-endian bytes.
[[nodiscard]] std::vector<std::uint8_t> wav_file(std::span<const std::uint8_t> pcm,
                                                 std::uint32_t sample_rate);

} // namespace ninfer::serve
