#pragma once

// OpenAI's POST /v1/audio/transcriptions and /v1/audio/translations: a sound file's words as text,
// answered by the model's audio input.

#include "serve/generation_http.h"
#include "serve/request.h"

#include <httplib.h>

#include <memory>
#include <string>

namespace ninfer::serve {

enum class TranscriptionTask : std::uint8_t { Transcribe, Translate };

struct TranscriptionRequest {
    std::string model;
    bool stream = false;
    bool text   = false; // the answer is plain text
    GenerationRequest generation;
};

// Reads the endpoint's multipart form; `generation` is a user turn that asks for the words of the
// sound behind it.
[[nodiscard]] TranscriptionRequest parse_transcription_request(const httplib::MultipartFormData& form,
                                                               TranscriptionTask task,
                                                               const RequestLimits& limits);

[[nodiscard]] std::shared_ptr<GenerationEncoder>
make_transcription_encoder(const TranscriptionRequest& request);

} // namespace ninfer::serve
