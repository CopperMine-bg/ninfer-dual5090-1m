#include "serve/audio_transcription.h"

#include "serve/http_server.h"
#include "serve/http_transport.h"
#include "serve/json_dump.h"
#include "serve/openai_common.h"
#include "serve/request_validation.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <set>
#include <utility>

namespace ninfer::serve {
namespace {

using Json = nlohmann::json;

std::string instruction(TranscriptionTask task, const std::string& language,
                        const std::string& prompt) {
    std::string out;
    if (task == TranscriptionTask::Translate) {
        out = "Please listen to the audio snippet carefully and translate what is said into "
              "English. Answer with the translation alone.";
    } else if (language == "zh" || language == "chinese") {
        out = "请仔细听这段音频片段，并将其内容逐字记录。";
    } else {
        out = "Please listen to the audio snippet carefully and transcribe the content.";
        if (!language.empty()) { out += " The language spoken is " + language + "."; }
    }
    if (!prompt.empty()) {
        out += "\nThe text before it, for names and style: " + prompt;
    }
    return out + "\n";
}

Json usage(const GenerationOutcome& outcome) {
    const int audio = std::min(outcome.audio_tokens, outcome.prompt_tokens);
    return Json{{"type", "tokens"},
                {"input_tokens", outcome.prompt_tokens},
                {"input_token_details",
                 {{"text_tokens", outcome.prompt_tokens - audio}, {"audio_tokens", audio}}},
                {"output_tokens", outcome.completion_tokens},
                {"total_tokens", outcome.prompt_tokens + outcome.completion_tokens}};
}

class TranscriptionEncoder final : public GenerationEncoder {
public:
    TranscriptionEncoder(bool text, bool logprobs) : text_(text), logprobs_(logprobs) {}

    std::string body(const GenerationOutcome& outcome) override {
        if (text_) { return outcome.text + "\n"; }
        Json out{{"text", outcome.text}, {"usage", usage(outcome)}};
        if (logprobs_) { out["logprobs"] = records(outcome.content_logprobs); }
        return dump_response(out);
    }
    const char* body_type() const override {
        return text_ ? "text/plain; charset=utf-8" : kJsonType;
    }
    std::string content(const std::string& text,
                        std::span<const ninfer::TokenLogprob> logprobs) override {
        Json out{{"type", "transcript.text.delta"}, {"delta", text}};
        if (logprobs_) { out["logprobs"] = records(logprobs); }
        return event(out);
    }
    std::vector<std::string> finish(const GenerationOutcome& outcome) override {
        Json out{{"type", "transcript.text.done"}, {"text", outcome.text}, {"usage", usage(outcome)}};
        if (logprobs_) { out["logprobs"] = records(outcome.content_logprobs); }
        return {event(out)};
    }

private:
    static std::string event(const Json& value) { return "data: " + dump_response(value) + "\n\n"; }
    static Json records(std::span<const ninfer::TokenLogprob> logprobs) {
        Json out = openai_token_logprobs_json(logprobs, 0, true);
        for (Json& record : out) { record.erase("top_logprobs"); }
        return out;
    }

    bool text_;
    bool logprobs_;
};

} // namespace

TranscriptionRequest parse_transcription_request(const httplib::MultipartFormData& form,
                                                 TranscriptionTask task,
                                                 const RequestLimits& limits) {
    static const std::set<std::string> known{
        "model", "language", "prompt", "response_format", "temperature", "stream", "include",
        "include[]", "chunking_strategy", "timestamp_granularities", "timestamp_granularities[]"};
    for (const auto& [name, field] : form.fields) {
        if (!known.contains(name)) { bad_request("unknown field " + name, name); }
    }
    TranscriptionRequest out;
    out.model = form.get_field("model");
    if (!form.has_file("file")) { bad_request("file is required", "file"); }
    httplib::FormData file = form.get_file("file");
    if (file.content.empty()) { bad_request("file is empty", "file", "invalid_audio"); }

    const std::string format = form.get_field("response_format");
    if (format == "srt" || format == "vtt" || format == "verbose_json" ||
        format == "diarized_json" || form.has_field("timestamp_granularities") ||
        form.has_field("timestamp_granularities[]")) {
        bad_request("the model gives no times or speakers of the words it hears: response_format "
                    "is json or text",
                    "response_format", "unsupported_response_format");
    }
    if (!format.empty() && format != "json" && format != "text") {
        bad_request("response_format must be json or text", "response_format");
    }
    out.text = format == "text";
    if (const std::string stream = form.get_field("stream"); !stream.empty()) {
        if (stream != "true" && stream != "false" && stream != "True" && stream != "False") {
            bad_request("stream must be true or false", "stream");
        }
        out.stream = stream == "true" || stream == "True";
    }
    GenerationRequest& request = out.generation;
    for (const char* name : {"include", "include[]"}) {
        for (const std::string& wanted : form.get_fields(name)) {
            if (wanted != "logprobs") { bad_request("include holds logprobs or nothing", "include"); }
            request.logprobs = true;
        }
    }
    request.sampling.temperature = 0.0;
    if (const std::string value = form.get_field("temperature"); !value.empty()) {
        double temperature      = 0.0;
        const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(),
                                                  temperature);
        if (error != std::errc{} || end != value.data() + value.size() || temperature < 0.0 ||
            temperature > 1.0) {
            bad_request("temperature must be in [0,1]", "temperature");
        }
        request.sampling.temperature = temperature;
    }
    request.enable_thinking = false;
    apply_default_output_limit(request, limits);

    ChatTurn turn;
    turn.role = ChatRole::User;
    ContentPart words;
    words.kind = ContentKind::Text;
    words.text = instruction(task, form.get_field("language"), form.get_field("prompt"));
    turn.content.push_back(std::move(words));
    ContentPart sound;
    sound.kind              = ContentKind::Audio;
    sound.type_raw          = "file";
    sound.source.kind       = product::media_acquire::SourceKind::Bytes;
    sound.source.media_type = file.content_type;
    sound.source.bytes.assign(file.content.begin(), file.content.end());
    turn.content.push_back(std::move(sound));
    request.messages.push_back(std::move(turn));
    return out;
}

std::shared_ptr<GenerationEncoder> make_transcription_encoder(const TranscriptionRequest& request) {
    return std::make_shared<TranscriptionEncoder>(request.text, request.generation.logprobs);
}

void HttpServer::handle_transcription(const httplib::Request& req, httplib::Response& res,
                                      TranscriptionTask task) {
    try {
        if (!req.is_multipart_form_data()) {
            bad_request("the request must be multipart/form-data with a file", "file");
        }
        TranscriptionRequest request =
            parse_transcription_request(req.form, task, request_limits(options_));
        ModelRegistry::Lease lease = lease_model(request.model, req, &request.generation);
        GenerationAnswer answer;
        answer.endpoint       = task == TranscriptionTask::Translate ? "openai_audio_translations"
                                                                     : "openai_audio_transcriptions";
        answer.metadata.model = lease.model();
        answer.metadata.stream = request.stream;
        answer.encoder         = make_transcription_encoder(request);
        answer.request         = std::move(request.generation);
        answer.lease           = std::move(lease);
        answer_generation(req, res, std::move(answer));
    } catch (const ApiException& exception) { write_openai_error(res, exception.error()); }
}

} // namespace ninfer::serve
