// POST /v1/audio/transcriptions and /v1/audio/translations: the multipart form as a user turn about
// a sound, and the answers' wire forms.

#include "serve/audio_transcription.h"

#include <nlohmann/json.hpp>

#include <functional>
#include <iostream>
#include <string>

namespace {

using namespace ninfer::serve;
using Json = nlohmann::json;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

httplib::MultipartFormData form(std::initializer_list<std::pair<const char*, const char*>> fields,
                                const char* file = "RIFF") {
    httplib::MultipartFormData out;
    for (const auto& [name, value] : fields) {
        out.fields.emplace(name, httplib::FormField{.name = name, .content = value, .headers = {}});
    }
    if (file != nullptr) {
        out.files.emplace("file", httplib::FormData{.name         = "file",
                                                    .content      = file,
                                                    .filename     = "a.wav",
                                                    .content_type = "audio/wav",
                                                    .headers      = {}});
    }
    return out;
}

TranscriptionRequest parse(const httplib::MultipartFormData& value,
                           TranscriptionTask task = TranscriptionTask::Transcribe) {
    return parse_transcription_request(value, task, {});
}

std::string refused(const httplib::MultipartFormData& value) {
    try {
        (void)parse(value);
    } catch (const ApiException& exception) {
        return exception.error().status == 400 ? exception.error().param : "another status";
    }
    return "accepted";
}

Json event(const std::string& text) {
    if (!text.starts_with("data: ") || !text.ends_with("\n\n")) { return {}; }
    return Json::parse(text.substr(6));
}

void test_form() {
    const TranscriptionRequest plain = parse(form({{"model", "whisper-1"}}));
    const auto& turn                 = plain.generation.messages.at(0);
    expect(plain.model == "whisper-1" && !plain.stream && !plain.text &&
               plain.generation.sampling.temperature == 0.0 &&
               plain.generation.enable_thinking == false,
           "the defaults: the most likely words, no reasoning");
    expect(turn.content.size() == 2 && turn.content[1].kind == ContentKind::Audio &&
               turn.content[1].source.bytes.size() == 4 &&
               turn.content[1].source.media_type == "audio/wav",
           "the file is the turn's sound");
    const TranscriptionRequest full =
        parse(form({{"model", "m"}, {"language", "de"}, {"prompt", "Nürnberg"},
                    {"temperature", "0.4"}, {"stream", "true"}, {"include[]", "logprobs"},
                    {"response_format", "json"}, {"chunking_strategy", "auto"}}));
    const std::string& words = full.generation.messages.at(0).content.at(0).text;
    expect(full.stream && full.generation.logprobs && full.generation.sampling.temperature == 0.4 &&
               words.find("de") != std::string::npos && words.find("Nürnberg") != std::string::npos,
           "language, prompt, temperature, stream and logprobs");
    expect(parse(form({{"model", "m"}}), TranscriptionTask::Translate)
                   .generation.messages[0]
                   .content[0]
                   .text.find("English") != std::string::npos,
           "a translation asks for English");
    expect(refused(form({{"model", "m"}}, nullptr)) == "file" &&
               refused(form({{"model", "m"}}, "")) == "file",
           "a request needs a file with content");
    for (const char* format : {"srt", "vtt", "verbose_json", "xml"}) {
        expect(refused(form({{"response_format", format}})) == "response_format",
               std::string("refuses response_format ") + format);
    }
    expect(refused(form({{"temperature", "2"}})) == "temperature" &&
               refused(form({{"temperature", "warm"}})) == "temperature" &&
               refused(form({{"stream", "maybe"}})) == "stream" &&
               refused(form({{"voice", "x"}})) == "voice",
           "malformed and unknown fields");
}

void test_answers() {
    GenerationOutcome outcome;
    outcome.text              = "Hello there.";
    outcome.prompt_tokens     = 60;
    outcome.audio_tokens      = 40;
    outcome.completion_tokens = 4;
    const Json usage{{"type", "tokens"},
                     {"input_tokens", 60},
                     {"input_token_details", {{"text_tokens", 20}, {"audio_tokens", 40}}},
                     {"output_tokens", 4},
                     {"total_tokens", 64}};
    const auto json = make_transcription_encoder(parse(form({{"model", "m"}})));
    expect(Json::parse(json->body(outcome)) == Json{{"text", "Hello there."}, {"usage", usage}} &&
               std::string(json->body_type()).starts_with("application/json"),
           "the JSON answer");
    const auto text = make_transcription_encoder(parse(form({{"response_format", "text"}})));
    expect(text->body(outcome) == "Hello there.\n" &&
               std::string(text->body_type()).starts_with("text/plain"),
           "the plain text answer");
    expect(event(json->content("Hel", {})) ==
               Json{{"type", "transcript.text.delta"}, {"delta", "Hel"}},
           "a delta event");
    const auto last = json->finish(outcome);
    expect(last.size() == 1 && event(last[0]) == Json{{"type", "transcript.text.done"},
                                                      {"text", "Hello there."},
                                                      {"usage", usage}},
           "the last event");
}

} // namespace

int main() {
    test_form();
    test_answers();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
