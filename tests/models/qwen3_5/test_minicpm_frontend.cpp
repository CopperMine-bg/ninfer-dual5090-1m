// MiniCPM-o 5.5 in the shared frontend, against values the release's own files gave
// (tests/fixtures/minicpm_o_5_5).
//
// Pre-tokenizer: word ends of Hugging Face tokenizers' pre-tokenization under the release's
// tokenizer.json (Qwen2's split: one digit a word, marks outside words). A byte vocabulary without
// merges makes a token of every byte, so the stable frontier of a boundary at every byte is the
// last word end at or before it.
//
// Canvas positions: mrope_canvas.py's positions of short token sequences with pictures.
//
// Pictures: the slices MiniCPMVImageProcessor plans for a size, and its patches of a synthetic
// picture, in the order the tower reads them.
//
// Chat template: tools/chat_templates/minicpm_o_5_5.jinja renders conversations as the release's
// chat_template.jinja does.
//
// Prompts: a Frontend over the byte vocabulary with the release's marker tokens turns a picture
// into the release's text and canvas, and a video into one frame a second, a line each.

#include "models/qwen3_5/frontend/canvas_positions.h"
#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/digest.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/minicpm_media.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/test_access.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/registry.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#ifndef NINFER_SOURCE_DIR
#    error "NINFER_SOURCE_DIR is required"
#endif

namespace {

namespace q  = ninfer::models::qwen3_5;
namespace fi = ninfer::models::qwen3_5::frontend;
using Json   = nlohmann::ordered_json;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

std::string read_file(const std::string& relative) {
    std::ifstream file(std::string(NINFER_SOURCE_DIR) + "/" + relative, std::ios::binary);
    if (!file) { throw std::runtime_error("missing " + relative); }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::string read_fixture(const std::string& name) {
    return read_file("tests/fixtures/minicpm_o_5_5/" + name);
}

std::string chat_template() { return read_file("tools/chat_templates/minicpm_o_5_5.jinja"); }

// The marker tokens after the 256 bytes, in the fixtures' order.
constexpr std::string_view kMarkers[] = {
    "<|endoftext|>", "<|im_start|>",    "<|im_end|>",    "<think>",  "</think>",
    "<unk>",         "<image>",         "</image>",      "<slice>",  "</slice>",
    "<image_id>",    "</image_id>",     "<|audio_start|>", "<|audio_end|>", "<|tts_bos|>"};
constexpr int kMarkerId = 256, kEndOfText = 256, kImEnd = 258, kUnk = 261, kImageStart = 262,
              kImageEnd = 263, kSliceStart = 264, kSliceEnd = 265;

// GPT-2's byte-to-symbol table, which byte-level BPE vocabularies are written in.
std::string byte_level_symbol(int byte) {
    const auto visible = [](int b) {
        return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
    };
    int code = byte;
    if (!visible(byte)) {
        code = 256;
        for (int b = 0; b < byte; ++b) { code += !visible(b); }
    }
    if (code < 0x80) { return {static_cast<char>(code)}; }
    return {static_cast<char>(0xC0 | (code >> 6)), static_cast<char>(0x80 | (code & 0x3F))};
}

struct TokenizerFiles {
    std::string tokenizer, config, generation;
};

// The release's pipeline over a byte vocabulary with the marker tokens; without them no NFC either,
// so that a boundary may fall inside a character. As in the release, tokenizer_config.json does not
// say whether a BOS is added.
TokenizerFiles byte_tokenizer_files(bool markers) {
    Json vocab = Json::object(), added = Json::array();
    for (int byte = 0; byte < 256; ++byte) { vocab[byte_level_symbol(byte)] = byte; }
    for (std::size_t i = 0; markers && i < std::size(kMarkers); ++i) {
        added.push_back({{"id", kMarkerId + static_cast<int>(i)},
                         {"content", std::string(kMarkers[i])},
                         {"single_word", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"normalized", false},
                         {"special", kMarkers[i] != "<think>" && kMarkers[i] != "</think>"}});
    }
    const Json byte_level = {
        {"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}};
    TokenizerFiles files;
    files.tokenizer =
        Json{{"normalizer", markers ? Json{{"type", "NFC"}}
                                    : Json{{"type", "Sequence"}, {"normalizers", Json::array()}}},
             {"pre_tokenizer", Json::parse(read_fixture("pre_tokenizer.json"))},
             {"decoder", byte_level},
             {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}},
             {"added_tokens", added}}
            .dump();
    files.config     = Json{{"add_prefix_space", false},
                            {"bos_token", "<|im_start|>"},
                            {"eos_token", "<|im_end|>"},
                            {"pad_token", "<|endoftext|>"},
                            {"unk_token", "<unk>"}}
                           .dump();
    files.generation = Json{{"eos_token_id", markers ? Json{kImEnd, kEndOfText} : Json(0)}}.dump();
    return files;
}

q::Frontend minicpm_frontend() {
    // The resources are views the Frontend may keep.
    static const TokenizerFiles files = byte_tokenizer_files(true);
    static const std::string chat = chat_template(), images = read_fixture("preprocessor_config.json");
    q::FrontendResources resources{.tokenizer_json           = files.tokenizer,
                                   .tokenizer_config_json    = files.config,
                                   .chat_template_jinja      = chat,
                                   .generation_config_json   = files.generation,
                                   .preprocessor_config_json = images};
    resources.tokenizer             = std::make_shared<const fi::Tokenizer>(
        fi::TokenizerResources{files.tokenizer, files.config, files.generation});
    resources.public_token_count    = static_cast<std::uint32_t>(resources.tokenizer->vocab_size());
    resources.vision_patch_features = 640;
    q::FrontendOptions options;
    options.architecture = ninfer::models::Architecture::Qwen3_5Moe;
    options.max_context  = 1U << 18;
    return q::make_frontend(resources, options);
}

void test_pretokenizer() {
    const TokenizerFiles files = byte_tokenizer_files(false);
    const fi::Tokenizer tokenizer(
        fi::TokenizerResources{files.tokenizer, files.config, files.generation});
    for (const Json& item : Json::parse(read_fixture("pretokenizer_cases.json"))) {
        const std::string text = item.at("text");
        std::vector<std::size_t> boundaries(text.size() + 1);
        for (std::size_t i = 0; i < boundaries.size(); ++i) { boundaries[i] = i; }
        std::set<std::size_t> ends;
        for (const auto& boundary : tokenizer.encode_with_boundaries(text, boundaries).boundaries) {
            if (boundary.stable_frontier != 0) { ends.insert(boundary.stable_frontier); }
        }
        const auto expected = item.at("word_ends").get<std::set<std::size_t>>();
        expect(ends == expected, "word ends of " + Json(text).dump() + ": " + Json(ends).dump());
    }
}

void test_canvas_positions() {
    const fi::CanvasTokens tokens{.image_begin = kImageStart,
                                  .image_end   = kImageEnd,
                                  .slice_begin = kSliceStart,
                                  .slice_end   = kSliceEnd,
                                  .newline     = '\n'};
    for (const Json& item : Json::parse(read_fixture("canvas_cases.json"))) {
        const auto ids = item.at("ids").get<std::vector<int>>();
        std::vector<fi::CanvasTile> tiles;
        for (const Json& tile : item.at("tiles")) {
            tiles.push_back({tile[0], tile[1], tile[2], tile[3] == 1});
        }
        std::int32_t next = item.at("start");
        const auto got    = fi::canvas_positions(ids, tiles, tokens, next);
        std::vector<std::int32_t> expected;
        for (const Json& axis : item.at("positions")) {
            expected.insert(expected.end(), axis.begin(), axis.end());
        }
        expect(got == expected && next == item.at("next"),
               "canvas of " + item.at("what").get<std::string>() + ": " + Json(got).dump());
    }
}

// The fixture's synthetic picture, its first `width` x `height` pixels.
std::vector<std::uint8_t> picture(int width, int height) {
    std::vector<std::uint8_t> rgb;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < 3; ++c) {
                rgb.push_back(static_cast<std::uint8_t>(x * 7 + y * 13 + c * 101 + (x * y) % 17 * 5));
            }
        }
    }
    return rgb;
}

std::string digest(const void* data, std::size_t bytes) {
    return fi::sha256_hex(
        fi::sha256(std::span(static_cast<const std::uint8_t*>(data), bytes)));
}

void test_pictures() {
    const fi::MiniCpmMediaOptions options;
    const Json cases = Json::parse(read_fixture("image_cases.json"));
    for (const Json& item : cases.at("plans")) {
        const fi::PictureSize size{item[0], item[1]};
        const fi::MiniCpmPlan plan =
            fi::minicpm_plan(size, size, options, item[2], options.max_tokens);
        const Json got = {plan.h, plan.w, plan.slices.rows, plan.slices.columns, plan.slices.h,
                          plan.slices.w};
        expect(got == Json(item.begin() + 3, item.end()),
               "slices of " + item.dump() + ": " + got.dump());
    }
    for (const Json& item : cases.at("pictures")) {
        const fi::PictureSize size{item.at("size")[0], item.at("size")[1]};
        const auto rgb = picture(size.width, size.height);
        const fi::MiniCpmPlan plan =
            fi::minicpm_plan(size, size, options, item.at("slices"), options.max_tokens);
        std::vector<std::uint16_t> patches(plan.patches() * options.patch_features, 0xFFFF);
        fi::write_minicpm_patches(rgb, size, plan, options, patches, [] {});
        expect(digest(patches.data(), patches.size() * 2) ==
                   item.at("patches_sha256").get<std::string>(),
               "patches of " + item.at("size").dump() + " in at most " + item.at("slices").dump() +
                   " slices");
    }
}

std::vector<fi::ChatMessage> messages_of(const Json& item) {
    std::vector<fi::ChatMessage> messages;
    for (const Json& source : item.at("messages")) {
        fi::ChatMessage message;
        const std::string role = source.at("role");
        message.role           = role == "system"      ? ninfer::ChatRole::System
                                 : role == "user"      ? ninfer::ChatRole::User
                                 : role == "assistant" ? ninfer::ChatRole::Assistant
                                                       : ninfer::ChatRole::Tool;
        const Json& content    = source.at("content");
        if (content.is_array()) {
            for (const Json& part : content) {
                message.parts.push_back(part.at("type") == "image"
                                            ? fi::ChatPart::image(fi::MediaData{})
                                            : fi::ChatPart::text_part(part.at("text")));
            }
        } else {
            message.parts.push_back(fi::ChatPart::text_part(content));
        }
        message.reasoning_content = source.value("reasoning_content", "");
        for (const Json& call : source.value("tool_calls", Json::array())) {
            const Json& function = call.at("function");
            message.tool_calls.push_back({.id             = call.at("id"),
                                          .name           = function.at("name"),
                                          .arguments_json = function.at("arguments").dump()});
        }
        messages.push_back(std::move(message));
    }
    return messages;
}

void test_chat_template() {
    const auto compiled = fi::CompiledChatTemplate::resolve(chat_template(), "minicpm_o_5_5");
    int index           = 0;
    for (const Json& item : Json::parse(read_fixture("chat_cases.json"))) {
        const std::string label = "conversation " + std::to_string(index++);
        fi::ChatRenderOptions options;
        options.enable_thinking = item.value("thinking", false);
        for (const Json& tool : item.value("tools", Json::array())) {
            options.tool_jsons.push_back(tool.dump());
        }
        try {
            const auto rendered        = compiled.render(messages_of(item), options);
            const std::string expected = item.at("expected");
            expect(rendered.text == expected,
                   label + " renders\n" + rendered.text + "\ninstead of\n" + expected);
            expect(rendered.starts_in_reasoning == *options.enable_thinking,
                   label + ": starts_in_reasoning");
        } catch (const std::exception& error) { expect(false, label + ": " + error.what()); }
    }
}

// The tokens of a fixture's text, in which "<unk>*N;" stands for a run.
std::vector<ninfer::TokenId> tokens_of(std::string_view text) {
    std::vector<ninfer::TokenId> out;
    while (!text.empty()) {
        const auto marker = std::find_if(std::begin(kMarkers), std::end(kMarkers),
                                         [&](std::string_view m) { return text.starts_with(m); });
        if (marker == std::end(kMarkers)) {
            out.push_back(static_cast<unsigned char>(text.front()));
            text.remove_prefix(1);
            continue;
        }
        const int id = kMarkerId + static_cast<int>(marker - std::begin(kMarkers));
        text.remove_prefix(marker->size());
        std::size_t count = 1;
        if (id == kUnk) {
            const std::size_t end = text.find(';');
            count                 = std::stoul(std::string(text.substr(1, end - 1)));
            text.remove_prefix(end + 1);
        }
        out.insert(out.end(), count, id);
    }
    return out;
}

ninfer::MessagePart media(ninfer::MediaKind kind, std::string_view bytes, std::string type) {
    ninfer::MessagePart part;
    part.kind             = ninfer::MessagePartKind::Media;
    part.media.kind       = kind;
    part.media.bytes      = {bytes.begin(), bytes.end()};
    part.media.media_type = std::move(type);
    return part;
}

void test_image_prompt() {
    const Json item = Json::parse(read_fixture("prompt_case.json"));
    const int width = item.at("size")[0], height = item.at("size")[1];
    const auto rgb  = picture(width, height);
    std::string ppm = "P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
    ppm.append(rgb.begin(), rgb.end());
    ninfer::PromptInput input;
    input.messages = {
        {.role = ninfer::ChatRole::System, .parts = {{.text = "s"}}},
        {.role  = ninfer::ChatRole::User,
         .parts = {media(ninfer::MediaKind::Image, ppm, "image/x-portable-pixmap"),
                   {.text = "What is it?"}}}};
    input.options.enable_thinking = false;
    const auto frontend           = minicpm_frontend();
    const auto counted            = frontend.count_tokens(input);
    const auto prompt             = frontend.prepare(std::move(input));
    const auto& data              = q::FrontendTestAccess::inspect(prompt);
    expect(data.token_ids == tokens_of(item.at("text").get<std::string>()), "the picture's prompt");
    expect(counted == data.token_ids.size() && counted == item.at("tokens"), "its token count");
    expect(digest(data.positions.data(), data.positions.size() * 4) ==
                   item.at("positions_sha256").get<std::string>() &&
               data.rope_delta == item.at("next").get<int>() - item.at("tokens").get<int>(),
           "its canvas");
    // The thumbnail is one item and the equal slices another.
    const Json tiles = item.at("tiles");
    std::vector<Json> spans;
    for (const auto& vision : data.vision_items) {
        expect(vision.grid.temporal == static_cast<int>(vision.token_spans.size()),
               "a tile a segment");
        for (const auto& span : vision.token_spans) {
            spans.push_back({span.begin, vision.grid.height / 4, vision.grid.width / 4});
            expect(span.count == std::size_t(vision.grid.height) * vision.grid.width / 16,
                   "a position for 4 x 4 patches");
        }
    }
    expect(data.vision_items.size() == 2 && spans.size() == tiles.size(), "the picture's items");
    for (std::size_t i = 0; i < std::min(spans.size(), tiles.size()); ++i) {
        expect(spans[i] == Json(tiles[i].begin(), tiles[i].begin() + 3), "tile " + spans[i].dump());
    }
    std::vector<std::uint16_t> patches;
    for (const auto& payload : data.media_payloads) {
        patches.insert(patches.end(), payload->span().begin(), payload->span().end());
    }
    const Json pictures = Json::parse(read_fixture("image_cases.json")).at("pictures");
    expect(digest(patches.data(), patches.size() * 2) ==
               pictures[0].at("patches_sha256").get<std::string>(),
           "the picture's patches");
}

// Five seconds of video: five frames of 24 x 44 patches, as the release's `fps=1` extraction gives.
void test_video_prompt() {
    const std::string video = read_file("examples/cli/media/temporal_events.mp4");
    ninfer::PromptInput input;
    input.messages                = {{.role  = ninfer::ChatRole::User,
                                      .parts = {media(ninfer::MediaKind::Video, video, "video/mp4"),
                                                {.text = "x"}}}};
    input.options.enable_thinking = false;
    const auto frontend           = minicpm_frontend();
    const auto counted            = frontend.count_tokens(input);
    const auto prompt             = frontend.prepare(std::move(input));
    const auto& data              = q::FrontendTestAccess::inspect(prompt);
    std::string text              = "<|im_start|>user\n";
    for (int frame = 0; frame < 5; ++frame) { text += "<image><unk>*66;</image>\n"; }
    text += "x<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    expect(data.token_ids == tokens_of(text) && counted == data.token_ids.size(),
           "the video's prompt");
    std::size_t frames = 0;
    for (const auto& item : data.vision_items) {
        frames += item.token_spans.size();
        expect(item.modality == q::PromptModality::Video && item.grid.height == 24 &&
                   item.grid.width == 44,
               "a frame's grid");
    }
    expect(frames == 5, "five frames");
    // The frames of one video follow each other one position apart.
    const auto first = [&](std::size_t frame) {
        return data.positions[data.vision_items.front().token_spans.at(frame).begin];
    };
    expect(data.vision_items.size() == 1 && first(1) - first(0) == first(2) - first(1),
           "even steps in time");
}

} // namespace

int main() {
    try {
        test_pretokenizer();
        test_canvas_positions();
        test_pictures();
        test_chat_template();
        test_image_prompt();
        test_video_prompt();
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) { std::cout << "ok (MiniCPM-o 5.5 frontend)\n"; }
    return failures == 0 ? 0 : 1;
}
