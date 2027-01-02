// The audio tower (MiniCPM-o 5.5's Whisper encoder) against real weights (skipped without them):
//   NINFER_AUDIO_ARTIFACT   a .ninfer of the model with its audio component
//   NINFER_AUDIO_FILE       a sound file, longer than 30 seconds to have several windows
//   NINFER_AUDIO_DIR        a directory: the test writes the frontend's mel frames there (mel.bin,
//                           BF16 words, and windows.json) and the tower's rows (rows.bin, FP32
//                           [positions][text hidden]); when reference.bin is there too
//                           (tools/reference/minicpm_o_audio.py --mel mel.bin --windows windows.json
//                           --out reference.bin, FP64), the rows are checked against it
// The device tower rounds its matrices' inputs, Q, K, V and the residual to BF16; the CPU tower is
// FP32 throughout.

#include "core/arena.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "models/load_options.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/load.h"
#include "models/whisper/encoder.h"
#include "models/whisper/encoder_cpu.h"
#include "tower_reference.h"

#include <cuda_bf16.h>
#include <nlohmann/json.hpp>

#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace qwen = models::qwen3_5;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

qwen::PreparedPromptData sound(const qwen::FrontendResources& resources, const char* path) {
    const auto frontend =
        qwen::make_frontend(resources, {.vision_enabled = false, .audio_enabled = true, .max_context = 65'536});
    MessagePart part;
    part.kind        = MessagePartKind::Media;
    part.media.kind  = MediaKind::Audio;
    part.media.bytes = test::read_bytes(path);
    ChatMessage user;
    user.role = ChatRole::User;
    user.parts.push_back(std::move(part));
    PromptInput input;
    input.messages.push_back(std::move(user));
    return qwen::PreparedPromptAccess::take(frontend.prepare(std::move(input)));
}

int run(const char* artifact, const char* file, const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    DeviceContext device(0);
    device.bind_to_current_thread();
    const auto load = [&](VisionResidency residency) {
        // The tower needs none of the routed experts.
        EngineOptions options;
        options.enable_audio     = true;
        options.vision_residency = residency;
        options.expert_residency = ExpertResidency::Host;
        return qwen::load_model(artifact, models::load_options(options), device);
    };
    auto model         = load(VisionResidency::Resident);
    const auto config  = *model->config().audio;
    const auto prompt  = sound(model->resources(), file);
    nlohmann::json all = nlohmann::json::array();
    std::vector<std::uint16_t> mel;
    for (const auto& payload : prompt.media_payloads) {
        const auto values = payload->span();
        mel.insert(mel.end(), values.begin(), values.end());
        all.push_back(values.size() / config.mel_bins);
    }
    test::write_values(dir / "mel.bin", mel);
    std::ofstream(dir / "windows.json") << all.dump() << '\n';
    std::cout << "windows of mel frames: " << all.dump() << '\n';

    const std::size_t width = config.output_hidden;
    std::vector<float> rows;
    {
        const qwen::execution::Parameters parameters(*model);
        const models::whisper::Encoder encoder(config, *parameters.audio);
        for (const auto& payload : prompt.media_payloads) {
            const auto values   = payload->span();
            const auto frames   = static_cast<std::uint32_t>(values.size() / config.mel_bins);
            const auto tokens   = config.tokens(frames);
            const auto scratch  = encoder.workspace_bytes(config, *parameters.audio, frames);
            DeviceBuffer workspace(scratch), rows_out(std::size_t{tokens} * width * 2);
            Tensor output(rows_out.p, DType::BF16,
                          {static_cast<std::int32_t>(width), static_cast<std::int32_t>(tokens)});
            std::vector<__nv_bfloat16> first(tokens * width), again(first.size());
            for (auto* out : {&first, &again}) {
                const auto start = std::chrono::steady_clock::now();
                encoder.encode(values, output, DeviceSpan{workspace.p, scratch}, device.stream);
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                std::cout << "encode " << frames << " frames: "
                          << std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start)
                                 .count()
                          << " ms, scratch " << (scratch >> 20) << " MiB\n";
                CUDA_CHECK(cudaMemcpy(out->data(), output.data, out->size() * 2,
                                      cudaMemcpyDeviceToHost));
            }
            expect(std::memcmp(first.data(), again.data(), first.size() * 2) == 0,
                   "a second encoding gives the same rows");
            for (const auto value : first) { rows.push_back(__bfloat162float(value)); }
        }
    }
    test::write_values(dir / "rows.bin", rows);

    // One model at a time, for the cards that hold no two.
    model.reset();
    model = load(VisionResidency::Cpu);
    std::vector<float> cpu_rows;
    for (const auto& payload : prompt.media_payloads) {
        const auto start = std::chrono::steady_clock::now();
        for (const std::uint16_t word :
             models::whisper::encode_on_cpu(*model->cpu_audio(), payload->span())) {
            cpu_rows.push_back(std::bit_cast<float>(std::uint32_t{word} << 16U));
        }
        std::cout << "CPU encode: "
                  << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                               start)
                         .count()
                  << " ms\n";
    }

    if (!std::filesystem::exists(dir / "reference.bin")) {
        std::cout << "mel frames written to " << dir
                  << "; run tools/reference/minicpm_o_audio.py and save reference.bin\n";
        return failures;
    }
    const auto reference = test::read_doubles(dir / "reference.bin");
    failures += !test::rows_match("device", rows, reference, width, 0.98, 0.05);
    failures += !test::rows_match("CPU", cpu_rows, reference, width, 0.998, 0.01);
    return failures;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_AUDIO_ARTIFACT");
    const char* file     = std::getenv("NINFER_AUDIO_FILE");
    const char* dir      = std::getenv("NINFER_AUDIO_DIR");
    if (artifact == nullptr || file == nullptr || dir == nullptr) {
        std::cout << "SKIP: set NINFER_AUDIO_ARTIFACT, NINFER_AUDIO_FILE and NINFER_AUDIO_DIR\n";
        return 77;
    }
    try {
        const int failed = run(artifact, file, dir);
        std::cout << (failed == 0 ? "PASS" : "FAIL") << " audio tower real\n";
        return failed == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "audio tower: " << error.what() << '\n';
        return 1;
    }
}
