// The Vision tower with a window merger (MiniCPM-o 5.5) against real weights (skipped without them):
//   NINFER_WINDOWED_VISION_ARTIFACT   a .ninfer of the model with its vision component
//   NINFER_WINDOWED_VISION_IMAGE      an image file, larger than one tile to have slices
//   NINFER_WINDOWED_VISION_DIR        a directory: the test writes the frontend's patches there
//                                     (patches.bin, BF16 words, and grids.json) and the tower's rows
//                                     (rows.bin, FP32 [cells][text hidden]); when reference.bin is
//                                     there too (tools/reference/minicpm_o_vision.py --patches
//                                     patches.bin --grids grids.json --out reference.bin, FP64),
//                                     the rows are checked against it
// The device tower rounds its matrices' inputs, Q, K, V and the residual to BF16, as the release's own
// run does. On the release's highway.png that run is 3.5% (relative RMS) from the FP64 reference and
// its worst row's cosine 0.966; the bounds here are 5% and 0.9. The CPU tower, FP32 throughout,
// holds 1% and 0.998.

#include "core/arena.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "models/load_options.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/execution/vision_cpu.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/program/vision_control.h"

#include <cuda_bf16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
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

std::vector<std::uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void compare(const std::string& tower, const std::vector<float>& got,
             const std::vector<double>& want, std::size_t width, double cosine, double rms) {
    expect(got.size() == want.size(), "the reference holds the image's cells");
    if (got.size() != want.size()) { return; }
    double error = 0.0, norm = 0.0, worst = 1.0;
    for (std::size_t row = 0; row < got.size() / width; ++row) {
        double dot = 0.0, a = 0.0, b = 0.0;
        for (std::size_t c = 0; c < width; ++c) {
            const double x = got[row * width + c], y = want[row * width + c];
            dot += x * y;
            a += x * x;
            b += y * y;
            error += (x - y) * (x - y);
        }
        norm += b;
        worst = std::min(worst, dot / std::sqrt(a * b));
    }
    const double relative = std::sqrt(error / norm);
    std::cout << tower << ": worst row cosine " << worst << ", relative RMS error " << relative
              << '\n';
    expect(worst >= cosine, tower + ": a row's cosine is below " + std::to_string(cosine));
    expect(relative <= rms, tower + ": relative RMS error above " + std::to_string(rms));
}

qwen::PreparedPromptData picture(const qwen::FrontendResources& resources, const char* path) {
    const auto frontend =
        qwen::make_frontend(resources, {.vision_enabled = true, .max_context = 8192});
    MessagePart image;
    image.kind        = MessagePartKind::Media;
    image.media.kind  = MediaKind::Image;
    image.media.bytes = read_bytes(path);
    ChatMessage user;
    user.role = ChatRole::User;
    user.parts.push_back(std::move(image));
    PromptInput input;
    input.messages.push_back(std::move(user));
    return qwen::PreparedPromptAccess::take(frontend.prepare(std::move(input)));
}

int run(const char* artifact, const char* image, const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    DeviceContext device(0);
    device.bind_to_current_thread();
    const auto load = [&](VisionResidency residency) {
        // The tower needs none of the routed experts.
        EngineOptions options;
        options.enable_vision    = true;
        options.vision_residency = residency;
        options.expert_residency = ExpertResidency::Host;
        return qwen::load_model(artifact, models::load_options(options), device);
    };
    auto model        = load(VisionResidency::Resident);
    const auto config = *model->config().vision;
    expect(config.window_merger.has_value(), "the artifact's tower has a window merger");
    const auto prompt = picture(model->resources(), image);
    const auto plan   = qwen::plan_vision_control(prompt, config);
    const auto control = qwen::build_vision_control(prompt, plan, 0);

    std::uint32_t largest = 0;
    nlohmann::json grids  = nlohmann::json::array();
    {
        std::ofstream out(dir / "patches.bin", std::ios::binary);
        for (std::size_t i = 0; i < control.items.size(); ++i) {
            const auto& grid  = control.items[i].grid;
            const auto values = prompt.media_payloads[i]->span();
            out.write(reinterpret_cast<const char*>(values.data()),
                      std::streamsize(values.size_bytes()));
            grids.push_back({grid.temporal, grid.height, grid.width});
            largest = std::max(largest, std::uint32_t(control.items[i].merged_count));
        }
        std::ofstream(dir / "grids.json") << grids.dump() << '\n';
    }
    std::cout << "tiles x h x w in patches: " << grids.dump() << '\n';

    const std::size_t width = model->config().text.hidden_size;
    std::vector<float> rows;
    {
        const qwen::execution::Parameters parameters(*model);
        const qwen::execution::VisionContext tower(device, parameters);
        const auto workspace = qwen::execution::VisionContext::plan_workspace(
            config, *parameters.vision, largest, 1);
        DeviceBuffer backing(workspace.capacity_bytes);
        const DeviceSpan span{backing.p, workspace.capacity_bytes};
        std::cout << "scratch for " << largest << " positions: " << (workspace.capacity_bytes >> 20)
                  << " MiB\n";
        for (std::size_t i = 0; i < control.items.size(); ++i) {
            const auto& item = control.items[i];
            Tensor output =
                qwen::execution::VisionContext::bind_output(span, workspace, item.merged_count);
            std::vector<__nv_bfloat16> first(item.merged_count * width), again(first.size());
            for (auto* out : {&first, &again}) {
                const auto start = std::chrono::steady_clock::now();
                tower.encode({prompt.media_payloads[i]->span(), &item}, output, span, workspace);
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                std::cout << "encode: "
                          << std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start)
                                 .count()
                          << " ms\n";
                CUDA_CHECK(cudaMemcpy(out->data(), output.data, out->size() * 2,
                                      cudaMemcpyDeviceToHost));
            }
            expect(std::memcmp(first.data(), again.data(), first.size() * 2) == 0,
                   "a second encoding gives the same rows");
            for (const auto value : first) { rows.push_back(__bfloat162float(value)); }
        }
    }
    std::ofstream(dir / "rows.bin", std::ios::binary)
        .write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.size() * 4));

    // One model at a time, for the cards that hold no two.
    model.reset();
    model = load(VisionResidency::Cpu);
    std::vector<float> cpu_rows;
    for (std::size_t i = 0; i < control.items.size(); ++i) {
        for (const std::uint16_t word : qwen::execution::encode_vision_on_cpu(
                 *model->cpu_vision(), prompt.media_payloads[i]->span(), control.items[i])) {
            cpu_rows.push_back(std::bit_cast<float>(std::uint32_t{word} << 16U));
        }
    }

    if (!std::filesystem::exists(dir / "reference.bin")) {
        std::cout << "patches written to " << dir
                  << "; run tools/reference/minicpm_o_vision.py and save reference.bin\n";
        return failures;
    }
    const auto bytes = read_bytes(dir / "reference.bin");
    std::vector<double> reference(bytes.size() / sizeof(double));
    std::memcpy(reference.data(), bytes.data(), reference.size() * sizeof(double));
    compare("device", rows, reference, width, 0.9, 0.05);
    compare("CPU", cpu_rows, reference, width, 0.998, 0.01);
    return failures;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_WINDOWED_VISION_ARTIFACT");
    const char* image    = std::getenv("NINFER_WINDOWED_VISION_IMAGE");
    const char* dir      = std::getenv("NINFER_WINDOWED_VISION_DIR");
    if (artifact == nullptr || image == nullptr || dir == nullptr) {
        std::cout << "SKIP: set NINFER_WINDOWED_VISION_ARTIFACT, _IMAGE and _DIR\n";
        return 77;
    }
    try {
        const int failed = run(artifact, image, dir);
        std::cout << (failed == 0 ? "PASS" : "FAIL") << " windowed vision real\n";
        return failed == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "windowed vision: " << error.what() << '\n';
        return 1;
    }
}
