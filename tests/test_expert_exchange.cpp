// The exchange of expert parallelism (ExpertParallelExchange): rank 0's input and every other
// rank's reply arrive byte for byte, eagerly and in a captured graph that is replayed with new
// bytes, for payloads that travel as words, as copies, and a mix of both in one graph, from rank
// 0's stream and from one that forks from it for the call. Every device takes part
// where the host has several; with one, two ranks share it and all payloads are copied.

#include "core/decode_graph.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_parallel.h"

#include "cuda_availability.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

using Bytes = std::vector<std::uint8_t>;

struct Call {
    std::size_t input, reply;
};

int run(const ninfer::DeviceContext& device, const std::vector<Call>& calls, bool graph_waits,
        bool forks) {
    std::size_t input = 0, reply = 0;
    for (const Call& call : calls) {
        input = std::max(input, call.input);
        reply = std::max(reply, call.reply);
    }
    // A peer returns its input beside bytes of its own, `reply` of them in all.
    ninfer::ExpertParallelExchange exchange(device, input, reply, false, graph_waits);
    const std::size_t ranks = device.size();
    const auto root_stream  = device.rank(0).stream;
    std::vector<ninfer::DeviceBuffer> sources, own(ranks), results;
    ninfer::RankBinding root(device, 0);
    for (const Call& call : calls) {
        sources.emplace_back(call.input);
        results.emplace_back(call.reply * (ranks - 1));
    }
    for (std::size_t r = 1; r < ranks; ++r) {
        ninfer::RankBinding bind(device, r);
        own[r] = ninfer::DeviceBuffer(reply);
    }
    struct Fork {
        cudaStream_t stream = nullptr;
        cudaEvent_t begin = nullptr, end = nullptr;

        Fork() {
            CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&begin, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&end, cudaEventDisableTiming));
        }
        ~Fork() {
            (void)cudaStreamDestroy(stream);
            (void)cudaEventDestroy(begin);
            (void)cudaEventDestroy(end);
        }
    } fork;
    const auto pass = [&] {
        for (std::size_t c = 0; c < calls.size(); ++c) {
            const auto [in, out] = calls[c];
            const auto stream    = forks ? fork.stream : root_stream;
            if (forks) {
                CUDA_CHECK(cudaEventRecord(fork.begin, root_stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream, fork.begin, 0));
            }
            const auto slot      = exchange.send(sources[c].p, in, stream);
            for (std::size_t r = 1; r < ranks; ++r) {
                ninfer::RankBinding bind(device, r);
                const auto peer    = device.rank(r).stream;
                const void* landed = exchange.receive(r, in, slot, peer);
                auto* part         = static_cast<std::uint8_t*>(exchange.part(r));
                CUDA_CHECK(cudaMemcpyAsync(part, own[r].p, out, cudaMemcpyDeviceToDevice, peer));
                CUDA_CHECK(cudaMemcpyAsync(part, landed, std::min(in, out),
                                           cudaMemcpyDeviceToDevice, peer));
                exchange.reply(r, out, slot, peer);
            }
            const auto arrived = exchange.collect(stream);
            for (std::size_t r = 1; r < ranks; ++r) {
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<std::uint8_t*>(results[c].p) + (r - 1) * out, arrived[r - 1], out,
                    cudaMemcpyDeviceToDevice, stream));
            }
            if (forks) {
                CUDA_CHECK(cudaEventRecord(fork.end, stream));
                CUDA_CHECK(cudaStreamWaitEvent(root_stream, fork.end, 0));
            }
        }
    };
    std::mt19937 rng(7);
    int failures     = 0;
    const auto check = [&](const char* label, const std::function<void()>& execute) {
        const auto random = [&](const ninfer::DeviceBuffer& to) {
            Bytes bytes(to.bytes);
            for (auto& b : bytes) { b = std::uint8_t(rng()); }
            CUDA_CHECK(cudaMemcpy(to.p, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
            // A copy from pageable memory may return before the card holds it.
            CUDA_CHECK(cudaDeviceSynchronize());
            return bytes;
        };
        std::vector<Bytes> in, fill(ranks);
        for (const auto& source : sources) { in.push_back(random(source)); }
        for (std::size_t r = 1; r < ranks; ++r) {
            ninfer::RankBinding bind(device, r);
            fill[r] = random(own[r]);
        }
        execute();
        CUDA_CHECK(ninfer::wait_for_stream(root_stream));
        for (std::size_t c = 0; c < calls.size(); ++c) {
            Bytes got(results[c].bytes);
            CUDA_CHECK(cudaMemcpy(got.data(), results[c].p, got.size(), cudaMemcpyDeviceToHost));
            for (std::size_t r = 1; r < ranks; ++r) {
                Bytes want(fill[r].begin(), fill[r].begin() + std::ptrdiff_t(calls[c].reply));
                std::copy_n(in[c].begin(), std::min(calls[c].input, calls[c].reply), want.begin());
                if (!std::equal(want.begin(), want.end(),
                                got.begin() + std::ptrdiff_t((r - 1) * calls[c].reply))) {
                    std::cerr << label << ": call " << c << " (" << calls[c].input << " and "
                              << calls[c].reply << " bytes), rank " << r << " differs\n";
                    ++failures;
                }
            }
        }
    };
    check("eager", pass);
    ninfer::DecodeGraphDefinition definition;
    definition.capture(root_stream, pass);
    ninfer::DecodeGraphExecutable graph;
    graph.instantiate(definition);
    graph.upload(root_stream);
    for (int i = 0; i < 5; ++i) { check("replayed", [&] { graph.launch(root_stream); }); }
    check("eager after a graph", pass);
    check("replayed after an eager pass", [&] { graph.launch(root_stream); });
    return failures;
}

} // namespace

int main() {
    int count        = 0;
    const auto error = cudaGetDeviceCount(&count);
    if (ninfer::test::cuda_unavailable(error) || count == 0) { return 77; }
    try {
        std::vector<int> ids(std::size_t(std::clamp(count, 1, 4)));
        std::iota(ids.begin(), ids.end(), 0);
        if (count == 1) { ids.push_back(0); }
        const ninfer::DeviceContext device(ids);
        constexpr std::size_t words  = ninfer::ExpertParallelExchange::kWordBytes;
        constexpr std::size_t direct = ninfer::ExpertParallelExchange::kPeerWordBytes;
        int failures                 = 0;
        for (const bool waits : {false, true}) {
            for (const bool forks : {false, true}) {
                failures +=
                    run(device, {{1540, 15360}, {6144, 36864}, {2, 2}, {4098, 6}}, waits, forks);
                failures += run(device, {{words, words}, {1540, direct}, {2 * words, 1540},
                                         {direct + words, direct + words}, {1540, 1540}},
                                waits, forks);
            }
        }
        if (failures) { return 1; }
        std::cout << "expert exchange over " << ids.size() << " ranks on " << count
                  << " devices passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
