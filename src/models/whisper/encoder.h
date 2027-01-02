#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "models/tower_block.h"
#include "models/whisper/config.h"
#include "ninfer/ops/weight_input.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::whisper {

// The tower's native operands. A convolution's weight is [kernel,in,out] and the position table
// [hidden,num_positions].
struct Parameters {
    Tensor conv1, conv1_bias, conv2, conv2_bias, positions;
    std::vector<TowerBlock> layers;
    TowerNorm final_norm;
    ops::SingleProjectionWeight projector1, projector2;
    Tensor projector1_bias, projector2_bias;
};

// Told before the encoder reads each group of its weights, for a tower whose weights arrive in
// borrowed memory while it runs.
class WeightArrival {
public:
    virtual ~WeightArrival() = default;
    // The convolutions and positions.
    virtual void stem(cudaStream_t stream)                       = 0;
    virtual void layer(std::uint32_t index, cudaStream_t stream) = 0;
    // The last norm and the projector.
    virtual void head(cudaStream_t stream) = 0;
};

class Encoder {
public:
    Encoder(const Config& config, const Parameters& parameters) noexcept
        : config_(config), parameters_(parameters) {}

    // Workspace of a window of `mel_frames`, and the bytes at its start that the last step still
    // reads while it writes the output: an output that shares the workspace lies past them.
    [[nodiscard]] static std::size_t workspace_bytes(const Config& config,
                                                     const Parameters& parameters,
                                                     std::uint32_t mel_frames);
    [[nodiscard]] static std::size_t output_floor_bytes(const Config& config,
                                                        std::uint32_t mel_frames);

    // Encodes one window of sound, rows of mel_bins BF16 values a frame, into `output`: contiguous
    // BF16 [output_hidden, tokens(frames)]. The mel rows stay unchanged until the stream has run.
    void encode(std::span<const std::uint16_t> mel, Tensor& output, DeviceSpan workspace,
                cudaStream_t stream, WeightArrival* arrival = nullptr) const;

private:
    const Config& config_;
    const Parameters& parameters_;
};

} // namespace ninfer::models::whisper
