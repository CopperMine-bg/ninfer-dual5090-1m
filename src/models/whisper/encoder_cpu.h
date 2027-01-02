#pragma once

// Whisper's audio encoder on CPU threads, in FP32 over weights decoded at load: the device encoder
// op by op (encoder.cpp).

#include "models/whisper/config.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::whisper {

// The frames that an output of either convolution reads.
inline constexpr std::int32_t kKernel = 3;

// Matrices are row-major [out,in], a convolution [out,in,kernel], the positions [position,hidden].
struct CpuWeights {
    struct Layer {
        std::vector<float> norm1_weight, norm1_bias;
        std::vector<float> qkv, qkv_bias;
        std::vector<float> output, output_bias;
        std::vector<float> norm2_weight, norm2_bias;
        std::vector<float> fc1, fc1_bias;
        std::vector<float> fc2, fc2_bias;
    };

    Config config;
    std::vector<float> conv1, conv1_bias, conv2, conv2_bias, positions;
    std::vector<Layer> layers;
    std::vector<float> final_norm_weight, final_norm_bias;
    std::vector<float> projector1, projector1_bias, projector2, projector2_bias;

    [[nodiscard]] std::size_t bytes() const noexcept;
    // Throws unless every tensor has the size the config implies.
    void validate() const;
};

// Encodes one window of sound, rows of mel_bins BF16 values a frame, into BF16 rows of
// output_hidden values a prompt position. `threads` bounds the CPU threads (0: all). `cancelled`,
// when given, is polled between layers; a cancelled encode returns an empty vector.
[[nodiscard]] std::vector<std::uint16_t> encode_on_cpu(const CpuWeights& weights,
                                                       std::span<const std::uint16_t> mel,
                                                       unsigned threads = 0,
                                                       const std::atomic<bool>* cancelled = nullptr);

} // namespace ninfer::models::whisper
