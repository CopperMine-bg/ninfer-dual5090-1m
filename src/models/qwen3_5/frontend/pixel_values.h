#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace ninfer::models::qwen3_5::frontend {

// BF16 of an FP32 value, rounded to nearest, halves to even.
[[nodiscard]] inline std::uint16_t to_bf16(float value) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

// (x / 255 - 0.5) / 0.5 in FP32 of each byte x, as the processors of DeepSeek-V4.1, Hy4-Flash and
// MiniCPM-o 5.5 compute it.
[[nodiscard]] inline const std::array<std::uint16_t, 256>& half_normalized_values() {
    static const std::array<std::uint16_t, 256> values = [] {
        std::array<std::uint16_t, 256> out{};
        for (std::size_t value = 0; value < out.size(); ++value) {
            out[value] = to_bf16((static_cast<float>(value) / 255.0f - 0.5f) / 0.5f);
        }
        return out;
    }();
    return values;
}

} // namespace ninfer::models::qwen3_5::frontend
