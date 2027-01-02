#pragma once

// The operations of an encoder tower on CPU threads, in FP32 over feature-major activations: row r
// of a Matrix holds feature r of every token.

#include "core/worker_group.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::tower_cpu {

inline float bf16_to_f32(std::uint16_t word) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(word) << 16U);
}

inline std::uint16_t f32_to_bf16(float value) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    if (std::isnan(value)) { return static_cast<std::uint16_t>((bits >> 16U) | 0x40U); }
    const std::uint32_t rounding = 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>((bits + rounding) >> 16U);
}

// A fork-join team kept for one encode, so the few hundred parallel sections of an item do not
// each create threads.
class Team {
public:
    explicit Team(unsigned threads) : size_(std::max(1U, threads)) {
        workers_.reserve(size_ - 1);
        for (unsigned index = 1; index < size_; ++index) {
            workers_.start([this, index] { serve(index); });
        }
    }

    Team(const Team&)            = delete;
    Team& operator=(const Team&) = delete;

    // Runs fn(begin, end) over [0, count) in contiguous slices of at least `grain`, one per member.
    template <class Fn>
    void run(std::size_t count, std::size_t grain, Fn&& fn) {
        if (count == 0) { return; }
        const std::size_t slices =
            std::max<std::size_t>(1, std::min<std::size_t>(size_, (count + grain - 1) / grain));
        const std::size_t step = (count + slices - 1) / slices;
        const auto slice       = [&](unsigned index) {
            const std::size_t begin = std::min(count, index * step);
            const std::size_t end   = std::min(count, begin + step);
            if (begin < end) { fn(begin, end); }
        };
        if (slices == 1) {
            slice(0);
            return;
        }
        {
            const std::lock_guard lock(mutex_);
            job_       = slice;
            active_    = static_cast<unsigned>(slices);
            remaining_ = static_cast<unsigned>(slices - 1);
            ++generation_;
        }
        wake_.notify_all();
        slice(0);
        std::unique_lock lock(mutex_);
        done_.wait(lock, [&] { return remaining_ == 0; });
    }

private:
    void serve(unsigned index) {
        std::uint64_t seen = 0;
        for (;;) {
            std::function<void(unsigned)> job;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [&] { return stopping_ || generation_ != seen; });
                if (stopping_) { return; }
                seen = generation_;
                if (index >= active_) { continue; }
                job = job_;
            }
            job(index);
            {
                const std::lock_guard lock(mutex_);
                --remaining_;
            }
            done_.notify_one();
        }
    }

    unsigned size_ = 1;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable done_;
    std::function<void(unsigned)> job_;
    std::uint64_t generation_ = 0;
    unsigned active_          = 0;
    unsigned remaining_       = 0;
    bool stopping_            = false;
    WorkerGroup<> workers_{mutex_, stopping_, wake_};
};

// Activations are feature-major: row r holds feature r across every token, so each op below
// streams contiguous token runs.
struct Matrix {
    std::int32_t rows = 0;
    std::int32_t cols = 0;
    std::vector<float> data;

    Matrix() = default;

    Matrix(std::int32_t r, std::int32_t c)
        : rows(r), cols(c), data(static_cast<std::size_t>(r) * static_cast<std::size_t>(c)) {}

    [[nodiscard]] float* row(std::int32_t r) {
        return data.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols);
    }

    [[nodiscard]] const float* row(std::int32_t r) const {
        return data.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols);
    }
};

inline constexpr std::int32_t kTileRows   = 4;
inline constexpr std::int32_t kTileTokens = 16;

// y rows [row, row + kTileRows) of W x + bias over one packed token panel ([k, kTileTokens],
// contiguous), accumulated as a register tile over the whole inner dimension.
inline void linear_tile(const float* w, std::int32_t k, const float* bias, const float* panel,
                 std::int32_t width, Matrix& y, std::int32_t row, std::int32_t token) {
    float acc[kTileRows][kTileTokens];
    for (int r = 0; r < kTileRows; ++r) {
        for (int t = 0; t < kTileTokens; ++t) { acc[r][t] = bias[row + r]; }
    }
    const float* rows[kTileRows];
    for (int r = 0; r < kTileRows; ++r) { rows[r] = w + static_cast<std::size_t>(row + r) * k; }
    for (std::int32_t inner = 0; inner < k; ++inner) {
        const float* xs = panel + static_cast<std::size_t>(inner) * kTileTokens;
        for (int r = 0; r < kTileRows; ++r) {
            const float weight = rows[r][inner];
            for (int t = 0; t < kTileTokens; ++t) { acc[r][t] += weight * xs[t]; }
        }
    }
    for (int r = 0; r < kTileRows; ++r) {
        float* out = y.row(row + r) + token;
        for (std::int32_t t = 0; t < width; ++t) { out[t] = acc[r][t]; }
    }
}

inline void linear_row(const float* w, std::int32_t k, const float* bias, const float* panel,
                std::int32_t width, Matrix& y, std::int32_t row, std::int32_t token) {
    float acc[kTileTokens];
    for (float& value : acc) { value = bias[row]; }
    const float* weights = w + static_cast<std::size_t>(row) * k;
    for (std::int32_t inner = 0; inner < k; ++inner) {
        const float* xs = panel + static_cast<std::size_t>(inner) * kTileTokens;
        for (int t = 0; t < kTileTokens; ++t) { acc[t] += weights[inner] * xs[t]; }
    }
    float* out = y.row(row) + token;
    for (std::int32_t t = 0; t < width; ++t) { out[t] = acc[t]; }
}

// y = W x + bias, W row-major [n, k], x feature-major [k, T], y feature-major [n, T]. Each member
// copies one token panel at a time into contiguous storage: rows of x sit a power-of-two stride
// apart at typical token counts, which would fold a whole panel onto a few cache sets.
inline void linear(const std::vector<float>& w, const std::vector<float>& bias, std::int32_t n,
            const Matrix& x, Matrix& y, Team& team) {
    const std::int32_t k = x.rows;
    if (w.size() != static_cast<std::size_t>(n) * static_cast<std::size_t>(k) ||
        bias.size() != static_cast<std::size_t>(n) || y.rows != n || y.cols != x.cols) {
        throw std::logic_error("CPU tower: projection extents do not match");
    }
    const std::int32_t tokens = x.cols;
    const std::int32_t groups = (n + kTileRows - 1) / kTileRows;
    team.run(static_cast<std::size_t>(groups), 4, [&](std::size_t begin, std::size_t end) {
        std::vector<float> panel(static_cast<std::size_t>(k) * kTileTokens);
        for (std::int32_t token = 0; token < tokens; token += kTileTokens) {
            const std::int32_t width = std::min(kTileTokens, tokens - token);
            for (std::int32_t inner = 0; inner < k; ++inner) {
                float* target = panel.data() + static_cast<std::size_t>(inner) * kTileTokens;
                std::copy_n(x.row(inner) + token, width, target);
                std::fill(target + width, target + kTileTokens, 0.0F);
            }
            for (auto group = static_cast<std::int32_t>(begin);
                 group < static_cast<std::int32_t>(end); ++group) {
                const std::int32_t row = group * kTileRows;
                if (row + kTileRows <= n) {
                    linear_tile(w.data(), k, bias.data(), panel.data(), width, y, row, token);
                } else {
                    for (std::int32_t r = row; r < n; ++r) {
                        linear_row(w.data(), k, bias.data(), panel.data(), width, y, r, token);
                    }
                }
            }
        }
    });
}

// Per-token LayerNorm over the feature rows, eps inside the square root as on the device.
inline void layer_norm(const Matrix& x, const std::vector<float>& weight,
                       const std::vector<float>& bias, float epsilon, Matrix& y, Team& team) {
    const std::int32_t features = x.rows;
    team.run(static_cast<std::size_t>(x.cols), 64, [&](std::size_t begin, std::size_t end) {
        const auto first = static_cast<std::int32_t>(begin);
        const auto count = static_cast<std::int32_t>(end - begin);
        std::vector<float> mean(static_cast<std::size_t>(count), 0.0F);
        std::vector<float> variance(static_cast<std::size_t>(count), 0.0F);
        for (std::int32_t r = 0; r < features; ++r) {
            const float* xs = x.row(r) + first;
            for (std::int32_t t = 0; t < count; ++t) { mean[t] += xs[t]; }
        }
        for (float& value : mean) { value /= static_cast<float>(features); }
        for (std::int32_t r = 0; r < features; ++r) {
            const float* xs = x.row(r) + first;
            for (std::int32_t t = 0; t < count; ++t) {
                const float centered = xs[t] - mean[t];
                variance[t] += centered * centered;
            }
        }
        for (float& value : variance) {
            value = 1.0F / std::sqrt(value / static_cast<float>(features) + epsilon);
        }
        for (std::int32_t r = 0; r < features; ++r) {
            const float* xs = x.row(r) + first;
            float* ys       = y.row(r) + first;
            for (std::int32_t t = 0; t < count; ++t) {
                ys[t] = (xs[t] - mean[t]) * variance[t] * weight[r] + bias[r];
            }
        }
    });
}

inline void add_into(Matrix& x, const Matrix& delta, Team& team) {
    team.run(x.data.size(), 1U << 16U, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) { x.data[i] += delta.data[i]; }
    });
}

inline void gelu_tanh(Matrix& x, Team& team) {
    constexpr float kScale = 0.7978845608028654F; // sqrt(2 / pi)
    team.run(x.data.size(), 1U << 16U, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            const float value = x.data[i];
            x.data[i] = 0.5F * value *
                        (1.0F + std::tanh(kScale * (value + 0.044715F * value * value * value)));
        }
    });
}

inline void gelu_exact(Matrix& x, Team& team) {
    constexpr float kInverseSqrt2 = 0.7071067811865476F;
    team.run(x.data.size(), 1U << 16U, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            const float value = x.data[i];
            x.data[i]         = 0.5F * value * (1.0F + std::erf(value * kInverseSqrt2));
        }
    });
}

// Queries [query, query + queries) see keys [key, key + keys).
struct AttentionRegion {
    std::int32_t query = 0, queries = 0, key = 0, keys = 0;
};

// Dense bidirectional attention inside each segment of `segment` consecutive tokens (one video
// frame group or one image).
inline std::vector<AttentionRegion> segment_regions(std::int32_t tokens, std::int32_t segment) {
    std::vector<AttentionRegion> out;
    for (std::int32_t first = 0; first < tokens; first += segment) {
        out.push_back({first, segment, first, segment});
    }
    return out;
}

// Attention in blocks of `block` tokens: each sees itself whole and everything before it.
inline std::vector<AttentionRegion> block_causal_regions(std::int32_t tokens, std::int32_t block) {
    std::vector<AttentionRegion> out;
    for (std::int32_t first = 0; first < tokens; first += block) {
        const std::int32_t end = std::min(tokens, first + block);
        out.push_back({first, end - first, 0, end});
    }
    return out;
}

// Scaled dot-product attention per head over the packed query, key and value rows of `qkv`. Both
// passes walk the keys in blocks so a query block's scores stay in the first-level cache.
inline void attention(const Matrix& qkv, std::int32_t hidden, std::int32_t heads,
                      const std::vector<AttentionRegion>& regions, Matrix& out, Team& team) {
    constexpr std::int32_t kQueries = 32;
    constexpr std::int32_t kKeys    = 256;
    const std::int32_t head_dim     = hidden / heads;
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));
    std::vector<AttentionRegion> blocks;
    for (const AttentionRegion& region : regions) {
        for (std::int32_t first = 0; first < region.queries; first += kQueries) {
            blocks.push_back({region.query + first, std::min(kQueries, region.queries - first),
                              region.key, region.keys});
        }
    }
    const std::size_t tasks = static_cast<std::size_t>(heads) * blocks.size();
    team.run(tasks, 1, [&](std::size_t begin, std::size_t end) {
        std::vector<float> scores;
        std::vector<float> result(static_cast<std::size_t>(kQueries) * head_dim);
        for (std::size_t task = begin; task < end; ++task) {
            const auto head                    = static_cast<std::int32_t>(task / blocks.size());
            const auto [q0, qn, s0, segment] = blocks[task % blocks.size()];
            const std::int32_t row = head * head_dim;
            scores.resize(static_cast<std::size_t>(kQueries) * segment);
            for (std::int32_t k0 = 0; k0 < segment; k0 += kKeys) {
                const std::int32_t kn = std::min(kKeys, segment - k0);
                for (std::int32_t q = 0; q < qn; ++q) {
                    std::fill_n(scores.data() + static_cast<std::size_t>(q) * segment + k0, kn,
                                0.0F);
                }
                for (std::int32_t d = 0; d < head_dim; ++d) {
                    const float* queries = qkv.row(row + d) + q0;
                    const float* keys    = qkv.row(hidden + row + d) + s0 + k0;
                    for (std::int32_t q = 0; q < qn; ++q) {
                        const float coefficient = queries[q] * scale;
                        float* line = scores.data() + static_cast<std::size_t>(q) * segment + k0;
                        for (std::int32_t key = 0; key < kn; ++key) {
                            line[key] += coefficient * keys[key];
                        }
                    }
                }
            }
            for (std::int32_t q = 0; q < qn; ++q) {
                float* line   = scores.data() + static_cast<std::size_t>(q) * segment;
                const float m = *std::max_element(line, line + segment);
                float sum     = 0.0F;
                for (std::int32_t key = 0; key < segment; ++key) {
                    line[key] = std::exp(line[key] - m);
                    sum += line[key];
                }
                const float inverse = 1.0F / sum;
                for (std::int32_t key = 0; key < segment; ++key) { line[key] *= inverse; }
            }
            std::fill(result.begin(), result.end(), 0.0F);
            for (std::int32_t k0 = 0; k0 < segment; k0 += kKeys) {
                const std::int32_t kn = std::min(kKeys, segment - k0);
                for (std::int32_t d = 0; d < head_dim; ++d) {
                    const float* values = qkv.row(2 * hidden + row + d) + s0 + k0;
                    for (std::int32_t q = 0; q < qn; ++q) {
                        const float* line =
                            scores.data() + static_cast<std::size_t>(q) * segment + k0;
                        float lanes[8]{};
                        std::int32_t key = 0;
                        for (; key + 8 <= kn; key += 8) {
                            for (int lane = 0; lane < 8; ++lane) {
                                lanes[lane] += line[key + lane] * values[key + lane];
                            }
                        }
                        float sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +
                                    ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
                        for (; key < kn; ++key) { sum += line[key] * values[key]; }
                        result[static_cast<std::size_t>(q) * head_dim + d] += sum;
                    }
                }
            }
            for (std::int32_t d = 0; d < head_dim; ++d) {
                float* target = out.row(row + d) + q0;
                for (std::int32_t q = 0; q < qn; ++q) {
                    target[q] = result[static_cast<std::size_t>(q) * head_dim + d];
                }
            }
        }
    });
}

// Each `group` consecutive tokens' features as one token's: feature c * rows + h of token v is
// feature h of token v * group + c.
inline Matrix gather(const Matrix& x, std::int32_t group) {
    Matrix out(x.rows * group, x.cols / group);
    for (std::int32_t c = 0; c < group; ++c) {
        for (std::int32_t h = 0; h < x.rows; ++h) {
            const float* source = x.row(h);
            float* target       = out.row(c * x.rows + h);
            for (std::int32_t v = 0; v < out.cols; ++v) { target[v] = source[v * group + c]; }
        }
    }
    return out;
}

inline Matrix mean_columns(const Matrix& x, std::int32_t group) {
    Matrix out(x.rows, x.cols / group);
    for (std::int32_t h = 0; h < x.rows; ++h) {
        const float* source = x.row(h);
        float* target       = out.row(h);
        for (std::int32_t v = 0; v < out.cols; ++v) {
            float sum = 0.0F;
            for (std::int32_t c = 0; c < group; ++c) { sum += source[v * group + c]; }
            target[v] = sum / static_cast<float>(group);
        }
    }
    return out;
}

// Each encode spreads over every core, so concurrent sessions take turns rather than oversubscribe.
inline std::mutex& encode_turn() {
    static std::mutex turn;
    return turn;
}

// BF16 rows of x.rows values a token, as a tower takes its input.
inline Matrix read_rows(std::span<const std::uint16_t> values, std::int32_t features, Team& team) {
    Matrix out(features, static_cast<std::int32_t>(values.size() / features));
    team.run(static_cast<std::size_t>(out.cols), 64, [&](std::size_t begin, std::size_t end) {
        for (std::size_t t = begin; t < end; ++t) {
            const std::uint16_t* source = values.data() + t * features;
            for (std::int32_t f = 0; f < features; ++f) { out.row(f)[t] = bf16_to_f32(source[f]); }
        }
    });
    return out;
}

// The same rows out, as prefill takes a tower's embeddings.
inline std::vector<std::uint16_t> write_rows(const Matrix& x) {
    std::vector<std::uint16_t> out(x.data.size());
    for (std::int32_t f = 0; f < x.rows; ++f) {
        const float* source = x.row(f);
        for (std::int32_t t = 0; t < x.cols; ++t) {
            out[static_cast<std::size_t>(t) * x.rows + f] = f32_to_bf16(source[t]);
        }
    }
    return out;
}

} // namespace ninfer::models::tower_cpu
