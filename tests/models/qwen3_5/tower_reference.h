#pragma once

// What the real-weight tests of the media towers share: reading files, and rows against an FP64
// reference.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::test {

inline std::vector<std::uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

inline std::vector<double> read_doubles(const std::filesystem::path& path) {
    const auto bytes = read_bytes(path);
    std::vector<double> out(bytes.size() / sizeof(double));
    std::memcpy(out.data(), bytes.data(), out.size() * sizeof(double));
    return out;
}

template <class T>
void write_values(const std::filesystem::path& path, const std::vector<T>& values) {
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(values.data()),
               std::streamsize(values.size() * sizeof(T)));
}

// Whether every row's cosine with the reference's is at least `cosine` and the relative RMS error
// at most `rms`.
inline bool rows_match(const std::string& tower, const std::vector<float>& got,
                       const std::vector<double>& want, std::size_t width, double cosine,
                       double rms) {
    if (got.size() != want.size() || got.empty()) {
        std::cerr << "FAIL " << tower << ": " << got.size() << " values for the reference's "
                  << want.size() << '\n';
        return false;
    }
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
    const bool ok = worst >= cosine && relative <= rms;
    if (!ok) {
        std::cerr << "FAIL " << tower << ": the bounds are " << cosine << " and " << rms << '\n';
    }
    return ok;
}

} // namespace ninfer::test
