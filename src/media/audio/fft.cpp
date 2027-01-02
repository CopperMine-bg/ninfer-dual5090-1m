#include "media/audio/fft.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>

namespace ninfer::media::audio {

Fft::Fft(int size) : size_(size) {
    if (size <= 0) { throw std::invalid_argument("FFT size must be positive"); }
    int rest = size;
    for (const int factor : {4, 2, 3, 5}) {
        for (; rest % factor == 0; rest /= factor) { factors_.push_back(factor); }
    }
    for (int factor = 7; rest > 1; factor += 2) {
        for (; rest % factor == 0; rest /= factor) { factors_.push_back(factor); }
    }
    roots_.resize(static_cast<std::size_t>(size));
    for (int k = 0; k < size; ++k) {
        const double angle = -2.0 * std::numbers::pi * k / size;
        roots_[static_cast<std::size_t>(k)] = {std::cos(angle), std::sin(angle)};
    }
}

void Fft::forward(std::span<const double> values, std::span<std::complex<double>> bins,
                  std::span<std::complex<double>> scratch) const {
    if (values.size() != static_cast<std::size_t>(size_) ||
        bins.size() < static_cast<std::size_t>(this->bins()) ||
        scratch.size() < static_cast<std::size_t>(this->scratch())) {
        throw std::invalid_argument("FFT spans do not match its size");
    }
    std::complex<double>* in  = scratch.data();
    std::complex<double>* out = in + size_;
    std::copy(values.begin(), values.end(), in);
    transform(in, out, size_, 1, 0);
    std::copy_n(out, this->bins(), bins.begin());
}

// Decimation in time: the transforms of the factor's interleaved parts, then their combinations.
void Fft::transform(const std::complex<double>* in, std::complex<double>* out, int size, int stride,
                    std::size_t factor) const {
    if (size == 1) {
        *out = *in;
        return;
    }
    const int parts = factors_[factor];
    const int part  = size / parts;
    for (int q = 0; q < parts; ++q) {
        transform(in + static_cast<std::ptrdiff_t>(q) * stride,
                  out + static_cast<std::ptrdiff_t>(q) * part, part, stride * parts, factor + 1);
    }
    const auto at = [&](std::complex<double>* base, int q) -> std::complex<double>& {
        return base[static_cast<std::ptrdiff_t>(q) * part];
    };
    for (int k = 0; k < part; ++k) {
        std::complex<double>* base = out + k;
        const auto turned          = [&](int q) {
            return at(base, q) * roots_[static_cast<std::size_t>(q) * k * stride];
        };
        if (parts == 2) {
            const std::complex<double> a = base[0], b = turned(1);
            at(base, 0) = a + b;
            at(base, 1) = a - b;
        } else if (parts == 4) {
            const std::complex<double> a = base[0], b = turned(1), c = turned(2), d = turned(3);
            const std::complex<double> even = a + c, odd = a - c, sum = b + d, turn = b - d;
            const std::complex<double> quarter{turn.imag(), -turn.real()}; // -i * turn
            at(base, 0) = even + sum;
            at(base, 1) = odd + quarter;
            at(base, 2) = even - sum;
            at(base, 3) = odd - quarter;
        } else {
            std::vector<std::complex<double>> parts_in(static_cast<std::size_t>(parts));
            for (int q = 0; q < parts; ++q) { parts_in[static_cast<std::size_t>(q)] = turned(q); }
            const std::size_t step = static_cast<std::size_t>(size_ / parts);
            for (int r = 0; r < parts; ++r) {
                std::complex<double> sum = parts_in[0];
                for (int q = 1; q < parts; ++q) {
                    sum += parts_in[static_cast<std::size_t>(q)] *
                           roots_[static_cast<std::size_t>(q * r % parts) * step];
                }
                at(base, r) = sum;
            }
        }
    }
}

} // namespace ninfer::media::audio
