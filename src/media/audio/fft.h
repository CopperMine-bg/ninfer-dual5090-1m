#pragma once

#include <complex>
#include <span>
#include <vector>

namespace ninfer::media::audio {

// The discrete Fourier transform of `size` real values, for any size; fast where its prime factors
// are small. Holds its tables only, so one object serves many threads.
class Fft {
public:
    explicit Fft(int size);

    [[nodiscard]] int size() const noexcept { return size_; }
    [[nodiscard]] int bins() const noexcept { return size_ / 2 + 1; }
    // Values a caller keeps for forward().
    [[nodiscard]] int scratch() const noexcept { return 2 * size_; }

    // bins[k] = the sum over n of values[n] * exp(-2 pi i k n / size), for k from 0 to size / 2.
    void forward(std::span<const double> values, std::span<std::complex<double>> bins,
                 std::span<std::complex<double>> scratch) const;

private:
    void transform(const std::complex<double>* in, std::complex<double>* out, int size, int stride,
                   std::size_t factor) const;

    int size_ = 0;
    std::vector<int> factors_;
    std::vector<std::complex<double>> roots_; // exp(-2 pi i k / size)
};

} // namespace ninfer::media::audio
