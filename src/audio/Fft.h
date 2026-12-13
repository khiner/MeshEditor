#pragma once

#include <span>
#include <vector>

// A forward transform followed by an inverse multiplies the real signal by its sample count.
namespace fft {
// The `n / 2 + 1` bins an `n`-sample real signal determines: `X[k] = sum(x[j] * e^(-2*pi*i*j*k/n), 0 <= j < n)`.
std::vector<std::complex<float>> RealToComplex(std::span<const float> in);

void ComplexToReal(std::span<const std::complex<float>> in, std::span<float> out);

// The same inverse over a `columns` by `rows` field, reading `columns * (rows / 2 + 1)` bins in row-major order.
void ComplexToReal2d(std::span<const std::complex<float>> in, uint32_t columns, uint32_t rows, std::span<float> out);

// Return the smallest direct length ≥ n from 2^k × {1,3,5,15} with k ≥ 4.
uint32_t DirectLength(uint32_t n);
} // namespace fft
