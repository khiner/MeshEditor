#pragma once

#include <algorithm>
#include <cmath>

// Use error relative to b with an absolute tolerance for magnitudes below one.
inline bool Near(double a, double b, double tolerance = 1e-6) { return std::abs(a - b) <= tolerance * std::max(1.0, std::abs(b)); }
