#pragma once

#include "metal/Gpu.h"

// The mtl::Gpu every engine fixture of the test process borrows, which the test's main owns.
inline mtl::Gpu *TestGpu{};
