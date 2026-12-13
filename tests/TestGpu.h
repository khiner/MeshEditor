#pragma once

#include "metal/Gpu.h"

// All engine fixtures borrow the test process's GPU from main.
inline mtl::Gpu *TestGpu{};
