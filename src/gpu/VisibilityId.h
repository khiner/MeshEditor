#pragma once

#include "gpu/Types.h"

// IndexBits addresses the visible meshlet list and TriangleBits selects a triangle within that meshlet.
enum class VisibilityId : uint32_t {
    TriangleBits = 6,
    IndexBits = 25,
};
