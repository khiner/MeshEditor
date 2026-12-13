#pragma once

#include "gpu/Types.h"

// Mask the all-flat bit on the first corner and physical boundary bits on directed edges before indexing.
enum class MeshletGeometryEncoding : uint32_t {
    FlatTriangleBit = 0x80u,
    PhysicalBoundaryBit = 0x40u,
    LocalIndexMask = 0x3fu,
};
