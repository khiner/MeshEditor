#pragma once
#include "gpu/Types.h"

enum MeshAttributeBit : uint32_t {
    MeshAttributeBit_Normal = 1u << 0,
    MeshAttributeBit_Tangent = 1u << 1,
    MeshAttributeBit_Color0 = 1u << 2,
};
