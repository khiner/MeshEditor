#pragma once
#include "Bindless.metal"
#include "gpu/BoundsReducePushConstants.h"

inline uint2 VertexBoundsTile(device const BindlessSet &b, constant BoundsReducePushConstants &pc, uint group) {
    return uint2(BindlessBuffer(packed_uint2,b,pc.TileMapSlot)[pc.FirstTile+group]);
}
