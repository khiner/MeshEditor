#pragma once
#include "Bindless.metal"
#include "gpu/BoundsReducePushConstants.h"

inline bool BoundsVertexLive(device const BindlessSet &b, BoundsEntry entry, uint block, uint lane) {
    const MeshElementBlock membership=BindlessBuffer(MeshElementBlock,b,entry.VertexBlocksSlot)[block];
    return membership.Owner == entry.VertexOwner && SlotLive(membership, lane);
}
inline uint2 VertexBoundsTile(device const BindlessSet &b, constant BoundsReducePushConstants &pc, uint group) {
    return uint2(BindlessBuffer(packed_uint2,b,pc.TileMapSlot)[pc.FirstTile+group]);
}
