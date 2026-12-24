#pragma once

#include "gpu/EditSelectionStorage.h"
#include "gpu/MeshletPayloads.h"
#include "gpu/RenderBases.h"

// Mesh instances share display and selection state.
// The cull reads the leading fields, which share one cache line.
struct MeshDisplay {
    uint32_t Flags DEFAULT(); // MeshletInstanceFlag bits, without the per-instance Silhouette bit.
    RenderBases Bases DEFAULT();
    uint32_t MeshletCount DEFAULT();
    uint32_t LodNodes DEFAULT(), LodFirstMeshlet DEFAULT(); // The traversal tree's first node and the position of meshlet zero in it
    // Restrict Edit mode selection drawing to this instance slot when present or use all instances otherwise.
    uint32_t PrimaryEditInstanceIndex DEFAULT(InvalidOffset);
    uint32_t SkinGroups DEFAULT(); // Groups of four joint influences per vertex, zero without an armature
    uint32_t MorphTargetCount DEFAULT();
    // A pose stores vertex normals by handle, then face normals and corner sector normals from these offsets.
    uint32_t PosedFaces DEFAULT(), PosedCorners DEFAULT();
    EditSelectionStorage Selection DEFAULT();
    uint32_t ActiveVertex DEFAULT(InvalidOffset); // The excited mesh's active vertex, in Excite mode.
    MeshletPayloadBases Payloads DEFAULT();
};
