#pragma once

#include "gpu/EditSelectionStorage.h"
#include "gpu/MeshletPayloads.h"

// Mesh instances share display, selection and pose state.
// The cull reads the leading fields, which share one cache line.
struct MeshDisplay {
    uint32_t Flags DEFAULT(); // MeshletInstanceFlag bits, without the per-instance Silhouette bit.
    uint32_t PrimitiveSet DEFAULT(InvalidOffset), NodeSet DEFAULT(InvalidOffset), GroupSet DEFAULT(InvalidOffset), MeshletSet DEFAULT(InvalidOffset), MemberSet DEFAULT(InvalidOffset);
    uint32_t PrimitiveCount DEFAULT();
    // Restrict Edit mode selection drawing to this instance slot when present or use all instances otherwise.
    uint32_t PrimaryEditInstanceIndex DEFAULT(InvalidOffset);
    uint32_t MorphDeformOffset DEFAULT(InvalidOffset);
    // Share pose buffers across instances without individual deformation.
    uint32_t PositionNamespace DEFAULT(InvalidOffset);
    uint32_t MeshletBoundsNamespace DEFAULT(InvalidOffset);
    uint32_t MorphNormalNamespace DEFAULT(InvalidOffset);
    uint32_t VertexNormalNamespace DEFAULT(InvalidOffset);
    uint32_t SectorNamespace DEFAULT(InvalidOffset);
    uint32_t FaceNormalNamespace DEFAULT(InvalidOffset);
    uint32_t SkinGroups DEFAULT(); // Groups of four joint influences per vertex, zero without an armature
    uint32_t MorphTargetCount DEFAULT();
    EditSelectionStorage Selection DEFAULT();
    uint32_t ActiveVertex DEFAULT(InvalidOffset); // The excited mesh's active vertex, in Excite mode.
    MeshletPayloadBases Payloads DEFAULT();
};
