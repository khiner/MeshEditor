#pragma once

#include "gpu/NormalDeriveEntry.h"
#include "gpu/NormalDerivePushConstants.h"
#include "metal/BufferArena.h"
#include "state/Entity.h"

struct MeshStore;
namespace mtl {
struct ComputeChain;
} // namespace mtl

// Capture vertex, face and incident sector normal pages for record `id`.
void CaptureNormalWrites(state::Registry &, uint32_t id, const NormalDeriveEntry &, const BufferArena<uint32_t> &work);

std::optional<NormalDeriveEntry> MakeDeriveEntryInputs(const MeshStore &, uint32_t store_id);

// Match entries to `ids` by index and upload only job metadata.
// Choose base or posed destinations.
void EncodeDeriveNormals(state::Registry &, mtl::ComputeChain &, std::span<const uint32_t> ids, std::span<const NormalDeriveEntry>, NormalDerivePushConstants);
// Derive all base normals for meshes with faces using the corner classification at recording time.
void EncodeDeriveRecordNormals(state::Registry &, mtl::ComputeChain &, std::span<const uint32_t> store_ids);
// Include changed faces and all vertices of affected fans.
struct LocalNormalWork {
    uint32_t StoreId;
    ElementWork Vertices;
    uint32_t VertexCount;
    ElementWork Faces;
    uint32_t FaceCount;
    LimitSamples Limit{};
};
// Require complete vertex and face membership in `work` before batching local updates.
void EncodeDeriveMeshNormals(state::Registry &, mtl::ComputeChain &, const BufferArena<uint32_t> &work, std::span<const LocalNormalWork>);
