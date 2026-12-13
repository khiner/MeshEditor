#pragma once

#include "gpu/ElementHandleRange.h"
#include "gpu/ElementWork.h"
#include "state/Entity.h"

namespace mtl {
struct ComputeChain;
} // namespace mtl
struct MeshClosure;

// Replace core halfedges and faces with emitted handles before retirement.
// Include every changed vertex in Before, even deleted vertices whose incidence needs clearing.
// Emitted vertices may use reserved slots and counts become valid after submission.
struct ConnectivityEditWork {
    ConnectivityEditWork(state::Registry &, mtl::ComputeChain &, uint32_t id, const MeshClosure &before, const std::array<ElementWork, 2> &replaced, const std::array<ElementHandleRange, 3> &emitted);
    void Finish(const mtl::ComputeChain &);

    std::array<ElementWork, 3> Elements{}; // Writable vertices, halfedges, faces.
    std::array<uint32_t, 3> Counts{};
};
