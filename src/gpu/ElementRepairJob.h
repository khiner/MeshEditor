#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"

// Mark points and lines that require a new owner cluster or removal from their current cluster.
// Allocate vertex then edge bitsets at one word per 32 handles up to the larger bound in each domain.
struct ElementRepairJob {
    ConnectivityRef Connectivity DEFAULT();
    GpuArray<uint32_t, 2> MembershipSlot DEFAULT();
    GpuArray<uint32_t, 2> Bound DEFAULT(); // Table bounds for live handles
    GpuArray<SlotOffset, 2> Owners DEFAULT(); // Optional point and line owners by handle
    GpuArray<uint32_t, 2> OwnerBound DEFAULT(); // Owner bounds include retired handles beyond the table bounds.
    GpuArray<uint32_t, 2> Added DEFAULT(), Removed DEFAULT(); // Scratch word offsets
    ElementWork Work DEFAULT(); // One tile per occupied block
    uint32_t WorkDomain DEFAULT(); // 0 vertices, 1 edges, 2 halfedges, which mark their edges
};
