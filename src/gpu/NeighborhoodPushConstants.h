#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"

struct NeighborhoodRecord {
    ElementTables Tables DEFAULT();
    SlotOffset FacePrimitives DEFAULT();
};

// Gather connectivity with one thread per listed element.
// The host scans per-element counts into offsets between count and fill passes.
// A face corner item is (halfedge, vertex, edge, opposite halfedge, opposite face, face sides, other side, its face, its vertex).
// A vertex edge item is (edge, other vertex, face sides, first halfedge, its face), and a vertex corner item is (corner, face, face valence).
// A listed corner item is (vertex, origin, edge, face, next, previous, opposite), and a listed edge item is its first halfedge's (origin, vertex).
// For nearest queries, point i uses candidate vertex blocks in [Counts[i], Counts[i + 1]).
// It writes (handle, squared distance) per point.
struct NeighborhoodPushConstants {
    ConnectivityRef Connectivity DEFAULT();
    uint32_t VertexSlot DEFAULT(InvalidSlot), FaceNormalSlot DEFAULT(InvalidSlot), VertexNormalSlot DEFAULT(InvalidSlot);
    uint32_t VertexBlocksSlot DEFAULT(InvalidSlot);
    uint32_t ScratchSlot DEFAULT(InvalidSlot);
    uint32_t Elements DEFAULT(), ElementCount DEFAULT();
    uint32_t Counts DEFAULT(); // Per listed element: its item count, or its first item once the host has scanned them
    uint32_t Items DEFAULT();
    uint32_t Positions DEFAULT(); // Per listed vertex or face: its position or normal
    SlotOffset FacePrimitives DEFAULT(); // The record's face primitive indices by handle
    // For multiple records, index NeighborhoodRecord per element to override Connectivity tables and FacePrimitives.
    // Use InvalidOffset with a single record.
    uint32_t Records DEFAULT(InvalidOffset), RecordTable DEFAULT();
};

// Reduce absolute vertex coordinates with one thread per block slot.
// Initialize Extent to zero for the maximum magnitude bits.
struct VertexExtentJob {
    ConnectivityRef Connectivity DEFAULT();
    DomainBlocks Blocks DEFAULT();
    SlotOffset Extent DEFAULT();
    uint32_t VertexSlot DEFAULT(InvalidSlot);
};
