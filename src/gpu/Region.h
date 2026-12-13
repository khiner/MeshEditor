#pragma once
#include "gpu/Collider.h"
#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"

// Test positive winding in enum order for the first operand, either operand, only the first or both.
enum class RegionFill : uint32_t { Positive,
                                   Union,
                                   Difference,
                                   Intersection };

// A directed segment of an operand's face loops, with the operand's material on its left.
struct RegionSegment {
    uint32_t Start DEFAULT(), End DEFAULT(), Operand DEFAULT();
};

// Delta is the change of the other operand's winding on this segment's right past the crossing.
// Break parameter ties by first-order displacement.
struct RegionCrossing {
    uint32_t Other DEFAULT();
    int32_t Delta DEFAULT();
    vec2 Position DEFAULT();
    float Parameter DEFAULT(), Shift DEFAULT();
};

GPU_CONSTANT uint32_t RegionIncidentEnd = 0x80000000u; // An incident entry whose vertex is the segment's end

// Vertices and segments number the first operand's before the second's.
struct RegionJob {
    RegionFill Fill DEFAULT();
    GpuArray<uint32_t, 2> Vertices DEFAULT(), Segments DEFAULT();
    uint32_t Positions DEFAULT(), Moves DEFAULT(); // Per vertex: packed_float2, its plane position and the displacement deciding its ties
    uint32_t Bounds DEFAULT(); // Per operand: the ordered bits of its positions' minimum x and y then maximum x and y
    uint32_t SegmentRecords DEFAULT(); // Per segment: RegionSegment
    // Per vertex then a terminator: its first incident segment end, with the fill's cursors per vertex.
    // Then per segment end: the segment, with RegionIncidentEnd where the vertex is its end.
    uint32_t IncidentFirst DEFAULT(), IncidentCursor DEFAULT(), Incident DEFAULT();
    ColliderRuns Collider DEFAULT(); // Over every segment
    // Per segment then a terminator: its first crossing entry, then per entry a RegionCrossing in order along its segment.
    uint32_t CrossingFirst DEFAULT(), Crossings DEFAULT();
    uint32_t Windings DEFAULT(); // Per vertex: its two operand windings in the moved configuration
    // A segment's pieces run between its ends and its crossings, piece k of segment s at CrossingFirst[s] + s + k.
    // Scan differing fills into kept indices with a trailing terminator and record the filled side per piece.
    uint32_t Pieces DEFAULT(), PieceKept DEFAULT(), PieceReversed DEFAULT();
    // Per kept piece: its piece and the kept piece after it around its loop.
    // Double-buffer labels, jumps, distances and successors.
    uint32_t KeptPieces DEFAULT(), Kept DEFAULT(), Next DEFAULT(), Labels DEFAULT(), Jumps DEFAULT(), Distances DEFAULT(), Successors DEFAULT();
    // Scan loop lengths and counts at representatives in place with a trailing terminator.
    uint32_t LoopLengths DEFAULT(), LoopFlags DEFAULT();
    // Per loop: its first output point and its length, then per kept piece its oriented start point, in loop order.
    uint32_t LoopRecords DEFAULT(), Output DEFAULT();
    uint32_t Parity DEFAULT(); // Final label and rank buffer parity
    uint32_t Fault DEFAULT(); // Set for a degenerate arrangement with a kept piece lacking a successor
};

// Project face loop edges or the silhouette along the plane normal into plane coordinates.
struct RegionSegmentsJob {
    ConnectivityRef Connectivity DEFAULT();
    uint32_t VertexSlot DEFAULT(InvalidSlot), FaceNormalSlot DEFAULT(InvalidSlot);
    ElementWork Faces DEFAULT();
    uint32_t FaceCount DEFAULT();
    uint32_t Operand DEFAULT(), VertexBase DEFAULT(), SegmentBase DEFAULT(); // The operand and its first vertex and segment in the job
    uint32_t Cusps DEFAULT(); // Only halfedges whose face faces the normal and whose opposite face does not
    mat3 Rotation DEFAULT();
    vec3 Translation DEFAULT();
    vec3 Point DEFAULT(), Normal DEFAULT(), U DEFAULT(), V DEFAULT();
    SlotOffset Aliases DEFAULT(); // Merge targets join the ends of zero-length segments.
    SlotOffset Counts DEFAULT(); // Per face then a terminator: its emitted segments, scanned to its first slot
    SlotOffset Positions DEFAULT(), Segments DEFAULT(), Bounds DEFAULT();
    SlotOffset Deviation DEFAULT(); // One word: the ordered bits of the farthest face edge end from the plane
};
