#pragma once
#include "gpu/ConnectivityRef.h"

// Scale the outside tolerance by the point set extent to keep coplanar points inside and stabilize cone face normals.
GPU_CONSTANT float HullTolerance = 1e-4f;
// Treat the set as flat if every seed plane distance falls within this tolerance scaled by the normal length.
GPU_CONSTANT float HullFlat = 1e-12f;

GPU_CONSTANT uint32_t HullPointUnassigned = ~0u;
GPU_CONSTANT uint32_t HullPointInside = ~0u - 1u;
GPU_CONSTANT uint32_t HullPointUsed = ~0u - 2u;

// A set is open while its hull grows, flat when its points lie on a line or coincide, and planar when its points lie in a plane.
// Reject a hull unless its horizon forms a single simple loop.
// Lift the apex along the plane normal to form a pyramid with one lateral face per planar hull edge.
GPU_CONSTANT uint32_t HullSetOpen = 0u;
GPU_CONSTANT uint32_t HullSetFlat = 1u;
GPU_CONSTANT uint32_t HullSetAbandoned = 2u;
GPU_CONSTANT uint32_t HullSetPlanar = 3u;

struct HullSet {
    uint32_t First DEFAULT(); // First point in the job's positions, and the next set's First is its end
    uint32_t Status DEFAULT();
    // Ordered distance bits for the farthest point from the first seed, the two-seed line and the three-seed plane
    GpuArray<uint32_t, 3> Best DEFAULT();
    GpuArray<uint32_t, 3> Seed DEFAULT();
    float Tolerance DEFAULT(); // HullTolerance times the extent
    uint32_t Lowest DEFAULT(InvalidOffset); // The lowest face proposing an apex this round
};

// Scale each face tolerance by the length of its unnormalized normal.
struct HullFace {
    uvec3 V DEFAULT(); // Point indices, wound outward
    uvec3 Across DEFAULT(); // The face across each edge V[k] to V[k + 1]
    vec4 Plane DEFAULT();
    float Tolerance DEFAULT();
    uint32_t Set DEFAULT();
    // Propose the farthest outside point as the apex and store its height as ordered bits.
    uint32_t ApexHeight DEFAULT(), Apex DEFAULT(InvalidOffset);
    // Store the lowest proposing face that claimed this face and the region worklist link for the set's lowest proposal.
    uint32_t Claim DEFAULT(InvalidOffset), Next DEFAULT(InvalidOffset);
    uint32_t Accepted DEFAULT();
    uint32_t FirstNew DEFAULT(InvalidOffset); // The lowest new face of this face's apex's cone
};

// Scratch word offsets for host-controlled Quickhull rounds
struct HullJob {
    uint32_t Scratch DEFAULT(InvalidSlot);
    uint32_t Sets DEFAULT(), Points DEFAULT();
    uint32_t SetRecords DEFAULT(); // Per set: HullSet
    uint32_t Positions DEFAULT(); // Per point then per set: packed_float3, the points then each set's lifted apex
    uint32_t PointFace DEFAULT(); // Per point: the face it lies outside of, or its unassigned, inside or used marker
    uint32_t Proposals DEFAULT(); // One word: the faces proposing an apex this round
    uint32_t Faces DEFAULT(), Survivors DEFAULT(), NewFaces DEFAULT();
    uint32_t Current DEFAULT(), Next DEFAULT(); // Per face: HullFace
    // Per current face then a terminator: the horizon edges it emits, and whether it survives, each scanned in place.
    uint32_t NewCount DEFAULT(), Survivor DEFAULT();
    uint32_t Stage DEFAULT();
};

struct HullSumSet {
    uint32_t First DEFAULT();
    uint32_t FirstA DEFAULT(), FirstB DEFAULT(), CountB DEFAULT();
};

// Gather one record's positions or sum pairs of positions from two records within each set.
struct HullPointsJob {
    SlotOffset Positions DEFAULT(); // Per point: packed_float3
    uint32_t Count DEFAULT();
    uint32_t VertexSlot DEFAULT(InvalidSlot);
    ConnectivityRef First DEFAULT(), Second DEFAULT();
    SlotOffset FirstHandles DEFAULT(), SecondHandles DEFAULT();
    SlotOffset Sets DEFAULT(); // Per set: HullSumSet
    uint32_t SetCount DEFAULT();
    float SecondSign DEFAULT(1.f); // Use a negative sign to sweep by the reflected record.
    vec3 SecondOffset DEFAULT(); // Translation to center a reflected brush on one of its points
};
