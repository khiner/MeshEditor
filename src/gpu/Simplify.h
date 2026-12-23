#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/ElementLayers.h"
#include "gpu/ElementWork.h"
#include "gpu/MeshTopologyArenas.h"

GPU_CONSTANT uint32_t SimplifySelected = 1u;
GPU_CONSTANT uint32_t SimplifyLocked = 2u; // Lock sharp or non-manifold edges and boundaries between materials or corner values.
GPU_CONSTANT uint32_t SimplifyBoundary = 4u;

// A plane quadric's words: ten coefficients about its three-coordinate origin.
GPU_CONSTANT uint32_t SimplifyQuadricWords = 13u;

// Index scratch words by handle and retain vertex data across collapse rounds.
// The host updates fields before Threshold each round and GPU passes write the rest.
struct SimplifyJob {
    DomainBlocks Vertices, Edges, Faces;
    ConnectivityRef Connectivity;
    MeshTopologyArenas Arenas;
    ElementLayers Layers;
    SlotOffset CornerValues; // A CornerValuesRef per named corner attribute
    uint32_t CornerValueCount;
    SlotOffset Selected; // One bit per vertex handle
    uint32_t Quadrics; // Include faces from previously collapsed vertices in each plane quadric.
    uint32_t Flags; // Per vertex
    uint32_t Errors; // Collapse cost or infinity for unavailable edges and edges blocked by a nearby winner
    uint32_t Positions; // Per edge: the three coordinates the survivor takes
    uint32_t Reductions; // Per edge: the triangles the collapse removes
    uint32_t Winners; // Per edge: 1 where the collapse runs this round
    uint32_t Counts;
    uint32_t Histogram; // SimplifyHistogramBins reduction sums over the floored cost bits
    float MaxCost; // Exclusive upper bound on collapse cost
    uint32_t Budget; // Maximum triangle reduction in one round
    float Floor; // Clamp proposal costs from below before histogramming.
    float Threshold; // Inclusive election cost limit
    uint32_t Bits, Below, At; // Current floored cost bits and reductions below and at that cost
    uint32_t Crossing; // Lowest floored cost reaching the budget or infinity
    uint32_t Kept; // Maximum winning cost bits after trimming
    uint32_t Reduced; // Triangle reduction after trimming
};
// Count elected collapses, triangle reduction, selected triangles and elected collapses by pass parity.
GPU_CONSTANT uint32_t SimplifyElected = 3u;
GPU_CONSTANT uint32_t SimplifyCountWords = 5u;
GPU_CONSTANT uint32_t SimplifyHistogramBins = 4096u;

// A Block or Elect pass's parameter is its number in the round's election.
// Pass levels to Histogram and Select with SimplifySelectWinners for winner selection.
// Set SimplifyLastParity on Trim for an odd final election pass.
struct SimplifyPass {
    SlotOffset Job;
    uint32_t Parameter;
};
GPU_CONSTANT uint32_t SimplifySelectWinners = 4u;
GPU_CONSTANT uint32_t SimplifyLastParity = 8u;
