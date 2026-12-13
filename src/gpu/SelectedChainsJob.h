#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"

// Measure winding from source halfedges and test for an existing face spanning exactly these vertices.
struct ChainSummary {
    int32_t Winding DEFAULT();
    uint32_t MatchesFace DEFAULT();
    vec3 Normal DEFAULT();
    vec3 Centroid DEFAULT();
    vec3 First DEFAULT();
    vec3 Last DEFAULT();
};

// Store endpoints, source halfedge, first incident face or InvalidOffset for wire, and listed face count per edge.
struct EdgeFacts {
    uint32_t From DEFAULT(), To DEFAULT(), Source DEFAULT(), Face DEFAULT(), SelectedFaces DEFAULT();
};

// Use sorted selected edges and one thread per edge slot.
// Keep the lower-key chain of the two directions, with 2e following edge e's first halfedge and 2e + 1 reversed.
// Allocate one word per orientation below 2 × EdgeBound and double-buffer round inputs and outputs.
struct SelectedChainsJob {
    ConnectivityRef Connectivity DEFAULT();
    DomainBlocks Blocks DEFAULT();
    uint32_t VertexSlot DEFAULT(InvalidSlot);
    uint32_t EdgeBound DEFAULT();
    // Use word offsets into job scratch storage.
    uint32_t Edges DEFAULT(), EdgeCount DEFAULT();
    uint32_t BoundaryOnly DEFAULT(); // Only edges with at most one face side join the chains or supply a source
    uint32_t Faces DEFAULT(), ListedFaces DEFAULT(), Counts DEFAULT(); // The listed faces, their count and, per edge, how many of them use it
    uint32_t EdgeInfo DEFAULT();
    uint32_t Degree DEFAULT(), Lowest DEFAULT(), Highest DEFAULT(); // Per vertex: its selected edges, and the lowest and highest of them
    uint32_t Junctions DEFAULT(); // One word, set when a vertex has more than two selected edges
    uint32_t Candidate DEFAULT(), Next DEFAULT(), Previous DEFAULT(); // Live selection and chain neighbors per oriented edge
    // Double-buffer forward and backward jumps, minimum forward keys (origin, end) and their oriented edges.
    // Then, doubled: the lowest reverse key pair, and its chain's tail and head.
    uint32_t Jumps DEFAULT(), PreviousJumps DEFAULT(), Key DEFAULT(), KeyIndex DEFAULT(), Reverse DEFAULT(), Tails DEFAULT(), Heads DEFAULT();
    uint32_t Closed DEFAULT(), Distances DEFAULT(), Successors DEFAULT(); // Closure flag and double-buffered distances and successors
    uint32_t Lengths DEFAULT(), Flags DEFAULT(); // Scan vertex counts and kept chain counts at representatives with a trailing terminator.
    uint32_t Parity DEFAULT(); // Final round buffer parity
    // Store first pair, vertex count and closure per chain, then each vertex and its preceding corner's halfedge.
    uint32_t Records DEFAULT(), Output DEFAULT();
    uint32_t ChainCount DEFAULT(), Summaries DEFAULT();
    uint32_t Points DEFAULT(), PointCount DEFAULT(), Angles DEFAULT(); // Cloud vertices and in-plane angles about the center, then a flag
    vec3 Point DEFAULT(); // The position a nearest search measures from
    uint32_t Nearest DEFAULT(); // One word: the chain vertex nearest the point
};
