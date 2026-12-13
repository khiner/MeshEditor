#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"

// Link boundary halfedges with one thread per halfedge slot.
// Candidates require a face with a neighbor, no opposite halfedge and membership in sorted Edges when EdgeCount is positive.
// Allocate one word per handle below HalfedgeBound in per-halfedge arrays and double the length for separate input and output.
struct BoundaryLoopsJob {
    ConnectivityRef Connectivity DEFAULT();
    DomainBlocks Blocks DEFAULT();
    uint32_t HalfedgeBound DEFAULT(), VertexBound DEFAULT();
    // Use word offsets into job scratch storage.
    uint32_t Edges DEFAULT(), EdgeCount DEFAULT();
    uint32_t MaxSides DEFAULT(); // The longest loop kept, or zero for any length
    // Record candidacy, the successor on the same sheet and the candidate that claims each halfedge as a successor.
    // Record the fallback winner and final link per halfedge.
    uint32_t Candidate DEFAULT(), Natural DEFAULT(), Claim DEFAULT(), Fallback DEFAULT(), Next DEFAULT();
    uint32_t Outgoing DEFAULT(); // Candidate starts by vertex and the lowest start per vertex
    // Double the loop labels and jumps, then reuse link storage for double-buffered distances and successors.
    // Reuse the inactive jump buffer for loop closure flags.
    uint32_t Labels DEFAULT(), Jumps DEFAULT(), Distances DEFAULT(), Successors DEFAULT();
    uint32_t Lengths DEFAULT(), Flags DEFAULT(); // Scan lengths and counts at loop representatives in place with a trailing terminator.
    uint32_t Parity DEFAULT(); // Final buffer parity from the count pass
    // After ranking, reuse link storage for first pairs and lengths per loop and origins and halfedges per member.
    uint32_t Records DEFAULT(), Output DEFAULT();
};
