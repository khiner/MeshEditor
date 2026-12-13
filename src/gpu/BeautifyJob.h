#pragma once

#include "gpu/ConnectivityRef.h"

GPU_CONSTANT uint32_t BeautifyNodeWords = 3u; // Source halfedge, vertex, edge
GPU_CONSTANT uint32_t BeautifyEdgeWords = 5u; // Source halfedge, eligible, two user corners, cost bits
GPU_CONSTANT uint32_t BeautifyFlagCandidate = 1u;
GPU_CONSTANT uint32_t BeautifyFlagSelected = 2u;

struct BeautifyJob {
    ConnectivityRef Connectivity DEFAULT();
    uint32_t VertexSlot DEFAULT(InvalidSlot);
    // Use word offsets into job scratch storage.
    uint32_t Faces DEFAULT();
    uint32_t SelectedEdges DEFAULT(), SelectedEdgeCount DEFAULT(); // Ascending
    uint32_t Nodes DEFAULT(), NodeCount DEFAULT(); // Three per selected face, unused for nontriangles
    uint32_t Owners DEFAULT(); // Scan the lowest corner per edge key into compact edge indices with a final terminator.
    uint32_t Users DEFAULT(), Second DEFAULT(); // Per owner, count and highest index of corners with this key
    uint32_t SoupOwned DEFAULT(); // Per mesh edge: whether every face along it is a soup triangle
    uint32_t Edges DEFAULT(), EdgeCount DEFAULT();
    // Power-of-two table mapping each key to its owner corner during construction and its winning edge in each round
    uint32_t Table DEFAULT(), TableMask DEFAULT();
    uint32_t Flags DEFAULT(); // Per edge: candidate, then selected
    uint32_t Changed DEFAULT(), Rotations DEFAULT();
};
