#pragma once

#include "gpu/ConnectivityRef.h"

// Allocate one word per vertex handle, face handle below FaceBound plus a terminator, or selected vertex as appropriate.
GPU_CONSTANT uint32_t UnsubdividePolygonWords = 11u; // Corner count, four corner-edge pairs and the sum and XOR of vertex hashes
GPU_CONSTANT uint32_t UnsubdivideStateNone = 0u;
GPU_CONSTANT uint32_t UnsubdivideStateCandidate = 2u; // Pending removal decision
GPU_CONSTANT uint32_t UnsubdivideStateRemoved = 3u;

struct UnsubdivideJob {
    ConnectivityRef Connectivity DEFAULT();
    uint32_t FaceCount DEFAULT(), FaceBound DEFAULT();
    // Use word offsets into job scratch storage.
    uint32_t Selection DEFAULT(), SelectionCount DEFAULT(); // The selected vertices, ascending
    uint32_t Eligible DEFAULT(); // Per selected vertex: eligible, with bit 1 set for a chain vertex
    uint32_t Tags DEFAULT(); // Per selected vertex: the wave, written by the host from the parity labels
    uint32_t State DEFAULT();
    uint32_t Chain DEFAULT(); // Per vertex: whether a chain vertex
    uint32_t Polygons DEFAULT(); // Per selected vertex: its fan polygon
    uint32_t Changed DEFAULT(); // Set on any vertex state decision this round
    uint32_t Removed DEFAULT(); // Per selected vertex then a terminator: whether removed, scanned in place
    uint32_t FaceWords DEFAULT(), FaceFlags DEFAULT(); // Per face then a terminator: its record's words and whether it is touched, each scanned in place
    uint32_t Table DEFAULT(), TableMask DEFAULT(); // Power-of-two table mapping polygon keys and check words to list positions
    uint32_t Duplicate DEFAULT(); // One word set when two polygons share a hash
    uint32_t List DEFAULT();
    uint32_t Parameter DEFAULT();
};
