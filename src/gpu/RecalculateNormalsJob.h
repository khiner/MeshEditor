#pragma once
#include "gpu/ConnectivityRef.h"
#include "gpu/ElementWork.h"

// Flip only selected faces of closed components to enclose positive volume.
// Per-face runs are indexed by face handle.
struct RecalculateNormalsJob {
    ConnectivityRef Connectivity DEFAULT();
    DomainBlocks Blocks DEFAULT(), HalfedgeBlocks DEFAULT();
    uint32_t VertexSlot DEFAULT(InvalidSlot);
    // Use word offsets into job scratch storage.
    uint32_t Neighbors DEFAULT(); // Adjacent manifold face shifted left plus one for matching directions, or InvalidOffset
    uint32_t Labels DEFAULT(); // Per face: its component's lowest face shifted left, with its parity bit against that face
    uint32_t Components DEFAULT(); // Per face: NormalComponentWords words, used at a component's lowest face
    uint32_t Changed DEFAULT(); // Set when a label decreases
    uint32_t Selection DEFAULT(), SelectionCount DEFAULT();
    uint32_t Flips DEFAULT();
};

// Store selection and open flags followed by volume sum, low word first.
// Then the complemented ordered bits of its least coordinates and the ordered bits of its greatest.
GPU_CONSTANT uint32_t NormalComponentMarked = 0u, NormalComponentOpen = 1u, NormalComponentVolume = 2u, NormalComponentLeast = 4u, NormalComponentGreatest = 7u, NormalComponentWords = 10u;
