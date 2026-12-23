#pragma once
#include "gpu/MeshElementBlock.h"

// A pose stores its values in one run of blocks, and each arena block of the mesh has one place in that run.
// Return the index of the value at an arena address from the run's first block and the places by arena block.
template<uint32_t BlockSize = MeshElementBlockSize, typename Places>
inline uint32_t PosedIndex(Places places, uint32_t first_block, uint32_t address) {
    return (first_block + places[address / BlockSize]) * BlockSize + address % BlockSize;
}

// A pose's bounds run starts with one box per vertex block, padded to a whole block of cluster boxes.
template<typename Places> inline uint32_t PosedVertexBoundsIndex(Places places, uint32_t first_block, uint32_t vertex_block) {
    return first_block * RenderBlockSize + places[vertex_block];
}
