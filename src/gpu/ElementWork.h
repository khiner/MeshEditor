#pragma once

#include "gpu/Hash.h"
#include "gpu/SlotOffset.h"

// Sparse blocks contain an address block key plus eight 32-bit masks.
// The active-slot list dispatches one 256-lane tile per occupied block.
// Inclusive compact prefixes are keyed by hash slot, supporting rank and select.
GPU_CONSTANT uint32_t WorkHeaderWords = 8u;
GPU_CONSTANT uint32_t WorkBlockWords = 9u;
inline uint32_t WorkHash(uint32_t block, uint32_t capacity) { return HashMix(block) & (capacity - 1u); }

struct ElementWork {
    SlotOffset Storage DEFAULT();
    uint32_t Count DEFAULT(); // Address-domain bound, independent of allocation size
    uint32_t Capacity DEFAULT(); // Power-of-two hash slots, sized by affected blocks
};

// A mesh domain's blocks, with one live bit per element and the live elements in earlier blocks.
// Dispatch one thread per handle in the Count blocks.
struct DomainBlocks {
    uint32_t First DEFAULT(), Count DEFAULT();
    uint32_t LiveSlot DEFAULT(InvalidSlot), BeforeSlot DEFAULT(InvalidSlot);
};
