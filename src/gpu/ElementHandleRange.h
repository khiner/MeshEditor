#pragma once

#include "gpu/SlotOffset.h"

// Handles by compact output ordinal, either a run or a list written on the GPU.
struct ElementHandleRange {
    SlotOffset Handles DEFAULT();
    uint32_t First DEFAULT(), Count DEFAULT();
};
