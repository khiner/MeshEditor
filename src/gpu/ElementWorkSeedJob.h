#pragma once
#include "gpu/ElementWork.h"

// Include selected live handles in [First, End) or all live handles in that range without a selection.
struct ElementWorkSeedJob {
    ElementWork Work DEFAULT();
    SlotOffset BlockIds DEFAULT(); // Blocks of the mesh, or the first BlockCount blocks without a list
    uint32_t BlockCount DEFAULT();
    uint32_t Base DEFAULT(), LiveSlot DEFAULT(InvalidSlot); // The mesh's first element and the live bits
    uint32_t SelectionSlot DEFAULT(InvalidSlot);
    uint32_t First DEFAULT(), End DEFAULT(InvalidOffset);
};
