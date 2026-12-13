#pragma once
#include "gpu/ElementWork.h"

// Include selected live handles in [First, End) or all live handles in that range without a selection.
struct ElementWorkSeedJob {
    ElementWork Work DEFAULT();
    SlotOffset BlockIds DEFAULT();
    uint32_t BlockCount DEFAULT();
    uint32_t BlocksSlot DEFAULT(), Owner DEFAULT();
    uint32_t SelectionSlot DEFAULT(InvalidSlot);
    uint32_t First DEFAULT(), End DEFAULT(InvalidOffset);
};
