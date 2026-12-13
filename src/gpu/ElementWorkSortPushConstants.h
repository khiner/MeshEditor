#pragma once
#include "gpu/ElementWork.h"

struct ElementWorkSortJob {
    ElementWork Work DEFAULT();
    uint32_t TemporaryOffset DEFAULT();
};

struct ElementWorkSortPushConstants {
    SlotOffset Jobs DEFAULT(); // Word offset into the buffer shared with temporary arrays
    uint32_t Shift DEFAULT();
};
