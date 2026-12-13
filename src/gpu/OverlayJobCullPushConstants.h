#pragma once

#include "gpu/Types.h"

struct OverlayJobCullPushConstants {
    uint32_t JobsSlot DEFAULT();
    uint32_t JobCount DEFAULT();
    uint32_t BlockStateSlot DEFAULT();
    uint32_t VisibleSlot DEFAULT();
    uint32_t DispatchArgsSlot DEFAULT();
    uint32_t ExtrasOnly DEFAULT();
};
