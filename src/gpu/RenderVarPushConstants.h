#pragma once
#include "gpu/MotionBlurTilesFlattenPushConstants.h"
#include "gpu/RenderVar.h"

struct RenderVarPushConstants {
    MotionBlurTilesFlattenPushConstants Decode;
    uint32_t Slot, Words, Count, FirstRow;
    uint32_t ColorWord, Surface, Preview, Attributes;
    uint32_t Bindings, BindingStart, Display, Lighting;
    float Near, Far;
};
