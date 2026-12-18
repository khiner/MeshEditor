#pragma once

#include "gpu/SlotOffset.h"

struct SurfaceControl {
    SlotOffset Positions DEFAULT(), Skin DEFAULT(), Morph DEFAULT();
    uint32_t Span DEFAULT();
    uint32_t PreviewLayer DEFAULT(InvalidOffset);
};

// One descriptor per distinct pose. The last pass writes the regular posed vertex buffer.
struct SurfacePose {
    SurfaceControl Control DEFAULT();
    uint32_t Steps DEFAULT(), Scratch DEFAULT(), Stride DEFAULT(), Limit DEFAULT();
    GpuArray<uint32_t, 7> Headers DEFAULT(), Spans DEFAULT();
};
