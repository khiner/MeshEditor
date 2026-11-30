#pragma once

#include "gpu/Element.h"

struct EditSelectionSummary {
    vec3 PositionSum DEFAULT();
    Element Mode DEFAULT();
    uint32_t SelectedCount DEFAULT();
    uint32_t SelectedVertexCount DEFAULT();
    uint32_t ActiveHandle DEFAULT(InvalidOffset);
};
