#pragma once

#include "gpu/ExtrasLineKind.h"
#include "gpu/OverlayJobKind.h"

// One threadgroup per persistent line segment batch shares visibility and indirect submission.
struct OverlayJob {
    OverlayJobKind Kind DEFAULT();
    uint32_t InstanceIndex DEFAULT();
    uint32_t FirstElement DEFAULT();
    uint32_t ElementCount DEFAULT();
    uint32_t SourceOffset DEFAULT();
    uint32_t IndexOffset DEFAULT();
    ExtrasLineKind ExtrasKind DEFAULT();
    vec3 LocalOffset DEFAULT();
    vec4 Params DEFAULT();
};
