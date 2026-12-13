#pragma once

#include "gpu/Types.h"

// Scale plane tolerance by max(1, distance from the origin).
enum class PlaneSideKind : uint32_t {
    Positive,
    Negative,
    On,
};
GPU_CONSTANT float PlaneSideTolerance = 1e-4f;

#ifdef __METAL_VERSION__
inline PlaneSideKind PlaneSideOf(float distance, float3 p, float tolerance) {
    const float bound = tolerance * max(1.f, length(p));
    return distance > bound ? PlaneSideKind::Positive : distance < -bound ? PlaneSideKind::Negative :
                                                                            PlaneSideKind::On;
}
#endif
