#pragma once

#include "gpu/Types.h"

#include <vector>

struct MorphTargetData {
    uint32_t TargetCount{0};
    // Store all vertex deltas of one target before the next.
    std::vector<vec3> PositionDeltas;
    std::vector<vec3> NormalDeltas;
    std::vector<vec3> TangentDeltas;

    std::vector<float> DefaultWeights;
};
