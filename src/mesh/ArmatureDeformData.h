#pragma once

#include "gpu/Types.h"

#include <span>
#include <vector>

// Each vertex's joint influences in Groups groups of four, vertex-major, with zero weights past its last influence.
struct ArmatureDeformData {
    uint32_t Groups{1};
    std::vector<uvec4> Joints;
    std::vector<vec4> Weights;
};

// The leading groups of four that hold every nonzero weight, and at least one.
inline uint32_t HeldGroups(const ArmatureDeformData &deform) {
    for (uint32_t g = deform.Groups; g-- > 1u;) {
        for (size_t i = g; i < deform.Weights.size(); i += deform.Groups) {
            if (deform.Weights[i] != vec4{0}) return g + 1u;
        }
    }
    return 1u;
}
