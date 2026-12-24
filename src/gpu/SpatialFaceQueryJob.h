#pragma once

#include "gpu/ElementBases.h"
#include "gpu/ElementWork.h"

// Use one thread per candidate face.
struct SpatialFaceQueryJob {
    ElementWork Candidates DEFAULT(), Faces DEFAULT();
    ElementBases Bases DEFAULT();
    uint32_t CandidateCount DEFAULT();
    uint32_t FaceRangeSlot DEFAULT(InvalidSlot), CornerSlot DEFAULT(InvalidSlot), VertexSlot DEFAULT(InvalidSlot);
    uint32_t Mode DEFAULT(); // 0 cuts by the plane, and 1 selects by screen stroke
    vec3 PlaneNormal DEFAULT();
    float PlaneOffset DEFAULT();
    mat4 ScreenTransform DEFAULT();
    vec2 Extent DEFAULT(), KnifeStart DEFAULT(), KnifeEnd DEFAULT();
};
