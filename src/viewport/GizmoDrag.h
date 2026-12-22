#pragma once

#include "scene/TransformStack.h"

// A drag replaces the previous delta on its selected roots. Clips stay live during playback.
struct StartLocal {
    Transform Rest;
    std::optional<TransformStack> Stack;
    std::optional<UnkeyedPose> Pending;
    double Frame;
};

struct StartBone {
    Transform World, Parent, Delta;
    float Length;
};
