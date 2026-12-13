#pragma once

struct StartTransform {
    Transform T;
    Transform ParentDelta;
};

struct StartBoneLength {
    float Value;
};

// A dragged bone's delta at the drag start.
struct StartBoneDelta {
    Transform Value;
};
