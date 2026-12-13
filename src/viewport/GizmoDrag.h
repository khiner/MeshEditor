#pragma once

struct StartTransform {
    Transform T;
    Transform ParentDelta;
};

struct StartBoneLength {
    float Value;
};

struct StartBoneDelta {
    Transform Value;
};
