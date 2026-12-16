#pragma once
#include "state/DirtySet.h"

struct SceneChanges {
    state::DirtySet WorldTransform; // A world transform or a bone's display scale changed.
    state::DirtySet Parent;
    state::DirtySet Hierarchy;
    state::DirtySet Membership;
    state::DirtySet Names;
    state::DirtySet Destroyed; // Retain destroyed objects and bones until selection aggregates update
    state::DirtySet ScaleLocked, TransformDirty;
    state::DirtySet TransformDirtyLater; // TransformDirty marks since initial world composition
    state::DirtySet PoseInputs; // Transform, unkeyed pose or source changes since pre-cook pose evaluation
};
