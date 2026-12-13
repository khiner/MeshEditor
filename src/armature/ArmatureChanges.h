#pragma once

struct ArmatureChanges {
    state::DirtySet BonePose;
    state::DirtySet Armature; // An armature's bones or rest transforms changed.
    state::DirtySet BoneConstraints;
    state::DirtySet SkinBinding; // An object's armature or skin binding changed.
};
