#pragma once

// Bone change sets, bound by RegisterSceneComponentHandlers.
struct ArmatureChanges {
    state::DirtySet BonePose; // A bone's pose delta changed.
    state::DirtySet Armature; // An armature's bones or rest transforms changed.
    state::DirtySet BoneConstraints; // A bone's constraint stack changed.
    state::DirtySet SkinBinding; // An object's armature or skin binding changed.
};
