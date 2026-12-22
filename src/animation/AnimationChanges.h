#pragma once

#include "state/DirtySet.h"

struct AnimationChanges {
    bool SceneAnimated{}; // Active channels other than optics require scene evaluation at shutter times.
    std::vector<state::Entity> GraphInputs;
    std::vector<state::Entity> Dimensions;
    friend void Reset(AnimationChanges &changes, state::Registry &) {
        changes.SceneAnimated = false;
        changes.GraphInputs.clear();
        changes.Dimensions.clear();
    }
    state::DirtySet Edited;
    state::DirtySet KeyframeSources; // The timeline rate or a mesh's displayed material slot changed.
};
