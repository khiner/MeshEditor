#pragma once

#include "state/DirtySet.h"

struct AnimationChanges {
    bool SceneAnimated{}; // Active channels other than optics require scene evaluation at shutter times.
    friend void Reset(AnimationChanges &changes, state::Registry &) { changes.SceneAnimated = false; }
    state::DirtySet Edited;
    state::DirtySet KeyframeSources; // The timeline rate or a mesh's displayed material slot changed.
};
