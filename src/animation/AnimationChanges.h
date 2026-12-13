#pragma once

#include "state/DirtySet.h"

struct AnimationChanges {
    state::DirtySet Edited;
    state::DirtySet KeyframeSources; // The timeline rate or a mesh's displayed material slot changed.
};
