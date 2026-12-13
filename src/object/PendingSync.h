#pragma once

#include "Range.h"
#include "object/ObjectSchema.h"
#include "state/Entity.h"

#include <set>
#include <vector>

// Resolve ownership against survivors after the frame's actions and release queued records and ranges together in the Settle pass.
struct PendingObjectRemovals {
    std::set<state::Entity> Buffers, Armatures;
    std::vector<uint32_t> StoreIds;
    std::vector<Range> InstanceRanges, DeformRanges, MorphRanges, SoundVertexRanges;
    std::vector<Range> BoundsEntryRanges, DeriveEntryRanges, PreludeTileRanges;
    std::vector<state::Entity> Dependents;
};
// On scene reset, discard queued removals with the rest of the scene.
void Reset(PendingObjectRemovals &, state::Registry &);

// SyncModelsBuffers processes freed instance and block slot ranges together with retired owners.
struct PendingSlots {
    std::vector<Range> Released;
    std::vector<state::Entity> Retired;
};
void Reset(PendingSlots &, state::Registry &);
