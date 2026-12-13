#pragma once

#include "physics/PhysicsSchema.h"
#include "state/Entity.h"

struct PhysicsSimulationSettings;

namespace physics {
void Init(state::Registry &);
void Deinit(state::Registry &);
// Update affected bodies, joints and definition counts and invalidate the simulation cache on changes.
void ProcessChanges(state::Registry &);
uint32_t BodyCount(const state::Registry &);

// Test source membership against the target masks.
// Collision requires this test to pass in both directions.
bool DoesFilterAllow(const state::Registry &, state::Entity source, state::Entity target);

void ApplySimulationSettings(state::Registry &, const PhysicsSimulationSettings &);
std::optional<uint32_t> BakedThrough(const state::Registry &);

// Restart the simulation from authored initial conditions on the next playback advance.
void InvalidateCache(state::Registry &);
// Return whether a pose changed and rebuild invalid caches through the current frame.
bool AdvancePlayback(state::Registry &, int from_frame, int to_frame, int range_end_frame, float fps);

// Extend the contiguous cache through the requested frame up to the cache end.
void BakeThrough(state::Registry &, int through_frame, float fps);

// Interpolates cached body poses into the bodies' world transforms at a fractional frame.
void SamplePosesAtFrame(state::Registry &, float frame);
} // namespace physics
