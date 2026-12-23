#pragma once
#include "mesh/MeshStore.h"

namespace state {
struct Registry;
} // namespace state

// Releases the payload runs the retired clusters' records name, then their identities.
// Return the freed runs for PlacePayload.
// Live draw memberships and other consumers must stop using retired IDs first.
// Every later arena writer must capture reused pages.
// Reject foreign or already-retired IDs before mutation.
MeshStore::PayloadRuns RetireMeshletStorage(state::Registry &, MeshStore::Record &, std::span<const uint32_t> clusters);
