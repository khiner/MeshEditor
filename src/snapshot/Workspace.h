#pragma once

#include "snapshot/SnapshotSchema.h"
#include "state/Entity.h"
#include "state/Resources.h"

#include <span>
#include <vector>

namespace snapshot {
// Retain absent owners' workspace values by identity across registry resets.
struct Retention {
    std::array<state::Resources::Slot, state::SchemaSize> Slots;
    bool Installing{};
};

void CaptureWorkspace(state::Registry &, state::TypeId, state::Entity);

// Register retention of workspace values at destruction.
void BindRetention(state::Registry &);
// Restore retained values for returning identities and discard stale entries when creating a fresh identity.
void ReturnRetained(state::Registry &, state::Entity);

std::vector<std::byte> SerializeWorkspace(const state::Registry &);
// Restore live values and retain the rest by identity, skipping unknown types and undecodable records.
void ApplyWorkspace(state::Registry &, std::span<const std::byte>);
} // namespace snapshot
