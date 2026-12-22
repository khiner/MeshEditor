#pragma once

#include "usd/Kept.h"

namespace usd {
struct Scene;
void ImportValueClips(state::Registry &, Scene &, std::span<const state::Entity>, const std::filesystem::path &, std::span<const VariantChoice>);
std::optional<Stage> OpenClips(const state::Registry &, const std::filesystem::path &, std::span<const VariantChoice>, std::span<const state::Entity> owners, bool reload = false, const ValueClips *edit = nullptr);
state::Entity UnchangedTrackOwner(const state::Registry &, uint32_t animation, const ValueClips::Track &);
ClipSets ResolveClips(const state::Registry &, ClipSets);
} // namespace usd
