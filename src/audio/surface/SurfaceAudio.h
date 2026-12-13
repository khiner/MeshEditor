#pragma once

#include "SurfaceModel.h"
#include "audio/ContactSurface.h"
#include "audio/surface/AudioSurfaceSchema.h"

#include "state/Registry.h"

inline const SurfaceSoundControls &SurfaceControls(const state::Registry &r) {
    static constexpr SurfaceSoundControls Defaults{};
    const auto view = r.view<const SurfaceSoundControls>();
    return view.empty() ? Defaults : r.get<const SurfaceSoundControls>(view.front());
}

// Instances share a normal-map height track with mesh-local spacing and RMS scaled by each node's world scale.
struct SurfaceRelief {
    std::shared_ptr<const RoughnessTrack> Track; // Shared with the contact pool.
    uint64_t Key{0}; // Hash map content, texel size and scale to share identical reliefs.
    uint64_t SourceKey{0}; // Use the map hash alone to detect edits without measuring the mesh.
};

// Use the ContactSurface normal map or the mesh material's map and remove SurfaceRelief if neither is usable.
// Pass `geometry_changed` after mesh edits to recompute texel size from mesh UVs.
void UpdateSurfaceRelief(state::Registry &, state::Entity node_entity, state::Entity mesh_entity, bool geometry_changed);
