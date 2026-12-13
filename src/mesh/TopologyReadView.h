#pragma once

#include "gpu/ConnectivityRef.h"
#include "gpu/ElementLayers.h"
#include "gpu/MeshTopologyArenas.h"
#include "gpu/NamedAttributeRef.h"
#include "mesh/PageFootprint.h"

namespace state {
struct Registry;
} // namespace state
struct MeshClosure;
struct MeshStore;

// Share one clone slot per buffer with original offsets and invalid bindings for unread pages.
// Clones preserve bytes only, so reserve source handles until clones and submitted consumers retire.
struct TopologyReadView {
    void Add(state::Registry &, uint32_t source_id, const MeshClosure &, const BufferArena<uint32_t> &scratch);
    // Bind clones after adding all batch sources.
    void Clone(state::Registry &);
    ConnectivityRef SourceConnectivity(const MeshStore &, uint32_t source_id) const;
    // Resolve layer ranges before insertions can move them.
    ElementLayers SourceLayers(const MeshStore &, uint32_t source_id) const;

    MeshTopologyArenas Arenas;
    ElementLayers Layers; // Clone slots without source offsets
    std::array<uint32_t, AttributeTypeCount> AttributeValues;
    std::vector<mtl::Buffer> Clones;

private:
    PageFootprint Pages;
    ConnectivityRef Connectivity; // Clone slots without source offsets
};
