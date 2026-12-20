#pragma once

#include "Range.h"
#include "gpu/ElementWork.h"
#include "gpu/PbrFeature.h"
#include "render/RenderSchema.h"
#include "state/Entity.h"
#include <array>

namespace state {
struct Registry;
} // namespace state

struct MeshDisplacement {
    uint32_t Needs{};
    bool PerInstance{};
};

struct PosedLayout {
    std::vector<uint32_t> VertexBounds; // Indexed by local instance for vertex overlays.
    std::vector<state::Entity> Armatures;
};

// A mesh's derived edit work, which survives gestures until topology, shading layout, or edit mode changes.
struct MeshEditWork {
    uint32_t StoreId{InvalidOffset};
    // Work items are canonical element handles.
    ElementWork Candidates, Vertices, Faces, Normals, Meshlets;
    std::vector<Range> RefreshRanges;
    bool CandidateReady{}, FootprintReady{}, Modified{}, PreviewActive{};
};

enum class VertexOverlay : uint8_t {
    EditPoints, // On the mesh's primary edit instance.
    Points,
    SoundPoints,
    Normals,
};

// Use a nonzero VertexOverlay mask when present.
struct MeshVertexOverlays {
    uint8_t Mask;
};

// Static runs use one entry and no tile words.
// Posed words contain bounds keys, derive blocks, then finest-node members and meshlet counts.
struct BoundsRun {
    Range Entries, DeriveEntries, Tiles;
    std::array<uint32_t, 4> BoundsKeys{}; // By vertex bounds level.
    uint32_t FaceBlocks{}, VertexBlocks{}, MeshletJobs{};
    bool Posed() const { return Tiles.Count != 0u; }
};

struct TalliedRecord {
    uint32_t StoreId;
};

// Stage dirty meshlet positions on the next update outside edit mode.
struct MeshletPositionsDirty {};
// Repair dirty cluster groups on the next update outside edit mode.
struct ClusterLodDirty {};
struct ClusterLodDemand {};
// Recompute display fields after render data changes.
struct MeshDisplayDirty {};
// Rebuild bounds entries, prelude tiles and pose layout at the end of the update after input changes.
struct MeshLayoutDirty {};
// Recompute bounds in the next recorded prelude.
struct MeshBoundsDirty {};

// Combine draw and overlay flags across visible viewports and filter per pass.
struct DisplayUnion {
    bool Overlays{}, Bones{}, VertexNormals{}, FaceNormals{};
    bool BoundingBoxes{};
    bool Wireframe{};
    bool AllMaterialShaded{true};
    uint32_t DebugChannels{}; // One bit per debug channel a visible material-shaded viewport shows.

    bool operator==(const DisplayUnion &) const = default;
};

struct GpuSceneState {
    // Required LOD attributes per material, without and with authored tangents.
    std::vector<std::array<uint32_t, 2>> RequiredMaterialAttributes;
    uint64_t PatternRevision{};
    uint32_t DisplacementNeeds{};
    bool HasDisplacementValues{}, AnimatedDisplacement{};
    DisplayUnion Displays{};
    PbrFeatureMask TextureFeatures{};
    bool EditPositionsPending{};
    bool EditSelectionDirty{};
    bool OverlayJobsDirty{true};
};
inline void Reset(GpuSceneState &s, state::Registry &) { s = {}; }
