#pragma once

#include "gpu/Element.h"
#include "object/ObjectCreateInfo.h"
#include "viewport/ViewportSchema.h"

#include <filesystem>

// Preserve edit selection on restore, clear on rebuild and transfer and derive after topology changes.
enum class EditSelectionAfter : uint8_t {
    Keep,
    Reset,
    Derive,
};
struct MeshGeometryDirty {
    EditSelectionAfter Selection{EditSelectionAfter::Reset};
    bool RenderReady{}; // Canonical meshlets and normals already repaired or restored.
};
struct MeshPositionsChanged {};

struct PendingSetEditMode {
    Element Mode;
};

struct PendingImportMesh {
    std::filesystem::path Path;
    MeshObjectCreateInfo Info;
};

enum class PresentationLighting : uint8_t {
    MaterialPreview,
    SceneImageLight,
    SceneLights,
};

// Apply pending view changes to the active viewport during the next update.
// Discard on navigation and replay to restrict setup to live actions.
struct PendingViewSetup {
    std::optional<float> WorldOpacity; // The imported world's opacity under rendered lighting.
    state::Entity LookThroughEntity{state::Null};
    std::optional<PresentationLighting> Presentation;
};
