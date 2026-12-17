#pragma once

#include "Range.h"
#include "metal/Image.h"
#include "numeric/uvec2.h"
#include "render/LightComponents.h"
#include "render/MaterialComponents.h"

#include <memory>
#include <optional>

// Render one document material in a separate registry matching Blender's preview scene.
// Create the registry on first preview.
struct MaterialPreviewScene {
    // Wait for pending rendering and release resources before registry destruction.
    struct Close {
        void operator()(state::Registry *) const;
    };
    // Show a lit material or the first output of the selected node as unlit color.
    struct Subject {
        state::Entity Material{state::Null};
        std::vector<state::Entity> Path;
        bool operator==(const Subject &) const = default;
    };
    // Track the shape object, mesh and primitives using the preview material.
    struct ShapeObject {
        PreviewShape Shape;
        state::Entity Object, Mesh;
        std::vector<uint32_t> Subject;
    };
    struct Drawn {
        Subject Subject;
        MaterialPreview Settings;
        std::optional<ImageLight> World; // Replaces the gray world
        uint64_t Revision{};
        bool operator==(const Drawn &) const = default;
    };

    std::unique_ptr<state::Registry, Close> R;
    state::Entity Viewport{state::Null}, Floor{state::Null};
    Range DomeTransforms;
    std::optional<ShapeObject> Shape;
    std::optional<Subject> Asked; // Current UI subject for submission
    std::optional<Drawn> Shown; // Last submitted preview subject
};
void Reset(MaterialPreviewScene &, state::Registry &);

// Return the material or first node output at path as an image sized in logical pixels.
// Render during the requesting frame's viewport submission.
// Return null during compilation if the previous frame used another display.
const mtl::Texture *ShowMaterialPreview(state::Registry &, state::Entity material, std::span<const state::Entity> path, numeric::uvec2 extent);
void SubmitMaterialPreview(state::Registry &);
// Expect changes after the first frame during ray refinement or pipeline compilation.
bool MaterialPreviewInProgress(const state::Registry &);
