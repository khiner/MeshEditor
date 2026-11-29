#pragma once

#include "metal/Image.h"
#include "numeric/uvec2.h"
#include "render/LightComponents.h"
#include "render/MaterialComponents.h"

#include <memory>
#include <optional>

// Blender's material preview scene in a registry of its own, which draws one of the document's materials at a time in place.
// The document's registry holds it from the first preview its UI shows.
struct MaterialPreviewScene {
    // Waits for the registry's frame and releases what it draws with before the registry goes.
    struct Close {
        void operator()(state::Registry *) const;
    };
    // What a preview shows: the material lit on its shape, or the first output of the node at the path in its graph as an unlit color.
    struct Subject {
        state::Entity Material{state::Null};
        std::vector<state::Entity> Path;
        bool operator==(const Subject &) const = default;
    };
    // The shape the scene holds: its object and mesh, and the mesh's primitives that draw the previewed material.
    struct ShapeObject {
        PreviewShape Shape;
        state::Entity Object, Mesh;
        std::vector<uint32_t> Subject;
    };
    // The subject the scene draws, with everything its image depends on.
    struct Drawn {
        Subject Subject;
        MaterialPreview Settings;
        std::optional<ImageLight> World; // The image light that lights the scene in place of its gray world.
        uint64_t Revision{};
        bool operator==(const Drawn &) const = default;
    };

    std::unique_ptr<state::Registry, Close> R;
    state::Entity Viewport{state::Null}, Floor{state::Null};
    std::optional<ShapeObject> Shape;
    std::optional<Subject> Asked; // The subject the UI drew this frame, which the frame's submission renders.
    std::optional<Drawn> Shown; // What the last viewport submission rendered, for a frame whose UI showed a preview.
};
void Reset(MaterialPreviewScene &, state::Registry &);

// The image of the preview of the material, or of the first output of the node at `path` in its graph, at `extent` logical pixels.
// The frame's viewport submission renders the image, so the frame that asks draws it.
// Returns null while the pipelines the preview shades with compile in the background and its last frame drew another display.
const mtl::Texture *ShowMaterialPreview(state::Registry &, state::Entity material, std::span<const state::Entity> path, numeric::uvec2 extent);
// Renders the preview the frame's UI showed.
void SubmitMaterialPreview(state::Registry &);
// Whether the image of the preview the last viewport submission rendered differs from a first frame's: its rays refine over frames, or it waits for its pipelines.
bool MaterialPreviewInProgress(const state::Registry &);
