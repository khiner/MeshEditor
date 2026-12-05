#pragma once

#include "audio/AcousticMaterial.h"
#include "audio/AudioTypes.h"
#include "audio/ContactSurface.h"
#include "audio/ModalModes.h"
#include "usd/Geom.h"

#include <optional>
#include <span>
#include <string>
#include <vector>

// The sound of a prim as custom attributes in MeshEditor's own `mesheditor:` namespace, one namespace per audio component, read into the values of those components in MeshEditor's frame and units.
namespace usd {
struct Scene;
struct Conversion;

// A file that plays at a mesh vertex.
struct SoundSample {
    uint32_t Vertex; // Ordinal
    std::string File; // Resolved
};
// The audio components of a scene node, whose vertex references are vertex ordinals of its mesh.
struct SceneSound {
    uint32_t Node;
    std::optional<AcousticMaterial> Material{};
    std::optional<ContactSurface> Surface{}; // With no image in its normal texture
    std::string SurfaceNormalFile{}; // Resolved, empty for a surface without a normal texture
    HeldImage SurfaceNormalImage{};
    std::optional<ModalModes> Modes{};
    std::optional<fastfem::MassProperties> Mass{};
    std::optional<float> Gain{};
    std::optional<ModalTuning> Tuning{};
    std::optional<SoundVerticesModel> Model{};
    std::vector<SoundSample> Samples{};
};

// A prim with sound, with its scene node.
struct SoundPrim {
    Prim P;
    uint32_t Node;
};
// Reads the sound of the prims into the scene, and reports what the components cannot hold in its problems.
void ReadAudio(const Stage &, const Conversion &, std::span<const SoundPrim>, Scene &);
} // namespace usd
