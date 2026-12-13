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

// Use one mesheditor: subnamespace per audio component and convert to MeshEditor units and axes.
namespace usd {
struct Scene;
struct Conversion;

struct SoundSample {
    uint32_t Vertex; // Ordinal
    std::string File; // Resolved
};
struct SceneSound {
    uint32_t Node;
    std::optional<AcousticMaterial> Material{};
    std::optional<ContactSurface> Surface{}; // Image stored separately
    std::string SurfaceNormalFile{}; // Resolved path or empty without a normal texture
    HeldImage SurfaceNormalImage{};
    std::optional<ModalModes> Modes{};
    std::optional<fastfem::MassProperties> Mass{};
    std::optional<float> Gain{};
    std::optional<ModalTuning> Tuning{};
    std::optional<SoundVerticesModel> Model{};
    std::vector<SoundSample> Samples{};
};

struct SoundPrim {
    Prim P;
    uint32_t Node;
};
// Report unsupported audio data in scene problems.
void ReadAudio(const Stage &, const Conversion &, std::span<const SoundPrim>, Scene &);
} // namespace usd
