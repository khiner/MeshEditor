#pragma once

#include "audio/AcousticMaterial.h"
#include "audio/AudioClip.h"
#include "audio/AudioTypes.h"
#include "audio/ContactSurface.h"
#include "audio/ModalModes.h"
#include "usd/Geom.h"

// Use one mesheditor: subnamespace per audio component and convert to MeshEditor units and axes.
namespace usd {
inline constexpr std::array<std::string_view, 5> PlaybackModes{
    "onceFromStart", "onceFromStartToEnd", "loopFromStart", "loopFromStartToEnd", "loopFromStage"
};
struct Scene;
struct StageTime;
struct Conversion;

struct SoundSample {
    uint32_t Vertex; // Ordinal
    std::string File; // Resolved
    ClipRange Range;
    float Level{1.f};
};
struct SceneSound {
    uint32_t Node;
    std::optional<AudioEmitter> Emitter;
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
void ReadAudio(const Stage &, const StageTime &, const Conversion &, std::span<const SoundPrim>, Scene &);
} // namespace usd
