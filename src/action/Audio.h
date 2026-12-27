#pragma once

#include "action/Core.h"
#include "audio/AudioSamples.h"
#include "audio/AudioTypes.h"
#include "audio/ContactModel.h"
#include "audio/ContactSurface.h"
#include "audio/RealImpactComponents.h"

namespace action::audio {
using numeric::dvec3;

struct SetModel {
    SoundVerticesModel Model;
    state::Entity Entity{state::Null};
};
struct SetExciteVertex {
    uint32_t VertexIndex;
    uint32_t MeshVertex;
    state::Entity Entity{state::Null};
};
struct StartExcite {
    uint32_t Vertex;
    state::Entity Entity{state::Null};
    std::optional<double> Seconds;
};
struct StopExcite {
    state::Entity Entity{state::Null};
};
struct DeleteSoundObject {
    state::Entity Entity{state::Null};
};
struct ApplyModalModel {
    state::Entity SoundEntity;
    std::filesystem::path Path;
};
struct EditClipRange {
    state::Entity Entity;
    ClipRange Range;
};
struct SetEmitter {
    state::Entity Entity;
    std::unique_ptr<AudioEmitter> Value;
};
struct DetachEmitter {
    state::Entity Entity;
};
struct EditStrike {
    state::Entity Entity;
    std::optional<double> Seconds;
};
// Retain selected vertices through the asynchronous dialog.
struct AssignVertexSamples {
    std::vector<uint32_t> MeshVertices;
    std::unique_ptr<SampleClip> Clip;
    state::Entity Entity{state::Null};
};
struct ActivateRealImpactMicrophone {
    state::Entity TargetSoundEntity;
    state::Entity Entity{state::Null};
};
struct RemoveVertexSamples {
    std::vector<uint32_t> MeshVertices;
    state::Entity Entity{state::Null};
};
// Identify placed sounds by owner, node and placement because action payloads exclude placed entities.
struct ApplyExciteImpact {
    state::Entity InstanceEntity;
    uint32_t VertexIndex;
    uint32_t Node{InvalidOffset}, Placement{};
    std::optional<double> Seconds;
};
struct ClearExciteImpacts {};

// Create missing settings from the same defaults shown by the controls.
struct EnsureModalSettings {
    state::Entity Entity{state::Null};
};
struct SetMaterialPreset {
    std::string Name;
    bool Striker{false};
    state::Entity Entity{state::Null};
};
struct SetSurfacePreset {
    std::string Name;
    state::Entity Entity{state::Null};
};
// Zero SampleRate selects the device default.
struct SetOutputDevice {
    std::string DeviceName;
    uint32_t SampleRate{0};
};

using Action = std::variant<
    SetModel, SetExciteVertex,
    StartExcite, StopExcite, DeleteSoundObject,
    EnsureModalSettings, ApplyModalModel,
    EditClipRange, SetEmitter, DetachEmitter, EditStrike, AssignVertexSamples, RemoveVertexSamples, ActivateRealImpactMicrophone,
    ApplyExciteImpact, ClearExciteImpacts,
    SetMaterialPreset, SetSurfacePreset, SetOutputDevice,
    PatchFields<ModalSolveSettings, bool>, PatchFields<ModalSolveSettings, uint32_t>,
    PatchFields<ModalSolveSettings, float>, PatchFields<ModalSolveSettings, double>,
    PatchFields<ModalSolveSettings, std::optional<float>>, PatchFields<ModalSolveSettings, dvec3>,
    PatchFields<ModalSolveSettings, std::vector<dvec3>>,
    PatchFields<ModalSolveSettings, fastfem::Discretization>, PatchFields<ModalSolveSettings, fastfem::TetRefinement>,
    PatchFields<AcousticMaterial, double>, PatchFields<ContactSurface, float>>;

void Apply(state::Registry &, const Action &);
} // namespace action::audio
namespace action {
void Append(Destination, audio::Action);
}
