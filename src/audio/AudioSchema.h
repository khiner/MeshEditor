#pragma once

#include "state/Slot.h"

struct AcousticMaterial;
struct AudioDeviceResource;
struct AudioDeviceInfo;
struct VertexSamples;
struct AudioSamples;
struct AudioEmitter;
struct AudioStrike;
struct AudioOutputConfig;
struct AudioOutputMix;
struct MonitorLimiter;
struct ModalSoundControls;
enum class SoundVerticesModel;
struct ModalSolveSettings;
struct ContactDynamics;
struct Striker;
struct ContactSurface;
struct SurfaceSoundControls;
struct SurfaceFinishKey;
struct ModalAudio;
struct ModalEigenSummary;
struct ModalModes;
struct ModalGain;
struct ModalTuning;
struct ModalWarmStart;
struct RealImpactActiveMicrophone;
struct RealImpactMicrophone;
struct RealImpactVertices;
struct SoundVertexChanges;
struct SoundVertices;
struct VertexForce;
struct AudioGraphRender;
namespace fastfem {
struct MassProperties;
} // namespace fastfem

using AudioSchema = state::Schema<state::AudioBase, state::AudioCount, AcousticMaterial, AudioDeviceResource, AudioDeviceInfo, VertexSamples, AudioSamples, AudioEmitter, AudioStrike, AudioOutputConfig, AudioOutputMix, MonitorLimiter, ModalSoundControls, SoundVerticesModel, ModalSolveSettings, fastfem::MassProperties, ContactDynamics, Striker, ContactSurface, SurfaceSoundControls, SurfaceFinishKey, ModalAudio, ModalEigenSummary, ModalModes, ModalGain, ModalTuning, ModalWarmStart, RealImpactActiveMicrophone, RealImpactMicrophone, RealImpactVertices, SoundVertexChanges, SoundVertices, VertexForce, AudioGraphRender>;
template<typename T>
    requires AudioSchema::Has<T>
inline constexpr state::TypeId state::Slot<T> = AudioSchema::Of<T>();
template<> inline constexpr bool state::Shown<AcousticMaterial> = true;
template<> inline constexpr bool state::Shown<AudioEmitter> = true;
template<> inline constexpr bool state::Shown<VertexSamples> = true;
template<> inline constexpr bool state::Shown<ModalSoundControls> = true;
template<> inline constexpr bool state::Shown<SoundVerticesModel> = true;
template<> inline constexpr bool state::Shown<ModalSolveSettings> = true;
template<> inline constexpr bool state::Shown<fastfem::MassProperties> = true;
template<> inline constexpr bool state::Shown<Striker> = true;
template<> inline constexpr bool state::Shown<ContactSurface> = true;
template<> inline constexpr bool state::Shown<SurfaceSoundControls> = true;
template<> inline constexpr bool state::Shown<ModalEigenSummary> = true;
template<> inline constexpr bool state::Shown<ModalModes> = true;
template<> inline constexpr bool state::Shown<ModalGain> = true;
template<> inline constexpr bool state::Shown<ModalTuning> = true;
template<> inline constexpr bool state::Shown<RealImpactMicrophone> = true;
template<> inline constexpr bool state::Shown<RealImpactVertices> = true;
