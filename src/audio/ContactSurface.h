#pragma once
#include "audio/AudioSchema.h"
#include "state/Entity.h"

#include <vector>

// Tangent-space normal map giving a surface's mesoscale structure, mirroring glTF's normalTextureInfo.
struct SurfaceNormalTexture {
    state::Entity ImageEntity{state::Null};
    std::string Uv{"st"}; // The texture coordinate attribute it reads
    float Scale{1};

    bool operator==(const SurfaceNormalTexture &) const = default;
};

// Node scaling preserves the absolute lengths of the mesh's KHR_audio_rigid_bodies finish.
struct ContactSurface {
    std::string Name{};
    float Roughness{2e-6f}; // Root-mean-square asperity height sigma, m.
    float CorrelationLength{5e-5f}; // Lateral asperity spacing l, m.
    float SpectralSlope{-2.4f}; // 1D power spectrum q^p
    float ShortWavelength{5e-5f / 16};
    float Waviness{2e-6f}; // RMS deviation from flatness, m.
    float WavinessLength{2e-3f}; // Lateral waviness scale, m.
    std::vector<float> Profile{}; // Measured heights in meters or empty for synthesis.
    float SampleSpacing{0}; // Distance along the surface between consecutive Profile samples, m.
    std::optional<SurfaceNormalTexture> NormalTexture{};

    bool HasMeasuredProfile() const { return Profile.size() >= 2 && SampleSpacing > 0; }

    bool operator==(const ContactSurface &) const = default;
};

// Sustained-contact controls apply independently of the viewport's collision settings.
struct SurfaceSoundControls {
    uint32_t MaxVoices{16};
    float SustainLevel{1.f};
    float AccelNoiseGain{1.f}; // Set to zero to disable rigid recoil noise.
    float Coupling{1.f}; // Fraction of vibration applied to contact separation.
    float ContactDamping{1.f}; // Scale Hunt-Crossley dissipation from restitution.
    // Slip or either sweep speed must exceed its threshold (m/s).
    float MinSlipSpeed{0.005f}, MinSweepSpeed{0.005f};
    // Mute individual modal inputs to isolate feedback while retaining body input.
    bool MuteGeometricDrive{false}, MuteFrictionDrive{false};
};

struct SurfaceFinishKey {
    uint64_t Value{0};
};

struct ContactSurfacePreset {
    const char *Name;
    float Roughness, CorrelationLength, SpectralSlope;
};

constexpr float PresetBandRatio{16};

// Representative finishes from the extension's authoring notes.
namespace surfaces::acoustic {
constexpr std::array All{
    ContactSurfacePreset{"Polished", 1e-7f, 1e-5f, -2.8f},
    ContactSurfacePreset{"Machined", 2e-6f, 5e-5f, -2.4f},
    ContactSurfacePreset{"Sandblasted", 1e-5f, 1e-4f, -2.2f},
    ContactSurfacePreset{"Cast", 1e-4f, 1e-3f, -2.0f},
};
inline constexpr const auto &Default{All[1]}; // Machined, matching ContactSurface's own defaults.
} // namespace surfaces::acoustic

// Preserve the authored profile and normal map.
inline ContactSurface WithPreset(ContactSurface out, const ContactSurfacePreset &p) {
    out.Name = p.Name;
    out.Roughness = p.Roughness;
    out.CorrelationLength = p.CorrelationLength;
    out.SpectralSlope = p.SpectralSlope;
    out.ShortWavelength = p.CorrelationLength / PresetBandRatio;
    return out;
}
