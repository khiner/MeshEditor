#pragma once
#include "gpu/Types.h"

// Each shader function-constant index is its bit position in the pipeline key.
enum class PbrFeature : uint32_t {
    SceneLights,
    Transmission,
    DiffuseTrans,
    Clearcoat,
    Sheen,
    Anisotropy,
    Iridescence,
    AlphaBlend,
    OpaqueReceiver,
    AreaLights,
    OpaqueShadows,
    CullShadowBackfaces,
    TiledLights,
    MultipleShadowSamples,
    TransmissionPrepass,
    NonTriangleTopology,
    TraceDiffuse,
    TraceReflections,
    PreparePrimary,
    // Read computed material inputs from pattern words.
    // Resume shading samples after the hit driver evaluates the first surface.
    Patterns,
    PatternResume,
    // Decode only the texture coordinate sets in use.
    Textures,
    UvSets,
    // Enable custom channels for separate metallic and roughness maps, nonstandard coverage sources or channel remapping.
    TextureChannels,
    // Use OpenPbr coat IOR, color and darkening, base weight, specular weight and color over dielectric Fresnel, subsurface light and transmission color.
    OpenPbr,
    // Use energy-compensated Oren-Nayar shading for rough diffuse.
    DiffuseRoughness,
    // Use F82-tint Fresnel for tinted metal edges.
    MetalTint,
    // Use Zeltner sheen for fuzz.
    Fuzz,
    // Read computed UDIM alpha directly during ray tracing.
    TiledAlpha,
    // Filter direct receivers and shadow casters independently.
    LightLinks,
    // Trace scene light shadows in raster shading.
    Shadows,
    // Separate shadowed and unshadowed contributions from sized and area lights for filtering.
    FilteredShadows,
    // Sample extended emitters and measured profiles.
    EmitterSampling,
    MaterialXSurface,
    // These two select pipelines on the CPU.
    BoundedAreaShadows,
    RayTracing,
};

// Check the drawn features when scheduling and the material inputs when shading.
// Rough diffuse only needs directional evaluation when tracing a diffuse bounce.
inline bool RayNeedsSpecialShading(bool anisotropy, bool fuzz, bool rough_diffuse, bool trace_diffuse) {
    return anisotropy || fuzz || (rough_diffuse && trace_diffuse);
}

#ifndef __METAL_VERSION__
using PbrFeatureMask = uint64_t;
constexpr PbrFeatureMask FeatureBit(PbrFeature f) { return uint64_t(1) << uint32_t(f); }
constexpr PbrFeatureMask operator|(PbrFeatureMask a, PbrFeature b) { return a | FeatureBit(b); }
constexpr PbrFeatureMask &operator|=(PbrFeatureMask &a, PbrFeature b) { return a = a | b; }
constexpr bool HasFeature(PbrFeatureMask mask, PbrFeature f) { return (mask & FeatureBit(f)) != 0; }
#endif
