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
    // A material in view computes inputs, which the points it shades read from the pattern words.
    // A hit kernel with PatternResume shades the samples whose first surface the hit driver evaluated.
    Patterns,
    PatternResume,
    // A material samples a texture, and one samples a texture coordinate set other than the first.
    // A surface decode reads only those sets.
    Textures,
    UvSets,
    // A material reads its textures in a layout other than glTF's: metallic and roughness from different textures, coverage from other than the base color texture's alpha, or another channel than glTF reads.
    TextureChannels,
    // A material holds the OpenPbr model, whose fields read as open_pbr_surface's inputs: the coat's IOR, color and darkening, the base weight, the specular weight and color over the dielectric Fresnel, subsurface light and the transmission color.
    OpenPbr,
    // An OpenPbr material's diffuse lobe has roughness, which the energy-compensated Oren-Nayar lobe shades.
    DiffuseRoughness,
    // An OpenPbr material's metal has an edge tint, which the F82-tint Fresnel shades.
    MetalTint,
    // An OpenPbr material has fuzz, which the Zeltner sheen lobe shades.
    Fuzz,
    // A material's pattern computes its alpha as a read of UDIM tiles, which a ray reads as data.
    TiledAlpha,
    // A light's light link or shadow link excludes a link cell, which the light loop tests and the light's shadow rays mask.
    LightLinks,
    // Scene lights cast shadows, which raster shading traces rays for.
    Shadows,
    // Raster shading writes the light of sized and area lights with and without shadows apart, for a filter to combine.
    FilteredShadows,
    // These two select pipelines on the CPU.
    BoundedAreaShadows,
    RayTracing,
};

#ifndef __METAL_VERSION__
using PbrFeatureMask = uint64_t;
constexpr PbrFeatureMask FeatureBit(PbrFeature f) { return uint64_t(1) << uint32_t(f); }
constexpr PbrFeatureMask operator|(PbrFeatureMask a, PbrFeature b) { return a | FeatureBit(b); }
constexpr PbrFeatureMask &operator|=(PbrFeatureMask &a, PbrFeature b) { return a = a | b; }
constexpr bool HasFeature(PbrFeatureMask mask, PbrFeature f) { return (mask & FeatureBit(f)) != 0; }
#endif
