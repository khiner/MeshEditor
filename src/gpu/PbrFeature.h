#pragma once
#include "gpu/Types.h"

// Each shader function-constant index is its bit position in the pipeline key.
#define PBR_FEATURES(X)                                                                                                                        \
    X(SceneLights, EnableSceneLights)                                                                                                          \
    X(Transmission, EnableTransmission)                                                                                                        \
    X(DiffuseTrans, EnableDiffuseTrans)                                                                                                        \
    X(Clearcoat, EnableClearcoat)                                                                                                              \
    X(Sheen, EnableSheen)                                                                                                                      \
    X(Anisotropy, EnableAnisotropy)                                                                                                            \
    X(Iridescence, EnableIridescence)                                                                                                          \
    X(AlphaBlend, EnableAlphaBlend)                                                                                                            \
    X(OpaqueReceiver, EnableOpaqueReceiver)                                                                                                    \
    X(MeshLights, EnableMeshLights)                                                                                                            \
    X(AreaLights, EnableAreaLights)                                                                                                            \
    X(OpaqueShadows, OpaqueShadows)                                                                                                            \
    X(CullShadowBackfaces, CullShadowBackfaces)                                                                                                \
    X(TiledLights, TiledLights)                                                                                                                \
    X(MultipleShadowSamples, MultipleShadowSamples)                                                                                            \
    X(TransmissionPrepass, TransmissionPrepass) /* Omit transmission materials and exposure to avoid sampling the attachment being written. */ \
    X(NonTriangleTopology, NonTriangleTopology)                                                                                                \
    X(TraceDiffuse, TraceDiffuse)                                                                                                              \
    X(TraceReflections, TraceReflections)                                                                                                      \
    X(PreparePrimary, PreparePrimary)                                                                                                          \
    X(Patterns, EnablePatterns)                                                                                                                \
    X(PatternResume, PatternResume) /* Resume after the hit driver evaluates the first surface. */                                             \
    X(Textures, TexturesConstant)                                                                                                              \
    X(UvSets, UvSetsConstant)                                                                                                                  \
    X(TextureChannels, TextureChannelsConstant) /* Read separate metallic and opacity maps or remapped scalar channels. */                     \
    X(TangentFrame, TangentFrame)                                                                                                              \
    X(OpenPbr, EnableOpenPbr)                                                                                                                  \
    X(Extinction, EnableExtinction)                                                                                                            \
    X(DiffuseRoughness, EnableDiffuseRoughness)                                                                                                \
    X(Metal, EnableMetal)                                                                                                                      \
    X(Dielectric, EnableDielectric)                                                                                                            \
    X(Fuzz, EnableFuzz) /* Zeltner sheen. */                                                                                                   \
    X(TiledAlpha, EnableTiledAlpha) /* Read UDIM alpha directly on ray hits. */                                                                \
    X(LightLinks, EnableLightLinks)                                                                                                            \
    X(Shadows, EnableShadows)                                                                                                                  \
    X(FilteredShadows, FilterShadows) /* Separate shadowed and unshadowed light for filtering. */                                              \
    X(EmitterSampling, EmitterSampling)                                                                                                        \
    X(MaterialXSurface, EnableMaterialXSurface)                                                                                                \
    X(UsdPreview, EnableUsdPreview)                                                                                                            \
    X(MixedModels, MixedModels)                                                                                                                \
    X(PatternScalars, PatternScalars)                                                                                                          \
    X(PatternVectors, PatternVectors)                                                                                                          \
    X(PackedPatterns, PackedPatterns)                                                                                                          \
    X(UnlitOnly, UnlitOnly)                                                                                                                    \
    X(GraphCoverage, EnableGraphCoverage)                                                                                                      \
    X(LayeredBase, EnableLayeredBase)                                                                                                          \
    X(DomeSampling, DomeSampling)                                                                                                              \
    X(Volumes, EnableVolumes) /* Volumes shade themselves and cast shadows on surfaces. */                                                     \
    X(Interiors, EnableInteriors) /* Some volumes fill closed meshes. */                                                                       \
    X(Debug, EnableDebug)                                                                                                                      \
    X(Matte, EnableMatte)                                                                                                                      \
    X(SurfaceOverrides, EnableSurfaceOverrides)

enum class PbrFeature : uint32_t {
#define FEATURE_BIT(bit, symbol) bit,
    PBR_FEATURES(FEATURE_BIT)
#undef FEATURE_BIT
    // These select pipelines on the CPU.
    BoundedAreaShadows,
    RayTracing,
    MaterialOutput,
    LightingOutput,
};

#ifdef __METAL_VERSION__
#define FEATURE_CONSTANT(bit, symbol) constant bool symbol [[function_constant(uint(PbrFeature::bit))]];
PBR_FEATURES(FEATURE_CONSTANT)
#undef FEATURE_CONSTANT
#endif
#undef PBR_FEATURES

// The surface pattern driver specializes its input mask outside the 64 feature bits.
GPU_CONSTANT uint32_t PrimaryNeedsConstant = 64;
static_assert(uint32_t(PbrFeature::LightingOutput) < PrimaryNeedsConstant);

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
