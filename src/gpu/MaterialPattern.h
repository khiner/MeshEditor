#pragma once

#include "gpu/OpPoint.h"

#ifdef __METAL_VERSION__
#include "gpu/SceneViewUBO.h"
#else
#include <bit>
#endif

// Assign one input mask bit per gltf_pbr socket in Surface order.
// Store computed words in the same order.
enum class PbrInput : uint32_t {
    BaseColor,
    Metallic,
    Roughness,
    Normal, // The shading normal in the tangent frame, as a normal texture's texel maps to [-1, 1]
    Occlusion, // The factor on the light beneath the coat
    Specular,
    SpecularColor,
    Alpha, // Coverage, which alpha blending reads
    Iridescence,
    IridescenceThickness, // In nanometers
    SheenColor,
    SheenRoughness,
    Clearcoat,
    ClearcoatRoughness,
    ClearcoatNormal, // In the tangent frame, as Normal
    Emissive,
    Thickness, // In the mesh's space
    AnisotropyStrength,
    AnisotropyRotation, // In radians, counterclockwise from the tangent
    // OpenPbr-specific inputs
    SubsurfaceWeight,
    SubsurfaceColor,
    CoatColor,
    Ior, // The index of refraction, which both models read
    Count,
};
// BSDF and EDF follow the numeric sockets. Neither contributes words to the numeric input layout.
GPU_CONSTANT uint32_t DistributionInputs = 3u << uint32_t(PbrInput::Count);
// Three-word inputs, with one word for all others
GPU_CONSTANT uint32_t PbrInputTriples = (1u << uint32_t(PbrInput::BaseColor)) | (1u << uint32_t(PbrInput::Normal)) | (1u << uint32_t(PbrInput::SpecularColor)) |
    (1u << uint32_t(PbrInput::SheenColor)) | (1u << uint32_t(PbrInput::ClearcoatNormal)) | (1u << uint32_t(PbrInput::Emissive)) | (1u << uint32_t(PbrInput::SubsurfaceColor)) |
    (1u << uint32_t(PbrInput::CoatColor));

// Surface lobes share numeric signals. References index the value block, hit words or declaration defaults.
// The header immediately precedes the image table. Parameters and lobes precede the header.
struct SurfaceHeader {
    uint32_t Count, Emission, Words; // Words excludes the header itself.
};
GPU_CONSTANT uint32_t SurfaceHit = 1u << 31;
GPU_CONSTANT uint32_t SurfaceDefault = 1u << 30;
enum class SurfaceLobeKind : uint32_t { Diffuse,
                                        Translucent,
                                        Dielectric };
struct SurfaceLobe {
    SurfaceLobeKind Kind;
    uint32_t Color, Weight, Normal, Roughness, Ior, Tangent, Retroreflective;
    uint32_t Factors, Count;
};
enum class SurfaceFactorKind : uint32_t { Mix,
                                          Complement,
                                          Scalar,
                                          Color,
                                          Coat,
                                          Filter };
enum class SurfaceFilter : uint32_t { Opaque,
                                      Clear,
                                      Lobe,
                                      Mix,
                                      Add,
                                      Layer };
struct SurfaceFactor {
    SurfaceFactorKind Kind;
    uint32_t Source;
};

// Use InvalidOffset for materials without a program.
// For programs with named attributes, store the mesh record count followed by each record's table offset in words.
// Alpha indexes PatternAlpha in record words, or zero if rays cannot read alpha directly.
struct MaterialPattern {
    OpProgramRef Program DEFAULT();
    uint32_t Inputs DEFAULT(); // A bit per PbrInput
    uint32_t Words DEFAULT();
    uint32_t Alpha DEFAULT();
};

// Rays can read a scaled and biased UDIM channel directly.
// Tile number = First + floor(U) + Columns × floor(V).
// Sample at fractional UV or use Fallback for a missing tile.
// Fields except Channel and Tiles index value words, with default scale 1 and bias 0 for InvalidOffset.
// Tiles follow this record.
struct PatternAlpha {
    uint32_t Set, U, V, Columns, First, Fallback, Scale, Bias, Channel, Tiles;
};
// Each tile stores its number and default as value indices, plus a texture slot and sampling state.
struct PatternAlphaTile {
    uint32_t Number, Slot, Sampling, Default;
};

// Follow the header with pixel words at the widest pattern stride, then ray sample words and any listed fragment words.
GPU_CONSTANT uint32_t PatternWordsHeader = 4u;

inline uint32_t PbrInputWord(uint32_t inputs, PbrInput input) {
    const uint32_t before = inputs & ((1u << uint32_t(input)) - 1u);
#ifdef __METAL_VERSION__
    return popcount(before) + 2u * popcount(before & PbrInputTriples);
#else
    return uint32_t(std::popcount(before) + 2 * std::popcount(before & PbrInputTriples));
#endif
}

#ifdef __METAL_VERSION__
inline uint PatternPixelWord(constant SceneViewUBO &view, uint2 pixel) { return PatternWordsHeader + (pixel.y * view.PixelWidth + pixel.x) * view.PatternStride; }
inline uint PatternFragmentWord(constant SceneViewUBO &view, uint entry) { return view.PatternFragmentWords + entry * view.PatternStride; }
inline uint PatternRingWord(constant SceneViewUBO &view, uint listed) { return view.PatternRing + listed * view.PatternStride; }
#endif
