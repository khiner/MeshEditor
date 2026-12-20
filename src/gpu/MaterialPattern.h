#pragma once

#include "gpu/OpPoint.h"
#include "gpu/SurfaceInputs.h"

#ifdef __METAL_VERSION__
#include "gpu/SceneViewUBO.h"
#else
#include <bit>
#endif

enum class PbrInput : uint32_t {
#define SURFACE_INPUT(id, shape, gltf, open, usd, ...) id,
    SURFACE_INPUTS(SURFACE_INPUT)
#undef SURFACE_INPUT
        Count,
};
static_assert(uint32_t(PbrInput::Count) <= 61);
constexpr uint64_t PbrInputBit(PbrInput input) { return uint64_t(1) << uint32_t(input); }
GPU_CONSTANT uint64_t LayeredInputs = uint64_t(1) << 63;
struct SurfaceBase {
    uint32_t Color, F0, Metal, Roughness, Perceptual;
};
GPU_CONSTANT uint64_t DistributionInputs = uint64_t(3) << uint32_t(PbrInput::Count);
GPU_CONSTANT uint32_t SurfaceWidthFloat = 1, SurfaceWidthColor3 = 3, SurfaceWidthNormal3 = 3;
GPU_CONSTANT uint64_t PbrInputTriples = 0
#define SURFACE_INPUT(id, shape, gltf, open, usd, ...) | (uint64_t(SurfaceWidth##shape == 3) << uint32_t(PbrInput::id))
    SURFACE_INPUTS(SURFACE_INPUT)
#undef SURFACE_INPUT
    ;

// Surface lobes share numeric signals. References index the value block, hit words or declaration defaults.
// The header immediately precedes the image table. Parameters and lobes precede the header.
struct SurfaceHeader {
    uint32_t Count, Emission, Medium, Words, Extinction; // Words excludes the header itself.
};
GPU_CONSTANT uint32_t SurfaceHit = 1u << 31;
GPU_CONSTANT uint32_t SurfaceDefault = 1u << 30;
enum class SurfaceLobeKind : uint32_t { Diffuse,
                                        Translucent,
                                        Subsurface,
                                        Sheen,
                                        Fuzz,
                                        Dielectric,
                                        Schlick,
                                        Conductor };
struct SurfaceLobe {
    SurfaceLobeKind Kind;
    uint32_t Color, Weight, Normal, Roughness, Ior, Tangent, Retroreflective;
    uint32_t Compensation, Film, FilmIor, Extinction, Color82, Color90, Exponent;
    // Factors are scalar hit offsets unless tagged with SurfaceHit for an RGB multiplier.
    uint32_t Transmission, Radius, Anisotropy, Factor;
};

// Programs with named reads store the row width followed by rows of OpAttributeRef.
// One binding per draw slot selects a row and the point to read for placement attributes.
struct PatternBinding {
    uint32_t Row, Point;
};

// Use InvalidOffset for materials without a program.
// Alpha is zero, a PatternAlpha offset or a tagged coverage program index.
GPU_CONSTANT uint32_t ProceduralAlpha = 1u << 31;
// Ordered like the inspector inputs, with only the connected boundary values stored.
GPU_CONSTANT uint64_t OpticalInputs = PbrInputBit(PbrInput::BaseColor) | PbrInputBit(PbrInput::Metallic) |
    PbrInputBit(PbrInput::Transmission) | PbrInputBit(PbrInput::Ior) | PbrInputBit(PbrInput::Thickness) |
    PbrInputBit(PbrInput::Iridescence) | PbrInputBit(PbrInput::IridescenceThickness) | PbrInputBit(PbrInput::FilmIor) |
    PbrInputBit(PbrInput::AttenuationColor) | PbrInputBit(PbrInput::AttenuationDistance) | PbrInputBit(PbrInput::Scatter) | PbrInputBit(PbrInput::ScatterAnisotropy);
GPU_CONSTANT uint32_t OpticalWords = 18;
#ifndef __METAL_VERSION__
static_assert(OpticalWords == std::popcount(OpticalInputs) + 2 * std::popcount(OpticalInputs & PbrInputTriples));
#endif
struct BoundaryProgram {
    uint32_t Index DEFAULT(InvalidOffset), Needs DEFAULT();
};
struct MaterialPattern {
    OpProgramRef Program DEFAULT();
    uint64_t Inputs DEFAULT(); // A bit per PbrInput
    uint32_t Words DEFAULT();
    uint32_t Alpha DEFAULT(), AlphaNeeds DEFAULT();
    BoundaryProgram Optics DEFAULT();
    uint32_t BindingOffset DEFAULT(); // Shared PatternBinding array in the attributes buffer, in words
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

// Narrow outputs use direct addressing. For wide outputs each entry indexes a packed block.
// Header words count persistent and reusable hit words, then record overflow across all ray batches.
GPU_CONSTANT uint32_t PatternWordsHeader = 4u;
GPU_CONSTANT uint32_t DirectPatternWords = 8u; // Up to two RGBA values without a dependent load.

inline uint32_t PbrInputWord(uint64_t inputs, PbrInput input) {
    const uint64_t before = inputs & (PbrInputBit(input) - 1u);
#ifdef __METAL_VERSION__
    return uint(popcount(before) + 2u * popcount(before & PbrInputTriples));
#else
    return uint32_t(std::popcount(before) + 2 * std::popcount(before & PbrInputTriples));
#endif
}

#ifdef __METAL_VERSION__
inline uint PatternPixelWord(constant SceneViewUBO &view, uint2 pixel) { return PatternWordsHeader + (pixel.y * view.PixelWidth + pixel.x) * view.PatternStride; }
inline uint PatternFragmentWord(constant SceneViewUBO &view, uint entry) { return view.PatternFragmentWords + entry * view.PatternStride; }
inline uint PatternRingWord(constant SceneViewUBO &view, uint listed) { return view.PatternRing + listed * view.PatternStride; }
#endif
