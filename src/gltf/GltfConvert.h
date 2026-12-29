#pragma once

#include "animation/AnimationData.h"
#include "image/MimeType.h"
#include "physics/PhysicsTypes.h"
#include "render/MaterialTextureSchema.h"
#include <fastgltf/types.hpp>

#include <format>

namespace gltf::detail {
using ExtrasMap = std::map<uint64_t, std::string>;

inline uint64_t ExtrasKey(uint32_t category, size_t idx) { return (uint64_t(category) << 32) | uint64_t(idx); }

// Import explicit shading attributes before deriving shading from normals.
// Each corner records face flatness, incoming edge sharpness and a custom normal offset.
inline constexpr std::string_view HeldSharpnessAttribute{"_MESHEDITOR_SHARPNESS"}, HeldNormalOffsetAttribute{"_MESHEDITOR_NORMAL_OFFSET"};

inline constexpr std::string_view SplatRotation{"KHR_gaussian_splatting:ROTATION"}, SplatScale{"KHR_gaussian_splatting:SCALE"}, SplatOpacity{"KHR_gaussian_splatting:OPACITY"};
inline std::string SplatHarmonic(uint32_t index) {
    const auto degree = uint32_t(std::sqrt(float(index)));
    return std::format("KHR_gaussian_splatting:SH_DEGREE_{}_COEF_{}", degree, index - degree * degree);
}

inline MimeType ToMimeType(fastgltf::MimeType m) {
    switch (m) {
        case fastgltf::MimeType::JPEG: return MimeType::JPEG;
        case fastgltf::MimeType::PNG: return MimeType::PNG;
        case fastgltf::MimeType::KTX2: return MimeType::KTX2;
        case fastgltf::MimeType::DDS: return MimeType::DDS;
        case fastgltf::MimeType::WEBP: return MimeType::WEBP;
        default: return MimeType::None;
    }
}
// Return an empty result for unsupported glTF types.
inline fastgltf::MimeType FromMimeType(MimeType m) {
    switch (m) {
        case MimeType::JPEG: return fastgltf::MimeType::JPEG;
        case MimeType::PNG: return fastgltf::MimeType::PNG;
        case MimeType::KTX2: return fastgltf::MimeType::KTX2;
        case MimeType::DDS: return fastgltf::MimeType::DDS;
        case MimeType::WEBP: return fastgltf::MimeType::WEBP;
        case MimeType::None:
        case MimeType::EXR:
        case MimeType::AVIF:
        case MimeType::HDR:
        case MimeType::HEIF: return fastgltf::MimeType::None;
    }
}

// AlphaMode and CombineMode share fastgltf's ordinals.
static_assert(uint8_t(fastgltf::AlphaMode::Opaque) == uint8_t(MaterialAlphaMode::Opaque) && uint8_t(fastgltf::AlphaMode::Mask) == uint8_t(MaterialAlphaMode::Mask) && uint8_t(fastgltf::AlphaMode::Blend) == uint8_t(MaterialAlphaMode::Blend));
inline MaterialAlphaMode ToAlphaMode(fastgltf::AlphaMode m) { return MaterialAlphaMode(uint8_t(m)); }
inline fastgltf::AlphaMode FromAlphaMode(MaterialAlphaMode m) { return fastgltf::AlphaMode(uint8_t(m)); }

static_assert(uint8_t(fastgltf::CombineMode::Average) == uint8_t(PhysicsCombineMode::Average) && uint8_t(fastgltf::CombineMode::Minimum) == uint8_t(PhysicsCombineMode::Minimum) && uint8_t(fastgltf::CombineMode::Maximum) == uint8_t(PhysicsCombineMode::Maximum) && uint8_t(fastgltf::CombineMode::Multiply) == uint8_t(PhysicsCombineMode::Multiply));
// Treat fastgltf's Invalid combine mode as the spec default.
inline PhysicsCombineMode ToCombineMode(fastgltf::CombineMode m) { return m == fastgltf::CombineMode::Invalid ? PhysicsCombineMode::Average : PhysicsCombineMode(uint8_t(m)); }
inline fastgltf::CombineMode FromCombineMode(PhysicsCombineMode m) { return fastgltf::CombineMode(uint8_t(m)); }

inline AnimationInterpolation ToInterp(fastgltf::AnimationInterpolation i) {
    switch (i) {
        case fastgltf::AnimationInterpolation::Step: return AnimationInterpolation::Step;
        case fastgltf::AnimationInterpolation::Linear: return AnimationInterpolation::Linear;
        case fastgltf::AnimationInterpolation::CubicSpline: return AnimationInterpolation::CubicSpline;
    }
}
inline fastgltf::AnimationInterpolation FromInterp(AnimationInterpolation i) {
    switch (i) {
        case AnimationInterpolation::Step: return fastgltf::AnimationInterpolation::Step;
        case AnimationInterpolation::Linear: return fastgltf::AnimationInterpolation::Linear;
        case AnimationInterpolation::CubicSpline: return fastgltf::AnimationInterpolation::CubicSpline;
    }
}

inline SamplerFilter ToFilter(fastgltf::Filter f) {
    switch (f) {
        case fastgltf::Filter::Nearest: return SamplerFilter::Nearest;
        case fastgltf::Filter::Linear: return SamplerFilter::Linear;
        case fastgltf::Filter::NearestMipMapNearest: return SamplerFilter::NearestMipMapNearest;
        case fastgltf::Filter::LinearMipMapNearest: return SamplerFilter::LinearMipMapNearest;
        case fastgltf::Filter::NearestMipMapLinear: return SamplerFilter::NearestMipMapLinear;
        case fastgltf::Filter::LinearMipMapLinear: return SamplerFilter::LinearMipMapLinear;
    }
}
inline fastgltf::Filter FromFilter(SamplerFilter f) {
    switch (f) {
        case SamplerFilter::Nearest: return fastgltf::Filter::Nearest;
        case SamplerFilter::Linear: return fastgltf::Filter::Linear;
        case SamplerFilter::NearestMipMapNearest: return fastgltf::Filter::NearestMipMapNearest;
        case SamplerFilter::LinearMipMapNearest: return fastgltf::Filter::LinearMipMapNearest;
        case SamplerFilter::NearestMipMapLinear: return fastgltf::Filter::NearestMipMapLinear;
        case SamplerFilter::LinearMipMapLinear: return fastgltf::Filter::LinearMipMapLinear;
    }
}
inline TextureWrap ToWrap(fastgltf::Wrap w) {
    switch (w) {
        case fastgltf::Wrap::ClampToEdge: return TextureWrap::ClampToEdge;
        case fastgltf::Wrap::MirroredRepeat: return TextureWrap::MirroredRepeat;
        case fastgltf::Wrap::Repeat: return TextureWrap::Repeat;
    }
}
// Approximate clamp to black with glTF clamp to edge.
inline fastgltf::Wrap FromWrap(TextureWrap w) {
    switch (w) {
        case TextureWrap::ClampToEdge:
        case TextureWrap::ClampToBlack: return fastgltf::Wrap::ClampToEdge;
        case TextureWrap::MirroredRepeat: return fastgltf::Wrap::MirroredRepeat;
        case TextureWrap::Repeat: return fastgltf::Wrap::Repeat;
    }
}

constexpr double Ln1000 = 3 * std::numbers::ln10;

} // namespace gltf::detail
