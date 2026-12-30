#pragma once
#include "gpu/Types.h"

// The menu follows the shader enum order. A section starts at its first channel.
#define DEBUG_CHANNELS(X)                                                                 \
    X(None, "None", nullptr)                                                              \
    X(UvCoords0, "Texture Coordinates 0", "Generic")                                      \
    X(UvCoords1, "Texture Coordinates 1", nullptr)                                        \
    X(NormalTexture, "Normal Texture", nullptr)                                           \
    X(NormalGeometry, "Geometry Normal", nullptr)                                         \
    X(Tangent, "Geometry Tangent", nullptr)                                               \
    X(Bitangent, "Geometry Bitangent", nullptr)                                           \
    X(TangentW, "Geometry Tangent W", nullptr)                                            \
    X(NormalShading, "Shading Normal", nullptr)                                           \
    X(Alpha, "Alpha", nullptr)                                                            \
    X(Occlusion, "Occlusion", nullptr)                                                    \
    X(Emissive, "Emissive", nullptr)                                                      \
    X(BaseColor, "Base Color", "Metallic-Roughness")                                      \
    X(Metallic, "Metallic", nullptr)                                                      \
    X(Roughness, "Roughness", nullptr)                                                    \
    X(ClearcoatFactor, "Clearcoat Strength", "Clearcoat")                                 \
    X(ClearcoatRoughness, "Clearcoat Roughness", nullptr)                                 \
    X(ClearcoatNormal, "Clearcoat Normal", nullptr)                                       \
    X(SheenColor, "Sheen Color", "Sheen")                                                 \
    X(SheenRoughness, "Sheen Roughness", nullptr)                                         \
    X(SpecularFactor, "Specular Strength", "Specular")                                    \
    X(SpecularColor, "Specular Color", nullptr)                                           \
    X(TransmissionFactor, "Transmission Strength", "Transmission")                        \
    X(VolumeThickness, "Volume Thickness", nullptr)                                       \
    X(DiffuseTransmissionFactor, "Diffuse Transmission Strength", "Diffuse Transmission") \
    X(DiffuseTransmissionColor, "Diffuse Transmission Color", nullptr)                    \
    X(IridescenceFactor, "Iridescence Strength", "Iridescence")                           \
    X(IridescenceThickness, "Iridescence Thickness", nullptr)                             \
    X(AnisotropyStrength, "Anisotropic Strength", "Anisotropy")                           \
    X(AnisotropyDirection, "Anisotropic Direction", nullptr)

#define DEBUG_ENUM(id, ...) id,
enum class DebugChannel : uint32_t { DEBUG_CHANNELS(DEBUG_ENUM) };
#undef DEBUG_ENUM

#ifndef __METAL_VERSION__
struct DebugChannelInfo {
    const char *Label, *Section;
};
#define DEBUG_INFO(id, label, section) {label, section},
inline constexpr DebugChannelInfo DebugChannels[]{DEBUG_CHANNELS(DEBUG_INFO)};
#undef DEBUG_INFO
static_assert(std::size(DebugChannels) <= 32); // One bit per channel in the material read mask.
#endif
#undef DEBUG_CHANNELS
