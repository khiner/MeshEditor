#pragma once
#include "gpu/DebugChannel.h"
#include "gpu/NamedAttributeRef.h"

// Id, menu label, default USD prim name, raw source, USD data type, storage, material diagnostic.
#define RENDER_CHANNELS(X)                                                                                                                                       \
    X(Color, "Color", "color", "Ci", "color3f", Vec3, None)                                                                                                      \
    X(Alpha, "Alpha", "alpha", "a", "float", Float, None)                                                                                                        \
    X(Depth, "Camera depth", "Z", "cameraDepth", "float", Float, None)                                                                                           \
    X(Normal, "World normal", "N", "normal", "normal3f", Vec3, None)                                                                                             \
    X(Id, "Object ID", "ID", "id", "int", Int, None)                                                                                                             \
    X(Position, "World position", "P", "position", "point3f", Vec3, None)                                                                                        \
    X(EyePosition, "Camera position of hit", "Peye", "Peye", "point3f", Vec3, None)                                                                              \
    X(EyeNormal, "Camera normal", "Neye", "Neye", "normal3f", Vec3, None)                                                                                        \
    X(Geometric, "Geometric normal", "Ng", "Ng", "normal3f", Vec3, None)                                                                                         \
    X(Uv, "UV", "UV", "uv", "float2", Vec2, None)                                                                                                                \
    X(Uv1, "UV 2", "UV1", "uv1", "float2", Vec2, None)                                                                                                           \
    X(ElementId, "Element ID", "elementId", "elementId", "int", Int, None)                                                                                       \
    X(MaterialId, "Material ID", "materialId", "materialId", "int", Int, None)                                                                                   \
    X(Motion, "Motion vector", "motion", "motion", "vector3f", Vec3, None)                                                                                       \
    X(Primvar, "Named primvar", "st", "st", "float2", Vec2, None)                                                                                                \
    X(BaseColor, "Base color", "baseColor", "baseColor", "color3f", Vec3, BaseColor)                                                                             \
    X(Opacity, "Surface opacity", "opacity", "opacity", "float", Float, Alpha)                                                                                   \
    X(Emission, "Emission", "emission", "emission", "color3f", Vec3, Emissive)                                                                                   \
    X(Roughness, "Roughness", "roughness", "roughness", "float", Float, Roughness)                                                                               \
    X(Metallic, "Metallic", "metallic", "metallic", "float", Float, Metallic)                                                                                    \
    X(Occlusion, "Occlusion", "occlusion", "occlusion", "float", Float, Occlusion)                                                                               \
    X(ShadingNormal, "Shading normal", "shadingNormal", "shadingNormal", "normal3f", Vec3, NormalShading)                                                        \
    X(TextureNormal, "Texture normal", "textureNormal", "textureNormal", "normal3f", Vec3, NormalTexture)                                                        \
    X(Tangent, "Tangent", "tangent", "tangent", "vector3f", Vec3, Tangent)                                                                                       \
    X(Bitangent, "Bitangent", "bitangent", "bitangent", "vector3f", Vec3, Bitangent)                                                                             \
    X(TangentSign, "Tangent sign", "tangentSign", "tangentSign", "float", Float, TangentW)                                                                       \
    X(Clearcoat, "Coat", "coat", "coat", "float", Float, ClearcoatFactor)                                                                                        \
    X(CoatRoughness, "Coat roughness", "coatRoughness", "coatRoughness", "float", Float, ClearcoatRoughness)                                                     \
    X(CoatNormal, "Coat normal", "coatNormal", "coatNormal", "normal3f", Vec3, ClearcoatNormal)                                                                  \
    X(SheenColor, "Sheen color", "sheenColor", "sheenColor", "color3f", Vec3, SheenColor)                                                                        \
    X(SheenRoughness, "Sheen roughness", "sheenRoughness", "sheenRoughness", "float", Float, SheenRoughness)                                                     \
    X(Specular, "Specular", "specular", "specular", "float", Float, SpecularFactor)                                                                              \
    X(SpecularColor, "Specular color", "specularColor", "specularColor", "color3f", Vec3, SpecularColor)                                                         \
    X(Transmission, "Transmission", "transmission", "transmission", "float", Float, TransmissionFactor)                                                          \
    X(Thickness, "Thickness", "thickness", "thickness", "float", Float, VolumeThickness)                                                                         \
    X(DiffuseTransmission, "Diffuse transmission", "diffuseTransmission", "diffuseTransmission", "float", Float, DiffuseTransmissionFactor)                      \
    X(DiffuseTransmissionColor, "Diffuse transmission color", "diffuseTransmissionColor", "diffuseTransmissionColor", "color3f", Vec3, DiffuseTransmissionColor) \
    X(Iridescence, "Iridescence", "iridescence", "iridescence", "float", Float, IridescenceFactor)                                                               \
    X(IridescenceThickness, "Iridescence thickness", "iridescenceThickness", "iridescenceThickness", "float", Float, IridescenceThickness)                       \
    X(Anisotropy, "Anisotropy", "anisotropy", "anisotropy", "float", Float, AnisotropyStrength)                                                                  \
    X(AnisotropyDirection, "Anisotropy direction", "anisotropyDirection", "anisotropyDirection", "float2", Vec2, AnisotropyDirection)                            \
    X(DirectDiffuse, "Direct diffuse", "directDiffuse", "directDiffuse", "color3f", Vec3, None)                                                                  \
    X(DirectGlossy, "Direct specular", "directSpecular", "directSpecular", "color3f", Vec3, None)                                                                \
    X(Indirect, "Remaining light", "remainder", "remainder", "color3f", Vec3, None)

#define CHANNEL_ENUM(name, ...) name,
enum class OutputChannel : uint8_t { RENDER_CHANNELS(CHANNEL_ENUM) Count };
#undef CHANNEL_ENUM

struct RenderVarField {
    OutputChannel Source;
    AttributeType Type;
    DebugChannel Diagnostic;
    uint32_t Word, Column;
};

#ifndef __METAL_VERSION__
struct ChannelInfo {
    const char *Label, *Leaf, *Source, *Type;
    AttributeType Storage;
    DebugChannel Diagnostic;
};
#define CHANNEL_INFO(name, label, leaf, source, type, storage, debug) {label, leaf, source, type, AttributeType::storage, DebugChannel::debug},
inline constexpr ChannelInfo RenderVarPresets[]{RENDER_CHANNELS(CHANNEL_INFO)};
#undef CHANNEL_INFO
static_assert(uint32_t(OutputChannel::Count) < 64);
constexpr uint64_t OutputBit(OutputChannel c) { return uint64_t{1} << uint32_t(c); }
inline constexpr uint64_t ColorPlanes = OutputBit(OutputChannel::Color) | OutputBit(OutputChannel::Alpha);
inline constexpr uint64_t LightingPlanes = OutputBit(OutputChannel::DirectDiffuse) | OutputBit(OutputChannel::DirectGlossy) | OutputBit(OutputChannel::Indirect);
inline constexpr uint64_t MaterialPlanes = ~(OutputBit(OutputChannel::BaseColor) - 1);
inline constexpr uint64_t SurfacePlanes = ~ColorPlanes;
#endif
#undef RENDER_CHANNELS
