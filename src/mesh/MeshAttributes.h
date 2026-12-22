#pragma once

#include "gpu/CustomNormal.h"
#include "gpu/MeshAttributeBit.h"
#include "mesh/NamedAttribute.h"

#include <cstring>
#include <span>

using numeric::vec2, numeric::vec3, numeric::vec4;

// Edge channels index incoming edges by face corner in loop order and append one custom value per wire edge.
template<typename T> struct SourceValues {
    std::vector<T> Values{};
    AttributeDomain Domain{AttributeDomain::Vertex};
};

// Pack named attributes by element with the type's component word count.
struct CustomAttribute {
    AttributeName Name;
    AttributeType Type;
    std::vector<uint32_t> Words;
    AttributeDomain Domain{AttributeDomain::Vertex};
    SurfaceInterpolation Interpolation{};
};
inline CustomAttribute CustomAttributeOf(std::string_view name, AttributeType type, std::span<const std::byte> values, AttributeDomain domain = AttributeDomain::Vertex, SurfaceInterpolation interpolation = {}) {
    CustomAttribute a{.Name = AttributeNameOf(name), .Type = type, .Words = std::vector<uint32_t>(values.size() / sizeof(uint32_t)), .Domain = domain, .Interpolation = interpolation};
    if (!values.empty()) std::memcpy(a.Words.data(), values.data(), values.size());
    return a;
}

// Face sources may supply shading directly instead of authored normals.
struct HeldShading {
    std::vector<uint8_t> FlatFaces; // One for flat shading
    std::vector<uint8_t> SharpEdges; // One for a sharp incoming edge
    std::vector<CustomNormal> CornerNormals; // Empty without custom corner normals
    bool AuthoredNormals{true};
};

// Use vertex channels for meshes without faces and GPU defaults for absent channels.
struct MeshAttributes {
    std::vector<uint32_t> PointData{};
    std::optional<SourceValues<vec3>> Normals{};
    std::optional<SourceValues<vec4>> Tangents{}, Colors0{};
    std::optional<SourceValues<vec2>> TexCoords0{}, TexCoords1{}, TexCoords2{}, TexCoords3{};
    std::array<SurfaceInterpolation, 6> Interpolation{}; // UV sets, color and opacity
    uint8_t Colors0ComponentCount{}; // 3 or 4 components, 0 for absent COLOR_0, always vec4 on CPU
    std::vector<CustomAttribute> Custom{};
    std::optional<HeldShading> Shading{};
};
