#pragma once

#include "gpu/MeshAttributeBit.h"
#include "mesh/NamedAttribute.h"

#include <cstring>
#include <span>

using numeric::vec2, numeric::vec3, numeric::vec4;

struct SourceNormals {
    std::vector<vec3> Values{};
    AttributeDomain Domain{AttributeDomain::Vertex};
};

// Pack named attributes by element with the type's component word count.
// Edge values index incoming edges by face corner in loop order and append one value per wire edge.
struct CustomAttribute {
    AttributeName Name;
    AttributeType Type;
    std::vector<uint32_t> Words;
    AttributeDomain Domain{AttributeDomain::Vertex};
    SurfaceInterpolation Interpolation{};
    bool OnCorners{}; // Store on corners even when all values at each vertex agree
};
inline CustomAttribute CustomAttributeOf(std::string_view name, AttributeType type, std::span<const std::byte> values, AttributeDomain domain = AttributeDomain::Vertex, SurfaceInterpolation interpolation = {}) {
    CustomAttribute a{.Name = AttributeNameOf(name), .Type = type, .Words = std::vector<uint32_t>(values.size() / sizeof(uint32_t)), .Domain = domain, .Interpolation = interpolation};
    if (!values.empty()) std::memcpy(a.Words.data(), values.data(), values.size());
    return a;
}

inline CustomAttribute TexcoordAttribute(std::string_view name, std::span<const vec2> uvs, AttributeDomain domain = AttributeDomain::Corner, SurfaceInterpolation interpolation = {}) {
    auto a = CustomAttributeOf(name, AttributeType::Vec2, std::as_bytes(uvs), domain, interpolation);
    a.OnCorners = true;
    return a;
}

// Face sources may supply shading directly instead of authored normals.
struct HeldShading {
    std::vector<uint8_t> FlatFaces; // One for flat shading
    std::vector<uint8_t> SharpEdges; // One for a sharp incoming edge
    std::vector<vec2> CornerNormals; // Empty without custom corner normals
    bool AuthoredNormals{true};
};

// Meshes without faces have only vertex values.
struct MeshAttributes {
    std::vector<uint32_t> PointData{};
    std::optional<SourceNormals> Normals{};
    std::vector<CustomAttribute> Custom{};
    std::optional<HeldShading> Shading{};
};
