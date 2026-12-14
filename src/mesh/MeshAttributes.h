#pragma once

#include "gpu/CustomNormal.h"
#include "gpu/MeshAttributeBit.h"
#include "mesh/NamedAttribute.h"

#include <optional>

using numeric::vec2, numeric::vec3, numeric::vec4;

// Edge channels index incoming edges by face corner in loop order and append one custom value per wire edge.
enum class SourceDomain : uint8_t {
    Vertex,
    Corner,
    Face,
    Edge,
};

template<typename T> struct SourceValues {
    std::vector<T> Values{};
    SourceDomain Domain{SourceDomain::Vertex};
};

// Pack named attributes by element with the type's component word count.
struct CustomAttribute {
    AttributeName Name;
    AttributeType Type;
    std::vector<uint32_t> Words;
    SourceDomain Domain{SourceDomain::Vertex};
};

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
    uint8_t Colors0ComponentCount{}; // 3 or 4 components, 0 for absent COLOR_0, always vec4 on CPU
    std::vector<CustomAttribute> Custom{};
    std::optional<HeldShading> Shading{};
};
