#pragma once

#include "gpu/CustomNormal.h"
#include "gpu/MeshAttributeBit.h"
#include "mesh/NamedAttribute.h"

#include <optional>

using numeric::vec2, numeric::vec3, numeric::vec4;

// The elements a source channel holds one value for: vertices, face corners in face loop order, or faces.
// An Edge channel holds at each face corner the value of the edge to it from the previous corner of its face, then a custom attribute's one value at each wire edge.
enum class SourceDomain : uint8_t {
    Vertex,
    Corner,
    Face,
    Edge,
};

// A source channel's values, one per element of its domain.
template<typename T> struct SourceValues {
    std::vector<T> Values{};
    SourceDomain Domain{SourceDomain::Vertex};
};

// A source attribute with its type's component words per element of its domain, which becomes a named attribute of the created mesh.
struct CustomAttribute {
    AttributeName Name;
    AttributeType Type;
    std::vector<uint32_t> Words;
    SourceDomain Domain{SourceDomain::Vertex};
};

// The shading a record holds, which a source of faces holds in place of authored normals to derive it from.
struct HeldShading {
    std::vector<uint8_t> FlatFaces; // By face, where 1 marks a flat-shaded face
    std::vector<uint8_t> SharpEdges; // By face corner, where 1 marks the edge to it from the previous corner sharp
    std::vector<CustomNormal> CornerNormals; // By face corner, or empty without custom normals
    bool AuthoredNormals{true}; // Whether the record's normals are authored
};

// A mesh source's channels, each in its own domain.
// A mesh without faces holds Vertex channels.
// Absent channels use GPU defaults.
struct MeshAttributes {
    std::optional<SourceValues<vec3>> Normals{};
    std::optional<SourceValues<vec4>> Tangents{}, Colors0{};
    std::optional<SourceValues<vec2>> TexCoords0{}, TexCoords1{}, TexCoords2{}, TexCoords3{};
    uint8_t Colors0ComponentCount{}; // 3 or 4 (0 = COLOR_0 absent); CPU storage is always vec4
    std::vector<CustomAttribute> Custom{}; // Unique names
    std::optional<HeldShading> Shading{};
};
