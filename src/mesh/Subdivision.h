#pragma once

#include "gpu/MeshTopologyOp.h"
#include "mesh/NamedAttribute.h"

#include <string_view>

struct MeshStore;

// The rule set of a uniform subdivision.
struct SubdivisionRules {
    SubdivisionScheme Scheme{SubdivisionScheme::CatmullClark};
    BoundaryInterpolation Boundary{BoundaryInterpolation::EdgeOnly};
    FaceVaryingInterpolation FaceVarying{FaceVaryingInterpolation::Boundaries};
    TriangleSubdivision Triangles{TriangleSubdivision::CatmullClark};
};

// Float sharpness of edges and vertices, 0 smooth and 10 or more infinitely sharp, which each level lowers by one.
constexpr std::string_view EdgeCreaseName{"crease_edge"}, VertexCreaseName{"crease_vert"};
// The Bool face attribute marking the faces subdivision refines with their neighbors and then drops.
constexpr std::string_view HoleName{"hole"};
// Whether an attribute is a Float edge crease, a Float vertex crease or a Bool hole face, and so one of the subdivision attributes.
inline bool IsSubdivisionAttribute(const NamedAttribute &attribute) {
    const auto name = attribute.NameView();
    return (attribute.Type == AttributeType::Float && attribute.Domain == AttributeDomain::Edge && name == EdgeCreaseName) ||
        (attribute.Type == AttributeType::Float && attribute.Domain == AttributeDomain::Vertex && name == VertexCreaseName) ||
        (attribute.Type == AttributeType::Bool && attribute.Domain == AttributeDomain::Face && name == HoleName);
}
// The record's subdivision attribute of the name, or InvalidOffset when it holds none.
uint32_t FindSubdivisionAttribute(const MeshStore &, uint32_t id, std::string_view name);
