#pragma once

#include "gpu/MeshTopologyOp.h"
#include "mesh/NamedAttribute.h"

#include <string_view>

struct MeshStore;

struct SubdivisionRules {
    SubdivisionScheme Scheme{SubdivisionScheme::CatmullClark};
    BoundaryInterpolation Boundary{BoundaryInterpolation::EdgeOnly};
    FaceVaryingInterpolation FaceVarying{FaceVaryingInterpolation::Boundaries};
    TriangleSubdivision Triangles{TriangleSubdivision::CatmullClark};
};

// Decrease crease sharpness by one per level, with zero smooth and values of ten or more infinitely sharp.
constexpr std::string_view EdgeCreaseName{"crease_edge"}, VertexCreaseName{"crease_vert"};
// Refine hole faces with their neighbors before deleting them.
constexpr std::string_view HoleName{"hole"};
inline bool IsSubdivisionAttribute(const NamedAttribute &attribute) {
    const auto name = attribute.NameView();
    return (attribute.Type == AttributeType::Float && attribute.Domain == AttributeDomain::Edge && name == EdgeCreaseName) ||
        (attribute.Type == AttributeType::Float && attribute.Domain == AttributeDomain::Vertex && name == VertexCreaseName) ||
        (attribute.Type == AttributeType::Bool && attribute.Domain == AttributeDomain::Face && name == HoleName);
}
uint32_t FindSubdivisionAttribute(const MeshStore &, uint32_t id, std::string_view name);
