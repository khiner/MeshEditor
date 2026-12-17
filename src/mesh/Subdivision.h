#pragma once

#include "gpu/MeshTopologyOp.h"
#include "mesh/NamedAttribute.h"

#include <format>
#include <string_view>

struct MeshStore;

// Keep face-varying sharing independent of the current corner values.
constexpr std::string_view CageFaceName{".cageFace"};
constexpr std::string_view CornerIndexPrefix{".index:"};
inline std::string CornerIndexName(std::string_view channel) {
    if (CornerIndexPrefix.size() + channel.size() < AttributeName{}.size()) return std::format("{}{}", CornerIndexPrefix, channel);
    uint64_t key = 14695981039346656037ull;
    for (unsigned char c : channel) key = (key ^ c) * 1099511628211ull;
    return std::format("{}#{:x}", CornerIndexPrefix, key);
}
inline std::string UvChannel(uint32_t set) { return std::format(".uv{}", set); }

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
uint32_t FindCornerIndices(const MeshStore &, uint32_t id, std::string_view channel);
uint32_t FindSubdivisionAttribute(const MeshStore &, uint32_t id, std::string_view name);
