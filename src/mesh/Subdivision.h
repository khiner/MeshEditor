#pragma once

#include "gpu/MeshTopologyOp.h"

#include <string_view>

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
