#pragma once

#include "gpu/CornerClassMode.h"
#include "gpu/NormalSector.h"
#include "mesh/CornerNormalOffset.h"
#include "mesh/ElementAttributeView.h"
#include "mesh/Mesh.h"
#include "mesh/NamedAttribute.h"

// Borrow base shading and layer data by handle.
struct CornerNormalView {
    uint32_t ClassMode{uint32_t(CornerClassMode::UniformVertex)};
    std::span<const uint32_t> CornerVertices;
    std::span<const Vertex> Vertices;
    std::span<const vec3> VertexNormals, FaceNormals;
    MeshConnectivity Connectivity;
    NamedAttributeView<bool> SharpFaces;
    ElementAttributeView<uint32_t> CornerSectors;
    ElementAttributeView<NormalSector> NormalSectors;
    NamedAttributeView<vec2> CustomNormals;

    vec3 operator[](uint32_t corner) const {
        const bool mixed = ClassMode == uint32_t(CornerClassMode::Mixed);
        const bool uniform_face = ClassMode == uint32_t(CornerClassMode::UniformFace);
        if (!Connectivity.HalfedgeCount) return VertexNormals[CornerVertices[corner]];
        const uint32_t face = mixed || uniform_face ? *Connectivity.FaceOf(Mesh::HH{corner}) : InvalidOffset;
        const bool flat = uniform_face || (mixed && SharpFaces.GetOr(face));
        const auto root = mixed && !flat ? CornerSectors.GetOr(corner, InvalidOffset) : InvalidOffset;
        vec3 normal = flat ? FaceNormals[face] : root == InvalidOffset ? VertexNormals[CornerVertices[corner]] :
                                                                         NormalSectors[root].Normal;
        const auto offset = CustomNormals.GetOr(corner, DerivedNormalOffset);
        if (offset.x >= 0.f) normal = DecodeNormalOffset(offset, Frame(corner, normal));
        return normal;
    }
    // Return the frame for custom offsets around the derived corner normal.
    CornerNormalFrame Frame(uint32_t corner, vec3 normal) const {
        const Mesh::HH h{corner};
        const auto position = [&](Mesh::HH at) { return Vertices[CornerVertices[*at]].Position; };
        return ComputeCornerFrame(normal, position(h), position(Connectivity.Next(h)), position(Connectivity.Previous(h)));
    }
};
