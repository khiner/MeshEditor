#pragma once
#include "mesh/MeshCreate.h"
#include "mesh/PrimitiveType.h"

namespace primitive {
// Return flat-shaded polygons with optional corner texture coordinates.
MeshSource CreateMesh(const PrimitiveParameters &, bool texcoords = false);
MeshSource PointSource(std::vector<vec3> positions, float radius, PointBasis, bool cyclic);
// Return face handles or uncapped endpoint vertex handles in cylinder creation order.
struct CylinderPart {
    Element Domain;
    uint32_t First, Count;
};
std::array<CylinderPart, 3> CylinderParts(const Cylinder &);

struct BoneOctahedronData {
    MeshData Mesh;
    std::vector<vec3> Normals; // Per vertex
    std::vector<uint32_t> AdjacencyIndices;
};
BoneOctahedronData BoneOctahedron(float length = 1.0f);

struct BoneSphereData {
    MeshData Mesh;
    std::vector<uint32_t> OutlineIndices;
};
BoneSphereData BoneSphereDisc(float radius = 0.05f, uint32_t segments = 32);
} // namespace primitive
