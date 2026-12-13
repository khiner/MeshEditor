#pragma once

#include "gpu/Element.h"
#include "gpu/ElementWork.h"

#include <span>
#include <vector>

namespace mtl {
struct ComputeChain;
} // namespace mtl
namespace state {
struct Registry;
} // namespace state
template<typename T> struct BufferArena;

// Count bounds elements and Incidence bounds their corner references.
// LoopFans bounds fan corners for face seeds.
// Use sorted unique handles for host seeds and omit lists for All or closure levels.
struct ClosureSeed {
    ElementWork Work{};
    uint32_t Count{}, Incidence{}, LoopFans{};
    std::vector<uint32_t> Vertices{};
    bool All{};
};

// Primitive levels include face loops, wire pairs and retained vertices.
// Vertex levels include incident corners, faces, edges and next corners or wire partners.
// Use host bounds to record dependent levels before submission and read actual counts and seeds afterward.
struct MeshClosure {
    std::array<ElementWork, 4> Elements{}; // Vertices, halfedges, faces, edges.
    std::array<uint32_t, 4> Counts{};
    std::array<uint32_t, 4> Bounds{}; // Dispatch bounds before reading counts
    uint32_t VertexFans{}; // Fan corner bound for vertices of a face or edge level

    // Size the next level from face loop lengths or edge endpoint fan sizes.
    void EncodeIncidence(state::Registry &, mtl::ComputeChain &, uint32_t id, Element);
    void Finish(const mtl::ComputeChain &);
    ClosureSeed Seed(Element) const;

private:
    std::array<uint32_t, 2> IncidenceWords{InvalidOffset, InvalidOffset}; // Faces, edges
    std::array<uint32_t, 2> Incidences{};
};

// Take loose wires from edge seeds and face-owned edges from face seeds.
MeshClosure EncodePrimitiveClosure(state::Registry &, mtl::ComputeChain &, uint32_t id, const ClosureSeed &faces, const ClosureSeed &wires = {}, const ClosureSeed &retained = {}, bool retain_isolated_only = false);
MeshClosure EncodeVertexClosure(state::Registry &, mtl::ComputeChain &, uint32_t id, const ClosureSeed &vertices);
ClosureSeed EncodeEdgeVertices(state::Registry &, mtl::ComputeChain &, uint32_t id, const ClosureSeed &edges);
ClosureSeed EncodeAllSeed(state::Registry &, mtl::ComputeChain &, uint32_t id, Element);
// Finish listed live handles on the host.
ClosureSeed ListSeed(state::Registry &, mtl::ComputeChain &, uint32_t id, Element, std::span<const uint32_t> handles);
// Read face incidences on the host.
ClosureSeed FaceSeed(const state::Registry &, uint32_t id, const BufferArena<uint32_t> &, ElementWork faces);
// Use host bounds and vertices to record the incident face or edge level before submission.
ClosureSeed AroundVertices(const state::Registry &, uint32_t id, Element, ElementWork work, const ClosureSeed &vertices);
struct VertexNeighborhood {
    std::vector<uint32_t> Listed, Vertices, Faces;
};
// Mark listed vertices, incident faces and all vertices of those faces on the host.
VertexNeighborhood MarkVertexNeighborhood(const state::Registry &, uint32_t id, std::span<const uint32_t> vertices);

// Validate ownership of faces and their derived triangles and read Count after submission.
struct FaceTriangles {
    ElementWork Triangles{};
    uint32_t Count{};

    void Finish(const mtl::ComputeChain &);

private:
    friend FaceTriangles EncodeFaceTriangles(state::Registry &, mtl::ComputeChain &, uint32_t, const ClosureSeed &);
    uint32_t TotalWord{InvalidOffset};
};
FaceTriangles EncodeFaceTriangles(state::Registry &, mtl::ComputeChain &, uint32_t id, const ClosureSeed &faces);
