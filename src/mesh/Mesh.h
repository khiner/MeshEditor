#pragma once

#include "gpu/Element.h"
#include "gpu/Vertex.h"
#include "mesh/ElementView.h"

#include "state/Entity.h"

#include <vector>

struct TriangleVertexView;

struct TrianglePoint {
    vec3 Position{0}, Weights{0};
};
TrianglePoint ClosestPointOnTriangle(vec3 p, vec3 a, vec3 b, vec3 c);

namespace he {
constexpr uint32_t null{std::numeric_limits<uint32_t>::max()};

constexpr std::string_view label(Element element) {
    switch (element) {
        case Element::Vertex: return "vertex";
        case Element::Edge: return "edge";
        case Element::Face: return "face";
        case Element::None: return "none";
    }
}

namespace tag {
struct Vertex {};
struct Edge {};
struct Face {};

struct Halfedge {};
} // namespace tag

template<typename Tag>
struct Handle {
    uint32_t Index{null};

    uint32_t operator*() const { return Index; }
    auto operator<=>(const Handle &) const = default;
    explicit operator bool() const { return Index != null; }
};

using VH = Handle<tag::Vertex>;
using HH = Handle<tag::Halfedge>;
using EH = Handle<tag::Edge>;
using FH = Handle<tag::Face>;

// Visit the handles of set bits.
template<typename H>
struct HandleRange {
    std::span<const uint32_t> Live;
    struct Iterator {
        std::span<const uint32_t> Live;
        uint32_t Word{}, Bits{}; // Word follows the word of Bits
        H operator*() const { return {(Word - 1u) * 32u + uint32_t(std::countr_zero(Bits))}; }
        Iterator &operator++() {
            Bits &= Bits - 1u;
            Seek();
            return *this;
        }
        bool operator==(const Iterator &other) const { return Word == other.Word && Bits == other.Bits; }
        void Seek() {
            while (!Bits && Word < Live.size()) Bits = Live[Word++];
        }
    };
    bool contains(H h) const { return *h / 32 < Live.size() && (Live[*h / 32] & (1u << (*h % 32))); }
    Iterator begin() const {
        Iterator it{Live};
        it.Seek();
        return it;
    }
    Iterator end() const { return {Live, uint32_t(Live.size())}; }
};
} // namespace he

inline std::vector<uint32_t> HandleList(const auto &range) {
    std::vector<uint32_t> handles;
    for (const auto h : range) handles.push_back(*h);
    return handles;
}

static constexpr uint32_t InvalidStoreId{~0u};

struct MeshStore;

// Index values by handle and store references as handles.
struct MeshConnectivity {
    std::span<const uint32_t> VertexLive, HalfedgeLive, EdgeLive, FaceLive; // One bit per handle
    uint32_t VertexCount{}, HalfedgeCount{}, EdgeCount{}, FaceCount{};
    uint32_t UnpairedCornerCount{}; // Face corners without an opposite
    std::span<const uint32_t> OutgoingValues, OppositeValues, HalfedgeEdgeValues, HalfedgeFaceValues, EdgeHalfedgeValues;
    std::span<const uvec2> FaceRangeValues, VertexCornerValues;
    std::span<const uvec2> FanItems; // (corner, face) in fan runs, indexed by a vertex's incoming run

    he::HH Outgoing(he::VH v) const { return {OutgoingValues[*v]}; }
    he::HH Opposite(he::HH hh) const { return {OppositeValues[*hh]}; }
    he::EH Edge(he::HH hh) const { return {HalfedgeEdgeValues[*hh]}; }
    he::HH EdgeHalfedge(uint32_t edge) const { return {EdgeHalfedgeValues[edge]}; }
    // Each face owns its half-open loop range.
    uvec2 FaceRange(uint32_t face) const { return FaceRangeValues[face]; }
    he::HH FaceHalfedge(uint32_t face) const { return {FaceRange(face).x}; }
    // Fan offset and count.
    uvec2 Incoming(he::VH v) const { return VertexCornerValues[*v]; }

    // Wire corners have no face.
    he::FH FaceOf(he::HH hh) const { return {HalfedgeFaceValues[*hh]}; }

    he::HH Next(he::HH hh) const {
        const auto face = FaceOf(hh);
        if (!face) return {};
        const auto range = FaceRange(*face);
        return he::HH(*hh + 1 < range.y ? *hh + 1 : range.x);
    }

    he::HH Previous(he::HH hh) const {
        const auto face = FaceOf(hh);
        if (!face) return Opposite(hh);
        const auto range = FaceRange(*face);
        return he::HH(*hh == range.x ? range.y - 1u : *hh - 1u);
    }
};

struct Mesh {
    using VH = he::VH;
    using HH = he::HH;
    using EH = he::EH;
    using FH = he::FH;

    Mesh() = default;
    Mesh(const MeshStore &store, uint32_t store_id);

    uint32_t VertexCount() const { return C.VertexCount; }
    VH VertexAt(uint32_t ordinal) const;
    uint32_t VertexOrdinal(VH vertex) const;
    uint32_t EdgeCount() const { return C.EdgeCount; }
    EH EdgeAt(uint32_t ordinal) const;
    FH FaceAt(uint32_t ordinal) const;
    uint32_t FaceOrdinal(FH f) const;
    uint32_t FaceCount() const { return C.FaceCount; }
    uint32_t HalfEdgeCount() const { return C.HalfedgeCount; }
    // Require two halfedges per edge and an opposite for each face corner.
    bool HasClosedSurface() const { return FaceCount() && uint64_t(HalfEdgeCount()) == 2ull * EdgeCount() && !C.UnpairedCornerCount; }

    const MeshStore &GetStore() const { return *Store; }
    uint32_t GetStoreId() const { return StoreId; }
    const MeshConnectivity &GetConnectivity() const { return C; }
    ElementView<uvec3> DerivedTriangles() const;
    TriangleVertexView TriangleVertices() const;
    std::span<const Vertex> VertexValues() const; // By handle
    std::span<const uint32_t> CornerVertices() const; // Vertex handle by halfedge handle
    uint32_t TriangleIndexCount() const;

    he::HandleRange<VH> vertices() const { return {C.VertexLive}; }
    he::HandleRange<EH> edges() const { return {C.EdgeLive}; }
    he::HandleRange<FH> faces() const { return {C.FaceLive}; }
    uint32_t ElementCount(Element element) const {
        return element == Element::Vertex ? VertexCount() : element == Element::Edge ? EdgeCount() :
            element == Element::Face                                                 ? FaceCount() :
                                                                                       0u;
    }

private:
    const MeshStore *Store{};
    uint32_t StoreId{InvalidStoreId};
    MeshConnectivity C{};
};

bool HasMesh(const state::Registry &, state::Entity);
// Include graph outputs and instanced records.
bool DrawsMesh(const state::Registry &, state::Entity);
// Resolve graph outputs, owned records and bone or joint vertex records.
std::optional<uint32_t> DrawnStoreId(const state::Registry &, state::Entity);
// The displayed record may be the control cage. Use ReadPolygons for a transient
// polygon operation or TryGetPolygons for an already registered polygon reader.
Mesh GetMesh(const state::Registry &, state::Entity);
std::optional<Mesh> TryGetPolygons(const state::Registry &, state::Entity);
std::optional<Mesh> TryGetMesh(const state::Registry &, state::Entity);
