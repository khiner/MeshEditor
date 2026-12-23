#include "MeshStore.h"
#include "gpu/InstanceJob.h"
#include "gpu/PointEdit.h"
#include "mesh/MeshClone.h"
#include "mesh/PageFootprint.h"
#include "mesh/ScratchPasses.h"
#include <format>

#include "Profile.h"
#include "project/store/History.h"
#include "project/store/Pages.h"
#include "project/store/Records.h"

#include <map>

namespace {
constexpr uint32_t UniformFaceMode{uint32_t(CornerClassMode::UniformFace)};

constexpr auto NoAllocation = [](auto &) -> Range * { return nullptr; };

using Domain = MeshStore::ElementDomain;

// Read a Target handle or InvalidOffset at byte Offset and the length of a consecutive run at byte RunCount.
// Payload offsets are record-relative and fields without either target locate the primitive material table.
struct RenderField {
    uint32_t Offset;
    std::optional<RenderSet> Target{};
    uint32_t RunCount{InvalidOffset};
    std::optional<RenderPayload> Payload{};
};
constexpr std::array MeshletFields{
    RenderField{.Offset = offsetof(MeshletRecord, TriangleOffset), .RunCount = offsetof(MeshletRecord, TriangleCount), .Payload = RenderPayload::TriangleIds},
    RenderField{.Offset = offsetof(MeshletRecord, VertexOffset), .RunCount = offsetof(MeshletRecord, VertexCount), .Payload = RenderPayload::VertexCorners},
    RenderField{.Offset = offsetof(MeshletRecord, LocalTriangleOffset), .RunCount = offsetof(MeshletRecord, TriangleCount), .Payload = RenderPayload::LocalTriangles},
    RenderField{offsetof(MeshletRecord, Primitive), RenderSet::Primitives},
    RenderField{offsetof(MeshletRecord, GroupIndex), RenderSet::Groups},
    RenderField{offsetof(MeshletRecord, RefinedGroup), RenderSet::Groups},
};
constexpr std::array GroupLinkFields{
    RenderField{.Offset = offsetof(ClusterGroupLinks, MemberOffset), .RunCount = offsetof(ClusterGroupLinks, MemberCount), .Payload = RenderPayload::GroupClusters},
    RenderField{.Offset = offsetof(ClusterGroupLinks, ProxyOffset), .RunCount = offsetof(ClusterGroupLinks, ProxyCount), .Payload = RenderPayload::GroupClusters},
};
constexpr std::array PrimitiveFields{RenderField{offsetof(PrimitiveRecord, PrimitiveMaterialOffset)}};
constexpr std::array PrimitiveHandle{RenderField{0u, RenderSet::Primitives}};

// Mirrors share allocations with earlier masters.
// Store record-relative References handles or InvalidOffset and use half-open handle ranges for spans.
struct ArenaInfo {
    uint32_t Bits{};
    const char *Name{};
    bool Mirror{false};
    Domain Elements{Domain::None};
    bool BlockIndexed{false};
    Domain Layer{Domain::None}; // Record ranges indexed by this domain
    std::optional<AttributeType> Named{}; // Attribute table range type
    Domain References{Domain::None};
    bool ReferenceSpan{false};
    std::optional<RenderSet> Render{}; // Key by render collection or its blocks for BlockIndexed
    std::span<const RenderField> Fields{};
    bool RenderRange{false}; // Copy only with render records
    bool Tracked() const { return Name != nullptr; }
};

struct LayerInfo {
    Domain Elements;
    uint32_t Bits;
    const char *Name;
    bool Render{false};
};
// Visit (layer, info, entries, range) with zero entries for absent layers and borrowed ranges.
void ForEachLayer(auto &b, auto &&f) {
    using R = MeshStore::Record;
    using enum MeshStore::ChangeBits;
    f(b.FacePrimitives, LayerInfo{Domain::Face, AttributesChanged, "FacePrimitive"}, [](const R &r) { return uint32_t(r.FacePrimitivesReady); }, [](auto &r) { return &r.FacePrimitives; });
    f(b.VertexPrimitives, LayerInfo{Domain::Vertex, AttributesChanged, "VertexPrimitive"}, [](const R &r) { return uint32_t(r.VertexPrimitivesReady); }, [](auto &r) { return &r.VertexPrimitives; });
    f(b.Skin, LayerInfo{Domain::Vertex, AttributesChanged, "Skin"}, [](const R &r) { return r.StoredSkinGroups(); }, [](auto &r) { return &r.Skin; });
    f(b.CustomNormals, LayerInfo{Domain::Halfedge, AttributesChanged, "CustomNormal"}, [](const R &r) { return uint32_t((r.CornerAttributes & MeshAttributeBit_Normal) != 0u); }, [](auto &r) { return &r.CustomNormals; });
    f(b.CornerTangents, LayerInfo{Domain::Halfedge, AttributesChanged, "CornerTangent"}, [](const R &r) { return uint32_t((r.CornerAttributes & MeshAttributeBit_Tangent) != 0u); }, [](auto &r) { return &r.CornerTangents; });
    f(b.CornerColors, LayerInfo{Domain::Halfedge, AttributesChanged, "CornerColor"}, [](const R &r) { return uint32_t((r.CornerAttributes & MeshAttributeBit_Color0) != 0u); }, [](auto &r) { return &r.CornerColors; });
    f(b.VertexColors, LayerInfo{Domain::Vertex, AttributesChanged, "VertexColor"}, [](const R &r) { return uint32_t((r.VertexAttributes & MeshAttributeBit_Color0) != 0u); }, [](auto &r) { return &r.VertexColors; });
    constexpr std::array UvNames{"CornerUv0", "CornerUv1", "CornerUv2", "CornerUv3"};
    for (uint32_t i = 0; i < 4; ++i) {
        f(b.CornerUvs[i], LayerInfo{Domain::Halfedge, AttributesChanged, UvNames[i]}, [i](const R &r) { return uint32_t((r.CornerAttributes & (MeshAttributeBit_TexCoord0 << i)) != 0u); }, [i](auto &r) { return &r.CornerUvs[i]; });
    }
    f(b.Morph, LayerInfo{Domain::Vertex, DeformChanged, "Morph"}, [](const R &r) { return r.StoredTargets(); }, [](auto &r) { return &r.Morph; });
    f(b.CornerSectors, LayerInfo{Domain::Halfedge, 0u, "CornerSector"}, [](const R &r) { return uint32_t(r.CornerSectors.Count != 0u); }, [](auto &r) { return &r.CornerSectors; });
    f(b.NormalSectors, LayerInfo{Domain::Halfedge, 0u, "NormalSector"}, [](const R &r) { return uint32_t(r.NormalSectors.Count != 0u); }, [](auto &r) { return &r.NormalSectors; });
    constexpr std::array OwnerNames{"ElementMeshlets0", "ElementMeshlets1", "ElementMeshlets2"};
    for (uint32_t i = 0u; i < 3u; ++i) {
        f(b.Render.ElementMeshlets[i], LayerInfo{MeshStore::RenderDomain(i), 0u, OwnerNames[i], true}, [i](const R &r) { return uint32_t(r.ElementMeshlets[i].Count != 0u); }, [i](auto &r) { return &r.ElementMeshlets[i]; });
    }
}

// Visit tracked arenas in history order before derived arenas and mirrors after their masters.
// Pass the borrowed allocation or null.
void ForEachArena(auto &b, auto &&f) {
    using enum MeshStore::ChangeBits;
    f(b.Vertices, ArenaInfo{GeometryChanged, "Vertices", false, Domain::Vertex}, [](auto &e) { return &e.Vertices; });
    f(b.FaceTriangles, ArenaInfo{.Bits = TopologyChanged, .Name = "FaceTriangleStart", .Elements = Domain::Face, .References = Domain::Triangle}, [](auto &e) { return &e.FaceData; });
    ForEachLayer(b, [&](auto &layer, const LayerInfo &info, auto &&, auto &&range) {
        f(layer.Values, ArenaInfo{.Bits = info.Bits, .Name = info.Name, .Layer = info.Elements, .RenderRange = info.Render}, range);
    });
    f(b.PrimitiveMaterials, ArenaInfo{AttributesChanged, "PrimitiveMaterial"}, [](auto &e) { return &e.PrimitiveMaterials; });
    f(b.VertexSelection, ArenaInfo{SelectionChanged, "VertexSelection", true, Domain::Vertex, true}, NoAllocation);
    f(b.EdgeSelection, ArenaInfo{SelectionChanged, "EdgeSelection", true, Domain::Edge, true}, NoAllocation);
    f(b.FaceSelection, ArenaInfo{SelectionChanged, "FaceSelection", true, Domain::Face, true}, NoAllocation);
    f(b.VertexHidden, ArenaInfo{SelectionChanged, "VertexHidden", true, Domain::Vertex, true}, NoAllocation);
    f(b.EdgeHidden, ArenaInfo{SelectionChanged, "EdgeHidden", true, Domain::Edge, true}, NoAllocation);
    f(b.FaceHidden, ArenaInfo{SelectionChanged, "FaceHidden", true, Domain::Face, true}, NoAllocation);
    f(b.SelectionSummary, ArenaInfo{SelectionChanged, "SelectionSummary"}, [](auto &e) { return &e.SelectionSummary; });
    f(b.Triangles, ArenaInfo{.Bits = TopologyChanged, .Name = "Triangle", .Elements = Domain::Triangle, .References = Domain::Halfedge}, [](auto &e) { return &e.TriangleData; });
    f(b.FaceCorners, ArenaInfo{.Bits = TopologyChanged, .Name = "FaceCorner", .Elements = Domain::Halfedge, .References = Domain::Vertex}, [](auto &e) { return &e.FaceCorners; });
    f(b.EdgeHalfedges, ArenaInfo{.Bits = TopologyChanged, .Name = "EdgeHalfedge", .Elements = Domain::Edge, .References = Domain::Halfedge}, [](auto &e) { return &e.EdgeData; });
    f(b.OutgoingHalfedges, ArenaInfo{.Bits = TopologyChanged, .Name = "OutgoingHalfedge", .Mirror = true, .Elements = Domain::Vertex, .References = Domain::Halfedge}, [](auto &e) { return &e.Vertices; });
    f(b.VertexCorners, ArenaInfo{TopologyChanged, "VertexCorner", true, Domain::Vertex}, [](auto &e) { return &e.Vertices; });
    f(b.OppositeHalfedges, ArenaInfo{.Bits = TopologyChanged, .Name = "OppositeHalfedge", .Mirror = true, .Elements = Domain::Halfedge, .References = Domain::Halfedge}, [](auto &e) { return &e.FaceCorners; });
    f(b.HalfedgeEdges, ArenaInfo{.Bits = TopologyChanged, .Name = "HalfedgeEdge", .Mirror = true, .Elements = Domain::Halfedge, .References = Domain::Edge}, [](auto &e) { return &e.FaceCorners; });
    f(b.HalfedgeFaces, ArenaInfo{.Bits = TopologyChanged, .Name = "HalfedgeFace", .Mirror = true, .Elements = Domain::Halfedge, .References = Domain::Face}, [](auto &e) { return &e.FaceCorners; });
    f(b.FaceRanges, ArenaInfo{.Bits = TopologyChanged, .Name = "FaceRange", .Mirror = true, .Elements = Domain::Face, .References = Domain::Halfedge, .ReferenceSpan = true}, [](auto &e) { return &e.FaceData; });
    f(b.EdgeSharpness, ArenaInfo{ShadingChanged, "EdgeSharpness", true, Domain::Edge}, [](auto &e) { return &e.EdgeData; });
    f(b.PointData, ArenaInfo{TopologyChanged, "PointData"}, [](auto &e) { return &e.PointData; });
    f(b.TetPositions, ArenaInfo{0, "TetPosition"}, NoAllocation);
    f(b.TetEdgeIndices, ArenaInfo{0, "TetEdgeIndex"}, NoAllocation);
    f(b.FaceSharpness, ArenaInfo{ShadingChanged, "FaceSharpness", true, Domain::Face}, [](auto &e) { return &e.FaceData; });
    f(b.SoundVertices, ArenaInfo{}, NoAllocation);
    f(b.VertexAggregates, ArenaInfo{0, nullptr, true, Domain::Vertex, true}, NoAllocation);
    f(b.EdgeAggregates, ArenaInfo{0, nullptr, true, Domain::Edge, true}, NoAllocation);
    f(b.FaceAggregates, ArenaInfo{0, nullptr, true, Domain::Face, true}, NoAllocation);
    f(b.BaseVertexNormals, ArenaInfo{0, "BaseVertexNormal", true, Domain::Vertex}, [](auto &e) { return &e.Vertices; });
    f(b.BaseFaceNormals, ArenaInfo{0, "BaseFaceNormal", true, Domain::Face}, [](auto &e) { return &e.FaceData; });
    constexpr std::array ValueNames{"AttributeFloats", "AttributeVec2s", "AttributeVec3s", "AttributeVec4s", "AttributeInts", "AttributeBools"};
    for (uint32_t i = 0u; i < AttributeTypes.size(); ++i) {
        WithAttributeValues(b.Named, AttributeTypes[i], [&](auto &values) {
            f(values, ArenaInfo{.Bits = AttributesChanged, .Name = ValueNames[i], .Named = AttributeTypes[i]}, NoAllocation);
        });
    }
    // Size mirror bytes by render collection blocks.
    auto &render = b.Render;
    f(render.ExtrasFaces, ArenaInfo{0, "ExtrasFaces"}, NoAllocation);
    f(render.ExtrasEdges, ArenaInfo{0, "ExtrasEdges"}, NoAllocation);
    f(render.Meshlets, ArenaInfo{.Name = "Meshlets", .Render = RenderSet::Meshlets, .Fields = MeshletFields}, NoAllocation);
    f(render.PositionDirty, ArenaInfo{.Name = "PositionDirty", .Mirror = true, .BlockIndexed = true, .Render = RenderSet::Meshlets}, NoAllocation);
    f(render.MeshletTriangleIds, ArenaInfo{.Name = "MeshletTriangleIds", .RenderRange = true}, [](auto &e) { return &e.MeshletTriangles.Values; });
    f(render.MeshletVertexCorners, ArenaInfo{.Name = "MeshletVertexCorners", .RenderRange = true}, [](auto &e) { return &e.MeshletVertices.Values; });
    f(render.MeshletLocalTriangles, ArenaInfo{.Name = "MeshletLocalTriangles", .RenderRange = true}, [](auto &e) { return &e.MeshletLocalTriangles.Values; });
    f(render.ClusterGroups, ArenaInfo{.Name = "ClusterGroups", .Render = RenderSet::Groups}, NoAllocation);
    f(render.GroupLinks, ArenaInfo{.Name = "GroupLinks", .Mirror = true, .Render = RenderSet::Groups, .Fields = GroupLinkFields}, NoAllocation);
    f(render.DirtyGroups, ArenaInfo{.Name = "DirtyGroups", .Mirror = true, .BlockIndexed = true, .Render = RenderSet::Groups}, NoAllocation);
    f(render.GroupClusterIds, ArenaInfo{.Name = "GroupClusterIds", .RenderRange = true}, [](auto &e) { return &e.GroupClusters.Values; });
    f(render.LodNodes, ArenaInfo{.Name = "LodNodes", .RenderRange = true}, [](auto &e) { return &e.LodNodes; });
    f(render.Primitives, ArenaInfo{.Name = "Primitives", .Render = RenderSet::Primitives, .Fields = PrimitiveFields}, NoAllocation);
    f(render.PrimitiveRoutes, ArenaInfo{.Name = "PrimitiveRoutes", .Fields = PrimitiveHandle, .RenderRange = true}, [](auto &e) { return &e.PrimitiveRoutes; });
    // Rebuild GPU runtime slots on restore and exclude them from history.
    f(render.MeshRecords, ArenaInfo{}, NoAllocation);
}

template<typename Arena> using ArenaValue = decltype(std::declval<const Arena &>().Get(Range{}))::value_type;

constexpr bool SelectableDomain(Domain domain) { return domain == Domain::Vertex || domain == Domain::Edge || domain == Domain::Face; }

template<typename Block> Block FilledBlock(AttributeValue value) {
    Block block;
    if constexpr (std::same_as<Block, SelectionBlock>) {
        block.fill(value[0] ? ~0u : 0u);
    } else {
        typename Block::value_type element;
        std::memcpy(&element, value.data(), sizeof(element));
        block.fill(element);
    }
    return block;
}

void CaptureCopy(CloneCopies &copies, mtl::Buffer &buffer, uint64_t stride, uint64_t from, uint64_t to, uint64_t count = 1u) {
    buffer.CaptureWrite(to * stride, count * stride);
    copies.Copy(buffer, {.Source = from * stride, .Destination = to * stride, .Bytes = count * stride});
}
using BlockPairs = std::array<std::vector<uvec2>, 6>;
void PairBlocks(BlockPairs &pairs, const MeshArenas &buffers, const MeshStore::Record &dst, auto source) {
    for (const auto domain : MeshStore::ElementDomains) {
        auto &blocks = pairs[uint32_t(domain)];
        blocks.clear();
        WithDomain(buffers, domain, [&](const auto &arena) {
            const std::span<const uint32_t> from = source(arena, domain);
            const auto to = arena.Entries(DomainSet(dst, domain));
            const auto count = std::min(from.size(), to.size());
            blocks.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                if (from[i] != InvalidOffset && to[i] != InvalidOffset) blocks.emplace_back(from[i], to[i]);
            }
        });
    }
}

void ForEachPairRun(std::span<const uvec2> pairs, auto &&fn) {
    for (size_t first = 0u; first < pairs.size();) {
        auto end = first + 1u;
        while (end < pairs.size() && pairs[end].x == pairs[end - 1u].x + 1u && pairs[end].y == pairs[end - 1u].y + 1u) ++end;
        fn(pairs[first].x, pairs[first].y, uint32_t(end - first));
        first = end;
    }
}

// Addresses of the same elements in two records.
struct CopyRun {
    uint32_t From, To, Count;
};
// Visit parts of `count` handles that each stay within one block when they start at `first` and at zero.
void ForEachBlockPart(uint32_t first, uint32_t count, auto &&visit) {
    for (uint32_t h = 0u; h < count;) {
        const auto part = std::min({MeshElementBlockSize - h % MeshElementBlockSize, MeshElementBlockSize - (first + h) % MeshElementBlockSize, count - h});
        visit(h, part);
        h += part;
    }
}
// Map handles below `bound` in blocks `from` to handles from `first` on in blocks `to`, without absent source blocks.
std::vector<CopyRun> CopyRuns(std::span<const uint32_t> from, std::span<const uint32_t> to, uint32_t first, uint32_t bound) {
    std::vector<CopyRun> runs;
    ForEachBlockPart(first, bound, [&](uint32_t h, uint32_t count) {
        if (from[h / MeshElementBlockSize] == InvalidOffset) return;
        const CopyRun run{Resolve<MeshElementBlockSize>(from, ElementHandle{h}).Value(), Resolve<MeshElementBlockSize>(to, ElementHandle{first + h}).Value(), count};
        if (!runs.empty() && runs.back().From + runs.back().Count == run.From && runs.back().To + runs.back().Count == run.To) runs.back().Count += count;
        else runs.push_back(run);
    });
    return runs;
}

Domain SelectionDomain(Element element) {
    if (element == Element::Vertex) return Domain::Vertex;
    if (element == Element::Edge) return Domain::Edge;
    if (element == Element::Face) return Domain::Face;
    throw std::invalid_argument("Missing selection domain.");
}
auto &SelectionArena(auto &arenas, Domain domain) {
    if (domain == Domain::Vertex) return arenas.VertexSelection;
    if (domain == Domain::Edge) return arenas.EdgeSelection;
    if (domain == Domain::Face) return arenas.FaceSelection;
    throw std::invalid_argument("Missing selection domain.");
}

auto &HiddenArena(auto &arenas, Domain domain) {
    if (domain == Domain::Vertex) return arenas.VertexHidden;
    if (domain == Domain::Edge) return arenas.EdgeHidden;
    if (domain == Domain::Face) return arenas.FaceHidden;
    throw std::invalid_argument("Missing visibility domain.");
}

uint32_t SelectableIndex(Domain domain) {
    if (domain == Domain::Vertex) return 0u;
    if (domain == Domain::Edge) return 1u;
    if (domain == Domain::Face) return 2u;
    throw std::invalid_argument("Missing selection domain.");
}
auto &AggregateArena(auto &arenas, Domain domain) {
    if (domain == Domain::Vertex) return arenas.VertexAggregates;
    if (domain == Domain::Edge) return arenas.EdgeAggregates;
    if (domain == Domain::Face) return arenas.FaceAggregates;
    throw std::invalid_argument("Missing selection domain.");
}

void ClearVertexRoots(MeshArenas &a, ElementSetRef vertices) {
    a.Vertices.ForEachBlock(vertices, [&](uint32_t block, const auto &) {
        const Range range{block * MeshElementBlockSize, MeshElementBlockSize};
        a.VertexCorners.CaptureWrite(range);
        std::ranges::fill(a.VertexCorners.GetMutable(range), uvec2{InvalidOffset, 0u});
    });
}

void CopyRender(MeshStore::Record &to, const MeshStore::Record &from) {
    for (const auto set : RenderSets) RenderSetOf(to, set) = RenderSetOf(from, set);
    to.Meshlets = from.Meshlets;
    to.PrimitiveRoutes = from.PrimitiveRoutes;
    to.LodNodes = from.LodNodes;
    to.MeshletTriangles = from.MeshletTriangles;
    to.MeshletVertices = from.MeshletVertices;
    to.MeshletLocalTriangles = from.MeshletLocalTriangles;
    to.GroupClusters = from.GroupClusters;
    to.MeshletRevision = from.MeshletRevision;
    to.Level0Count = from.Level0Count;
    to.RenderTopologies = from.RenderTopologies;
    to.ElementMeshlets = from.ElementMeshlets;
    to.ElementMeshletBlockCounts = from.ElementMeshletBlockCounts;
}
void ResetRender(MeshStore::Record &r) { CopyRender(r, {}); }

bool HasRender(const MeshStore::Record &r) {
    return std::ranges::any_of(RenderSets, [&](RenderSet set) { return bool(RenderSetOf(r, set)); });
}

bool MaskAny(const BufferArena<uint32_t> &masks, const auto &arena, ElementSetRef set) {
    bool any = false;
    arena.ForEachBlock(set, [&](uint32_t b, const auto &block) { any |= b < masks.Buffer.Count<uint32_t>() && (masks.Get({b, 1u})[0] & block.Live[0]) != 0u; });
    return any;
}
} // namespace

RenderArenas::RenderArenas(mtl::BufferContext &ctx)
    : ExtrasFaces{ctx},
      ExtrasEdges{ctx},
      Meshlets{ctx},
      PositionDirty{ctx},
      MeshletTriangleIds{ctx},
      MeshletVertexCorners{ctx},
      MeshletLocalTriangles{ctx},
      ClusterGroups{ctx},
      GroupLinks{ctx},
      DirtyGroups{ctx},
      GroupClusterIds{ctx},
      LodNodes{ctx},
      Primitives{ctx},
      PrimitiveRoutes{ctx},
      MeshRecords{ctx},
      ElementMeshlets{{{ctx, InvalidOffset}, {ctx, InvalidOffset}, {ctx, InvalidOffset}}} {}

void RenderArenas::SyncMirrors() {
    PositionDirty.Mirror({0, Meshlets.Capacity() / RenderBlockSize});
    GroupLinks.Mirror({0, ClusterGroups.Capacity()});
    DirtyGroups.Mirror({0, ClusterGroups.Capacity() / RenderBlockSize});
}

bool MaskHas(const BufferArena<uint32_t> &masks, ElementAddress address) {
    const auto block = address.Value() / RenderBlockSize;
    return block < masks.Buffer.Count<uint32_t>() && (masks.Get({block, 1u})[0] >> address.Value() % RenderBlockSize & 1u);
}
void MaskSet(BufferArena<uint32_t> &masks, ElementAddress address) {
    if (!MaskHas(masks, address)) masks.GetMutable({address.Value() / RenderBlockSize, 1u})[0] |= 1u << address.Value() % RenderBlockSize;
}
void MaskClear(BufferArena<uint32_t> &masks, ElementAddress address) {
    if (MaskHas(masks, address)) masks.GetMutable({address.Value() / RenderBlockSize, 1u})[0] &= ~(1u << address.Value() % RenderBlockSize);
}
bool MeshStore::HasDirtyPositions(const Record &r) const { return MaskAny(Buffers.Render.PositionDirty, Buffers.Render.Meshlets, r.MeshletData); }
bool MeshStore::HasDirtyGroups(const Record &r) const { return MaskAny(Buffers.Render.DirtyGroups, Buffers.Render.ClusterGroups, r.GroupData); }

namespace {
// Return free handles for a run of meshlets: in the tree node of `near`, then in the last node, then in a gap of at least one node, then past the end.
// Filling smaller gaps would put distant meshlets under one node.
ElementHandle MeshletPlace(const auto &meshlets, ElementSetRef set, uint32_t count, uint32_t near) {
    constexpr auto NodeBlocks = TreeWidth / RenderBlockSize;
    const auto entries = meshlets.Entries(set);
    const auto end = uint32_t(entries.size()), last = (end - 1u) / NodeBlocks;
    for (const auto node : {near == InvalidOffset ? last : near / TreeWidth, last}) {
        if (const auto handle = meshlets.FindFreeRun(set, {node * NodeBlocks, NodeBlocks}, count); handle != InvalidOffset) return {handle};
    }
    const auto gap = std::ranges::search_n(entries, std::max(meshlets.BlockCount(count), NodeBlocks), InvalidOffset);
    return {uint32_t(gap.empty() ? end : gap.begin() - entries.begin()) * RenderBlockSize};
}
} // namespace

RenderRun RenderArenas::Insert(RenderSet which, ElementSetRef &set, uint32_t count, uint32_t near) {
    if (!count) return {};
    const auto run = WithRenderSet(*this, which, [&](auto &arena) {
        const bool placed = which == RenderSet::Meshlets && set;
        const auto first = placed ? MeshletPlace(arena, set, count, near) : ElementHandle{arena.Insert(set, count, nullptr).Handles.First};
        if (placed) arena.InsertAt(set, first, count);
        return RenderRun{first, arena.Address(set, first), count};
    });
    SyncMirrors();
    if (which == RenderSet::Meshlets || which == RenderSet::Groups) {
        for (uint32_t i = 0u; i < count; ++i) MaskClear(which == RenderSet::Meshlets ? PositionDirty : DirtyGroups, run.Address + i);
    }
    return run;
}

MeshletPayloadSlots RenderArenas::PayloadSlots() const {
    return {MeshletTriangleIds.Buffer.Slot, MeshletVertexCorners.Buffer.Slot, MeshletLocalTriangles.Buffer.Slot};
}

AttributeArenas::AttributeArenas(mtl::BufferContext &ctx)
    : Floats{ctx}, Vec2s{ctx}, Vec3s{ctx}, Vec4s{ctx}, Ints{ctx}, Bools{ctx} {}

MeshArenas::MeshArenas(mtl::BufferContext &ctx)
    : Vertices{ctx},
      FaceTriangles{ctx},
      FaceSharpness{ctx},
      FaceCorners{ctx},
      Triangles{ctx},
      OutgoingHalfedges{ctx},
      VertexCorners{ctx},
      VertexFans{ctx},
      OppositeHalfedges{ctx},
      HalfedgeEdges{ctx},
      HalfedgeFaces{ctx},
      FaceRanges{ctx},
      EdgeHalfedges{ctx},
      VertexSelection{ctx},
      EdgeSelection{ctx},
      FaceSelection{ctx},
      VertexHidden{ctx},
      EdgeHidden{ctx},
      FaceHidden{ctx},
      VertexAggregates{ctx}, EdgeAggregates{ctx}, FaceAggregates{ctx},
      SelectionTrees{ctx},
      Query{ctx},
      SelectionSummary{ctx},
      EdgeSharpness{ctx},
      CustomNormals{ctx},
      PointData{ctx},
      CornerTangents{ctx},
      CornerColors{ctx, vec4{1.f}},
      VertexColors{ctx, vec4{1.f}},
      CornerUvs{{{ctx}, {ctx}, {ctx}, {ctx}}},
      FacePrimitives{ctx},
      VertexPrimitives{ctx},
      PrimitiveMaterials{ctx},
      Skin{ctx},
      Morph{ctx},
      TetPositions{ctx},
      TetEdgeIndices{ctx},
      SoundVertices{ctx},
      CornerSectors{ctx, InvalidOffset},
      NormalSectors{ctx},
      BaseVertexNormals{ctx},
      BaseFaceNormals{ctx},
      Named{ctx},
      Render{ctx} {}

struct MeshStore::HistoryState {
    struct Extent {
        uint64_t End;
        uint32_t Id, Bits;
    };
    enum class StreamKind { Values,
                            Blocks,
                            Sets };
    struct DomainStream {
        mtl::Buffer *Buffer;
        Domain Elements;
        uint32_t Stride, Bits;
        StreamKind Kind;
    };
    struct AttributeStream {
        mtl::Buffer *Buffer;
        uint32_t Stride;
        AttributeType Type;
    };
    struct IndexedRecord {
        std::vector<std::pair<uint32_t, uint32_t>> Sets;
        std::vector<std::pair<mtl::Buffer *, uint64_t>> Extents;
    };
    store::Records Entries, Free, Attributes;
    // Index non-domain allocations by their disjoint starting byte offsets.
    std::unordered_map<mtl::Buffer *, std::map<uint64_t, Extent>> Ranges;
    std::array<std::unordered_map<uint32_t, uint32_t>, uint32_t(Domain::Triangle) + 1u> Owners;
    std::vector<DomainStream> Streams;
    std::vector<AttributeStream> AttributeStreams;
    std::vector<IndexedRecord> Indexed;
    std::vector<uint32_t> Dirty;
    bool AllDirty{true};

    HistoryState(MeshStore &mesh, store::History &history) : Entries(mesh.Records), Free(mesh.FreeIds), Attributes(mesh.NamedAttributes) {
        Entries.CollectChanged = true;
        history.Track(Entries, "mesh.entries", 0);
        history.Track(Free, "mesh.free", 0);
        Attributes.CollectChanged = true;
        history.Track(Attributes, "mesh.attributes", 0);
    }

    void Unindex(uint32_t id) {
        if (id >= Indexed.size()) return;
        auto &indexed = Indexed[id];
        for (const auto [domain, set] : indexed.Sets) {
            if (const auto it = Owners[domain].find(set); it != Owners[domain].end() && it->second == id) Owners[domain].erase(it);
        }
        for (const auto [buffer, begin] : indexed.Extents) {
            auto &ranges = Ranges[buffer];
            if (const auto it = ranges.find(begin); it != ranges.end() && it->second.Id == id) ranges.erase(it);
        }
        indexed = {};
    }
    void IndexRecord(MeshStore &mesh, uint32_t id) {
        Unindex(id);
        if (id >= mesh.Records.size() || !mesh.Records[id].Alive) return;
        if (Indexed.size() <= id) Indexed.resize(id + 1u);
        auto &indexed = Indexed[id];
        ForEachArena(mesh.Buffers, [&](auto &arena, const ArenaInfo &info, auto &&ranges) {
            if (!info.Tracked() || info.Mirror || info.RenderRange) return;
            constexpr auto Stride = sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>);
            if (const auto *allocation = ranges(mesh.Records[id])) {
                if constexpr (std::same_as<std::remove_cvref_t<decltype(*allocation)>, ElementSetRef>) {
                    if (!*allocation) return;
                    Owners[uint32_t(info.Elements)][allocation->Index] = id;
                    indexed.Sets.emplace_back(uint32_t(info.Elements), allocation->Index);
                } else if (const auto range = *allocation; range.Count) {
                    const auto begin = uint64_t(range.Offset) * Stride;
                    Ranges[&arena.Buffer][begin] = {uint64_t(range.Offset + range.Count) * Stride, id, info.Bits};
                    indexed.Extents.emplace_back(&arena.Buffer, begin);
                }
            }
        });
    }
    void Index(MeshStore &mesh) {
        if (AllDirty) {
            for (auto &[buffer, ranges] : Ranges) ranges.clear();
            for (auto &owners : Owners) owners.clear();
            Indexed.clear();
            for (uint32_t id = 0; id < mesh.Records.size(); ++id) IndexRecord(mesh, id);
        } else {
            SortUnique(Dirty);
            for (const auto id : Dirty) IndexRecord(mesh, id);
        }
        Dirty.clear();
        AllDirty = false;
    }
};

MeshStore::MeshStore(mtl::BufferContext &ctx)
    : Buffers{ctx},
      SlotTable{
          .Vertices = Buffers.Vertices.Buffer.Slot,
          .FaceTriangleStart = Buffers.FaceTriangles.Buffer.Slot,
          .FaceSharpness = Buffers.FaceSharpness.Buffer.Slot,
          .EdgeSharpness = Buffers.EdgeSharpness.Buffer.Slot,
          .PrimitiveMaterial = Buffers.PrimitiveMaterials.Buffer.Slot,
          .TetPosition = Buffers.TetPositions.Buffer.Slot,
          .TetEdgeIndex = Buffers.TetEdgeIndices.Buffer.Slot,
          .SoundVertex = Buffers.SoundVertices.Buffer.Slot,
          .BaseVertexNormal = Buffers.BaseVertexNormals.Buffer.Slot,
          .BaseFaceNormal = Buffers.BaseFaceNormals.Buffer.Slot,
      },
      BlockLists{ctx} {}
MeshStore::~MeshStore() {
    for (auto &kept : Kept) Release(kept.Pinned);
}

MeshStore::HistoryScope::HistoryScope(MeshStore &meshes, store::History &history) : Meshes{meshes}, Previous{std::exchange(meshes.Hist, &history)} {}
MeshStore::HistoryScope::~HistoryScope() { Meshes.Hist = Previous; }

void MeshStore::Track(store::History &history) {
    const auto first = history.Tracks.size();
    Buffers.VertexFans.Track(history, "mesh.vertexFans");
    Buffers.VertexFans.Items.Buffer.History()->Trie.CollectChanged = false;
    ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&) {
        if (!info.Tracked()) return;
        // Track only mirror bytes because mirrors share their master's allocator.
        if (info.Mirror) arena.Buffer.Track(history, std::string{"mesh."} + info.Name, mtl::HistoryPageBytes);
        else arena.Track(history, std::string{"mesh."} + info.Name, mtl::HistoryPageBytes);
        arena.Buffer.History()->Trie.CollectChanged = false;
        if constexpr (requires { arena.Blocks; }) {
            arena.Blocks.Buffer.History()->Trie.CollectChanged = false;
            arena.Sets.Buffer.History()->Trie.CollectChanged = false;
            arena.Table.Buffer.History()->Trie.CollectChanged = false;
        }
    });
    Tracked = std::make_unique<HistoryState>(*this, history);
    ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&) {
        if (!info.Tracked()) return;
        if (info.Named) Tracked->AttributeStreams.push_back({&arena.Buffer, uint32_t(sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>)), *info.Named});
        else if (info.Elements == Domain::None) Tracked->Ranges.try_emplace(&arena.Buffer);
        else Tracked->Streams.push_back({&arena.Buffer, info.Elements, sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>), info.Bits, info.BlockIndexed ? HistoryState::StreamKind::Blocks : HistoryState::StreamKind::Values});
        if constexpr (requires { arena.Blocks; }) {
            if (info.Render) return;
            Tracked->Streams.push_back({&arena.Blocks.Buffer, info.Elements, sizeof(MeshElementBlock), TopologyChanged, HistoryState::StreamKind::Blocks});
            Tracked->Streams.push_back({&arena.Sets.Buffer, info.Elements, sizeof(MeshElementSet), TopologyChanged, HistoryState::StreamKind::Sets});
        }
    });
    Hist = &history;
    for (auto i = first; i < history.Tracks.size(); ++i) {
        const auto &track = history.Tracks[i];
        TrackOwner owner{};
        if (track.K == store::History::Kind::Pages) owner.Pages = history.PageTracks[track.Index];
        else if (track.K == store::History::Kind::Records) owner.Records = history.RecordTracks[track.Index];
        else continue;
        OwnerOf.emplace(owner.Pages ? static_cast<const void *>(owner.Pages) : static_cast<const void *>(owner.Records), Owners.size());
        TrackIndices.push_back(i);
        Owners.push_back(owner);
    }
}

namespace {
void WithOwner(auto &owner, auto &&fn) {
    if (owner.Pages) fn(*owner.Pages);
    else fn(*owner.Records);
}
std::vector<std::byte> PinnedSlot(auto &owner, const store::Version &v, uint64_t slot) {
    const auto &trie = owner.Trie;
    if (!v.Root || slot >= trie.SlotsFor(v.S.Length)) return {};
    const store::Node *n = v.Root;
    for (auto level = trie.Levels; n->Kind == store::NodeKind::Interior; --level) n = n->Children[(slot / store::SlotSpan(level - 1)) % store::Fanout];
    if (n->Kind == store::NodeKind::Owned) {
        const auto bytes = owner.Encode(n->Value);
        return {bytes.begin(), bytes.end()};
    }
    if (n->Kind == store::NodeKind::Absent || !owner.Present(slot)) return {};
    const auto bytes = owner.Read(slot);
    return {bytes.begin(), bytes.end()};
}
template<typename T> std::optional<T> PageRecord(std::span<const std::byte> page, uint32_t index) {
    std::optional<T> record;
    const bool decodes = store::ForEachRecord(page, [&](uint32_t slot, std::span<const std::byte> value) {
        if (slot != index) return true;
        auto in = StoredInput(value);
        return zpp::bits::success(in(record.emplace())) && in.position() == value.size();
    });
    return decodes ? record : std::nullopt;
}
} // namespace

void MeshStore::Release(Version &version) {
    for (size_t k = 0; k < version.Tracks.size(); ++k) WithOwner(Owners[k], [&](auto &track) { track.Trie.Release(version.Tracks[k]); });
    version.Tracks.clear();
}

store::Hash128 MeshStore::StateHash() {
    std::vector<store::Stamp> stamps;
    stamps.reserve(Owners.size());
    for (auto &owner : Owners) {
        WithOwner(owner, [&](auto &track) {
            track.Settle();
            stamps.push_back(track.Trie.CurrentStamp(track.Length()));
        });
    }
    return store::StateHash(stamps);
}

MeshStore::Version MeshStore::Pin() {
    ++Step;
    Version version;
    version.Tracks.reserve(Owners.size());
    for (auto &owner : Owners) {
        WithOwner(owner, [&](auto &track) {
            track.Settle();
            version.Tracks.push_back(track.Trie.Pin(track.Length()));
        });
    }
    return version;
}

void MeshStore::Restore(const Version &version) {
    const profile::CpuScope scope{"MeshStoreRestore"};
    for (auto &owner : Owners) WithOwner(owner, [](auto &track) { track.Trie.ExternalWritesForbidden = true; });
    for (size_t k = 0; k < Owners.size(); ++k) WithOwner(Owners[k], [&](auto &track) { (void)track.Restore(version.Tracks[k]); });
    for (auto &owner : Owners) WithOwner(owner, [](auto &track) { track.Trie.ExternalWritesForbidden = false; });
    FinishRestore();
}

MeshStore::KeptState *MeshStore::UseKept(store::Hash128 state) {
    const auto found = std::ranges::find(Kept, state, &KeptState::State);
    if (found == Kept.end()) return nullptr;
    std::rotate(found, found + 1, Kept.end());
    return &Kept.back();
}

store::Hash128 MeshStore::KeepState() {
    ++Step;
    const auto state = StateHash();
    if (UseKept(state)) return state;
    Kept.emplace_back(state, Pin(), false);
    TrimKept();
    return state;
}

void MeshStore::TrimKept() {
    for (auto kept = Kept.begin(); Kept.size() > MaxKeptStates && kept != Kept.end();) {
        if (!kept->Recorded) {
            ++kept;
            continue;
        }
        Release(kept->Pinned);
        kept = Kept.erase(kept);
    }
}

bool MeshStore::RestoreKeptState(store::Hash128 state) {
    const auto *kept = UseKept(state);
    if (kept) Restore(kept->Pinned);
    return kept;
}

bool MeshStore::RecordKeptStates(std::span<const store::Hash128> states) {
    ++Step;
    const auto listed = [&](store::Hash128 state) { return std::ranges::binary_search(states, std::pair{state.A, state.B}, {}, [](const store::Hash128 &s) { return std::pair{s.A, s.B}; }); };
    std::vector<store::History::KeptVersions> keeps;
    for (const auto &kept : Kept) {
        if (listed(kept.State)) keeps.push_back({kept.State, kept.Pinned.Tracks});
    }
    if (!Hist || !Hist->Keep(keeps, TrackIndices)) return false;
    for (auto kept = Kept.begin(); kept != Kept.end();) {
        if (kept->Recorded || listed(kept->State)) {
            kept->Recorded = true;
            ++kept;
            continue;
        }
        Release(kept->Pinned);
        kept = Kept.erase(kept);
    }
    TrimKept();
    return true;
}

namespace {
std::vector<uint64_t> DifferingSlots(auto &owner, const store::Version &v) {
    owner.Settle();
    const auto &trie = owner.Trie;
    const auto limit = trie.SlotsFor(v.S.Length), live_limit = trie.SlotsFor(owner.Length());
    std::vector<uint64_t> slots;
    const auto live_hash = [&](uint64_t slot) {
        return slot < live_limit && slot < trie.SlotHashes.size() && trie.SlotHashes[slot].State == store::LiveTrie::SlotState::Value ? trie.SlotHashes[slot].H : store::Hash128{};
    };
    const auto added = [&](uint64_t base, uint64_t end) {
        for (auto slot = std::max(base, limit); slot < std::min(end, live_limit); ++slot) {
            if (live_hash(slot) != store::Hash128{}) slots.push_back(slot);
        }
    };
    // A trie node shared at the same position implies identical leaves.
    const auto walk = [&](this auto &&self, const store::Node *n, const store::Node *present, uint32_t level, uint64_t base) -> void {
        const auto end = base + store::SlotSpan(level);
        if (base >= std::max(limit, live_limit)) return;
        if (n == present) return added(base, end);
        switch (n->Kind) {
            case store::NodeKind::Aliased: return added(base, end);
            case store::NodeKind::Owned:
                if (base < limit && (n->Default ? store::Hash128{} : n->Hash) != live_hash(base)) slots.push_back(base);
                return;
            case store::NodeKind::Absent:
                for (auto slot = base; slot < std::min(end, live_limit); ++slot) {
                    if (live_hash(slot) != store::Hash128{}) slots.push_back(slot);
                }
                return;
            case store::NodeKind::Interior: {
                const auto *present_children = present && present->Kind == store::NodeKind::Interior ? present->Children : nullptr;
                for (uint64_t digit = 0; digit < store::Fanout; ++digit) self(n->Children[digit], present_children ? present_children[digit] : nullptr, level - 1, base + digit * store::SlotSpan(level - 1));
                return;
            }
        }
        std::unreachable();
    };
    walk(v.Root, trie.Root, trie.Levels, 0);
    return slots;
}
void ForEachDifferingExtent(std::span<const uint64_t> slots, uint64_t page_bytes, uint64_t first, uint64_t end, auto &&fn) {
    for (auto it = std::ranges::lower_bound(slots, first / page_bytes); it != slots.end() && *it * page_bytes < end; ++it) {
        fn(std::max(first, *it * page_bytes), std::min(end, (*it + 1u) * page_bytes));
    }
}
} // namespace

// Pin the cached version or read history content logs.
struct MeshStore::StoredState {
    MeshStore &Meshes;
    std::optional<Version> Pinned{};
    std::vector<store::Hash128> Roots{};
    std::optional<store::StateReader> Reader{};
    std::map<std::pair<size_t, uint64_t>, std::vector<std::byte>> Slots{};
    std::vector<std::optional<std::vector<uint64_t>>> DifferingByTrack;
    bool Failed{};

    StoredState(MeshStore &meshes, store::Hash128 state) : Meshes(meshes), DifferingByTrack(meshes.Owners.size()) {
        if (const auto *kept = meshes.UseKept(state)) {
            Pinned = kept->Pinned;
            for (auto &track : Pinned->Tracks) ++track.Root->Refs;
            return;
        }
        if (!meshes.Hist) return;
        Roots = meshes.Hist->RootsOf(state, meshes.TrackIndices);
        if (!Roots.empty()) Reader.emplace(*meshes.Hist);
    }
    StoredState(const StoredState &) = delete;
    ~StoredState() {
        if (Pinned) Meshes.Release(*Pinned);
    }
    bool Held() const { return Pinned || (Reader && Reader->Open()); }

    size_t OwnerOf(const mtl::Buffer &buffer) const { return Meshes.OwnerOf.at(buffer.History()); }
    uint64_t PageBytes(size_t k) const { return Meshes.Owners[k].Pages->PageBytes; }
    // Return empty bytes for absent or default slots.
    const std::vector<std::byte> &Slot(size_t k, uint64_t slot) {
        const auto [it, inserted] = Slots.try_emplace({k, slot});
        if (!inserted) return it->second;
        if (Pinned) {
            WithOwner(Meshes.Owners[k], [&](auto &track) { it->second = PinnedSlot(track, Pinned->Tracks[k], slot); });
        } else if (auto bytes = Reader->Read(Meshes.TrackIndices[k], Roots[k], slot)) {
            it->second = std::move(*bytes);
        } else {
            Failed = true;
        }
        return it->second;
    }
    std::span<const uint64_t> Differing(size_t k) {
        auto &differing = DifferingByTrack[k];
        if (!differing) {
            if (Pinned) WithOwner(Meshes.Owners[k], [&](auto &track) { differing = DifferingSlots(track, Pinned->Tracks[k]); });
            else if (auto slots = Reader->DifferingSlots(Meshes.TrackIndices[k], Roots[k])) differing = std::move(*slots);
            else {
                Failed = true;
                differing.emplace();
            }
        }
        return *differing;
    }
    // Read missing pages as zeros.
    void Read(const mtl::Buffer &buffer, uint64_t offset, std::span<std::byte> out) {
        const auto k = OwnerOf(buffer);
        const auto page_bytes = PageBytes(k);
        for (uint64_t at = offset, end = offset + out.size(); at < end;) {
            const auto page = at / page_bytes, begin = at % page_bytes, take = std::min(page_bytes - begin, end - at);
            const auto &bytes = Slot(k, page);
            if (bytes.size() >= begin + take) std::memcpy(out.data() + (at - offset), bytes.data() + begin, take);
            else std::memset(out.data() + (at - offset), 0, take);
            at += take;
        }
    }
    template<typename T> T ReadAs(const mtl::Buffer &buffer, uint64_t index) {
        T value;
        Read(buffer, index * sizeof(T), std::as_writable_bytes(std::span{&value, 1u}));
        return value;
    }
    void Copy(const mtl::Buffer &buffer, uint64_t from, uint64_t to, uint64_t size) {
        if (size) Read(buffer, from, buffer.GetMutableRange(to, size));
    }

    // Index stored entries and differing live pages by record in ascending order.
    // Only clones and restores of indexed records may change the table while using this index.
    std::unordered_map<uint32_t, std::vector<uint32_t>> StoredAttributes, DifferingAttributes;
    bool AttributesIndexed{};
    void IndexAttributes() {
        if (std::exchange(AttributesIndexed, true)) return;
        const auto k = Meshes.OwnerOf.at(&Meshes.Tracked->Attributes);
        for (uint64_t page = 0u;; ++page) {
            const auto &bytes = Slot(k, page);
            if (bytes.empty()) break;
            for (uint32_t index = 0u; index < store::RecordsPerPage; ++index) {
                if (const auto entry = PageRecord<NamedAttribute>(bytes, index); entry && entry->Record != InvalidOffset) StoredAttributes[entry->Record].push_back(uint32_t(page * store::RecordsPerPage + index));
            }
        }
        for (const auto page : Differing(k)) {
            const auto end = std::min<uint64_t>((page + 1u) * store::RecordsPerPage, Meshes.NamedAttributes.size());
            for (auto attribute = page * store::RecordsPerPage; attribute < end; ++attribute) {
                if (const auto record = Meshes.NamedAttributes[attribute].Record; record != InvalidOffset) DifferingAttributes[record].push_back(uint32_t(attribute));
            }
        }
    }
    std::span<const uint32_t> StoredAttributesOf(uint32_t id) {
        IndexAttributes();
        const auto found = StoredAttributes.find(id);
        return found != StoredAttributes.end() ? std::span<const uint32_t>{found->second} : std::span<const uint32_t>{};
    }
    // Outside changed pages, live and stored entries coincide.
    std::vector<uint32_t> LiveAttributesOf(uint32_t id) {
        IndexAttributes();
        const auto differing = Differing(Meshes.OwnerOf.at(&Meshes.Tracked->Attributes));
        std::vector<uint32_t> live;
        for (const auto attribute : StoredAttributesOf(id)) {
            if (!std::ranges::binary_search(differing, uint64_t(attribute / store::RecordsPerPage))) live.push_back(attribute);
        }
        if (const auto found = DifferingAttributes.find(id); found != DifferingAttributes.end()) live.append_range(found->second);
        std::ranges::sort(live);
        return live;
    }
    NamedAttribute StoredAttribute(uint32_t attribute) {
        return *PageRecord<NamedAttribute>(Slot(Meshes.OwnerOf.at(&Meshes.Tracked->Attributes), attribute / store::RecordsPerPage), attribute % store::RecordsPerPage);
    }
};

MeshStore::StateReaders::StateReaders() = default;
MeshStore::StateReaders::StateReaders(StateReaders &&) noexcept = default;
MeshStore::StateReaders &MeshStore::StateReaders::operator=(StateReaders &&) noexcept = default;
MeshStore::StateReaders::~StateReaders() = default;

namespace {
// Discard readers with previous failures before reuse.
MeshStore::StoredState &ReaderOf(MeshStore &meshes, MeshStore::StateReaders &readers, store::Hash128 state) {
    auto &held = readers.Held[state];
    if (!held) held = std::make_unique<MeshStore::StoredState>(meshes, state);
    held->Failed = false;
    return *held;
}
// Clear block masks before reusing released render storage.
void ClearRenderMasks(MeshArenas &buffers, RenderSet set, std::span<const uint32_t> blocks) {
    ForEachArena(buffers, [&](auto &arena, const ArenaInfo &info, auto &&) {
        if constexpr (std::same_as<std::remove_cvref_t<decltype(arena)>, BufferArena<uint32_t>>) {
            if (info.Render != set || !info.BlockIndexed) return;
            const auto words = arena.Buffer.template GetSpan<uint32_t>();
            for (const auto block : blocks) {
                if (words[block]) arena.GetMutable({block, 1u})[0] = 0u;
            }
        }
    });
}
} // namespace

std::optional<uint32_t> MeshStore::CloneStored(store::Hash128 state, uint32_t source, StateReaders &readers) {
    const profile::CpuScope scope{"CloneStored"};
    auto &reader = ReaderOf(*this, readers, state);
    if (!reader.Held()) return std::nullopt;
    const auto entries_owner = OwnerOf.at(&Tracked->Entries);
    const auto stored = PageRecord<Record>(reader.Slot(entries_owner, source / store::RecordsPerPage), source % store::RecordsPerPage);
    if (reader.Failed || !stored || !stored->Alive) return std::nullopt;

    struct StoredSet {
        MeshElementSet Header{};
        std::vector<uint32_t> Entries;
    };
    std::array<StoredSet, 6> sets;
    for (const auto domain : ElementDomains) {
        WithDomain(Buffers, domain, [&](const auto &arena) {
            const auto set = DomainSet(*stored, domain);
            if (!set) return;
            auto &s = sets[uint32_t(domain)];
            s.Header = reader.ReadAs<MeshElementSet>(arena.Sets.Buffer, set.Index);
            s.Entries.resize(s.Header.BlockCount);
            reader.Read(arena.Table.Buffer, uint64_t(s.Header.First) * sizeof(uint32_t), std::as_writable_bytes(std::span{s.Entries}));
        });
    }
    Record record{*stored};
    ResetRender(record);
    record.SelectionSummary = {};
    const auto id = AcquireId(std::move(record));
    DerivedRecords[id].NormalRevision = ++NextNormalRevision;
    {
        auto &dst = Records[id];
        ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&ranges) {
            const auto *from = ranges(*stored);
            if (!from || info.Mirror || info.RenderRange || &arena.Buffer == &Buffers.SelectionSummary.Buffer) return;
            auto *to = ranges(dst); // NOLINT(misc-const-correctness)
            using Allocation = std::remove_cvref_t<decltype(*from)>;
            if constexpr (std::same_as<Allocation, ElementSetRef>) {
                if constexpr (requires { arena.Blocks; }) {
                    if (!*from) return;
                    const auto &s = sets[uint32_t(info.Elements)];
                    *to = arena.CloneMembership(s.Header, s.Entries, [&](uint32_t block) { return reader.ReadAs<MeshElementBlock>(arena.Blocks.Buffer, block); });
                }
            } else if constexpr (requires { { arena.Allocate(from->Count) } -> std::same_as<Allocation>; }) {
                *to = arena.Allocate(from->Count);
            }
        });
    }
    SyncMirrors();
    const auto &dst = Records[id];
    BlockPairs pairs;
    PairBlocks(pairs, Buffers, dst, [&](const auto &, Domain domain) { return std::span{sets[uint32_t(domain)].Entries}; });
    ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&ranges) {
        if (!info.Tracked()) return;
        using Allocation = std::remove_cvref_t<decltype(*ranges(*stored))>;
        constexpr auto Stride = sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>);
        if constexpr (std::same_as<Allocation, ElementSetRef>) {
            if (!stored->PointData.Count && &arena.Buffer == &Buffers.VertexCorners.Buffer) return;
            constexpr auto Bytes = uint64_t(MeshElementBlockSize) * Stride;
            ForEachPairRun(pairs[uint32_t(info.Elements)], [&](uint32_t from, uint32_t to, uint32_t count) { reader.Copy(arena.Buffer, from * Bytes, to * Bytes, count * Bytes); });
        } else if constexpr (std::same_as<Allocation, Range>) {
            if (info.RenderRange || &arena.Buffer == &Buffers.SelectionSummary.Buffer) return;
            const auto *from = ranges(*stored);
            if (const auto *to = ranges(dst); from && to->Count) reader.Copy(arena.Buffer, uint64_t(from->Offset) * Stride, uint64_t(to->Offset) * Stride, uint64_t(from->Count) * Stride);
        }
    });
    for (const auto domain : SelectionDomains) {
        ForEachPairRun(pairs[uint32_t(domain)], [&](uint32_t from, uint32_t to, uint32_t count) {
            reader.Copy(HiddenArena(Buffers, domain).Buffer, uint64_t(from) * sizeof(SelectionBlock), uint64_t(to) * sizeof(SelectionBlock), uint64_t(count) * sizeof(SelectionBlock));
        });
    }
    if (const auto &vertices = pairs[uint32_t(Domain::Vertex)]; !stored->PointData.Count && !vertices.empty()) {
        uint64_t fan_count = 0u;
        for (const auto [from, to] : vertices) {
            auto block = Buffers.VertexCorners.GetMutable({to * MeshElementBlockSize, MeshElementBlockSize});
            reader.Read(Buffers.VertexCorners.Buffer, uint64_t(from) * MeshElementBlockSize * sizeof(uvec2), std::as_writable_bytes(block));
            const auto &live = Buffers.Vertices.Blocks.Get({to, 1})[0].Live;
            for (uint32_t slot = 0u; slot < MeshElementBlockSize; ++slot) {
                if (!(live[slot / 32u] >> (slot % 32u) & 1u)) block[slot] = {InvalidOffset, 0u};
                fan_count += block[slot].y;
            }
        }
        if (fan_count >= InvalidOffset) throw std::length_error("Copied fan items exceed their address space.");
        const auto fans = Buffers.VertexFans.Items.Allocate(uint32_t(fan_count));
        uint32_t next = fans.Offset;
        ForEachPairRun(vertices, [&](uint32_t, uint32_t to, uint32_t count) {
            for (auto &root : Buffers.VertexCorners.GetMutable({to * MeshElementBlockSize, count * MeshElementBlockSize})) {
                if (!root.y) continue;
                reader.Copy(Buffers.VertexFans.Items.Buffer, uint64_t(root.x) * sizeof(uvec2), uint64_t(next) * sizeof(uvec2), uint64_t(root.y) * sizeof(uvec2));
                root.x = next;
                next += root.y;
            }
        });
    }
    for (const auto attribute : reader.StoredAttributesOf(source)) {
        const auto entry = reader.StoredAttribute(attribute);
        const auto values = WithAttributeValues(Buffers.Named, entry.Type, [&](auto &arena) {
            const auto range = arena.Allocate(entry.Values.Count);
            constexpr auto Stride = sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>);
            if (range.Count) reader.Copy(arena.Buffer, uint64_t(entry.Values.Offset) * Stride, uint64_t(range.Offset) * Stride, uint64_t(range.Count) * Stride);
            return range;
        });
        AcquireAttribute(entry.WithStorage(id, values));
    }
    if (reader.Failed) {
        Release(id);
        return std::nullopt;
    }
    return id;
}

std::optional<MeshStore::Change> MeshStore::RestoreRecord(store::Hash128 state, uint32_t id, StateReaders &readers, bool refreshed) {
    const profile::CpuScope scope{"RestoreRecord"};
    if (!Tracked || id >= Records.size() || !Records[id].Alive) return std::nullopt;
    auto &reader = ReaderOf(*this, readers, state);
    if (!reader.Held()) return std::nullopt;
    const auto copy_differing = [&](const mtl::Buffer &buffer, uint64_t first, uint64_t end) {
        const auto k = reader.OwnerOf(buffer);
        bool any = false;
        ForEachDifferingExtent(reader.Differing(k), reader.PageBytes(k), first, end, [&](uint64_t lo, uint64_t hi) {
            reader.Copy(buffer, lo, lo, hi - lo);
            any = true;
        });
        return any;
    };
    const auto stored = PageRecord<Record>(reader.Slot(OwnerOf.at(&Tracked->Entries), id / store::RecordsPerPage), id % store::RecordsPerPage);
    if (reader.Failed || !stored || !stored->Alive) return std::nullopt;
    auto &live = WriteRecord(id);
    Change change{id, EntryChanged};
    bool placed = false;
    const auto changed_block = [&](Domain domain, uint32_t block) {
        const auto index = domain == Domain::Halfedge ? 3u : SelectableDomain(domain) ? SelectableIndex(domain) :
                                                                                        InvalidOffset;
        if (index != InvalidOffset) change.Blocks[index].push_back(block);
    };
    const auto stored_differs = [&](const mtl::Buffer &buffer, uint64_t first, uint64_t end) {
        const auto k = reader.OwnerOf(buffer);
        const auto page = reader.PageBytes(k);
        const auto &bytes = reader.Slot(k, first / page);
        const auto at = first % page, size = end - first;
        const auto live = buffer.GetSpan<std::byte>({uint32_t(first), uint32_t(size)});
        if (bytes.size() < at + size) return std::ranges::any_of(live, [](std::byte b) { return b != std::byte{}; });
        return std::memcmp(bytes.data() + at, live.data(), size) != 0;
    };
    const auto changed_vertices = [&](uint64_t first, uint64_t end, uint32_t block, uint32_t local) {
        constexpr auto Stride = uint64_t(sizeof(Vertex));
        const auto &vertices = Buffers.Vertices.Buffer;
        auto lo = first, hi = end;
        while (lo < hi && !stored_differs(vertices, lo, lo + Stride)) lo += Stride;
        if (lo >= hi) return false;
        while (hi > lo && !stored_differs(vertices, hi - Stride, hi)) hi -= Stride;
        const auto base = uint64_t(block) * MeshElementBlockSize * Stride;
        change.VertexRanges.push_back({uint32_t(local * MeshElementBlockSize + (lo - base) / Stride), uint32_t((hi - lo) / Stride)});
        return true;
    };
    const auto for_each_stream = [&](Domain domain, std::optional<RenderSet> render, auto &&fn) {
        ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&) {
            if (!info.Tracked() || info.RenderRange || info.Named || &arena.Buffer == &Buffers.VertexCorners.Buffer) return;
            if (render ? info.Render != render : info.Elements != domain || info.Render) return;
            constexpr auto Stride = uint64_t(sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>));
            const uint64_t block_bytes = info.BlockIndexed ? Stride : Stride * (render ? RenderBlockSize : MeshElementBlockSize);
            fn(arena.Buffer, info.Bits, block_bytes);
        });
    };
    // Coalesce fan copies when source and destination runs both continue.
    const auto append_items = [](std::vector<uvec3> &runs, uint32_t from, uint32_t to, uint32_t count) {
        if (!runs.empty() && runs.back().x + runs.back().z == from && runs.back().y + runs.back().z == to) runs.back().z += count;
        else runs.push_back({from, to, count});
    };
    const auto copy_items = [&](std::span<const uvec3> runs) {
        for (const auto run : runs) reader.Copy(Buffers.VertexFans.Items.Buffer, uint64_t(run.x) * sizeof(uvec2), uint64_t(run.y) * sizeof(uvec2), uint64_t(run.z) * sizeof(uvec2));
    };
    const auto restore_set = [&](auto &arena, Domain domain, std::optional<RenderSet> render, ElementSetRef sp, ElementSetRef &sc) {
        const auto membership_of = [&](uint32_t block) { return reader.ReadAs<MeshElementBlock>(arena.Blocks.Buffer, block); };
        const auto clear_blocks = [&](std::span<const uint32_t> blocks) {
            if (domain == Domain::Vertex) {
                std::vector<uvec2> released;
                for (const auto b : blocks) {
                    const auto roots = Buffers.VertexCorners.GetMutable({b * MeshElementBlockSize, MeshElementBlockSize});
                    for (auto &root : roots) {
                        if (root.y) released.push_back(root);
                        root = {InvalidOffset, 0u};
                    }
                }
                Buffers.VertexFans.Release(released);
            }
            if (SelectableDomain(domain)) {
                EditSelectionBlocks(SelectionElements[SelectableIndex(domain)], blocks, [](uint32_t, auto &words) { words = {}; });
                EditHiddenBlocks(SelectionElements[SelectableIndex(domain)], blocks, [](uint32_t, auto &words) { words = {}; });
            }
            if (render) ClearRenderMasks(Buffers, *render, blocks);
        };
        if (!sp) {
            if (!sc) return;
            std::vector<uint32_t> blocks;
            arena.ForEachBlock(sc, [&](uint32_t b, const auto &) { blocks.push_back(b); });
            std::ranges::sort(blocks);
            for (const auto b : blocks) changed_block(domain, b);
            clear_blocks(blocks);
            arena.Release(sc);
            sc = {};
            change.Bits |= TopologyChanged;
            return;
        }
        const auto header = reader.ReadAs<MeshElementSet>(arena.Sets.Buffer, sp.Index);
        std::vector<uint32_t> stored_table(header.BlockCount);
        reader.Read(arena.Table.Buffer, uint64_t(header.First) * sizeof(uint32_t), std::as_writable_bytes(std::span{stored_table}));
        std::vector<uvec2> moved;
        std::vector<bool> receives(stored_table.size());
        const auto move = [&](uint32_t local, uint32_t to) {
            moved.push_back({stored_table[local], to});
            receives[local] = true;
        };
        if (!sc) {
            sc = arena.CloneMembership(header, stored_table, membership_of);
            placed = true;
            const auto entries = arena.Entries(sc);
            for (uint32_t local = 0u; local < stored_table.size(); ++local) {
                if (stored_table[local] != InvalidOffset) move(local, entries[local]);
            }
        } else {
            const std::vector<uint32_t> live_table{arena.Entries(sc).begin(), arena.Entries(sc).end()};
            std::vector<uint32_t> cleared, locals;
            for (uint32_t local = 0u; local < std::max(stored_table.size(), live_table.size()); ++local) {
                const auto bp = local < stored_table.size() ? stored_table[local] : InvalidOffset;
                const auto bc = local < live_table.size() ? live_table[local] : InvalidOffset;
                if (bp == InvalidOffset && bc != InvalidOffset) cleared.push_back(bc);
                else if (bp != InvalidOffset && bc == InvalidOffset) locals.push_back(local);
            }
            if (!cleared.empty()) {
                std::ranges::sort(cleared);
                clear_blocks(cleared);
                for (const auto b : arena.Clear(sc, cleared)) changed_block(domain, b);
                change.Bits |= TopologyChanged;
            }
            const auto added = arena.Place(sc, locals);
            placed = placed || !added.empty();
            for (uint32_t i = 0u; i < added.size(); ++i) move(locals[i], added[i]);
            const auto entries = arena.Entries(sc);
            for (uint32_t local = 0u; local < stored_table.size(); ++local) {
                const auto bp = stored_table[local], bc = entries[local];
                if (bp != InvalidOffset && bc != bp && !receives[local]) move(local, bc);
            }
        }
        // Copy metadata and each stream once per consecutive run of moved blocks.
        ForEachPairRun(moved, [&](uint32_t from, uint32_t to, uint32_t count) {
            for_each_stream(domain, render, [&](const mtl::Buffer &buffer, uint32_t bits, uint64_t block_bytes) {
                reader.Copy(buffer, from * block_bytes, to * block_bytes, count * block_bytes);
                change.Bits |= bits;
            });
            const auto blocks = arena.Blocks.GetMutable({to, count});
            reader.Read(arena.Blocks.Buffer, uint64_t(from) * sizeof(MeshElementBlock), std::as_writable_bytes(blocks));
            for (auto &block : blocks) block.Owner = sc.Index;
            arena.Reindex({to, count});
        });
        if (!moved.empty()) change.Bits |= TopologyChanged;
        for (const auto [_, to] : moved) changed_block(domain, to);
        if (domain == Domain::Vertex && !moved.empty()) {
            // Replace each moved block's live fans with one contiguous run of stored items in move order.
            std::vector<uvec2> released;
            std::vector<uvec3> item_runs;
            for (const auto [from, to] : moved) {
                released.clear();
                for (const auto root : Buffers.VertexCorners.Get({to * MeshElementBlockSize, MeshElementBlockSize})) {
                    if (root.y) released.push_back(root);
                }
                Buffers.VertexFans.Release(released);
                std::array<uvec2, MeshElementBlockSize> roots;
                reader.Read(Buffers.VertexCorners.Buffer, uint64_t(from) * MeshElementBlockSize * sizeof(uvec2), std::as_writable_bytes(std::span{roots}));
                uint32_t items_count = 0u;
                for (const auto root : roots) items_count += root.y;
                auto next = items_count ? Buffers.VertexFans.Items.Allocate(items_count).Offset : 0u;
                for (auto &root : roots) {
                    if (!root.y) continue;
                    append_items(item_runs, root.x, next, root.y);
                    root.x = std::exchange(next, next + root.y);
                }
                std::ranges::copy(roots, Buffers.VertexCorners.GetMutable({to * MeshElementBlockSize, MeshElementBlockSize}).begin());
                if (header.Count) change.VertexRanges.push_back({arena.Blocks.Get({to, 1u})[0].Local * MeshElementBlockSize, MeshElementBlockSize});
            }
            copy_items(item_runs);
        }
        const auto members = arena.Blocks.Buffer.template GetSpan<MeshElementBlock>();
        const auto kept_block = [&](uint32_t b) {
            return b < members.size() && members[b].Owner == sc.Index && members[b].Local < stored_table.size() && stored_table[members[b].Local] == b && !receives[members[b].Local];
        };
        // Compare retained blocks in ascending order over changed pages only.
        std::vector<uint32_t> kept;
        for (const auto b : arena.Entries(sc)) {
            if (b != InvalidOffset && kept_block(b)) kept.push_back(b);
        }
        std::ranges::sort(kept);
        // Call `fn(lo, hi)` for the bytes of block `b` on each changed page.
        const auto for_each_differing = [&](const mtl::Buffer &buffer, uint32_t b, uint64_t block_bytes, auto &&fn) {
            const auto k = reader.OwnerOf(buffer);
            ForEachDifferingExtent(reader.Differing(k), reader.PageBytes(k), b * block_bytes, (b + 1u) * block_bytes, fn);
        };
        for_each_stream(domain, render, [&](const mtl::Buffer &buffer, uint32_t bits, uint64_t block_bytes) {
            for (const auto b : kept) {
                for_each_differing(buffer, b, block_bytes, [&](uint64_t lo, uint64_t hi) {
                    if (&buffer == &Buffers.Vertices.Buffer ? !changed_vertices(lo, hi, b, members[b].Local) : !stored_differs(buffer, lo, hi)) return;
                    reader.Copy(buffer, lo, lo, hi - lo);
                    change.Bits |= bits;
                    changed_block(domain, b);
                });
            }
        });
        for (const auto b : kept) {
            bool differs = false;
            for_each_differing(arena.Blocks.Buffer, b, sizeof(MeshElementBlock), [&](uint64_t, uint64_t) { differs = true; });
            if (!differs) continue;
            auto block = membership_of(b);
            block.Owner = sc.Index;
            if (block.Local == members[b].Local && block.Count == members[b].Count && block.Live == members[b].Live) continue;
            arena.Blocks.GetMutable({b, 1u})[0] = block;
            arena.Reindex({b, 1u});
            change.Bits |= TopologyChanged;
            changed_block(domain, b);
        }
        auto live_header = arena.Set(sc);
        // Dense sets require consecutive live blocks in table order.
        const auto entries = arena.Table.Get({live_header.First, header.BlockCount});
        const auto flags = std::ranges::adjacent_find(entries, [](uint32_t a, uint32_t b) { return b != a + 1u; }) == entries.end() ? header.Flags : 0u;
        if (live_header.Count != header.Count || live_header.BlockCount != header.BlockCount || live_header.Flags != flags || (change.Bits & TopologyChanged)) {
            live_header.Count = header.Count;
            live_header.BlockCount = header.BlockCount;
            live_header.Flags = flags;
            ++live_header.Revision;
            arena.Sets.GetMutable({sc.Index, 1u})[0] = live_header;
            change.Bits |= TopologyChanged;
        }
        if (domain != Domain::Vertex) return;
        const auto corners = reader.OwnerOf(Buffers.VertexCorners.Buffer), items = reader.OwnerOf(Buffers.VertexFans.Items.Buffer);
        if (reader.Differing(corners).empty() && reader.Differing(items).empty()) return;
        // Restore unchanged fan items only on differing pages and replace rewritten fans in one run per block.
        std::vector<Range> unchanged;
        std::vector<uvec2> released;
        std::vector<uvec3> item_runs;
        arena.ForEachBlock(sc, [&](uint32_t b, const auto &) {
            if (!kept_block(b)) return;
            std::array<uvec2, MeshElementBlockSize> stored_roots;
            reader.Read(Buffers.VertexCorners.Buffer, uint64_t(b) * MeshElementBlockSize * sizeof(uvec2), std::as_writable_bytes(std::span{stored_roots}));
            const auto live_roots = Buffers.VertexCorners.Get({b * MeshElementBlockSize, MeshElementBlockSize});
            std::bitset<MeshElementBlockSize> rewritten;
            released.clear();
            uint32_t items_count = 0u;
            for (uint32_t i = 0u; i < MeshElementBlockSize; ++i) {
                const auto root = stored_roots[i];
                if (root == live_roots[i]) {
                    AppendRange(unchanged, {root.x, root.y});
                    continue;
                }
                if (live_roots[i].y) released.push_back(live_roots[i]);
                items_count += root.y;
                rewritten.set(i);
            }
            if (rewritten.none()) return;
            Buffers.VertexFans.Release(released);
            auto next = items_count ? Buffers.VertexFans.Items.Allocate(items_count).Offset : 0u;
            for (uint32_t i = 0u; i < MeshElementBlockSize; ++i) {
                auto &root = stored_roots[i];
                if (!rewritten[i] || !root.y) continue;
                append_items(item_runs, root.x, next, root.y);
                root.x = std::exchange(next, next + root.y);
            }
            std::ranges::copy(stored_roots, Buffers.VertexCorners.GetMutable({b * MeshElementBlockSize, MeshElementBlockSize}).begin());
            change.Bits |= TopologyChanged;
            changed_block(domain, b);
        });
        for (const auto range : unchanged) copy_differing(Buffers.VertexFans.Items.Buffer, uint64_t(range.Offset) * sizeof(uvec2), uint64_t(range.Offset + range.Count) * sizeof(uvec2));
        copy_items(item_runs);
    };
    const auto restore_domain = [&](Domain domain) { WithDomain(Buffers, domain, [&](auto &arena) { restore_set(arena, domain, std::nullopt, DomainSet(*stored, domain), DomainSet(live, domain)); }); };
    for (const auto domain : ElementDomains) {
        if (domain != Domain::Triangle) restore_domain(domain);
    }
    const auto primitives_differ = [&](const auto &arena, Range from, Range to) {
        constexpr auto Stride = uint64_t(sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>));
        if (from.Offset != to.Offset || from.Count != to.Count) return true;
        const auto k = reader.OwnerOf(arena.Buffer);
        bool differs = false;
        ForEachDifferingExtent(reader.Differing(k), reader.PageBytes(k), from.Offset * Stride, uint64_t(from.Offset + from.Count) * Stride, [&](uint64_t lo, uint64_t hi) { differs = differs || stored_differs(arena.Buffer, lo, hi); });
        return differs;
    };
    // Retain live triangulation and render data if only positions changed among render inputs.
    const bool live_render = refreshed && live.RenderTopologies != 0u && !(change.Bits & TopologyChanged) && stored->Classification == live.Classification && stored->CornerAttributes == live.CornerAttributes &&
        !primitives_differ(Buffers.FacePrimitives.Values, stored->FacePrimitives, live.FacePrimitives) && !primitives_differ(Buffers.VertexPrimitives.Values, stored->VertexPrimitives, live.VertexPrimitives) &&
        !primitives_differ(Buffers.PrimitiveMaterials, stored->PrimitiveMaterials, live.PrimitiveMaterials);
    change.LiveRender = live_render;
    if (!live_render) {
        restore_domain(Domain::Triangle);
        for (const auto set : RenderSets) {
            WithRenderSet(Buffers.Render, set, [&](auto &arena) { restore_set(arena, Domain::None, set, RenderSetOf(*stored, set), RenderSetOf(live, set)); });
        }
    }
    const auto restore_range = [&](auto &arena, Range from, Range &to, uint32_t count) {
        constexpr auto Stride = uint64_t(sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>));
        if (!from.Count) {
            if (!to.Count) return false;
            arena.Release(to);
            to = {};
            return true;
        }
        if (to.Count && to.Offset == from.Offset) {
            if (to.Count > from.Count) arena.Shrink(to, from.Count);
            else if (to.Count < from.Count && !arena.Extend(to, from.Count - to.Count)) {
                arena.Release(to);
                to = {};
            }
        } else if (to.Count) {
            arena.Release(to);
            to = {};
        }
        if (!to.Count) to = arena.Reserve(from) ? from : arena.Allocate(from.Count);
        if (to.Offset == from.Offset) return copy_differing(arena.Buffer, uint64_t(from.Offset) * Stride, uint64_t(from.Offset + count) * Stride);
        reader.Copy(arena.Buffer, uint64_t(from.Offset) * Stride, uint64_t(to.Offset) * Stride, uint64_t(count) * Stride);
        return true;
    };
    ForEachLayer(Buffers, [&](auto &layer, const LayerInfo &info, auto &&, auto &&range) {
        if (live_render && info.Render) return;
        if (restore_range(layer.Values, *range(*stored), *range(live), range(*stored)->Count)) change.Bits |= info.Bits | AttributesChanged;
    });
    const auto record_range = [&](const ArenaInfo &info) { return info.Tracked() && info.Elements == Domain::None && !info.Render && !info.Named && info.Layer == Domain::None; };
    ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&ranges) {
        if (!record_range(info) || (live_render && info.RenderRange)) return;
        if constexpr (std::same_as<std::remove_cvref_t<decltype(*ranges(*stored))>, Range> && requires { arena.Reserve(Range{}); }) {
            if (!ranges(*stored) || &arena.Buffer == &Buffers.Render.MeshletTriangleIds.Buffer || &arena.Buffer == &Buffers.Render.MeshletVertexCorners.Buffer || &arena.Buffer == &Buffers.Render.MeshletLocalTriangles.Buffer || &arena.Buffer == &Buffers.Render.GroupClusterIds.Buffer) return;
            if (restore_range(arena, *ranges(*stored), *ranges(live), ranges(*stored)->Count)) change.Bits |= info.Bits ? info.Bits : EntryChanged;
        }
    });
    for (const auto payload : live_render ? std::span<const RenderPayload>{} : std::span{RenderPayloads}) {
        WithPayload(Buffers.Render, *stored, payload, [&](auto &pool, const PayloadRange &from) {
            WithPayload(Buffers.Render, live, payload, [&](auto &, PayloadRange &to) {
                Range capacity{to.Values.Offset, to.Capacity};
                restore_range(pool, {from.Values.Offset, from.Capacity}, capacity, from.Values.Count);
                to = {{capacity.Offset, from.Values.Count}, capacity.Count};
            });
        });
    }
    std::vector<std::pair<uint32_t, NamedAttribute>> live_attributes;
    for (const auto attribute : reader.LiveAttributesOf(id)) live_attributes.emplace_back(attribute, NamedAttributes[attribute]);
    std::vector<bool> matched(live_attributes.size());
    for (const auto attribute : reader.StoredAttributesOf(id)) {
        const auto entry = reader.StoredAttribute(attribute);
        const auto found = std::ranges::find_if(live_attributes, [&](const auto &candidate) { return candidate.second.NameView() == entry.NameView(); });
        const bool reuse = found != live_attributes.end() && found->second.Domain == entry.Domain && found->second.Type == entry.Type;
        if (found != live_attributes.end()) matched[size_t(found - live_attributes.begin())] = true;
        if (found != live_attributes.end() && !reuse) {
            ReleaseAttribute(found->first);
            found->second = {};
        }
        Range values = reuse ? found->second.Values : Range{};
        WithAttributeValues(Buffers.Named, entry.Type, [&](auto &arena) { restore_range(arena, entry.Values, values, entry.Values.Count); });
        auto restored = entry.WithStorage(id, values);
        if (reuse) {
            if (found->second.Values.Offset != values.Offset || found->second.Values.Count != values.Count || found->second.Default != entry.Default || found->second.Interpolation != entry.Interpolation) WriteAttribute(found->first) = restored;
        } else {
            AcquireAttribute(std::move(restored));
        }
        change.Bits |= AttributesChanged;
    }
    for (uint32_t i = 0u; i < live_attributes.size(); ++i) {
        if (!matched[i]) {
            ReleaseAttribute(live_attributes[i].first);
            change.Bits |= AttributesChanged;
        }
    }
    if (reader.Failed) throw std::runtime_error("The recorded mesh state lost pages its record needs.");
    {
        Record merged{*stored};
        merged.StoreId = id;
        for (const auto domain : ElementDomains) DomainSet(merged, domain) = DomainSet(live, domain);
        for (const auto set : RenderSets) RenderSetOf(merged, set) = RenderSetOf(live, set);
        ForEachLayer(Buffers, [&](auto &, const LayerInfo &, auto &&, auto &&range) { *range(merged) = *range(live); });
        ForEachArena(Buffers, [&](auto &, const ArenaInfo &info, auto &&ranges) {
            if (!record_range(info)) return;
            if constexpr (std::same_as<std::remove_cvref_t<decltype(*ranges(*stored))>, Range>) {
                if (ranges(*stored)) *ranges(merged) = *ranges(live);
            }
        });
        for (const auto payload : RenderPayloads) WithPayload(Buffers.Render, merged, payload, [&](auto &, PayloadRange &range) { WithPayload(Buffers.Render, live, payload, [&](auto &, const PayloadRange &from) { range = from; }); });
        merged.ExtrasFaces = live.ExtrasFaces;
        merged.ExtrasEdges = live.ExtrasEdges;
        if (live_render) CopyRender(merged, live);
        live = merged;
    }
    if (live.PrimitiveMaterials.Offset != stored->PrimitiveMaterials.Offset) RebindPrimitiveMaterials(live);
    if (placed) SyncMirrors();
    DerivedRecords[id] = {.NormalRevision = ++NextNormalRevision, .CreatedStep = DerivedRecords[id].CreatedStep};
    ReleaseBlockLists(id);
    for (auto &blocks : change.Blocks) SortUnique(blocks);
    std::ranges::sort(change.VertexRanges, {}, &Range::Offset);
    return change;
}

namespace {
void CaptureRange(const auto &arena, Range range) {
    using Value = ArenaValue<std::remove_cvref_t<decltype(arena)>>;
    arena.Buffer.CaptureWrite(uint64_t(range.Offset) * sizeof(Value), uint64_t(range.Count) * sizeof(Value));
}
void ForEachBlockRun(const auto &elements, ElementSetRef set, auto &&fn) {
    constexpr auto Size = std::remove_cvref_t<decltype(elements)>::BlockSize;
    Range run{};
    elements.ForEachBlock(set, [&](uint32_t block, const auto &) {
        if (run.Count && block * Size != run.Offset + run.Count) {
            fn(run);
            run = {};
        }
        if (!run.Count) run.Offset = block * Size;
        run.Count += Size;
    });
    if (run.Count) fn(run);
}
void CaptureElementSet(const auto &values, const auto &elements, ElementSetRef set) {
    ForEachBlockRun(elements, set, [&](Range run) { CaptureRange(values, run); });
}
void CaptureRange(const auto &arena, ElementSetRef set) { CaptureElementSet(arena, arena, set); }
void ZeroRange(auto &arena, Range range) {
    if (!range.Count) return;
    const auto values = arena.GetMutable(range);
    std::memset(static_cast<void *>(values.data()), 0, values.size_bytes());
}
// Zero free blocks across all tracked domain arenas.
void ZeroFreeBlocks(auto &buffers, MeshStore::ElementDomain domain, std::span<const uint32_t> blocks) {
    const auto free = WithDomain(buffers, domain, [&](const auto &arena) {
        return blocks | std::views::filter([&](uint32_t b) { return arena.Blocks.Get({b, 1u})[0].Owner == InvalidOffset; }) | std::ranges::to<std::vector>();
    });
    ForEachArena(buffers, [&](auto &values, const ArenaInfo &info, auto &&) {
        if (info.Elements != domain || info.BlockIndexed || !info.Tracked()) return;
        ForEachIndexRun(free, [&](size_t first, size_t count) { ZeroRange(values, {free[first] * MeshElementBlockSize, uint32_t(count) * MeshElementBlockSize}); });
    });
}
} // namespace

void MeshStore::CaptureSelectionSummary(uint32_t id) {
    if (Tracked) CaptureRange(Buffers.SelectionSummary, Records.at(id).SelectionSummary);
}

void MeshStore::CaptureSharpnessWrite(uint32_t id, EditSharpnessOperation operation, const GeometrySelection &selection, std::span<const uint32_t> vertex_edges) {
    if (!Tracked) return;
    const auto &record = Records.at(id);
    const auto addresses = [&](Domain domain, auto &&handles) {
        std::vector<uint32_t> result;
        result.reserve(std::ranges::size(handles));
        for (const auto handle : handles) result.push_back(HandleAddress(id, domain, ElementHandle{handle}).Value());
        return result;
    };
    switch (operation) {
        case EditSharpnessOperation::SetSelectedFaces:
            Buffers.FaceSharpness.Buffer.CaptureWriteElements(addresses(Domain::Face, selection.Faces), sizeof(uint8_t));
            break;
        case EditSharpnessOperation::SetSelectedEdges:
            Buffers.EdgeSharpness.Buffer.CaptureWriteElements(addresses(Domain::Edge, selection.Edges), sizeof(uint8_t));
            break;
        case EditSharpnessOperation::SetVertexEdges:
            Buffers.EdgeSharpness.Buffer.CaptureWriteElements(addresses(Domain::Edge, vertex_edges), sizeof(uint8_t));
            break;
        case EditSharpnessOperation::SetAllFaces:
            CaptureElementSet(Buffers.FaceSharpness, Buffers.FaceTriangles, record.FaceData);
            break;
        case EditSharpnessOperation::SmoothAll:
        case EditSharpnessOperation::SmoothByAngle:
            CaptureElementSet(Buffers.FaceSharpness, Buffers.FaceTriangles, record.FaceData);
            CaptureElementSet(Buffers.EdgeSharpness, Buffers.EdgeHalfedges, record.EdgeData);
            break;
    }
}

void MeshStore::CaptureConnectivityWrite(uint32_t id) {
    const auto &record = Records.at(id);
    CaptureRange(Buffers.OutgoingHalfedges, Buffers.Vertices.Dense(record.Vertices));
    CaptureRange(Buffers.VertexCorners, Buffers.Vertices.Dense(record.Vertices));
    CaptureRange(Buffers.OppositeHalfedges, Buffers.FaceCorners.Dense(record.FaceCorners));
    CaptureRange(Buffers.HalfedgeEdges, Buffers.FaceCorners.Dense(record.FaceCorners));
    CaptureRange(Buffers.HalfedgeFaces, Buffers.FaceCorners.Dense(record.FaceCorners));
    CaptureRange(Buffers.FaceRanges, Buffers.FaceTriangles.Dense(record.FaceData));
    CaptureRange(Buffers.FaceTriangles, record.FaceData);
    CaptureRange(Buffers.Triangles, record.TriangleData);
    CaptureRange(Buffers.EdgeHalfedges, record.EdgeData);
}

void MeshStore::CaptureWeldWrite(uint32_t id) {
    if (!Tracked) return;
    const auto &record = Records.at(id);
    CaptureRange(Buffers.Vertices, record.Vertices);
    CaptureRange(Buffers.FaceCorners, record.FaceCorners);
    const Range vertices{0u, Buffers.Vertices.Count(record.Vertices)};
    Buffers.Skin.Capture(record.Skin, vertices, record.StoredSkinGroups());
    Buffers.Morph.Capture(record.Morph, vertices, record.StoredTargets());
}

MeshStore::Record &MeshStore::WriteRecord(uint32_t id) {
    if (Tracked) {
        Tracked->Entries.Write(id, 1);
        Tracked->Dirty.push_back(id);
    }
    return Records.at(id);
}

void MeshStore::IndexHistory() {
    if (!Tracked || (!Tracked->AllDirty && Tracked->Dirty.empty())) return;
    const profile::CpuScope scope{"MeshStoreIndexHistory"};
    Tracked->Index(*this);
}

std::vector<MeshStore::Change> MeshStore::TakeChanges() {
    if (!Tracked) return {};
    // Map fan item changes through canonical roots and discard redundant item extents.
    Buffers.VertexFans.Items.Buffer.History()->TakeChangedExtents();
    // Table changes always include a header change identifying the record.
    for (const auto domain : ElementDomains) WithDomain(Buffers, domain, [](auto &arena) { arena.Table.Buffer.History()->TakeChangedExtents(); });
    for (const auto set : RenderSets) {
        WithRenderSet(Buffers.Render, set, [](auto &arena) {
            arena.Table.Buffer.History()->TakeChangedExtents();
            arena.Sets.Buffer.History()->TakeChangedExtents();
            for (const auto [begin, end] : arena.Blocks.Buffer.History()->TakeChangedExtents()) {
                arena.Reindex({uint32_t(begin / sizeof(MeshElementBlock)), uint32_t((end + sizeof(MeshElementBlock) - 1u) / sizeof(MeshElementBlock) - begin / sizeof(MeshElementBlock))});
            }
        });
    }
    IndexHistory();
    struct ChangedRange {
        uint32_t Id, Bits;
        Range Vertices{};
        uint32_t Domain{InvalidOffset}, Block{};
    };
    std::vector<ChangedRange> changed;
    for (const auto id : Tracked->Entries.TakeChanged()) changed.push_back({id, EntryChanged});
    for (const auto &[buffer, ranges] : Tracked->Ranges) {
        // Use byte extents to exclude unchanged records sharing a page.
        for (const auto [begin, end] : buffer->History()->TakeChangedExtents()) {
            auto it = ranges.upper_bound(begin);
            if (it != ranges.begin() && std::prev(it)->second.End > begin) --it;
            for (; it != ranges.end() && it->first < end; ++it) changed.push_back({it->second.Id, it->second.Bits, {}});
        }
    }
    for (const auto &stream : Tracked->Streams) {
        const auto &owners = Tracked->Owners[uint32_t(stream.Elements)];
        for (const auto [begin, end] : stream.Buffer->History()->TakeChangedExtents()) {
            const uint64_t first = begin / stream.Stride, last = (end + stream.Stride - 1u) / stream.Stride;
            WithDomain(Buffers, stream.Elements, [&](auto &arena) {
                const auto blocks = arena.Blocks.Buffer.template GetSpan<MeshElementBlock>();
                const auto values = stream.Kind == HistoryState::StreamKind::Values;
                const uint64_t first_block = values ? first / MeshElementBlockSize : first;
                const uint64_t last_block = values ? (last + MeshElementBlockSize - 1u) / MeshElementBlockSize : last;
                if (stream.Buffer == &arena.Blocks.Buffer) arena.Reindex({uint32_t(first_block), uint32_t(last_block - first_block)});
                for (uint64_t block = first_block; block < last_block; ++block) {
                    const auto root = stream.Kind == HistoryState::StreamKind::Sets ? uint32_t(block) : block < blocks.size() ? blocks[block].Owner :
                                                                                                                                InvalidOffset;
                    const auto it = owners.find(root);
                    if (it == owners.end()) continue;
                    Range vertices{};
                    if (stream.Bits == GeometryChanged) {
                        const auto start = std::max(first, block * MeshElementBlockSize);
                        const auto stop = std::min(last, (block + 1u) * MeshElementBlockSize);
                        vertices = {blocks[block].Local * MeshElementBlockSize + uint32_t(start % MeshElementBlockSize), uint32_t(stop - start)};
                    }
                    const auto domain = stream.Kind == HistoryState::StreamKind::Sets ? InvalidOffset :
                        stream.Elements == Domain::Halfedge                           ? 3u :
                        SelectableDomain(stream.Elements)                             ? SelectableIndex(stream.Elements) :
                                                                                        InvalidOffset;
                    changed.push_back({it->second, stream.Bits, vertices, domain, uint32_t(block)});
                }
            });
        }
    }
    for (const auto &stream : Tracked->AttributeStreams) {
        for (const auto [begin, end] : stream.Buffer->History()->TakeChangedExtents()) {
            const auto first = begin / stream.Stride, last = (end + stream.Stride - 1u) / stream.Stride;
            for (const auto &entry : NamedAttributes) {
                if (entry.Record != InvalidOffset && entry.Type == stream.Type && entry.Values.Offset < last && first < entry.Values.Offset + entry.Values.Count) changed.push_back({entry.Record, AttributesChanged});
            }
        }
    }
    std::ranges::sort(changed, [](const auto &a, const auto &b) { return std::pair{a.Id, a.Vertices.Offset} < std::pair{b.Id, b.Vertices.Offset}; });
    std::vector<Change> changes;
    for (const auto &range : changed) {
        if (changes.empty() || changes.back().StoreId != range.Id) changes.push_back({range.Id, 0});
        auto &change = changes.back();
        change.Bits |= range.Bits;
        if (range.Domain != InvalidOffset) change.Blocks[range.Domain].push_back(range.Block);
        change.VertexRanges.push_back(range.Vertices);
    }
    for (auto &change : changes) {
        for (auto &blocks : change.Blocks) SortUnique(blocks);
        CoalesceRanges(change.VertexRanges);
    }
    // Restoring a revision can change membership, so invalidate cached lists on changed records.
    std::vector<uint32_t> ids;
    ids.reserve(changes.size());
    for (const auto &change : changes) ids.push_back(change.StoreId);
    ReleaseBlockLists(ids);
    return changes;
}

void MeshStore::SyncMirrors() {
    const profile::CpuScope scope{"MeshStoreSyncMirrors"};
    Buffers.Query.Reserve(std::max({Buffers.Vertices.Capacity(), Buffers.EdgeHalfedges.Capacity(), Buffers.FaceTriangles.Capacity()}));
    ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&) {
        if (!info.Mirror || info.Elements == Domain::None) return;
        WithDomain(Buffers, info.Elements, [&](const auto &owner) {
            arena.Mirror({0, info.BlockIndexed ? owner.Capacity() / MeshElementBlockSize : owner.Capacity()});
        });
    });
    Buffers.Render.MeshRecords.Mirror({0, uint32_t(Records.size())});
    Buffers.Render.SyncMirrors();
}

void MeshStore::FinishRestore() {
    ++Step;
    const auto changed = Tracked->Entries.Changed();
    Tracked->Dirty.append_range(changed);
    DerivedRecords.resize(Records.size());
    for (const auto id : changed) {
        if (id < Records.size()) {
            DerivedRecords[id] = {};
            if (Records[id].Alive) DerivedRecords[id].NormalRevision = ++NextNormalRevision;
        }
    }
    if (!changed.empty()) SyncMirrors();
    for (const auto attribute : Tracked->Attributes.TakeChanged()) IndexAttribute(attribute);
    IndexedAttributes.resize(NamedAttributes.size());
}

void MeshStore::InitializeVertexNormals(ElementSetRef vertices, std::span<const vec3> normals) {
    if (!normals.empty()) std::ranges::copy(normals, Buffers.BaseVertexNormals.GetMutable(Buffers.Vertices.Dense(vertices)).begin());
    else ForEachBlockRun(Buffers.Vertices, vertices, [&](Range run) { std::ranges::fill(Buffers.BaseVertexNormals.GetMutable(run), vec3{0}); });
}

ElementHandleRange MeshStore::InsertElements(uint32_t id, ElementDomain domain, uint32_t count, BufferArena<uint32_t> *list) {
    if (!Records.at(id).Alive || domain == Domain::None) throw std::invalid_argument("Invalid element insertion request.");
    if (!count) return {};
    const auto set = DomainSet(Records[id], domain);
    const bool first_face = domain == Domain::Face && !Buffers.FaceTriangles.Count(set);
    auto &record = !set || first_face || domain == Domain::Triangle ? WriteRecord(id) : Records[id];
    auto inserted = WithDomain(Buffers, domain, [&](auto &arena) {
        return arena.Insert(DomainSet(record, domain), count, list);
    });
    auto &gains = inserted.Blocks;
    std::ranges::sort(gains, {}, &ElementBlockGain::Block);
    std::vector<uint32_t> blocks;
    blocks.reserve(gains.size());
    for (const auto &gain : gains) blocks.push_back(gain.Block);
    SyncMirrors();
    if (first_face) {
        record.FacePrimitivesReady = true;
        record.ConnectivityFaceStarts = true;
    }
    std::vector<uint32_t> fresh;
    const auto bound = WithDomain(Buffers, domain, [&](const auto &arena) {
        for (const auto &gain : gains) {
            if (const auto &block = arena.Blocks.Get({gain.Block, 1u})[0]; block.Live == gain.Added) fresh.push_back(block.Local);
        }
        return arena.Set(DomainSet(record, domain)).BlockCount;
    });
    std::ranges::sort(fresh);
    ForEachLayer(Buffers, [&](auto &layer, const LayerInfo &info, auto &&entries, auto &&range) {
        const auto per = entries(record);
        if (info.Elements != domain || !per) return;
        auto covered = *range(record);
        if (layer.Cover(covered, bound, per)) *range(WriteRecord(id)) = covered;
        ForEachIndexRun(fresh, [&](size_t first, size_t n) { layer.Clear(covered, {fresh[first], uint32_t(n)}, per); });
    });
    ForEachNamedAttribute(id, [&](uint32_t attribute, const NamedAttribute &entry) {
        if (ElementDomainOf(entry.Domain) != domain) return;
        WithAttributeValues(Buffers.Named, entry.Type, [&](auto &values) {
            auto covered = entry.Values;
            if (CoverRange(values, covered, bound)) WriteAttribute(attribute).Values = covered;
            const auto filled = FilledBlock<ArenaValue<std::remove_cvref_t<decltype(values)>>>(entry.Default);
            ForEachIndexRun(fresh, [&](size_t first, size_t n) { FillRange(values, covered, {fresh[first], uint32_t(n)}, filled); });
        });
    });
    // Include mirror writes and holes sharing pages with live elements.
    ForEachArena(Buffers, [&](auto &values, const ArenaInfo &info, auto &&) {
        if (info.Elements != domain || (info.BlockIndexed && !info.Mirror)) return;
        ForEachIndexRun(blocks, [&](size_t first, size_t count) {
            const Range run{blocks[first], uint32_t(count)};
            CaptureRange(values, info.BlockIndexed ? run : Range{run.Offset * MeshElementBlockSize, run.Count * MeshElementBlockSize});
        });
    });
    if (SelectableDomain(domain)) {
        auto &hidden = HiddenArena(Buffers, domain);
        for (const auto &gain : gains) {
            auto &words = hidden.GetMutable({gain.Block, 1u})[0];
            for (uint32_t w = 0u; w < MeshElementBlockWords; ++w) words[w] &= ~gain.Added[w];
        }
    }
    if (domain == Domain::Triangle) record.TriangleCount = Buffers.Triangles.Count(record.TriangleData);
    return inserted.Handles;
}

std::vector<uint32_t> MeshStore::EraseElements(uint32_t id, ElementDomain domain, const BufferArena<uint32_t> &storage, ElementWork work) {
    if (!Records.at(id).Alive) throw std::invalid_argument("Retired mesh.");
    if (domain == Domain::Triangle) WriteRecord(id);
    const auto set = DomainSet(Records[id], domain);
    auto blocks = WithDomain(Buffers, domain, [&](auto &arena) { return arena.Erase(set, storage.Buffer, work); });
    if (SelectableDomain(domain) && !blocks.empty()) {
        WithDomain(Buffers, domain, [&](const auto &arena) {
            EditSelectionBlocks(SelectionElements[SelectableIndex(domain)], blocks, [&](uint32_t block, auto &words) {
                const auto &live = arena.Blocks.Get({block, 1u})[0].Live;
                for (uint32_t w = 0u; w < MeshElementBlockWords; ++w) words[w] &= live[w];
            });
        });
    }
    FinishEraseElements(id, domain, blocks);
    return blocks;
}

void MeshStore::TrimInsertedElements(uint32_t id, ElementDomain domain, ElementHandleRange &inserted, const BufferArena<uint32_t> &list, uint32_t used) {
    if (used > inserted.Count) throw std::logic_error("An insertion's elements are fewer than the ones used.");
    if (used == inserted.Count) return;
    auto &record = WriteRecord(id);
    const auto blocks = WithDomain(Buffers, domain, [&](auto &arena) { return arena.Shrink(DomainSet(record, domain), inserted, list.Buffer.GetSpan<uint32_t>(), used); });
    FinishEraseElements(id, domain, blocks);
}

void MeshStore::FinishEraseElements(uint32_t id, ElementDomain domain, std::span<const uint32_t> blocks) {
    if (blocks.empty()) return;
    const auto set = DomainSet(Records[id], domain);
    std::vector<uint32_t> left;
    WithDomain(Buffers, domain, [&](const auto &arena) {
        for (const auto b : blocks) {
            if (!set || arena.Blocks.Get({b, 1})[0].Owner != set.Index) left.push_back(b);
        }
        if (!SelectableDomain(domain)) return;
        const auto element = SelectionElements[SelectableIndex(domain)];
        EditHiddenBlocks(element, blocks, [&](uint32_t block, auto &words) {
            const auto &member = arena.Blocks.Get({block, 1u})[0];
            for (uint32_t w = 0u; w < MeshElementBlockWords; ++w) words[w] &= member.Owner == set.Index ? member.Live[w] : 0u;
        });
        if (!Records[id].SelectionSummary.Count) return;
        const auto &summary = GetSelectionSummary(id);
        if (summary.Mode == element && summary.ActiveHandle != InvalidOffset && !arena.Contains(set, ElementHandle{summary.ActiveHandle})) WriteSelectionSummary(id).ActiveHandle = InvalidOffset;
    });
    // Zero released storage created this step because no saved state references it.
    const bool created = CreatedInStep(id);
    if (domain == Domain::Triangle) Records[id].TriangleCount = Buffers.Triangles.Count(Records[id].TriangleData);
    // Invalidate pose layout on corner block removal because posed sector normals use corner addresses.
    if (domain == Domain::Halfedge && !left.empty() && Records[id].CornerSectors.Count) DerivedRecords.at(id).NormalRevision = ++NextNormalRevision;
    if (domain == Domain::Vertex) {
        std::vector<uvec2> released;
        for (const auto b : blocks) {
            const auto &block = Buffers.Vertices.Blocks.Get({b, 1u})[0];
            const auto live = block.Owner == set.Index ? block.Live : decltype(block.Live){};
            const auto roots = Buffers.VertexCorners.GetMutable({b * 256u, 256u});
            for (uint32_t i = 0u; i < 256u; ++i) {
                if (live[i / 32u] & (1u << (i % 32u))) continue;
                if (roots[i].y) released.push_back(roots[i]);
                roots[i] = {};
            }
        }
        if (created) {
            for (const auto root : released) ZeroRange(Buffers.VertexFans.Items, {root.x, root.y});
        }
        Buffers.VertexFans.Release(released);
    }
    if (created) ZeroFreeBlocks(Buffers, domain, left);
}

uint32_t MeshStore::GetCornerClassMode(uint32_t id) const {
    return Records.at(id).Classification;
}

std::span<uint32_t> MeshStore::EditPrimitiveMaterials(uint32_t id) { return Buffers.PrimitiveMaterials.GetMutable(Records.at(id).PrimitiveMaterials); }
std::span<uint8_t> MeshStore::EditFaceSharpness(uint32_t id) { return Buffers.FaceSharpness.GetMutable(Buffers.FaceTriangles.Dense(Records.at(id).FaceData)); }
std::span<uint8_t> MeshStore::EditEdgeSharpness(uint32_t id) { return Buffers.EdgeSharpness.GetMutable(Buffers.EdgeHalfedges.Dense(Records.at(id).EdgeData)); }

void MeshStore::SetCustomCornerNormals(uint32_t id, std::span<const CustomNormal> offsets) {
    auto &record = WriteRecord(id);
    const auto corners = Buffers.FaceCorners.Dense(record.FaceCorners);
    if (offsets.size() != corners.Count) throw std::invalid_argument("Custom normal count differs from polygon corners.");
    if (std::ranges::any_of(offsets, [](CustomNormal value) { return value.Offset.x >= 0.f; })) {
        Buffers.CustomNormals.Initialize(record.CustomNormals, corners.Count, offsets);
        record.CornerAttributes |= MeshAttributeBit_Normal;
    } else {
        Buffers.CustomNormals.Release(record.CustomNormals);
        record.CornerAttributes &= ~MeshAttributeBit_Normal;
    }
}

void MeshStore::ReleaseCornerColors(uint32_t id) {
    if (!(Records.at(id).CornerAttributes & MeshAttributeBit_Color0)) return;
    auto &record = WriteRecord(id);
    Buffers.CornerColors.Release(record.CornerColors);
    record.CornerAttributes &= ~MeshAttributeBit_Color0;
}

ElementLayers MeshStore::Layers(uint32_t id) const {
    const auto &r = Records.at(id);
    const auto &b = Buffers;
    return {
        .FacePrimitives = b.FacePrimitives.Ref(r.FacePrimitives),
        .VertexPrimitives = b.VertexPrimitives.Ref(r.VertexPrimitives),
        .Skin = r.CageDeform ? SlotOffset{} : b.Skin.Ref(r.Skin),
        .Morph = r.CageDeform ? SlotOffset{} : b.Morph.Ref(r.Morph),
        .CornerTangent = b.CornerTangents.Ref(r.CornerTangents),
        .CornerColor = b.CornerColors.Ref(r.CornerColors),
        .VertexColor = b.VertexColors.Ref(r.VertexColors),
        .CornerUvs = {b.CornerUvs[0].Ref(r.CornerUvs[0]), b.CornerUvs[1].Ref(r.CornerUvs[1]), b.CornerUvs[2].Ref(r.CornerUvs[2]), b.CornerUvs[3].Ref(r.CornerUvs[3])},
        .CustomNormals = b.CustomNormals.Ref(r.CustomNormals),
        .CornerSectors = b.CornerSectors.Ref(r.CornerSectors),
        .NormalSectors = b.NormalSectors.Ref(r.NormalSectors),
    };
}

void MeshStore::SetMorphShadingAuthored(uint32_t id, bool authored) { WriteRecord(id).MorphShadingAuthored = authored; }

NamedAttribute &MeshStore::WriteAttribute(uint32_t attribute) {
    if (Tracked) Tracked->Attributes.Write(attribute, 1);
    return NamedAttributes.at(attribute);
}

void MeshStore::IndexAttribute(uint32_t attribute) {
    if (attribute < IndexedAttributes.size()) {
        if (const auto record = IndexedAttributes[attribute]; record == InvalidOffset) FreeAttributes.erase(attribute);
        else std::erase(RecordAttributes[record], attribute);
    }
    if (attribute >= NamedAttributes.size()) return;
    if (attribute >= IndexedAttributes.size()) IndexedAttributes.resize(attribute + 1u, InvalidOffset);
    const auto record = IndexedAttributes[attribute] = NamedAttributes[attribute].Record;
    if (record == InvalidOffset) {
        FreeAttributes.insert(attribute);
        return;
    }
    if (record >= RecordAttributes.size()) RecordAttributes.resize(record + 1u);
    auto &own = RecordAttributes[record];
    own.insert(std::ranges::upper_bound(own, attribute), attribute);
}

uint32_t MeshStore::AcquireAttribute(NamedAttribute &&entry) {
    const auto attribute = FreeAttributes.empty() ? uint32_t(NamedAttributes.size()) : *FreeAttributes.begin();
    if (attribute < NamedAttributes.size()) {
        WriteAttribute(attribute) = std::move(entry);
    } else {
        if (Tracked) Tracked->Attributes.Write(attribute, 1);
        NamedAttributes.emplace_back(std::move(entry));
    }
    IndexAttribute(attribute);
    return attribute;
}

std::expected<uint32_t, MeshStore::AttributeError> MeshStore::AddAttribute(uint32_t id, AttributeDomain domain, AttributeType type, std::string_view name, AttributeValue fallback, SurfaceInterpolation interpolation) {
    if (!Records.at(id).Alive) throw std::invalid_argument("Retired mesh.");
    if (name.empty() || name.size() >= AttributeName{}.size()) return std::unexpected{AttributeError::InvalidName};
    if (FindAttribute(id, name) != InvalidOffset) return std::unexpected{AttributeError::Duplicate};
    NamedAttribute entry{.Record = id, .Domain = domain, .Type = type, .Name = AttributeNameOf(name), .Default = fallback, .Interpolation = interpolation};
    const auto elements = ElementDomainOf(domain);
    const auto blocks = WithDomain(Buffers, elements, [&](const auto &arena) { return arena.HandleBound(DomainSet(Records[id], elements)) / MeshElementBlockSize; });
    WithAttributeValues(Buffers.Named, type, [&](auto &values) {
        CoverRange(values, entry.Values, blocks);
        FillRange(values, entry.Values, {0u, blocks}, FilledBlock<ArenaValue<std::remove_cvref_t<decltype(values)>>>(fallback));
    });
    return AcquireAttribute(std::move(entry));
}

uint32_t MeshStore::FindAttribute(uint32_t id, std::string_view name) const {
    if (id >= RecordAttributes.size()) return InvalidOffset;
    const auto found = std::ranges::find(RecordAttributes[id], name, [&](uint32_t attribute) { return NamedAttributes[attribute].NameView(); });
    return found == RecordAttributes[id].end() ? InvalidOffset : *found;
}

void MeshStore::ReleaseAttribute(uint32_t attribute) {
    const auto &entry = NamedAttributes.at(attribute);
    if (entry.Record == InvalidOffset) throw std::invalid_argument("Released attribute.");
    if (entry.Values.Count) WithAttributeValues(Buffers.Named, entry.Type, [&](auto &values) { values.Release(entry.Values); });
    WriteAttribute(attribute) = {};
    IndexAttribute(attribute);
}

std::expected<void, MeshStore::AttributeError> MeshStore::RenameAttribute(uint32_t attribute, std::string_view name) {
    if (name.empty() || name.size() >= AttributeName{}.size()) return std::unexpected{AttributeError::InvalidName};
    if (FindAttribute(NamedAttributes.at(attribute).Record, name) != InvalidOffset) return std::unexpected{AttributeError::Duplicate};
    auto &entry = WriteAttribute(attribute);
    entry.Name = AttributeNameOf(name);
    return {};
}

std::expected<uint32_t, MeshStore::AttributeError> MeshStore::CopyAttribute(uint32_t attribute, std::string_view name) {
    const auto entry = NamedAttributes.at(attribute);
    const auto copy = AddAttribute(entry.Record, entry.Domain, entry.Type, name, entry.Default, entry.Interpolation);
    if (!copy) return copy;
    WithAttributeValues(Buffers.Named, entry.Type, [&](auto &values) {
        const auto to = NamedAttributes[*copy].Values;
        std::ranges::copy(values.Get({entry.Values.Offset, to.Count}), values.GetMutable(to).begin());
    });
    return copy;
}

NamedAttributeRef MeshStore::AttributeRef(uint32_t attribute) const {
    const auto &entry = NamedAttributes.at(attribute);
    return {WithAttributeValues(Buffers.Named, entry.Type, [](const auto &values) { return values.Buffer.Slot; }), entry.Values.Offset * MeshElementBlockSize};
}

void MeshStore::CaptureAttributeWrites(uint32_t id, AttributeDomain domain, std::span<const uint32_t> blocks) const {
    const auto members = WithDomain(Buffers, ElementDomainOf(domain), [](const auto &arena) { return arena.Blocks.Buffer.template GetSpan<MeshElementBlock>(); });
    ForEachNamedAttribute(id, [&](uint32_t, const NamedAttribute &entry) {
        if (entry.Domain != domain) return;
        std::vector<uint32_t> values;
        for (const auto block : blocks) values.push_back(entry.Values.Offset + members[block].Local);
        WithAttributeValues(Buffers.Named, entry.Type, [&](const auto &arena) { arena.Buffer.CaptureWriteElements(values, sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>)); });
    });
}

TetBuffers MeshStore::AllocateTets(std::span<const vec3> positions, std::span<const uint32_t> edge_indices) {
    return {Buffers.TetPositions.Allocate(positions), Buffers.TetEdgeIndices.Allocate(edge_indices)};
}

void MeshStore::ReleaseTets(TetBuffers tets) {
    Buffers.TetPositions.Release(tets.Positions);
    Buffers.TetEdgeIndices.Release(tets.EdgeIndices);
}

Range MeshStore::AllocateSoundVertices(std::span<const uint32_t> vertices) { return Buffers.SoundVertices.Allocate(vertices); }
void MeshStore::ReleaseSoundVertices(std::vector<Range> ranges) { Buffers.SoundVertices.Release(std::move(ranges)); }
void MeshStore::EnsureSelectionState(state::Registry &r, mtl::ComputeChain &chain, std::span<const uint32_t> requested) {
    std::vector<uint32_t> ids{requested.begin(), requested.end()};
    SortUnique(ids);
    std::vector<SelectionUpdate> updates;
    for (const auto id : ids) {
        if (!Records.at(id).SelectionSummary.Count) updates.push_back({.StoreId = id});
    }
    if (updates.empty()) return;
    SyncMirrors();
    for (auto &update : updates) {
        WriteRecord(update.StoreId).SelectionSummary = Buffers.SelectionSummary.Allocate(1);
        WriteSelectionSummary(update.StoreId) = {};
        for (uint32_t d = 0u; d < 3u; ++d) {
            const auto list = GetBlockList(update.StoreId, SelectionDomains[d]);
            update.Blocks[d].assign(list.Blocks.begin(), list.Blocks.end());
        }
    }
    UpdateSelection(r, chain, updates);
    chain.AfterSubmit([this, ids = updates | std::views::transform(&SelectionUpdate::StoreId) | std::ranges::to<std::vector>()] {
        for (const auto id : ids) PublishSelectionSummary(id);
    });
}

SelectionView MeshStore::GetSelectedElements(uint32_t id, Element element) const {
    const auto domain = SelectionDomain(element);
    const auto leaves = AggregateArena(Buffers, domain).Buffer.GetSpan<SelectionAggregate>();
    return WithDomain(Buffers, domain, [&](const auto &arena) -> SelectionView {
        return {SelectionArena(Buffers, domain).Buffer.GetSpan<uint32_t>(), arena.Blocks.Buffer.template GetSpan<MeshElementBlock>(), arena.Entries(DomainSet(Records.at(id), domain)), Buffers.SelectionTrees.Read(3u * id + SelectableIndex(domain), leaves)};
    });
}

SelectionView MeshStore::GetHiddenElements(uint32_t id, Element element) const {
    auto view = GetSelectedElements(id, element);
    view.Bits = HiddenArena(Buffers, SelectionDomain(element)).Buffer.GetSpan<uint32_t>();
    view.Marked = &SelectionAggregate::Hidden;
    return view;
}
uint32_t MeshStore::GetHiddenSlot(Element element) const { return HiddenArena(Buffers, SelectionDomain(element)).Buffer.Slot; }

const SelectionAggregate &MeshStore::GetSelectionRoot(uint32_t id, Element element) const {
    return Buffers.SelectionTrees.Get(3u * id + SelectableIndex(SelectionDomain(element)));
}
SlotOffset MeshStore::GetVertexSelectionRoot(uint32_t id) const { return Buffers.SelectionTrees.Ref(3u * id); }

EditSelectionSummary &MeshStore::WriteSelectionSummary(uint32_t id) {
    CaptureSelectionSummary(id);
    return Buffers.SelectionSummary.GetMutable(Records.at(id).SelectionSummary)[0];
}

void MeshStore::PublishSelectionSummary(uint32_t id) {
    auto &summary = WriteSelectionSummary(id);
    const auto &vertices = GetSelectionRoot(id, Element::Vertex);
    const auto *selected = summary.Mode == Element::None ? nullptr : &GetSelectionRoot(id, summary.Mode);
    summary.PositionSum = vertices.PositionSum;
    summary.SelectedCount = selected ? selected->Selected : 0u;
    summary.SelectedVertexCount = vertices.Selected;
}

void MeshStore::SetSelectionBaseline(uint32_t id, Element element, std::vector<std::pair<uint32_t, SelectionBlock>> blocks, uint32_t active) {
    auto &derived = DerivedRecords.at(id);
    derived.SelectionBaseline = std::move(blocks);
    derived.SelectionBaselineActive = active;
    derived.SelectionBaselineElement = element;
}

bool MeshStore::IsLiveElement(uint32_t id, Element element, ElementHandle handle) const {
    const auto domain = SelectionDomain(element);
    return WithDomain(Buffers, domain, [&](const auto &arena) { return arena.Contains(DomainSet(Records.at(id), domain), handle); });
}

std::vector<Range> MeshStore::LiveVertexRanges(uint32_t id, std::span<const Range> ranges) const {
    const auto entries = Buffers.Vertices.Entries(Records.at(id).Vertices);
    const auto blocks = Buffers.Vertices.Blocks.Buffer.GetSpan<MeshElementBlock>();
    std::vector<Range> live;
    for (const auto range : ranges) {
        const auto end = std::min(uint64_t(range.Offset) + range.Count, uint64_t(entries.size()) * MeshElementBlockSize);
        for (uint64_t h = range.Offset; h < end; h = (h / 32u + 1u) * 32u) {
            const auto entry = entries[h / MeshElementBlockSize];
            const auto count = uint32_t(std::min(end - h, 32u - h % 32u));
            if (entry != InvalidOffset) AppendBitRuns(live, blocks[entry].Live[h % MeshElementBlockSize / 32u] >> (h % 32u) & uint32_t((uint64_t{1} << count) - 1u), uint32_t(h));
        }
    }
    return live;
}
std::optional<ElementHandle> MeshStore::LiveHandleAt(uint32_t id, Element element, ElementAddress address) const {
    const auto domain = SelectionDomain(element);
    return WithDomain(Buffers, domain, [&](const auto &arena) -> std::optional<ElementHandle> {
        const auto set = DomainSet(Records.at(id), domain);
        if (address.Value() >= arena.Capacity() || arena.Blocks.Get({address.Value() / MeshElementBlockSize, 1u})[0].Owner != set.Index) return {};
        const auto handle = arena.Handle(address);
        return arena.Contains(set, handle) ? std::optional{handle} : std::nullopt;
    });
}
ElementAddress MeshStore::HandleAddress(uint32_t id, ElementDomain domain, ElementHandle handle) const {
    return WithDomain(Buffers, domain, [&](const auto &arena) { return arena.Address(DomainSet(Records.at(id), domain), handle); });
}
std::vector<uint32_t> MeshStore::ArenaBlocks(uint32_t id, ElementDomain domain, const BufferArena<uint32_t> &storage, ElementWork work) const {
    return WithDomain(Buffers, domain, [&](const auto &arena) { return WorkBlocks(storage, work, 0u, arena.Entries(DomainSet(Records.at(id), domain))); });
}
uint32_t MeshStore::GetSelectionSlot(Element element) const { return SelectionArena(Buffers, SelectionDomain(element)).Buffer.Slot; }
EditSelectionStorage MeshStore::GetEditSelectionStorage(uint32_t id) const {
    const auto summary = Records.at(id).SelectionSummary;
    const auto binding = [&](Element element) -> SlotOffset { return {GetSelectionSlot(element), 0u}; };
    return {
        binding(Element::Vertex), binding(Element::Edge), binding(Element::Face),
        summary.Count > 0 ? Buffers.SelectionSummary.Slotted(summary) : SlottedRange{},
        GetHiddenSlot(Element::Vertex), GetHiddenSlot(Element::Edge), GetHiddenSlot(Element::Face)
    };
}
const EditSelectionSummary &MeshStore::GetSelectionSummary(uint32_t id) const { return Buffers.SelectionSummary.Get(Records.at(id).SelectionSummary)[0]; }

vec3 ComposeCornerNormal(const MeshStore &meshes, uint32_t id, CornerAttributeView<uint32_t> sectors, ElementAttributeView<NormalSector> normal_sectors, std::span<const uint8_t> sharpness, uint32_t mode, uint32_t ci, TriangleVertexView vertices, TriangleFaceView face_ids, const CornerNormalSources &sources) {
    const bool posed = sources.FirstNormalBlock != InvalidOffset;
    const auto posed_normal = [&](std::span<const uint32_t> places, uint32_t address) { return sources.PosedNormals[PosedIndex(places, sources.FirstNormalBlock, address)]; };
    const auto face = meshes.HandleAddress(id, MeshStore::ElementDomain::Face, ElementHandle{face_ids[ci / 3u]}).Value();
    if (mode == UniformFaceMode || (mode == uint32_t(CornerClassMode::Mixed) && sharpness[face])) {
        return posed ? posed_normal(sources.FacePlaces, face) : sources.FaceNormals[face];
    }
    const auto root = mode == uint32_t(CornerClassMode::Mixed) ? sectors.GetOr(ci, InvalidOffset) : InvalidOffset;
    if (root == InvalidOffset) {
        const auto v = meshes.HandleAddress(id, MeshStore::ElementDomain::Vertex, ElementHandle{vertices[ci]}).Value();
        return posed ? posed_normal(sources.VertexPlaces, v) : sources.VertexNormals[v];
    }
    return posed ? posed_normal(sources.CornerPlaces, meshes.HandleAddress(id, MeshStore::ElementDomain::Halfedge, ElementHandle{root}).Value()) : normal_sectors[root].Normal;
}

CornerNormalView MeshStore::GetCornerNormalView(uint32_t id) const {
    const auto &record = Records.at(id);
    return {
        .ClassMode = record.Classification,
        .CornerVertices = Buffers.FaceCorners.Buffer.GetSpan<uint32_t>(),
        .Vertices = Buffers.Vertices.Buffer.GetSpan<Vertex>(),
        .VertexNormals = Buffers.BaseVertexNormals.Buffer.GetSpan<vec3>(),
        .FaceNormals = Buffers.BaseFaceNormals.Buffer.GetSpan<vec3>(),
        .Connectivity = GetConnectivity(id),
        .FaceSharpness = Buffers.FaceSharpness.Buffer.GetSpan<uint8_t>(),
        .CornerSectors = Buffers.CornerSectors.View(record.CornerSectors),
        .NormalSectors = Buffers.NormalSectors.View(record.NormalSectors),
        .CustomNormals = Buffers.CustomNormals.View(record.CustomNormals),
    };
}

std::span<const vec3> MeshStore::GetCornerNormals(const Mesh &mesh) const {
    const auto id = mesh.GetStoreId();
    const auto &record = Records.at(id);
    static thread_local std::vector<vec3> corners;
    corners.resize(size_t{record.TriangleCount} * 3);
    const auto normals = GetCornerNormalView(id);
    const auto handles = GetTriangleCorners(id);
    for (uint32_t ci = 0; ci < corners.size(); ++ci) corners[ci] = normals[handles[ci]];
    return corners;
}

namespace {
SharpnessSummary LiveSharpness(uint32_t flags) {
    return {(flags & SelectionLiveSharp) != 0u, (flags & SelectionLiveSharp) != 0u && !(flags & SelectionLiveSmooth)};
}
} // namespace

SharpnessSummary MeshStore::GetEdgeSharpnessSummary(uint32_t id) const { return LiveSharpness(GetSelectionRoot(id, Element::Edge).Flags); }

namespace {
void WriteVertices(std::span<Vertex> dst, std::span<const vec3> positions) {
    for (uint32_t i = 0; i < positions.size(); ++i) dst[i] = {.Position = positions[i]};
}
} // namespace

void MeshStore::AllocateConnectivity(uint32_t id, uint32_t halfedge_count, uint32_t face_count, bool face_starts, std::span<const uint32_t> face_offsets, std::span<const std::array<uint32_t, 2>> wire_edges) {
    auto &record = WriteRecord(id);
    record.ConnectivityFaceStarts = face_starts;
    if (!record.FaceCorners) record.FaceCorners = Buffers.FaceCorners.Allocate(halfedge_count);
    if (!record.FaceData) record.FaceData = Buffers.FaceTriangles.Allocate(face_count);
    if (!record.EdgeData) record.EdgeData = Buffers.EdgeHalfedges.Allocate(halfedge_count);
    SyncMirrors();
    if (!wire_edges.empty()) {
        if (uint64_t(wire_edges.size()) * 2u + 3ull * face_count > halfedge_count) throw std::invalid_argument("Wire corners exceed connectivity allocation.");
        const auto corners = Buffers.FaceCorners.GetMutable(record.FaceCorners);
        const auto run = Buffers.FaceCorners.Dense(record.FaceCorners);
        const auto owners = Buffers.HalfedgeFaces.GetMutable(run), opposites = Buffers.OppositeHalfedges.GetMutable(run);
        const uint32_t wire_start = halfedge_count - 2u * uint32_t(wire_edges.size());
        for (uint32_t e = 0; e < wire_edges.size(); ++e) {
            const uint32_t h = wire_start + 2u * e;
            corners[h] = wire_edges[e][1];
            corners[h + 1u] = wire_edges[e][0];
            owners[h] = owners[h + 1u] = InvalidOffset;
            opposites[h] = h + 1u;
            opposites[h + 1u] = h;
        }
    }
    if (!face_starts || face_offsets.empty()) return;
    const auto faces = Buffers.FaceRanges.GetMutable(Buffers.FaceTriangles.Dense(record.FaceData));
    const uint32_t face_corners = halfedge_count - 2u * uint32_t(wire_edges.size());
    for (uint32_t f = 0; f < face_count; ++f) faces[f] = {face_offsets[f], f + 1 < face_count ? face_offsets[f + 1] : face_corners};
}

void MeshStore::FinishConnectivity(uint32_t id, uint32_t edge_count, uint32_t open_edges) {
    auto &record = WriteRecord(id);
    auto &edges = Buffers.EdgeHalfedges;
    // Count two paired corners per closed edge plus unpaired corners.
    record.UnpairedCorners = Buffers.FaceCorners.Count(record.FaceCorners) + 2u * open_edges - 2u * edge_count;
    ElementHandleRange allocated{.First = 0u, .Count = edges.Count(record.EdgeData)};
    const auto blocks = edges.Shrink(record.EdgeData, allocated, {}, edge_count);
    if (CreatedInStep(id)) ZeroFreeBlocks(Buffers, Domain::Edge, blocks);
}

MeshConnectivity MeshStore::GetConnectivity(uint32_t id) const {
    const auto &r = Records.at(id);
    return {
        .VertexTable = Buffers.Vertices.Entries(r.Vertices),
        .HalfedgeTable = Buffers.FaceCorners.Entries(r.FaceCorners),
        .EdgeTable = Buffers.EdgeHalfedges.Entries(r.EdgeData),
        .FaceTable = Buffers.FaceTriangles.Entries(r.FaceData),
        .VertexBlocks = Buffers.Vertices.Blocks.Buffer.GetSpan<MeshElementBlock>(),
        .HalfedgeBlocks = Buffers.FaceCorners.Blocks.Buffer.GetSpan<MeshElementBlock>(),
        .EdgeBlocks = Buffers.EdgeHalfedges.Blocks.Buffer.GetSpan<MeshElementBlock>(),
        .FaceBlocks = Buffers.FaceTriangles.Blocks.Buffer.GetSpan<MeshElementBlock>(),
        .VertexCount = Buffers.Vertices.Count(r.Vertices),
        .HalfedgeCount = Buffers.FaceCorners.Count(r.FaceCorners),
        .EdgeCount = Buffers.EdgeHalfedges.Count(r.EdgeData),
        .FaceCount = Buffers.FaceTriangles.Count(r.FaceData),
        .UnpairedCornerCount = r.UnpairedCorners,
        .OutgoingValues = Buffers.OutgoingHalfedges.Buffer.GetSpan<uint32_t>(),
        .OppositeValues = Buffers.OppositeHalfedges.Buffer.GetSpan<uint32_t>(),
        .HalfedgeEdgeValues = Buffers.HalfedgeEdges.Buffer.GetSpan<uint32_t>(),
        .HalfedgeFaceValues = Buffers.HalfedgeFaces.Buffer.GetSpan<uint32_t>(),
        .EdgeHalfedgeValues = Buffers.EdgeHalfedges.Buffer.GetSpan<uint32_t>(),
        .FaceRangeValues = Buffers.FaceRanges.Buffer.GetSpan<uvec2>(),
        .VertexCornerValues = Buffers.VertexCorners.Buffer.GetSpan<uvec2>(),
        .FanItems = Buffers.VertexFans.Items.Buffer.GetSpan<uvec2>(),
    };
}

void MeshStore::ReleaseBlockLists(uint32_t id) {
    ReleaseBlockLists(std::span{&id, 1u});
}

void MeshStore::ReleaseBlockLists(std::span<const uint32_t> ids) {
    const std::scoped_lock lock{BlockListLock};
    std::vector<Range> words;
    for (const auto id : ids) {
        if (id >= BlockListEntries.size()) continue;
        for (auto &entry : BlockListEntries[id]) {
            if (entry.Words.Count) words.push_back(entry.Words);
            entry = {};
        }
    }
    if (FrameReadsBlockLists) RetiredBlockLists.append_range(words);
    else BlockLists.Release(std::move(words));
}

void MeshStore::RetireBlockListWords(Range words) const {
    if (!words.Count) return;
    if (FrameReadsBlockLists) RetiredBlockLists.push_back(words);
    else BlockLists.Release(words);
}

void MeshStore::FrameSubmitted() {
    const std::scoped_lock lock{BlockListLock};
    FrameReadsBlockLists = true;
}

void MeshStore::FrameCompleted() {
    const std::scoped_lock lock{BlockListLock};
    FrameReadsBlockLists = false;
    BlockLists.Release(std::exchange(RetiredBlockLists, {}));
}

MeshStore::BlockList MeshStore::GetBlockList(uint32_t id, ElementDomain domain) const {
    const std::scoped_lock lock{BlockListLock};
    const auto set = DomainSet(Records.at(id), domain);
    if (BlockListEntries.size() < Records.size()) BlockListEntries.resize(Records.size());
    auto &entry = BlockListEntries[id][uint32_t(domain) - 1u];
    WithDomain(Buffers, domain, [&](const auto &arena) {
        const auto revision = set ? arena.Set(set).Revision : 0u;
        if (entry.Set == set && entry.Revision == revision) return;
        const auto membership = arena.Blocks.Buffer.template GetSpan<MeshElementBlock>();
        std::vector<uint32_t> blocks;
        for (const auto b : arena.Entries(set)) {
            if (b != InvalidOffset) blocks.push_back(b);
        }
        const auto count = uint32_t(blocks.size());
        RetireBlockListWords(entry.Words);
        entry.Words = BlockLists.Allocate(2u * count);
        const auto words = BlockLists.GetMutable(entry.Words);
        uint32_t live = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            words[i] = blocks[i];
            words[count + i] = live += membership[blocks[i]].Count;
        }
        entry.Set = set;
        entry.Revision = revision;
    });
    const auto count = entry.Words.Count / 2u;
    return {BlockLists.Get({entry.Words.Offset, count}), BlockLists.Get({entry.Words.Offset + count, count}), {BlockLists.Buffer.Slot, entry.Words.Offset}};
}

DomainBlocks BlocksOf(const MeshStore &meshes, uint32_t id, MeshStore::ElementDomain domain) {
    const auto list = meshes.GetBlockList(id, domain);
    return {list.Gpu, uint32_t(list.Blocks.size()), WithDomain(meshes.Arenas(), domain, [](const auto &arena) { return arena.Blocks.Buffer.Slot; })};
}

namespace {
template<typename T>
ElementView<T> LiveView(const MeshStore &store, const ElementArena<T> &arena, ElementSetRef set, uint32_t id, MeshStore::ElementDomain domain) {
    if (!set) return {};
    const auto &header = arena.Set(set);
    const auto values = arena.Buffer.template GetSpan<T>();
    if (header.Flags & 1u) return {values, arena.Dense(set).Offset, header.Count};
    const auto list = store.GetBlockList(id, domain);
    return {values, arena.Blocks.Buffer.template GetSpan<MeshElementBlock>(), list.Blocks, list.LivePrefix, header.Count};
}
} // namespace

ElementHandle MeshStore::LiveElementAt(uint32_t id, ElementDomain domain, uint32_t ordinal) const {
    const auto set = DomainSet(Records.at(id), domain);
    return WithDomain(Buffers, domain, [&](const auto &arena) {
        const auto view = LiveView(*this, arena, set, id, domain);
        if (ordinal >= view.size()) throw std::out_of_range("Live element ordinal.");
        return ElementHandle{view.Handle(ordinal)};
    });
}

uint32_t MeshStore::LiveElementOrdinal(uint32_t id, ElementDomain domain, ElementHandle handle) const {
    const auto set = DomainSet(Records.at(id), domain);
    return WithDomain(Buffers, domain, [&](const auto &arena) -> uint32_t {
        if (!arena.Contains(set, handle)) return InvalidOffset;
        if (arena.Set(set).Flags & 1u) return handle.Value;
        const auto entries = arena.Entries(set);
        const auto local = handle.Value / MeshElementBlockSize, offset = handle.Value % MeshElementBlockSize;
        const auto &live = arena.Blocks.Get({entries[local], 1u})[0].Live;
        const auto list = GetBlockList(id, domain);
        const auto membership = arena.Blocks.Buffer.template GetSpan<MeshElementBlock>();
        const auto at = uint32_t(std::ranges::lower_bound(list.Blocks, local, {}, [&](uint32_t block) { return membership[block].Local; }) - list.Blocks.begin());
        auto rank = at ? list.LivePrefix[at - 1u] : 0u;
        for (uint32_t word = 0u; word < offset / 32u; ++word) rank += std::popcount(live[word]);
        return rank + std::popcount(live[offset / 32u] & ((1u << (offset % 32u)) - 1u));
    });
}

ElementTables MeshStore::GetElementTables(uint32_t id) const {
    const auto &r = Records.at(id);
    return {
        .Vertices = Buffers.Vertices.TableRef(r.Vertices),
        .Halfedges = Buffers.FaceCorners.TableRef(r.FaceCorners),
        .Edges = Buffers.EdgeHalfedges.TableRef(r.EdgeData),
        .Faces = Buffers.FaceTriangles.TableRef(r.FaceData),
        .Triangles = Buffers.Triangles.TableRef(r.TriangleData),
    };
}

ConnectivityRef MeshStore::GetConnectivityRef(uint32_t id) const {
    return {
        .Tables = GetElementTables(id),
        .CornersSlot = Buffers.FaceCorners.Buffer.Slot,
        .OutgoingSlot = Buffers.OutgoingHalfedges.Buffer.Slot,
        .OppositesSlot = Buffers.OppositeHalfedges.Buffer.Slot,
        .HalfedgeEdgesSlot = Buffers.HalfedgeEdges.Buffer.Slot,
        .HalfedgeFacesSlot = Buffers.HalfedgeFaces.Buffer.Slot,
        .FaceRangesSlot = Buffers.FaceRanges.Buffer.Slot,
        .EdgesSlot = Buffers.EdgeHalfedges.Buffer.Slot,
        .VertexCornersSlot = Buffers.VertexCorners.Buffer.Slot,
        .FanItemsSlot = Buffers.VertexFans.Items.Buffer.Slot,
    };
}

TriangleCorners MeshStore::GetTriangleCorners(uint32_t id) const {
    const auto &record = Records.at(id);
    return {TriangleView(id), {}, Buffers.Triangles.Entries(record.TriangleData), Buffers.FaceCorners.Entries(record.FaceCorners)};
}

ElementView<uvec3> MeshStore::TriangleView(uint32_t id) const { return LiveView(*this, Buffers.Triangles, Records.at(id).TriangleData, id, ElementDomain::Triangle); }

uint32_t MeshStore::CreateMeshSource(const MeshData &data) {
    const auto vertices = Buffers.Vertices.Allocate(data.Positions.size());
    WriteVertices(Buffers.Vertices.GetMutable(vertices), data.Positions);
    const auto id = AcquireId({.Vertices = vertices, .Alive = true});
    SyncMirrors();
    ClearVertexRoots(Buffers, vertices);
    // Both face corners and loose-edge endpoints must exist before GPU welding remaps them.
    AllocateConnectivity(id, data.HalfedgeCount(), data.FaceCount(), !data.FaceOffsets.empty(), data.FaceOffsets, data.Edges);
    if (data.FaceCount() > 0) {
        std::ranges::copy(data.FaceCorners, Buffers.FaceCorners.GetMutable(Get(id).FaceCorners).begin());
        auto &record = WriteRecord(id);
        record.TriangleCount = uint32_t(data.FaceCorners.size()) - 2u * data.FaceCount();
        record.TriangleData = Buffers.Triangles.Allocate(record.TriangleCount);
    }
    return id;
}

bool MeshStore::DefineShape(uint32_t id, uint32_t target, uint32_t parent, std::string_view name, float weight, bool remove) {
    auto &r = WriteRecord(id);
    const uint32_t old = r.MorphTargetCount;
    auto &shapes = r.Shapes;
    const auto family = std::ranges::find_if(shapes, [&](const auto &s) { return s.Primary.Id == (parent ? parent : target); });
    std::array<std::pair<uint32_t, float>, 2> mix{};
    uint32_t n = 0;
    if (!target || (remove && family == shapes.end())) return false;
    if (parent) {
        if (family == shapes.end()) return false;
        auto &items = family->Inbetweens;
        const auto at = std::ranges::find(items, target, &ShapeLayer::Id);
        if (remove) {
            if (at == items.end()) return false;
            items.erase(at);
        } else {
            if (!family->CanInsert(weight, target)) return false;
            const bool insert = at == items.end();
            if (insert) family->Resolve(weight, [&](auto l, float w) { mix[n++] = {l, w}; });
            const bool normals = family->Primary.Normals || std::ranges::any_of(items, &ShapeLayer::Normals);
            if (insert) items.push_back({target, old, std::string{name}, weight, normals});
            else {
                at->Name = name;
                at->Weight = weight;
            }
            std::ranges::sort(items, {}, &ShapeLayer::Weight);
            if (!insert) return true;
        }
    } else if (remove) {
        r.DefaultMorphWeights.erase(r.DefaultMorphWeights.begin() + (family - shapes.begin()));
        shapes.erase(family);
    } else if (family != shapes.end()) {
        family->Primary.Name = name;
        return true;
    } else {
        shapes.push_back({{target, old, std::string{name}}, {}});
        r.DefaultMorphWeights.push_back(0.f);
    }
    r.NextShape = std::max(r.NextShape, target + 1);
    uint32_t count = old + 1;
    std::vector<uint32_t> mapping;
    if (remove) {
        // Compact surviving layers in physical order so the same blocks can be reused.
        mapping.resize(old, InvalidOffset);
        for (auto &s : shapes) s.EachLayer([&](auto &l) { mapping[l.Layer] = 0; });
        count = 0;
        for (auto &l : mapping)
            if (l != InvalidOffset) l = count++;
        for (auto &s : shapes) s.EachLayer([&](auto &l) { l.Layer = mapping[l.Layer]; });
    }
    auto &m = Buffers.Morph;
    const uint32_t blocks = TileCount(Buffers.Vertices.LiveBound(r.Vertices), MeshElementBlockSize);
    auto next = remove ? r.Morph : m.Values.Allocate(blocks * count);
    if (count && blocks) {
        const auto src = m.Values.Get(r.Morph);
        const auto dst = m.Values.GetMutable(next);
        for (uint32_t b = 0; b < blocks; ++b) {
            if (remove) {
                for (uint32_t i = 0; i < old; ++i)
                    if (mapping[i] != InvalidOffset) dst[b * count + mapping[i]] = src[b * old + i];
            } else {
                if (old) std::copy_n(src.begin() + b * old, old, dst.begin() + b * count);
                auto &out = dst[b * count + old];
                out.fill({});
                for (uint32_t k = 0; k < n; ++k) {
                    const auto &[l, w] = mix[k];
                    const auto &in = src[b * old + l];
                    for (uint32_t i = 0; i < MeshElementBlockSize; ++i) {
                        out[i].PositionDelta += w * in[i].PositionDelta;
                        out[i].NormalDelta += w * in[i].NormalDelta;
                    }
                }
            }
        }
    }
    if (remove) m.Values.Shrink(next, blocks * count);
    else m.Release(r.Morph);
    r.Morph = next;
    r.MorphTargetCount = count;
    return true;
}

void MeshStore::CreateDeformSource(uint32_t id, const std::optional<ArmatureDeformData> &deform, const std::optional<MorphTargetData> &morph) {
    auto &record = WriteRecord(id);
    const auto vertex_count = Buffers.Vertices.Count(record.Vertices);
    if (vertex_count == 0) return;
    if (deform) {
        record.SkinGroups = HeldGroups(*deform);
        Buffers.Skin.Initialize(record.Skin, vertex_count, {}, record.SkinGroups);
        const auto skin = Buffers.Skin.Values.Buffer.GetMutableSpan<BoneDeformVertex>({record.Skin.Offset * MeshElementBlockSize, record.Skin.Count * MeshElementBlockSize});
        for (uint32_t v = 0; v < vertex_count; ++v) {
            for (uint32_t g = 0; g < record.SkinGroups; ++g) {
                const auto i = deform->Joints.size() == deform->Groups ? g : size_t(v) * deform->Groups + g;
                skin[ElementAttribute<BoneDeformVertex>::Index({0u, 0u}, v, g, record.SkinGroups)] = {.Joints = deform->Joints[i], .Weights = deform->Weights[i]};
            }
        }
    }
    if (morph && morph->TargetCount > 0) {
        record.MorphTargetCount = morph->TargetCount;
        const bool has_normal_deltas = !morph->NormalDeltas.empty();
        Buffers.Morph.Initialize(record.Morph, vertex_count, {}, record.MorphTargetCount);
        const auto targets = Buffers.Morph.Values.Buffer.GetMutableSpan<MorphTargetVertex>({record.Morph.Offset * MeshElementBlockSize, record.Morph.Count * MeshElementBlockSize});
        for (const auto &layer : morph->Sparse)
            for (uint32_t i = 0; i < layer.Values.size(); ++i) {
                const auto v = layer.Indices.empty() ? i : uint32_t(layer.Indices[i]);
                targets[ElementAttribute<MorphTargetVertex>::Index({0u, 0u}, v, layer.Layer, record.MorphTargetCount)] = layer.Values[i];
            }
        if (!morph->PositionDeltas.empty())
            for (uint32_t l = 0; l < record.MorphTargetCount; ++l)
                for (uint32_t v = 0; v < vertex_count; ++v) {
                    const auto i = size_t(l) * vertex_count + v;
                    targets[ElementAttribute<MorphTargetVertex>::Index({0u, 0u}, v, l, record.MorphTargetCount)] = {morph->PositionDeltas[i], has_normal_deltas ? morph->NormalDeltas[i] : vec3{}};
                }
        record.Shapes = morph->Shapes;
        record.NextShape = record.MorphTargetCount + 1;
        if (record.Shapes.empty())
            for (uint32_t l = 0; l < record.MorphTargetCount; ++l)
                record.Shapes.push_back({{l + 1, l, std::format("Shape{}", l), 1, has_normal_deltas}, {}});
        record.DefaultMorphWeights = morph->DefaultWeights;
        record.DefaultMorphWeights.resize(record.Shapes.size(), 0.f);
    }
}

void MeshStore::SetCornerUvs(uint32_t id, std::span<const vec2> uvs) {
    auto &record = WriteRecord(id);
    const auto handles = Buffers.FaceCorners.Set(record.FaceCorners).BlockCount * MeshElementBlockSize;
    Buffers.CornerUvs[0].Initialize(record.CornerUvs[0], handles);
    record.CornerAttributes |= MeshAttributeBit_TexCoord0;
    std::ranges::copy(uvs, Buffers.CornerUvs[0].Edit(record.CornerUvs[0], {0u, handles}).begin());
}

std::span<BoneDeformVertex> MeshStore::CreateSkin(uint32_t id) {
    auto &record = WriteRecord(id);
    const auto handles = Buffers.Vertices.Set(record.Vertices).BlockCount * MeshElementBlockSize;
    record.SkinGroups = 1u;
    Buffers.Skin.Initialize(record.Skin, handles);
    return Buffers.Skin.Edit(record.Skin, {0u, handles});
}

void MeshStore::ShrinkMeshSource(uint32_t id, uint32_t welded_vertices) {
    auto &record = WriteRecord(id);
    const auto vertices = Buffers.Vertices.Dense(record.Vertices);
    const auto kept_blocks = std::max(1u, ElementArena<Vertex>::BlockCount(welded_vertices));
    Buffers.Skin.Values.Shrink(record.Skin, kept_blocks * record.SkinGroups);
    Buffers.Morph.Values.Shrink(record.Morph, kept_blocks * record.MorphTargetCount);
    ElementHandleRange allocated{.First = 0u, .Count = vertices.Count};
    const auto blocks = Buffers.Vertices.Shrink(record.Vertices, allocated, {}, welded_vertices);
    if (CreatedInStep(id)) ZeroFreeBlocks(Buffers, Domain::Vertex, blocks);
}

uint32_t MeshStore::AllocateVertexBuffer(std::span<const vec3> positions, std::span<const vec3> normals) {
    const auto vertices = Buffers.Vertices.Allocate(positions.size());
    WriteVertices(Buffers.Vertices.GetMutable(vertices), positions);
    const auto id = AcquireId({.Vertices = vertices, .PointNormalCount = uint32_t(normals.size()), .HasAuthoredNormals = !normals.empty(), .Alive = true});
    SyncMirrors();
    ClearVertexRoots(Buffers, vertices);
    // Skip outgoing halfedges for vertex-only buffers without connectivity.
    Buffers.Vertices.ForEachBlock(vertices, [&](uint32_t block, const auto &) {
        const Range range{block * MeshElementBlockSize, MeshElementBlockSize};
        Buffers.OutgoingHalfedges.CaptureWrite(range);
        std::ranges::fill(Buffers.OutgoingHalfedges.GetMutable(range), InvalidOffset);
    });
    InitializeVertexNormals(vertices, normals);
    return id;
}

void MeshStore::PlanCreate(const MeshData &data, const MeshPrimitives &primitives, uint32_t skin_groups, uint32_t morph_target_count, const MeshAttributes &attrs) {
    const uint32_t vertices = data.Positions.size();
    const uint32_t faces = data.FaceCount();
    const uint32_t halfedges = data.HalfedgeCount();
    const uint32_t triangles = uint32_t(data.FaceCorners.size()) - 2u * faces;
    PlanGeometry(vertices, faces, halfedges, triangles, attrs.PointData.size(), primitives.MaterialIndices.size(), bool(attrs.Colors0));
    const auto corner_blocks = ElementArena<uint32_t>::BlockCount(halfedges), vertex_blocks = ElementArena<uint32_t>::BlockCount(vertices);
    if (faces) {
        if (attrs.Tangents) Buffers.CornerTangents.Values.PlanAdditional(corner_blocks);
        const std::array uvs{&attrs.TexCoords0, &attrs.TexCoords1, &attrs.TexCoords2, &attrs.TexCoords3};
        for (uint32_t set = 0; set < uvs.size(); ++set) {
            if (*uvs[set]) Buffers.CornerUvs[set].Values.PlanAdditional(corner_blocks);
        }
    }
    if (skin_groups > 0) Buffers.Skin.Values.PlanAdditional(vertex_blocks * skin_groups);
    if (morph_target_count > 0) Buffers.Morph.Values.PlanAdditional(vertex_blocks * morph_target_count);
}

void MeshStore::PlanGeometry(uint32_t vertices, uint32_t faces, uint32_t halfedges, uint32_t triangles, uint32_t words, uint32_t materials, bool colors) {
    Buffers.Vertices.PlanAdditional(vertices);
    Buffers.PointData.PlanAdditional(words);
    Buffers.BaseVertexNormals.PlanAdditional(vertices);
    Buffers.FaceTriangles.PlanAdditional(faces);
    Buffers.FaceSharpness.PlanAdditional(faces);
    Buffers.BaseFaceNormals.PlanAdditional(faces);
    Buffers.Triangles.PlanAdditional(triangles);
    Buffers.FaceCorners.PlanAdditional(halfedges);
    Buffers.EdgeHalfedges.PlanAdditional(halfedges);
    Buffers.PrimitiveMaterials.PlanAdditional(materials);
    if (faces) {
        Buffers.FacePrimitives.Values.PlanAdditional(ElementArena<uint32_t>::BlockCount(faces));
        if (colors) Buffers.CornerColors.Values.PlanAdditional(ElementArena<uint32_t>::BlockCount(halfedges));
    } else {
        const auto blocks = ElementArena<uint32_t>::BlockCount(vertices);
        if (materials) Buffers.VertexPrimitives.Values.PlanAdditional(blocks);
        if (colors) Buffers.VertexColors.Values.PlanAdditional(blocks);
    }
}

static void GeneratedAttributes(const MeshStore &store, uint32_t source, auto &&visit) {
    store.ForEachNamedAttribute(source, [&](uint32_t index, const NamedAttribute &entry) {
        if (entry.Domain == AttributeDomain::Vertex && !entry.NameView().starts_with('.')) visit(index, entry);
    });
}

void MeshStore::PlanGenerated(uint32_t source, const GeneratedMesh &m, bool copies) {
    PlanGeometry(m.Vertices, m.Faces, 4 * m.Faces, 2 * m.Faces, m.Points.Words, m.Materials, m.Colors);
    if (!m.Vertices) return;
    const auto blocks = ElementArena<uint32_t>::BlockCount(m.Vertices);
    const auto plan = [&](AttributeType type) { WithAttributeValues(Buffers.Named, type, [&](auto &values) { values.PlanAdditional(blocks); }); };
    GeneratedAttributes(*this, source, [&](uint32_t, const NamedAttribute &entry) { plan(entry.Type); });
    if (copies) plan(AttributeType::Bool);
}

Range MeshStore::AllocatePointData(uint32_t id, const PointLayout &layout) {
    auto &range = WriteRecord(id).PointData;
    const auto old = range;
    range = Buffers.PointData.Allocate(layout.Words);
    Buffers.PointData.CaptureWrite(range);
    std::memcpy(Buffers.PointData.GetMutable({range.Offset, PointHeaderWords}).data(), &layout.Geometry, sizeof(PointGeometry));
    return old;
}

// Allocate final dense ranges. The generating pass fills vertices, quad corners and layers before connectivity.
uint32_t MeshStore::CreateGenerated(uint32_t source, const GeneratedMesh &m, std::vector<TopologyAttribute> &attributes) {
    const auto id = AcquireId({.Vertices = Buffers.Vertices.Allocate(m.Vertices), .Alive = true});
    SyncMirrors();
    auto &r = WriteRecord(id);
    const auto v = Buffers.Vertices.Dense(r.Vertices);
    Buffers.Vertices.Buffer.CaptureWrite(uint64_t(v.Offset) * sizeof(Vertex), uint64_t(v.Count) * sizeof(Vertex));
    Buffers.VertexCorners.CaptureWrite(v);
    Buffers.BaseVertexNormals.CaptureWrite(v);
    const auto layer = [](auto &arena, Range &range, uint32_t n) {
        arena.Cover(range, ElementArena<uint32_t>::BlockCount(n));
        arena.Values.CaptureWrite(range);
    };
    if (m.Points.Words) AllocatePointData(id, m.Points);
    if (m.Faces) {
        AllocateConnectivity(id, 4 * m.Faces, m.Faces, true);
        r.TriangleCount = 2 * m.Faces;
        r.TriangleData = Buffers.Triangles.Allocate(r.TriangleCount);
        (void)Buffers.FaceCorners.GetMutable(r.FaceCorners);
        Buffers.FaceRanges.CaptureWrite(Buffers.FaceTriangles.Dense(r.FaceData));
        if (m.Colors) {
            r.CornerAttributes |= MeshAttributeBit_Color0;
            layer(Buffers.CornerColors, r.CornerColors, 4 * m.Faces);
        }
    } else {
        if (m.Colors) {
            r.VertexAttributes |= MeshAttributeBit_Color0;
            layer(Buffers.VertexColors, r.VertexColors, m.Vertices);
        }
        Buffers.OutgoingHalfedges.CaptureWrite(v);
    }
    if (m.Materials) {
        r.PrimitiveMaterials = Buffers.PrimitiveMaterials.Allocate(m.Materials);
        const auto materials = Buffers.PrimitiveMaterials.Get(Get(source).PrimitiveMaterials);
        auto out = Buffers.PrimitiveMaterials.GetMutable(r.PrimitiveMaterials);
        if (materials.empty()) out[0] = 0;
        else std::ranges::copy(materials, out.begin());
        if (m.Faces) layer(Buffers.FacePrimitives, r.FacePrimitives, m.Faces);
        else layer(Buffers.VertexPrimitives, r.VertexPrimitives, m.Vertices);
        r.FacePrimitivesReady = m.Faces != 0;
        r.VertexPrimitivesReady = !m.Faces;
    }
    // Metal overwrites every live value. Clear only the padding in the last block.
    const auto blocks = ElementArena<uint32_t>::BlockCount(m.Vertices);
    GeneratedAttributes(*this, source, [&](uint32_t index, const NamedAttribute &entry) {
        auto out = entry.WithStorage(id);
        WithAttributeValues(Buffers.Named, out.Type, [&](auto &values) {
            out.Values = values.Allocate(blocks);
            values.CaptureWrite(out.Values);
            if (m.Vertices % MeshElementBlockSize) values.GetMutable({out.Values.Offset + blocks - 1, 1})[0] = {};
        });
        const auto type = out.Type;
        const auto dest = AcquireAttribute(std::move(out));
        attributes.push_back({type, AttributeRef(index), AttributeRef(dest)});
    });
    Unshaded.push_back(id);
    return id;
}

void MeshStore::PlanClone(const Mesh &mesh) {
    const auto &record = Records.at(mesh.GetStoreId());
    ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&ranges) {
        const auto *allocation = ranges(record);
        if (!allocation || info.Mirror) return;
        if constexpr (std::same_as<std::remove_cvref_t<decltype(*allocation)>, Range>) arena.PlanAdditional(allocation->Count);
        else if (*allocation) {
            WithDomain(Buffers, info.Elements, [&](const auto &owner) {
                arena.PlanAdditional(owner.Set(*allocation).BlockCount * MeshElementBlockSize);
            });
        }
    });
}

uint64_t MeshStore::RecordWords(TopologyCounts counts) const {
    uint64_t words = 0u;
    ForEachArena(Buffers, [&](const auto &arena, const ArenaInfo &info, auto &&) {
        const uint32_t elements = info.Elements == Domain::Vertex ? counts.Vertices :
            info.Elements == Domain::Face                         ? counts.Faces :
            info.Elements == Domain::None                         ? 0u :
                                                                    counts.Halfedges;
        const uint64_t blocks = ElementArena<uint32_t>::BlockCount(elements);
        words += (info.BlockIndexed ? blocks : blocks * MeshElementBlockSize) * sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>) / sizeof(uint32_t);
    });
    return words;
}

void MeshStore::CommitReserves() {
    ForEachArena(Buffers, [](auto &arena, const ArenaInfo &, auto &&) { arena.CommitPlanned(); });
    // Preallocate mirrors to the owner's reserved capacity to avoid mapping pages during allocation.
    ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&) {
        if (!info.Mirror || info.Elements == Domain::None) return;
        WithDomain(Buffers, info.Elements, [&](const auto &owner) {
            const uint64_t elements = owner.Buffer.Contents().size() / sizeof(ArenaValue<std::remove_cvref_t<decltype(owner)>>);
            arena.Buffer.Reserve((info.BlockIndexed ? elements / MeshElementBlockSize : elements) * sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>));
        });
    });
}

MeshStore::LayerChanges MeshStore::SetMeshLayers(uint32_t id, const MeshData &data, const MeshAttributes &attrs, const MeshPrimitives &primitives, const CornerLayers &layers, bool has_authored_normals) {
    const profile::CpuScope scope{"CreateMesh"};
    const uint32_t face_count = data.FaceCount();

    auto &record = WriteRecord(id);
    record.Interpolation = attrs.Interpolation;
    const bool refresh = record.FacePrimitivesReady;
    const bool shade = !refresh || record.HasAuthoredNormals || has_authored_normals || attrs.Shading.has_value();
    bool changed = shade;
    if (shade) Unshaded.push_back(id);
    if (refresh && record.CustomNormals.Count) {
        Buffers.CustomNormals.Release(record.CustomNormals);
        record.CornerAttributes &= ~MeshAttributeBit_Normal;
    }
    record.HasAuthoredNormals = has_authored_normals || attrs.Normals.has_value();
    if (!attrs.PointData.empty()) record.PointData = Buffers.PointData.Allocate(std::span{attrs.PointData});
    if (!refresh) {
        const auto normals = attrs.Normals ? std::span<const vec3>{attrs.Normals->Values} : std::span<const vec3>{};
        record.PointNormalCount = uint32_t(normals.size());
        InitializeVertexNormals(record.Vertices, normals);
    }

    const auto write_primitive_tables = [&](uint32_t primitive_count) {
        record.FacePrimitivesReady = face_count != 0u;
        record.VertexPrimitivesReady = face_count == 0u;
        auto &attributes = face_count ? Buffers.FacePrimitives : Buffers.VertexPrimitives;
        auto &range = face_count ? record.FacePrimitives : record.VertexPrimitives;
        const auto &indices = primitives.ElementPrimitiveIndices;
        if (refresh) {
            const auto previous = attributes.View(range).Values.first(face_count);
            if (indices.empty() ? std::ranges::any_of(previous, [](auto i) { return i != 0; }) : !std::ranges::equal(previous, indices)) {
                changed = true;
                attributes.Initialize(range, face_count, indices);
            }
            return;
        }
        attributes.Initialize(range, face_count ? face_count : Buffers.Vertices.Count(record.Vertices), indices);

        record.PrimitiveMaterials = Buffers.PrimitiveMaterials.Allocate(primitive_count);
        const auto pm_span = Buffers.PrimitiveMaterials.GetMutable(record.PrimitiveMaterials);
        if (!primitives.MaterialIndices.empty()) std::ranges::copy(primitives.MaterialIndices, pm_span.begin());
        else std::ranges::fill(pm_span, 0u);
    };

    if (face_count > 0) {
        const auto corners = Buffers.FaceCorners.Count(record.FaceCorners);
        const auto update = [&](auto &arena, Range &range, const auto &values, uint32_t bit) {
            if (values.empty()) {
                if (range.Count) {
                    changed = true;
                    arena.Release(range);
                }
                record.CornerAttributes &= ~bit;
            } else {
                record.CornerAttributes |= bit;
                if (!range.Count || !std::ranges::equal(arena.View(range).Values.first(corners), values)) {
                    changed = true;
                    arena.Initialize(range, corners, values);
                }
            }
        };
        update(Buffers.CornerTangents, record.CornerTangents, layers.Tangents, MeshAttributeBit_Tangent);
        update(Buffers.CornerColors, record.CornerColors, layers.Colors, MeshAttributeBit_Color0);
        for (uint32_t set = 0; set < layers.Uvs.size(); ++set)
            update(Buffers.CornerUvs[set], record.CornerUvs[set], layers.Uvs[set], MeshAttributeBit_TexCoord0 << set);
    }
    // Keep unoccupied material slots for later animation samples.
    if (face_count || !primitives.ElementPrimitiveIndices.empty() || !primitives.MaterialIndices.empty())
        write_primitive_tables(std::max(1u, uint32_t(primitives.MaterialIndices.size())));

    if (face_count == 0 && attrs.Colors0) {
        record.VertexAttributes |= MeshAttributeBit_Color0;
        Buffers.VertexColors.Initialize(record.VertexColors, Buffers.Vertices.Count(record.Vertices), attrs.Colors0->Values);
    }

    if (shade) {
        std::ranges::fill(Buffers.FaceSharpness.GetMutable(Buffers.FaceTriangles.Dense(record.FaceData)), uint8_t{0});
        std::ranges::fill(Buffers.EdgeSharpness.GetMutable(Buffers.EdgeHalfedges.Dense(record.EdgeData)), uint8_t{0});
    }
    return {shade, changed};
}

uint32_t MeshStore::BeginTopologyOutput(uint32_t source, std::span<const uint32_t> materials) {
    const auto &src = Records.at(source);
    Record record{
        .CornerAttributes = src.CornerAttributes,
        .VertexAttributes = src.VertexAttributes,
        .Interpolation = src.Interpolation,
        .SubdivisionLevel = src.SubdivisionLevel,
        .PrimitiveMaterials = Buffers.PrimitiveMaterials.Allocate(uint32_t(materials.size())),
        .FacePrimitivesReady = true,
        .SelectionSummary = Buffers.SelectionSummary.Allocate(1),
        .ConnectivityFaceStarts = true,
        .SkinGroups = src.SkinGroups,
        .CageDeform = src.CageDeform,
        .MorphTargetCount = src.MorphTargetCount,
        .HasAuthoredNormals = src.HasAuthoredNormals,
        .DefaultMorphWeights = src.DefaultMorphWeights,
        .Shapes = src.Shapes,
        .NextShape = src.NextShape,
        .Alive = true,
    };
    std::ranges::copy(materials, Buffers.PrimitiveMaterials.GetMutable(record.PrimitiveMaterials).begin());
    std::vector<NamedAttribute> attributes;
    const auto add = [&](uint32_t, const NamedAttribute &entry) { attributes.push_back(entry.WithStorage()); };
    ForEachNamedAttribute(source, add);
    const auto id = AcquireId(std::move(record));
    WriteSelectionSummary(id) = {};
    for (auto &attribute : attributes) {
        attribute.Record = id;
        AcquireAttribute(std::move(attribute));
    }
    return id;
}

// Pack the live fan lists of `runs` into one allocation for all copies and write the first copy's roots.
static Range CopyFans(MeshArenas &a, CloneCopies &copies, uint32_t n, std::span<const CopyRun> runs) {
    const auto roots = a.VertexCorners.Buffer.GetSpan<uvec2>();
    const auto blocks = a.Vertices.Blocks.Buffer.GetSpan<MeshElementBlock>();
    const auto items_of = [&](uint32_t address) { return blocks[address / MeshElementBlockSize].Live[address % MeshElementBlockSize / 32u] >> (address % 32u) & 1u ? roots[address].y : 0u; };
    std::vector<Range> lists;
    for (const auto [from, to, count] : runs) {
        for (auto v = from; v < from + count; ++v) AppendRange(lists, {roots[v].x, items_of(v)});
    }
    uint64_t items = 0u;
    for (const auto list : lists) items += list.Count;
    if (items > (InvalidOffset - 1u) / n) throw std::length_error("Copied fan items exceed their address space.");
    auto &arena = a.VertexFans.Items;
    const auto fans = arena.Allocate(uint32_t(items * n));
    arena.CaptureWrite(fans);
    auto next = fans.Offset;
    for (const auto list : lists) {
        copies.Copy(arena.Buffer, {.Source = uint64_t(list.Offset) * sizeof(uvec2), .Destination = uint64_t(next) * sizeof(uvec2), .Bytes = uint64_t(list.Count) * sizeof(uvec2), .Step = items * sizeof(uvec2), .Copies = n});
        next += list.Count;
    }
    next = fans.Offset;
    for (const auto [from, to, count] : runs) {
        const auto written = a.VertexCorners.GetMutable({to, count});
        for (uint32_t i = 0u; i < count; ++i) {
            const auto held = items_of(from + i);
            written[i] = {held ? next : InvalidOffset, held};
            next += held;
        }
    }
    return fans;
}

std::vector<uint32_t> MeshStore::CloneMeshes(CloneCopies &copies, std::span<const uint32_t> source_ids, bool render) {
    const profile::CpuScope scope{"CloneMeshes"};
    std::vector<uint32_t> ids;
    BlockPairs pairs;
    ids.reserve(source_ids.size());
    // Allocate the entire batch before encoding copies because arena growth can relocate either side.
    for (const auto src_id : source_ids) {
        Record copy{Records.at(src_id)};
        ResetRender(copy);
        const auto id = AcquireId(std::move(copy));
        DerivedRecords[id] = DerivedRecords.at(src_id);
        DerivedRecords[id].NormalRevision = ++NextNormalRevision;
        DerivedRecords[id].CreatedStep = Step;
        const auto &src = Records[src_id];
        auto &dst = Records[id];
        ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&ranges) {
            const auto *from = ranges(src);
            if (!from || info.Mirror || (!render && info.RenderRange)) return;
            auto *to = ranges(dst); // NOLINT(misc-const-correctness)
            using Allocation = std::remove_cvref_t<decltype(*from)>;
            if constexpr (requires { { arena.CloneMembership(*from) } -> std::same_as<Allocation>; }) *to = arena.CloneMembership(*from);
            else if constexpr (requires { { arena.Allocate(from->Count) } -> std::same_as<Allocation>; }) *to = arena.Allocate(from->Count);
        });
        ids.push_back(id);
    }
    SyncMirrors();
    for (uint32_t i = 0u; i < ids.size(); ++i) {
        const auto &src = Records[source_ids[i]];
        PairBlocks(pairs, Buffers, Records[ids[i]], [&](const auto &arena, Domain domain) { return arena.Entries(DomainSet(src, domain)); });
        ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&ranges) {
            const auto *from = ranges(src);
            using Allocation = std::remove_cvref_t<decltype(*from)>;
            constexpr auto stride = sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>);
            if constexpr (std::same_as<Allocation, ElementSetRef>) {
                if (!src.PointData.Count && &arena.Buffer == &Buffers.VertexCorners.Buffer) return;
                ForEachPairRun(pairs[uint32_t(info.Elements)], [&](uint32_t a, uint32_t b, uint32_t n) { CaptureCopy(copies, arena.Buffer, MeshElementBlockSize * stride, a, b, n); });
            } else if constexpr (std::same_as<Allocation, Range>) {
                if (const auto *to = ranges(Records[ids[i]]); from && to->Count) {
                    if (from == &src.PointData) {
                        // The scheduler reads the header before submission. Payload readers follow the clone on the chain.
                        constexpr uint32_t header = PointHeaderWords;
                        std::ranges::copy(Buffers.PointData.Get({from->Offset, header}), Buffers.PointData.GetMutable({to->Offset, header}).begin());
                        if (from->Count > header) CaptureCopy(copies, arena.Buffer, 4u, from->Offset + header, to->Offset + header, from->Count - header);
                    } else CaptureCopy(copies, arena.Buffer, stride, from->Offset, to->Offset, from->Count);
                }
            }
        });
        std::vector<uint32_t> attributes;
        ForEachNamedAttribute(source_ids[i], [&](uint32_t attribute, const NamedAttribute &) { attributes.push_back(attribute); });
        for (const auto attribute : attributes) {
            const auto entry = NamedAttributes[attribute];
            const auto values = WithAttributeValues(Buffers.Named, entry.Type, [&](auto &arena) {
                const auto range = arena.Allocate(entry.Values.Count);
                if (range.Count) CaptureCopy(copies, arena.Buffer, sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>), entry.Values.Offset, range.Offset, range.Count);
                return range;
            });
            AcquireAttribute(entry.WithStorage(ids[i], values));
        }
        for (const auto domain : SelectionDomains) {
            ForEachPairRun(pairs[uint32_t(domain)], [&](uint32_t from, uint32_t to, uint32_t count) {
                CaptureCopy(copies, SelectionArena(Buffers, domain).Buffer, sizeof(SelectionBlock), from, to, count);
                CaptureCopy(copies, HiddenArena(Buffers, domain).Buffer, sizeof(SelectionBlock), from, to, count);
                CaptureCopy(copies, AggregateArena(Buffers, domain).Buffer, sizeof(SelectionAggregate), from, to, count);
            });
        }
        if (const auto &vertices = pairs[uint32_t(Domain::Vertex)]; !src.PointData.Count && !vertices.empty()) {
            std::vector<uvec2> released;
            std::vector<CopyRun> runs;
            ForEachPairRun(vertices, [&](uint32_t from, uint32_t to, uint32_t count) {
                runs.push_back({from * MeshElementBlockSize, to * MeshElementBlockSize, count * MeshElementBlockSize});
                for (const auto root : Buffers.VertexCorners.Get({to * MeshElementBlockSize, count * MeshElementBlockSize}))
                    if (root.y) released.push_back(root);
            });
            Buffers.VertexFans.Release(released);
            CopyFans(Buffers, copies, 1u, runs);
        }
        auto &derived = DerivedRecords[ids[i]];
        if (derived.SelectionBaselineElement != Element::None) {
            const auto domain = SelectionDomain(derived.SelectionBaselineElement);
            WithDomain(Buffers, domain, [&](const auto &arena) {
                const auto owner = DomainSet(src, domain).Index;
                const auto to = arena.Entries(DomainSet(Records[ids[i]], domain));
                std::erase_if(derived.SelectionBaseline, [&](const auto &entry) { return arena.Blocks.Get({entry.first, 1u})[0].Owner != owner; });
                for (auto &[block, words] : derived.SelectionBaseline) block = to[arena.Blocks.Get({block, 1u})[0].Local];
            });
            std::ranges::sort(derived.SelectionBaseline, {}, &std::pair<uint32_t, SelectionBlock>::first);
        }
    }
    if (render) CloneRenderRecords(copies, source_ids, ids);
    return ids;
}

void MeshStore::ResetEditState(state::Registry &r, mtl::ComputeChain &chain, uint32_t id, uint32_t source) {
    SelectionUpdate update{.StoreId = id};
    BlockPairs pairs;
    PairBlocks(pairs, Buffers, Records[id], [&](const auto &arena, Domain domain) { return arena.Entries(DomainSet(Records[source], domain)); });
    for (uint32_t s = 0u; s < SelectionDomains.size(); ++s) {
        auto &paired = pairs[uint32_t(SelectionDomains[s])];
        std::ranges::sort(paired, {}, &uvec2::y);
        const auto selection = SelectionArena(Buffers, SelectionDomains[s]).Buffer.GetSpan<SelectionBlock>();
        const auto hidden = HiddenArena(Buffers, SelectionDomains[s]).Buffer.GetSpan<SelectionBlock>();
        std::vector<uint32_t> selected, shown;
        for (const auto [from, to] : paired) {
            if (selection[to] != SelectionBlock{}) selected.push_back(to);
            if (hidden[to] != hidden[from]) shown.push_back(to);
        }
        EditSelectionBlocks(SelectionElements[s], selected, [](uint32_t, auto &words) { words = {}; });
        EditHiddenBlocks(SelectionElements[s], shown, [&](uint32_t block, auto &words) {
            words = hidden[std::ranges::lower_bound(paired, block, {}, &uvec2::y)->x];
        });
        std::ranges::set_union(selected, shown, std::back_inserter(update.Blocks[s]));
    }
    if (Records.at(id).SelectionSummary.Count) UpdateSelection(r, chain, std::array{update});
}

void MeshStore::SelectMasks(state::Registry &r, mtl::ComputeChain &chain, uint32_t id, const GeometryMasks &masks) {
    SelectionUpdate update{.StoreId = id};
    for (uint32_t s = 0u; s < SelectionDomains.size(); ++s) {
        const auto from = masks.Get(SelectionElements[s]);
        const auto selection = SelectionArena(Buffers, SelectionDomains[s]).Buffer.GetSpan<SelectionBlock>();
        const auto members = WithDomain(Buffers, SelectionDomains[s], [](const auto &arena) { return arena.Blocks.Buffer.template GetSpan<MeshElementBlock>(); });
        const auto mask = [&](uint32_t block) {
            auto words = from.Arena->Get({from.First + block, 1u})[0];
            for (uint32_t w = 0u; w < MeshElementBlockWords; ++w) words[w] &= members[block].Live[w];
            return words;
        };
        for (const auto block : GetBlockList(id, SelectionDomains[s]).Blocks) {
            if (selection[block] != mask(block)) update.Blocks[s].push_back(block);
        }
        EditSelectionBlocks(SelectionElements[s], update.Blocks[s], [&](uint32_t block, auto &words) { words = mask(block); });
    }
    if (Records.at(id).SelectionSummary.Count && std::ranges::any_of(update.Blocks, [](const auto &blocks) { return !blocks.empty(); })) UpdateSelection(r, chain, std::array{update});
}

namespace {
// Concatenate membership, selection and boolean attributes directly from their source blocks.
void AppendBits(std::span<uint32_t> to, uint32_t first, uint32_t bound, uint32_t copies, std::span<const uint32_t> entries, auto &&read) {
    for (uint32_t local = 0; local * MeshElementBlockSize < bound; ++local) {
        if (entries[local] == InvalidOffset) continue;
        const auto bits = read(local, entries[local]);
        const uint32_t start = local * MeshElementBlockSize, n = std::min(MeshElementBlockSize, bound - start);
        for (uint32_t c = 0; c < copies; ++c) {
            const uint64_t at = first + uint64_t(c) * bound + start;
            const auto shift = at % 32;
            for (uint32_t i = 0; i * 32 < n; ++i) {
                const uint32_t valid = std::min(32u, n - i * 32);
                const auto value = bits[i] & (~0u >> (32 - valid));
                to[at / 32 + i] |= value << shift;
                if (shift && value >> (32 - shift)) to[at / 32 + i + 1] |= value >> (32 - shift);
            }
        }
    }
}

// Write each destination block from `first` on and keep the earlier bits of its block. `block_of` maps a local block to its arena block.
void AppendMask(auto &arena, auto &&block_of, uint32_t first, uint32_t bound, uint32_t copies, std::span<const uint32_t> entries, auto &&read) {
    const auto start = first / MeshElementBlockSize, slot = first % MeshElementBlockSize, end = TileCount(first + bound * copies, MeshElementBlockSize);
    std::vector<uint32_t> bits(size_t(end - start) * MeshElementBlockWords);
    std::vector<Range> runs;
    for (auto local = start; local < end; ++local) AppendRange(runs, {block_of(local), 1u});
    if (slot) {
        const auto held = arena.Get({runs.front().Offset, 1u})[0];
        std::copy_n(held.begin(), slot / 32u, bits.begin());
        bits[slot / 32u] = held[slot / 32u] & ((1u << slot % 32u) - 1u);
    }
    AppendBits(bits, slot, bound, copies, entries, read);
    auto next = std::as_bytes(std::span{bits});
    for (const auto run : runs) {
        const auto to = std::as_writable_bytes(arena.GetMutable(run));
        std::ranges::copy(next.first(to.size()), to.begin());
        next = next.subspan(to.size());
    }
}
} // namespace

// Joined records share one basis and interpolation rule per field. Expand constants
// only as far as necessary and keep the source control order used by PlaceCopies.
static std::optional<PointLayout> JoinPoints(const MeshStore &store, std::span<const ConcatPart> parts) {
    const auto shape = [&](const ConcatPart &p) { return store.Points(p.StoreId); };
    const auto first = shape(parts.front());
    if (!first) {
        if (std::ranges::any_of(parts.subspan(1), [&](auto &p) { return store.Get(p.StoreId).PointData.Count != 0; })) return {};
        return PointLayout{.Words = 0};
    }
    const bool points = first->Basis == PointBasis::Points;
    PointLayout layout;
    auto &out = layout.Geometry;
    out.Basis = first->Basis;
    out.Wrap = first->Wrap;
    bool identified = false;
    for (const auto &part : parts) {
        const auto v = shape(part);
        if (!v || v->Basis != out.Basis || v->Wrap != out.Wrap || bool(v->Orientation.Offset) != bool(first->Orientation.Offset)) return {};
        if (uint64_t(v->Controls) * part.Copies > UINT32_MAX - out.Controls) return {};
        out.Controls += v->Controls * part.Copies;
        out.Curves += v->Curves * part.Copies;
        identified |= bool(v->Ids);
    }
    bool compatible = true;
    layout.Pack(identified, [&](auto member) -> std::optional<PointDomain> {
        std::optional<PointDomain> domain;
        for (const auto &p : parts) {
            const auto f = (*shape(p)).*member;
            if (!f.Offset) continue;
            if (points) return PointDomain::Vertex;
            if (!domain) domain = PointDomain::Uniform;
            if (f.Domain == PointDomain::Constant || f.Domain == PointDomain::Uniform) continue;
            if (*domain != PointDomain::Uniform && *domain != f.Domain) compatible = false;
            domain = f.Domain;
        }
        return domain;
    });
    if (!compatible) return {};
    return layout;
}

void MeshStore::RebindPrimitiveMaterials(const Record &record) {
    auto &primitives = Buffers.Render.Primitives;
    primitives.ForEach(record.PrimitiveData, [&](ElementHandle, ElementAddress address) {
        primitives.GetMutable({address.Value(), 1u})[0].PrimitiveMaterialOffset = OffsetOrInvalid(record.PrimitiveMaterials);
    });
}

std::vector<Range> MeshStore::CopyAppendedPositions(const MeshPipelines &pipelines, mtl::ComputeChain &chain, std::span<const ConcatPart> parts) {
    auto &vertices = Buffers.Vertices;
    const auto set = [&](const ConcatPart &part) { return Records.at(part.StoreId).Vertices; };
    auto first = vertices.LiveBound(set(parts.front()));
    for (const auto &part : parts.subspan(1u)) first -= vertices.LiveBound(set(part));
    std::vector<Range> written;
    CloneCopies copies;
    for (const auto &part : parts.subspan(1u)) {
        const auto bound = vertices.LiveBound(set(part));
        for (const auto [from, to, count] : CopyRuns(vertices.Entries(set(part)), vertices.Entries(set(parts.front())), first, bound)) {
            CaptureCopy(copies, vertices.Buffer, sizeof(Vertex), from, to, count);
            AppendRange(written, {to, count});
        }
        first += bound;
    }
    copies.Encode(chain, pipelines);
    return written;
}

std::vector<uint32_t> MeshStore::Concatenate(state::Registry &r, mtl::ComputeChain &chain, std::span<const std::vector<ConcatPart>> concatenations, bool append) {
    const profile::CpuScope scope{"Concatenate"};
    // Track handle bounds and first destination handles by domain, plus the primitive offset and stride between copies.
    struct Placed {
        std::array<uint32_t, 6> Bound{}, First{};
        uint32_t PrimitiveBase{}, PrimitiveStep{};
        bool Tabled{};
    };
    struct Output {
        uint32_t Id;
        bool Appends{}; // The first part is the destination
        std::vector<Placed> Parts;
        std::array<uint32_t, 6> Kept{}, Total{}; // Handle bounds of the destination before and after
        std::vector<uint32_t> Entries; // Each layer's entries per handle, in ForEachLayer order
    };
    std::vector<Output> outputs;
    std::vector<PointPart> point_parts;
    std::vector<PointEdit> ids;
    std::vector<Range> ranks;
    outputs.reserve(concatenations.size());
    for (const auto &parts : concatenations) {
        const auto point_data = JoinPoints(*this, parts);
        if (!point_data) {
            outputs.push_back({InvalidOffset});
            continue;
        }
        const auto &first = Records.at(parts.front().StoreId);
        const bool appends = append && !point_data->Words;
        Record record{first};
        if (!appends) ResetRender(record);
        for (const auto &part : parts | std::views::drop(1)) {
            const auto &src = Records.at(part.StoreId);
            for (uint32_t i = 0; i < record.Interpolation.size(); ++i) {
                const auto bit = i < 4 ? MeshAttributeBit_TexCoord0 << i : uint32_t(MeshAttributeBit_Color0);
                if (!(src.CornerAttributes & bit)) continue;
                if (!(record.CornerAttributes & bit)) record.Interpolation[i] = src.Interpolation[i];
                else if (record.Interpolation[i] != src.Interpolation[i]) record.Interpolation[i] = SurfaceInterpolation::Automatic;
            }
            record.CornerAttributes |= src.CornerAttributes;
            record.VertexAttributes |= src.VertexAttributes;
            record.FacePrimitivesReady |= src.FacePrimitivesReady;
            record.VertexPrimitivesReady |= src.VertexPrimitivesReady;
            record.ConnectivityFaceStarts |= src.ConnectivityFaceStarts;
            record.HasAuthoredNormals |= src.HasAuthoredNormals;
        }
        Output output{.Appends = appends};
        std::array<bool, 6> present{};
        record.UnpairedCorners = record.TriangleCount = 0u;
        for (const auto &part : parts) {
            const auto &src = Records[part.StoreId];
            // Parts share no elements, so each keeps its corner classes. Only triangles are classified.
            if (src.TriangleCount && !record.TriangleCount) record.Classification = src.Classification;
            else if (src.TriangleCount && record.Classification != src.Classification) record.Classification = uint32_t(CornerClassMode::Mixed);
            record.TriangleCount += src.TriangleCount * part.Copies;
            record.UnpairedCorners += src.UnpairedCorners * part.Copies;
            auto &placed = output.Parts.emplace_back();
            for (const auto domain : ElementDomains) {
                WithDomain(Buffers, domain, [&](const auto &arena) {
                    const auto d = uint32_t(domain);
                    const auto set = DomainSet(src, domain);
                    present[d] = present[d] || bool(set);
                    placed.Bound[d] = arena.LiveBound(set);
                    placed.First[d] = output.Total[d];
                    output.Total[d] += placed.Bound[d] * part.Copies;
                });
            }
        }
        // No flag records the presence of sector layers.
        ForEachLayer(Buffers, [&](auto &, const LayerInfo &info, auto &&entries, auto &&) {
            const bool sectors = !info.Bits && !info.Render;
            output.Entries.push_back(sectors ? uint32_t(std::ranges::any_of(parts, [&](const ConcatPart &part) { return entries(Records[part.StoreId]) != 0u; })) : entries(record));
        });
        // When concatenating primitive tables, reserve one primitive per copy lacking a table.
        std::vector<uint32_t> table{std::from_range, Buffers.PrimitiveMaterials.Get(first.PrimitiveMaterials)};
        for (uint32_t p = 0u; p < parts.size(); ++p) {
            const auto copies = parts[p].Copies - uint32_t(p == 0u);
            const auto theirs = Buffers.PrimitiveMaterials.Get(Records[parts[p].StoreId].PrimitiveMaterials);
            auto &placed = output.Parts[p];
            placed.Tabled = copies && (!table.empty() || !theirs.empty());
            if (!placed.Tabled) continue;
            if (table.empty()) table.push_back(0u);
            placed.PrimitiveBase = uint32_t(table.size());
            placed.PrimitiveStep = std::max(uint32_t(theirs.size()), 1u);
            for (uint32_t c = 0u; c < copies; ++c) {
                if (theirs.empty()) table.push_back(0u);
                else table.append_range(theirs);
            }
        }
        std::vector<NamedAttribute> attributes;
        for (const auto &part : parts) {
            ForEachNamedAttribute(part.StoreId, [&](uint32_t, const NamedAttribute &entry) {
                if (std::ranges::none_of(attributes, [&](const NamedAttribute &a) { return a.NameView() == entry.NameView(); })) attributes.push_back(entry);
            });
        }
        if (appends) {
            output.Id = parts.front().StoreId;
            WriteRecord(output.Id) = std::move(record);
        } else {
            ForEachArena(Buffers, [&](auto &, const ArenaInfo &, auto &&ranges) {
                if (auto *allocation = ranges(record)) *allocation = {};
            });
            record.ExtrasFaces = record.ExtrasEdges = {};
            const auto summary = first.SelectionSummary.Count;
            output.Id = AcquireId(std::move(record));
            WriteRecord(output.Id).SelectionSummary = Buffers.SelectionSummary.Allocate(summary);
        }
        const auto id = output.Id;
        DerivedRecords[id].NormalRevision = ++NextNormalRevision;
        if (appends) output.Kept = output.Parts.front().Bound;
        for (const auto domain : ElementDomains) {
            const auto d = uint32_t(domain);
            if (!present[d]) continue;
            WithDomain(Buffers, domain, [&](auto &arena) {
                if (point_data->Words && domain == Domain::Vertex && output.Total[d]) {
                    DomainSet(WriteRecord(id), domain) = arena.Allocate(output.Total[d]);
                    return;
                }
                const auto local = output.Kept[d] / MeshElementBlockSize;
                std::vector<uint32_t> live(uint64_t(std::max(1u, arena.BlockCount(output.Total[d])) - local) * MeshElementBlockWords, 0u);
                const auto members = arena.Blocks.Buffer.template GetSpan<MeshElementBlock>();
                for (uint32_t p = uint32_t(appends); p < parts.size(); ++p) {
                    const auto &placed = output.Parts[p];
                    const auto entries = arena.Entries(DomainSet(Records[parts[p].StoreId], domain));
                    AppendBits(live, placed.First[d] - local * MeshElementBlockSize, placed.Bound[d], parts[p].Copies, entries, [&](uint32_t, uint32_t block) { return members[block].Live; });
                }
                if (auto &set = DomainSet(WriteRecord(id), domain)) arena.InsertLive(set, local, live);
                else set = arena.CreateLive(live, output.Total[d]);
            });
        }
        const auto blocks_of = [&](Domain domain) { return WithDomain(Buffers, domain, [&](const auto &arena) { return arena.Entries(DomainSet(Records[id], domain)).size(); }); };
        // Fill the destination's elements in layers that only other parts have.
        const auto kept_blocks = [&](Domain domain) { return Range{0u, TileCount(output.Kept[uint32_t(domain)], MeshElementBlockSize)}; };
        ForEachLayer(Buffers, [&, layer = 0u](auto &target, const LayerInfo &info, auto &&, auto &&range) mutable {
            const auto per = output.Entries[layer++];
            if (!per) return;
            auto &values = *range(WriteRecord(id));
            const bool added = !values.Count;
            target.Cover(values, uint32_t(blocks_of(info.Elements)), per);
            if (added) target.Clear(values, kept_blocks(info.Elements), per);
        });
        for (const auto &attribute : attributes) {
            const auto domain = ElementDomainOf(attribute.Domain);
            const auto held = FindAttribute(id, attribute.NameView());
            auto entry = held == InvalidOffset ? attribute.WithStorage(id) : attribute;
            const bool covered = WithAttributeValues(Buffers.Named, entry.Type, [&](auto &values) {
                const bool changed = CoverRange(values, entry.Values, uint32_t(blocks_of(domain)));
                if (held == InvalidOffset) FillRange(values, entry.Values, kept_blocks(domain), FilledBlock<ArenaValue<std::remove_cvref_t<decltype(values)>>>(entry.Default));
                return changed;
            });
            if (held == InvalidOffset) AcquireAttribute(std::move(entry));
            else if (covered) WriteAttribute(held).Values = entry.Values;
        }
        auto &created = WriteRecord(id);
        if (table.size() > created.PrimitiveMaterials.Count) {
            Buffers.PrimitiveMaterials.Update(created.PrimitiveMaterials, table);
            RebindPrimitiveMaterials(created);
        }
        if (point_data->Words) {
            AllocatePointData(id, *point_data);
            const auto &g = point_data->Geometry;
            PointEdit job{.Op = PointOp::Join, .Dst = PointBinding(created), .Scratch = {chain.Scratch.Buffer.Slot, 0}, .ResultCount = g.Controls};
            if (g.Ids && g.Controls) {
                job.Order = TakeScratch(chain, g.Controls).Offset;
                job.Prefix = ranks.emplace_back(TakeScratch(chain, g.Controls + 1)).Offset;
                const uint32_t words = TileCount(g.Controls, 32);
                job.IdBits = TakeScratch(chain, words).Offset;
                job.IdRanks = ranks.emplace_back(TakeScratch(chain, words + 1)).Offset;
            }
            uint32_t first_control = 0, curve = 0;
            for (const auto &part : parts) {
                const auto v = Points(part.StoreId);
                if (!v->Controls || !part.Copies) continue;
                point_parts.push_back({PointBinding(Get(part.StoreId)), job.Dst, job.Scratch, first_control, curve, v->Controls * part.Copies, job.Order + job.Count, job.Prefix});
                if (v->Ids) job.Count += v->Controls;
                first_control += v->Controls * part.Copies;
                curve += v->Curves * part.Copies;
            }
            if (job.Order) {
                job.Sort = TakeScratch(chain, job.Count + 16ull * (TileCount(job.Count, TileElements) + 1)).Offset;
                ids.push_back(job);
            }
        }
        outputs.push_back(std::move(output));
    }
    SyncMirrors();
    CloneCopies copies;
    std::vector<PlaceCopiesJob> placements;
    std::vector<SelectionUpdate> updates;
    for (uint32_t o = 0u; o < outputs.size(); ++o) {
        const auto &parts = concatenations[o];
        const auto &output = outputs[o];
        const auto id = output.Id;
        if (id == InvalidOffset) continue;
        if (const auto summary = Records[parts.front().StoreId].SelectionSummary; !output.Appends) CaptureCopy(copies, Buffers.SelectionSummary.Buffer, sizeof(EditSelectionSummary), summary.Offset, Records[id].SelectionSummary.Offset, summary.Count);
        std::array<std::span<const uint32_t>, 6> tables;
        for (const auto domain : ElementDomains) tables[uint32_t(domain)] = WithDomain(Buffers, domain, [&](const auto &arena) { return arena.Entries(DomainSet(Records[id], domain)); });
        for (uint32_t p = uint32_t(output.Appends); p < parts.size(); ++p) {
            const auto [source, n, transforms] = parts[p];
            if (!n) continue;
            const auto &src = Records[source];
            const auto &placed = output.Parts[p];
            const auto &bound = placed.Bound;
            // Pair the first copy's addresses with the source. All copies share one run of written addresses unless they append.
            std::array<std::vector<Range>, 6> written;
            std::array<std::vector<CopyRun>, 6> paired;
            for (const auto domain : ElementDomains) {
                const auto d = uint32_t(domain);
                WithDomain(Buffers, domain, [&](const auto &arena) {
                    arena.ForEachAddressRun(tables[d], ElementHandle{placed.First[d]}, bound[d] * n, [&](Range run) { AppendRange(written[d], run); });
                    paired[d] = CopyRuns(arena.Entries(DomainSet(src, domain)), tables[d], placed.First[d], bound[d]);
                });
            }
            ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&ranges) {
                using Allocation = std::remove_cvref_t<decltype(*ranges(src))>;
                if constexpr (std::same_as<Allocation, ElementSetRef>) {
                    if (!src.PointData.Count && &arena.Buffer == &Buffers.VertexCorners.Buffer) return;
                    const auto d = uint32_t(info.Elements);
                    if (!bound[d]) return;
                    constexpr auto Size = uint64_t(sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>));
                    for (const auto run : written[d]) arena.Buffer.CaptureWrite(run.Offset * Size, run.Count * Size);
                    for (const auto [from, to, count] : paired[d]) copies.Copy(arena.Buffer, {.Source = from * Size, .Destination = to * Size, .Bytes = count * Size, .Step = bound[d] * Size, .Copies = n});
                    if (info.References == Domain::None) return;
                    const auto reference = uint32_t(info.References);
                    for (const auto run : written[d]) copies.Offset(arena.Buffer, {.ByteOffset = run.Offset * Size, .Count = uint32_t(run.Count / n * (Size / sizeof(uint32_t))), .Shift = placed.First[reference], .Copies = n, .Step = bound[d] * Size, .ShiftStep = bound[reference]});
                }
            });
            for (const auto domain : SelectionDomains) {
                const auto d = uint32_t(domain);
                if (!bound[d]) continue;
                const auto entries = WithDomain(Buffers, domain, [&](const auto &elements) { return elements.Entries(DomainSet(src, domain)); });
                for (auto *arena : {&SelectionArena(Buffers, domain), &HiddenArena(Buffers, domain)})
                    AppendMask(*arena, [&](uint32_t local) { return tables[d][local]; }, placed.First[d], bound[d], n, entries, [&](uint32_t, uint32_t block) { return arena->Get({block, 1u})[0]; });
            }
            ForEachLayer(Buffers, [&, layer = 0u](auto &target, const LayerInfo &info, auto &&entries, auto &&range) mutable {
                const auto per = output.Entries[layer++];
                const auto d = uint32_t(info.Elements);
                if (!per || !bound[d]) return;
                using T = typename std::remove_cvref_t<decltype(target)>::Block::value_type;
                const auto to = *range(Records[id]), from = *range(src);
                const auto held = from.Count && !info.Render ? entries(src) : 0u;
                target.Capture(to, {placed.First[d], bound[d] * n}, per);
                if (per == 1u && held == 1u) {
                    copies.Copy(target.Values.Buffer, {.Source = uint64_t(from.Offset) * MeshElementBlockSize * sizeof(T), .Destination = (uint64_t(to.Offset) * MeshElementBlockSize + placed.First[d]) * sizeof(T), .Bytes = uint64_t(bound[d]) * sizeof(T), .Step = uint64_t(bound[d]) * sizeof(T), .Copies = n});
                } else {
                    for (uint32_t c = 0u; c < n; ++c) {
                        const auto first = placed.First[d] + c * bound[d];
                        ForEachBlockPart(first, bound[d], [&](uint32_t h, uint32_t count) {
                            for (uint32_t e = 0u; e < per; ++e) {
                                const auto destination = target.Index(to, first + h, e, per);
                                if (e < held) copies.Copy(target.Values.Buffer, {.Source = uint64_t(target.Index(from, h, e, held)) * sizeof(T), .Destination = uint64_t(destination) * sizeof(T), .Bytes = uint64_t(count) * sizeof(T)});
                                else std::ranges::fill(target.Values.Buffer.template GetMutableSpan<T>({destination, count}), target.Absent);
                            }
                        });
                    }
                }
                if constexpr (std::same_as<T, uint32_t>) {
                    const auto values = uint64_t(to.Offset) * MeshElementBlockSize + placed.First[d];
                    // Remap sector roots as halfedge handles and offset primitive indices by preceding copies.
                    if (&target == &Buffers.CornerSectors) copies.Offset(target.Values.Buffer, {.ByteOffset = values * 4u, .Count = bound[d], .Shift = placed.First[d], .Copies = n, .Step = bound[d] * 4u, .ShiftStep = bound[d]});
                    const bool primitives = &target == &Buffers.FacePrimitives || &target == &Buffers.VertexPrimitives;
                    if (primitives && placed.Tabled) {
                        const auto skipped = uint32_t(p == 0u);
                        copies.Offset(target.Values.Buffer, {.ByteOffset = (values + uint64_t(skipped) * bound[d]) * 4u, .Count = bound[d], .Shift = placed.PrimitiveBase, .Copies = n - skipped, .Step = bound[d] * 4u, .ShiftStep = placed.PrimitiveStep});
                    }
                }
            });
            ForEachNamedAttribute(id, [&](uint32_t, const NamedAttribute &entry) {
                const auto d = uint32_t(ElementDomainOf(entry.Domain));
                if (!bound[d]) return;
                const auto found = FindAttribute(source, entry.NameView());
                const auto from = found != InvalidOffset && NamedAttributes[found].Type == entry.Type && NamedAttributes[found].Domain == entry.Domain ? found : InvalidOffset;
                const auto at = uint64_t(entry.Values.Offset) * MeshElementBlockSize + placed.First[d];
                WithAttributeScalar(entry.Type, [&]<AttributeScalar T>() {
                    auto &values = ValuesOf<T>(Buffers.Named);
                    if constexpr (std::same_as<T, bool>) {
                        const auto entries = WithDomain(Buffers, Domain(d), [&](const auto &elements) { return elements.Entries(DomainSet(src, Domain(d))); });
                        AppendMask(values, [&](uint32_t local) { return entry.Values.Offset + local; }, placed.First[d], bound[d], n, entries, [&](uint32_t local, uint32_t) { return from == InvalidOffset ? FilledBlock<SelectionBlock>(entry.Default) : values.Get({NamedAttributes[from].Values.Offset + local, 1u})[0]; });
                    } else if (from != InvalidOffset) {
                        values.Buffer.CaptureWrite(at * sizeof(T), uint64_t(bound[d]) * n * sizeof(T));
                        copies.Copy(values.Buffer, {.Source = uint64_t(NamedAttributes[from].Values.Offset) * MeshElementBlockSize * sizeof(T), .Destination = at * sizeof(T), .Bytes = uint64_t(bound[d]) * sizeof(T), .Step = uint64_t(bound[d]) * sizeof(T), .Copies = n});
                    } else {
                        T value;
                        std::memcpy(&value, entry.Default.data(), sizeof(T));
                        std::ranges::fill(values.Buffer.template GetMutableSpan<T>({uint32_t(at), bound[d] * n}), value);
                    }
                });
            });
            // Append fan items in vertex order and shift roots by the preceding item count.
            constexpr auto V = uint32_t(Domain::Vertex), H = uint32_t(Domain::Halfedge), F = uint32_t(Domain::Face);
            if (bound[V] && !src.PointData.Count) {
                const auto at = written[V].front().Offset;
                for (const auto run : written[V]) std::ranges::fill(Buffers.VertexCorners.GetMutable(run).first(run.Count / n), uvec2{InvalidOffset, 0u});
                const auto fans = CopyFans(Buffers, copies, n, paired[V]);
                const auto items = fans.Count / n;
                for (const auto [word, domain] : {std::pair{0u, H}, std::pair{1u, F}}) {
                    copies.Offset(Buffers.VertexFans.Items.Buffer, {.ByteOffset = uint64_t(fans.Offset) * sizeof(uvec2) + word * 4u, .Count = items, .Stride = 2u, .Shift = placed.First[domain], .Copies = n, .Step = uint64_t(items) * sizeof(uvec2), .ShiftStep = bound[domain]});
                }
                copies.Copy(Buffers.VertexCorners.Buffer, {.Source = uint64_t(at) * sizeof(uvec2), .Destination = uint64_t(at + bound[V]) * sizeof(uvec2), .Bytes = uint64_t(bound[V]) * sizeof(uvec2), .Step = uint64_t(bound[V]) * sizeof(uvec2), .Copies = n - 1u});
                copies.Offset(Buffers.VertexCorners.Buffer, {.ByteOffset = uint64_t(at + bound[V]) * sizeof(uvec2), .Count = bound[V], .Stride = 2u, .Shift = items, .Copies = n - 1u, .Step = uint64_t(bound[V]) * sizeof(uvec2), .ShiftStep = items});
            }
            if (transforms.Slot != InvalidSlot) {
                for (const auto run : written[V]) placements.push_back({.PointData = PointBinding(Records[id]), .Transforms = transforms, .First = run.Offset, .Bound = run.Count / n, .Count = run.Count, .VertexSlot = Buffers.Vertices.Buffer.Slot, .MembershipSlot = Buffers.Vertices.Blocks.Buffer.Slot});
            }
        }
        const auto written_blocks = [&](Domain domain) {
            const auto d = uint32_t(domain);
            const auto end = std::min(uint32_t(tables[d].size()), std::max(1u, TileCount(output.Total[d], MeshElementBlockSize)));
            return tables[d].first(end).subspan(std::min(output.Kept[d] / MeshElementBlockSize, end));
        };
        if (const auto blocks = written_blocks(Domain::Vertex); !blocks.empty()) {
            const auto total = output.Total[uint32_t(Domain::Vertex)], tail = total ? TileCount(total, MeshElementBlockSize) * MeshElementBlockSize - total : MeshElementBlockSize;
            std::ranges::fill(Buffers.VertexCorners.GetMutable({(blocks.back() + 1u) * MeshElementBlockSize - tail, tail}), uvec2{InvalidOffset, 0u});
        }
        auto &update = updates.emplace_back(SelectionUpdate{.StoreId = id});
        for (uint32_t s = 0u; s < SelectionDomains.size(); ++s) update.Blocks[s].assign_range(written_blocks(SelectionDomains[s]));
    }
    const auto &pipelines = GetMeshPipelines(r);
    copies.Encode(chain, pipelines);
    if (!point_parts.empty()) mtl::GatherPass(chain, pipelines[MeshPass::PointJoin], std::span{point_parts}, &PointPart::Count);
    if (!ids.empty()) {
        // A stable order makes the first occurrence own a colliding ID. Assign new IDs in original output order.
        SortPoints(chain, pipelines, ids);
        mtl::GatherPass(chain, pipelines[MeshPass::PointIdentify], std::span{ids}, &PointEdit::Count);
        mtl::GatherPass(chain, pipelines[MeshPass::PointCounts], std::span{ids}, [](auto &j) { return TileCount(j.ResultCount, 32); });
        ScanScratch(chain, pipelines, ranks);
        mtl::GatherPass(chain, pipelines[MeshPass::PointMissingIds], std::span{ids}, &PointEdit::ResultCount);
        mtl::GatherPass(chain, pipelines[MeshPass::PointDuplicateIds], std::span{ids}, &PointEdit::ResultCount);
    }
    if (!placements.empty()) mtl::GatherPass(chain, pipelines[MeshPass::PlaceCopies], std::span{placements}, &PlaceCopiesJob::Count);
    UpdateSelection(r, chain, updates);
    return outputs | std::views::transform(&Output::Id) | std::ranges::to<std::vector>();
}

void MeshStore::CloneRenderRecords(CloneCopies &copies, std::span<const uint32_t> source_ids, std::span<const uint32_t> clone_ids) {
    auto &render = Buffers.Render;
    std::vector<uint32_t> sources, clones;
    for (uint32_t i = 0u; i < source_ids.size(); ++i) {
        const auto &source = Records[source_ids[i]];
        if (!HasRender(source)) continue;
        auto &target = Records[clone_ids[i]];
        target.RenderTopologies = source.RenderTopologies;
        target.Level0Count = source.Level0Count;
        target.MeshletRevision = source.MeshletRevision;
        target.Meshlets = source.Meshlets;
        target.ElementMeshletBlockCounts = source.ElementMeshletBlockCounts;
        for (const auto set : RenderSets) WithRenderSet(render, set, [&](auto &arena) { RenderSetOf(target, set) = arena.CloneMembership(RenderSetOf(source, set)); });
        for (const auto payload : RenderPayloads) WithPayload(render, target, payload, [](auto &, PayloadRange &range) { range.Capacity = range.Values.Count; });
        sources.push_back(source_ids[i]);
        clones.push_back(clone_ids[i]);
    }
    if (sources.empty()) return;
    render.SyncMirrors();
    for (uint32_t c = 0u; c < sources.size(); ++c) {
        const auto &source = Records[sources[c]];
        auto &target = Records[clones[c]];
        std::array<std::vector<uvec2>, RenderSets.size()> pairs;
        for (const auto set : RenderSets) {
            WithRenderSet(render, set, [&](const auto &arena) {
                const auto from = arena.Entries(RenderSetOf(source, set)), to = arena.Entries(RenderSetOf(target, set));
                for (uint32_t local = 0u; local < from.size(); ++local) {
                    if (from[local] != InvalidOffset) pairs[uint32_t(set)].push_back({from[local], to[local]});
                }
            });
        }
        ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&) {
            if (!info.Render) return;
            constexpr auto Size = uint64_t(sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>));
            const auto block_size = WithRenderSet(render, *info.Render, [](const auto &keys) { return std::remove_cvref_t<decltype(keys)>::BlockSize; });
            const auto stride = info.BlockIndexed ? Size : Size * block_size;
            ForEachPairRun(pairs[uint32_t(*info.Render)], [&](uint32_t from, uint32_t to, uint32_t count) {
                CaptureCopy(copies, arena.Buffer, stride, from, to, count);
                for (const auto &field : info.Fields) {
                    if (!field.Target && !field.Payload) copies.Offset(arena.Buffer, {.ByteOffset = uint64_t(to) * stride + field.Offset, .Count = count * block_size, .Stride = uint32_t(Size / sizeof(uint32_t)), .Shift = target.PrimitiveMaterials.Offset - source.PrimitiveMaterials.Offset});
                }
            });
        });
    }
}

namespace {
template<uint32_t BlockSize> struct SetTable {
    std::span<const uint32_t> Entries;
    std::span<const MeshElementBlock> Blocks;
    ElementAddress Address(ElementHandle handle) const { return Resolve<BlockSize>(Entries, handle); }
    bool IsLive(uint32_t handle) const {
        const auto local = handle / BlockSize, slot = handle % BlockSize;
        return local < Entries.size() && Entries[local] != InvalidOffset && (Blocks[Entries[local]].Live[slot / 32u] >> (slot % 32u) & 1u);
    }
    void ForEachLive(auto &&fn) const {
        for (uint32_t local = 0u; local < Entries.size(); ++local) {
            if (Entries[local] == InvalidOffset) continue;
            for (uint32_t w = 0u; w * 32u < BlockSize; ++w) {
                for (auto bits = Blocks[Entries[local]].Live[w]; bits; bits &= bits - 1u) {
                    const auto slot = w * 32u + uint32_t(std::countr_zero(bits));
                    fn(local * BlockSize + slot, Entries[local] * BlockSize + slot);
                }
            }
        }
    }
};
template<typename Arena> SetTable<Arena::BlockSize> TableOf(const Arena &arena, ElementSetRef set) { return {arena.Entries(set), arena.Blocks.Buffer.template GetSpan<MeshElementBlock>()}; }
using ElementTable = SetTable<MeshElementBlockSize>;
using RenderTable = SetTable<RenderBlockSize>;

struct RecordTables {
    std::array<ElementTable, 6> Sets;
    RecordTables(const MeshArenas &b, const MeshStore::Record &r) {
        for (const auto domain : MeshStore::ElementDomains) WithDomain(b, domain, [&](const auto &arena) { Sets[uint32_t(domain)] = TableOf(arena, DomainSet(r, domain)); });
    }
    ElementAddress Address(MeshStore::ElementDomain domain, ElementHandle handle) const { return Sets[uint32_t(domain)].Address(handle); }
    bool IsLive(MeshStore::ElementDomain domain, uint32_t handle) const { return Sets[uint32_t(domain)].IsLive(handle); }
    void ForEachLive(MeshStore::ElementDomain domain, auto &&fn) const { Sets[uint32_t(domain)].ForEachLive(fn); }
};
struct RenderTables {
    std::array<RenderTable, RenderSets.size()> Sets;
    RenderTables(const RenderArenas &render, const MeshStore::Record &r) {
        for (const auto set : RenderSets) WithRenderSet(render, set, [&](const auto &arena) { Sets[uint32_t(set)] = TableOf(arena, RenderSetOf(r, set)); });
    }
    const RenderTable &operator[](RenderSet set) const { return Sets[uint32_t(set)]; }
};

void ForEachRenderValue(const MeshArenas &b, const MeshStore::Record &r, const RenderTables &tables, auto &&fn) {
    ForEachArena(b, [&](const auto &arena, const ArenaInfo &info, auto &&ranges) {
        using Value = ArenaValue<std::remove_cvref_t<decltype(arena)>>;
        const auto bytes = std::as_bytes(arena.Buffer.template GetSpan<Value>());
        const auto visit = [&](uint32_t index) { fn(info, bytes.subspan(uint64_t(index) * sizeof(Value), sizeof(Value))); };
        if constexpr (std::same_as<std::remove_cvref_t<decltype(*ranges(r))>, Range>) {
            if (const auto *range = ranges(r); range && info.RenderRange && info.Layer == Domain::None) {
                for (uint32_t i = 0u; i < range->Count; ++i) visit(range->Offset + i);
            }
        }
        if (!info.Render || info.BlockIndexed) return;
        tables[*info.Render].ForEachLive([&](uint32_t, uint32_t address) { visit(address); });
    });
}
uint32_t WordAt(std::span<const std::byte> value, uint32_t offset) {
    uint32_t word;
    std::memcpy(&word, value.data() + offset, sizeof(word));
    return word;
}

bool TableWellFormed(const auto &arena, ElementSetRef set) {
    if (set.Index >= arena.Sets.Buffer.template Count<MeshElementSet>()) return false;
    const auto &header = arena.Sets.Get({set.Index, 1u})[0];
    if (header.First == InvalidOffset || !header.BlockCount || header.BlockCount > header.Capacity || uint64_t(header.First) + header.Capacity > arena.Table.Buffer.template Count<uint32_t>()) return false;
    const auto entries = arena.Table.Get({header.First, header.BlockCount});
    if (entries.front() == InvalidOffset || entries.back() == InvalidOffset) return false;
    const auto blocks = arena.Blocks.Buffer.template GetSpan<MeshElementBlock>();
    uint32_t count = 0u;
    for (uint32_t local = 0u; local < entries.size(); ++local) {
        const auto b = entries[local];
        if (b == InvalidOffset) continue;
        if (b >= blocks.size()) return false;
        const auto &block = blocks[b];
        uint32_t live = 0u;
        for (const auto word : block.Live) live += uint32_t(std::popcount(word));
        if (block.Owner != set.Index || block.Local != local || block.Count != live) return false;
        constexpr auto Size = std::remove_cvref_t<decltype(arena)>::BlockSize;
        if ((header.Flags & 1u) && (b != entries[0] + local || live != std::min(Size, header.Count > local * Size ? header.Count - local * Size : 0u))) return false;
        count += live;
    }
    return count == header.Count;
}
bool MaskWithinLive(const BufferArena<uint32_t> &masks, const RenderTable &table) {
    const auto words = masks.Buffer.GetSpan<uint32_t>();
    for (const auto block : table.Entries) {
        if (block != InvalidOffset && (block >= words.size() || words[block] & ~table.Blocks[block].Live[0])) return false;
    }
    return true;
}
Domain ActiveDomain(const EditSelectionSummary &summary) {
    const bool selectable = summary.Mode == Element::Vertex || summary.Mode == Element::Edge || summary.Mode == Element::Face;
    return selectable ? SelectionDomain(summary.Mode) : Domain::None;
}
constexpr std::array DomainNames{"none", "vertex", "halfedge", "edge", "face", "triangle"};
constexpr std::array RenderSetNames{"meshlet", "primitive", "group"};
} // namespace

bool MeshStore::Audit(std::string &why) const {
    const auto &render = Buffers.Render;
    std::array<std::vector<uint32_t>, 6> set_records;
    std::array<std::vector<uint32_t>, RenderSets.size()> render_set_records;
    for (uint32_t id = 0u; id < Records.size(); ++id) {
        const auto &r = Records[id];
        if (!r.Alive) continue;
        const auto fail = [&](const std::string &what) {
            why = "Mesh record " + std::to_string(id) + " " + what + ".";
            return false;
        };
        const auto claim = [&](std::vector<uint32_t> &records, ElementSetRef set) {
            if (set.Index >= records.size()) records.resize(set.Index + 1u, InvalidOffset);
            return std::exchange(records[set.Index], id) == InvalidOffset;
        };
        for (const auto domain : ElementDomains) {
            const auto set = DomainSet(r, domain);
            if (!set) continue;
            if (!claim(set_records[uint32_t(domain)], set)) return fail(std::string{"shares its "} + DomainNames[uint32_t(domain)] + " set");
            if (!WithDomain(Buffers, domain, [&](const auto &arena) { return TableWellFormed(arena, set); })) return fail(std::string{"has a malformed "} + DomainNames[uint32_t(domain)] + " table");
        }
        for (const auto set : RenderSets) {
            const auto ref = RenderSetOf(r, set);
            if (!ref) continue;
            if (!claim(render_set_records[uint32_t(set)], ref)) return fail(std::string{"shares its "} + RenderSetNames[uint32_t(set)] + " set");
            if (!WithRenderSet(render, set, [&](const auto &arena) { return TableWellFormed(arena, ref); })) return fail(std::string{"has a malformed "} + RenderSetNames[uint32_t(set)] + " table");
        }
        const RecordTables tables{Buffers, r};
        const auto names = [&](Domain domain, uint32_t handle) { return handle == InvalidOffset || tables.IsLive(domain, handle); };
        std::string invalid;
        ForEachArena(Buffers, [&](const auto &arena, const ArenaInfo &info, auto &&) {
            if (!invalid.empty() || info.References == Domain::None) return;
            constexpr auto Words = uint32_t(sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>) / sizeof(uint32_t));
            const auto words = arena.Buffer.template GetSpan<uint32_t>();
            tables.ForEachLive(info.Elements, [&](uint32_t handle, uint32_t address) {
                const auto value = words.subspan(uint64_t(address) * Words, Words);
                bool valid = true;
                if (info.ReferenceSpan) {
                    valid = value[0] < value[1];
                    for (auto h = value[0]; valid && h < value[1]; ++h) valid = tables.IsLive(info.References, h);
                } else {
                    for (const auto h : value) valid &= names(info.References, h);
                }
                if (!valid && invalid.empty()) invalid = std::string{info.Name} + " at " + std::to_string(handle);
            });
        });
        if (!invalid.empty()) return fail("names a foreign or dead element in " + invalid);
        const auto items = Buffers.VertexFans.Items.Buffer.GetSpan<uvec2>();
        const auto roots = Buffers.VertexCorners.Buffer.GetSpan<uvec2>();
        tables.ForEachLive(Domain::Vertex, [&](uint32_t v, uint32_t address) {
            const auto root = roots[address];
            if (!root.y || !invalid.empty()) return;
            if (uint64_t(root.x) + root.y > items.size()) invalid = "fan of vertex " + std::to_string(v);
            for (uint32_t i = 0u; invalid.empty() && i < root.y; ++i) {
                const auto item = items[root.x + i];
                if (!tables.IsLive(Domain::Halfedge, item.x) || !names(Domain::Face, item.y)) invalid = "fan item of vertex " + std::to_string(v);
            }
        });
        if (!invalid.empty()) return fail("names a foreign or dead element in its " + invalid);
        uint32_t unpaired = 0u;
        const auto owners = Buffers.HalfedgeFaces.Buffer.GetSpan<uint32_t>(), opposites = Buffers.OppositeHalfedges.Buffer.GetSpan<uint32_t>();
        tables.ForEachLive(Domain::Halfedge, [&](uint32_t, uint32_t address) { unpaired += owners[address] != InvalidOffset && opposites[address] == InvalidOffset; });
        if (unpaired != r.UnpairedCorners) return fail("counts " + std::to_string(r.UnpairedCorners) + " unpaired face corners of " + std::to_string(unpaired));
        if (const auto sectors = Buffers.CornerSectors.View(r.CornerSectors); !sectors.empty()) {
            tables.ForEachLive(Domain::Halfedge, [&](uint32_t h, uint32_t) {
                if (invalid.empty() && !names(Domain::Halfedge, sectors[h])) invalid = "sector root of corner " + std::to_string(h);
            });
        }
        if (!invalid.empty()) return fail("names a foreign or dead element in its " + invalid);
        const auto covers = [&](Range range, uint32_t blocks, uint32_t high_water) { return range.Count >= blocks && range.Offset + range.Count <= high_water; };
        ForEachLayer(Buffers, [&](const auto &layer, const LayerInfo &info, auto &&entries, auto &&range) {
            const auto per = entries(r), blocks = uint32_t(tables.Sets[uint32_t(info.Elements)].Entries.size());
            if (invalid.empty() && !(per ? covers(*range(r), blocks * per, layer.Values.HighWaterMark()) : !range(r)->Count)) invalid = info.Name;
        });
        ForEachNamedAttribute(id, [&](uint32_t, const NamedAttribute &entry) {
            const auto blocks = uint32_t(tables.Sets[uint32_t(ElementDomainOf(entry.Domain))].Entries.size());
            if (invalid.empty() && !WithAttributeValues(Buffers.Named, entry.Type, [&](const auto &values) { return covers(entry.Values, blocks, values.HighWaterMark()); })) invalid = entry.NameView();
        });
        if (!invalid.empty()) return fail("has a short " + invalid + " range");
        if (r.SelectionSummary.Count) {
            const auto &summary = Buffers.SelectionSummary.Get(r.SelectionSummary)[0];
            const auto domain = ActiveDomain(summary);
            if (summary.ActiveHandle != InvalidOffset && (domain == Domain::None || !tables.IsLive(domain, summary.ActiveHandle))) return fail("has a foreign or dead active element");
        }
        if (!HasRender(r)) continue;
        const RenderTables members{render, r};
        const auto used = [&](RenderPayload payload) { return WithPayload(render, r, payload, [](const auto &, const PayloadRange &range) { return range.Values.Count; }); };
        if (std::ranges::any_of(RenderPayloads, [&](RenderPayload payload) { return WithPayload(render, r, payload, [](const auto &, const PayloadRange &range) { return range.Values.Count > range.Capacity; }); })) return fail("uses a payload range past its capacity");
        if (!MaskWithinLive(render.PositionDirty, members[RenderSet::Meshlets]) || !MaskWithinLive(render.DirtyGroups, members[RenderSet::Groups])) return fail("marks a dead render member dirty");
        ForEachRenderValue(Buffers, r, members, [&](const ArenaInfo &info, std::span<const std::byte> value) {
            for (const auto &field : info.Fields) {
                const auto handle = WordAt(value, field.Offset);
                const auto count = field.RunCount == InvalidOffset ? 1u : WordAt(value, field.RunCount);
                bool valid = true;
                if (field.Payload) valid = handle == InvalidOffset || uint64_t(handle) + count <= used(*field.Payload);
                else if (!field.Target) valid = handle == OffsetOrInvalid(r.PrimitiveMaterials);
                else {
                    for (uint32_t i = 0u; handle != InvalidOffset && i < count; ++i) valid &= members[*field.Target].IsLive(handle + i);
                }
                if (!valid && invalid.empty()) invalid = std::string{info.Name} + " field at byte " + std::to_string(field.Offset);
            }
        });
        for (uint32_t topology = 0u; topology < 3u; ++topology) {
            const auto owners = render.ElementMeshlets[topology].View(r.ElementMeshlets[topology]);
            if (!owners.empty()) {
                tables.ForEachLive(RenderDomain(topology), [&](uint32_t handle, uint32_t) {
                    if (owners[handle] != InvalidOffset && !members[RenderSet::Meshlets].IsLive(owners[handle]) && invalid.empty()) invalid = "element owners";
                });
            }
        }
        const auto group_ids = render.GroupClusterIds.Get(r.GroupClusters.Values);
        members[RenderSet::Groups].ForEachLive([&](uint32_t g, uint32_t address) {
            const auto &links = render.GroupLinks.Get({address, 1u})[0];
            for (const auto [first, count] : {std::pair{links.MemberOffset, links.MemberCount}, std::pair{links.ProxyOffset, links.ProxyCount}}) {
                for (uint32_t i = 0u; invalid.empty() && i < count; ++i) {
                    if (!members[RenderSet::Meshlets].IsLive(group_ids[first + i])) invalid = "group " + std::to_string(g);
                }
            }
        });
        if (!invalid.empty()) return fail("names a foreign render member in its " + invalid);
        const auto nodes = render.LodNodes.Get(r.LodNodes);
        const auto first_meshlet = TreeFirstItem(uint32_t(nodes.size()));
        if (TreeNodeCount(render.Meshlets.HandleBound(r.MeshletData)) > nodes.size()) return fail("has meshlets past its traversal tree");
        const auto child_of = [&](uint32_t child) -> LodNode {
            if (child < first_meshlet) return child < nodes.size() ? nodes[child] : LodNode{};
            if (!members[RenderSet::Meshlets].IsLive(child - first_meshlet)) return {};
            const auto &meshlet = render.Meshlets.Get({members[RenderSet::Meshlets].Address(ElementHandle{child - first_meshlet}).Value(), 1u})[0];
            const bool grouped = meshlet.GroupIndex != InvalidOffset;
            return {
                .Center = meshlet.Center,
                .Radius = meshlet.Radius,
                .Error = grouped ? render.ClusterGroups.Get({members[RenderSet::Groups].Address(ElementHandle{meshlet.GroupIndex}).Value(), 1u})[0].Error : std::numeric_limits<float>::infinity(),
                .Finest = meshlet.RefinedGroup == InvalidOffset,
                .Live = {1u, 0u},
            };
        };
        for (uint32_t n = 0u; n < nodes.size(); ++n) {
            const auto &node = nodes[n];
            LodNode expected{};
            bool encloses = true;
            for (uint32_t c = 0u; c < TreeWidth; ++c) {
                const auto child = child_of(TreeFirstChild(n) + c);
                if (child.Live == uvec2{}) continue;
                expected.Live[c / 32u] |= 1u << (c % 32u);
                expected.Finest |= child.Finest;
                encloses &= child.Error <= node.Error && Length(child.Center - node.Center) + child.Radius <= node.Radius * 1.0001f;
            }
            if (node.Live != expected.Live || node.Finest != expected.Finest || !encloses) return fail("has a stale traversal node " + std::to_string(n));
        }
        // Use extras indices for triangle vertices and their positions in the index run for corners.
        const auto extras = r.ExtrasFaces;
        const auto triangle_ids = render.MeshletTriangleIds.Get(r.MeshletTriangles.Values), vertex_corners = render.MeshletVertexCorners.Get(r.MeshletVertices.Values);
        members[RenderSet::Meshlets].ForEachLive([&](uint32_t m, uint32_t address) {
            const auto &meshlet = render.Meshlets.Get({address, 1u})[0];
            if (!invalid.empty() || meshlet.Topology >= 3u) return;
            const auto domain = RenderDomain(meshlet.Topology);
            const auto owners = render.ElementMeshlets[meshlet.Topology].View(r.ElementMeshlets[meshlet.Topology]);
            if (meshlet.RefinedGroup == InvalidOffset) {
                for (uint32_t i = 0u; invalid.empty() && i < meshlet.TriangleCount; ++i) {
                    const auto handle = triangle_ids[meshlet.TriangleOffset + i];
                    const bool owned = extras.Count ? uint64_t(handle) * 3u + 3u <= extras.Count : tables.IsLive(domain, handle) && owners.GetOr(handle, InvalidOffset) == m;
                    if (!owned) invalid = "cluster " + std::to_string(m) + " element " + std::to_string(handle);
                }
            }
            // Preserve original coarse cluster corners until the stale group rebuilds.
            if (meshlet.RefinedGroup != InvalidOffset && MaskHas(render.DirtyGroups, members[RenderSet::Groups].Address(ElementHandle{meshlet.RefinedGroup}))) return;
            const auto corner_domain = meshlet.Topology == 0u ? Domain::Halfedge : Domain::Vertex;
            for (uint32_t i = 0u; invalid.empty() && i < meshlet.VertexCount; ++i) {
                const auto corner = vertex_corners[meshlet.VertexOffset + i];
                const bool live = extras.Count ? corner >= extras.Offset && corner < extras.Offset + extras.Count : tables.IsLive(corner_domain, corner);
                if (!live) invalid = "cluster " + std::to_string(m) + " vertex " + std::to_string(corner);
            }
        });
        if (!invalid.empty()) return fail("draws a foreign, dead or unowned element in " + invalid);
    }
    return true;
}

store::Hash128 MeshStore::CanonicalHash(uint32_t id) const {
    const auto &r = Records.at(id);
    const auto &render = Buffers.Render;
    std::vector<std::byte> bytes;
    const auto put = [&](const auto &value) {
        const auto *first = reinterpret_cast<const std::byte *>(&value);
        bytes.insert(bytes.end(), first, first + sizeof(value));
    };
    const auto put_all = [&](auto &&values) {
        const auto view = std::as_bytes(std::span{values});
        bytes.insert(bytes.end(), view.begin(), view.end());
    };
    put(r.CornerAttributes), put(r.VertexAttributes), put(r.FacePrimitivesReady), put(r.VertexPrimitivesReady), put(r.ConnectivityFaceStarts);
    put(r.SkinGroups), put(r.CageDeform), put(r.MorphTargetCount), put(r.TriangleCount), put(r.UnpairedCorners), put(r.HasAuthoredNormals), put(r.MorphShadingAuthored);
    put_all(r.Interpolation);
    put_all(r.DefaultMorphWeights);
    const auto put_layer = [&](const ShapeLayer &layer) {
        put(layer.Id);
        put(layer.Layer);
        put_all(layer.Name);
        put(layer.Weight);
        put(layer.Normals);
    };
    put(r.NextShape);
    put(r.Shapes.size());
    for (const auto &shape : r.Shapes) {
        put_layer(shape.Primary);
        put(shape.Inbetweens.size());
        for (const auto &layer : shape.Inbetweens) put_layer(layer);
    }
    const RecordTables tables{Buffers, r};
    const auto put_shape = [&](const auto &table) {
        put(uint32_t(table.Entries.size()));
        for (const auto block : table.Entries) put(block == InvalidOffset ? decltype(MeshElementBlock::Live){} : table.Blocks[block].Live);
    };
    for (const auto domain : ElementDomains) put_shape(tables.Sets[uint32_t(domain)]);
    ForEachArena(Buffers, [&](const auto &arena, const ArenaInfo &info, auto &&ranges) {
        using Value = ArenaValue<std::remove_cvref_t<decltype(arena)>>;
        using Allocation = std::remove_cvref_t<decltype(*ranges(r))>;
        if (!info.Bits || info.Layer != Domain::None) return;
        const auto values = arena.Buffer.template GetSpan<Value>();
        if constexpr (std::same_as<Allocation, ElementSetRef>) {
            if (&arena.Buffer == &Buffers.VertexCorners.Buffer) return;
            tables.ForEachLive(info.Elements, [&](uint32_t, uint32_t address) { put(values[address]); });
        } else if (const auto *range = ranges(r); range && range->Count) {
            put_all(values.subspan(range->Offset, range->Count));
        }
    });
    const auto items = Buffers.VertexFans.Items.Buffer.GetSpan<uvec2>();
    tables.ForEachLive(Domain::Vertex, [&](uint32_t, uint32_t address) {
        const auto root = Buffers.VertexCorners.Get({address, 1u})[0];
        put(root.y);
        put_all(items.subspan(root.y ? root.x : 0u, root.y));
    });
    for (const auto domain : SelectionDomains) {
        const auto selection = SelectionArena(Buffers, domain).Buffer.GetSpan<SelectionBlock>(), hidden = HiddenArena(Buffers, domain).Buffer.GetSpan<SelectionBlock>();
        const auto &table = tables.Sets[uint32_t(domain)];
        for (const auto block : table.Entries) {
            if (block != InvalidOffset) {
                for (uint32_t w = 0u; w < MeshElementBlockWords; ++w) put(uvec2{selection[block][w] & table.Blocks[block].Live[w], hidden[block][w] & table.Blocks[block].Live[w]});
            }
        }
    }
    // Hash only live handles across all layers including render data to exclude holes and spare capacity.
    const auto put_layers = [&](bool render) {
        ForEachLayer(Buffers, [&](const auto &layer, const LayerInfo &info, auto &&entries, auto &&range) {
            if (info.Render != render) return;
            const auto per = entries(r);
            put(per);
            tables.ForEachLive(info.Elements, [&](uint32_t handle, uint32_t) {
                for (uint32_t e = 0u; e < per; ++e) put(layer.Get(*range(r), handle, e, per));
            });
        });
    };
    put_layers(false);
    std::vector<std::pair<std::string_view, uint32_t>> named;
    ForEachNamedAttribute(id, [&](uint32_t attribute, const NamedAttribute &entry) { named.emplace_back(entry.NameView(), attribute); });
    std::ranges::sort(named);
    for (const auto [name, attribute] : named) {
        const auto &entry = NamedAttributes[attribute];
        put_all(name), put(entry.Domain), put(entry.Type), put(entry.Default), put(entry.Interpolation);
        WithAttributeScalar(entry.Type, [&]<AttributeScalar T>() {
            const auto view = AttributeView<T>(attribute);
            tables.ForEachLive(ElementDomainOf(entry.Domain), [&](uint32_t handle, uint32_t) { put(view[handle]); });
        });
    }
    if (!HasRender(r)) return store::HashBytes(bytes);
    const RenderTables members{render, r};
    put(r.RenderTopologies), put(r.Level0Count), put(r.MeshletRevision), put(r.Meshlets), put(r.ElementMeshletBlockCounts);
    for (const auto set : RenderSets) put_shape(members[set]);
    ForEachRenderValue(Buffers, r, members, [&](const ArenaInfo &info, std::span<const std::byte> value) {
        const auto first = bytes.size();
        bytes.insert(bytes.end(), value.begin(), value.end());
        for (const auto &field : info.Fields) {
            if (field.Target || field.Payload) continue;
            const uint32_t named = WordAt(value, field.Offset) == OffsetOrInvalid(r.PrimitiveMaterials);
            std::memcpy(bytes.data() + first + field.Offset, &named, sizeof(named));
        }
    });
    put_layers(true);
    for (const auto [masks, set] : {std::pair{&render.PositionDirty, RenderSet::Meshlets}, std::pair{&render.DirtyGroups, RenderSet::Groups}}) {
        const auto &table = members[set];
        for (const auto block : table.Entries) {
            if (block != InvalidOffset) put(masks->Get({block, 1u})[0] & table.Blocks[block].Live[0]);
        }
    }
    return store::HashBytes(bytes);
}

void MeshStore::Release(uint32_t id) {
    if (id < Records.size() && Records[id].Alive) Release(std::span{&id, 1u});
}

void MeshStore::Release(std::span<const uint32_t> requested) {
    std::vector<uint32_t> ids{requested.begin(), requested.end()};
    SortUnique(ids);
    std::erase_if(ids, [&](uint32_t id) { return id >= Records.size() || !Records[id].Alive; });
    if (ids.empty()) return;
    const profile::CpuScope scope{"ReleaseMeshStorage"};
    struct DomainRetirement {
        std::vector<ElementSetRef> Sets;
        std::vector<uint32_t> Blocks;
        std::span<const MeshElementBlock> Membership;
        uint32_t LiveCount{};
    };
    std::array<DomainRetirement, 6> closure;
    std::vector<Range> materials, summaries, point_data;
    for (const auto id : ids) {
        const auto &record = Records[id];
        for (const auto domain : ElementDomains) {
            WithDomain(Buffers, domain, [&](const auto &arena) {
                const auto set = DomainSet(record, domain);
                if (!set) return;
                auto &c = closure[uint32_t(domain)];
                c.Membership = arena.Blocks.Buffer.template GetSpan<MeshElementBlock>();
                c.Sets.push_back(set);
                c.LiveCount += arena.Set(set).Count;
                arena.ForEachBlock(set, [&](uint32_t block, const auto &) { c.Blocks.push_back(block); });
            });
        }
        if (record.PrimitiveMaterials.Count) materials.push_back(record.PrimitiveMaterials);
        if (record.SelectionSummary.Count) summaries.push_back(record.SelectionSummary);
        if (record.PointData.Count) point_data.push_back(record.PointData);
    }
    for (auto &c : closure) {
        if (!std::ranges::is_sorted(c.Blocks)) std::ranges::sort(c.Blocks);
    }
    std::vector<uint32_t> temporary;
    for (const auto id : ids) {
        if (CreatedInStep(id)) temporary.push_back(id);
    }
    // Zero coalesced ranges by arena for records created in this step.
    const auto zero_ranges = [](auto &arena, std::vector<Range> ranges) {
        CoalesceRanges(ranges);
        for (const auto range : ranges) ZeroRange(arena, range);
    };
    ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&allocation) {
        if (temporary.empty() || !info.Tracked() || info.RenderRange || &arena.Buffer == &Buffers.VertexCorners.Buffer) return;
        std::vector<Range> ranges;
        for (const auto id : temporary) {
            const auto *allocated = allocation(Records[id]);
            if (!allocated) continue;
            if constexpr (std::same_as<std::remove_cvref_t<decltype(*allocated)>, ElementSetRef>) {
                WithDomain(Buffers, info.Elements, [&](const auto &elements) { ForEachBlockRun(elements, *allocated, [&](Range run) { ranges.push_back(run); }); });
            } else {
                ranges.push_back(*allocated);
            }
        }
        zero_ranges(arena, std::move(ranges));
    });
    const auto roots = Buffers.VertexCorners.Buffer.GetSpan<uvec2>();
    std::vector<Range> items, extras_faces_zero, extras_edges_zero;
    for (const auto id : temporary) {
        const auto &record = Records[id];
        Buffers.Vertices.ForEach(record.Vertices, [&](ElementHandle, ElementAddress address) { AppendRange(items, {roots[address.Value()].x, roots[address.Value()].y}); });
        extras_faces_zero.push_back(record.ExtrasFaces);
        extras_edges_zero.push_back(record.ExtrasEdges);
    }
    zero_ranges(Buffers.VertexFans.Items, std::move(items));
    zero_ranges(Buffers.Render.ExtrasFaces, std::move(extras_faces_zero));
    zero_ranges(Buffers.Render.ExtrasEdges, std::move(extras_edges_zero));
    // Release render records before element domains because owner lookup requires those domains.
    if (Tracked) ForEachIndexRun(ids, [&](size_t first, size_t count) { Tracked->Entries.Write(ids[first], count); });
    std::vector<Record *> records;
    std::vector<Range> extras_faces, extras_edges;
    for (const auto id : ids) {
        records.push_back(&Records[id]);
        AppendRange(extras_faces, Records[id].ExtrasFaces);
        AppendRange(extras_edges, Records[id].ExtrasEdges);
    }
    ReleaseRender(records);
    Buffers.Render.ExtrasFaces.Release(std::move(extras_faces));
    Buffers.Render.ExtrasEdges.Release(std::move(extras_edges));
    const auto &vertices = closure[uint32_t(Domain::Vertex)];
    Buffers.VertexFans.Release(ElementView<uvec2>{Buffers.VertexCorners.Buffer.GetSpan<uvec2>(), vertices.Membership, vertices.Blocks, {}, vertices.LiveCount});
    ForEachIndexRun(vertices.Blocks, [&](size_t first, size_t count) {
        const Range range{vertices.Blocks[first] * MeshElementBlockSize, uint32_t(count) * MeshElementBlockSize};
        std::ranges::fill(Buffers.VertexCorners.GetMutable(range), uvec2{});
    });
    for (uint32_t d = 0u; d < 3u; ++d) {
        const auto masks = SelectionArena(Buffers, SelectionDomains[d]).Buffer.template GetSpan<SelectionBlock>();
        auto selected = closure[uint32_t(SelectionDomains[d])].Blocks;
        std::erase_if(selected, [&](uint32_t block) {
            return block >= masks.size() || std::ranges::none_of(masks[block], [](uint32_t word) { return word != 0u; });
        });
        EditSelectionBlocks(SelectionElements[d], selected, [](uint32_t, auto &words) { words = {}; });
        const auto hidden = HiddenArena(Buffers, SelectionDomains[d]).Buffer.GetSpan<SelectionBlock>();
        auto hidden_blocks = closure[uint32_t(SelectionDomains[d])].Blocks;
        std::erase_if(hidden_blocks, [&](uint32_t block) { return block >= hidden.size() || std::ranges::none_of(hidden[block], [](uint32_t word) { return word != 0u; }); });
        EditHiddenBlocks(SelectionElements[d], hidden_blocks, [](uint32_t, auto &words) { words = {}; });
    }
    Buffers.SelectionTrees.Release(ids);
    ForEachLayer(Buffers, [&](auto &layer, const LayerInfo &info, auto &&, auto &&range) {
        if (info.Render) return;
        std::vector<Range> ranges;
        for (const auto id : ids) AppendRange(ranges, *range(Records[id]));
        layer.Values.Release(std::move(ranges));
    });
    std::vector<uint32_t> attributes;
    for (const auto id : ids) {
        if (id < RecordAttributes.size()) attributes.append_range(RecordAttributes[id]);
    }
    std::ranges::sort(attributes);
    for (const auto attribute : attributes) {
        if (const auto &entry = NamedAttributes[attribute]; CreatedInStep(entry.Record)) WithAttributeValues(Buffers.Named, entry.Type, [&](auto &values) { ZeroRange(values, entry.Values); });
        ReleaseAttribute(attribute);
    }
    for (const auto domain : ElementDomains) {
        WithDomain(Buffers, domain, [&](auto &arena) {
            const auto &c = closure[uint32_t(domain)];
            arena.Destroy(c.Sets, c.Blocks);
        });
    }
    Buffers.PrimitiveMaterials.Release(std::move(materials));
    Buffers.SelectionSummary.Release(std::move(summaries));
    Buffers.PointData.Release(std::move(point_data));
    if (Tracked) {
        Tracked->Free.Write(FreeIds.size(), ids.size());
        Tracked->Dirty.append_range(ids);
    }
    ReleaseBlockLists(ids);
    for (const auto id : ids) {
        Records[id] = {};
        DerivedRecords[id] = {};
    }
    Released.append_range(ids);
    FreeIds.append_range(ids);
}

uint32_t MeshStore::AppendPayload(Record &record, RenderPayload payload, uint32_t count) {
    return WithPayload(Buffers.Render, WriteRecord(record.StoreId), payload, [&](auto &pool, PayloadRange &range) {
        const auto used = range.Values.Count;
        if (uint64_t(used) + count >= InvalidOffset) throw std::length_error("Payload range exceeds its pool's address space.");
        if (used + count > range.Capacity) {
            Range capacity{range.Values.Offset, range.Capacity};
            if (range.Capacity && pool.Extend(capacity, used + count - range.Capacity)) {
                range.Capacity = capacity.Count;
            } else {
                // Coalescing places the replacement at or before the released range, making forward copies safe.
                if (range.Capacity) pool.Release(capacity);
                const auto grown = pool.Allocate(std::max(2u * range.Capacity, used + count));
                std::ranges::copy(pool.Get(range.Values), pool.GetMutable({grown.Offset, used}).begin());
                range = {{grown.Offset, used}, grown.Count};
                Buffers.Render.MeshRecords.GetMutable({record.StoreId, 1u})[0].Display.Payloads = PayloadBasesOf(record);
            }
        }
        range.Values.Count += count;
        return used;
    });
}

std::vector<uint32_t> MeshStore::PlacePayload(Record &record, RenderPayload payload, std::vector<Range> &freed, std::span<const uint32_t> counts) {
    std::vector<uint32_t> offsets;
    offsets.reserve(counts.size());
    for (auto &run : freed) {
        while (offsets.size() < counts.size() && counts[offsets.size()] <= run.Count) {
            const auto count = counts[offsets.size()];
            offsets.push_back(run.Offset);
            run = {run.Offset + count, run.Count - count};
        }
    }
    const auto rest = counts.subspan(offsets.size());
    const auto total = std::ranges::fold_left(rest, uint64_t{0}, std::plus{});
    if (total >= InvalidOffset) throw std::length_error("Payload runs exceed their pool's address space.");
    for (auto next = AppendPayload(record, payload, uint32_t(total)); const auto count : rest) offsets.push_back(std::exchange(next, next + count));
    return offsets;
}

std::vector<Range> MeshStore::ReleasePayloadRuns(Record &record, RenderPayload payload, std::vector<Range> runs) {
    CoalesceRanges(runs);
    WithPayload(Buffers.Render, WriteRecord(record.StoreId), payload, [&](auto &, PayloadRange &range) {
        if (runs.empty() || runs.back().Offset + runs.back().Count != range.Values.Count) return;
        range.Values.Count = runs.back().Offset;
        runs.pop_back();
    });
    return runs;
}

MeshStore::PayloadRuns MeshStore::ReleaseMeshletStorage(Record &owner, std::span<const uint32_t> handles) {
    auto &render = Buffers.Render;
    PayloadRuns runs;
    const auto entries = render.Meshlets.Entries(owner.MeshletData);
    const auto words = render.Meshlets.Buffer.GetSpan<uint32_t>();
    for (const auto handle : handles) {
        const auto address = Resolve<RenderBlockSize>(entries, ElementHandle{handle});
        const auto value = words.subspan(uint64_t(address.Value()) * (sizeof(MeshletRecord) / sizeof(uint32_t)));
        for (const auto &field : MeshletFields) {
            if (field.Payload && value[field.Offset / 4u] != InvalidOffset) runs[uint32_t(*field.Payload)].push_back({value[field.Offset / 4u], value[field.RunCount / 4u]});
        }
        MaskClear(render.PositionDirty, address);
    }
    for (const auto payload : RenderPayloads) runs[uint32_t(payload)] = ReleasePayloadRuns(owner, payload, std::move(runs[uint32_t(payload)]));
    render.Meshlets.Erase(owner.MeshletData, handles);
    return runs;
}

void MeshStore::ReleaseRender(std::span<Record *const> records) {
    const profile::CpuScope scope{"ReleaseRenderStorage"};
    auto &render = Buffers.Render;
    std::array<std::vector<ElementSetRef>, RenderSets.size()> sets;
    std::array<std::vector<uint32_t>, RenderSets.size()> blocks;
    std::vector<Range> routes, nodes;
    std::array<std::vector<Range>, RenderPayloads.size()> payloads;
    std::array<std::vector<Range>, 3> owners;
    for (auto *record : records) {
        auto &b = *record;
        if (!b.MeshletData && b.Meshlets.Count) {
            std::vector<uint32_t> handles(b.Meshlets.Count);
            std::ranges::iota(handles, b.Meshlets.Offset);
            ReleaseMeshletStorage(WriteRecord(b.StoreId), handles);
        }
        for (const auto payload : RenderPayloads) WithPayload(render, b, payload, [&](const auto &, const PayloadRange &range) { AppendRange(payloads[uint32_t(payload)], {range.Values.Offset, range.Capacity}); });
        for (const auto set : RenderSets) {
            WithRenderSet(render, set, [&](const auto &arena) {
                const auto ref = RenderSetOf(b, set);
                if (!ref) return;
                sets[uint32_t(set)].push_back(ref);
                arena.ForEachBlock(ref, [&](uint32_t block, const auto &) { blocks[uint32_t(set)].push_back(block); });
            });
        }
        for (uint32_t topology = 0u; topology < 3u; ++topology) AppendRange(owners[topology], b.ElementMeshlets[topology]);
        AppendRange(routes, b.PrimitiveRoutes);
        AppendRange(nodes, b.LodNodes);
    }
    for (auto &list : blocks) std::ranges::sort(list);
    for (const auto set : RenderSets) ClearRenderMasks(Buffers, set, blocks[uint32_t(set)]);
    for (const auto set : RenderSets) WithRenderSet(render, set, [&](auto &arena) { arena.Destroy(sets[uint32_t(set)], blocks[uint32_t(set)]); });
    for (auto *record : records) ResetRender(*record);
    for (uint32_t i = 0u; i < owners.size(); ++i) render.ElementMeshlets[i].Values.Release(std::move(owners[i]));
    render.PrimitiveRoutes.Release(std::move(routes));
    render.LodNodes.Release(std::move(nodes));
    render.MeshletTriangleIds.Release(std::move(payloads[0]));
    render.MeshletVertexCorners.Release(std::move(payloads[1]));
    render.MeshletLocalTriangles.Release(std::move(payloads[2]));
    render.GroupClusterIds.Release(std::move(payloads[3]));
}

void MeshStore::ReservePrimitiveRoutes(Record &record, uint32_t count) {
    if (uint64_t(count) * 3u > UINT32_MAX) throw std::length_error("Primitive routes exceed arena address space.");
    count *= 3u;
    if (count <= record.PrimitiveRoutes.Count) return;
    std::vector<uint32_t> routes(count, InvalidOffset);
    std::ranges::copy(Buffers.Render.PrimitiveRoutes.Get(record.PrimitiveRoutes), routes.begin());
    Buffers.Render.PrimitiveRoutes.Update(record.PrimitiveRoutes, routes);
}

void MeshStore::SetExtrasIndices(uint32_t id, std::span<const uint32_t> faces, std::span<const uint32_t> edges) {
    auto &record = WriteRecord(id);
    record.ExtrasFaces = Buffers.Render.ExtrasFaces.Allocate(faces);
    record.ExtrasEdges = Buffers.Render.ExtrasEdges.Allocate(edges);
}

void Reset(MeshStore &m, state::Registry &) {
    for (auto &kept : m.Kept) m.Release(kept.Pinned);
    m.Kept.clear();
    if (m.Tracked) {
        m.Tracked->Entries.Write(0, m.Records.size());
        m.Tracked->Free.Write(0, m.FreeIds.size());
        m.Tracked->Attributes.Write(0, m.NamedAttributes.size());
        m.Tracked->AllDirty = true;
    }
    m.Buffers.VertexFans.Reset();
    m.Buffers.SelectionTrees.Reset();
    ForEachArena(m.Buffers, [](auto &arena, const ArenaInfo &, auto &&) { arena.Reset(); });
    m.Records.clear();
    m.DerivedRecords.clear();
    m.NamedAttributes.clear();
    m.RecordAttributes.clear();
    m.FreeAttributes.clear();
    m.IndexedAttributes.clear();
    {
        const std::scoped_lock lock{m.BlockListLock};
        m.BlockLists.Reset();
        m.BlockListEntries.clear();
        m.RetiredBlockLists.clear();
    }
    m.FreeIds.clear();
    m.Released.clear();
    m.Unshaded.clear();
}

uint32_t MeshStore::AcquireId(Record &&record) {
    if (!FreeIds.empty()) {
        const auto reused = FreeIds.back();
        if (Tracked) Tracked->Free.Write(FreeIds.size() - 1, 1);
        FreeIds.pop_back();
        record.StoreId = reused;
        WriteRecord(reused) = std::move(record);
        DerivedRecords[reused] = {.CreatedStep = Step};
        Buffers.SelectionTrees.Release(std::span{&reused, 1u});
        return reused;
    }
    if (Tracked) {
        Tracked->Entries.Write(Records.size(), 1);
        Tracked->Dirty.push_back(uint32_t(Records.size()));
    }
    Records.emplace_back(std::move(record));
    DerivedRecords.push_back({.CreatedStep = Step});
    const auto id = uint32_t(Records.size() - 1);
    Records[id].StoreId = id;
    Buffers.Render.MeshRecords.Mirror({0, uint32_t(Records.size())});
    Buffers.SelectionTrees.Release(std::span{&id, 1u});
    return id;
}
