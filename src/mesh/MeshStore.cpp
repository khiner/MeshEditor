#include "MeshStore.h"
#include "gpu/InstanceJob.h"
#include "gpu/PointEdit.h"
#include "gpu/SplatTransform.h"
#include "mesh/MeshClone.h"
#include "mesh/PageFootprint.h"
#include "mesh/ScratchPasses.h"
#include <format>

#include "Parallel.h"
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
    Domain Target{Domain::None};
    uint32_t RunCount{InvalidOffset};
    std::optional<RenderPayload> Payload{};
};
constexpr std::array MeshletFields{
    RenderField{.Offset = offsetof(MeshletRecord, TriangleOffset), .RunCount = offsetof(MeshletRecord, TriangleCount), .Payload = RenderPayload::TriangleIds},
    RenderField{.Offset = offsetof(MeshletRecord, VertexOffset), .RunCount = offsetof(MeshletRecord, VertexCount), .Payload = RenderPayload::VertexCorners},
    RenderField{.Offset = offsetof(MeshletRecord, LocalTriangleOffset), .RunCount = offsetof(MeshletRecord, TriangleCount), .Payload = RenderPayload::LocalTriangles},
    RenderField{offsetof(MeshletRecord, Primitive), Domain::Primitive},
    RenderField{offsetof(MeshletRecord, GroupIndex), Domain::Group},
    RenderField{offsetof(MeshletRecord, RefinedGroup), Domain::Group},
};
constexpr std::array GroupLinkFields{
    RenderField{.Offset = offsetof(ClusterGroupLinks, MemberOffset), .RunCount = offsetof(ClusterGroupLinks, MemberCount), .Payload = RenderPayload::GroupClusters},
    RenderField{.Offset = offsetof(ClusterGroupLinks, ProxyOffset), .RunCount = offsetof(ClusterGroupLinks, ProxyCount), .Payload = RenderPayload::GroupClusters},
};
constexpr std::array PrimitiveFields{RenderField{offsetof(PrimitiveRecord, PrimitiveMaterialOffset)}};
constexpr std::array PrimitiveHandle{RenderField{0u, Domain::Primitive}};

// Mirrors share the allocations of another arena.
// Store record-relative References handles or InvalidOffset and use half-open handle ranges for spans.
struct ArenaInfo {
    uint32_t Bits{};
    const char *Name{};
    bool Mirror{false};
    Domain Elements{Domain::None}; // Indexed by the domain's range, by block for BlockIndexed
    bool BlockIndexed{false};
    Domain Layer{Domain::None}; // Record ranges indexed by this domain
    std::optional<AttributeType> Named{}; // Attribute table range type
    Domain References{Domain::None};
    bool ReferenceSpan{false};
    std::span<const RenderField> Fields{};
    bool RenderRange{false}; // Copy only with render records
    bool Membership{false}; // Live bits or counts, which the CPU reads before queued copies run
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
    f(b.Skin, LayerInfo{Domain::Vertex, AttributesChanged, "Skin"}, [](const R &r) { return r.StoredSkinGroups(); }, [](auto &r) { return &r.Skin; });
    f(b.Morph, LayerInfo{Domain::Vertex, DeformChanged, "Morph"}, [](const R &r) { return r.StoredTargets(); }, [](auto &r) { return &r.Morph; });
    f(b.CornerSectors, LayerInfo{Domain::Halfedge, 0u, "CornerSector"}, [](const R &r) { return uint32_t(r.CornerSectors.Count != 0u); }, [](auto &r) { return &r.CornerSectors; });
    f(b.NormalSectors, LayerInfo{Domain::Halfedge, 0u, "NormalSector"}, [](const R &r) { return uint32_t(r.NormalSectors.Count != 0u); }, [](auto &r) { return &r.NormalSectors; });
    constexpr std::array OwnerNames{"ElementMeshlets0", "ElementMeshlets1", "ElementMeshlets2"};
    for (uint32_t i = 0u; i < 3u; ++i) {
        f(b.Render.ElementMeshlets[i], LayerInfo{MeshStore::RenderDomain(i), 0u, OwnerNames[i], true}, [i](const R &r) { return uint32_t(r.ElementMeshlets[i].Count != 0u); }, [i](auto &r) { return &r.ElementMeshlets[i]; });
    }
}

constexpr std::array DomainNames{"none", "vertex", "halfedge", "edge", "face", "triangle", "meshlet", "primitive", "group"};
constexpr std::array LiveNames{"", "VertexLive", "FaceCornerLive", "EdgeLive", "FaceLive", "TriangleLive", "MeshletLive", "PrimitiveLive", "GroupLive"};
constexpr std::array BeforeNames{"", "VertexBefore", "FaceCornerBefore", "EdgeBefore", "FaceBefore", "TriangleBefore", "MeshletBefore", "PrimitiveBefore", "GroupBefore"};

void ForEachDomain(auto &&visit) {
    for (const auto domain : MeshStore::ElementDomains) visit(domain);
    for (const auto domain : MeshStore::RenderDomains) visit(domain);
}

// Visit tracked arenas in history order before derived arenas and mirrors after their masters.
// Pass the record range that owns the arena's values, or null for arrays indexed by a domain and unowned arenas.
void ForEachArena(auto &b, auto &&f) {
    using enum MeshStore::ChangeBits;
    ForEachDomain([&](Domain domain) {
        const uint32_t bits = IsRenderDomain(domain) ? 0u : uint32_t(TopologyChanged);
        WithDomain(b, domain, [&](auto &arena) {
            f(arena.Live, ArenaInfo{.Bits = bits, .Name = LiveNames[uint32_t(domain)], .Elements = domain, .BlockIndexed = true, .Membership = true}, NoAllocation);
            // Changed live bits list the changed blocks. Counts also change in later blocks.
            f(arena.Before, ArenaInfo{.Name = BeforeNames[uint32_t(domain)], .Mirror = true, .Elements = domain, .BlockIndexed = true, .Membership = true}, NoAllocation);
        });
    });
    f(b.Vertices, ArenaInfo{GeometryChanged, "Vertices", true, Domain::Vertex}, NoAllocation);
    f(b.FaceTriangles, ArenaInfo{.Bits = TopologyChanged, .Name = "FaceTriangleStart", .Mirror = true, .Elements = Domain::Face, .References = Domain::Triangle}, NoAllocation);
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
    f(b.Triangles, ArenaInfo{.Bits = TopologyChanged, .Name = "Triangle", .Mirror = true, .Elements = Domain::Triangle, .References = Domain::Halfedge}, NoAllocation);
    f(b.FaceCorners, ArenaInfo{.Bits = TopologyChanged, .Name = "FaceCorner", .Mirror = true, .Elements = Domain::Halfedge, .References = Domain::Vertex}, NoAllocation);
    f(b.EdgeHalfedges, ArenaInfo{.Bits = TopologyChanged, .Name = "EdgeHalfedge", .Mirror = true, .Elements = Domain::Edge, .References = Domain::Halfedge}, NoAllocation);
    f(b.OutgoingHalfedges, ArenaInfo{.Bits = TopologyChanged, .Name = "OutgoingHalfedge", .Mirror = true, .Elements = Domain::Vertex, .References = Domain::Halfedge}, NoAllocation);
    f(b.VertexCorners, ArenaInfo{TopologyChanged, "VertexCorner", true, Domain::Vertex}, NoAllocation);
    f(b.OppositeHalfedges, ArenaInfo{.Bits = TopologyChanged, .Name = "OppositeHalfedge", .Mirror = true, .Elements = Domain::Halfedge, .References = Domain::Halfedge}, NoAllocation);
    f(b.HalfedgeEdges, ArenaInfo{.Bits = TopologyChanged, .Name = "HalfedgeEdge", .Mirror = true, .Elements = Domain::Halfedge, .References = Domain::Edge}, NoAllocation);
    f(b.HalfedgeFaces, ArenaInfo{.Bits = TopologyChanged, .Name = "HalfedgeFace", .Mirror = true, .Elements = Domain::Halfedge, .References = Domain::Face}, NoAllocation);
    f(b.FaceRanges, ArenaInfo{.Bits = TopologyChanged, .Name = "FaceRange", .Mirror = true, .Elements = Domain::Face, .References = Domain::Halfedge, .ReferenceSpan = true}, NoAllocation);
    f(b.PointData, ArenaInfo{TopologyChanged, "PointData"}, [](auto &e) { return &e.PointData; });
    f(b.TetPositions, ArenaInfo{0, "TetPosition"}, NoAllocation);
    f(b.TetEdgeIndices, ArenaInfo{0, "TetEdgeIndex"}, NoAllocation);
    f(b.SoundVertices, ArenaInfo{}, NoAllocation);
    f(b.VertexAggregates, ArenaInfo{0, nullptr, true, Domain::Vertex, true}, NoAllocation);
    f(b.EdgeAggregates, ArenaInfo{0, nullptr, true, Domain::Edge, true}, NoAllocation);
    f(b.FaceAggregates, ArenaInfo{0, nullptr, true, Domain::Face, true}, NoAllocation);
    f(b.BaseVertexNormals, ArenaInfo{0, "BaseVertexNormal", true, Domain::Vertex}, NoAllocation);
    f(b.BaseFaceNormals, ArenaInfo{0, "BaseFaceNormal", true, Domain::Face}, NoAllocation);
    constexpr std::array ValueNames{"AttributeFloats", "AttributeVec2s", "AttributeVec3s", "AttributeVec4s", "AttributeInts", "AttributeBools"};
    for (uint32_t i = 0u; i < AttributeTypes.size(); ++i) {
        WithAttributeValues(b.Named, AttributeTypes[i], [&](auto &values) {
            f(values, ArenaInfo{.Bits = AttributesChanged, .Name = ValueNames[i], .Named = AttributeTypes[i]}, NoAllocation);
        });
    }
    auto &render = b.Render;
    f(render.ExtrasFaces, ArenaInfo{0, "ExtrasFaces"}, NoAllocation);
    f(render.ExtrasEdges, ArenaInfo{0, "ExtrasEdges"}, NoAllocation);
    f(render.Meshlets, ArenaInfo{.Name = "Meshlets", .Mirror = true, .Elements = Domain::Meshlet, .Fields = MeshletFields}, NoAllocation);
    f(render.PositionDirty, ArenaInfo{.Name = "PositionDirty", .Mirror = true, .Elements = Domain::Meshlet, .BlockIndexed = true}, NoAllocation);
    f(render.MeshletTriangleIds, ArenaInfo{.Name = "MeshletTriangleIds", .RenderRange = true}, [](auto &e) { return &e.MeshletTriangles.Values; });
    f(render.MeshletVertexCorners, ArenaInfo{.Name = "MeshletVertexCorners", .RenderRange = true}, [](auto &e) { return &e.MeshletVertices.Values; });
    f(render.MeshletLocalTriangles, ArenaInfo{.Name = "MeshletLocalTriangles", .RenderRange = true}, [](auto &e) { return &e.MeshletLocalTriangles.Values; });
    f(render.ClusterGroups, ArenaInfo{.Name = "ClusterGroups", .Mirror = true, .Elements = Domain::Group}, NoAllocation);
    f(render.GroupLinks, ArenaInfo{.Name = "GroupLinks", .Mirror = true, .Elements = Domain::Group, .Fields = GroupLinkFields}, NoAllocation);
    f(render.DirtyGroups, ArenaInfo{.Name = "DirtyGroups", .Mirror = true, .Elements = Domain::Group, .BlockIndexed = true}, NoAllocation);
    f(render.GroupClusterIds, ArenaInfo{.Name = "GroupClusterIds", .RenderRange = true}, [](auto &e) { return &e.GroupClusters.Values; });
    f(render.LodNodes, ArenaInfo{.Name = "LodNodes", .RenderRange = true}, [](auto &e) { return &e.LodNodes; });
    f(render.Primitives, ArenaInfo{.Name = "Primitives", .Mirror = true, .Elements = Domain::Primitive, .Fields = PrimitiveFields}, NoAllocation);
    f(render.PrimitiveRoutes, ArenaInfo{.Name = "PrimitiveRoutes", .Fields = PrimitiveHandle, .RenderRange = true}, [](auto &e) { return &e.PrimitiveRoutes; });
    // Rebuild GPU runtime slots on restore and exclude them from history.
    f(render.MeshRecords, ArenaInfo{}, NoAllocation);
}

template<typename Arena> using ArenaValue = decltype(std::declval<const Arena &>().Get(Range{}))::value_type;

constexpr uint32_t BlockSizeOf(Domain domain) { return IsRenderDomain(domain) ? RenderBlockSize : MeshElementBlockSize; }
// Visit (arena, info, bytes per block) for each array indexed by the domain's range, starting with its live bits.
void ForEachDomainArray(auto &b, Domain domain, auto &&f) {
    ForEachArena(b, [&](auto &arena, const ArenaInfo &info, auto &&) {
        if (info.Elements == domain) f(arena, info, sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>) * (info.BlockIndexed ? 1u : BlockSizeOf(domain)));
    });
}

constexpr uvec2 NoFan{InvalidOffset, 0u};
constexpr bool SelectableDomain(Domain domain) { return domain == Domain::Vertex || domain == Domain::Edge || domain == Domain::Face; }
// The domain's index in Change::Blocks, or InvalidOffset for an unlisted domain.
constexpr uint32_t ChangeIndex(Domain domain) { return domain == Domain::Vertex ? 0u : domain == Domain::Edge ? 1u :
                                                    domain == Domain::Face                                    ? 2u :
                                                    domain == Domain::Halfedge                                ? 3u :
                                                                                                                InvalidOffset; }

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
    if (!count) return;
    buffer.CaptureWrite(to * stride, count * stride);
    copies.Copy(buffer, {.Source = from * stride, .Destination = to * stride, .Bytes = count * stride});
}

// Grow an allocation to at least `count` values and return whether it changed.
bool GrowRange(auto &pool, ArenaRange &range, uint32_t count) {
    Range allocated{range.Values.Offset, range.Capacity};
    if (!pool.Grow(allocated, range.Values.Count, count)) return false;
    range = {{allocated.Offset, range.Values.Count}, allocated.Count};
    return true;
}
Range AllocationOf(const ArenaRange &range) { return {range.Values.Offset, range.Capacity}; }
// Cover at least `blocks` blocks with meshlet owners and return whether the range changed.
// Added elements have no owners, and erased elements keep theirs until render repair reads them.
bool GrowOwners(auto &owners, Range &range, uint32_t blocks) {
    const auto held = range.Count;
    if (!owners.Values.Grow(range, held, blocks)) return false;
    owners.Clear(range, {held, range.Count - held});
    return true;
}

// Visit parts of `count` handles that each stay within one block when they start at `first` and at zero.
void ForEachBlockPart(uint32_t first, uint32_t count, auto &&visit) {
    for (uint32_t h = 0u; h < count;) {
        const auto part = std::min({MeshElementBlockSize - h % MeshElementBlockSize, MeshElementBlockSize - (first + h) % MeshElementBlockSize, count - h});
        visit(h, part);
        h += part;
    }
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

std::span<const uint32_t> WordsOf(const BufferArena<SelectionBlock> &masks, Range blocks) { return masks.Buffer.GetSpan<uint32_t>({blocks.Offset * MeshElementBlockWords, blocks.Count * MeshElementBlockWords}); }

void CopyRender(MeshStore::Record &to, const MeshStore::Record &from) {
    for (const auto domain : MeshStore::RenderDomains) DomainRange(to, domain) = DomainRange(from, domain);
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
    return std::ranges::any_of(MeshStore::RenderDomains, [&](Domain domain) { return bool(DomainRange(r, domain)); });
}

bool MaskAny(const BufferArena<uint32_t> &masks, const MeshElements &range) { return std::ranges::any_of(masks.Get(range.Blocks.Values), std::identity{}); }

// The addresses of the blocks in use of a 256-element domain.
Range AddressesOf(const MeshElements &range) { return {range.Blocks.Values.Offset * MeshElementBlockSize, range.Blocks.Values.Count * MeshElementBlockSize}; }
std::vector<uint32_t> Consecutive(Range range) { return std::views::iota(range.Offset, range.Offset + range.Count) | std::ranges::to<std::vector>(); }

void CaptureRange(const auto &arena, Range range) {
    using Value = ArenaValue<std::remove_cvref_t<decltype(arena)>>;
    arena.Buffer.CaptureWrite(uint64_t(range.Offset) * sizeof(Value), uint64_t(range.Count) * sizeof(Value));
}
void ZeroRange(auto &arena, Range range) {
    if (!range.Count) return;
    const auto values = arena.GetMutable(range);
    std::memset(static_cast<void *>(values.data()), 0, values.size_bytes());
}
void ZeroDomainBlocks(MeshArenas &buffers, Domain domain, Range blocks) {
    if (!blocks.Count) return;
    ForEachDomainArray(buffers, domain, [&](auto &arena, const ArenaInfo &info, uint64_t bytes) {
        if (!info.Tracked()) return;
        const auto values = arena.Buffer.GetMutableRange(blocks.Offset * bytes, blocks.Count * bytes);
        std::memset(values.data(), 0, values.size());
    });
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

bool MaskHas(const BufferArena<uint32_t> &masks, uint32_t address) { return masks.Get({address / RenderBlockSize, 1u})[0] >> address % RenderBlockSize & 1u; }
void MaskSet(BufferArena<uint32_t> &masks, uint32_t address) {
    if (!MaskHas(masks, address)) masks.GetMutable({address / RenderBlockSize, 1u})[0] |= 1u << address % RenderBlockSize;
}
void MaskClear(BufferArena<uint32_t> &masks, uint32_t address) {
    if (MaskHas(masks, address)) masks.GetMutable({address / RenderBlockSize, 1u})[0] &= ~(1u << address % RenderBlockSize);
}
bool MeshStore::HasDirtyPositions(const Record &r) const { return MaskAny(Buffers.Render.PositionDirty, r.MeshletData); }
bool MeshStore::HasDirtyGroups(const Record &r) const { return MaskAny(Buffers.Render.DirtyGroups, r.GroupData); }

MeshletPayloadSlots RenderArenas::PayloadSlots() const {
    return {MeshletTriangleIds.Buffer.Slot, MeshletVertexCorners.Buffer.Slot, MeshletLocalTriangles.Buffer.Slot};
}

AttributeArenas::AttributeArenas(mtl::BufferContext &ctx)
    : Floats{ctx}, Vec2s{ctx}, Vec3s{ctx}, Vec4s{ctx}, Ints{ctx}, Bools{ctx} {}

MeshArenas::MeshArenas(mtl::BufferContext &ctx)
    : Vertices{ctx},
      FaceTriangles{ctx},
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
      PointData{ctx},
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
    struct DomainStream {
        mtl::Buffer *Buffer;
        Domain Elements;
        uint64_t BlockBytes;
        uint32_t Bits;
    };
    struct AttributeStream {
        mtl::Buffer *Buffer;
        uint32_t Stride;
        AttributeType Type;
    };
    struct IndexedRecord {
        std::array<uint32_t, ElementDomains.size()> FirstBlocks;
        std::vector<std::pair<mtl::Buffer *, uint64_t>> Extents;
        IndexedRecord() { FirstBlocks.fill(InvalidOffset); }
    };
    store::Records Entries, Free, Attributes;
    // Index allocations by their disjoint starting byte offsets, and each domain's ranges by their first blocks.
    std::unordered_map<mtl::Buffer *, std::map<uint64_t, Extent>> Ranges;
    std::array<std::map<uint64_t, Extent>, ElementDomains.size()> Blocks;
    std::vector<DomainStream> Streams;
    std::vector<AttributeStream> AttributeStreams;
    std::vector<IndexedRecord> Indexed;
    std::vector<uint32_t> Dirty;
    // Records whose attributes a restore added, removed or replaced. Their values can move without a page change.
    std::vector<uint32_t> Rebound;
    bool AllDirty{true};

    HistoryState(MeshStore &mesh, store::History &history) : Entries(mesh.Records), Free(mesh.FreeIds), Attributes(mesh.NamedAttributes) {
        Entries.CollectChanged = true;
        history.Track(Entries, "mesh.entries", 0);
        history.Track(Free, "mesh.free", 0);
        Attributes.CollectChanged = true;
        history.Track(Attributes, "mesh.attributes", 0);
    }

    // Visit the extents that overlap [begin, end).
    static void ForEachOverlap(const std::map<uint64_t, Extent> &extents, uint64_t begin, uint64_t end, auto &&visit) {
        auto it = extents.upper_bound(begin);
        if (it != extents.begin() && std::prev(it)->second.End > begin) --it;
        for (; it != extents.end() && it->first < end; ++it) visit(it->first, it->second);
    }
    void Unindex(uint32_t id) {
        const auto erase = [&](std::map<uint64_t, Extent> &extents, uint64_t begin) {
            if (const auto it = extents.find(begin); it != extents.end() && it->second.Id == id) extents.erase(it);
        };
        auto &indexed = Indexed[id];
        for (uint32_t d = 0u; d < Blocks.size(); ++d) erase(Blocks[d], indexed.FirstBlocks[d]);
        for (const auto [buffer, begin] : indexed.Extents) erase(Ranges[buffer], begin);
        indexed = {};
    }
    void IndexRecord(MeshStore &mesh, uint32_t id, std::vector<std::pair<uint32_t, Domain>> &placed) {
        if (Indexed.size() <= id) Indexed.resize(id + 1u);
        const auto held = Indexed[id].FirstBlocks;
        Unindex(id);
        if (id >= mesh.Records.size() || !mesh.Records[id].Alive) return;
        auto &indexed = Indexed[id];
        for (uint32_t d = 0u; d < Blocks.size(); ++d) {
            const auto blocks = DomainRange(mesh.Records[id], ElementDomains[d]).Blocks.Values;
            if (!blocks.Count) continue;
            indexed.FirstBlocks[d] = blocks.Offset;
            Blocks[d][blocks.Offset] = {uint64_t(blocks.Offset) + blocks.Count, id, 0u};
            if (blocks.Offset != held[d]) placed.emplace_back(id, ElementDomains[d]);
        }
        ForEachArena(mesh.Buffers, [&](auto &arena, const ArenaInfo &info, auto &&ranges) {
            if (!info.Tracked() || info.RenderRange) return;
            constexpr auto Stride = sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>);
            if (const auto *range = ranges(mesh.Records[id]); range && range->Count) {
                const auto begin = uint64_t(range->Offset) * Stride;
                Ranges[&arena.Buffer][begin] = {uint64_t(range->Offset + range->Count) * Stride, id, info.Bits};
                indexed.Extents.emplace_back(&arena.Buffer, begin);
            }
        });
    }
    // Return record domains that start at another block than when last indexed.
    // Their contents can differ without a page change, so index before a restore moves them.
    std::vector<std::pair<uint32_t, Domain>> Index(MeshStore &mesh) {
        std::vector<std::pair<uint32_t, Domain>> placed;
        if (!AllDirty && Dirty.empty()) return placed;
        const profile::CpuScope scope{"MeshStoreIndexHistory"};
        if (AllDirty) {
            for (auto &[buffer, ranges] : Ranges) ranges.clear();
            for (auto &blocks : Blocks) blocks.clear();
            Indexed.clear();
            for (uint32_t id = 0; id < mesh.Records.size(); ++id) IndexRecord(mesh, id, placed);
        } else {
            SortUnique(Dirty);
            for (const auto id : Dirty) IndexRecord(mesh, id, placed);
        }
        Dirty.clear();
        AllDirty = false;
        return placed;
    }
};

MeshStore::MeshStore(mtl::BufferContext &ctx)
    : Buffers{ctx},
      SlotTable{
          .Vertices = Buffers.Vertices.Buffer.Slot,
          .FaceTriangleStart = Buffers.FaceTriangles.Buffer.Slot,
          .PrimitiveMaterial = Buffers.PrimitiveMaterials.Buffer.Slot,
          .TetPosition = Buffers.TetPositions.Buffer.Slot,
          .TetEdgeIndex = Buffers.TetEdgeIndices.Buffer.Slot,
          .SoundVertex = Buffers.SoundVertices.Buffer.Slot,
          .BaseVertexNormal = Buffers.BaseVertexNormals.Buffer.Slot,
          .BaseFaceNormal = Buffers.BaseFaceNormals.Buffer.Slot,
      } {}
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
    });
    Tracked = std::make_unique<HistoryState>(*this, history);
    ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&) {
        if (!info.Tracked()) return;
        const auto stride = uint32_t(sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>));
        if (info.Named) Tracked->AttributeStreams.push_back({&arena.Buffer, stride, *info.Named});
        else if (info.Elements == Domain::None || IsRenderDomain(info.Elements) || (info.Membership && !info.Bits)) Tracked->Ranges.try_emplace(&arena.Buffer);
        else Tracked->Streams.push_back({&arena.Buffer, info.Elements, info.BlockIndexed ? stride : uint64_t(stride) * MeshElementBlockSize, info.Bits});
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

void MeshStore::Discard(Version &version) {
    Restore(version);
    Release(version);
    // Only the pin and its restore ended a step, so no state kept in between reads the meshes of the pinned step.
    if (Step == version.Step + 2) Step = version.Step;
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
    Version version{.Step = Step++};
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
    IndexHistory();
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

store::Hash128 MeshStore::KeepState(std::span<const uint32_t> growing) {
    for (const auto id : growing) LeaveRoom(id);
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
    // Return none for an unavailable state or a dead record.
    std::optional<Record> StoredRecord(uint32_t id) {
        if (!Held()) return {};
        auto record = PageRecord<Record>(Slot(Meshes.OwnerOf.at(&Meshes.Tracked->Entries), id / store::RecordsPerPage), id % store::RecordsPerPage);
        return !Failed && record && record->Alive ? std::move(record) : std::nullopt;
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
} // namespace

std::optional<uint32_t> MeshStore::CloneStored(store::Hash128 state, uint32_t source, StateReaders &readers) {
    const profile::CpuScope scope{"CloneStored"};
    auto &reader = ReaderOf(*this, readers, state);
    const auto stored = reader.StoredRecord(source);
    if (!stored) return {};
    const auto id = AcquireId({.Alive = true});
    if (RestoreStored(reader, *stored, id, RestoreMode::Clone)) return id;
    Release(id);
    return {};
}

std::optional<MeshStore::Change> MeshStore::RestoreRecord(store::Hash128 state, uint32_t id, StateReaders &readers, bool refreshed) {
    const profile::CpuScope scope{"RestoreRecord"};
    if (!Tracked || id >= Records.size() || !Records[id].Alive) return {};
    auto &reader = ReaderOf(*this, readers, state);
    const auto stored = reader.StoredRecord(id);
    if (!stored) return {};
    auto change = RestoreStored(reader, *stored, id, refreshed ? RestoreMode::ReplacePositions : RestoreMode::Replace);
    if (!change) throw std::runtime_error("The recorded mesh state lost pages its record needs.");
    return change;
}

std::optional<MeshStore::Change> MeshStore::RestoreStored(StoredState &reader, const Record &stored, uint32_t id, RestoreMode mode) {
    const bool clone = mode == RestoreMode::Clone;
    const auto copy_differing = [&](const mtl::Buffer &buffer, uint64_t first, uint64_t end) {
        const auto k = reader.OwnerOf(buffer);
        bool any = false;
        ForEachDifferingExtent(reader.Differing(k), reader.PageBytes(k), first, end, [&](uint64_t lo, uint64_t hi) {
            reader.Copy(buffer, lo, lo, hi - lo);
            any = true;
        });
        return any;
    };
    auto &live = WriteRecord(id);
    Change change{id, EntryChanged};
    const auto holds_selection = [&](const mtl::Buffer &buffer) {
        return &buffer == &Buffers.SelectionSummary.Buffer || std::ranges::any_of(SelectionDomains, [&](Domain domain) { return &buffer == &SelectionArena(Buffers, domain).Buffer; });
    };
    const auto changed_blocks = [&](Domain domain, Range blocks) {
        if (const auto index = ChangeIndex(domain); index != InvalidOffset) change.Blocks[index].append_range(Consecutive(blocks));
    };
    const auto stored_differs = [&](const mtl::Buffer &buffer, uint64_t first, uint64_t end) {
        const auto k = reader.OwnerOf(buffer);
        const auto page = reader.PageBytes(k);
        const auto &bytes = reader.Slot(k, first / page);
        const auto at = first % page, size = end - first;
        const auto held = std::span<const std::byte>{buffer.Contents()}.subspan(first, size);
        if (bytes.size() < at + size) return std::ranges::any_of(held, [](std::byte b) { return b != std::byte{}; });
        return std::memcmp(bytes.data() + at, held.data(), size) != 0;
    };
    // Append the changed handles between two byte offsets of a vertex range that starts at byte `base`.
    const auto changed_vertices = [&](uint64_t first, uint64_t end, uint64_t base) {
        constexpr auto Stride = uint64_t(sizeof(Vertex));
        const auto &vertices = Buffers.Vertices.Buffer;
        auto lo = first, hi = end;
        while (lo < hi && !stored_differs(vertices, lo, lo + Stride)) lo += Stride;
        if (lo >= hi) return false;
        while (hi > lo && !stored_differs(vertices, hi - Stride, hi)) hi -= Stride;
        change.VertexRanges.push_back({uint32_t((lo - base) / Stride), uint32_t((hi - lo) / Stride)});
        return true;
    };
    // Give `to` the size of `from` where it is, at the stored place or at a new one, and return whether it stayed.
    const auto place_range = [&](auto &arena, Range from, Range &to) {
        if (from.Count && to.Count && to.Offset == from.Offset) {
            arena.Shrink(to, from.Count);
            if (to.Count == from.Count || arena.Extend(to, from.Count - to.Count)) return true;
        }
        if (to.Count) arena.Release(to);
        if (!from.Count) to = {};
        else to = !clone && arena.Reserve(from) ? from : arena.Allocate(from.Count);
        return false;
    };
    // Coalesce fan copies when source and destination runs both continue.
    const auto append_items = [](std::vector<uvec3> &runs, uint32_t from, uint32_t to, uint32_t count) {
        if (!runs.empty() && runs.back().x + runs.back().z == from && runs.back().y + runs.back().z == to) runs.back().z += count;
        else runs.push_back({from, to, count});
    };
    // Compare the fans of the first `kept` blocks with the stored ones and replace all others, using one item run per block.
    const auto restore_fans = [&](uint32_t from, uint32_t to, uint32_t count, uint32_t kept) {
        const auto corners = reader.OwnerOf(Buffers.VertexCorners.Buffer), items = reader.OwnerOf(Buffers.VertexFans.Items.Buffer);
        if (kept == count && reader.Differing(corners).empty() && reader.Differing(items).empty()) return;
        std::vector<Range> unchanged;
        std::vector<uvec2> released;
        std::vector<uvec3> item_runs;
        for (uint32_t b = 0u; b < count; ++b) {
            const Range block{(to + b) * MeshElementBlockSize, MeshElementBlockSize};
            std::array<uvec2, MeshElementBlockSize> roots;
            reader.Read(Buffers.VertexCorners.Buffer, uint64_t(from + b) * sizeof(roots), std::as_writable_bytes(std::span{roots}));
            const auto live_roots = Buffers.VertexCorners.Get(block);
            std::bitset<MeshElementBlockSize> rewritten;
            released.clear();
            uint32_t item_count = 0u;
            for (uint32_t i = 0u; i < MeshElementBlockSize; ++i) {
                if (b < kept && roots[i] == live_roots[i]) {
                    AppendRange(unchanged, {roots[i].x, roots[i].y});
                    continue;
                }
                if (b < kept && live_roots[i].y) released.push_back(live_roots[i]);
                item_count += roots[i].y;
                rewritten.set(i);
            }
            if (rewritten.none()) continue;
            Buffers.VertexFans.Release(released);
            auto next = item_count ? Buffers.VertexFans.Items.Allocate(item_count).Offset : 0u;
            for (uint32_t i = 0u; i < MeshElementBlockSize; ++i) {
                if (!rewritten[i] || !roots[i].y) continue;
                append_items(item_runs, roots[i].x, next, roots[i].y);
                roots[i].x = std::exchange(next, next + roots[i].y);
            }
            std::ranges::copy(roots, Buffers.VertexCorners.GetMutable(block).begin());
            change.Bits |= TopologyChanged;
            changed_blocks(Domain::Vertex, {b, 1u});
        }
        for (const auto range : unchanged) copy_differing(Buffers.VertexFans.Items.Buffer, uint64_t(range.Offset) * sizeof(uvec2), uint64_t(range.Offset + range.Count) * sizeof(uvec2));
        for (const auto run : item_runs) reader.Copy(Buffers.VertexFans.Items.Buffer, uint64_t(run.x) * sizeof(uvec2), uint64_t(run.y) * sizeof(uvec2), uint64_t(run.z) * sizeof(uvec2));
    };
    const auto restore_domain = [&](Domain domain) {
        const auto &source = DomainRange(stored, domain);
        auto &target = DomainRange(live, domain);
        if (!source && !target) return;
        const auto from = source.Blocks.Values, held = target.Blocks.Values;
        auto to = AllocationOf(target.Blocks);
        const bool stayed = WithDomain(Buffers, domain, [&](auto &arena) { return place_range(arena.Live, AllocationOf(source.Blocks), to); });
        const auto kept = stayed ? std::min(from.Count, held.Count) : 0u;
        if (domain == Domain::Vertex) {
            const auto roots = Buffers.VertexCorners.Get({(held.Offset + kept) * MeshElementBlockSize, (held.Count - kept) * MeshElementBlockSize});
            Buffers.VertexFans.Release(roots | std::views::filter([](uvec2 root) { return root.y != 0u; }));
        }
        MirrorDomain(domain);
        ForEachDomainArray(Buffers, domain, [&](auto &arena, const ArenaInfo &info, uint64_t bytes) {
            if (!info.Tracked() || &arena.Buffer == &Buffers.VertexCorners.Buffer || !from.Count) return;
            const auto first = to.Offset * bytes, end = first + from.Count * bytes;
            if (clone && holds_selection(arena.Buffer)) {
                std::ranges::fill(arena.Buffer.GetMutableRange(first, end - first), std::byte{});
                return;
            }
            // Another record can have written the blocks after `kept` since the differing pages were found, so copy them in full.
            const auto kept_end = first + kept * bytes;
            if (kept < from.Count) {
                reader.Copy(arena.Buffer, (from.Offset + kept) * bytes, kept_end, end - kept_end);
                change.Bits |= info.Bits;
            }
            if (!kept) return;
            const auto k = reader.OwnerOf(arena.Buffer);
            ForEachDifferingExtent(reader.Differing(k), reader.PageBytes(k), first, kept_end, [&](uint64_t extent, uint64_t extent_end) {
                for (auto lo = extent; lo < extent_end;) {
                    const auto block = uint32_t((lo - first) / bytes);
                    const auto hi = std::min(extent_end, first + (block + 1u) * bytes);
                    const bool differs = &arena.Buffer == &Buffers.Vertices.Buffer ? changed_vertices(lo, hi, first) : stored_differs(arena.Buffer, lo, hi);
                    if (differs) {
                        reader.Copy(arena.Buffer, lo, lo, hi - lo);
                        change.Bits |= info.Bits;
                        if (!info.Membership || info.Bits) changed_blocks(domain, {block, 1u});
                    }
                    lo = hi;
                }
            });
        });
        const Range added{kept, from.Count - kept};
        changed_blocks(domain, added);
        if (domain == Domain::Vertex) {
            if (source.Count && added.Count) change.VertexRanges.push_back({added.Offset * MeshElementBlockSize, added.Count * MeshElementBlockSize});
            restore_fans(from.Offset, to.Offset, from.Count, kept);
        }
        if (!stayed || from.Count != held.Count || source.Count != target.Count) change.Bits |= TopologyChanged;
        target = {.Blocks = {{to.Offset, from.Count}, to.Count}, .Count = source.Count, .Revision = target.Revision + uint32_t((change.Bits & TopologyChanged) != 0u)};
    };
    for (const auto domain : ElementDomains) {
        if (domain != Domain::Triangle) restore_domain(domain);
    }
    const auto values_differ = [&](const auto &arena, Range from, Range to) {
        constexpr auto Stride = uint64_t(sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>));
        if (from.Offset != to.Offset || from.Count != to.Count) return true;
        const auto k = reader.OwnerOf(arena.Buffer);
        bool differs = false;
        ForEachDifferingExtent(reader.Differing(k), reader.PageBytes(k), from.Offset * Stride, uint64_t(from.Offset + from.Count) * Stride, [&](uint64_t lo, uint64_t hi) { differs = differs || stored_differs(arena.Buffer, lo, hi); });
        return differs;
    };
    // Compare the attributes by name, domain and type.
    const auto attributes_match = [&] {
        const auto stored_attribute = [&](uint32_t attribute) { return reader.StoredAttribute(attribute); };
        const auto live_attribute = [&](uint32_t attribute) { return NamedAttributes[attribute]; };
        const auto same = [](const NamedAttribute &a, const NamedAttribute &b) { return a.Name == b.Name && a.Domain == b.Domain && a.Type == b.Type; };
        return std::ranges::is_permutation(reader.StoredAttributesOf(stored.StoreId), reader.LiveAttributesOf(id), same, stored_attribute, live_attribute);
    };
    const auto cluster_values_match = [&] {
        return std::ranges::all_of(reader.StoredAttributesOf(stored.StoreId), [&](uint32_t attribute) {
            const auto entry = reader.StoredAttribute(attribute);
            return !IsClusterName(entry.NameView()) || WithAttributeValues(Buffers.Named, entry.Type, [&](const auto &values) { return !values_differ(values, entry.Values, NamedAttributes[FindAttribute(id, entry.NameView())].Values); });
        });
    };
    // Retain live triangulation and render data if only positions changed among render inputs.
    const bool live_render = mode == RestoreMode::ReplacePositions && live.RenderTopologies != 0u && !(change.Bits & TopologyChanged) && stored.Classification == live.Classification && attributes_match() &&
        cluster_values_match() && !values_differ(Buffers.PrimitiveMaterials, stored.PrimitiveMaterials, live.PrimitiveMaterials);
    change.LiveRender = live_render;
    if (!live_render) restore_domain(Domain::Triangle);
    // A clone keeps its empty render data.
    const bool keeps_render = clone || live_render;
    for (const auto domain : keeps_render ? std::span<const Domain>{} : std::span{RenderDomains}) restore_domain(domain);
    const auto restore_range = [&](auto &arena, Range from, Range &to, uint32_t count) {
        constexpr auto Stride = uint64_t(sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>));
        const auto held = to.Count;
        const auto kept = place_range(arena, from, to) ? std::min(held, count) : 0u;
        if (!from.Count) return held != 0u;
        const bool differs = kept && copy_differing(arena.Buffer, uint64_t(from.Offset) * Stride, uint64_t(from.Offset + kept) * Stride);
        if (kept == count) return differs;
        // Another record can have written the values after `kept` since the differing pages were found, so copy them in full.
        reader.Copy(arena.Buffer, uint64_t(from.Offset + kept) * Stride, uint64_t(to.Offset + kept) * Stride, uint64_t(count - kept) * Stride);
        return true;
    };
    ForEachLayer(Buffers, [&](auto &layer, const LayerInfo &info, auto &&, auto &&range) {
        if (keeps_render && info.Render) return;
        if (restore_range(layer.Values, *range(stored), *range(live), range(stored)->Count)) change.Bits |= info.Bits | AttributesChanged;
    });
    const auto is_payload = [&](const mtl::Buffer &buffer) {
        return std::ranges::any_of(RenderPayloads, [&](RenderPayload payload) { return WithPayload(Buffers.Render, stored, payload, [&](auto &pool, const ArenaRange &) { return &pool.Buffer == &buffer; }); });
    };
    ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&ranges) {
        if (!info.Tracked() || info.Layer != Domain::None || !ranges(stored) || is_payload(arena.Buffer)) return;
        if ((keeps_render && info.RenderRange) || (clone && holds_selection(arena.Buffer))) return;
        if (restore_range(arena, *ranges(stored), *ranges(live), ranges(stored)->Count)) change.Bits |= info.Bits ? info.Bits : EntryChanged;
    });
    for (const auto payload : keeps_render ? std::span<const RenderPayload>{} : std::span{RenderPayloads}) {
        WithPayload(Buffers.Render, stored, payload, [&](auto &pool, const ArenaRange &from) {
            WithPayload(Buffers.Render, live, payload, [&](auto &, ArenaRange &to) {
                auto allocated = AllocationOf(to);
                restore_range(pool, AllocationOf(from), allocated, from.Values.Count);
                to = {{allocated.Offset, from.Values.Count}, allocated.Count};
            });
        });
    }
    std::vector<std::pair<uint32_t, NamedAttribute>> live_attributes;
    if (!clone) {
        for (const auto attribute : reader.LiveAttributesOf(id)) live_attributes.emplace_back(attribute, NamedAttributes[attribute]);
    }
    std::vector<bool> matched(live_attributes.size());
    for (const auto attribute : reader.StoredAttributesOf(stored.StoreId)) {
        const auto entry = reader.StoredAttribute(attribute);
        const auto found = std::ranges::find_if(live_attributes, [&](const auto &candidate) { return candidate.second.NameView() == entry.NameView(); });
        const bool reuse = found != live_attributes.end() && found->second.Domain == entry.Domain && found->second.Type == entry.Type;
        if (found != live_attributes.end()) matched[size_t(found - live_attributes.begin())] = true;
        if (found != live_attributes.end() && !reuse) {
            ReleaseAttribute(found->first);
            found->second = {};
        }
        Range values = reuse ? found->second.Values : Range{};
        const bool differs = WithAttributeValues(Buffers.Named, entry.Type, [&](auto &arena) { return restore_range(arena, entry.Values, values, entry.Values.Count); });
        // The bounds of clusters and rays contain the extents of splats.
        if (differs && (entry.NameView() == RotationName || entry.NameView() == ScaleName || entry.NameView() == OpacityName)) change.VertexRanges.assign(1u, {0u, entry.Values.Count * MeshElementBlockSize});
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
    if (reader.Failed) return {};
    {
        Record merged{stored};
        merged.StoreId = id;
        for (const auto domain : ElementDomains) DomainRange(merged, domain) = DomainRange(live, domain);
        ForEachArena(Buffers, [&](auto &, const ArenaInfo &info, auto &&ranges) {
            if (info.Tracked() && ranges(stored)) *ranges(merged) = *ranges(live);
        });
        CopyRender(merged, live);
        if (!keeps_render) {
            merged.Meshlets = stored.Meshlets;
            merged.MeshletRevision = stored.MeshletRevision;
            merged.Level0Count = stored.Level0Count;
            merged.RenderTopologies = stored.RenderTopologies;
            merged.ElementMeshletBlockCounts = stored.ElementMeshletBlockCounts;
        }
        merged.ExtrasFaces = live.ExtrasFaces;
        merged.ExtrasEdges = live.ExtrasEdges;
        live = merged;
    }
    if (live.PrimitiveMaterials.Offset != stored.PrimitiveMaterials.Offset) RebindPrimitiveMaterials(live);
    DerivedRecords[id] = {.NormalRevision = ++NextNormalRevision, .CreatedStep = DerivedRecords[id].CreatedStep};
    for (auto &blocks : change.Blocks) SortUnique(blocks);
    std::ranges::sort(change.VertexRanges, {}, &Range::Offset);
    return change;
}

void MeshStore::CaptureSelectionSummary(uint32_t id) {
    if (Tracked) CaptureRange(Buffers.SelectionSummary, Records.at(id).SelectionSummary);
}

void MeshStore::CaptureConnectivityWrite(uint32_t id) {
    const auto &record = Records.at(id);
    const auto vertices = AddressesOf(record.Vertices), corners = AddressesOf(record.FaceCorners), faces = AddressesOf(record.FaceData);
    CaptureRange(Buffers.OutgoingHalfedges, vertices);
    CaptureRange(Buffers.VertexCorners, vertices);
    CaptureRange(Buffers.OppositeHalfedges, corners);
    CaptureRange(Buffers.HalfedgeEdges, corners);
    CaptureRange(Buffers.HalfedgeFaces, corners);
    CaptureRange(Buffers.FaceRanges, faces);
    CaptureRange(Buffers.FaceTriangles, faces);
    CaptureRange(Buffers.Triangles, AddressesOf(record.TriangleData));
    CaptureRange(Buffers.EdgeHalfedges, AddressesOf(record.EdgeData));
}

void MeshStore::CaptureWeldWrite(uint32_t id) {
    if (!Tracked) return;
    const auto &record = Records.at(id);
    CaptureRange(Buffers.Vertices, AddressesOf(record.Vertices));
    CaptureRange(Buffers.FaceCorners, AddressesOf(record.FaceCorners));
    const Range vertices{0u, record.Vertices.Count};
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
    if (Tracked) (void)Tracked->Index(*this);
}

std::vector<MeshStore::Change> MeshStore::TakeChanges() {
    if (!Tracked) return {};
    // Map fan item changes through canonical roots and discard redundant item extents.
    Buffers.VertexFans.Items.Buffer.History()->TakeChangedExtents();
    const auto placed = Tracked->Index(*this);
    struct ChangedRange {
        uint32_t Id, Bits;
        Range Vertices{};
        uint32_t Domain{InvalidOffset}, Block{};
    };
    std::vector<ChangedRange> changed;
    for (const auto id : Tracked->Entries.TakeChanged()) changed.push_back({id, EntryChanged});
    for (const auto id : std::exchange(Tracked->Rebound, {})) changed.push_back({id, AttributesChanged});
    for (const auto &[buffer, ranges] : Tracked->Ranges) {
        // Use byte extents to exclude unchanged records sharing a page.
        for (const auto [begin, end] : buffer->History()->TakeChangedExtents()) {
            HistoryState::ForEachOverlap(ranges, begin, end, [&](uint64_t, const auto &extent) { changed.push_back({extent.Id, extent.Bits}); });
        }
    }
    for (const auto &stream : Tracked->Streams) {
        for (const auto [begin, end] : stream.Buffer->History()->TakeChangedExtents()) {
            const auto first_block = begin / stream.BlockBytes, last_block = (end + stream.BlockBytes - 1u) / stream.BlockBytes;
            HistoryState::ForEachOverlap(Tracked->Blocks[uint32_t(stream.Elements) - 1u], first_block, last_block, [&](uint64_t offset, const auto &extent) {
                for (auto block = std::max(first_block, offset); block < std::min(last_block, extent.End); ++block) {
                    Range vertices{};
                    if (stream.Bits == GeometryChanged) {
                        const auto stride = stream.BlockBytes / MeshElementBlockSize;
                        const auto start = std::max(begin / stride, block * MeshElementBlockSize), stop = std::min((end + stride - 1u) / stride, (block + 1u) * MeshElementBlockSize);
                        vertices = {uint32_t(start - offset * MeshElementBlockSize), uint32_t(stop - start)};
                    }
                    changed.push_back({extent.Id, stream.Bits, vertices, ChangeIndex(stream.Elements), uint32_t(block - offset)});
                }
            });
        }
    }
    for (const auto [id, domain] : placed) {
        const bool vertex = domain == Domain::Vertex;
        for (uint32_t b = 0u; b < DomainRange(Records[id], domain).Blocks.Values.Count; ++b) {
            changed.push_back({id, uint32_t(TopologyChanged) | (vertex ? uint32_t(GeometryChanged) : 0u), vertex ? Range{b * MeshElementBlockSize, MeshElementBlockSize} : Range{}, ChangeIndex(domain), b});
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
    return changes;
}

void MeshStore::MirrorDomain(ElementDomain domain) {
    const auto blocks = WithDomain(Buffers, domain, [](const auto &arena) { return arena.Live.Buffer.template Count<typename std::remove_cvref_t<decltype(arena)>::LiveBlock>(); });
    ForEachDomainArray(Buffers, domain, [&](auto &arena, const ArenaInfo &, uint64_t bytes) { arena.Buffer.SetUsedSize(std::max(arena.Buffer.UsedSize, blocks * bytes)); });
    if (SelectableDomain(domain)) Buffers.Query.Reserve(blocks * MeshElementBlockSize);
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
    if (!changed.empty()) {
        ForEachDomain([&](Domain domain) { MirrorDomain(domain); });
        Buffers.Render.MeshRecords.Mirror({0, uint32_t(Records.size())});
    }
    const auto noted = Restructured.size();
    for (const auto attribute : Tracked->Attributes.TakeChanged()) IndexAttribute(attribute);
    Tracked->Rebound.append_range(Restructured | std::views::drop(noted));
    IndexedAttributes.resize(NamedAttributes.size());
}

void MeshStore::InitializeVertexNormals(uint32_t id, std::span<const vec3> normals) {
    const auto &vertices = Records.at(id).Vertices;
    if (normals.empty()) std::ranges::fill(Buffers.BaseVertexNormals.GetMutable(AddressesOf(vertices)), vec3{0});
    else std::ranges::copy(normals, Buffers.BaseVertexNormals.GetMutable(Buffers.Vertices.Dense(vertices)).begin());
}

void MeshStore::PublishOffsets(const Record &record) {
    auto &gpu = Buffers.Render.MeshRecords.GetMutable({record.StoreId, 1u})[0];
    gpu.Connectivity.Bases = GetElementBases(record.StoreId);
    gpu.Display.Bases = RenderBasesOf(record);
    gpu.Display.Payloads = PayloadBasesOf(record);
}

void MeshStore::ReserveElements(uint32_t id, ElementDomain domain, uint32_t capacity) {
    const auto held = DomainRange(Records.at(id), domain).Blocks;
    auto grown = held;
    if (!WithDomain(Buffers, domain, [&](auto &arena) { return GrowRange(arena.Live, grown, capacity); })) return;
    MirrorDomain(domain);
    const auto from = held.Values.Offset, to = grown.Values.Offset;
    if (held.Values.Count && from != to) {
        ForEachDomainArray(Buffers, domain, [&, first = true](auto &arena, const ArenaInfo &, uint64_t bytes) mutable {
            // Growing the range moved its live bits.
            if (!std::exchange(first, false)) arena.Buffer.Move(from * bytes, to * bytes, held.Values.Count * bytes);
        });
    }
    if (held.Capacity && from != to && CreatedInStep(id)) {
        const auto left = to < from ? std::max(from, to + grown.Capacity) : from;
        ZeroDomainBlocks(Buffers, domain, {left, from + held.Capacity - std::min(left, from + held.Capacity)});
    }
    auto &record = WriteRecord(id);
    DomainRange(record, domain).Blocks = grown;
    PublishOffsets(record);
}

void MeshStore::UseElementBlocks(uint32_t id, ElementDomain domain, uint32_t blocks) {
    ReserveElements(id, domain, blocks);
    auto &range = DomainRange(WriteRecord(id), domain);
    auto &used = range.Blocks.Values;
    if (blocks <= used.Count) return;
    const Range added{used.Offset + used.Count, blocks - used.Count};
    WithDomain(Buffers, domain, [&](auto &arena) {
        ZeroRange(arena.Live, added);
        std::ranges::fill(arena.Before.GetMutable(added), range.Count);
    });
    if (SelectableDomain(domain)) {
        ZeroRange(SelectionArena(Buffers, domain), added);
        ZeroRange(HiddenArena(Buffers, domain), added);
    }
    if (domain == Domain::Vertex) std::ranges::fill(Buffers.VertexCorners.GetMutable({added.Offset * MeshElementBlockSize, added.Count * MeshElementBlockSize}), NoFan);
    if (domain == Domain::Meshlet) ZeroRange(Buffers.Render.PositionDirty, added);
    if (domain == Domain::Group) ZeroRange(Buffers.Render.DirtyGroups, added);
    used.Count = blocks;
}

void MeshStore::CreateElements(uint32_t id, ElementDomain domain, uint32_t count) {
    if (!count) return;
    UseElementBlocks(id, domain, WithDomain(Buffers, domain, [&](const auto &arena) { return arena.BlockCount(count); }));
    WithDomain(Buffers, domain, [&](auto &arena) { arena.SetLive(DomainRange(Records[id], domain), {0u, count}, true); });
}

namespace {
// Return dead handles for a run of meshlets: in the tree node of `near`, then in the last node, then in a gap of at least one node, then past the last meshlet.
// Filling smaller gaps would put distant meshlets under one node.
uint32_t MeshletPlace(const auto &meshlets, const MeshElements &range, uint32_t count, uint32_t near) {
    if (!range.Count) return 0u;
    const auto last = (meshlets.HandleBound(range) - 1u) / TreeWidth;
    for (const auto node : {near == InvalidOffset ? last : near / TreeWidth, last}) {
        if (const auto first = meshlets.FindFree(range, count, node * TreeWidth); first + count <= (node + 1u) * TreeWidth) return first;
    }
    return meshlets.FindFree(range, std::max(count, TreeWidth));
}
} // namespace

Range MeshStore::InsertElements(uint32_t id, ElementDomain domain, uint32_t count, uint32_t near) {
    if (!Records.at(id).Alive || domain == Domain::None) throw std::invalid_argument("Invalid element insertion request.");
    if (!count) return {};
    const auto held = DomainRange(Records[id], domain);
    const auto prior = held.Blocks.Values.Count;
    Range inserted{0u, count}, touched;
    std::vector<uint32_t> fresh; // Touched blocks without live elements before
    WithDomain(Buffers, domain, [&](const auto &arena) {
        inserted.Offset = domain == Domain::Meshlet ? MeshletPlace(arena, held, count, near) : arena.FindFree(held, count);
        touched.Offset = inserted.Offset / arena.BlockSize;
        touched.Count = arena.BlockCount(inserted.Offset + count) - touched.Offset;
        const auto live = arena.LiveBlocks(held);
        for (auto b = touched.Offset; b < touched.Offset + touched.Count; ++b) {
            if (b >= prior || std::ranges::none_of(live[b], std::identity{})) fresh.push_back(b);
        }
    });
    UseElementBlocks(id, domain, std::max(prior, touched.Offset + touched.Count));
    auto &record = Records[id];
    auto &range = DomainRange(record, domain);
    WithDomain(Buffers, domain, [&](auto &arena) { arena.SetLive(range, inserted, true); });
    if (domain == Domain::Face && !held.Count) record.ConnectivityFaceStarts = true;
    const auto [first_block, bound] = range.Blocks.Values;
    ForEachLayer(Buffers, [&](auto &layer, const LayerInfo &info, auto &&entries, auto &&layer_range) {
        const auto per = entries(record);
        if (info.Elements != domain || !per) return;
        auto &values = *layer_range(record);
        if (info.Render) {
            GrowOwners(layer, values, bound);
            return;
        }
        layer.Values.Grow(values, prior * per, bound * per);
        ForEachIndexRun(fresh, [&](size_t first, size_t n) { layer.Clear(values, {fresh[first], uint32_t(n)}, per); });
    });
    ForEachNamedAttribute(id, [&](uint32_t attribute, const NamedAttribute &entry) {
        if (IsRenderDomain(domain) || ElementDomainOf(entry.Domain) != domain) return;
        WithAttributeValues(Buffers.Named, entry.Type, [&](auto &values) {
            auto covered = entry.Values;
            if (values.Grow(covered, prior, bound)) WriteAttribute(attribute).Values = covered;
            const auto filled = FilledBlock<ArenaValue<std::remove_cvref_t<decltype(values)>>>(entry.Default);
            ForEachIndexRun(fresh, [&](size_t first, size_t n) { FillRange(values, covered, {fresh[first], uint32_t(n)}, filled); });
        });
    });
    // Include mirror writes and dead elements sharing pages with live ones.
    ForEachDomainArray(Buffers, domain, [&](auto &arena, const ArenaInfo &info, uint64_t bytes) {
        if (info.Tracked()) arena.Buffer.CaptureWrite((first_block + touched.Offset) * bytes, touched.Count * bytes);
    });
    return inserted;
}

std::vector<uint32_t> MeshStore::EraseElements(uint32_t id, ElementDomain domain, const BufferArena<uint32_t> &storage, ElementWork work) {
    if (!Records.at(id).Alive) throw std::invalid_argument("Retired mesh.");
    std::vector<std::pair<uint32_t, SelectionBlock>> masks;
    ForEachWorkBlock(storage, work, [&](uint32_t block, auto words) { std::ranges::copy(words, masks.emplace_back(block, SelectionBlock{}).second.begin()); });
    if (masks.empty()) return {};
    std::ranges::sort(masks);
    auto &range = DomainRange(WriteRecord(id), domain);
    if (masks.back().first >= range.Blocks.Values.Count) throw std::out_of_range("Erased elements exceed the mesh.");
    WithDomain(Buffers, domain, [&](auto &arena) {
        if constexpr (std::remove_cvref_t<decltype(arena)>::BlockSize == MeshElementBlockSize) arena.Erase(range, masks);
        else throw std::invalid_argument("Render elements are erased by handle.");
    });
    const auto blocks = masks | std::views::keys | std::ranges::to<std::vector>();
    FinishEraseElements(id, domain, blocks);
    return blocks;
}

void MeshStore::EraseRenderElements(uint32_t id, ElementDomain domain, std::span<const uint32_t> handles) {
    auto &range = DomainRange(WriteRecord(id), domain);
    std::map<uint32_t, uint32_t> masks;
    for (const auto handle : handles) masks[handle / RenderBlockSize] |= 1u << handle % RenderBlockSize;
    WithDomain(Buffers, domain, [&](auto &arena) {
        if constexpr (std::remove_cvref_t<decltype(arena)>::BlockSize == RenderBlockSize) {
            const auto base = arena.Base(range);
            if (domain != Domain::Primitive) {
                for (const auto handle : handles) MaskClear(domain == Domain::Meshlet ? Buffers.Render.PositionDirty : Buffers.Render.DirtyGroups, base + handle);
            }
            std::vector<typename std::remove_cvref_t<decltype(arena)>::BlockMask> blocks;
            for (const auto [block, mask] : masks) blocks.push_back({block, {mask}});
            arena.Erase(range, blocks);
        }
    });
}

void MeshStore::TrimInsertedElements(uint32_t id, ElementDomain domain, Range &inserted, uint32_t used) {
    if (used > inserted.Count) throw std::logic_error("An insertion's elements are fewer than the ones used.");
    if (used == inserted.Count) return;
    auto &range = DomainRange(WriteRecord(id), domain);
    const Range erased{inserted.Offset + used, inserted.Count - used};
    WithDomain(Buffers, domain, [&](auto &arena) { arena.SetLive(range, erased, false); });
    inserted.Count = used;
    const auto first = erased.Offset / MeshElementBlockSize;
    FinishEraseElements(id, domain, Consecutive({first, TileCount(erased.Offset + erased.Count, MeshElementBlockSize) - first}));
    if (!CreatedInStep(id)) return;
    auto allocated = AllocationOf(range.Blocks);
    const auto kept = range.Blocks.Values.Count;
    ZeroDomainBlocks(Buffers, domain, {allocated.Offset + kept, allocated.Count - kept});
    WithDomain(Buffers, domain, [&](auto &arena) { arena.Live.Shrink(allocated, kept); });
    range.Blocks.Capacity = allocated.Count;
}

void MeshStore::PackVertices(state::Registry &r, mtl::ComputeChain &chain, uint32_t id) {
    const auto held = Records.at(id).Vertices;
    const auto [first, blocks] = held.Blocks.Values;
    const auto bound = Buffers.Vertices.LiveBound(held);
    if (bound == held.Count) return;
    if (Records[id].FaceCorners.Count) throw std::invalid_argument("Edges reference vertices by handle.");
    const auto runs = LiveVertexRanges(id, std::array{Range{0u, bound}});
    const auto pack = [&](const mtl::Buffer &buffer, uint64_t stride, uint32_t block) {
        auto *values = buffer.GetMutableRange(uint64_t(block) * MeshElementBlockSize * stride, bound * stride).data();
        for (uint64_t to = 0u; const auto run : runs) {
            std::memmove(values + to, values + run.Offset * stride, run.Count * stride);
            to += run.Count * stride;
        }
    };
    const auto pack_bits = [&](BufferArena<SelectionBlock> &masks, uint32_t block) {
        const auto words = masks.Buffer.GetMutableSpan<uint32_t>({block * MeshElementBlockWords, blocks * MeshElementBlockWords});
        uint32_t to = 0u, packed = 0u;
        for (const auto run : runs) {
            for (auto h = run.Offset; h < run.Offset + run.Count; ++h) {
                packed |= (words[h / 32u] >> h % 32u & 1u) << to % 32u;
                if (++to % 32u == 0u) words[to / 32u - 1u] = std::exchange(packed, 0u);
            }
        }
        if (to % 32u) words[to / 32u] = packed;
        std::ranges::fill(words.subspan(TileCount(to, 32u)), 0u);
    };
    ForEachDomainArray(Buffers, Domain::Vertex, [&](auto &arena, const ArenaInfo &info, uint64_t bytes) {
        if (!info.BlockIndexed) pack(arena.Buffer, bytes / MeshElementBlockSize, first);
    });
    pack_bits(Buffers.VertexSelection, first);
    pack_bits(Buffers.VertexHidden, first);
    ForEachLayer(Buffers, [&](auto &layer, const LayerInfo &info, auto &&entries, auto &&range) {
        const auto per = entries(Records[id]);
        if (info.Elements != Domain::Vertex || info.Render || !per) return;
        using Block = typename std::remove_cvref_t<decltype(layer)>::Block;
        const auto values = layer.Values.Buffer.template GetMutableSpan<typename Block::value_type>({range(Records[id])->Offset * MeshElementBlockSize, blocks * per * MeshElementBlockSize});
        for (uint32_t e = 0u; e < per; ++e) {
            for (uint32_t to = 0u; const auto run : runs) {
                for (auto h = run.Offset; h < run.Offset + run.Count; ++h, ++to) values[layer.Index({}, to, e, per)] = values[layer.Index({}, h, e, per)];
            }
        }
    });
    ForEachNamedAttribute(id, [&](uint32_t, const NamedAttribute &entry) {
        if (entry.Domain != AttributeDomain::Vertex) return;
        WithAttributeScalar(entry.Type, [&]<AttributeScalar T>() {
            auto &values = ValuesOf<T>(Buffers.Named);
            if constexpr (std::same_as<T, bool>) pack_bits(values, entry.Values.Offset);
            else pack(values.Buffer, sizeof(T), entry.Values.Offset);
        });
    });
    auto &record = WriteRecord(id);
    const bool summarized = record.SelectionSummary.Count != 0u;
    if (summarized) {
        if (const auto summary = GetSelectionSummary(id); summary.Mode == Element::Vertex && summary.ActiveHandle != InvalidOffset) WriteSelectionSummary(id).ActiveHandle = Buffers.Vertices.Ordinal(held, ElementHandle{summary.ActiveHandle});
    }
    Buffers.Vertices.SetLive(record.Vertices, {0u, held.Count}, true);
    Buffers.Vertices.SetLive(record.Vertices, {held.Count, bound - held.Count}, false);
    DerivedRecords[id].NormalRevision = ++NextNormalRevision;
    if (summarized) UpdateSelection(r, chain, std::array{SelectionUpdate{.StoreId = id, .Blocks = {Consecutive({0u, blocks})}}});
}

void MeshStore::FinishEraseElements(uint32_t id, ElementDomain domain, std::span<const uint32_t> blocks) {
    const auto range = DomainRange(Records[id], domain);
    const auto first = range.Blocks.Values.Offset;
    const auto live = WithDomain(Buffers, domain, [](const auto &arena) { return arena.Live.Buffer.template GetSpan<uint32_t>(); });
    const auto live_words = [&](uint32_t block) { return live.subspan(uint64_t(first + block) * MeshElementBlockWords, MeshElementBlockWords); };
    if (SelectableDomain(domain)) {
        const auto element = SelectionElements[SelectableIndex(domain)];
        const auto clear_dead = [&](uint32_t block, SelectionBlock &words) {
            for (uint32_t w = 0u; w < MeshElementBlockWords; ++w) words[w] &= live_words(block)[w];
        };
        EditSelectionBlocks(id, element, blocks, clear_dead);
        EditHiddenBlocks(id, element, blocks, clear_dead);
        if (Records[id].SelectionSummary.Count) {
            const auto &summary = GetSelectionSummary(id);
            if (summary.Mode == element && summary.ActiveHandle != InvalidOffset && !IsLiveElement(id, element, ElementHandle{summary.ActiveHandle})) WriteSelectionSummary(id).ActiveHandle = InvalidOffset;
        }
    }
    if (domain != Domain::Vertex) return;
    std::vector<uvec2> released;
    for (const auto block : blocks) {
        const auto roots = Buffers.VertexCorners.GetMutable({(first + block) * MeshElementBlockSize, MeshElementBlockSize});
        for (uint32_t i = 0u; i < MeshElementBlockSize; ++i) {
            if (live_words(block)[i / 32u] >> (i % 32u) & 1u) continue;
            if (roots[i].y) released.push_back(roots[i]);
            roots[i] = NoFan;
        }
    }
    // No saved state references storage this step created.
    if (CreatedInStep(id)) {
        for (const auto root : released) ZeroRange(Buffers.VertexFans.Items, {root.x, root.y});
    }
    Buffers.VertexFans.Release(released);
}

uint32_t MeshStore::GetCornerClassMode(uint32_t id) const {
    return Records.at(id).Classification;
}

std::span<uint32_t> MeshStore::EditPrimitiveMaterials(uint32_t id) { return Buffers.PrimitiveMaterials.GetMutable(Records.at(id).PrimitiveMaterials); }

namespace {
AttributeDomain SharpDomain(std::string_view name) { return name == SharpFaceName ? AttributeDomain::Face : AttributeDomain::Edge; }
} // namespace

void MeshStore::SetSharp(uint32_t id, std::string_view name, std::span<const uint32_t> handles, bool sharp) {
    if (handles.empty() || (!sharp && FindAttribute(id, name) == InvalidOffset)) return;
    const auto first = NamedAttributes[EnsureAttribute(id, SharpDomain(name), AttributeType::Bool, name)].Values.Offset;
    const auto &bits = Buffers.Named.Bools.Buffer;
    std::vector<uint32_t> blocks;
    for (const auto handle : handles) {
        if (const auto block = first + handle / MeshElementBlockSize; blocks.empty() || blocks.back() != block) blocks.push_back(block);
    }
    bits.CaptureWriteElements(blocks, sizeof(SelectionBlock));
    auto *words = reinterpret_cast<uint32_t *>(bits.Contents().data()) + size_t(first) * MeshElementBlockWords;
    for (const auto handle : handles) {
        auto &word = words[handle / 32u];
        const auto bit = 1u << (handle % 32u);
        word = sharp ? word | bit : word & ~bit;
    }
}

void MeshStore::SetAllSharp(uint32_t id, std::string_view name, bool sharp) {
    if (!sharp) {
        RemoveAttribute(id, name);
        return;
    }
    const auto values = NamedAttributes[EnsureAttribute(id, SharpDomain(name), AttributeType::Bool, name)].Values;
    FillRange(Buffers.Named.Bools, values, {0u, values.Count}, FilledBlock<SelectionBlock>({1u}));
}

void MeshStore::SetCustomCornerNormals(uint32_t id, std::span<const vec2> offsets) {
    if (offsets.size() != Records.at(id).FaceCorners.Count) throw std::invalid_argument("Custom normal count differs from polygon corners.");
    if (std::ranges::none_of(offsets, [](vec2 offset) { return offset.x >= 0.f; })) RemoveAttribute(id, CustomNormalName);
    else SetAttribute<vec2>(EnsureAttribute(id, AttributeDomain::Corner, AttributeType::Vec2, CustomNormalName, Words(DerivedNormalOffset)), 0u, offsets);
}

SlotOffset MeshStore::AttributeValues(uint32_t id, std::string_view name) const {
    const auto attribute = FindAttribute(id, name);
    if (attribute == InvalidOffset) return {};
    const auto ref = AttributeRef(attribute);
    return {ref.ValuesSlot, ref.Offset};
}

ElementLayers MeshStore::Layers(uint32_t id) const {
    const auto &r = Records.at(id);
    const auto &b = Buffers;
    const auto values_of = [&](std::string_view name) { return AttributeValues(id, name); };
    return {
        .FacePrimitives = values_of(FacePrimitiveName),
        .VertexPrimitives = values_of(VertexPrimitiveName),
        .Skin = r.CageDeform ? SlotOffset{} : b.Skin.Ref(r.Skin),
        .Morph = r.CageDeform ? SlotOffset{} : b.Morph.Ref(r.Morph),
        .CustomNormals = values_of(CustomNormalName),
        .SharpFaces = values_of(SharpFaceName),
        .SharpEdges = values_of(SharpEdgeName),
        .CornerSectors = b.CornerSectors.Ref(r.CornerSectors),
        .NormalSectors = b.NormalSectors.Ref(r.NormalSectors),
    };
}

bool MeshStore::HasSplats(uint32_t id) const {
    const auto points = Points(id);
    return points && points->Basis == PointBasis::Gaussians;
}

SplatLayers MeshStore::Splats(uint32_t id) const {
    if (!HasSplats(id)) return {};
    SplatLayers splats{
        .Shape = {AttributeValues(id, RotationName), AttributeValues(id, ScaleName)},
        .Opacities = AttributeValues(id, OpacityName),
    };
    for (; splats.HarmonicCount < MaxHarmonics; ++splats.HarmonicCount) {
        const auto values = AttributeValues(id, HarmonicName(splats.HarmonicCount));
        if (values.Slot == InvalidSlot) break;
        splats.HarmonicSlot = values.Slot;
        splats.Harmonics[splats.HarmonicCount] = values.Offset;
    }
    return splats;
}

void MeshStore::SetMorphShadingAuthored(uint32_t id, bool authored) { WriteRecord(id).MorphShadingAuthored = authored; }

NamedAttribute &MeshStore::WriteAttribute(uint32_t attribute) {
    if (Tracked) Tracked->Attributes.Write(attribute, 1);
    auto &entry = NamedAttributes.at(attribute);
    if (entry.Record != InvalidOffset) Restructured.push_back(entry.Record);
    return entry;
}

void MeshStore::IndexAttribute(uint32_t attribute) {
    if (attribute < IndexedAttributes.size()) {
        if (const auto record = IndexedAttributes[attribute]; record == InvalidOffset) FreeAttributes.erase(attribute);
        else {
            std::erase(RecordAttributes[record], attribute);
            Restructured.push_back(record);
        }
    }
    if (attribute >= NamedAttributes.size()) return;
    if (attribute >= IndexedAttributes.size()) IndexedAttributes.resize(attribute + 1u, InvalidOffset);
    const auto record = IndexedAttributes[attribute] = NamedAttributes[attribute].Record;
    if (record == InvalidOffset) {
        FreeAttributes.insert(attribute);
        return;
    }
    Restructured.push_back(record);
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

std::expected<uint32_t, MeshStore::AttributeError> MeshStore::AddAttribute(uint32_t id, AttributeDomain domain, AttributeType type, std::string_view name, AttributeValue fallback, SurfaceInterpolation interpolation, std::span<const uint32_t> given) {
    if (!Records.at(id).Alive) throw std::invalid_argument("Retired mesh.");
    if (name.empty() || name.size() >= AttributeName{}.size()) return std::unexpected{AttributeError::InvalidName};
    if (FindAttribute(id, name) != InvalidOffset) return std::unexpected{AttributeError::Duplicate};
    NamedAttribute entry{.Record = id, .Domain = domain, .Type = type, .Name = AttributeNameOf(name), .Default = fallback, .Interpolation = interpolation};
    const auto elements = ElementDomainOf(domain);
    const auto blocks = DomainRange(Records[id], elements).Blocks.Values.Count;
    WithAttributeValues(Buffers.Named, type, [&](auto &values) {
        using Block = ArenaValue<std::remove_cvref_t<decltype(values)>>;
        const auto filled = FilledBlock<Block>(fallback);
        values.Grow(entry.Values, 0u, blocks);
        if (given.empty()) return FillRange(values, entry.Values, {0u, blocks}, filled);
        const auto written = values.GetMutable({entry.Values.Offset, blocks});
        ParallelRuns(blocks, (1u << 20u) / sizeof(Block), [&](uint32_t, size_t first, size_t last) {
            const auto begin = std::min(first * sizeof(Block), given.size_bytes()), end = std::min(last * sizeof(Block), given.size_bytes());
            std::fill(written.begin() + std::max(first, end / sizeof(Block)), written.begin() + last, filled);
            std::memcpy(written.data() + first, std::as_bytes(given).data() + begin, end - begin);
        });
    });
    return AcquireAttribute(std::move(entry));
}

uint32_t MeshStore::EnsureAttribute(uint32_t id, AttributeDomain domain, AttributeType type, std::string_view name, AttributeValue fallback) {
    const auto held = FindAttribute(id, name);
    return held != InvalidOffset ? held : AddAttribute(id, domain, type, name, fallback).value();
}

uint32_t MeshStore::FindAttribute(uint32_t id, std::string_view name) const {
    if (id >= RecordAttributes.size()) return InvalidOffset;
    const auto found = std::ranges::find(RecordAttributes[id], name, [&](uint32_t attribute) { return NamedAttributes[attribute].NameView(); });
    return found == RecordAttributes[id].end() ? InvalidOffset : *found;
}

std::vector<uint32_t> MeshStore::SurfaceAttributesOf(uint32_t id) const {
    std::vector<uint32_t> attributes;
    ForEachNamedAttribute(id, [&](uint32_t attribute, const NamedAttribute &a) {
        if (a.Name[0] != '.' && (a.Domain == AttributeDomain::Vertex || a.Domain == AttributeDomain::Corner)) attributes.push_back(attribute);
    });
    std::ranges::sort(attributes, {}, [&](uint32_t attribute) { return NamedAttributes[attribute].NameView(); });
    return attributes;
}

uint32_t MeshStore::FindCornerAttribute(uint32_t id, std::string_view name, AttributeType type) const {
    const auto found = FindAttribute(id, name);
    return found != InvalidOffset && NamedAttributes[found].Domain == AttributeDomain::Corner && NamedAttributes[found].Type == type ? found : InvalidOffset;
}

void MeshStore::ReleaseAttribute(uint32_t attribute) {
    const auto &entry = NamedAttributes.at(attribute);
    if (entry.Record == InvalidOffset) throw std::invalid_argument("Released attribute.");
    if (entry.Values.Count) WithAttributeValues(Buffers.Named, entry.Type, [&](auto &values) { values.Release(entry.Values); });
    WriteAttribute(attribute) = {};
    IndexAttribute(attribute);
}

bool MeshStore::RemoveAttribute(uint32_t id, std::string_view name) {
    const auto held = FindAttribute(id, name);
    if (held == InvalidOffset) return false;
    ReleaseAttribute(held);
    return true;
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
    ForEachNamedAttribute(id, [&](uint32_t, const NamedAttribute &entry) {
        if (entry.Domain != domain) return;
        std::vector<uint32_t> values;
        for (const auto block : blocks) values.push_back(entry.Values.Offset + block);
        WithAttributeValues(Buffers.Named, entry.Type, [&](const auto &arena) { arena.Buffer.CaptureWriteElements(values, sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>)); });
    });
}

void MeshStore::CaptureAttributeWrite(uint32_t attribute, Range handles) const {
    const auto type = NamedAttributes.at(attribute).Type;
    const uint64_t bytes = AttributeComponents(type) * sizeof(uint32_t), first = uint64_t(AttributeRef(attribute).Offset) + handles.Offset;
    WithAttributeValues(Buffers.Named, type, [&](const auto &values) { values.Buffer.CaptureWrite(first * bytes, handles.Count * bytes); });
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
    for (auto &update : updates) {
        WriteRecord(update.StoreId).SelectionSummary = Buffers.SelectionSummary.Allocate(1);
        WriteSelectionSummary(update.StoreId) = {};
        for (uint32_t d = 0u; d < 3u; ++d) update.Blocks[d] = Consecutive({0u, DomainRange(Records[update.StoreId], SelectionDomains[d]).Blocks.Values.Count});
    }
    UpdateSelection(r, chain, updates);
    chain.AfterSubmit([this, ids = updates | std::views::transform(&SelectionUpdate::StoreId) | std::ranges::to<std::vector>()] {
        for (const auto id : ids) PublishSelectionSummary(id);
    });
}

SelectionView MeshStore::GetSelectedElements(uint32_t id, Element element) const {
    const auto domain = SelectionDomain(element);
    const auto blocks = DomainRange(Records.at(id), domain).Blocks.Values;
    return {WordsOf(SelectionArena(Buffers, domain), blocks), Buffers.SelectionTrees.Read(3u * id + SelectableIndex(domain), AggregateArena(Buffers, domain).Get(blocks))};
}

SelectionView MeshStore::GetHiddenElements(uint32_t id, Element element) const {
    auto view = GetSelectedElements(id, element);
    const auto domain = SelectionDomain(element);
    view.Bits = WordsOf(HiddenArena(Buffers, domain), DomainRange(Records[id], domain).Blocks.Values);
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

void MeshStore::SetSelectionBaseline(uint32_t id, std::vector<std::pair<uint32_t, SelectionBlock>> blocks, uint32_t active) {
    auto &derived = DerivedRecords.at(id);
    derived.SelectionBaseline = std::move(blocks);
    derived.SelectionBaselineActive = active;
}

bool MeshStore::IsLiveElement(uint32_t id, Element element, ElementHandle handle) const {
    const auto domain = SelectionDomain(element);
    return WithDomain(Buffers, domain, [&](const auto &arena) { return arena.Contains(DomainRange(Records.at(id), domain), handle); });
}

std::vector<Range> MeshStore::LiveVertexRanges(uint32_t id, std::span<const Range> ranges) const {
    const auto words = Buffers.Vertices.LiveWords(Records.at(id).Vertices);
    std::vector<Range> live;
    for (const auto range : ranges) {
        const auto end = std::min(uint64_t(range.Offset) + range.Count, uint64_t(words.size()) * 32u);
        for (uint64_t h = range.Offset; h < end; h = (h / 32u + 1u) * 32u) {
            const auto count = uint32_t(std::min(end - h, 32u - h % 32u));
            AppendBitRuns(live, words[h / 32u] >> (h % 32u) & uint32_t((uint64_t{1} << count) - 1u), uint32_t(h));
        }
    }
    return live;
}
std::optional<ElementHandle> MeshStore::LiveHandleAt(uint32_t id, Element element, uint32_t address) const {
    const auto base = DomainRange(Records.at(id), SelectionDomain(element)).Blocks.Values.Offset * MeshElementBlockSize;
    const ElementHandle handle{address - base};
    return address >= base && IsLiveElement(id, element, handle) ? std::optional{handle} : std::nullopt;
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

vec3 ComposeCornerNormal(CornerAttributeView<uint32_t> sectors, ElementAttributeView<NormalSector> normal_sectors, NamedAttributeView<bool> sharp_faces, uint32_t mode, uint32_t ci, TriangleVertexView vertices, TriangleFaceView face_ids, const CornerNormalSources &sources) {
    const auto face = face_ids[ci / 3u];
    if (mode == UniformFaceMode || (mode == uint32_t(CornerClassMode::Mixed) && sharp_faces.GetOr(face))) return sources.FaceNormals[face];
    const auto root = mode == uint32_t(CornerClassMode::Mixed) ? sectors.GetOr(ci, InvalidOffset) : InvalidOffset;
    if (root == InvalidOffset) return sources.VertexNormals[vertices[ci]];
    return sources.PosedSectorNormals.empty() ? normal_sectors[root].Normal : sources.PosedSectorNormals[root];
}

CornerNormalView MeshStore::GetCornerNormalView(uint32_t id) const {
    const auto &record = Records.at(id);
    return {
        .ClassMode = record.Classification,
        .CornerVertices = GetHandleValues(id, Domain::Halfedge, Buffers.FaceCorners),
        .Vertices = GetHandleValues(id, Domain::Vertex, Buffers.Vertices),
        .VertexNormals = GetHandleValues(id, Domain::Vertex, Buffers.BaseVertexNormals),
        .FaceNormals = GetHandleValues(id, Domain::Face, Buffers.BaseFaceNormals),
        .Connectivity = GetConnectivity(id),
        .SharpFaces = SharpFaces(id),
        .CornerSectors = Buffers.CornerSectors.View(record.CornerSectors),
        .NormalSectors = Buffers.NormalSectors.View(record.NormalSectors),
        .CustomNormals = CustomNormals(id),
    };
}

std::span<const vec3> MeshStore::GetCornerNormals(const Mesh &mesh) const {
    const auto id = mesh.GetStoreId();
    static thread_local std::vector<vec3> corners;
    corners.resize(size_t{Records.at(id).TriangleData.Count} * 3);
    const auto normals = GetCornerNormalView(id);
    const auto handles = GetTriangleCorners(id);
    for (uint32_t ci = 0; ci < corners.size(); ++ci) corners[ci] = normals[handles[ci]];
    return corners;
}

namespace {
void WriteVertices(std::span<Vertex> dst, std::span<const vec3> positions) {
    for (uint32_t i = 0; i < positions.size(); ++i) dst[i] = {.Position = positions[i]};
}
} // namespace

void MeshStore::AllocateConnectivity(uint32_t id, uint32_t halfedge_count, uint32_t face_count, bool face_starts, std::span<const uint32_t> face_offsets, std::span<const std::array<uint32_t, 2>> wire_edges) {
    auto &record = WriteRecord(id);
    record.ConnectivityFaceStarts = face_starts;
    if (!record.FaceCorners) CreateElements(id, Domain::Halfedge, halfedge_count);
    if (!record.FaceData) CreateElements(id, Domain::Face, face_count);
    if (!record.EdgeData) CreateElements(id, Domain::Edge, halfedge_count);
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
    // Count two paired corners per closed edge plus unpaired corners.
    record.UnpairedCorners = record.FaceCorners.Count + 2u * open_edges - 2u * edge_count;
    Range edges{0u, record.EdgeData.Count};
    TrimInsertedElements(id, Domain::Edge, edges, edge_count);
}

MeshConnectivity MeshStore::GetConnectivity(uint32_t id) const {
    const auto &r = Records.at(id);
    return {
        .VertexLive = Buffers.Vertices.LiveWords(r.Vertices),
        .HalfedgeLive = Buffers.FaceCorners.LiveWords(r.FaceCorners),
        .EdgeLive = Buffers.EdgeHalfedges.LiveWords(r.EdgeData),
        .FaceLive = Buffers.FaceTriangles.LiveWords(r.FaceData),
        .VertexCount = r.Vertices.Count,
        .HalfedgeCount = r.FaceCorners.Count,
        .EdgeCount = r.EdgeData.Count,
        .FaceCount = r.FaceData.Count,
        .UnpairedCornerCount = r.UnpairedCorners,
        .OutgoingValues = GetHandleValues(id, Domain::Vertex, Buffers.OutgoingHalfedges),
        .OppositeValues = GetHandleValues(id, Domain::Halfedge, Buffers.OppositeHalfedges),
        .HalfedgeEdgeValues = GetHandleValues(id, Domain::Halfedge, Buffers.HalfedgeEdges),
        .HalfedgeFaceValues = GetHandleValues(id, Domain::Halfedge, Buffers.HalfedgeFaces),
        .EdgeHalfedgeValues = GetHandleValues(id, Domain::Edge, Buffers.EdgeHalfedges),
        .FaceRangeValues = GetHandleValues(id, Domain::Face, Buffers.FaceRanges),
        .VertexCornerValues = GetHandleValues(id, Domain::Vertex, Buffers.VertexCorners),
        .FanItems = Buffers.VertexFans.Items.Buffer.GetSpan<uvec2>(),
    };
}

DomainBlocks BlocksOf(const MeshStore &meshes, uint32_t id, MeshStore::ElementDomain domain) {
    const auto blocks = DomainRange(meshes.Get(id), domain).Blocks.Values;
    return WithDomain(meshes.Arenas(), domain, [&](const auto &arena) -> DomainBlocks { return {blocks.Offset, blocks.Count, arena.Live.Buffer.Slot, arena.Before.Buffer.Slot}; });
}

namespace {
template<typename T> ElementView<T> LiveView(const ElementArena<T> &arena, const MeshElements &range) {
    const auto values = arena.Get({arena.Base(range), arena.HandleBound(range)});
    if (arena.LiveBound(range) == range.Count) return {values.first(range.Count)};
    return {values, arena.LiveWords(range), arena.Before.Get(range.Blocks.Values), range.Count};
}
} // namespace

ElementHandle MeshStore::LiveElementAt(uint32_t id, ElementDomain domain, uint32_t ordinal) const {
    return WithDomain(Buffers, domain, [&](const auto &arena) -> ElementHandle {
        if constexpr (std::remove_cvref_t<decltype(arena)>::BlockSize == MeshElementBlockSize) {
            const auto view = LiveView(arena, DomainRange(Records.at(id), domain));
            if (ordinal >= view.size()) throw std::out_of_range("Live element ordinal.");
            return {view.Handle(ordinal)};
        } else throw std::invalid_argument("Render elements have no ordinals.");
    });
}

uint32_t MeshStore::LiveElementOrdinal(uint32_t id, ElementDomain domain, ElementHandle handle) const {
    const auto &range = DomainRange(Records.at(id), domain);
    return WithDomain(Buffers, domain, [&](const auto &arena) { return arena.Contains(range, handle) ? arena.Ordinal(range, handle) : InvalidOffset; });
}

ElementBases MeshStore::GetElementBases(uint32_t id) const {
    const auto &r = Records.at(id);
    return {
        .Vertices = Buffers.Vertices.Base(r.Vertices),
        .Halfedges = Buffers.FaceCorners.Base(r.FaceCorners),
        .Edges = Buffers.EdgeHalfedges.Base(r.EdgeData),
        .Faces = Buffers.FaceTriangles.Base(r.FaceData),
        .Triangles = Buffers.Triangles.Base(r.TriangleData),
    };
}

ConnectivityRef MeshStore::GetConnectivityRef(uint32_t id) const {
    return {
        .Bases = GetElementBases(id),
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

TriangleCorners MeshStore::GetTriangleCorners(uint32_t id) const { return {TriangleView(id), {}}; }

ElementView<uvec3> MeshStore::TriangleView(uint32_t id) const { return LiveView(Buffers.Triangles, Records.at(id).TriangleData); }

uint32_t MeshStore::CreateMeshSource(const MeshData &data) {
    const auto id = AcquireId({.Alive = true});
    CreateElements(id, Domain::Vertex, uint32_t(data.Positions.size()));
    WriteVertices(Buffers.Vertices.GetMutable(Records[id].Vertices), data.Positions);
    // Both face corners and loose-edge endpoints must exist before GPU welding remaps them.
    AllocateConnectivity(id, data.HalfedgeCount(), data.FaceCount(), !data.FaceOffsets.empty(), data.FaceOffsets, data.Edges);
    if (data.FaceCount() > 0) {
        std::ranges::copy(data.FaceCorners, Buffers.FaceCorners.GetMutable(Records[id].FaceCorners).begin());
        CreateElements(id, Domain::Triangle, uint32_t(data.FaceCorners.size()) - 2u * data.FaceCount());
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
    const auto blocks = r.Vertices.Blocks.Values.Count;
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
    const auto vertex_count = record.Vertices.Count;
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
            for (uint32_t l = 0; l < record.MorphTargetCount; ++l) {
                const bool named = l < morph->Names.size() && !morph->Names[l].empty();
                record.Shapes.push_back({{l + 1, l, named ? morph->Names[l] : DefaultTargetName(l), 1, has_normal_deltas}, {}});
            }
        record.DefaultMorphWeights = morph->DefaultWeights;
        record.DefaultMorphWeights.resize(record.Shapes.size(), 0.f);
    }
}

std::span<BoneDeformVertex> MeshStore::CreateSkin(uint32_t id) {
    auto &record = WriteRecord(id);
    const auto handles = Buffers.Vertices.HandleBound(record.Vertices);
    record.SkinGroups = 1u;
    Buffers.Skin.Initialize(record.Skin, handles);
    return Buffers.Skin.Edit(record.Skin, {0u, handles});
}

void MeshStore::ShrinkMeshSource(uint32_t id, uint32_t welded_vertices) {
    auto &record = WriteRecord(id);
    const auto kept_blocks = Buffers.Vertices.BlockCount(welded_vertices);
    Buffers.Skin.Values.Shrink(record.Skin, kept_blocks * record.SkinGroups);
    Buffers.Morph.Values.Shrink(record.Morph, kept_blocks * record.MorphTargetCount);
    Range vertices{0u, record.Vertices.Count};
    TrimInsertedElements(id, Domain::Vertex, vertices, welded_vertices);
}

uint32_t MeshStore::AllocateVertexBuffer(std::span<const vec3> positions, std::span<const vec3> normals) {
    const auto id = AcquireId({.PointNormalCount = uint32_t(normals.size()), .HasAuthoredNormals = !normals.empty(), .Alive = true});
    CreateElements(id, Domain::Vertex, uint32_t(positions.size()));
    const auto &vertices = Records[id].Vertices;
    WriteVertices(Buffers.Vertices.GetMutable(vertices), positions);
    // Vertex-only buffers have no connectivity.
    std::ranges::fill(Buffers.OutgoingHalfedges.GetMutable(AddressesOf(vertices)), InvalidOffset);
    InitializeVertexNormals(id, normals);
    return id;
}

void MeshStore::PlanCreate(const MeshData &data, const MeshPrimitives &primitives, uint32_t skin_groups, uint32_t morph_target_count, const MeshAttributes &attrs) {
    const uint32_t vertices = data.Positions.size();
    const uint32_t faces = data.FaceCount();
    const uint32_t halfedges = data.HalfedgeCount();
    const uint32_t triangles = uint32_t(data.FaceCorners.size()) - 2u * faces;
    PlanGeometry(vertices, faces, halfedges, triangles, attrs.PointData.size(), primitives.MaterialIndices.size());
    const auto corner_blocks = ElementArena<uint32_t>::BlockCount(halfedges), vertex_blocks = ElementArena<uint32_t>::BlockCount(vertices);
    for (const auto &custom : attrs.Custom) {
        const auto blocks = custom.Domain == AttributeDomain::Vertex ? vertex_blocks : custom.Domain == AttributeDomain::Face ? ElementArena<uint32_t>::BlockCount(faces) :
                                                                                                                                corner_blocks;
        WithAttributeValues(Buffers.Named, custom.Type, [&](auto &values) { values.PlanAdditional(blocks); });
    }
    if (primitives.MaterialIndices.size() > 1u) Buffers.Named.Ints.PlanAdditional(faces ? ElementArena<uint32_t>::BlockCount(faces) : vertex_blocks);
    if (skin_groups > 0) Buffers.Skin.Values.PlanAdditional(vertex_blocks * skin_groups);
    if (morph_target_count > 0) Buffers.Morph.Values.PlanAdditional(vertex_blocks * morph_target_count);
}

void MeshStore::PlanGeometry(uint32_t vertices, uint32_t faces, uint32_t halfedges, uint32_t triangles, uint32_t words, uint32_t materials) {
    Buffers.Vertices.PlanAdditional(vertices);
    Buffers.PointData.PlanAdditional(words);
    Buffers.FaceTriangles.PlanAdditional(faces);
    Buffers.Triangles.PlanAdditional(triangles);
    Buffers.FaceCorners.PlanAdditional(halfedges);
    Buffers.EdgeHalfedges.PlanAdditional(halfedges);
    Buffers.PrimitiveMaterials.PlanAdditional(materials);
}

// The attributes that a generating pass copies. It writes primitives separately.
static void GeneratedAttributes(const MeshStore &store, uint32_t source, auto &&visit) {
    store.ForEachNamedAttribute(source, [&](uint32_t index, const NamedAttribute &entry) {
        if (entry.Domain == AttributeDomain::Vertex && entry.NameView() != VertexPrimitiveName) visit(index, entry);
    });
}

void MeshStore::PlanGenerated(uint32_t source, const GeneratedMesh &m, std::span<const AttributeType> added) {
    PlanGeometry(m.Vertices, m.Faces, 4 * m.Faces, 2 * m.Faces, m.Points.Words, m.Materials);
    if (!m.Vertices) return;
    const auto blocks = ElementArena<uint32_t>::BlockCount(m.Vertices);
    const auto plan = [&](AttributeType type) { WithAttributeValues(Buffers.Named, type, [&](auto &values) { values.PlanAdditional(blocks); }); };
    GeneratedAttributes(*this, source, [&](uint32_t, const NamedAttribute &entry) { plan(entry.Type); });
    std::ranges::for_each(added, plan);
    if (FindAttribute(source, VertexPrimitiveName) != InvalidOffset) Buffers.Named.Ints.PlanAdditional(ElementArena<uint32_t>::BlockCount(m.Faces ? m.Faces : m.Vertices));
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
    const auto id = AcquireId({.Alive = true});
    CreateElements(id, Domain::Vertex, m.Vertices);
    auto &r = WriteRecord(id);
    const auto v = AddressesOf(r.Vertices);
    Buffers.Vertices.CaptureWrite(v);
    Buffers.VertexCorners.CaptureWrite(v);
    Buffers.BaseVertexNormals.CaptureWrite(v);
    if (m.Points.Words) AllocatePointData(id, m.Points);
    if (m.Faces) {
        AllocateConnectivity(id, 4 * m.Faces, m.Faces, true);
        CreateElements(id, Domain::Triangle, 2 * m.Faces);
        Buffers.FaceCorners.CaptureWrite(AddressesOf(r.FaceCorners));
        Buffers.FaceRanges.CaptureWrite(AddressesOf(r.FaceData));
    } else Buffers.OutgoingHalfedges.CaptureWrite(v);
    if (m.Materials) {
        r.PrimitiveMaterials = Buffers.PrimitiveMaterials.Allocate(m.Materials);
        const auto materials = Buffers.PrimitiveMaterials.Get(Get(source).PrimitiveMaterials);
        auto out = Buffers.PrimitiveMaterials.GetMutable(r.PrimitiveMaterials);
        if (materials.empty()) out[0] = 0;
        else std::ranges::copy(materials, out.begin());
        if (FindAttribute(source, VertexPrimitiveName) != InvalidOffset) (void)AddAttribute(id, m.Faces ? AttributeDomain::Face : AttributeDomain::Vertex, AttributeType::Int, m.Faces ? FacePrimitiveName : VertexPrimitiveName);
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
    for (const auto domain : ElementDomains) WithDomain(Buffers, domain, [&](auto &arena) { arena.PlannedBlocks += DomainRange(record, domain).Blocks.Values.Count; });
    ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &, auto &&ranges) {
        if (const auto *range = ranges(record)) arena.PlanAdditional(range->Count);
    });
}

uint64_t MeshStore::RecordWords(TopologyCounts counts) const {
    uint64_t bytes = 0u;
    for (const auto domain : ElementDomains) {
        const auto elements = domain == Domain::Vertex ? counts.Vertices : domain == Domain::Face ? counts.Faces :
                                                                                                    counts.Halfedges;
        ForEachDomainArray(Buffers, domain, [&](const auto &, const ArenaInfo &, uint64_t block_bytes) { bytes += ElementArena<uint32_t>::BlockCount(elements) * block_bytes; });
    }
    return bytes / sizeof(uint32_t);
}

void MeshStore::CommitReserves() {
    ForEachArena(Buffers, [](auto &arena, const ArenaInfo &, auto &&) { arena.CommitPlanned(); });
    ForEachDomain([&](Domain domain) {
        const auto planned = WithDomain(Buffers, domain, [](auto &arena) { return std::exchange(arena.PlannedBlocks, 0u); });
        if (!planned) return;
        ForEachDomainArray(Buffers, domain, [&](auto &arena, const ArenaInfo &, uint64_t bytes) { arena.Buffer.Reserve(arena.Buffer.UsedSize + planned * bytes); });
    });
}

MeshStore::LayerChanges MeshStore::SetMeshLayers(uint32_t id, const MeshData &data, const MeshAttributes &attrs, const MeshPrimitives &primitives, bool has_authored_normals) {
    const profile::CpuScope scope{"CreateMesh"};
    const uint32_t face_count = data.FaceCount();

    auto &record = WriteRecord(id);
    const bool refresh = record.PrimitiveMaterials.Count != 0u;
    const bool shade = !refresh || record.HasAuthoredNormals || has_authored_normals || attrs.Shading.has_value();
    bool changed = shade;
    if (shade) Unshaded.push_back(id);
    record.HasAuthoredNormals = has_authored_normals || attrs.Normals.has_value();
    if (!attrs.PointData.empty()) record.PointData = Buffers.PointData.Allocate(std::span{attrs.PointData});
    if (!refresh) {
        const auto normals = attrs.Normals ? std::span<const vec3>{attrs.Normals->Values} : std::span<const vec3>{};
        record.PointNormalCount = uint32_t(normals.size());
        InitializeVertexNormals(id, normals);
    }

    // Keep unoccupied material slots for later animation samples.
    if (!refresh && (face_count || !primitives.ElementPrimitiveIndices.empty() || !primitives.MaterialIndices.empty())) {
        record.PrimitiveMaterials = Buffers.PrimitiveMaterials.Allocate(std::max(1u, uint32_t(primitives.MaterialIndices.size())));
        const auto materials = Buffers.PrimitiveMaterials.GetMutable(record.PrimitiveMaterials);
        materials[0] = 0u;
        std::ranges::copy(primitives.MaterialIndices, materials.begin());
    }
    changed |= SetElementPrimitives(id, primitives.ElementPrimitiveIndices);

    if (shade) {
        for (const auto name : {CustomNormalName, SharpFaceName, SharpEdgeName}) RemoveAttribute(id, name);
    }
    return {shade, changed};
}

// Store the elements' primitives only if one is nonzero and return whether one changed.
bool MeshStore::SetElementPrimitives(uint32_t id, std::span<const uint32_t> primitives) {
    const bool faces = Records.at(id).FaceData.Count != 0u;
    const auto name = faces ? FacePrimitiveName : VertexPrimitiveName;
    if (std::ranges::none_of(primitives, std::identity{})) return RemoveAttribute(id, name);
    const auto held = HeldView<int32_t>(id, name);
    if (std::ranges::all_of(std::views::iota(size_t{0}, primitives.size()), [&](size_t i) { return uint32_t(held.GetOr(i)) == primitives[i]; })) return false;
    const auto attribute = EnsureAttribute(id, faces ? AttributeDomain::Face : AttributeDomain::Vertex, AttributeType::Int, name);
    SetAttribute<int32_t>(attribute, 0u, {reinterpret_cast<const int32_t *>(primitives.data()), primitives.size()});
    return true;
}

uint32_t MeshStore::BeginTopologyOutput(uint32_t source, std::span<const uint32_t> materials) {
    const auto &src = Records.at(source);
    Record record{
        .SubdivisionLevel = src.SubdivisionLevel,
        .PrimitiveMaterials = Buffers.PrimitiveMaterials.Allocate(uint32_t(materials.size())),
        .SelectionSummary = Buffers.SelectionSummary.Allocate(1),
        .ConnectivityFaceStarts = true,
        .SkinGroups = src.SkinGroups,
        .CageDeform = src.CageDeform,
        .MorphTargetCount = src.MorphTargetCount,
        .HasAuthoredNormals = src.HasAuthoredNormals,
        .DefaultMorphWeights = src.DefaultMorphWeights,
        .Shapes = src.Shapes,
        .NextShape = src.NextShape,
        .Grids = src.Grids,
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

// Pack the fan lists of `count` vertex addresses from `from` on into one allocation for all copies and write the first copy's roots from `to` on.
static Range CopyFans(MeshArenas &a, CloneCopies &copies, uint32_t n, uint32_t from, uint32_t to, uint32_t count) {
    const auto roots = a.VertexCorners.Get({from, count});
    std::vector<Range> lists;
    uint64_t items = 0u;
    for (const auto root : roots) {
        AppendRange(lists, {root.x, root.y});
        items += root.y;
    }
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
    const auto written = a.VertexCorners.GetMutable({to, count});
    for (uint32_t i = 0u; i < count; ++i) written[i] = roots[i].y ? uvec2{std::exchange(next, next + roots[i].y), roots[i].y} : NoFan;
    return fans;
}

std::vector<uint32_t> MeshStore::CloneMeshes(CloneCopies &copies, std::span<const uint32_t> source_ids, bool render) {
    const profile::CpuScope scope{"CloneMeshes"};
    std::vector<uint32_t> ids;
    ids.reserve(source_ids.size());
    // Allocate the entire batch before encoding copies because arena growth can relocate either side.
    for (const auto src_id : source_ids) {
        Record copy{Records.at(src_id)};
        const bool renders = render && HasRender(copy);
        if (!renders) ResetRender(copy);
        const auto id = AcquireId(std::move(copy));
        DerivedRecords[id] = DerivedRecords.at(src_id);
        DerivedRecords[id].NormalRevision = ++NextNormalRevision;
        DerivedRecords[id].CreatedStep = Step;
        const auto &src = Records[src_id];
        auto &dst = Records[id];
        ForEachDomain([&](Domain domain) {
            auto &range = DomainRange(dst, domain);
            const auto blocks = range.Blocks.Values.Count;
            range = {.Blocks = {WithDomain(Buffers, domain, [&](auto &arena) { return arena.Live.Allocate(blocks); }), blocks}, .Count = range.Count};
        });
        ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&ranges) {
            if (ranges(src) && (renders || !info.RenderRange)) *ranges(dst) = arena.Allocate(ranges(src)->Count);
        });
        for (const auto payload : RenderPayloads) WithPayload(Buffers.Render, dst, payload, [](auto &, ArenaRange &range) { range.Capacity = range.Values.Count; });
        ids.push_back(id);
    }
    ForEachDomain([&](Domain domain) { MirrorDomain(domain); });
    for (uint32_t i = 0u; i < ids.size(); ++i) {
        const auto &src = Records[source_ids[i]];
        const auto &dst = Records[ids[i]];
        ForEachDomain([&](Domain domain) {
            const auto from = DomainRange(src, domain).Blocks.Values, to = DomainRange(dst, domain).Blocks.Values;
            if (!to.Count) return;
            ForEachDomainArray(Buffers, domain, [&](auto &arena, const ArenaInfo &info, uint64_t bytes) {
                if (!src.PointData.Count && &arena.Buffer == &Buffers.VertexCorners.Buffer) return;
                if (info.Membership) {
                    std::ranges::copy(arena.Buffer.template GetSpan<std::byte>().subspan(from.Offset * bytes, to.Count * bytes), arena.Buffer.GetMutableRange(to.Offset * bytes, to.Count * bytes).begin());
                    return;
                }
                CaptureCopy(copies, arena.Buffer, bytes, from.Offset, to.Offset, to.Count);
                for (const auto &field : info.Fields) {
                    if (field.Target == Domain::None && !field.Payload) copies.Offset(arena.Buffer, {.ByteOffset = to.Offset * bytes + field.Offset, .Count = to.Count * RenderBlockSize, .Stride = uint32_t(bytes / RenderBlockSize / sizeof(uint32_t)), .Shift = dst.PrimitiveMaterials.Offset - src.PrimitiveMaterials.Offset});
                }
            });
        });
        ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &, auto &&ranges) {
            constexpr auto stride = sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>);
            const auto *from = ranges(src), *to = ranges(dst);
            if (!from || !to->Count) return;
            if (from == &src.PointData) {
                // The scheduler reads the header before submission. Payload readers follow the clone on the chain.
                constexpr uint32_t header = PointHeaderWords;
                std::ranges::copy(Buffers.PointData.Get({from->Offset, header}), Buffers.PointData.GetMutable({to->Offset, header}).begin());
                CaptureCopy(copies, arena.Buffer, 4u, from->Offset + header, to->Offset + header, from->Count - header);
            } else CaptureCopy(copies, arena.Buffer, stride, from->Offset, to->Offset, from->Count);
        });
        std::vector<uint32_t> attributes;
        ForEachNamedAttribute(source_ids[i], [&](uint32_t attribute, const NamedAttribute &) { attributes.push_back(attribute); });
        for (const auto attribute : attributes) {
            const auto entry = NamedAttributes[attribute];
            const auto values = WithAttributeValues(Buffers.Named, entry.Type, [&](auto &arena) {
                const auto range = arena.Allocate(entry.Values.Count);
                CaptureCopy(copies, arena.Buffer, sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>), entry.Values.Offset, range.Offset, range.Count);
                return range;
            });
            AcquireAttribute(entry.WithStorage(ids[i], values));
        }
        if (const auto from = AddressesOf(src.Vertices), to = AddressesOf(dst.Vertices); !src.PointData.Count && to.Count) CopyFans(Buffers, copies, 1u, from.Offset, to.Offset, to.Count);
    }
    return ids;
}

void MeshStore::ResetEditState(state::Registry &r, mtl::ComputeChain &chain, uint32_t id, uint32_t source) {
    SelectionUpdate update{.StoreId = id};
    for (uint32_t s = 0u; s < SelectionDomains.size(); ++s) {
        const auto domain = SelectionDomains[s];
        const auto to = DomainRange(Records[id], domain).Blocks.Values, from = DomainRange(Records[source], domain).Blocks.Values;
        const auto paired = std::min(from.Count, to.Count);
        const auto selection = SelectionArena(Buffers, domain).Get({to.Offset, paired}), hidden = HiddenArena(Buffers, domain).Get({to.Offset, paired}), kept = HiddenArena(Buffers, domain).Get({from.Offset, paired});
        std::vector<uint32_t> selected, shown;
        for (uint32_t b = 0u; b < paired; ++b) {
            if (selection[b] != SelectionBlock{}) selected.push_back(b);
            if (hidden[b] != kept[b]) shown.push_back(b);
        }
        EditSelectionBlocks(id, SelectionElements[s], selected, [](uint32_t, auto &words) { words = {}; });
        EditHiddenBlocks(id, SelectionElements[s], shown, [&](uint32_t block, auto &words) { words = kept[block]; });
        std::ranges::set_union(selected, shown, std::back_inserter(update.Blocks[s]));
    }
    if (Records.at(id).SelectionSummary.Count) UpdateSelection(r, chain, std::array{update});
}

void MeshStore::SelectMasks(state::Registry &r, mtl::ComputeChain &chain, uint32_t id, const GeometryMasks &masks) {
    SelectionUpdate update{.StoreId = id};
    for (uint32_t s = 0u; s < SelectionDomains.size(); ++s) {
        const auto domain = SelectionDomains[s];
        const auto blocks = DomainRange(Records.at(id), domain).Blocks.Values;
        const auto from = masks.Get(SelectionElements[s]);
        const auto selection = SelectionArena(Buffers, domain).Get(blocks);
        const auto live = WithDomain(Buffers, domain, [](const auto &arena) { return arena.Live.Buffer.template GetSpan<SelectionBlock>(); }).subspan(blocks.Offset, blocks.Count);
        const auto mask = [&](uint32_t block) {
            auto words = from.Arena->Get({from.First + block, 1u})[0];
            for (uint32_t w = 0u; w < MeshElementBlockWords; ++w) words[w] &= live[block][w];
            return words;
        };
        for (uint32_t b = 0u; b < blocks.Count; ++b) {
            if (selection[b] != mask(b)) update.Blocks[s].push_back(b);
        }
        EditSelectionBlocks(id, SelectionElements[s], update.Blocks[s], [&](uint32_t block, auto &words) { words = mask(block); });
    }
    if (Records.at(id).SelectionSummary.Count && std::ranges::any_of(update.Blocks, [](const auto &blocks) { return !blocks.empty(); })) UpdateSelection(r, chain, std::array{update});
}

namespace {
// Write consecutive copies of the first `bound` bits of `word_at` from handle `first` on of the mask that starts at block `base`.
// Clear the rest of the last block and keep the earlier bits.
void AppendMask(BufferArena<SelectionBlock> &arena, uint32_t base, uint32_t first, uint32_t bound, uint32_t copies, auto &&word_at) {
    const auto start = first / 32u, end = TileCount(uint64_t(first) + uint64_t(bound) * copies, MeshElementBlockSize) * MeshElementBlockWords;
    const auto to = arena.Buffer.GetMutableSpan<uint32_t>({base * MeshElementBlockWords + start, end - start});
    std::ranges::fill(to.subspan(1u), 0u);
    to[0] &= (1u << first % 32u) - 1u;
    for (uint32_t c = 0u; c < copies; ++c) {
        for (uint32_t h = 0u; h < bound; h += 32u) {
            const auto at = first % 32u + uint64_t(c) * bound + h;
            const auto shift = at % 32u;
            const uint32_t value = word_at(h / 32u) & (~0u >> (32u - std::min(32u, bound - h)));
            to[at / 32u] |= value << shift;
            if (shift && value >> (32u - shift)) to[at / 32u + 1u] |= value >> (32u - shift);
        }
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
    const bool points = CloudBasis(first->Basis);
    PointLayout layout;
    auto &out = layout.Geometry;
    out.Basis = first->Basis;
    out.Wrap = first->Wrap;
    out.SplatFlags = first->SplatFlags;
    bool identified = false;
    for (const auto &part : parts) {
        const auto v = shape(part);
        if (!v || v->Basis != out.Basis || v->Wrap != out.Wrap || bool(v->Orientation.Offset) != bool(first->Orientation.Offset) || (v->SplatFlags ^ first->SplatFlags) & SplatLinear) return {};
        out.SplatFlags &= v->SplatFlags;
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
    primitives.ForEach(record.PrimitiveData, [&](ElementHandle, uint32_t address) {
        primitives.GetMutable({address, 1u})[0].PrimitiveMaterialOffset = OffsetOrInvalid(record.PrimitiveMaterials);
    });
}

std::vector<Range> MeshStore::CopyAppendedPositions(const MeshPipelines &pipelines, mtl::ComputeChain &chain, std::span<const ConcatPart> parts) {
    auto &vertices = Buffers.Vertices;
    const auto range = [&](const ConcatPart &part) { return Records.at(part.StoreId).Vertices; };
    auto to = vertices.Base(range(parts.front())) + vertices.LiveBound(range(parts.front()));
    for (const auto &part : parts.subspan(1u)) to -= vertices.LiveBound(range(part));
    std::vector<Range> written;
    CloneCopies copies;
    for (const auto &part : parts.subspan(1u)) {
        const auto bound = vertices.LiveBound(range(part));
        CaptureCopy(copies, vertices.Buffer, sizeof(Vertex), vertices.Base(range(part)), to, bound);
        AppendRange(written, {to, bound});
        to += bound;
    }
    copies.Encode(chain, pipelines);
    return written;
}

std::vector<uint32_t> MeshStore::Concatenate(state::Registry &r, mtl::ComputeChain &chain, std::span<const std::vector<ConcatPart>> concatenations, bool append) {
    const profile::CpuScope scope{"Concatenate"};
    // Track handle bounds and first destination handles by domain, plus the primitive offset and stride between copies.
    struct Placed {
        std::array<uint32_t, DomainCount> Bound{}, First{};
        uint32_t PrimitiveBase{}, PrimitiveStep{};
        bool Tabled{};
    };
    struct Output {
        uint32_t Id;
        bool Appends{}; // The first part is the destination
        std::vector<Placed> Parts;
        std::array<uint32_t, DomainCount> Kept{}, Total{}; // Handle bounds of the destination before and after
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
            record.ConnectivityFaceStarts |= src.ConnectivityFaceStarts;
            record.HasAuthoredNormals |= src.HasAuthoredNormals;
        }
        Output output{.Appends = appends};
        record.UnpairedCorners = 0u;
        bool classified = false;
        for (const auto &part : parts) {
            const auto &src = Records[part.StoreId];
            // Parts share no elements, so each keeps its corner classes. Only triangles are classified.
            if (src.TriangleData.Count && !std::exchange(classified, true)) record.Classification = src.Classification;
            else if (src.TriangleData.Count && record.Classification != src.Classification) record.Classification = uint32_t(CornerClassMode::Mixed);
            record.UnpairedCorners += src.UnpairedCorners * part.Copies;
            auto &placed = output.Parts.emplace_back();
            for (const auto domain : ElementDomains) {
                const auto d = uint32_t(domain);
                placed.Bound[d] = WithDomain(Buffers, domain, [&](const auto &arena) { return arena.LiveBound(DomainRange(src, domain)); });
                placed.First[d] = output.Total[d];
                output.Total[d] += placed.Bound[d] * part.Copies;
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
                const auto merged = std::ranges::find(attributes, entry.Name, &NamedAttribute::Name);
                if (merged == attributes.end()) attributes.push_back(entry);
                else if (merged->Interpolation != entry.Interpolation) merged->Interpolation = SurfaceInterpolation::Automatic;
            });
        }
        // Parts whose slots follow others' in the table offset the primitives of all their elements.
        if (table.size() > 1u) {
            for (const auto &part : parts) {
                const auto &src = Records[part.StoreId];
                const bool faces = src.FaceData.Count != 0u;
                if (!faces && !src.PrimitiveMaterials.Count) continue;
                const auto name = AttributeNameOf(faces ? FacePrimitiveName : VertexPrimitiveName);
                if (!std::ranges::contains(attributes, name, &NamedAttribute::Name)) attributes.push_back({.Domain = faces ? AttributeDomain::Face : AttributeDomain::Vertex, .Type = AttributeType::Int, .Name = name});
            }
        }
        if (appends) {
            output.Id = parts.front().StoreId;
            WriteRecord(output.Id) = std::move(record);
        } else {
            for (const auto domain : ElementDomains) DomainRange(record, domain) = {};
            ForEachArena(Buffers, [&](auto &, const ArenaInfo &, auto &&ranges) {
                if (auto *range = ranges(record)) *range = {};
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
            if (output.Total[d] == output.Kept[d]) continue;
            const auto end = TileCount(output.Total[d], MeshElementBlockSize);
            UseElementBlocks(id, domain, end);
            WithDomain(Buffers, domain, [&](auto &arena) {
                auto &range = DomainRange(Records[id], domain);
                if (point_data->Words && domain == Domain::Vertex) return arena.SetLive(range, {0u, output.Total[d]}, true);
                if constexpr (std::remove_cvref_t<decltype(arena)>::BlockSize == MeshElementBlockSize) {
                    for (uint32_t p = uint32_t(appends); p < parts.size(); ++p) {
                        const auto &placed = output.Parts[p];
                        const auto live = arena.LiveWords(DomainRange(Records[parts[p].StoreId], domain));
                        if (placed.Bound[d]) AppendMask(arena.Live, range.Blocks.Values.Offset, placed.First[d], placed.Bound[d], parts[p].Copies, [&](uint32_t w) { return live[w]; });
                    }
                }
                const auto local = output.Kept[d] / MeshElementBlockSize;
                arena.Recount(range, {local, end - local});
            });
        }
        const auto blocks_of = [&](Domain domain) { return DomainRange(Records[id], domain).Blocks.Values.Count; };
        // Fill the destination's elements in layers that only other parts have.
        const auto kept_blocks = [&](Domain domain) { return Range{0u, TileCount(output.Kept[uint32_t(domain)], MeshElementBlockSize)}; };
        ForEachLayer(Buffers, [&, layer = 0u](auto &target, const LayerInfo &info, auto &&, auto &&range) mutable {
            const auto per = output.Entries[layer++];
            if (!per) return;
            auto &values = *range(WriteRecord(id));
            if (info.Render) {
                GrowOwners(target, values, blocks_of(info.Elements));
                return;
            }
            const bool added = !values.Count;
            target.Values.Grow(values, kept_blocks(info.Elements).Count * per, blocks_of(info.Elements) * per);
            if (added) target.Clear(values, kept_blocks(info.Elements), per);
        });
        for (const auto &attribute : attributes) {
            const auto domain = ElementDomainOf(attribute.Domain);
            const auto held = FindAttribute(id, attribute.NameView());
            auto entry = held == InvalidOffset ? attribute.WithStorage(id) : attribute;
            const bool covered = WithAttributeValues(Buffers.Named, entry.Type, [&](auto &values) {
                const bool changed = values.Grow(entry.Values, kept_blocks(domain).Count, blocks_of(domain));
                if (held == InvalidOffset) FillRange(values, entry.Values, kept_blocks(domain), FilledBlock<ArenaValue<std::remove_cvref_t<decltype(values)>>>(entry.Default));
                return changed;
            });
            if (held == InvalidOffset) AcquireAttribute(std::move(entry));
            else if (covered || NamedAttributes[held].Interpolation != entry.Interpolation) WriteAttribute(held) = std::move(entry);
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
    CloneCopies copies;
    std::vector<PlaceCopiesJob> placements;
    std::vector<SplatTransformJob> placed_splats;
    std::vector<SelectionUpdate> updates;
    for (uint32_t o = 0u; o < outputs.size(); ++o) {
        const auto &parts = concatenations[o];
        const auto &output = outputs[o];
        const auto id = output.Id;
        if (id == InvalidOffset) continue;
        if (const auto summary = Records[parts.front().StoreId].SelectionSummary; !output.Appends) CaptureCopy(copies, Buffers.SelectionSummary.Buffer, sizeof(EditSelectionSummary), summary.Offset, Records[id].SelectionSummary.Offset, summary.Count);
        for (uint32_t p = uint32_t(output.Appends); p < parts.size(); ++p) {
            const auto [source, n, transforms] = parts[p];
            if (!n) continue;
            const auto &src = Records[source];
            const auto &placed = output.Parts[p];
            const auto &bound = placed.Bound;
            const auto address = [&](const Record &record, Domain domain) { return DomainRange(record, domain).Blocks.Values.Offset * MeshElementBlockSize; };
            for (const auto domain : ElementDomains) {
                const auto d = uint32_t(domain);
                if (!bound[d]) continue;
                ForEachDomainArray(Buffers, domain, [&](auto &arena, const ArenaInfo &info, uint64_t bytes) {
                    if (info.BlockIndexed || (!src.PointData.Count && &arena.Buffer == &Buffers.VertexCorners.Buffer)) return;
                    const auto size = bytes / MeshElementBlockSize, to = (address(Records[id], domain) + placed.First[d]) * size;
                    arena.Buffer.CaptureWrite(to, uint64_t(bound[d]) * n * size);
                    copies.Copy(arena.Buffer, {.Source = address(src, domain) * size, .Destination = to, .Bytes = bound[d] * size, .Step = bound[d] * size, .Copies = n});
                    if (info.References == Domain::None) return;
                    const auto reference = uint32_t(info.References);
                    copies.Offset(arena.Buffer, {.ByteOffset = to, .Count = uint32_t(bound[d] * (size / sizeof(uint32_t))), .Shift = placed.First[reference], .Copies = n, .Step = bound[d] * size, .ShiftStep = bound[reference]});
                });
                if (!SelectableDomain(domain)) continue;
                for (auto *marks : {&SelectionArena(Buffers, domain), &HiddenArena(Buffers, domain)}) {
                    const auto words = WordsOf(*marks, DomainRange(src, domain).Blocks.Values);
                    AppendMask(*marks, DomainRange(Records[id], domain).Blocks.Values.Offset, placed.First[d], bound[d], n, [&](uint32_t w) { return words[w]; });
                }
            }
            ForEachLayer(Buffers, [&, layer = 0u](auto &target, const LayerInfo &info, auto &&entries, auto &&range) mutable {
                const auto per = output.Entries[layer++];
                const auto d = uint32_t(info.Elements);
                if (!per || !bound[d] || info.Render) return;
                using T = typename std::remove_cvref_t<decltype(target)>::Block::value_type;
                const auto to = *range(Records[id]), from = *range(src);
                const auto held = from.Count ? entries(src) : 0u;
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
                // Remap sector roots as halfedge handles.
                if constexpr (std::same_as<T, uint32_t>) {
                    if (&target == &Buffers.CornerSectors) copies.Offset(target.Values.Buffer, {.ByteOffset = (uint64_t(to.Offset) * MeshElementBlockSize + placed.First[d]) * 4u, .Count = bound[d], .Shift = placed.First[d], .Copies = n, .Step = bound[d] * 4u, .ShiftStep = bound[d]});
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
                        const auto words = from == InvalidOffset ? std::span<const uint32_t>{} : WordsOf(values, NamedAttributes[from].Values);
                        AppendMask(values, entry.Values.Offset, placed.First[d], bound[d], n, [&](uint32_t w) { return from != InvalidOffset ? words[w] : entry.Default[0] ? ~0u :
                                                                                                                                                                             0u; });
                    } else if (from != InvalidOffset) {
                        values.Buffer.CaptureWrite(at * sizeof(T), uint64_t(bound[d]) * n * sizeof(T));
                        copies.Copy(values.Buffer, {.Source = uint64_t(NamedAttributes[from].Values.Offset) * MeshElementBlockSize * sizeof(T), .Destination = at * sizeof(T), .Bytes = uint64_t(bound[d]) * sizeof(T), .Step = uint64_t(bound[d]) * sizeof(T), .Copies = n});
                    } else {
                        T value;
                        std::memcpy(&value, entry.Default.data(), sizeof(T));
                        std::ranges::fill(values.Buffer.template GetMutableSpan<T>({uint32_t(at), bound[d] * n}), value);
                    }
                    // Offset primitives by the slots of preceding parts and copies.
                    if (placed.Tabled && (entry.NameView() == FacePrimitiveName || entry.NameView() == VertexPrimitiveName)) {
                        const auto skipped = uint32_t(p == 0u);
                        copies.Offset(values.Buffer, {.ByteOffset = (at + uint64_t(skipped) * bound[d]) * 4u, .Count = bound[d], .Shift = placed.PrimitiveBase, .Copies = n - skipped, .Step = bound[d] * 4u, .ShiftStep = placed.PrimitiveStep});
                    }
                });
            });
            // Append fan items in vertex order and shift roots by the preceding item count.
            constexpr auto V = uint32_t(Domain::Vertex), H = uint32_t(Domain::Halfedge), F = uint32_t(Domain::Face);
            if (bound[V] && !src.PointData.Count) {
                const auto at = address(Records[id], Domain::Vertex) + placed.First[V];
                const auto fans = CopyFans(Buffers, copies, n, address(src, Domain::Vertex), at, bound[V]);
                Buffers.VertexCorners.CaptureWrite({at, bound[V] * n});
                const auto items = fans.Count / n;
                for (const auto [word, domain] : {std::pair{0u, H}, std::pair{1u, F}}) {
                    copies.Offset(Buffers.VertexFans.Items.Buffer, {.ByteOffset = uint64_t(fans.Offset) * sizeof(uvec2) + word * 4u, .Count = items, .Stride = 2u, .Shift = placed.First[domain], .Copies = n, .Step = uint64_t(items) * sizeof(uvec2), .ShiftStep = bound[domain]});
                }
                copies.Copy(Buffers.VertexCorners.Buffer, {.Source = uint64_t(at) * sizeof(uvec2), .Destination = uint64_t(at + bound[V]) * sizeof(uvec2), .Bytes = uint64_t(bound[V]) * sizeof(uvec2), .Step = uint64_t(bound[V]) * sizeof(uvec2), .Copies = n - 1u});
                copies.Offset(Buffers.VertexCorners.Buffer, {.ByteOffset = uint64_t(at + bound[V]) * sizeof(uvec2), .Count = bound[V], .Stride = 2u, .Shift = items, .Copies = n - 1u, .Step = uint64_t(bound[V]) * sizeof(uvec2), .ShiftStep = items});
            }
            if (transforms.Slot != InvalidSlot && HasSplats(id)) {
                placed_splats.push_back({.Splats = Splats(id), .First = placed.First[V], .Count = bound[V] * n, .Transforms = transforms, .Bound = bound[V]});
            }
            if (transforms.Slot != InvalidSlot && bound[V]) placements.push_back({.PointData = PointBinding(Records[id]), .Transforms = transforms, .First = address(Records[id], Domain::Vertex) + placed.First[V], .Bound = bound[V], .Count = bound[V] * n, .VertexSlot = Buffers.Vertices.Buffer.Slot, .LiveSlot = Buffers.Vertices.Live.Buffer.Slot});
        }
        auto &update = updates.emplace_back(SelectionUpdate{.StoreId = id});
        for (uint32_t s = 0u; s < SelectionDomains.size(); ++s) {
            const auto d = uint32_t(SelectionDomains[s]);
            const auto first = output.Kept[d] / MeshElementBlockSize;
            if (output.Total[d] != output.Kept[d]) update.Blocks[s] = Consecutive({first, TileCount(output.Total[d], MeshElementBlockSize) - first});
        }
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
    if (!placed_splats.empty()) mtl::GatherPass(chain, pipelines[MeshPass::TransformSplats], std::span{placed_splats}, &SplatTransformJob::Count);
    UpdateSelection(r, chain, updates);
    return outputs | std::views::transform(&Output::Id) | std::ranges::to<std::vector>();
}

namespace {
// Look up a record's live elements by domain.
struct LiveElements {
    const MeshArenas &Arenas;
    const MeshStore::Record &Record;
    bool IsLive(Domain domain, uint32_t handle) const {
        return WithDomain(Arenas, domain, [&](const auto &arena) { return arena.Contains(DomainRange(Record, domain), ElementHandle{handle}); });
    }
    // Visit (handle, address).
    void ForEach(Domain domain, auto &&visit) const {
        WithDomain(Arenas, domain, [&](const auto &arena) { arena.ForEach(DomainRange(Record, domain), [&](ElementHandle handle, uint32_t address) { visit(handle.Value, address); }); });
    }
};

void ForEachRenderValue(const MeshArenas &b, const MeshStore::Record &r, auto &&fn) {
    ForEachArena(b, [&](const auto &arena, const ArenaInfo &info, auto &&ranges) {
        using Value = ArenaValue<std::remove_cvref_t<decltype(arena)>>;
        const auto bytes = std::as_bytes(arena.Buffer.template GetSpan<Value>());
        const auto visit = [&](uint32_t index) { fn(info, bytes.subspan(uint64_t(index) * sizeof(Value), sizeof(Value))); };
        if (const auto *range = ranges(r); range && info.RenderRange && info.Layer == Domain::None) {
            for (uint32_t i = 0u; i < range->Count; ++i) visit(range->Offset + i);
        }
        if (IsRenderDomain(info.Elements) && !info.BlockIndexed) LiveElements{b, r}.ForEach(info.Elements, [&](uint32_t, uint32_t address) { visit(address); });
    });
}
uint32_t WordAt(std::span<const std::byte> value, uint32_t offset) {
    uint32_t word;
    std::memcpy(&word, value.data() + offset, sizeof(word));
    return word;
}

// Check that the blocks in use end with a live element and that the counts match the live bits.
bool CountsLive(const auto &arena, const MeshElements &range) {
    const auto used = range.Blocks.Values;
    if (used.Count > range.Blocks.Capacity || used.Offset + range.Blocks.Capacity > arena.Live.HighWaterMark() || used.Count != arena.BlockCount(arena.LiveBound(range))) return false;
    const auto live = arena.LiveBlocks(range);
    const auto before = arena.Before.Get(used);
    uint32_t count = 0u;
    for (uint32_t b = 0u; b < used.Count; ++b) {
        if (before[b] != count) return false;
        for (const auto word : live[b]) count += uint32_t(std::popcount(word));
    }
    return count == range.Count;
}
Domain ActiveDomain(const EditSelectionSummary &summary) {
    const bool selectable = summary.Mode == Element::Vertex || summary.Mode == Element::Edge || summary.Mode == Element::Face;
    return selectable ? SelectionDomain(summary.Mode) : Domain::None;
}
} // namespace

bool MeshStore::Audit(std::string &why) const {
    const auto &render = Buffers.Render;
    std::array<std::vector<Range>, DomainCount> allocated;
    for (uint32_t id = 0u; id < Records.size(); ++id) {
        const auto &r = Records[id];
        if (!r.Alive) continue;
        const auto fail = [&](const std::string &what) {
            why = "Mesh record " + std::to_string(id) + " " + what + ".";
            return false;
        };
        std::string invalid;
        ForEachDomain([&](Domain domain) {
            const auto &range = DomainRange(r, domain);
            allocated[uint32_t(domain)].push_back(AllocationOf(range.Blocks));
            WithDomain(Buffers, domain, [&](const auto &arena) {
                if (!CountsLive(arena, range)) invalid = std::string{"miscounts its "} + DomainNames[uint32_t(domain)] + " elements";
                const auto live = arena.LiveWords(range);
                ForEachDomainArray(Buffers, domain, [&](const auto &marks, const ArenaInfo &info, uint64_t bytes) {
                    if (info.Membership || !info.BlockIndexed || !info.Tracked() || !invalid.empty()) return;
                    const auto words = marks.Buffer.template GetSpan<uint32_t>({uint32_t(range.Blocks.Values.Offset * bytes / 4u), uint32_t(live.size())});
                    if (!std::ranges::equal(words, live, [](uint32_t marked, uint32_t held) { return !(marked & ~held); })) invalid = std::string{"marks a dead element in "} + info.Name;
                });
            });
        });
        if (!invalid.empty()) return fail(invalid);
        const LiveElements elements{Buffers, r};
        const auto names = [&](Domain domain, uint32_t handle) { return handle == InvalidOffset || elements.IsLive(domain, handle); };
        ForEachArena(Buffers, [&](const auto &arena, const ArenaInfo &info, auto &&) {
            if (!invalid.empty() || info.References == Domain::None) return;
            constexpr auto Words = uint32_t(sizeof(ArenaValue<std::remove_cvref_t<decltype(arena)>>) / sizeof(uint32_t));
            const auto words = arena.Buffer.template GetSpan<uint32_t>();
            elements.ForEach(info.Elements, [&](uint32_t handle, uint32_t address) {
                const auto value = words.subspan(uint64_t(address) * Words, Words);
                bool valid = true;
                if (info.ReferenceSpan) {
                    valid = value[0] < value[1];
                    for (auto h = value[0]; valid && h < value[1]; ++h) valid = elements.IsLive(info.References, h);
                } else {
                    for (const auto h : value) valid &= names(info.References, h);
                }
                if (!valid && invalid.empty()) invalid = std::string{info.Name} + " at " + std::to_string(handle);
            });
        });
        if (!invalid.empty()) return fail("names a foreign or dead element in " + invalid);
        const auto items = Buffers.VertexFans.Items.Buffer.GetSpan<uvec2>();
        const auto roots = Buffers.VertexCorners.Buffer.GetSpan<uvec2>();
        elements.ForEach(Domain::Vertex, [&](uint32_t v, uint32_t address) {
            const auto root = roots[address];
            if (!root.y || !invalid.empty()) return;
            if (uint64_t(root.x) + root.y > items.size()) invalid = "fan of vertex " + std::to_string(v);
            for (uint32_t i = 0u; invalid.empty() && i < root.y; ++i) {
                const auto item = items[root.x + i];
                if (!elements.IsLive(Domain::Halfedge, item.x) || !names(Domain::Face, item.y)) invalid = "fan item of vertex " + std::to_string(v);
            }
        });
        if (!invalid.empty()) return fail("names a foreign or dead element in its " + invalid);
        uint32_t unpaired = 0u;
        const auto owners = Buffers.HalfedgeFaces.Buffer.GetSpan<uint32_t>(), opposites = Buffers.OppositeHalfedges.Buffer.GetSpan<uint32_t>();
        elements.ForEach(Domain::Halfedge, [&](uint32_t, uint32_t address) { unpaired += owners[address] != InvalidOffset && opposites[address] == InvalidOffset; });
        if (unpaired != r.UnpairedCorners) return fail("counts " + std::to_string(r.UnpairedCorners) + " unpaired face corners of " + std::to_string(unpaired));
        if (const auto sectors = Buffers.CornerSectors.View(r.CornerSectors); !sectors.empty()) {
            elements.ForEach(Domain::Halfedge, [&](uint32_t h, uint32_t) {
                if (invalid.empty() && !names(Domain::Halfedge, sectors[h])) invalid = "sector root of corner " + std::to_string(h);
            });
        }
        if (!invalid.empty()) return fail("names a foreign or dead element in its " + invalid);
        const auto covers = [&](Range range, uint32_t blocks, uint32_t high_water) { return range.Count >= blocks && range.Offset + range.Count <= high_water; };
        ForEachLayer(Buffers, [&](const auto &layer, const LayerInfo &info, auto &&entries, auto &&range) {
            const auto per = entries(r), blocks = DomainRange(r, info.Elements).Blocks.Values.Count;
            if (invalid.empty() && !(per ? covers(*range(r), blocks * per, layer.Values.HighWaterMark()) : !range(r)->Count)) invalid = info.Name;
        });
        ForEachNamedAttribute(id, [&](uint32_t, const NamedAttribute &entry) {
            const auto blocks = DomainRange(r, ElementDomainOf(entry.Domain)).Blocks.Values.Count;
            if (invalid.empty() && !WithAttributeValues(Buffers.Named, entry.Type, [&](const auto &values) { return covers(entry.Values, blocks, values.HighWaterMark()); })) invalid = entry.NameView();
        });
        if (!invalid.empty()) return fail("has a short " + invalid + " range");
        if (r.SelectionSummary.Count) {
            const auto &summary = Buffers.SelectionSummary.Get(r.SelectionSummary)[0];
            const auto domain = ActiveDomain(summary);
            if (summary.ActiveHandle != InvalidOffset && (domain == Domain::None || !elements.IsLive(domain, summary.ActiveHandle))) return fail("has a foreign or dead active element");
        }
        if (!HasRender(r)) continue;
        const auto used = [&](RenderPayload payload) { return WithPayload(render, r, payload, [](const auto &, const ArenaRange &range) { return range.Values.Count; }); };
        if (std::ranges::any_of(RenderPayloads, [&](RenderPayload payload) { return WithPayload(render, r, payload, [](const auto &, const ArenaRange &range) { return range.Values.Count > range.Capacity; }); })) return fail("uses a payload range past its capacity");
        ForEachRenderValue(Buffers, r, [&](const ArenaInfo &info, std::span<const std::byte> value) {
            for (const auto &field : info.Fields) {
                const auto handle = WordAt(value, field.Offset);
                const auto count = field.RunCount == InvalidOffset ? 1u : WordAt(value, field.RunCount);
                bool valid = true;
                if (field.Payload) valid = handle == InvalidOffset || uint64_t(handle) + count <= used(*field.Payload);
                else if (field.Target == Domain::None) valid = handle == OffsetOrInvalid(r.PrimitiveMaterials);
                else {
                    for (uint32_t i = 0u; handle != InvalidOffset && i < count; ++i) valid &= elements.IsLive(field.Target, handle + i);
                }
                if (!valid && invalid.empty()) invalid = std::string{info.Name} + " field at byte " + std::to_string(field.Offset);
            }
        });
        for (uint32_t topology = 0u; topology < 3u; ++topology) {
            const auto owners = render.ElementMeshlets[topology].View(r.ElementMeshlets[topology]);
            if (!owners.empty()) {
                elements.ForEach(RenderDomain(topology), [&](uint32_t handle, uint32_t) {
                    if (!names(Domain::Meshlet, owners[handle]) && invalid.empty()) invalid = "element owners";
                });
            }
        }
        const auto group_ids = render.GroupClusterIds.Get(r.GroupClusters.Values);
        elements.ForEach(Domain::Group, [&](uint32_t g, uint32_t address) {
            const auto &links = render.GroupLinks.Get({address, 1u})[0];
            for (const auto [first, count] : {std::pair{links.MemberOffset, links.MemberCount}, std::pair{links.ProxyOffset, links.ProxyCount}}) {
                for (uint32_t i = 0u; invalid.empty() && i < count; ++i) {
                    if (!elements.IsLive(Domain::Meshlet, group_ids[first + i])) invalid = "group " + std::to_string(g);
                }
            }
        });
        if (!invalid.empty()) return fail("names a foreign render member in its " + invalid);
        const auto nodes = render.LodNodes.Get(r.LodNodes);
        const auto first_meshlet = TreeFirstItem(uint32_t(nodes.size()));
        if (TreeNodeCount(render.Meshlets.HandleBound(r.MeshletData)) > nodes.size()) return fail("has meshlets past its traversal tree");
        const auto child_of = [&](uint32_t child) -> LodNode {
            if (child < first_meshlet) return child < nodes.size() ? nodes[child] : LodNode{};
            if (!elements.IsLive(Domain::Meshlet, child - first_meshlet)) return {};
            const auto &meshlet = render.Meshlets.Get({render.Meshlets.Base(r.MeshletData) + child - first_meshlet, 1u})[0];
            const bool grouped = meshlet.GroupIndex != InvalidOffset;
            return {
                .Center = meshlet.Center,
                .Radius = meshlet.Radius,
                .Error = grouped ? render.ClusterGroups.Get({render.ClusterGroups.Base(r.GroupData) + meshlet.GroupIndex, 1u})[0].Error : std::numeric_limits<float>::infinity(),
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
        elements.ForEach(Domain::Meshlet, [&](uint32_t m, uint32_t address) {
            const auto &meshlet = render.Meshlets.Get({address, 1u})[0];
            if (!invalid.empty() || meshlet.Topology >= 3u) return;
            const auto domain = RenderDomain(meshlet.Topology);
            const auto owners = render.ElementMeshlets[meshlet.Topology].View(r.ElementMeshlets[meshlet.Topology]);
            if (meshlet.RefinedGroup == InvalidOffset) {
                for (uint32_t i = 0u; invalid.empty() && i < meshlet.TriangleCount; ++i) {
                    const auto handle = triangle_ids[meshlet.TriangleOffset + i];
                    const bool owned = extras.Count ? uint64_t(handle) * 3u + 3u <= extras.Count : elements.IsLive(domain, handle) && owners.GetOr(handle, InvalidOffset) == m;
                    if (!owned) invalid = "cluster " + std::to_string(m) + " element " + std::to_string(handle);
                }
            }
            // Preserve original coarse cluster corners until the stale group rebuilds.
            if (meshlet.RefinedGroup != InvalidOffset && MaskHas(render.DirtyGroups, render.ClusterGroups.Base(r.GroupData) + meshlet.RefinedGroup)) return;
            const auto corner_domain = meshlet.Topology == 0u ? Domain::Halfedge : Domain::Vertex;
            for (uint32_t i = 0u; invalid.empty() && i < meshlet.VertexCount; ++i) {
                const auto corner = vertex_corners[meshlet.VertexOffset + i];
                const bool live = extras.Count ? corner >= extras.Offset && corner < extras.Offset + extras.Count : elements.IsLive(corner_domain, corner);
                if (!live) invalid = "cluster " + std::to_string(m) + " vertex " + std::to_string(corner);
            }
        });
        if (!invalid.empty()) return fail("draws a foreign, dead or unowned element in " + invalid);
    }
    for (uint32_t d = 0u; d < allocated.size(); ++d) {
        auto &ranges = allocated[d];
        std::erase_if(ranges, [](Range range) { return !range.Count; });
        std::ranges::sort(ranges, {}, &Range::Offset);
        if (std::ranges::adjacent_find(ranges, [](Range a, Range b) { return a.Offset + a.Count > b.Offset; }) == ranges.end()) continue;
        why = std::string{"Mesh records share "} + DomainNames[d] + " blocks.";
        return false;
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
    put(r.ConnectivityFaceStarts);
    put(r.SkinGroups), put(r.CageDeform), put(r.MorphTargetCount), put(r.UnpairedCorners), put(r.HasAuthoredNormals), put(r.MorphShadingAuthored);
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
    for (const auto &grid : r.Grids) put_all(grid.Name), put(grid.Content), put(grid.Transform), put_all(grid.File), put_all(grid.Grid), put(grid.Index), put(grid.Vectors);
    const LiveElements elements{Buffers, r};
    const auto put_live = [&](Domain domain) {
        const auto live = WithDomain(Buffers, domain, [&](const auto &arena) { return arena.LiveWords(DomainRange(r, domain)); });
        put(live.size()), put_all(live);
    };
    for (const auto domain : ElementDomains) put_live(domain);
    ForEachArena(Buffers, [&](const auto &arena, const ArenaInfo &info, auto &&ranges) {
        if (!info.Bits || info.BlockIndexed || info.Layer != Domain::None || &arena.Buffer == &Buffers.VertexCorners.Buffer) return;
        const auto values = arena.Buffer.template GetSpan<ArenaValue<std::remove_cvref_t<decltype(arena)>>>();
        if (const auto *range = ranges(r); range && range->Count) put_all(values.subspan(range->Offset, range->Count));
        if (info.Elements != Domain::None) elements.ForEach(info.Elements, [&](uint32_t, uint32_t address) { put(values[address]); });
    });
    const auto items = Buffers.VertexFans.Items.Buffer.GetSpan<uvec2>();
    elements.ForEach(Domain::Vertex, [&](uint32_t, uint32_t address) {
        const auto root = Buffers.VertexCorners.Get({address, 1u})[0];
        put(root.y);
        put_all(items.subspan(root.y ? root.x : 0u, root.y));
    });
    for (const auto domain : SelectionDomains) {
        const auto blocks = DomainRange(r, domain).Blocks.Values;
        put_all(WordsOf(SelectionArena(Buffers, domain), blocks));
        put_all(WordsOf(HiddenArena(Buffers, domain), blocks));
    }
    // Hash only live handles across all layers including render data to exclude holes and spare capacity.
    const auto put_layers = [&](bool render) {
        ForEachLayer(Buffers, [&](const auto &layer, const LayerInfo &info, auto &&entries, auto &&range) {
            if (info.Render != render) return;
            const auto per = entries(r);
            put(per);
            elements.ForEach(info.Elements, [&](uint32_t handle, uint32_t) {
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
            elements.ForEach(ElementDomainOf(entry.Domain), [&](uint32_t handle, uint32_t) { put(view[handle]); });
        });
    }
    if (!HasRender(r)) return store::HashBytes(bytes);
    put(r.RenderTopologies), put(r.Level0Count), put(r.MeshletRevision), put(r.Meshlets), put(r.ElementMeshletBlockCounts);
    for (const auto domain : RenderDomains) put_live(domain);
    ForEachRenderValue(Buffers, r, [&](const ArenaInfo &info, std::span<const std::byte> value) {
        const auto first = bytes.size();
        bytes.insert(bytes.end(), value.begin(), value.end());
        for (const auto &field : info.Fields) {
            if (field.Target != Domain::None || field.Payload) continue;
            const uint32_t named = WordAt(value, field.Offset) == OffsetOrInvalid(r.PrimitiveMaterials);
            std::memcpy(bytes.data() + first + field.Offset, &named, sizeof(named));
        }
    });
    put_layers(true);
    put_all(render.PositionDirty.Get(r.MeshletData.Blocks.Values));
    put_all(render.DirtyGroups.Get(r.GroupData.Blocks.Values));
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
    std::vector<Range> materials, summaries, point_data, extras_faces, extras_edges;
    std::vector<uint32_t> temporary;
    for (const auto id : ids) {
        const auto &record = Records[id];
        AppendRange(materials, record.PrimitiveMaterials);
        AppendRange(summaries, record.SelectionSummary);
        AppendRange(point_data, record.PointData);
        AppendRange(extras_faces, record.ExtrasFaces);
        AppendRange(extras_edges, record.ExtrasEdges);
        if (CreatedInStep(id)) temporary.push_back(id);
    }
    const auto allocations = [&](std::span<const uint32_t> records, Domain domain) {
        std::vector<Range> ranges;
        for (const auto id : records) AppendRange(ranges, AllocationOf(DomainRange(Records[id], domain).Blocks));
        return ranges;
    };
    const auto fans = [&](std::span<const uint32_t> records) {
        std::vector<Range> ranges;
        for (const auto id : records) {
            for (const auto root : Buffers.VertexCorners.Get(AddressesOf(Records[id].Vertices))) AppendRange(ranges, {root.x, root.y});
        }
        return ranges;
    };
    // Zero coalesced ranges by arena for records created in this step.
    const auto for_each_coalesced = [](std::vector<Range> ranges, auto &&visit) {
        CoalesceRanges(ranges);
        std::ranges::for_each(ranges, visit);
    };
    auto items = fans(ids);
    for_each_coalesced(fans(temporary), [&](Range range) { ZeroRange(Buffers.VertexFans.Items, range); });
    ForEachArena(Buffers, [&](auto &arena, const ArenaInfo &info, auto &&ranges) {
        if (temporary.empty() || !info.Tracked() || info.RenderRange) return;
        std::vector<Range> held;
        for (const auto id : temporary) {
            if (const auto *range = ranges(Records[id])) held.push_back(*range);
        }
        for_each_coalesced(std::move(held), [&](Range range) { ZeroRange(arena, range); });
    });
    for (const auto domain : ElementDomains) for_each_coalesced(allocations(temporary, domain), [&](Range blocks) { ZeroDomainBlocks(Buffers, domain, blocks); });
    for (const auto id : temporary) {
        ZeroRange(Buffers.Render.ExtrasFaces, Records[id].ExtrasFaces);
        ZeroRange(Buffers.Render.ExtrasEdges, Records[id].ExtrasEdges);
    }
    ReleaseRender(ids);
    Buffers.Render.ExtrasFaces.Release(std::move(extras_faces));
    Buffers.Render.ExtrasEdges.Release(std::move(extras_edges));
    Buffers.VertexFans.Items.Release(std::move(items));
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
        WithDomain(Buffers, domain, [&](auto &arena) { arena.Live.Release(allocations(ids, domain)); });
    }
    Buffers.PrimitiveMaterials.Release(std::move(materials));
    Buffers.SelectionSummary.Release(std::move(summaries));
    Buffers.PointData.Release(std::move(point_data));
    if (Tracked) Tracked->Free.Write(FreeIds.size(), ids.size());
    for (const auto id : ids) {
        Records[id] = {};
        DerivedRecords[id] = {};
    }
    Released.append_range(ids);
    FreeIds.append_range(ids);
}

void MeshStore::LeaveRoom(uint32_t id) {
    const auto room = [](uint32_t used, uint32_t allocated) { return allocated >= used + used / 2u ? 0u : 2u * used; };
    const auto bound = [&](Domain domain) { return DomainRange(Records[id], domain).Blocks.Values.Count; };
    ForEachDomain([&](Domain domain) { ReserveElements(id, domain, room(bound(domain), DomainRange(Records[id], domain).Blocks.Capacity)); });
    ForEachLayer(Buffers, [&](auto &layer, const LayerInfo &info, auto &&entries, auto &&range) {
        auto values = *range(Records[id]);
        const auto used = bound(info.Elements) * entries(Records[id]), count = room(used, values.Count);
        if (info.Render ? GrowOwners(layer, values, count) : layer.Values.Grow(values, used, count)) *range(WriteRecord(id)) = values;
    });
    ForEachNamedAttribute(id, [&](uint32_t attribute, const NamedAttribute &entry) {
        auto values = entry.Values;
        const auto used = bound(ElementDomainOf(entry.Domain));
        if (WithAttributeValues(Buffers.Named, entry.Type, [&](auto &arena) { return arena.Grow(values, used, room(used, values.Count)); })) WriteAttribute(attribute).Values = values;
    });
    for (const auto payload : RenderPayloads) {
        WithPayload(Buffers.Render, Records[id], payload, [&](auto &pool, const ArenaRange &range) {
            auto grown = range;
            if (GrowRange(pool, grown, room(range.Values.Count, range.Capacity))) WithPayload(Buffers.Render, WriteRecord(id), payload, [&](auto &, ArenaRange &to) { to = grown; });
        });
    }
    PublishOffsets(Records[id]);
}

uint32_t MeshStore::AppendPayload(Record &record, RenderPayload payload, uint32_t count) {
    return WithPayload(Buffers.Render, WriteRecord(record.StoreId), payload, [&](auto &pool, ArenaRange &range) {
        const auto used = range.Values.Count;
        if (uint64_t(used) + count >= InvalidOffset) throw std::length_error("Payload range exceeds its pool's address space.");
        if (GrowRange(pool, range, used + count)) PublishOffsets(record);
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
    WithPayload(Buffers.Render, WriteRecord(record.StoreId), payload, [&](auto &, ArenaRange &range) {
        if (runs.empty() || runs.back().Offset + runs.back().Count != range.Values.Count) return;
        range.Values.Count = runs.back().Offset;
        runs.pop_back();
    });
    return runs;
}

MeshStore::PayloadRuns MeshStore::ReleaseMeshletStorage(Record &owner, std::span<const uint32_t> handles) {
    auto &render = Buffers.Render;
    PayloadRuns runs;
    const auto words = render.Meshlets.Buffer.GetSpan<uint32_t>().subspan(uint64_t(render.Meshlets.Base(owner.MeshletData)) * (sizeof(MeshletRecord) / sizeof(uint32_t)));
    for (const auto handle : handles) {
        const auto value = words.subspan(uint64_t(handle) * (sizeof(MeshletRecord) / sizeof(uint32_t)));
        for (const auto &field : MeshletFields) {
            if (field.Payload && value[field.Offset / 4u] != InvalidOffset) runs[uint32_t(*field.Payload)].push_back({value[field.Offset / 4u], value[field.RunCount / 4u]});
        }
    }
    for (const auto payload : RenderPayloads) runs[uint32_t(payload)] = ReleasePayloadRuns(owner, payload, std::move(runs[uint32_t(payload)]));
    EraseRenderElements(owner.StoreId, Domain::Meshlet, handles);
    return runs;
}

void MeshStore::ReleaseRender(std::span<const uint32_t> ids) {
    const profile::CpuScope scope{"ReleaseRenderStorage"};
    auto &render = Buffers.Render;
    std::array<std::vector<Range>, RenderDomains.size()> elements;
    std::array<std::vector<Range>, RenderPayloads.size()> payloads;
    std::array<std::vector<Range>, 3> owners;
    std::vector<Range> routes, nodes;
    for (const auto id : ids) {
        auto &record = WriteRecord(id);
        for (uint32_t i = 0u; i < RenderDomains.size(); ++i) AppendRange(elements[i], AllocationOf(DomainRange(record, RenderDomains[i]).Blocks));
        for (const auto payload : RenderPayloads) WithPayload(render, record, payload, [&](const auto &, const ArenaRange &range) { AppendRange(payloads[uint32_t(payload)], AllocationOf(range)); });
        for (uint32_t i = 0u; i < owners.size(); ++i) AppendRange(owners[i], record.ElementMeshlets[i]);
        AppendRange(routes, record.PrimitiveRoutes);
        AppendRange(nodes, record.LodNodes);
        ResetRender(record);
    }
    for (uint32_t i = 0u; i < RenderDomains.size(); ++i) WithDomain(Buffers, RenderDomains[i], [&](auto &arena) { arena.Live.Release(std::move(elements[i])); });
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
    m.FreeIds.clear();
    m.Released.clear();
    m.Restructured.clear();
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
