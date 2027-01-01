#pragma once

#include "gpu/MeshletPayloads.h"
#include "gpu/MeshletRecord.h"
#include "gpu/SurfacePatch.h"
#include "mesh/Subdivision.h"
#include "metal/BufferArena.h"
#include "project/store/Hash.h"

#include <span>
#include <unordered_map>
#include <vector>

struct Mesh;
struct Vertex;

// Stencils and fixed inspection both pack live face corners in this order.
inline void ForEachSurfaceCorner(const auto &mesh, auto visit) {
    const auto &conn = mesh.GetConnectivity();
    for (auto f : mesh.faces()) {
        const auto [first, end] = conn.FaceRange(*f);
        for (auto h = first; h < end; ++h) visit(h);
    }
}

struct SurfaceRoot {
    uint32_t Face, First;
    bool Subface{}, Sharp{};
};
// The channel key contains the incidence of equal values, never the values themselves.
struct SurfaceChannel {
    enum class Rule { Smooth,
                      CornerVertex,
                      LinearVertex,
                      LinearCorner,
                      FaceVarying };
    Rule Interpolation{};
    std::vector<uint32_t> Indices;
    std::vector<uint32_t> Handles;
    bool Split{};
    bool operator==(const SurfaceChannel &) const = default;
};
SurfaceChannel SurfaceChannelOf(const Mesh &, const SubdivisionRules &, uint32_t attribute);

// Rows index handles within the cage, independent of its current arena address.
struct SurfaceTable {
    std::vector<SurfacePatch> Patches;
    std::vector<SurfaceSector> Sectors;
    std::vector<uint32_t> Inputs;
    std::vector<uvec4> LinearRoots;
    std::vector<uint32_t> Rows{0};
    std::vector<SurfaceWeight> Weights;
    std::vector<uint32_t> Stages;
};
struct SurfaceBasis {
    uint32_t FirstRow{}, Count{};
    Range Inputs{};
    uint32_t LinearRoots{InvalidOffset};
    SurfaceSlice Patches{};
    uint32_t Support{};
    uint32_t Table{InvalidSlot};
    // Each stage after the first reads controls produced by earlier stages.
    std::span<const uint32_t> Stages;
    Range Fans{};
    uint32_t Sectors{}, Runs{};
    bool Direct() const { return Stages.empty() && Inputs.Offset == InvalidOffset; }
};
struct SurfaceCorner {
    uint32_t Patch, Index;
};
struct SurfacePlan : SurfaceTable {
    std::vector<SurfaceFan> Fans;
    std::vector<SurfaceCorner> Corners;
    std::vector<SurfaceRoot> Roots;
    std::vector<SurfaceDomain> Domains;
    std::vector<SurfaceChart> Charts;
    std::vector<SurfaceInterval> Intervals;
    uint32_t CornerCount{}, FixedPatches{}, FixedEdges{};
    std::vector<uint32_t> Support, Wires, Isolated;
    std::vector<Range> Rings;
    // An empty patch or stencil table uses the position table.
    std::vector<SurfaceTable> Channels;
};
store::Hash128 SurfaceTopology(const Mesh &, const SubdivisionRules &, std::span<const SurfaceChannel>);
bool AdaptiveGeometry(const Mesh &);
bool CanCompileSurface(const Mesh &, BoundaryInterpolation);
struct SurfaceStorage;
SurfacePlan CompileSurface(const Mesh &, const SubdivisionRules &, std::span<const SurfaceChannel> channels = {}, uint32_t max_patches = InvalidOffset / 4, uint64_t allowance = UINT64_MAX);

// Only the loose part of a mixed mesh uses the polygon operator's wire subdivision rules.
// Its positions and payloads follow the triangle runs, so ray indices and material samples stay dense.
struct SurfaceLoose {
    std::vector<vec3> Positions;
    std::vector<SurfaceLooseShading> Shading;
    std::vector<uint32_t> Handles, Vertices;
    std::vector<std::pair<uint32_t, MeshletRecord>> Clusters;
    uint32_t Append(const Mesh &, uint32_t levels, uint32_t first_meshlet, const SurfaceStorage *, uint32_t routes, std::span<const vec3> posed = {}, std::span<const uint32_t> vertex_sites = {}, std::span<const vec3> offsets = {});
};

namespace mtl {
struct ComputeChain;
}
struct MeshPipelines;

struct SurfaceArena;
template<class T>
struct SurfaceArray : SurfaceSlice {
    uint32_t Count;
    const T *Data;
    const T &operator[](uint32_t i) const { return Data[SurfaceIndex(*this, i)]; }
    size_t size() const { return Count; }
};

// All patch and stencil indices are relative to this topology. CPU and Metal
// consume the same packed ranges, regardless of the number of poses or views.
struct SurfaceStorage {
    SurfaceStorage(std::shared_ptr<SurfaceArena>, const SurfacePlan &);
    SurfaceStorage(std::shared_ptr<const SurfaceStorage>, std::span<const uint32_t> depths, uint32_t max_patches = InvalidOffset / 4);
    SurfaceStorage(const SurfaceStorage &) = delete;
    ~SurfaceStorage();
    std::shared_ptr<SurfaceArena> Arena;
    std::shared_ptr<const SurfaceStorage> Base;
    std::span<const SurfaceFan> Fans;
    std::span<const SurfaceCorner> Sectors;
    std::span<const SurfaceFanRun> Runs;
    Range Allocation;
    const mtl::Buffer &Data;
    Range Rings, Support;
    SurfaceArray<SurfacePatch> Patches;
    SurfaceArray<SurfaceChart> Charts;
    SurfaceArray<SurfaceInterval> Intervals;
    uint32_t FixedPatches{}, FixedEdges{};
    uint32_t Corners, BalancePasses;
    std::span<const SurfaceRoot> Roots;
    std::span<const uint32_t> Wires, Isolated;
    SurfaceArray<SurfaceDomain> Domains;
    SurfaceBasis Position;
    std::vector<SurfaceBasis> Fields;
    void GridValues(const Mesh &, uint32_t levels, const SubdivisionRules &, uint32_t source, std::span<const SurfaceGrid>, uint32_t first_site, std::span<uint32_t> values) const;
    std::vector<uint32_t> OffsetOwners(std::span<const uint8_t> forced) const;
};

// Keep the bindless slot count independent of the number of topologies.
struct SurfaceArena : BufferArena<uint32_t> {
    using BufferArena::BufferArena;
    uint64_t Allowance{UINT64_MAX};
    uint64_t Remaining() const { return Allowance - std::min<uint64_t>(Allowance, Buffer.Contents().size()); }
    std::unordered_map<store::Hash128, std::weak_ptr<const SurfaceStorage>, store::Hash128Hasher> Tables;
    std::shared_ptr<const SurfaceStorage> Get(store::Hash128 key, uint32_t limit, auto compile) {
        auto &cached = Tables[key];
        auto table = cached.lock();
        if (!table) cached = table = compile();
        if (table->Patches.Count > limit) throw std::length_error("Subdivision patch limit exceeded");
        return table;
    }
};

// Measure all participating channels against one shared fan partition.
struct SurfaceMeasure {
    const SurfaceStorage &Base;
    const SurfaceBasis &Basis;
    uint32_t First;
    NamedAttributeRef Source;
    uint32_t Components;
    float Tolerance;
};
struct SurfaceMeasurements {
    mtl::Buffer Demand;
    std::vector<SurfaceMeasure> Sources;
    uint32_t Count{};
    void Measure(const MeshPipelines &, uint64_t available);
};

struct SurfacePartition {
    std::shared_ptr<const SurfaceStorage> Table;
    Range Patches{}, Intervals{}, Blocks{};
    uint32_t FirstEnvelope{}, FirstNode{};
    SlotOffset FacePrimitives{}, Routes{};
    Range Sites{}, Tiles{}, Vertices{}, Corners{}, Triangles{}, Meshlets{};
    bool SharedBounds{}, Borrow{}, Spaced{};
    void Reset() { *this = {}; }
    NamedAttributeRef Controls{};
};
struct SurfaceProjection {
    Range Clips{};
    vec2 HalfExtent{};
    float Tolerance{};
    float Near{}, SecondaryScale{};
    bool Refresh{};
};
uint64_t SurfaceShare(std::span<uint64_t> costs, uint64_t capacity);

// View-owned buffers. Reuse object-space bounds across camera moves and emit all changed geometry together.
// Both exact polygon reads and adaptive cuts publish the same meshlet streams.
struct SurfaceBuffers {
    explicit SurfaceBuffers(mtl::BufferContext &);
    // A view requesting exact polygons takes the existing operator's triangles and evaluated corner normals.
    void WriteLoose(const SurfaceLoose &);
    void AppendFixed(SurfacePartition &, const Mesh &, uint32_t draw_id, bool rays);
    void Refit(mtl::ComputeChain &, const MeshPipelines &, std::span<SurfacePartition *const> owners, std::span<const Range> changes = {}, bool rebuild = false);

    mtl::Buffer Positions, Normals, Corners, Triangles, Meshlets, LocalTriangles, Nodes;
    mtl::Buffer CornerFaces, RayIndices, Streams, Values, LooseShading;

    void Begin();
    void Append(SurfacePartition &, const std::shared_ptr<const SurfaceStorage> &, const SurfacePartition *pose = nullptr, bool share_bounds = true, bool borrow = false);
    SurfaceCutJob Job(const SurfacePartition &, SurfaceProjection = {}, uint32_t bias = 0) const;
    static void Schedule(mtl::ComputeChain &, const MeshPipelines &, std::span<SurfaceCutJob>);
    struct Summary {
        SurfaceSize Size{};
        uint32_t Dirty{}, Reduced{InvalidOffset};
    };
    Summary Measure(const SurfacePartition &, uint32_t budget) const;
    uint64_t OutputBytes(const SurfaceSize &, bool rays, bool reserve = false);
    void Reserve(const SurfaceSize &size, bool rays) { OutputBytes(size, rays, true); }
    uint64_t InputBytes() const;
    // A null change list starts a fresh layout. Otherwise append affected meshlet ranges.
    void Pack(SurfacePartition &, SurfaceSize &cursor, const SurfaceSize &size, std::vector<Range> *changes = nullptr, bool dense = true, bool spacing = true);
    mtl::Buffer Edges, Placements, Blocks, Requests, Clips, Dirty;
    void UpdateControls(mtl::ComputeChain &, const MeshPipelines &, const SurfaceBasis &, NamedAttributeRef source, NamedAttributeRef destination, bool sparse = false, SlotOffset demand = {}, float tolerance = 0);
    void SampleMotion(mtl::ComputeChain &, const MeshPipelines &, const SurfaceBuffers &layout, const SurfacePartition &sharp, const SurfacePartition &pose, uint32_t vertex_shift, NamedAttributeRef controls = {}, SlotOffset lattice = {});
    void Resample(mtl::ComputeChain &, const MeshPipelines &, std::span<SurfacePartition *const>, bool recut, bool sparse = false);
    void SampleSites(mtl::ComputeChain &, const MeshPipelines &, const SurfacePartition &);
    struct Field {
        const SurfaceBasis &Basis;
        const SurfacePartition &Draw;
        NamedAttributeRef Source;
        uint32_t &Control;
        uint32_t Components, FirstValue;
        float Tolerance;
        bool Normal{};
        SurfaceHeight *Height{};
        SlotOffset Demand{};
        bool Reuse{};
    };
    // One site per incident quad corner. Circular links join the sides at a shared point.
    Range AppendLattice(SurfacePartition &, uint32_t levels, std::span<const uint32_t> owners = {}, std::span<const uint8_t> reserve = {}, std::span<const uint32_t> corners = {}, std::span<uint32_t> vertex_sites = {});
    static void EachHeightLevel(uvec2 size, auto visit) {
        do {
            const uvec2 next{(size.x - 1) / HeightTileSize + 1, (size.y - 1) / HeightTileSize + 1};
            visit(size, uint64_t(next.x) * next.y);
            size = next;
        } while (size != uvec2{1u});
    }
    void BuildHeightTiles(mtl::ComputeChain &, const MeshPipelines &, uint32_t index, uvec2 extent, bool reuse);
    bool CheckOffsets(mtl::ComputeChain &, const MeshPipelines &, const SurfacePartition &);
    enum class FieldPass { Controls,
                           Sites,
                           Corners };
    void Fields(mtl::ComputeChain &, const MeshPipelines &, FieldPass, std::span<const Field>, bool refresh = false);
    void UpdateBounds(mtl::ComputeChain &, const MeshPipelines &, const SurfacePartition &);
    mtl::Buffer Points;
    mtl::Buffer FieldControls, FieldDepths, FieldDirty;
    mtl::Buffer Tiles, Envelopes;
    mtl::Buffer Sites, Links, Grids, Offsets, Diagonals, FiniteValues, Heights, HeightTiles;

private:
    SurfaceEmit Bindings(const SurfacePartition &) const;
};
