#include "GeometryFixture.h"
#include "TopologyCases.h"
#include "gpu/MeshletLimit.h"
#include "gpu/WideTree.h"
#include "mesh/MeshPipelines.h"
#include "mesh/Primitives.h"
#include "metal/Dispatch.h"
#include "numeric/MatrixMath.h"
#include "render/AdaptiveSurface.h"
#include "usd/Scene.h"
#include <set>

#include <opensubdiv/far/primvarRefiner.h>
#include <opensubdiv/far/topologyDescriptor.h>

#include <numeric>

using boost::ut::expect;
using numeric::dvec3;
using namespace OpenSubdiv;

namespace {
// Positions and corner values match the reference within these fractions of the base mesh's extents.
constexpr double PositionTolerance = 1e-4, ValueTolerance = 1e-4;

struct TestSurface : SurfaceBuffers {
    const MeshPipelines &Pipelines;
    mtl::ComputeChain Chain;
    SurfacePartition Cut;

    TestSurface(GeometryFixture &f, const SurfacePlan &plan, const Mesh &mesh, uint32_t depth = 0)
        : SurfaceBuffers(f.Buffers), Pipelines(GetMeshPipelines(f.Scene)), Chain(f.Buffers) {
        Begin();
        // Exercise the alignment and address shifts of a non-first table.
        auto arena = std::make_shared<SurfaceArena>(f.Buffers);
        const auto prefix = arena->Allocate(1);
        auto base = std::make_shared<SurfaceStorage>(arena, plan);
        std::vector<uint32_t> steps;
        for (auto fan : plan.Fans) steps.push_back(std::max(depth, fan.Depth) - fan.Depth);
        Append(Cut, depth && !steps.empty() ? std::make_shared<SurfaceStorage>(base, steps) : base);
        arena->Release(prefix);
        const auto &store = mesh.GetStore();
        UpdateControls(Chain, Pipelines, Cut.Table->Position, {store.Arenas().Vertices.Buffer.Slot, store.GetElementBases(mesh.GetStoreId()).Vertices}, Cut.Controls);
        UpdateBounds(Chain, Pipelines, Cut);
        Chain.Submit();
    }
    auto Request(SurfaceProjection projection = {}) {
        std::array jobs{Job(Cut, projection)};
        Schedule(Chain, Pipelines, jobs);
        Chain.Submit();
        return Requests.GetSpan<uint32_t>();
    }
    void Sample(bool recut, std::span<const Range> changes = {}, bool rebuild = false) {
        if (!recut) {
            UpdateBounds(Chain, Pipelines, Cut);
            Chain.RecordLanes();
        }
        const std::array draws{&Cut};
        Resample(Chain, Pipelines, draws, recut, !changes.empty());
        Refit(Chain, Pipelines, draws, changes, rebuild);
        Chain.Submit();
    }
    auto Snapshot() const {
        std::vector<std::byte> bytes;
        for (auto *data : {&Tiles, &Positions, &Normals, &Corners, &CornerFaces, &Triangles, &LocalTriangles, &RayIndices, &Meshlets, &Nodes})
            bytes.append_range(data->Contents().first(data->UsedSize));
        return bytes;
    }
    enum Mode { Full, Rays, Recut };
    SurfaceSize Emit(std::span<const uint32_t> depths, Mode mode = Full, const Mesh *mixed = nullptr, uint32_t levels = 0) {
        if (!depths.empty()) {
            Requests.Update(BytesOf(depths));
            Request();
        }
        const auto size = Measure(Cut, 1u << 24).Size;
        if (!size.Tiles) throw std::logic_error("Empty surface cut");
        expect(!Measure(Cut, size.Triangles - 1).Size.Tiles && Measure(Cut, size.Triangles).Size.Tiles == size.Tiles);
        SurfaceSize cursor{};
        std::vector<Range> changes;
        Pack(Cut, cursor, size, mode == Recut ? &changes : nullptr);
        SurfaceLoose loose;
        if (mixed) {
            cursor.Meshlets += loose.Append(*mixed, levels, cursor.Meshlets, Cut.Table.get(), mixed->GetStoreId());
            Cut.Meshlets.Count = cursor.Meshlets;
        }
        const bool rebuild = mode != Recut || cursor.Meshlets != Meshlets.Count<MeshletRecord>();
        Reserve(cursor, mode != Full);
        WriteLoose(loose);
        Sample(true, changes, rebuild);
        // Incremental layouts leave room between blocks. Check only the live corners.
        expect(std::ranges::all_of(Meshlets.GetSpan<MeshletRecord>(), [&](const auto &m) {
            return m.VertexCount && std::ranges::max(Corners.GetSpan<uint32_t>({m.VertexOffset, m.VertexCount})) < Positions.Count<vec3>();
        }));
        return cursor;
    }
};

struct OracleMesh {
    std::string Name;
    MeshSource Source;
    std::function<float(uint32_t)> EdgeCrease{}, VertexCrease{};
    std::vector<uint32_t> Holes{};
};

MeshData Grid(uint32_t n) {
    MeshData data;
    for (uint32_t y = 0u; y <= n; ++y)
        for (uint32_t x = 0u; x <= n; ++x) data.Positions.push_back({float(x), float(y), 0.f});
    for (uint32_t y = 0u; y < n; ++y)
        for (uint32_t x = 0u; x < n; ++x) {
            const auto v = y * (n + 1u) + x;
            data.AddFace(std::array{v, v + 1u, v + n + 2u, v + n + 1u});
        }
    return data;
}
MeshSource WithCornerValues(MeshData data, auto &&offset) {
    std::vector<vec2> uvs;
    for (uint32_t face = 0u; face < data.FaceCount(); ++face) {
        vec3 center{0.f};
        for (const auto v : data.Face(face)) center += data.Positions[v];
        center /= float(data.FaceSize(face));
        for (const auto v : data.Face(face)) {
            const auto p = data.Positions[v];
            uvs.push_back(vec2{.25f * p.x, .25f * p.y} + offset(center, p));
        }
    }
    return {.Data = std::move(data), .Attrs = {.Custom = {TexcoordAttribute("st", uvs)}}};
}
// Split corner values along a single path from the center to the boundary to create a dart.
MeshSource DartGrid() {
    return WithCornerValues(Grid(4u), [](vec3 center, vec3 p) { return center.x > 2.f && center.y > 2.f ? vec2{0.f, .5f * (p.y - 2.f)} : vec2{0.f}; });
}

// Attach a third face to one interior edge of a 2 × 2 grid.
MeshData FinGrid() {
    auto data = Grid(2u);
    data.Positions.push_back({1.f, 0.f, 1.f});
    data.Positions.push_back({1.f, 1.f, 1.f});
    data.AddFace(std::array{1u, 4u, 10u, 9u});
    return data;
}
// Reverse the first face to give both incident faces the same winding along each shared interior edge.
MeshData FlippedGrid() {
    auto data = Grid(2u);
    std::ranges::reverse(std::span{data.FaceCorners}.first(data.FaceSize(0u)));
    return data;
}

std::vector<OracleMesh> OracleMeshes() {
    auto patchwork = test::Patchwork();
    const auto island = [](vec3 center, vec3) { return center.x > 2.f && center.y > 2.f ? vec2{1.f, 0.f} : vec2{0.f}; };
    const auto edge_pattern = [](uint32_t e) { return std::array{0.f, .5f, 1.5f, 0.f, 2.7f, 10.f, 0.f, 1.f}[e % 8u]; };
    const auto vertex_pattern = [](uint32_t v) { return std::array{0.f, 1.3f, 0.f, 10.f, .6f, 0.f, 0.f, 2.2f}[v % 8u]; };
    std::vector<OracleMesh> meshes;
    meshes.push_back({"Patchwork", WithCornerValues(std::move(patchwork), island)});
    meshes.push_back({"Dart grid", DartGrid()});
    // Adjacent faces have numerically identical UVs at the join but different authored indices.
    auto split = WithCornerValues(Grid(2u), [](vec3, vec3 p) { return vec2{.1f * p.x * p.x, 0.f}; });
    auto indices = split.Data.FaceCorners;
    for (size_t h = 0; h < indices.size(); ++h)
        if (h / 4 % 2) indices[h] += 9;
    split.Attrs.Custom.emplace_back(AttributeNameOf(CornerIndexName("st")), AttributeType::Int, std::move(indices), AttributeDomain::Corner, SurfaceInterpolation::FaceVarying);
    meshes.push_back({"Indexed seam", std::move(split)});
    meshes.push_back({"UVSphere", primitive::CreateMesh(primitive::UVSphere{.Slices = 6u, .Stacks = 4u}, true)});
    meshes.push_back({"IcoSphere", primitive::CreateMesh(primitive::IcoSphere{.Subdivisions = 1u}, true)});
    meshes.push_back({"Torus", primitive::CreateMesh(primitive::Torus{.MajorSegments = 6u, .MinorSegments = 4u}, true)});
    meshes.push_back({"Circle", primitive::CreateMesh(primitive::Circle{.Segments = 5u}, true)});
    meshes.push_back({"Wide ring", primitive::CreateMesh(primitive::Circle{.Segments = 35u, .Fill = primitive::FillType::Fan}, true)});
    meshes.push_back({"Fan", primitive::CreateMesh(primitive::Circle{.Segments = 5u, .Fill = primitive::FillType::Fan}, true), edge_pattern, vertex_pattern});
    // Decay the isolated dart too. Far's stationary smooth mask at an infinite dart changes with the reference depth.
    meshes.push_back({"Creased cube", primitive::CreateMesh(primitive::Cube{}, true), [edge_pattern](uint32_t e) { return std::min(3.7f, edge_pattern(e)); }, vertex_pattern});
    meshes.push_back({"Creased edges", DartGrid(), edge_pattern});
    meshes.push_back({"Creased vertices", primitive::CreateMesh(primitive::Cylinder{.Slices = 5u}, true), {}, vertex_pattern});
    meshes.push_back({"Holes", DartGrid(), {}, {}, {0u, 5u, 10u}});
    meshes.push_back({"Creased holes", primitive::CreateMesh(primitive::Cube{}, true), edge_pattern, {}, {2u}});
    meshes.push_back({"Fin", WithCornerValues(FinGrid(), island)});
    meshes.push_back({"Flipped face", WithCornerValues(FlippedGrid(), island)});
    return meshes;
}

void SetSubdivisionTags(MeshStore &meshes, uint32_t id, const OracleMesh &base) {
    const Mesh mesh{meshes, id};
    const auto set = [&](std::string_view name, AttributeDomain domain, AttributeType type, uint32_t count, auto &&handle, auto &&value) {
        const auto attribute = meshes.AddAttribute(id, domain, type, name).value();
        for (uint32_t i = 0u; i < count; ++i) {
            const auto v = value(i);
            meshes.SetAttribute<std::remove_const_t<decltype(v)>>(attribute, handle(i), std::span{&v, 1u});
        }
    };
    if (base.Name == "Dart grid") set(HoleName, AttributeDomain::Face, AttributeType::Int, mesh.FaceCount(), [&](uint32_t i) { return *mesh.FaceAt(i); }, [](uint32_t) { return 7; });
    if (base.EdgeCrease) set(EdgeCreaseName, AttributeDomain::Edge, AttributeType::Float, mesh.EdgeCount(), [&](uint32_t i) { return *mesh.EdgeAt(i); }, base.EdgeCrease);
    if (base.VertexCrease) set(VertexCreaseName, AttributeDomain::Vertex, AttributeType::Float, mesh.VertexCount(), [&](uint32_t i) { return *mesh.VertexAt(i); }, base.VertexCrease);
    if (!base.Holes.empty()) set(HoleName, AttributeDomain::Face, AttributeType::Bool, mesh.FaceCount(), [&](uint32_t i) { return *mesh.FaceAt(i); }, [&](uint32_t i) { return std::ranges::contains(base.Holes, i); });
}

struct OracleMode {
    SubdivisionRules Rules;
    std::string Name() const {
        constexpr std::array Boundaries{"none", "edgeOnly", "edgeAndCorner"};
        constexpr std::array FaceVaryings{"none", "cornersOnly", "cornersPlus1", "cornersPlus2", "boundaries", "all"};
        if (Rules.Scheme == SubdivisionScheme::Bilinear) return "bilinear";
        return std::format("{} {} {} {}", Rules.Scheme == SubdivisionScheme::Loop ? "loop" : "catmullClark", Boundaries[uint32_t(Rules.Boundary)], FaceVaryings[uint32_t(Rules.FaceVarying)], Rules.Triangles == TriangleSubdivision::Smooth ? "smooth" : "catmullClark");
    }
};
std::vector<OracleMode> OracleModes() {
    std::vector<OracleMode> modes{{{.Scheme = SubdivisionScheme::Bilinear}}};
    for (const auto boundary : {BoundaryInterpolation::None, BoundaryInterpolation::EdgeOnly, BoundaryInterpolation::EdgeAndCorner})
        for (uint32_t fvar = 0u; fvar <= uint32_t(FaceVaryingInterpolation::All); ++fvar)
            for (const auto triangles : {TriangleSubdivision::CatmullClark, TriangleSubdivision::Smooth}) {
                modes.push_back({{SubdivisionScheme::CatmullClark, boundary, FaceVaryingInterpolation(fvar), triangles}});
                if (triangles == TriangleSubdivision::CatmullClark) modes.push_back({{SubdivisionScheme::Loop, boundary, FaceVaryingInterpolation(fvar)}});
            }
    return modes;
}

using Uv = std::array<double, 2>;
struct Refined {
    std::vector<dvec3> Positions, Normals;
    std::vector<std::vector<uint32_t>> Faces;
    std::vector<std::vector<Uv>> Values;
};
struct Point {
    dvec3 P{};
    void Clear() { P = dvec3{}; }
    void AddWithWeight(const Point &other, double weight) { P += weight * other.P; }
};
struct Value {
    Uv V{};
    void Clear() { V = Uv{}; }
    void AddWithWeight(const Value &other, double weight) {
        V[0] += weight * other.V[0];
        V[1] += weight * other.V[1];
    }
};

// OpenSubdiv refines faces only, so use InvalidOffset for isolated and wire-only vertices.
std::vector<uint32_t> FaceVertexIndices(const Mesh &mesh) {
    std::vector<uint32_t> index(mesh.VertexCount(), InvalidOffset);
    for (const auto face : mesh.faces())
        for (const auto v : test::FaceVertices(mesh, face)) index[mesh.VertexOrdinal(v)] = 0u;
    for (uint32_t next = 0u; auto &i : index)
        if (i != InvalidOffset) i = next++;
    return index;
}

// Refine without hole faces and match Blender by treating vertices shared by wire edges and faces as infinitely sharp.
std::vector<Refined> Reference(const MeshStore &meshes, uint32_t id, const SubdivisionRules &rules, uint32_t levels, bool limit) {
    const Mesh mesh{meshes, id};
    const auto index = FaceVertexIndices(mesh);
    std::vector<int> sizes;
    std::vector<Far::Index> loops, value_indices;
    std::vector<Value> values;
    const auto indices = meshes.FindAttribute(id, CornerIndexName("st"));
    const auto uvs = test::Texcoords(meshes, id);
    std::map<std::tuple<uint32_t, int32_t, float, float>, Far::Index> value_of;
    for (const auto face : mesh.faces()) {
        sizes.push_back(int(test::Valence(mesh, face)));
        for (const auto h : test::FaceHalfedges(mesh, face)) {
            const auto v = index[mesh.VertexOrdinal(test::ToVertex(mesh, h))];
            loops.push_back(Far::Index(v));
            const auto uv = uvs[*h];
            const auto [it, inserted] = value_of.try_emplace({v, indices == InvalidOffset ? 0 : meshes.AttributeView<int32_t>(indices)[*h], uv.x, uv.y}, Far::Index(values.size()));
            if (inserted) values.push_back({Uv{uv.x, uv.y}});
            value_indices.push_back(it->second);
        }
    }
    std::vector<Far::Index> crease_pairs, corners, holes;
    std::vector<float> crease_weights, corner_weights;
    const auto wire = [&](Mesh::EH e) { return !test::Face(mesh, test::Halfedge(mesh, e)); };
    if (const auto attribute = FindSubdivisionAttribute(meshes, id, EdgeCreaseName); attribute != InvalidOffset) {
        const auto sharpness = meshes.AttributeView<float>(attribute);
        for (const auto e : mesh.edges()) {
            if (sharpness[*e] <= 0.f || wire(e)) continue;
            const auto [from, to] = test::EdgeVertices(mesh, e);
            crease_pairs.insert(crease_pairs.end(), {Far::Index(index[mesh.VertexOrdinal(from)]), Far::Index(index[mesh.VertexOrdinal(to)])});
            crease_weights.push_back(sharpness[*e]);
        }
    }
    std::vector<float> vertex_sharpness(mesh.VertexCount(), 0.f);
    if (const auto attribute = FindSubdivisionAttribute(meshes, id, VertexCreaseName); attribute != InvalidOffset) {
        const auto sharpness = meshes.AttributeView<float>(attribute);
        for (const auto v : mesh.vertices()) vertex_sharpness[mesh.VertexOrdinal(v)] = sharpness[*v];
    }
    for (const auto e : mesh.edges())
        if (wire(e))
            for (const auto v : test::EdgeVertices(mesh, e)) vertex_sharpness[mesh.VertexOrdinal(v)] = 10.f;
    for (uint32_t v = 0u; v < mesh.VertexCount(); ++v) {
        if (vertex_sharpness[v] <= 0.f || index[v] == InvalidOffset) continue;
        corners.push_back(Far::Index(index[v]));
        corner_weights.push_back(vertex_sharpness[v]);
    }
    if (const auto attribute = FindSubdivisionAttribute(meshes, id, HoleName); attribute != InvalidOffset) {
        const auto hole = meshes.AttributeView<bool>(attribute);
        for (const auto face : mesh.faces())
            if (hole[*face]) holes.push_back(Far::Index(mesh.FaceOrdinal(face)));
    }
    Far::TopologyDescriptor::FVarChannel channel;
    channel.numValues = int(values.size());
    channel.valueIndices = value_indices.data();
    Far::TopologyDescriptor descriptor;
    descriptor.numVertices = int(std::ranges::count_if(index, [](uint32_t i) { return i != InvalidOffset; }));
    descriptor.numFaces = int(sizes.size());
    descriptor.numVertsPerFace = sizes.data();
    descriptor.vertIndicesPerFace = loops.data();
    descriptor.numCreases = int(crease_weights.size());
    descriptor.creaseVertexIndexPairs = crease_pairs.data();
    descriptor.creaseWeights = crease_weights.data();
    descriptor.numCorners = int(corner_weights.size());
    descriptor.cornerVertexIndices = corners.data();
    descriptor.cornerWeights = corner_weights.data();
    descriptor.numHoles = int(holes.size());
    descriptor.holeIndices = holes.data();
    descriptor.numFVarChannels = 1;
    descriptor.fvarChannels = &channel;
    Sdc::Options options;
    options.SetVtxBoundaryInterpolation(std::array{Sdc::Options::VTX_BOUNDARY_NONE, Sdc::Options::VTX_BOUNDARY_EDGE_ONLY, Sdc::Options::VTX_BOUNDARY_EDGE_AND_CORNER}[uint32_t(rules.Boundary)]);
    options.SetFVarLinearInterpolation(std::array{Sdc::Options::FVAR_LINEAR_NONE, Sdc::Options::FVAR_LINEAR_CORNERS_ONLY, Sdc::Options::FVAR_LINEAR_CORNERS_PLUS1, Sdc::Options::FVAR_LINEAR_CORNERS_PLUS2, Sdc::Options::FVAR_LINEAR_BOUNDARIES, Sdc::Options::FVAR_LINEAR_ALL}[uint32_t(rules.FaceVarying)]);
    options.SetTriangleSubdivision(rules.Triangles == TriangleSubdivision::Smooth ? Sdc::Options::TRI_SUB_SMOOTH : Sdc::Options::TRI_SUB_CATMARK);
    const auto scheme = rules.Scheme == SubdivisionScheme::Loop ? Sdc::SCHEME_LOOP : rules.Scheme == SubdivisionScheme::Bilinear ? Sdc::SCHEME_BILINEAR :
                                                                                                                                   Sdc::SCHEME_CATMARK;
    const std::unique_ptr<Far::TopologyRefiner> refiner{Far::TopologyRefinerFactory<Far::TopologyDescriptor>::Create(descriptor, {scheme, options})};
    // Far's stationary limit assumes the remaining finite sharpness has decayed.
    uint32_t depth = levels;
    if (limit)
        for (const auto &weights : {crease_weights, corner_weights})
            for (float w : weights)
                if (w < 10.f) depth = std::max(depth, uint32_t(std::ceil(w)));
    Far::TopologyRefiner::UniformOptions refine{int(depth)};
    refine.fullTopologyInLastLevel = true;
    refiner->RefineUniform(refine);
    std::vector<Point> points(refiner->GetNumVerticesTotal());
    for (const auto v : mesh.vertices())
        if (const auto i = index[mesh.VertexOrdinal(v)]; i != InvalidOffset) points[i].P = dvec3{test::Position(mesh, v)};
    values.resize(refiner->GetNumFVarValuesTotal(0));
    const Far::PrimvarRefinerReal<double> primvars{*refiner};
    std::vector<Refined> result;
    Point *point = points.data();
    Value *value = values.data();
    for (uint32_t level = 1u; level <= levels; ++level) {
        const auto end = level == levels ? depth : level;
        for (auto l = level - 1; l < end; ++l) {
            auto *p = point + refiner->GetLevel(l).GetNumVertices();
            auto *u = value + refiner->GetLevel(l).GetNumFVarValues(0);
            primvars.Interpolate(l + 1, point, p);
            primvars.InterpolateFaceVarying(l + 1, value, u, 0);
            point = p;
            value = u;
        }
        const auto &topology = refiner->GetLevel(int(level));
        std::vector<Point> positions, du, dv;
        std::vector<Value> uv;
        if (level == levels && limit) {
            positions.resize(refiner->GetLevel(depth).GetNumVertices());
            uv.resize(refiner->GetLevel(depth).GetNumFVarValues(0));
            du.resize(positions.size());
            dv.resize(positions.size());
            primvars.Limit(point, positions, du, dv);
            primvars.LimitFaceVarying(value, uv);
            point = positions.data();
            value = uv.data();
        }
        Refined &refined = result.emplace_back();
        for (int v = 0; v < topology.GetNumVertices(); ++v) {
            int child = v;
            for (auto l = level; l < end; ++l) child = refiner->GetLevel(l).GetVertexChildVertex(child);
            refined.Positions.push_back(point[child].P);
            if (!du.empty()) refined.Normals.push_back(Normalize(Cross(du[child].P, dv[child].P)));
        }
        for (int face = 0; face < topology.GetNumFaces(); ++face) {
            if (topology.IsFaceHole(face)) continue;
            const auto face_vertices = topology.GetFaceVertices(face);
            auto &loop = refined.Faces.emplace_back();
            auto &corner_values = refined.Values.emplace_back();
            for (int i = 0; i < face_vertices.size(); ++i) {
                loop.push_back(uint32_t(face_vertices[i]));
                int f = face, corner = i;
                for (auto l = level; l < end; ++l) {
                    const auto &parent = refiner->GetLevel(l);
                    const auto v = parent.GetVertexChildVertex(parent.GetFaceVertices(f)[corner]);
                    f = parent.GetFaceChildFaces(f)[corner];
                    corner = refiner->GetLevel(l + 1).GetFaceVertices(f).FindIndex(v);
                }
                corner_values.push_back(value[refiner->GetLevel(end).GetFaceFVarValues(f, 0)[corner]].V);
            }
        }
    }
    return result;
}

constexpr std::string_view CornerUv{"uv"};

// Pair U from the uv corner attribute with V from texture coordinates to check both representations against the reference.
Refined Cooked(const MeshStore &meshes, uint32_t id, uint32_t holes = InvalidOffset) {
    const Mesh mesh{meshes, id};
    const auto &a = meshes.Arenas();
    const auto index = FaceVertexIndices(mesh);
    Refined refined;
    for (const auto v : mesh.vertices())
        if (index[mesh.VertexOrdinal(v)] != InvalidOffset) {
            refined.Positions.emplace_back(test::Position(mesh, v));
            refined.Normals.emplace_back(meshes.GetHandleValues(id, MeshStore::ElementDomain::Vertex, a.BaseVertexNormals)[*v]);
        }
    const auto uv = meshes.AttributeView<vec2>(meshes.FindAttribute(id, CornerUv)), st = test::Texcoords(meshes, id);
    for (const auto face : mesh.faces()) {
        if (holes != InvalidOffset && meshes.AttributeView<bool>(holes)[*face]) continue;
        auto &loop = refined.Faces.emplace_back();
        auto &values = refined.Values.emplace_back();
        for (const auto h : test::FaceHalfedges(mesh, face)) {
            loop.push_back(index[mesh.VertexOrdinal(test::ToVertex(mesh, h))]);
            values.push_back({uv[*h].x, st[*h].y});
        }
    }
    return refined;
}

// Face order and the first corner are arbitrary. Winding is significant.
auto CanonicalLoop(auto loop, std::vector<Uv> values = {}) {
    auto least = loop;
    size_t first = 0;
    for (size_t i = 1; i < loop.size(); ++i) {
        std::ranges::rotate(loop, loop.begin() + 1);
        if (loop < least) {
            least = loop;
            first = i;
        }
    }
    if (!values.empty()) std::ranges::rotate(values, values.begin() + first);
    return std::pair{std::move(least), std::move(values)};
}

// Match positions and corner values within tolerance and require identical ordered face loops.
void ExpectEqual(const Refined &cooked, const Refined &reference, double extent, double value_extent, std::string_view label) {
    expect(cooked.Positions.size() == reference.Positions.size()) << label << "has" << cooked.Positions.size() << "vertices, the reference" << reference.Positions.size();
    expect(cooked.Faces.size() == reference.Faces.size()) << label << "has" << cooked.Faces.size() << "faces, the reference" << reference.Faces.size();
    if (cooked.Positions.size() != reference.Positions.size() || cooked.Faces.size() != reference.Faces.size()) return;
    const double tolerance = PositionTolerance * extent;
    auto order = std::views::iota(0u, uint32_t(cooked.Positions.size())) | std::ranges::to<std::vector>();
    const auto x = [&](uint32_t v) { return cooked.Positions[v].x; };
    std::ranges::sort(order, {}, x);
    const auto nearby = [&](dvec3 p, double radius, auto visit) {
        for (auto it = std::ranges::lower_bound(order, p.x - radius, {}, x); it != order.end() && x(*it) <= p.x + radius; ++it) {
            const double distance = Length(cooked.Positions[*it] - p);
            if (distance <= radius) visit(*it, distance);
        }
    };
    std::vector<uint32_t> cooked_of(reference.Positions.size(), InvalidOffset);
    for (uint32_t r = 0u; r < reference.Positions.size(); ++r) {
        const auto p = reference.Positions[r];
        double best = tolerance;
        nearby(p, tolerance, [&](uint32_t v, double distance) {
            if (distance > best) return;
            best = distance;
            cooked_of[r] = v;
        });
        expect(cooked_of[r] != InvalidOffset) << label << "has no vertex at reference vertex" << r << p.x << p.y << p.z;
    }
    if (std::ranges::contains(cooked_of, InvalidOffset)) return;
    if (!reference.Normals.empty() && (label.starts_with("Torus") || label.starts_with("IcoSphere") || label.starts_with("Fan"))) {
        double worst = 0;
        for (auto [v, i] : std::views::enumerate(cooked_of)) worst = std::max(worst, Length(reference.Normals[v] - cooked.Normals[i]));
        expect(worst < 1e-4) << label << "normal difference" << worst;
    }
    // Merge points within one hundredth of the tolerance under the lowest output vertex index.
    const double coincident = .01 * tolerance;
    std::vector<uint32_t> point_of(cooked.Positions.size());
    for (uint32_t v = 0u; v < cooked.Positions.size(); ++v) {
        const auto p = cooked.Positions[v];
        point_of[v] = v;
        nearby(p, coincident, [&](uint32_t i, double) { point_of[v] = std::min(point_of[v], i); });
    }
    // Rotate each loop to its lexicographic minimum with corner values in the same order.
    using Loop = std::vector<uint32_t>;
    const auto canonical = [&](Loop loop, const std::vector<Uv> &values) {
        for (auto &v : loop) v = point_of[v];
        return CanonicalLoop(std::move(loop), values);
    };
    std::multimap<Loop, std::vector<Uv>> cooked_faces;
    for (uint32_t face = 0u; face < cooked.Faces.size(); ++face) cooked_faces.insert(canonical(cooked.Faces[face], cooked.Values[face]));
    const double value_tolerance = ValueTolerance * value_extent;
    for (uint32_t face = 0u; face < reference.Faces.size(); ++face) {
        Loop loop;
        for (const auto v : reference.Faces[face]) loop.push_back(cooked_of[v]);
        const auto [key, values] = canonical(loop, reference.Values[face]);
        const auto candidates = cooked_faces.equal_range(key);
        const auto matches = [&](const Uv &a, const Uv &b) {
            return std::abs(a[0] - b[0]) <= value_tolerance && std::abs(a[1] - b[1]) <= value_tolerance;
        };
        const auto found = std::find_if(candidates.first, candidates.second, [&](const auto &item) { return std::ranges::equal(item.second, values, matches); });
        if (expect(found != candidates.second) << label << "no matching face and UVs for reference face" << face) cooked_faces.erase(found);
    }
}

// Compare every level with OpenSubdiv including the final level after removing holes.
void ExpectRefinesAsReference(GeometryFixture &f, uint32_t id, const SubdivisionRules &rules, uint32_t levels, std::string_view label) {
    auto &meshes = f.Store();
    {
        const Mesh mesh{meshes, id};
        auto indices = FindCornerIndices(meshes, id, "st");
        if (label == "Dart grid") {
            indices = meshes.AddAttribute(id, AttributeDomain::Corner, AttributeType::Int, CornerIndexName("st")).value();
            for (const auto face : mesh.faces())
                for (const auto h : test::FaceHalfedges(mesh, face)) meshes.SetAttribute<int32_t>(indices, *h, std::array{int32_t(*face % 2)});
        }
        // Cooked reads one component from each channel. Both need the same authored seam indices.
        const auto uv = meshes.AddAttribute(id, AttributeDomain::Corner, AttributeType::Vec2, CornerUv).value();
        const auto copy = indices == InvalidOffset ? InvalidOffset : meshes.AddAttribute(id, AttributeDomain::Corner, AttributeType::Int, CornerIndexName(CornerUv)).value();
        const auto st = test::Texcoords(meshes, id);
        for (const auto face : mesh.faces()) {
            for (const auto h : test::FaceHalfedges(mesh, face)) {
                meshes.SetAttribute<vec2>(uv, *h, std::array{st[*h]});
                if (copy != InvalidOffset) meshes.SetAttribute<int32_t>(copy, *h, std::array{meshes.AttributeView<int32_t>(indices)[*h]});
            }
        }
    }
    const bool limit = rules.Scheme != SubdivisionScheme::Bilinear && (label == "IcoSphere" || label == "Torus" || label == "Dart grid" || label == "Creased cube" || label == "Fan");
    const auto reference = Reference(meshes, id, rules, levels, limit);
    const auto base_level = Cooked(meshes, id, FindSubdivisionAttribute(meshes, id, HoleName));
    const double extent = test::Extent(base_level.Positions);
    double value_extent = 0.0;
    for (const auto &values : base_level.Values)
        for (const auto [u, v] : values) value_extent = std::max({value_extent, std::abs(u), std::abs(v)});
    const auto plan = PlanSubdivision(meshes, id, levels, rules, limit);
    for (const auto &[level, task] : std::views::enumerate(plan.Levels)) {
        f.Run(task);
        if (limit && level + 1 == levels) continue;
        ExpectEqual(Cooked(f.Store(), id, plan.HoleAttribute), reference[std::min(uint32_t(level), levels - 1)], extent, value_extent, std::format("{} level {}", label, level + 1u));
    }
    if (plan.HoleAttribute != InvalidOffset) f.Run(HoleTask(f.Store(), id, plan.HoleAttribute));
    if (plan.AddsHoles) meshes.ReleaseAttribute(plan.HoleAttribute);
    const auto final_level = Cooked(f.Store(), id);
    expect(final_level.Faces.size() == reference.back().Faces.size() && Mesh{f.Store(), id}.FaceCount() == reference.back().Faces.size()) << label;
}
} // namespace

// Include stages with authored creases, corners, holes, rules or face-varying UVs.
constexpr std::array CorpusSubdivisionStages{
    "external/usd-museum/museum.usda",
    "external/usd-assets/full_assets/OpenChessSet/assets/Pawn/Pawn_geom.usd",
    "external/usd-assets/full_assets/OpenChessSet/assets/Bishop/Bishop_geom.usd",
    "external/usd-assets/docs/PrimvarInterpolation/primvar_interpolation.usda",
    "external/usd-assets/test_assets/RelationshipEncapsulationTests/SublayeredInternalReferenceTest/hardware.modeling.usda",
    "external/usd-assets/test_assets/schemaTests/usdGeom/meshes/subdiv_bilinear/subdiv_bilinear.usda",
    "tests/fixtures/usd/primvars.usda",
};

void RegisterSubdivisionOracleTests() {
    constexpr uint32_t Levels = 3u;
    const auto fixture = [shared = std::make_shared<std::optional<GeometryFixture>>()]() -> GeometryFixture & {
        return *shared ? **shared : shared->emplace();
    };
    boost::ut::test("adaptive deep limit isolation") = [fixture] {
        auto &f = fixture();
        for (const auto n : {0u, 5u, 64u, 128u, 1024u}) {
            const auto fill = n == 128 ? primitive::FillType::Face : primitive::FillType::Fan;
            const auto id = f.Create(n ? primitive::CreateMesh(primitive::Circle{.Segments = n, .Fill = fill}, true) : primitive::CreateMesh(primitive::Cube{}, true));
            const auto mesh = f.Get(id);
            const auto plan = CompileSurface(mesh, {});
            std::map<std::tuple<uint32_t, uint32_t, uint32_t>, vec3> points;
            for (auto depth : {SurfaceDomain::Isolation, 6u, 3u}) {
                TestSurface out{f, plan, mesh, depth};
                const auto &table = *out.Cut.Table;
                out.Emit(std::vector<uint32_t>(table.Patches.Count));
                const auto &charts = table.Charts;
                const auto &edges = table.Intervals;
                std::vector<uint64_t> areas(table.Roots.size());
                float error = 0, cap_error = 0;
                uint32_t smallest = 1u << SurfaceDomain::Bits;
                for (uint32_t i = 0; i < table.Domains.size(); ++i) {
                    const auto d = table.Domains[i];
                    const auto p = out.Positions.GetSpan<vec3>()[edges[charts[i].Sides[0].Begin].Vertex];
                    if (charts[i].EndCap) cap_error = std::max(cap_error, out.Envelopes.GetSpan<SurfaceEnvelope>()[out.Cut.FirstEnvelope + i].Error);
                    const auto key = std::tuple{d.Root, d.X, d.Y};
                    if (depth == SurfaceDomain::Isolation) points.emplace(key, p);
                    else error = std::max(error, Length(points.at(key) - p));
                    smallest = std::min(smallest, d.Span);
                    areas[d.Root] += uint64_t(d.Span) * d.Span;
                }
                if (depth == SurfaceDomain::Isolation) expect(points.size() == table.Domains.size());
                // A unit circle covering 80% of a 2560-pixel view, including the projection margin.
                if (n && depth == SurfaceDomain::Isolation) expect(cap_error * 1024 <= SurfaceProjectionMargin * .25f) << n << cap_error;
                if (depth == SurfaceDomain::Isolation && n == 5) {
                    // The deepest regular child has room for a transition midpoint only.
                    out.Requests.GetMutableSpan<uint32_t>(out.Cut.Patches).back() = 1;
                    out.Request();
                    expect(!out.Measure(out.Cut, 1u << 24).Size.Tiles);
                }
                expect(std::ranges::all_of(areas, [](auto area) { return area == (1ull << (2 * SurfaceDomain::Bits)); }));
                expect(smallest <= (2u << (SurfaceDomain::Bits - depth)) && error < 2.e-5f) << n << error;
            }
            f.Store().Release(id);
        }
    };
    boost::ut::test("adaptive pooled triangle budget") = [] {
        std::array<uint64_t, 4> costs{80u, 10u, 4u, 6u};
        expect(SurfaceShare(costs, 100) == 80u);
        expect(SurfaceShare(costs, 60) == 40u);
        expect(SurfaceShare(costs, 22) == 6u);
    };
    const auto torus = [fixture](const char *name, uint32_t u, uint32_t v, auto check) {
        boost::ut::test(name) = [=] {
            auto &f = fixture();
            const auto id = f.Create(primitive::CreateMesh(primitive::Torus{.MajorSegments = u, .MinorSegments = v}, true));
            const auto mesh = f.Get(id);
            TestSurface out{f, CompileSurface(mesh, {}), mesh};
            expect(out.Cut.Patches.Count == u * v);
            check(out, mesh);
            f.Store().Release(id);
        };
    };
    torus("adaptive eye plane", 6, 4, [](TestSurface &out, const Mesh &) {
        const auto clip = numeric::PerspectiveRh(1.f, 1.f, .5f, 10.f);
        const auto eyes = out.Clips.SetCount<mat4>(2);
        eyes[0] = eyes[1] = clip;
        eyes[0][3].x += 10.f;
        const auto project = [&](float z, uint32_t count, float secondary = 0.f) {
            out.Envelopes.GetMutableSpan<SurfaceEnvelope>().front() = {{-.2f, -.2f, z - 1}, {.2f, .2f, z + 1}, .1f};
            return out.Request({{0u, count}, vec2{512}, .5f, .5f, secondary}).front();
        };
        expect(project(0, 1) == 0u && project(2, 2) == 0u && project(-12, 2) == 0u);
        expect(project(0, 1, 64) == 2u);
        const auto crossing = project(0, 2);
        expect(crossing > project(-4, 2) && crossing <= 10u) << crossing;
    });
    boost::ut::test("adaptive finite field parents") = [fixture] {
        auto &f = fixture();
        auto &store = f.Store();
        for (const auto &base : OracleMeshes()) {
            if (!base.Holes.empty()) continue;
            for (auto domain : {AttributeDomain::Corner, AttributeDomain::Vertex})
                for (auto levels : {1u, 2u}) {
                    const auto id = f.Create(base.Source);
                    const auto mesh = f.Get(id);
                    const auto attr = store.AddAttribute(id, domain, AttributeType::Int, "label").value();
                    const auto index = [domain](const Mesh &m, uint32_t h) { return domain == AttributeDomain::Corner ? h : m.CornerVertices()[h]; };
                    ForEachSurfaceCorner(mesh, [&](uint32_t h) {
                        const auto i = index(mesh, h);
                        store.SetAttribute<int32_t>(attr, i, std::array{int32_t(i + 1)});
                    });
                    const auto plan = CompileSurface(mesh, {});
                    expect(boost::ut::fatal(!plan.Patches.empty())) << base.Name;
                    TestSurface out{f, plan, mesh, 2};
                    const auto sites = out.AppendLattice(out.Cut, levels);
                    std::vector<uint32_t> values(sites.Count);
                    out.Cut.Table->GridValues(mesh, levels, {}, attr, out.Grids.GetSpan<SurfaceGrid>(), 0, values);
                    // Compare oriented children independently of face order and the
                    // choice of starting halfedge in each child.
                    using Quad = std::array<uint32_t, 4>;
                    std::multiset<Quad> actual, expected;
                    for (size_t i = 0; i < values.size(); i += 4)
                        actual.insert(CanonicalLoop(Quad{values[i], values[i + 1], values[i + 2], values[i + 3]}).first);
                    for (const auto &task : PlanSubdivision(store, id, levels, {}, true).Levels) f.Run(task);
                    const auto fixed = f.Get(id);
                    const auto labels = store.AttributeView<int32_t>(store.FindAttribute(id, "label"));
                    for (auto face : fixed.faces()) {
                        Quad a{};
                        size_t i = 0;
                        for (auto h : test::FaceHalfedges(fixed, face)) a.at(i++) = labels.GetOr(index(fixed, *h));
                        expected.insert(CanonicalLoop(a).first);
                    }
                    expect(actual == expected) << base.Name << int(domain) << levels;
                    store.Release(id);
                }
        }
    };
    boost::ut::test("adaptive wide ring storage") = [fixture] {
        auto &f = fixture();
        size_t prior = 0;
        for (uint32_t n : {64u, 128u, 256u, 512u, 1024u}) {
            const auto id = f.Create(primitive::CreateMesh(primitive::Circle{.Segments = n, .Fill = primitive::FillType::Fan}, true));
            const auto plan = CompileSurface(f.Get(id), {});
            const auto size = plan.Weights.size() + plan.Support.size();
            expect(plan.Rings.size() == 1 && !plan.Stages.empty() && (!prior || size * 10 < prior * 23)) << n << size << prior;
            prior = size;
            f.Store().Release(id);
            const auto polygon = f.Create(primitive::CreateMesh(primitive::Circle{.Segments = n}, true));
            const std::array fields{SurfaceChannel{SurfaceChannel::Rule::LinearCorner}};
            const auto disk = CompileSurface(f.Get(polygon), {}, fields);
            const auto &linear = disk.Channels.front();
            expect(linear.LinearRoots.size() == n && linear.Weights.size() <= 3u * n);
            f.Store().Release(polygon);
        }
    };
    boost::ut::test("adaptive mixed wires and isolated points") = [fixture] {
        auto &f = fixture();
        for (uint32_t levels : {1u, 2u}) {
            auto data = Grid(1);
            data.Positions.append_range(std::array{vec3{-1, 2, 0}, vec3{-2, 0, 0}, vec3{2, 2, 2}});
            data.Edges = {{0, 4}, {4, 5}};
            const auto id = f.Create(std::move(data));
            const auto mesh = f.Get(id);
            expect(CanCompileSurface(mesh, BoundaryInterpolation::EdgeOnly));
            const auto plan = CompileSurface(mesh, {});
            TestSurface out{f, plan, mesh};
            const auto cut = out.Emit(std::vector<uint32_t>(plan.Patches.size()), TestSurface::Rays, &mesh, levels);
            const uint32_t segments = 2u << levels;
            const auto extras = out.Meshlets.GetSpan<MeshletRecord>().last(2);
            expect(extras.front().Topology == 1u && extras.back().Topology == 2u);
            expect(out.Positions.Count<vec3>() - cut.Vertices == segments + 2u);
            expect(extras.front().TriangleCount == segments && extras.back().TriangleCount == 1u);
            expect(out.RayIndices.Count<uvec3>() == cut.Triangles);
            const auto vertices = out.Corners.GetSpan<uint32_t>();
            const auto positions = out.Positions.GetSpan<vec3>();
            const auto checked_vertices = [&](const MeshletRecord &m) {
                const auto points = vertices.subspan(m.VertexOffset, m.VertexCount);
                for (auto v : points) expect(v >= cut.Vertices && Length(positions[v] - m.Center) <= m.Radius);
                return points;
            };
            expect(positions[checked_vertices(extras.back()).front()] == vec3{2, 2, 2});
            std::vector<std::pair<vec3, vec3>> actual, expected;
            const auto points = checked_vertices(extras.front());
            for (uint32_t i = 0; i < points.size(); i += 2) actual.emplace_back(positions[points[i]], positions[points[i + 1]]);
            for (const auto &task : PlanSubdivision(f.Store(), id, levels, {}, true).Levels) f.Run(task);
            const auto refined = f.Get(id);
            for (auto edge : refined.edges()) {
                if (test::Face(refined, test::Halfedge(refined, edge))) continue;
                const auto [a, b] = test::EdgeVertices(refined, edge);
                expected.emplace_back(test::Position(refined, a), test::Position(refined, b));
            }
            expect(std::ranges::is_permutation(actual, expected, [](const auto &x, const auto &y) {
                return Length(x.first - y.first) + Length(x.second - y.second) < 1e-6f || Length(x.first - y.second) + Length(x.second - y.first) < 1e-6f;
            })) << levels;
            f.Store().Release(id);
        }
    };
    torus("adaptive cuts balance independently in a batch", 23, 13, [](TestSurface &out, const Mesh &) {
        std::array<SurfacePartition, 3> cuts{out.Cut};
        for (auto &cut : cuts | std::views::drop(1)) out.Append(cut, out.Cut.Table);
        // Move the only deep request across dispatch tiles and between jobs.
        for (auto peak : {127u, 128u, 426u, 725u, InvalidOffset}) {
            auto depths = out.Requests.GetMutableSpan<uint32_t>();
            std::ranges::fill(depths, 0u);
            if (peak != InvalidOffset) depths[peak] = 6u;
            auto jobs = cuts | std::views::transform([&](auto &cut) { return out.Job(cut); }) | std::ranges::to<std::vector>();
            const auto balanced = [&] {
                out.Chain.Submit();
                return out.Placements.GetSpan<SurfacePlacement>() | std::views::transform(&SurfacePlacement::Divisions) | std::ranges::to<std::vector>();
            };
            out.Schedule(out.Chain, out.Pipelines, jobs);
            const auto together = balanced();
            for (auto &job : jobs) out.Schedule(out.Chain, out.Pipelines, std::span{&job, 1u});
            expect(together == balanced()) << peak;
        }
    });

    torus("adaptive recuts match full emission across block boundaries", 32, 16, [](TestSurface &out, const Mesh &) {
        std::vector<uint32_t> depths(out.Cut.Patches.Count, 1u);
        out.Emit(depths, TestSurface::Rays);
        // Move one peak across a block boundary and back. Include a change
        // of split edges with unchanged totals, then coarsen to the original cut.
        for (auto patch : {31u, 32u, 33u, 320u, 32u, InvalidOffset}) {
            std::ranges::fill(depths, 1u);
            if (patch != InvalidOffset) depths.at(patch) = 4;
            out.Emit(depths, TestSurface::Recut);
            const auto partial = out.Snapshot();
            for (auto &block : out.Blocks.GetMutableSpan<SurfaceBlock>()) block.Dirty = SurfaceChange::Topology;
            out.Sample(true, {}, true);
            expect(partial == out.Snapshot()) << patch;
        }
    });
    torus("adaptive analytic normal offsets", 16, 12, [](TestSurface &out, const Mesh &) {
        out.Emit(std::vector<uint32_t>(out.Cut.Patches.Count, 2u));
        const auto corners = out.Corners.GetSpan<uint32_t>();
        const std::vector<vec3> base(std::from_range, out.Positions.GetSpan<vec3>());
        const std::vector<vec3> normals(std::from_range, out.Normals.GetSpan<vec3>());
        out.AppendLattice(out.Cut, 1u);
        const auto grids = out.Grids.GetMutableSpan<SurfaceGrid>();
        for (auto &grid : grids) grid.Owner = 0u;
        const auto update = [&] {
            expect(out.CheckOffsets(out.Chain, out.Pipelines, out.Cut));
            out.Sample(false);
        };
        std::ranges::fill(out.Offsets.GetMutableSpan<vec3>(), vec3{});
        for (const float height : {.08f, -.06f, 0.f}) {
            grids.front().Height = height;
            update();
            expect(!grids.front().Rejected);
            const auto points = out.Positions.GetSpan<vec3>();
            bool valid = true;
            for (const auto [v, n] : std::views::zip(corners, normals))
                valid &= Length(points[v] - base[v] - height * n) < 2e-6f;
            // Check every two-interval chord at its midpoint against the projected curvature term.
            const auto bounds = out.Envelopes.GetSpan<SurfaceEnvelope>();
            for (const auto &tile : out.Tiles.GetSpan<SurfaceTile>()) {
                const auto p = [&](uint32_t j) { return points[corners[tile.FirstCorner + j]]; };
                const float error = bounds[tile.Patch].Error * .25f;
                for (uint32_t j = 0; j < 3; ++j)
                    for (uint32_t i = 0; i < 3; ++i) {
                        const uint32_t a = j * 5 + i;
                        valid &= Length(p(a + 6) - .5f * (p(a) + p(a + 12))) <= error;
                    }
            }
            expect(valid) << height;
        }
        // One singular patch forces all charts of that pose back to their shared grid.
        const auto patches = out.Cut.Table->Patches;
        auto &last = out.Cut.Table->Data.GetMutableSpan<SurfacePatch>({SurfaceIndex(patches, patches.Count - 1), 1}).front();
        const auto saved = last;
        last.Controls = {};
        update();
        expect(grids.front().Rejected == 1u);
        last = saved;
        update();
        expect(!grids.front().Rejected);
    });
    torus("adaptive surface meshlets", 6, 4, [](TestSurface &output, const Mesh &mesh) {
        const auto &plan = *output.Cut.Table;
        auto &chain = output.Chain;
        auto &clip = output.Clips.SetCount<mat4>(1).front();
        clip = mat4{1.f};
        clip[2].z = .125f;
        clip[3].z = .5f;
        const auto request = [&](float size) {
            output.UpdateBounds(chain, output.Pipelines, output.Cut);
            const auto depths = output.Request({{0, 1}, vec2{size}, .5f});
            // With identity projection the coarsest sufficient cut straddles the pixel threshold.
            const auto grids = output.Grids.GetSpan<SurfaceGrid>();
            for (auto [i, depth] : std::views::enumerate(depths)) {
                const auto grid = grids.empty() ? SurfaceGrid{} : grids[i];
                const auto meets = [&](uint32_t d) {
                    const float step = std::ldexp(1.f, -int(d));
                    const float extra = d < grid.BreakDepth ? grid.BreakError * step + grid.LinearError : 0.f;
                    return size * step * (output.Envelopes.GetSpan<SurfaceEnvelope>()[i].Error * step + extra) <= .4f;
                };
                expect(meets(depth) && (!depth || !meets(depth - 1))) << i << depth << size;
            }
            return std::vector<uint32_t>(std::from_range, depths);
        };
        expect(std::ranges::max(request(.001f)) == 0u);
        const auto near = request(512.f), far = request(8.f);
        expect(std::ranges::max(near) > std::ranges::max(far));
        const auto emit = [&](std::vector<uint32_t> depths) {
            const auto size = output.Emit(depths, TestSurface::Rays);
            if (depths.empty()) depths.assign_range(output.Requests.GetSpan<uint32_t>());
            const auto indices = output.Corners.GetSpan<uint32_t>();
            std::vector<uint32_t> owners(size.Vertices);
            if (!expect(std::ranges::max(indices) < size.Vertices)) return;
            // The minimum balanced depth falls by one per edge on this periodic 6 by 4 grid.
            const auto cell = [&](uint32_t p) { return plan.Patches[p].Face; };
            const auto distance = [](int x, int y, int n) { return std::min(std::abs(x - y), n - std::abs(x - y)); };
            auto balanced = depths;
            for (auto [i, d] : std::views::enumerate(balanced))
                for (auto [j, requested] : std::views::enumerate(depths)) {
                    const int gap = distance(cell(i) / 4, cell(j) / 4, 6) + distance(cell(i) % 4, cell(j) % 4, 4);
                    d = std::max(int(d), int(requested) - gap);
                }
            for (const auto &tile : output.Tiles.GetSpan<SurfaceTile>()) {
                const auto n = 1u << balanced[tile.Patch];
                expect(tile.Divisions == n || (tile.Divisions * 2u == n && tile.Size == 2u && tile.Splits == 255u));
                const uint32_t count = (tile.Size + 1u) * (tile.Size + 1u) + std::popcount(tile.Splits);
                for (uint32_t i = 0; i < count; ++i)
                    owners[indices[tile.FirstCorner + i]] += (tile.Owners[i / 32] >> (i % 32)) & 1u;
            }
            expect(std::ranges::all_of(owners, [](uint32_t n) { return n == 1; }));
            const auto records = output.Meshlets.GetSpan<MeshletRecord>();
            const auto points = output.Positions.GetSpan<vec3>();
            const auto normals = output.Normals.GetSpan<vec3>();
            const auto local = output.LocalTriangles.GetSpan<MeshletTriangle>();
            const auto triangles = output.Triangles.GetSpan<uvec3>();
            const auto tree = output.Nodes.GetSpan<LodNode>();
            expect(tree.size() == TreeNodeCount(records.size()) && tree[0].Finest && std::isinf(tree[0].Error));
            // Check the emitted geometry itself, including transition triangles at patch boundaries.
            std::set<std::pair<uint32_t, uint32_t>> edges;
            const auto rays = output.RayIndices.GetSpan<uvec3>();
            bool valid = true;
            for (const auto &r : records) {
                valid &= r.GroupIndex == InvalidOffset && r.RefinedGroup == InvalidOffset;
                valid &= r.VertexCount <= uint32_t(MeshletLimit::MaxVertices) && r.TriangleCount <= uint32_t(MeshletLimit::MaxTriangles);
                for (uint32_t i = 0; i < r.TriangleCount; ++i) {
                    const auto tri = triangles[r.TriangleOffset + i], ray = rays[r.TriangleOffset + i];
                    if (std::max({tri.x, tri.y, tri.z}) >= indices.size()) throw std::logic_error("Invalid adaptive corner index");
                    const auto a = points[indices[tri.x]], b = points[indices[tri.y]], d = points[indices[tri.z]];
                    valid &= Dot(Cross(b - a, d - a), normals[tri.x] + normals[tri.y] + normals[tri.z]) > 0.f;
                    for (uint32_t c = 0; c < 3; ++c) {
                        const auto h = tri[c], next = tri[(c + 1) % 3];
                        valid &= h == r.VertexOffset + local[r.LocalTriangleOffset + i][c] && h - r.VertexOffset < r.VertexCount;
                        const auto v = indices[h], w = indices[next];
                        valid &= ray[c] == v;
                        valid &= v != w && Length(points[v] - r.Center) <= r.Radius && Length(points[v] - tree[0].Center) <= tree[0].Radius + .00001f;
                        valid &= std::abs(Length(normals[h]) - 1.f) < 1e-5f;
                        valid &= edges.emplace(v, w).second;
                    }
                }
            }
            expect(valid);
            expect(points.size() * 2 == triangles.size());
            expect(std::ranges::all_of(edges, [&](auto e) { return edges.contains({e.second, e.first}); })) << "unpaired adaptive edge";
        };
        // Check the actual projected cuts as well as prescribed depths.
        for (float scale : {20.f, 50.f, 150.f, 350.f}) {
            request(scale);
            emit({});
        }
        auto pattern = std::vector<uint32_t>(plan.Patches.size(), 3u);
        pattern.front() = 2u;
        emit(pattern);
        const auto first = output.Meshlets.GetSpan<MeshletRecord>().front();
        expect(first.TriangleCount == 48u && first.VertexCount == 41u);
        // Force propagation across more than one neighboring patch before coarsening again.
        std::ranges::fill(pattern, 0u);
        pattern[7] = 5u;
        pattern[14] = 3u;
        emit(pattern);
        // Zoom out across a root branch boundary (4096 meshlets) without changing tree depth.
        std::ranges::fill(pattern, 6u);
        for (auto depth : {7u, 6u}) {
            std::fill_n(pattern.begin(), 4, depth);
            const auto count = output.Emit(pattern).Meshlets;
            const auto branches = 1u + (count - 1u) / (TreeWidth * TreeWidth);
            expect(output.Nodes.GetSpan<LodNode>().front().Live == uvec2{(1u << branches) - 1u, 0u}) << count;
        }
        emit(far);
        // Move one control without changing the cut. Compare all samples,
        // normals, meshlet bounds and ancestors against an unconditional pass.
        {
            mtl::Buffer input{output.Points.Ctx, 0};
            const auto values = mesh.VertexValues();
            auto control = input.SetCount<Vertex>(uint32_t(values.size()));
            std::ranges::copy(values, control.begin());
            const auto saved = control.front().Position;
            control.front().Position.z += .1f;
            const auto run = [&](bool sparse) {
                output.UpdateControls(chain, output.Pipelines, output.Cut.Table->Position, {input.Slot, 0}, output.Cut.Controls, sparse);
                output.Sample(false, {&output.Cut.Meshlets, size_t(sparse)});
                return output.Snapshot();
            };
            const auto partial = run(true);
            const auto dirty = [&] { return std::ranges::count_if(output.Envelopes.GetSpan<SurfaceEnvelope>(), [](auto a) { return a.Dirty != 0; }); };
            expect(dirty() > 0 && size_t(dirty()) < plan.Patches.size());
            expect(partial == run(true) && !dirty());
            expect(partial == run(false));
            control.front().Position = saved;
            run(false);
        }

        // A constant offset adds no tessellation. A ridge on a lattice line needs that line,
        // even with zero mixed difference, and no finer cut once the cells align.
        output.AppendLattice(output.Cut, 2u);
        auto offsets = output.Offsets.GetMutableSpan<vec3>();
        std::ranges::fill(offsets, vec3{0, 0, 1});
        expect(request(8.f) == far && std::ranges::max(request(.01f)) == 0u);
        for (auto [i, offset] : std::views::enumerate(offsets))
            offset.z = (i / 4 + (i % 4 == 1 || i % 4 == 2)) % 2 ? 128.f : 0.f;
        expect(std::ranges::max(request(.00001f)) == 0u);
        expect(std::ranges::max(request(.01f)) == 2u);
        // A saddle distinguishes either triangular interpolant from the bilinear average.
        // Probe the diagonal midpoint and a point strictly on one side.
        std::ranges::fill(offsets, vec3{});
        const auto sample = [&](uint8_t flip) {
            output.Diagonals.GetMutableSpan<uint8_t>()[0] = flip;
            output.Emit(std::vector<uint32_t>(plan.Patches.size(), 4u));
            const auto positions = output.Positions.GetSpan<vec3>();
            const auto corners = output.Corners.GetSpan<uint32_t>();
            return vec2{positions[corners[12]].z, positions[corners[13]].z};
        };
        const auto rest = sample(0);
        offsets[2].z = 2.f;
        expect(Length(sample(0) - rest - vec2{1.f, 1.f}) < 1.e-6f);
        expect(Length(sample(1) - rest - vec2{0.f, .5f}) < 1.e-6f);
    });
    for (const auto &base : OracleMeshes()) {
        for (const auto &mode : OracleModes()) {
            const auto &rules = mode.Rules;
            if (rules.Scheme != SubdivisionScheme::CatmullClark) continue;
            const bool fields = rules.Boundary == BoundaryInterpolation::EdgeOnly && rules.Triangles == TriangleSubdivision::CatmullClark;
            if (!fields && rules.FaceVarying != FaceVaryingInterpolation::Boundaries) continue;
            boost::ut::test(std::format("adaptive surface domains: {} {}", base.Name, mode.Name())) = [fixture, base, rules, fields] {
                auto &f = fixture();
                const auto id = f.Create(base.Source);
                SetSubdivisionTags(f.Store(), id, base);
                const auto mesh = f.Get(id);
                const auto uv = f.Store().FindTexcoords(id, "st");
                std::vector<SurfaceChannel> channels;
                if (fields) channels.push_back(SurfaceChannelOf(mesh, rules, uv));
                const auto plan = CompileSurface(mesh, rules, channels);
                expect(CanCompileSurface(mesh, rules.Boundary) == !plan.Patches.empty()) << base.Name;

                // Refine all patches to the same depth, including subfaces and decayed creases.
                const auto depth = [&](const SurfaceDomain &d) {
                    return SurfaceDomain::Bits - std::countr_zero(d.Span) + plan.Roots[d.Root].Subface;
                };
                uint32_t target = Levels;
                for (const auto &d : plan.Domains) target = std::max(target, depth(d));
                TestSurface output{f, plan, mesh, target};
                const auto &domains = output.Cut.Table->Domains;
                std::vector<uint32_t> depths(domains.Count);
                for (uint32_t p = 0; p < domains.Count; ++p) depths[p] = target - depth(domains[p]);
                const auto levels = Reference(f.Store(), id, rules, target, true);
                const auto &reference = levels.back();
                if (depths.empty()) {
                    expect(reference.Faces.empty());
                    f.Store().Release(id);
                    return;
                }
                const auto coarse = output.Emit(std::vector<uint32_t>(depths.size()));
                expect(coarse.Tiles == depths.size());
                expect(std::ranges::all_of(output.Tiles.GetSpan<SurfaceTile>(), [&](const auto &tile) { return tile.Size == 1 && tile.FirstCorner + 4 <= coarse.Corners; }));
                const auto grid = output.Emit(depths);
                // The GPU samples include shared vertices owned by neighboring
                // charts. Every incident envelope must contain those positions.
                const auto boxes = output.Envelopes.GetSpan<SurfaceEnvelope>();
                const auto points = output.Positions.GetSpan<vec3>();
                const auto indices = output.Corners.GetSpan<uint32_t>();
                float outside = 0;
                for (const auto &tile : output.Tiles.GetSpan<SurfaceTile>()) {
                    const auto &box = boxes[tile.Patch];
                    for (auto v : indices.subspan(tile.FirstCorner, (tile.Size + 1u) * (tile.Size + 1u)))
                        for (uint32_t k = 0; k < 3; ++k)
                            outside = std::max({outside, box.Min[k] - points[v][k], points[v][k] - box.Max[k]});
                }
                expect(outside < 2.e-5f) << base.Name << outside;
                const auto sites = output.AppendLattice(output.Cut, target);
                std::vector<SurfaceBuffers::Field> jobs;
                uint32_t control{};
                if (fields) jobs.emplace_back(output.Cut.Table->Fields.at(0), output.Cut, f.Store().AttributeRef(uv), control, 2u, 0u, 1.f / 1024.f);
                using enum SurfaceBuffers::FieldPass;
                output.Fields(output.Chain, output.Pipelines, Controls, jobs);

                // Match position and UV together on both sides of seams, in both GPU sampling passes.
                std::multimap<double, std::pair<uint32_t, Uv>> samples;
                std::set<uint32_t> used;
                for (const auto &[face, uvs] : std::views::zip(reference.Faces, reference.Values))
                    for (const auto &[v, st] : std::views::zip(face, uvs)) {
                        used.insert(v);
                        const auto p = reference.Positions[v];
                        samples.emplace(p.x, std::pair{v, st});
                    }
                expect(grid.Vertices == used.size() && grid.Triangles == reference.Faces.size() * 2);
                for (auto pass : {Corners, Sites}) {
                    const auto count = pass == Corners ? grid.Corners : sites.Count;
                    if (fields) output.Values.SetUsedSize(count * sizeof(vec2));
                    if (pass == Sites) output.SampleSites(output.Chain, output.Pipelines, output.Cut);
                    output.Fields(output.Chain, output.Pipelines, pass, jobs);
                    output.Chain.Submit();
                    const auto actual = output.Positions.GetSpan<vec3>();
                    const auto values = output.Values.GetSpan<vec2>();
                    const auto corners = output.Corners.GetSpan<uint32_t>();
                    expect(boost::ut::fatal(count && corners.size() == count && std::ranges::max(corners) < actual.size()));
                    const auto normals = output.Normals.GetSpan<vec3>();
                    const bool smooth = pass == Corners && (base.Name == "IcoSphere" || base.Name == "Torus" || base.Name == "UVSphere");
                    double error = 0, normal_error = 0;
                    for (auto [i, v] : std::views::enumerate(corners)) {
                        const dvec3 p{actual[v]};
                        double nearest = INFINITY;
                        for (auto it = samples.lower_bound(p.x - 2.e-5); it != samples.end() && it->first <= p.x + 2.e-5; ++it) {
                            const auto &[id, uv] = it->second;
                            const auto &q = reference.Positions[id];
                            if (smooth && Length(p - q) < 2.e-5) normal_error = std::max(normal_error, Length(dvec3{normals[i]} - reference.Normals[id]));
                            const auto delta = fields ? std::hypot(values[i].x - uv[0], values[i].y - uv[1]) : 0.;
                            nearest = std::min(nearest, std::max(Length(p - q), delta));
                        }
                        error = std::max(error, nearest);
                    }
                    if (smooth) expect(normal_error < 1.e-4) << base.Name << normal_error;
                    expect(error < 2.e-5) << base.Name << (pass == Corners ? "corners" : "sites") << error;
                }

                // Each ring must close at one position with the same valence distribution as OpenSubdiv.
                for (uint32_t level : {target, 1u, 2u}) {
                    const auto &ref = levels[level - 1];
                    const auto range = level == target ? sites : output.AppendLattice(output.Cut, level);
                    const auto links = output.Links.GetSpan<uint32_t>(range);
                    expect(range.Count == 4u * ref.Faces.size());
                    std::map<uint32_t, uint32_t> degrees;
                    for (const auto &face : ref.Faces)
                        for (auto v : face) ++degrees[v];
                    std::multiset<uint32_t> rings(std::from_range, degrees | std::views::values);
                    std::vector<bool> visited(range.Count);
                    const auto points = output.Positions.GetSpan<vec3>();
                    bool valid = true;
                    for (uint32_t i = 0; i < range.Count; ++i) {
                        if (visited[i]) continue;
                        uint32_t count = 0, h = i;
                        while (!visited.at(h)) {
                            if (level == target) valid &= Length(points[i] - points[h]) < 2.e-5f;
                            visited[h] = true;
                            ++count;
                            h = links[h] - range.Offset;
                        }
                        valid &= h == i && !rings.extract(count).empty();
                    }
                    expect(valid && rings.empty()) << base.Name << level;
                }
                f.Store().Release(id);
            };
        }
        for (const auto &mode : OracleModes()) {
            if (mode.Rules.Scheme == SubdivisionScheme::Loop && base.Name != "IcoSphere" && base.Name != "Fan") continue;
            boost::ut::test(std::format("subdivision equals OpenSubdiv: {} {}", base.Name, mode.Name())) = [fixture, base, mode] {
                auto &f = fixture();
                const auto id = f.Create(base.Source);
                auto &meshes = f.Store();
                SetSubdivisionTags(meshes, id, base);
                ExpectRefinesAsReference(f, id, mode.Rules, base.Name == "Creased cube" || base.Name == "Fan" ? 1u : Levels, base.Name);
                if (base.Name == "Dart grid") {
                    const auto values = meshes.AttributeView<int32_t>(meshes.FindAttribute(id, HoleName));
                    for (const auto face : Mesh{meshes, id}.faces()) expect(values[*face] == 7);
                }
                meshes.Release(id);
            };
        }
    }
    for (const auto *stage : CorpusSubdivisionStages) {
        boost::ut::test(std::format("imported subdivision equals OpenSubdiv: {}", stage)) = [fixture, stage] {
            constexpr uint32_t CorpusLevels = 2u;
            auto &f = fixture();
            const auto opened = usd::Open(std::filesystem::path{MESHEDITOR_SOURCE_DIR} / stage);
            expect(opened.has_value());
            if (!opened) return;
            auto scene = usd::ReadScene(*opened);
            expect(scene.has_value());
            if (!scene) return;
            uint32_t compared = 0;
            bool loop = false;
            for (auto &mesh : scene->Meshes) {
                if (!mesh.Subdivision || mesh.Kind != usd::MeshKind::Polygons || mesh.Data.Positions.empty()) continue;
                ++compared;
                loop |= mesh.Subdivision->Rules.Scheme == SubdivisionScheme::Loop;
                // Read the first UVs by value without their authored indices, or zeros when absent.
                auto &custom = mesh.Attrs.Custom;
                auto st = TexcoordAttribute("st", std::vector<vec2>(mesh.Data.FaceCorners.size()));
                if (const auto uvs = std::ranges::find(custom, true, &CustomAttribute::OnCorners); uvs != custom.end()) {
                    st.Words = std::move(uvs->Words);
                    st.Domain = uvs->Domain;
                }
                std::erase_if(custom, [](const CustomAttribute &a) { return a.OnCorners || NameView(a.Name) == CornerIndexName("st"); });
                custom.push_back(std::move(st));
                const auto id = f.Create({.Data = std::move(mesh.Data), .Attrs = std::move(mesh.Attrs)});
                // A face-varying seam can continue on just one side of a regular span.
                if (std::string_view{stage}.contains("OpenChessSet")) {
                    const auto cage = f.Get(id);
                    const auto rules = mesh.Subdivision->Rules;
                    const std::array channels{SurfaceChannelOf(cage, rules, f.Store().FindTexcoords(id, "st"))};
                    const auto plan = CompileSurface(cage, rules, channels);
                    TestSurface out{f, plan, cage};
                    const auto size = out.Emit(std::vector<uint32_t>(plan.Patches.size()));
                    expect(size.Tiles == plan.Patches.size());
                }
                ExpectRefinesAsReference(f, id, mesh.Subdivision->Rules, CorpusLevels, mesh.Path);
                f.Store().Release(id);
            }
            expect(compared > 0u);
            if (std::string_view{stage}.ends_with("museum.usda")) expect(loop);
        };
    }
}
