#include "GeometryFixture.h"
#include "ManifoldChecks.h"
#include "RunSuites.h"
#include "TestPaths.h"
#include "TopologyCases.h"
#include "TransformMath.h"
#include "assets/MeshImport.h"
#include "gpu/SphericalHarmonics.h"
#include "mesh/MeshClone.h"
#include "mesh/Neighborhood.h"
#include "mesh/Primitives.h"
#include "mesh/SharpnessOperations.h"
#include "mesh/Simplify.h"
#include "mesh/Splats.h"
#include "mesh/Unwrap.h"
#include "project/store/History.h"

#include <numbers>
#include <random>
#include <set>

using namespace boost::ut;

namespace {
using ::test::Patchwork, ::test::PlanCase, ::test::Region, ::test::TopologyCase, ::test::TopologyCases;

struct MaskWriter {
    BufferArena<SelectionBlock> Blocks;
    explicit MaskWriter(mtl::BufferContext &buffers) : Blocks{buffers} {}
    SelectionMasks Write(std::span<const uint32_t> handles, const MeshElements &elements) {
        const auto range = Blocks.Allocate(elements.Blocks.Values.Count);
        auto blocks = Blocks.GetMutable(range);
        std::ranges::fill(blocks, SelectionBlock{});
        for (const auto h : handles) blocks[h / MeshElementBlockSize][(h % MeshElementBlockSize) / 32u] |= 1u << (h % 32u);
        return {&Blocks, range.Offset};
    }
    GeometryMasks Write(const MeshStore &meshes, uint32_t id, const GeometrySelection &selection) {
        const auto &record = meshes.Get(id);
        return {Write(selection.Vertices, record.Vertices), Write(selection.Edges, record.EdgeData), Write(selection.Faces, record.FaceData)};
    }
};

// Return vertex handles and positions in halfedge or face cycle order.
using ElementCorners = std::vector<std::pair<uint32_t, std::array<float, 3>>>;
using ElementSnapshot = std::array<std::map<uint32_t, ElementCorners>, 3>;
ElementSnapshot Snapshot(const Mesh &mesh) {
    const auto corner = [&mesh](Mesh::VH v) {
        const auto &p = test::Position(mesh, v);
        return std::pair{*v, std::array{p.x, p.y, p.z}};
    };
    ElementSnapshot snapshot;
    for (const auto v : mesh.vertices()) snapshot[0][*v] = {corner(v)};
    for (const auto e : mesh.edges()) {
        const auto [from, to] = test::EdgeVertices(mesh, e);
        snapshot[1][*e] = {corner(from), corner(to)};
    }
    for (const auto f : mesh.faces()) snapshot[2][*f] = std::ranges::to<ElementCorners>(test::FaceVertices(mesh, f) | std::views::transform(corner));
    return snapshot;
}

// Created lists new handles and Retained lists surviving handles with changed corners.
struct ElementDiff {
    GeometrySelection Created, Retained;
};
ElementDiff Diff(const ElementSnapshot &before, const ElementSnapshot &after) {
    ElementDiff diff;
    const std::array created{&diff.Created.Vertices, &diff.Created.Edges, &diff.Created.Faces}, retained{&diff.Retained.Vertices, &diff.Retained.Edges, &diff.Retained.Faces};
    for (uint32_t d = 0u; d < 3u; ++d) {
        for (const auto &[handle, corners] : after[d]) {
            const auto it = before[d].find(handle);
            if (it == before[d].end()) created[d]->push_back(handle);
            else if (it->second != corners) retained[d]->push_back(handle);
        }
    }
    return diff;
}
std::pair<GeometryTopologyResult, ElementDiff> RunDiff(GeometryFixture &f, MeshTopologyTask task) {
    const auto source = task.SourceId;
    const auto before = Snapshot(f.Get(source));
    const auto result = f.Run(std::move(task));
    return {result, Diff(result.GeometryId == source ? before : ElementSnapshot{}, Snapshot(f.Get(result.GeometryId)))};
}

// Round positions to compare meshes with different handles.
using Point = std::array<int64_t, 3>;
Point Key(vec3 p) { return {std::llround(p.x * 1e4f), std::llround(p.y * 1e4f), std::llround(p.z * 1e4f)}; }
std::vector<Point> Points(const Mesh &mesh) {
    std::vector<Point> points;
    for (const auto v : mesh.vertices()) points.push_back(Key(test::Position(mesh, v)));
    return points;
}
std::vector<std::vector<Point>> Shapes(const Mesh &mesh, Element element, std::span<const uint32_t> handles) {
    std::vector<std::vector<Point>> shapes;
    for (const auto handle : handles) {
        auto &shape = shapes.emplace_back();
        if (element == Element::Vertex) shape.push_back(Key(test::Position(mesh, he::VH{handle})));
        else if (element == Element::Edge) {
            const auto [from, to] = test::EdgeVertices(mesh, he::EH{handle});
            shape = {Key(test::Position(mesh, from)), Key(test::Position(mesh, to))};
        } else
            for (const auto v : test::FaceVertices(mesh, he::FH{handle})) shape.push_back(Key(test::Position(mesh, v)));
        std::ranges::sort(shape);
    }
    std::ranges::sort(shapes);
    return shapes;
}
struct ExactShape {
    std::vector<uint32_t> Vertices, Faces;
    std::vector<vec3> Positions, VertexNormals, FaceNormals;
    std::vector<uvec3> Triangles;
    std::vector<vec4> Tangents; // In face order when corner tangents exist
    std::vector<SelectionAggregate> Aggregates;
};
bool SameMesh(const ExactShape &a, const ExactShape &b) { return a.Vertices == b.Vertices && a.Faces == b.Faces && a.Positions == b.Positions && a.Triangles == b.Triangles; }
ExactShape ExactShapeOf(const MeshStore &meshes, uint32_t id) {
    const Mesh mesh{meshes, id};
    const auto handles = AllHandles(mesh);
    const auto &a = meshes.Arenas();
    using Domain = MeshStore::ElementDomain;
    const auto firsts = meshes.GetHandleValues(id, Domain::Face, a.FaceTriangles);
    const auto ranges = meshes.GetHandleValues(id, Domain::Face, a.FaceRanges);
    const auto triangles = meshes.GetHandleValues(id, Domain::Triangle, a.Triangles);
    ExactShape shape{.Vertices = handles.Vertices, .Faces = handles.Faces, .VertexNormals = VertexNormals(meshes, id, handles.Vertices), .FaceNormals = FaceNormals(meshes, id, handles.Faces)};
    for (const auto v : mesh.vertices()) shape.Positions.push_back(test::Position(mesh, v));
    for (const auto face : handles.Faces) {
        for (uint32_t k = 0u; k + 2u < ranges[face].y - ranges[face].x; ++k) shape.Triangles.push_back(triangles[firsts[face] + k]);
        if (const auto tangents = meshes.FindTangents(id); tangents != InvalidOffset) {
            for (uint32_t h = ranges[face].x; h < ranges[face].y; ++h) shape.Tangents.push_back(meshes.AttributeView<vec4>(tangents)[h]);
        }
    }
    for (const auto &[domain, arena] : {std::pair{Domain::Vertex, &a.VertexAggregates}, std::pair{Domain::Face, &a.FaceAggregates}}) {
        shape.Aggregates.append_range(arena->Get(DomainRange(meshes.Get(id), domain).Blocks.Values));
    }
    return shape;
}
template<typename T> std::optional<size_t> FirstDifference(const std::vector<T> &a, const std::vector<T> &b) {
    for (size_t i = 0u; i < std::min(a.size(), b.size()); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) return i;
    if (a.size() != b.size()) return std::min(a.size(), b.size());
    return std::nullopt;
}

bool Finite(const Mesh &mesh) {
    for (const auto v : mesh.vertices()) {
        const auto p = test::Position(mesh, v);
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return false;
    }
    return true;
}

struct PlacingCase {
    std::string_view Name;
    MeshTopologyOp Op;
    uint32_t Flags{}, Steps{1u};
    // The second parameter is a fixed offset for Wireframe and a depth scalar for Inset.
    float Offset{};
    std::vector<std::array<float, 2>> Scalars;
};
bool IsInset(const PlacingCase &c) { return c.Op == MeshTopologyOp::InsetRegion || c.Op == MeshTopologyOp::InsetIndividual; }
MeshTopologyTask TaskOf(const PlacingCase &c, uint32_t id, float first, float second, GeometrySelection selection) {
    return {.SourceId = id, .Op = c.Op, .Param0 = first, .Param1 = IsInset(c) ? second : c.Offset, .Flags = c.Flags, .Steps = c.Steps, .Selection = std::move(selection)};
}
const std::vector<std::array<float, 2>> InsetScalars{{.1f, 0.f}, {.25f, 0.f}, {0.f, .2f}, {0.f, -.15f}, {.1f, .2f}, {.2f, -.1f}};
const std::array<PlacingCase, 13> PlacingCases{{
    {"InsetRegion", MeshTopologyOp::InsetRegion, 0u, 1u, 0.f, InsetScalars},
    {"InsetRegionEven", MeshTopologyOp::InsetRegion, TopologyFlagEvenOffset, 1u, 0.f, InsetScalars},
    {"InsetIndividual", MeshTopologyOp::InsetIndividual, 0u, 1u, 0.f, InsetScalars},
    {"InsetIndividualEven", MeshTopologyOp::InsetIndividual, TopologyFlagEvenOffset, 1u, 0.f, InsetScalars},
    {"Poke", MeshTopologyOp::Poke, 0u, 1u, 0.f, {{.3f, 0.f}, {-.2f, 0.f}, {.07f, 0.f}}},
    {"Solidify", MeshTopologyOp::Solidify, 0u, 1u, 0.f, {{.1f, 0.f}, {-.15f, 0.f}, {.4f, 0.f}}},
    {"WireframeEvenBoundary", MeshTopologyOp::Wireframe, TopologyFlagEvenOffset | TopologyFlagWireBoundary, 1u, .3f, {{.02f, 0.f}, {.05f, 0.f}, {.1f, 0.f}}},
    {"WireframeRelativeReplace", MeshTopologyOp::Wireframe, TopologyFlagWireRelative | TopologyFlagWireReplace, 1u, -.5f, {{.02f, 0.f}, {.05f, 0.f}, {.1f, 0.f}}},
    {"BevelEdges", MeshTopologyOp::BevelEdges, 0u, 1u, 0.f, {{.05f, 0.f}, {.1f, 0.f}, {.2f, 0.f}}},
    {"BevelEdgesSegments", MeshTopologyOp::BevelEdges, 0u, 3u, 0.f, {{.05f, 0.f}, {.1f, 0.f}, {.2f, 0.f}}},
    {"BevelVertices", MeshTopologyOp::BevelVertices, 0u, 2u, 0.f, {{.05f, 0.f}, {.1f, 0.f}, {.2f, 0.f}}},
    {"BevelVerticesSingle", MeshTopologyOp::BevelVertices, 0u, 1u, 0.f, {{.05f, 0.f}, {.1f, 0.f}, {.2f, 0.f}}},
    {"PokeZero", MeshTopologyOp::Poke, 0u, 1u, 0.f, {{0.f, 0.f}}},
}};

struct Outcome {
    bool Changed, Copied;
    std::array<std::vector<std::vector<Point>>, 9> Elements;
    bool operator==(const Outcome &) const = default;
};
Outcome Describe(const MeshStore &meshes, uint32_t source, const std::pair<GeometryTopologyResult, ElementDiff> &run) {
    const auto &[result, diff] = run;
    const Mesh mesh{meshes, result.GeometryId};
    Outcome outcome{result.Changed, result.GeometryId != source};
    const auto all = AllHandles(mesh);
    for (uint32_t d = 0u; const auto element : {Element::Vertex, Element::Edge, Element::Face}) {
        outcome.Elements[d] = Shapes(mesh, element, diff.Created.Get(element));
        outcome.Elements[3u + d] = Shapes(mesh, element, diff.Retained.Get(element));
        outcome.Elements[6u + d++] = Shapes(mesh, element, all.Get(element));
    }
    return outcome;
}

// Track vertex identity through morphs and skin, corner identity through UVs and blue, and face identity through primitives and sharpness.
// Add 1000 to sharp edge IDs.
constexpr std::array AttributeDomains{AttributeDomain::Vertex, AttributeDomain::Edge, AttributeDomain::Face, AttributeDomain::Corner};
constexpr std::array AttributeKinds{AttributeType::Float, AttributeType::Vec3, AttributeType::Int, AttributeType::Bool};
constexpr std::array<std::array<std::string_view, 4>, 4> AttributeNames{{
    {"vertex_float", "vertex_vec3", "vertex_int", "vertex_bool"},
    {"edge_float", "edge_vec3", "edge_int", "edge_bool"},
    {"face_float", "face_vec3", "face_int", "face_bool"},
    {"corner_float", "corner_vec3", "corner_int", "corner_bool"},
}};
constexpr std::array Blues{1.f, 1000.f, 1000000.f};

AttributeValue Bits(AttributeScalar auto value) {
    AttributeValue bits{};
    std::memcpy(bits.data(), &value, sizeof(value));
    return bits;
}

vec3 FaceVector(int32_t p) { return {float(p), -float(p), 2.f * float(p)}; }
float FaceFloat(int32_t p) { return 1.5f * float(p) + .25f; }
vec3 EdgeVector(int32_t v) { return {float(v), -float(v), .5f * float(v)}; }
float EdgeFloat(int32_t v) { return .5f * float(v); }

template<AttributeScalar T> void Fill(MeshStore &meshes, uint32_t id, std::string_view name, uint32_t count, auto &&value) {
    const auto values = std::make_unique<T[]>(count);
    for (uint32_t i = 0u; i < count; ++i) values[i] = value(i);
    meshes.SetAttribute<T>(meshes.FindAttribute(id, name), 0u, std::span<const T>{values.get(), count});
}

std::pair<uint32_t, std::set<int32_t>> CreateAttributed(GeometryFixture &f, MeshData data) {
    const auto vertex_count = uint32_t(data.Positions.size()), face_count = data.FaceCount();
    MeshSource source{.Data = std::move(data)};
    ArmatureDeformData deform;
    MorphTargetData morph{.TargetCount = 1u, .DefaultWeights = {0.f}};
    std::vector<vec2> uvs;
    std::vector<vec4> colors;
    for (uint32_t i = 0u; i < vertex_count; ++i) {
        uvs.push_back({.5f * float(i), 1.f - .25f * float(i)});
        colors.push_back({.1f * float(i), 2.f - .3f * float(i), Blues[i % 3u], 1.f});
        deform.Joints.push_back({i * 3u % 17u, i % 2u, 0u, 0u});
        deform.Weights.push_back({1.f, 0.f, 0.f, 0.f});
        morph.PositionDeltas.push_back({.25f * float(i), .5f * float(i) + .25f, -.25f * float(i)});
        morph.NormalDeltas.push_back({3.f * float(i) - 7.f, 0.f, 0.f});
    }
    source.Attrs.Custom.push_back(TexcoordAttribute("st", uvs, AttributeDomain::Vertex));
    test::AddColors(source.Attrs, colors);
    std::vector<uint32_t> primitives(face_count);
    std::iota(primitives.begin(), primitives.end(), 0u);
    source.Primitives = {.ElementPrimitiveIndices = std::move(primitives), .MaterialIndices = std::vector<uint32_t>(face_count, 0u)};
    source.Deform = std::move(deform);
    source.Morph = std::move(morph);
    const auto id = f.Create(std::move(source));
    auto &meshes = f.Store();
    {
        const auto mesh = f.Get(id);
        GeometrySelection faces, edges;
        for (const auto face : mesh.faces())
            if (mesh.FaceOrdinal(face) % 3u == 0u) faces.Faces.push_back(*face);
        for (uint32_t e = 0u; e < mesh.EdgeCount(); e += 3u) edges.Edges.push_back(*mesh.EdgeAt(e));
        mtl::ComputeChain chain{meshes.BufferContext()};
        const SharpnessOperationTarget sharp_faces{id, faces}, sharp_edges{id, edges};
        ExecuteGeometrySharpness(f.Scene, chain, sharp_faces, EditSharpnessOperation::SetSelectedFaces, true);
        ExecuteGeometrySharpness(f.Scene, chain, sharp_edges, EditSharpnessOperation::SetSelectedEdges, true);
    }
    f.Audit();
    const std::array<std::array<AttributeValue, 4>, 4> defaults{{
        {},
        {Bits(EdgeFloat(-1)), Bits(EdgeVector(-1)), Bits(int32_t{-1}), {}},
        {Bits(FaceFloat(0)), Bits(FaceVector(0)), {}, {}},
        {Bits(1.f), Bits(vec3{0.f, 0.f, 1.f}), Bits(int32_t{1}), {}},
    }};
    for (uint32_t d = 0u; d < 4u; ++d)
        for (uint32_t k = 0u; k < 4u; ++k) expect(fatal(meshes.AddAttribute(id, AttributeDomains[d], AttributeKinds[k], AttributeNames[d][k], defaults[d][k]).has_value()));
    const auto &a = meshes.Arenas();
    const auto &record = meshes.Get(id);
    // Dense handles start at zero and addresses at the domain offset.
    const auto vertices = a.Vertices.Dense(record.Vertices), edges = a.EdgeHalfedges.Dense(record.EdgeData), faces = a.FaceTriangles.Dense(record.FaceData), corners = a.FaceCorners.Dense(record.FaceCorners);
    Fill<float>(meshes, id, "vertex_float", vertices.Count, [&](uint32_t v) { return a.Morph.Get(record.Morph, v).NormalDelta.x; });
    Fill<vec3>(meshes, id, "vertex_vec3", vertices.Count, [&](uint32_t v) { return a.Morph.Get(record.Morph, v).PositionDelta; });
    Fill<int32_t>(meshes, id, "vertex_int", vertices.Count, [&](uint32_t v) { return int32_t(a.Skin.Get(record.Skin, v).Joints.x); });
    Fill<bool>(meshes, id, "vertex_bool", vertices.Count, [&](uint32_t v) { return a.Skin.Get(record.Skin, v).Joints.y != 0u; });
    const auto edge_value = [&](uint32_t e) { return int32_t(e) + (meshes.SharpEdges(id).GetOr(e) ? 1000 : 0); };
    std::set<int32_t> edge_values;
    for (uint32_t e = 0u; e < edges.Count; ++e) edge_values.insert(edge_value(e));
    Fill<float>(meshes, id, "edge_float", edges.Count, [&](uint32_t e) { return EdgeFloat(edge_value(e)); });
    Fill<vec3>(meshes, id, "edge_vec3", edges.Count, [&](uint32_t e) { return EdgeVector(edge_value(e)); });
    Fill<int32_t>(meshes, id, "edge_int", edges.Count, edge_value);
    Fill<bool>(meshes, id, "edge_bool", edges.Count, [&](uint32_t e) { return meshes.SharpEdges(id).GetOr(e); });
    const auto primitive = [&](uint32_t face) { return int32_t(meshes.FacePrimitives(id).GetOr(face)); };
    Fill<float>(meshes, id, "face_float", faces.Count, [&](uint32_t face) { return FaceFloat(primitive(face)); });
    Fill<vec3>(meshes, id, "face_vec3", faces.Count, [&](uint32_t face) { return FaceVector(primitive(face)); });
    Fill<int32_t>(meshes, id, "face_int", faces.Count, primitive);
    Fill<bool>(meshes, id, "face_bool", faces.Count, [&](uint32_t face) { return meshes.SharpFaces(id).GetOr(face); });
    const auto uv = [uvs = test::Texcoords(meshes, id)](uint32_t h) { return uvs[h]; };
    const auto color = [&](uint32_t h) { return test::ColorAt(meshes, id, h); };
    Fill<float>(meshes, id, "corner_float", corners.Count, [&](uint32_t h) { return color(h).y; });
    Fill<vec3>(meshes, id, "corner_vec3", corners.Count, [&](uint32_t h) { return vec3{uv(h).x, uv(h).y, color(h).x}; });
    Fill<int32_t>(meshes, id, "corner_int", corners.Count, [&](uint32_t h) { return int32_t(color(h).z); });
    Fill<bool>(meshes, id, "corner_bool", corners.Count, [&](uint32_t h) { return color(h).z >= 1000.f; });
    return {id, std::move(edge_values)};
}

// Check face integers against the source because copies renumber primitives.
void CheckAttributed(const MeshStore &meshes, uint32_t id, const std::set<int32_t> &edge_values, uint32_t face_count, bool copied) {
    const auto &a = meshes.Arenas();
    const auto &record = meshes.Get(id);
    const auto views = [&](uint32_t d) {
        const auto find = [&](uint32_t k) { return meshes.FindAttribute(id, AttributeNames[d][k]); };
        return std::tuple{meshes.AttributeView<float>(find(0u)), meshes.AttributeView<vec3>(find(1u)), meshes.AttributeView<int32_t>(find(2u)), meshes.AttributeView<bool>(find(3u))};
    };
    const auto [vf, vv, vi, vb] = views(0u);
    a.Vertices.ForEach(record.Vertices, [&](ElementHandle handle, uint32_t) {
        const auto v = handle.Value;
        const auto morph = a.Morph.Get(record.Morph, v, 0u, record.MorphTargetCount);
        const auto skin = a.Skin.Get(record.Skin, v);
        expect(vf[v] == morph.NormalDelta.x);
        expect(vv[v] == morph.PositionDelta);
        expect(vi[v] == int32_t(skin.Joints.x));
        expect(vb[v] == (skin.Joints.y != 0u));
    });
    const auto [ef, ev, ei, eb] = views(1u);
    a.EdgeHalfedges.ForEach(record.EdgeData, [&](ElementHandle handle, uint32_t) {
        const auto e = handle.Value;
        const auto value = ei[e];
        const bool sharp = meshes.SharpEdges(id).GetOr(e);
        expect(edge_values.contains(value) || value == -1) << "edge" << e << "holds" << value;
        expect((value >= 1000) == sharp);
        expect(eb[e] == sharp);
        expect(ef[e] == EdgeFloat(value));
        expect(ev[e] == EdgeVector(value));
    });
    const auto primitives = meshes.FacePrimitives(id);
    const auto [ff, fv, fi, fb] = views(2u);
    a.FaceTriangles.ForEach(record.FaceData, [&](ElementHandle handle, uint32_t) {
        const auto face = handle.Value;
        const auto value = fi[face];
        if (copied) expect(value >= 0 && uint32_t(value) < face_count);
        else expect(value == int32_t(primitives.GetOr(face))) << "face" << face << "int" << value << "primitive" << primitives.GetOr(face);
        expect(ff[face] == FaceFloat(value)) << "face" << face << "int" << value << "float" << ff[face];
        expect(fv[face] == FaceVector(value));
        expect(fb[face] == meshes.SharpFaces(id).GetOr(face));
    });
    const auto [cf, cv, ci, cb] = views(3u);
    const auto uvs = test::Texcoords(meshes, id);
    const auto blue = [](float value) { return std::ranges::contains(Blues, value); };
    a.FaceCorners.ForEach(record.FaceCorners, [&](ElementHandle handle, uint32_t) {
        const auto h = handle.Value;
        const auto uv = uvs[h];
        const auto color = test::ColorAt(meshes, id, h);
        expect(cf[h] == color.y);
        expect(cv[h] == vec3{uv.x, uv.y, color.x});
        expect(blue(float(ci[h])));
        if (blue(color.z)) expect(ci[h] == int32_t(color.z));
        expect(cb[h] == (ci[h] >= 1000));
    });
}

GeometrySelection FaceSelection(const Mesh &mesh, std::vector<uint32_t> faces) {
    std::set<uint32_t> vertices;
    for (const auto face : faces) {
        for (const auto v : test::FaceVertices(mesh, he::FH{face})) vertices.insert(*v);
    }
    auto selection = test::SelectionWhere(mesh, [&](he::VH v) { return vertices.contains(*v); });
    selection.Faces = std::move(faces);
    return selection;
}
// A space omits the corresponding grid cell.
MeshData Grid(uint32_t side, std::string_view squares) {
    const auto plane = primitive::CreateMesh(primitive::Plane{.Subdivisions = {side, side}}).Data;
    MeshData grid{plane.Positions};
    for (uint32_t i = 0u; i < squares.size(); ++i)
        if (squares[i] != ' ') grid.AddFace(plane.Face(i));
    return grid;
}

// Every seventh scale has a zero.
SplatSource RandomSplats(uint32_t count, uint32_t harmonic_count, std::mt19937 &random) {
    std::normal_distribution<float> normal;
    const auto vector = [&] { return vec3{normal(random), normal(random), normal(random)}; };
    std::vector<vec3> positions(count), scales(count), harmonics(count * harmonic_count);
    std::vector<quat> rotations(count);
    for (uint32_t i = 0u; i < count; ++i) {
        positions[i] = vector();
        rotations[i] = {normal(random), normal(random), normal(random), normal(random)};
        const auto size = vector();
        scales[i] = {std::exp(size.x), std::exp(size.y), i % 7u ? std::exp(size.z) : 0.f};
    }
    for (auto &v : harmonics) v = vector();
    const auto read_from = [](auto values) { return [values = std::move(values)](uint32_t i) { return values[i]; }; };
    return {
        .Count = count,
        .HarmonicCount = harmonic_count,
        .Position = read_from(std::move(positions)),
        .Rotation = read_from(std::move(rotations)),
        .Scale = read_from(std::move(scales)),
        .Harmonics = [values = std::move(harmonics)](uint32_t i, std::span<vec3> read) { std::copy_n(&values[i * read.size()], read.size(), read.begin()); },
    };
}
} // namespace

void RegisterManifoldOracleTests();
void RegisterSubdivisionOracleTests();
void RegisterGeometryOperationsTests() {
    "adjacent triangles of an icosphere share their vertices at every level"_test = [] {
        for (uint32_t level = 0u; level <= 8u; ++level) expect(primitive::CreateMesh(primitive::IcoSphere{.Subdivisions = level}).Data.Positions.size() == (10u << 2u * level) + 2u);
    };

    "simplify toward a ratio keeps that fraction of the triangles"_test = [] {
        GeometryFixture f;
        const auto id = f.Create(primitive::CreateMesh(primitive::IcoSphere{.Subdivisions = 2}).Data);
        const auto triangles = [&] {
            uint32_t count = 0u;
            for (const auto face : f.Get(id).faces()) count += test::Valence(f.Get(id), face) - 2u;
            return count;
        };
        const auto before = triangles();
        expect(SimplifyGeometry(f.Scene, id, AllHandles(f.Get(id)), 0.f, .5f, [&](const MeshTopologyTask &task) { f.Run(task); })) << "collapsed";
        const auto after = triangles();
        expect(after <= before / 2u && after >= before / 2u - 8u) << "triangles" << after << "of" << before;
        expect(f.Get(id).HasClosedSurface()) << "closed";
    };
    "topology operators preserve unselected vertices and agree on masks and lists"_test = [] {
        GeometryFixture f;
        MaskWriter masks{f.Buffers};
        const auto patchwork = f.Get(f.Create(Patchwork()));
        expect(::test::TriangulatesLikeManifold(patchwork, patchwork.FaceAt(11u)));
        for (auto polygon : ::test::TriangulationPolygons()) {
            const auto id = f.Create(std::move(polygon));
            expect(::test::TriangulatesLikeManifold(f.Get(id), f.Get(id).FaceAt(0u)));
            const PositionOperationTarget moving{.StoreId = id, .Selection = GeometrySelection{.Vertices = AllHandles(f.Get(id)).Vertices}};
            ExecuteGeometryPositions(f.Scene, moving, PositionEditOp::Transform, 1.f, 1u, {.Transform = PositionTransform{.Delta = {.P = {3.f, -1.f, 2.f}, .R = quat{.9238795f, .3826834f, 0.f, 0.f}, .S = {1.f, 2.5f, .6f}}}});
            expect(::test::TriangulatesLikeManifold(f.Get(id), f.Get(id).FaceAt(0u)));
            f.Run({.SourceId = id, .Op = MeshTopologyOp::FlipNormals, .Flags = TopologyFlagSelectAll});
            expect(::test::TriangulatesLikeManifold(f.Get(id), f.Get(id).FaceAt(0u)));
        }
        for (const auto &c : TopologyCases) {
            boost::ut::test(std::string{c.Name}) = [&] {
                const auto listed_id = f.Create(Patchwork()), masked_id = f.Create(Patchwork());
                const auto source = f.Get(listed_id);
                const auto selected = Region(source);
                auto untouched = AllHandles(source).Vertices;
                std::erase_if(untouched, [&](uint32_t v) { return std::ranges::binary_search(selected.Vertices, v); });
                const auto positions = Shapes(source, Element::Vertex, untouched);
                auto listed = PlanCase(c, f.Scene, source);
                auto masked = PlanCase(c, f.Scene, f.Get(masked_id));
                expect(fatal(listed.has_value() && masked.has_value()));
                PublishStoreSelection(*listed);
                PublishStoreSelection(*masked);
                masked->Selection = masks.Write(f.Store(), masked_id, std::get<GeometrySelection>(masked->Selection));
                const auto listed_run = RunDiff(f, *listed);
                const auto masked_run = RunDiff(f, *masked);
                const auto by_list = Describe(f.Store(), listed_id, listed_run);
                const auto by_masks = Describe(f.Store(), masked_id, masked_run);
                expect(by_list.Changed);
                expect(by_list == by_masks);
                const auto listed_result = f.Get(listed_run.first.GeometryId), masked_result = f.Get(masked_run.first.GeometryId);
                for (const auto element : {Element::Vertex, Element::Edge, Element::Face}) {
                    const auto stored = [&](const Mesh &result) {
                        std::vector<uint32_t> handles;
                        const auto bits = f.Store().GetSelectedElements(result.GetStoreId(), element).Bits;
                        for (uint32_t h = 0u; h < bits.size() * 32u; ++h)
                            if (bits[h / 32u] >> (h % 32u) & 1u) handles.push_back(h);
                        return Shapes(result, element, handles);
                    };
                    expect(std::ranges::equal(stored(listed_result), stored(masked_result))) << "element" << uint32_t(element);
                }
                if (listed->Op != MeshTopologyOp::KeepSelectedFaces)
                    expect(std::ranges::all_of(positions, [&](const auto &point) { return std::ranges::contains(by_list.Elements[6], point); }));
                expect(!f.Store().Get(listed_result.GetStoreId()).MeshletData);
                if (c.Holds) expect(c.Holds(listed_result));
            };
        }
    };
    "named attributes carry through topology operators on every domain"_test = [] {
        GeometryFixture f;
        const auto carry = [&](std::string_view name, MeshData shape, auto &&plan) {
            boost::ut::test(std::string{name}) = [&] {
                const auto [id, edge_values] = CreateAttributed(f, std::move(shape));
                const auto face_count = f.Get(id).FaceCount();
                CheckAttributed(f.Store(), id, edge_values, face_count, false);
                const auto task = plan(id);
                expect(fatal(task.has_value()));
                const auto result = f.Run(*task);
                expect(result.Changed);
                CheckAttributed(f.Store(), result.GeometryId, edge_values, face_count, result.GeometryId != id);
            };
        };
        // New hull faces inherit a source primitive but use default attributes.
        for (const auto &c : TopologyCases)
            if (c.Task.Op != MeshTopologyOp::AddPrimitives) carry(c.Name, Patchwork(), [&](uint32_t id) { return PlanCase(c, f.Scene, f.Get(id)); });
        carry("Boolean", primitive::CreateMesh(primitive::Cube{}).Data, [&](uint32_t id) {
            auto box = primitive::CreateMesh(primitive::Cube{}).Data;
            for (auto &p : box.Positions) p += vec3{1.f};
            const auto second = f.Create(std::move(box));
            return BooleanTask(f.Get(id), f.Get(second), BooleanOperation::Union, mat3{1.f}, vec3{0.f});
        });
    };
    "named attributes clone independently and release their payloads"_test = [] {
        GeometryFixture f;
        auto &meshes = f.Store();
        const auto id = f.Create(UnitQuad());
        expect(meshes.AddAttribute(id, AttributeDomain::Vertex, AttributeType::Float, "") == std::unexpected{MeshStore::AttributeError::InvalidName});
        expect(meshes.AddAttribute(id, AttributeDomain::Vertex, AttributeType::Float, std::string(64u, 'x')) == std::unexpected{MeshStore::AttributeError::InvalidName});
        const auto weight = meshes.AddAttribute(id, AttributeDomain::Vertex, AttributeType::Float, "weight");
        expect(fatal(weight.has_value()));
        expect(meshes.AddAttribute(id, AttributeDomain::Face, AttributeType::Int, "weight") == std::unexpected{MeshStore::AttributeError::Duplicate});
        const std::array values{1.f, 2.f, 3.f, 4.f};
        meshes.SetAttribute<float>(*weight, 0u, values);
        CloneCopies copies;
        const auto clone = meshes.CloneMeshes(copies, std::array{id}, true).front();
        {
            mtl::ComputeChain chain{meshes.BufferContext()};
            copies.Encode(chain, GetMeshPipelines(f.Scene));
            chain.Submit();
        }
        f.Audit();
        const auto copy = meshes.FindAttribute(clone, "weight");
        expect(fatal(copy != InvalidOffset && copy != *weight));
        for (uint32_t i = 0u; i < 4u; ++i) expect(meshes.AttributeView<float>(copy)[i] == values[i]);
        const std::array changed{9.f, 9.f, 9.f, 9.f};
        meshes.SetAttribute<float>(copy, 0u, changed);
        for (uint32_t i = 0u; i < 4u; ++i) {
            expect(meshes.AttributeView<float>(*weight)[i] == values[i]);
            expect(meshes.AttributeView<float>(copy)[i] == 9.f);
        }
        const auto released = meshes.GetAttribute(copy).Values;
        expect(released.Count == 1u);
        meshes.Release(clone);
        f.Audit();
        const auto again = meshes.AddAttribute(id, AttributeDomain::Vertex, AttributeType::Float, "again");
        expect(fatal(again.has_value()));
        expect(meshes.GetAttribute(*again).Values.Offset == released.Offset);
        meshes.ReleaseAttribute(*again);
        expect(meshes.FindAttribute(id, "again") == InvalidOffset);
        expect(meshes.FindAttribute(id, "weight") == *weight);
    };
    "a concatenation gives every copy its part's morph targets, skin and placed positions"_test = [] {
        GeometryFixture f;
        auto &meshes = f.Store();
        const auto &a = meshes.Arenas();
        // Encode shape, target and vertex identities in two morph targets and a skin.
        const auto deformed = [&](MeshData data, uint32_t shape) {
            const auto count = uint32_t(data.Positions.size());
            MeshSource source{.Data = std::move(data)};
            ArmatureDeformData deform;
            MorphTargetData morph{.TargetCount = 2u, .DefaultWeights = {0.f, 0.f}};
            for (uint32_t t = 0u; t < 2u; ++t) {
                for (uint32_t i = 0u; i < count; ++i) {
                    morph.PositionDeltas.push_back({float(shape), float(t), float(i)});
                    morph.NormalDeltas.push_back({float(i), -float(shape), float(t) + .5f});
                }
            }
            for (uint32_t i = 0u; i < count; ++i) {
                deform.Joints.push_back({shape, i, i % 7u, 1u});
                deform.Weights.push_back({.5f, .25f, .125f, .125f});
            }
            source.Deform = std::move(deform);
            source.Morph = std::move(morph);
            return f.Create(std::move(source));
        };
        // Use 762 vertices across three blocks and 101 vertices whose third copy crosses a block boundary.
        const auto large = deformed(primitive::CreateMesh(primitive::UVSphere{.Slices = 40, .Stacks = 20}).Data, 1u);
        const auto small = deformed(primitive::CreateMesh(primitive::UVSphere{.Slices = 11, .Stacks = 10}).Data, 2u);
        // Power-of-two scales keep each placed position exact.
        const std::array<Transform, 3> transforms{{{.P = {3.f, 0.f, 0.f}, .S = {2.f, .5f, 1.f}}, {.P = {0.f, -1.f, .25f}}, {.P = {-2.f, 4.f, 1.f}, .S = {4.f, 4.f, .25f}}}};
        mtl::ComputeChain chain{meshes.BufferContext()};
        const std::vector<ConcatPart> parts{{large}, {small, 3u, chain.Upload(std::as_bytes(std::span{transforms}))}, {large, 2u}};
        const auto id = meshes.Concatenate(f.Scene, chain, std::span{&parts, 1u}).front();
        chain.Submit();
        f.Audit();
        const auto &record = meshes.Get(id);
        expect(fatal(record.MorphTargetCount == 2u));
        const auto position = [&](uint32_t store, uint32_t handle) { return f.Get(store).VertexValues()[handle].Position; };
        uint32_t first = 0u, total = 0u;
        for (const auto &part : parts) {
            const auto &source = meshes.Get(part.StoreId);
            const auto bound = a.Vertices.LiveBound(source.Vertices);
            for (uint32_t c = 0u; c < part.Copies; ++c) {
                a.Vertices.ForEach(source.Vertices, [&](ElementHandle handle, uint32_t) {
                    const auto h = handle.Value, copy = first + c * bound + h;
                    expect(fatal(a.Vertices.Contains(record.Vertices, ElementHandle{copy})));
                    const auto p = position(part.StoreId, h);
                    const auto &t = transforms[c];
                    expect(position(id, copy) == (part.Transforms.Slot == InvalidSlot ? p : t.P + t.S * p)) << "copy" << c << "of" << part.StoreId << "vertex" << h;
                    for (uint32_t e = 0u; e < 2u; ++e) {
                        const auto morph = a.Morph.Get(record.Morph, copy, e, 2u), from = a.Morph.Get(source.Morph, h, e, 2u);
                        expect(morph.PositionDelta == from.PositionDelta && morph.NormalDelta == from.NormalDelta) << "copy" << c << "of" << part.StoreId << "vertex" << h << "target" << e;
                    }
                    const auto skin = a.Skin.Get(record.Skin, copy), from = a.Skin.Get(source.Skin, h);
                    expect(skin.Joints == from.Joints && skin.Weights == from.Weights);
                    ++total;
                });
            }
            first += bound * part.Copies;
        }
        expect(record.Vertices.Count == total);
        expect(total == 762u * 3u + 101u * 3u);
    };
    "an edit or a placement of splats transforms each one's ellipsoid and the directions of its colors"_test = [] {
        GeometryFixture f;
        auto &meshes = f.Store();
        std::mt19937 random{7u};
        std::normal_distribution<float> normal;
        const auto unit = [&] { return Normalize(vec3{normal(random), normal(random), normal(random)}); };
        const auto turn = [&] { return AngleAxis(3.f * normal(random), unit()); };
        constexpr uint32_t Count = 300u;
        const auto create = [&] { return f.Create(SplatCloud(RandomSplats(Count, MaxHarmonics, random))); };
        struct Splat {
            mat3 Covariance;
            std::array<vec3, MaxHarmonics> Harmonics;
            vec3 Color(vec3 direction) const {
                const auto weights = HarmonicsAt(direction.x, direction.y, direction.z);
                vec3 color{};
                for (uint32_t k = 0u; k < MaxHarmonics; ++k) color += weights[k] * Harmonics[k];
                return color;
            }
        };
        const auto splat = [&](uint32_t id, uint32_t i) {
            const auto value = [&]<class T>(std::string_view name, T) { return meshes.AttributeView<T>(meshes.FindAttribute(id, name))[i]; };
            const auto r = ToMat3(std::bit_cast<quat>(value(RotationName, vec4{})));
            const auto s = value(ScaleName, vec3{});
            const mat3 axes{r[0] * s.x, r[1] * s.y, r[2] * s.z};
            Splat result{.Covariance = axes * Transpose(axes)};
            for (uint32_t k = 0u; k < MaxHarmonics; ++k) result.Harmonics[k] = value(HarmonicName(k), vec3{});
            return result;
        };
        const auto check = [&](const Splat &from, const Splat &to, const mat3 &linear, const mat3 &orthogonal) {
            const auto expected = linear * from.Covariance * Transpose(linear);
            const auto size = Length(expected[0]) + Length(expected[1]) + Length(expected[2]);
            for (uint32_t c = 0u; c < 3u; ++c) expect(Length(to.Covariance[c] - expected[c]) <= 3e-6f * size);
            const auto direction = unit();
            expect(Length(to.Color(orthogonal * direction) - from.Color(direction)) < 2e-5f);
        };
        const auto linear = [](const Transform &t, vec3 scale) {
            const auto r = ToMat3(t.R);
            return mat3{r[0] * scale.x, r[1] * scale.y, r[2] * scale.z};
        };
        const auto signs = [](vec3 s) { return vec3{std::copysign(1.f, s.x), std::copysign(1.f, s.y), std::copysign(1.f, s.z)}; };
        const std::array<Transform, 5> transforms{{{.R = turn()}, {.S = vec3{3.f}}, {.P = unit(), .R = turn(), .S = {.2f, 1.f, 4.f}}, {.R = turn(), .S = {1.f, -2.f, .5f}}, {.R = turn(), .S = {1.f, 0.f, 1.f}}}};
        for (const auto &t : transforms) {
            for (const bool every : {false, true}) {
                const auto id = create();
                const auto before = std::views::iota(0u, Count) | std::views::transform([&](uint32_t i) { return splat(id, i); }) | std::ranges::to<std::vector>();
                const auto axes = ToMat3(turn());
                const auto mirror = every ? unit() : vec3{};
                const mat3 frame{2.f * axes[0], 2.f * axes[1], 2.f * axes[2]};
                const mat3 reflection{vec3{1, 0, 0} - 2.f * mirror.x * mirror, vec3{0, 1, 0} - 2.f * mirror.y * mirror, vec3{0, 0, 1} - 2.f * mirror.z * mirror};
                PositionOperationTarget target{.StoreId = id, .World = {frame, unit()}, .Every = every};
                if (!every) target.Selection = GeometrySelection{.Vertices = std::views::iota(100u, 270u) | std::ranges::to<std::vector>()};
                expect(ExecuteGeometryPositions(f.Scene, target, PositionEditOp::Transform, 1.f, 1u, {.Transform = PositionTransform{.Delta = t, .Mirror = mirror}}).has_value());
                const auto local = [&](const mat3 &m) { return Inverse(frame) * m * reflection * frame; };
                for (uint32_t i = 0u; i < Count; ++i) {
                    if (every || (i >= 100u && i < 270u)) check(before[i], splat(id, i), local(linear(t, t.S)), local(linear(t, signs(t.S))));
                    else expect(splat(id, i).Harmonics == before[i].Harmonics);
                }
            }
        }
        const auto source = create();
        mtl::ComputeChain chain{meshes.BufferContext()};
        const std::vector<ConcatPart> parts{{source}, {source, uint32_t(transforms.size()), chain.Upload(std::as_bytes(std::span{transforms}))}};
        const auto id = meshes.Concatenate(f.Scene, chain, std::span{&parts, 1u}).front();
        chain.Submit();
        const auto bound = meshes.Arenas().Vertices.LiveBound(meshes.Get(source).Vertices);
        for (uint32_t c = 0u; c <= transforms.size(); ++c) {
            const auto t = c ? transforms[c - 1u] : Transform{};
            for (uint32_t i = 0u; i < Count; ++i) check(splat(source, i), splat(id, c * bound + i), linear(t, t.S), linear(t, signs(t.S)));
        }
    };
    "a written splat cloud reads back with its harmonics of any degree and its other attributes"_test = [] {
        std::mt19937 random{7u};
        std::normal_distribution<float> normal;
        const TestDir dir{"mesheditor-splat-write"};
        constexpr uint32_t Count = 300u;
        for (const uint32_t harmonic_count : {1u, 4u, 9u, 16u}) {
            auto source = RandomSplats(Count, harmonic_count, random);
            source.Opacity = [](uint32_t i) { return i % 5u ? float(i) / Count : float(i % 2u); };
            std::vector<uint32_t> parts(2u * Count);
            for (auto &part : parts) part = std::bit_cast<uint32_t>(normal(random));
            source.Attributes = {{AttributeNameOf("view"), AttributeType::Int, std::views::iota(0u, Count) | std::ranges::to<std::vector>()}, {AttributeNameOf("two parts"), AttributeType::Vec2, parts}};
            const auto file = dir.Path / "splats.ply";
            expect(fatal(WriteSplatPly(file, source)));
            const auto read = ReadMeshFile(file);
            expect(fatal(read.has_value() && read->Mesh.Positions.size() == Count));
            const auto value = [&]<class T>(std::string_view name, uint32_t i, T) {
                const auto found = std::ranges::find(read->Attrs.Custom, name, [](const auto &a) { return NameView(a.Name); });
                expect(fatal(found != read->Attrs.Custom.end() && found->Type == AttributeTypeOf<T>)) << name;
                T result;
                std::memcpy(&result, &found->Words[i * sizeof(T) / sizeof(uint32_t)], sizeof(T));
                return result;
            };
            expect(read->Attrs.Custom.size() == 6u + harmonic_count);
            for (uint32_t i = 0u; i < Count; ++i) {
                const auto splat = uint32_t(value("view", i, int32_t{}));
                std::vector<vec3> harmonics(harmonic_count);
                source.Harmonics(splat, harmonics);
                expect(read->Mesh.Positions[i] == source.Position(splat));
                expect(Length(value(ScaleName, i, vec3{}) - source.Scale(splat)) <= 1e-6f * Length(source.Scale(splat)));
                expect(std::abs(value(OpacityName, i, float{}) - source.Opacity(splat)) <= 1e-6f);
                expect(std::abs(Dot(std::bit_cast<quat>(value(RotationName, i, vec4{})), Normalize(source.Rotation(splat)))) >= 1.f - 1e-6f);
                for (uint32_t k = 0u; k < harmonic_count; ++k) expect(value(HarmonicName(k), i, vec3{}) == harmonics[k]);
                for (uint32_t c = 0u; c < 2u; ++c) expect(value(c ? "two_parts_1" : "two_parts_0", i, float{}) == std::bit_cast<float>(parts[2u * splat + c]));
            }
            source.Flags = SplatLinear;
            expect(!WriteSplatPly(file, source));
        }
    };
    "appending in place gives the same record as joining into a new one"_test = [] {
        GeometryFixture f;
        auto &meshes = f.Store();
        // Leave gaps in live handles across several blocks.
        const auto gapped = [&](uint32_t id) {
            f.Run({.SourceId = id, .Op = MeshTopologyOp::DeleteVertices, .Selection = GeometrySelection{.Vertices = {5u, 6u, 300u, 301u, 302u, 700u}}});
            return id;
        };
        const auto sphere = primitive::CreateMesh(primitive::UVSphere{.Slices = 40, .Stacks = 20}).Data;
        const auto marked = f.Create(primitive::CreateMesh(primitive::Cube{}).Data);
        expect(fatal(meshes.AddAttribute(marked, AttributeDomain::Edge, AttributeType::Bool, "marked", Bits(true)).has_value()));
        MeshData wire{std::vector<vec3>{{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {2.f, 1.f, 0.f}}};
        wire.Edges = {{0u, 1u}, {1u, 2u}};
        const std::array sources{
            CreateAttributed(f, Patchwork()).first,
            gapped(CreateAttributed(f, sphere).first),
            gapped(f.Create(sphere)),
            f.Create(std::move(wire)),
            marked,
        };
        const auto join = [&](const std::vector<ConcatPart> &parts, bool append) {
            mtl::ComputeChain chain{meshes.BufferContext()};
            const auto id = meshes.Concatenate(f.Scene, chain, std::span{&parts, 1u}, append).front();
            chain.Submit();
            f.Audit();
            return id;
        };
        const auto &a = meshes.Arenas();
        uint32_t sectors = 0u;
        for (const auto destination : sources) {
            for (const auto second : sources) {
                for (const auto third : sources) {
                    const auto joined = join({{destination}, {second}, {third}}, false);
                    const auto record = CloneRecord(f.Scene, destination);
                    // Append once for both parts and once for each part.
                    const auto apart = CloneRecord(f.Scene, destination);
                    expect(join({{record}, {second}, {third}}, true) == record);
                    expect(join({{apart}, {second}}, true) == apart);
                    expect(join({{apart}, {third}}, true) == apart);
                    expect(meshes.CanonicalHash(record) == meshes.CanonicalHash(joined)) << "parts" << destination << second << third;
                    expect(meshes.CanonicalHash(apart) == meshes.CanonicalHash(joined)) << "separate parts" << destination << second << third;
                    // Each part keeps the normals of its corner sectors.
                    uint32_t first = 0u;
                    for (const auto part : {destination, second, third}) {
                        const auto &to = meshes.Get(joined), &from = meshes.Get(part);
                        if (from.CornerSectors.Count) {
                            a.FaceCorners.ForEach(from.FaceCorners, [&](ElementHandle h, uint32_t) {
                                const auto root = a.CornerSectors.Get(from.CornerSectors, h.Value);
                                if (root == InvalidOffset) return;
                                expect(fatal(a.CornerSectors.Get(to.CornerSectors, first + h.Value) == first + root));
                                expect(fatal(a.NormalSectors.Get(to.NormalSectors, first + root).Normal == a.NormalSectors.Get(from.NormalSectors, root).Normal));
                                ++sectors;
                            });
                        }
                        first += a.FaceCorners.LiveBound(from.FaceCorners);
                    }
                    meshes.Release(std::array{joined, record, apart});
                    f.Audit();
                }
            }
        }
        expect(sectors > 0u);
    };
    "position edits agree for lists, masks and every live handle"_test = [] {
        GeometryFixture f;
        MaskWriter masks{f.Buffers};
        // Leave gaps in live handles across several blocks.
        const auto create = [&] {
            const auto id = f.Create(primitive::CreateMesh(primitive::UVSphere{.Slices = 40, .Stacks = 20}).Data);
            f.Run({.SourceId = id, .Op = MeshTopologyOp::DeleteVertices, .Selection = GeometrySelection{.Vertices = {5u, 6u, 300u, 301u, 302u, 700u}}});
            return id;
        };
        const auto normals = [&](uint32_t id) {
            const auto handles = AllHandles(f.Get(id));
            std::vector<std::array<int64_t, 3>> keys;
            for (const auto normal : VertexNormals(f.Store(), id, handles.Vertices)) keys.push_back(Key(normal));
            for (const auto normal : FaceNormals(f.Store(), id, handles.Faces)) keys.push_back(Key(normal));
            return keys;
        };
        struct PositionCase {
            std::string_view Name;
            PositionEditOp Op;
            float Factor;
            PositionOperationOptions Options;
        };
        const std::array<PositionCase, 7> positions{{
            {"Smooth", PositionEditOp::Smooth, .5f, {}},
            {"PushPull", PositionEditOp::PushPull, .25f, {.Center = {0.f, 0.f, 2.f}}},
            {"Flatten", PositionEditOp::Copy, 1.f, {}},
            {"Circularize", PositionEditOp::Copy, 1.f, {.Circle = PositionCircle{}}},
            {"ShrinkFatten", PositionEditOp::ShrinkFatten, .1f, {.Flags = PositionEditSelectedFaceNormals}},
            {"Warp", PositionEditOp::Warp, 1.f, {.Warp = PositionWarp{}}},
            {"VertexSlide", PositionEditOp::VertexSlide, .5f, {.Slide = PositionSlide{}}},
        }};
        const auto excluded = [](const Mesh &mesh) {
            GeometrySelection result;
            for (const auto face : mesh.faces())
                if (test::Valence(mesh, face) == 3u) result.Faces.push_back(*face);
            return result;
        };
        for (const auto &c : positions) {
            for (const bool every : {false, true}) {
                if (every && (c.Op == PositionEditOp::Copy || c.Op == PositionEditOp::VertexSlide)) continue;
                const auto make = [&] { return every ? create() : f.Create(Patchwork()); };
                const auto a = make(), b = make();
                const auto selection = every ? AllHandles(f.Get(a)) : Region(f.Get(a));
                const auto omit = every ? GeometrySelection{} : excluded(f.Get(a));
                const auto ref = every ? InvalidOffset : selection.Vertices[4];
                const PositionOperationTarget listed{.StoreId = a, .Selection = selection, .Excluded = omit, .Reference = ref};
                PositionOperationTarget other{.StoreId = b, .Reference = ref, .Every = every};
                if (!every) {
                    other.Selection = masks.Write(f.Store(), b, selection);
                    other.Excluded = masks.Write(f.Store(), b, omit);
                }
                const auto before = Points(f.Get(a));
                const auto edit = [&](const PositionOperationTarget &target) { return ExecuteGeometryPositions(f.Scene, target, c.Op, c.Factor, 1u, c.Options); };
                const auto left = edit(listed), right = edit(other);
                f.Audit();
                expect(left.has_value() == right.has_value() && (!every || left.has_value())) << c.Name << every;
                expect(!std::ranges::equal(Points(f.Get(a)), before)) << c.Name << every;
                expect(std::ranges::equal(Points(f.Get(a)), Points(f.Get(b)))) << c.Name << every;
                expect(std::ranges::equal(normals(a), normals(b))) << c.Name << every;
            }
        }
    };
    "a placing operator's exported directions place its vertices exactly as the operator does"_test = [] {
        GeometryFixture f;
        // Both forms clear corner tangents on faces incident to moved vertices.
        const auto with_tangents = [](MeshSource source) {
            std::vector<vec4> tangents;
            for (uint32_t v = 0u; v < source.Data.Positions.size(); ++v) tangents.push_back({float(v % 7u) - 3.f, float(v % 5u) - 2.f, 1.f, 1.f});
            test::AddTangents(source.Attrs, tangents);
            return source;
        };
        const std::array<std::pair<std::string_view, MeshSource>, 4> shapes{{
            {"UVSphere", primitive::CreateMesh(primitive::UVSphere{.Slices = 12, .Stacks = 6})},
            {"Cube", primitive::CreateMesh(primitive::Cube{})},
            {"UVSphere with tangents", with_tangents(primitive::CreateMesh(primitive::UVSphere{.Slices = 12, .Stacks = 6}))},
            {"Cube with tangents", with_tangents(primitive::CreateMesh(primitive::Cube{}))},
        }};
        for (const auto &[shape_name, source] : shapes) {
            for (const auto &c : PlacingCases) {
                for (const auto [first, second] : c.Scalars) {
                    boost::ut::test(std::format("{} {} {} {}", shape_name, c.Name, first, second)) = [&] {
                        const auto placed = f.Create(source);
                        const auto task = TaskOf(c, placed, first, second, test::SelectionWhere(f.Get(placed), [&](he::VH v) { return test::Position(f.Get(placed), v).x > 0.f; }));
                        f.Run(task);
                        const auto a = ExactShapeOf(f.Store(), placed);
                        const auto exported = f.Create(source);
                        const bool moves = first != 0.f || (IsInset(c) && second != 0.f);
                        auto zero = TaskOf(c, exported, 0.f, 0.f, std::get<GeometrySelection>(task.Selection));
                        if (moves) zero.Flags |= TopologyFlagPlacedMove;
                        zero.Places = true;
                        f.Run(zero);
                        const auto placed_vertices = PlacedVertices(f.Store(), exported);
                        expect(fatal(!placed_vertices.empty()));
                        const auto tangents_before_place = ExactShapeOf(f.Store(), exported).Tangents;
                        const auto directions = PlacementAttributes(f.Store(), exported);
                        const PositionOperationTarget target{.StoreId = exported, .Selection = GeometrySelection{.Vertices = placed_vertices}};
                        expect(fatal(ExecuteGeometryPositions(f.Scene, target, PositionEditOp::Place, first, 1u, {.Placement = PositionPlacement{f.Store().AttributeRef(directions[0]), f.Store().AttributeRef(directions[1]), IsInset(c) ? second : 0.f}}).has_value() == moves));
                        f.Audit();
                        const auto b = ExactShapeOf(f.Store(), exported);
                        const auto check = [](std::string_view what, const auto &x, const auto &y) {
                            const auto at = FirstDifference(x, y);
                            expect(!at.has_value()) << what << "differ first at" << at.value_or(0u);
                        };
                        check("vertices", a.Vertices, b.Vertices);
                        check("faces", a.Faces, b.Faces);
                        check("positions", a.Positions, b.Positions);
                        check("triangles", a.Triangles, b.Triangles);
                        check("face normals", a.FaceNormals, b.FaceNormals);
                        check("vertex normals", a.VertexNormals, b.VertexNormals);
                        check("block aggregates", a.Aggregates, b.Aggregates);
                        check("tangents", a.Tangents, b.Tangents);
                        check("tangents before the placement", a.Tangents, tangents_before_place);
                        if (a.Tangents.empty()) return;
                        // Only faces incident to moved vertices lose their tangents.
                        const Mesh mesh{f.Store(), placed};
                        bool placed_clear = true, others_kept = true;
                        size_t corner = 0u;
                        for (const auto face : a.Faces) {
                            const auto vertices = test::FaceVertices(mesh, he::FH{face}) | std::ranges::to<std::vector>();
                            const bool at_placed = moves && std::ranges::any_of(vertices, [&](he::VH v) { return std::ranges::binary_search(placed_vertices, *v); });
                            for (size_t k = 0u; k < vertices.size(); ++k, ++corner) {
                                const bool zero = a.Tangents[corner] == vec4{};
                                placed_clear = placed_clear && (!at_placed || zero);
                                others_kept = others_kept && (at_placed || !zero);
                            }
                        }
                        expect(placed_clear) << "a face at a moved vertex carries a tangent";
                        expect(others_kept) << "a face away from the moved vertices lost a tangent";
                    };
                }
            }
        }
    };
    "a placing operator leaves every position finite on edges without length and faces without area"_test = [] {
        GeometryFixture f;
        // Coincident corners first create a zero-length edge and then a zero-area face.
        const auto collapsed = [](uint32_t count) {
            auto source = primitive::CreateMesh(primitive::Cube{});
            for (uint32_t k = 1u; k < count; ++k) source.Data.Positions[source.Data.FaceCorners[k]] = source.Data.Positions[source.Data.FaceCorners[0u]];
            return source;
        };
        const auto everything = [](const Mesh &mesh) { return test::SelectionWhere(mesh, [](he::VH) { return true; }); };
        // Extrusion in place creates zero-area side faces.
        const auto extruded = [&] {
            const auto id = f.Create(primitive::CreateMesh(primitive::Cube{}));
            f.Run({.SourceId = id, .Op = MeshTopologyOp::ExtrudeFacesIndividual, .Selection = everything(f.Get(id))});
            return id;
        };
        const std::array<std::pair<std::string_view, std::function<uint32_t()>>, 3> shapes{{
            {"an edge without length", [&] { return f.Create(collapsed(2u)); }},
            {"a face without area", [&] { return f.Create(collapsed(4u)); }},
            {"faces extruded in place", extruded},
        }};
        for (const auto &[shape_name, create] : shapes) {
            for (const auto &c : PlacingCases) {
                for (const auto [first, second] : c.Scalars) {
                    boost::ut::test(std::format("{} {} {} {}", shape_name, c.Name, first, second)) = [&] {
                        const auto id = create();
                        f.Run(TaskOf(c, id, first, second, everything(f.Get(id))));
                        expect(Finite(f.Get(id))) << "a position is not finite";
                    };
                }
            }
        }
    };
    "a chain of placing operators leaves a mesh that passes its audit, with finite positions and faces that hold each vertex once"_test = [] {
        GeometryFixture f;
        std::mt19937 rng{11u};
        const auto below = [&](size_t n) { return std::uniform_int_distribution<size_t>{0u, n - 1u}(rng); };
        const std::array<PrimitiveParameters, 8> primitives{primitive::Plane{.Subdivisions = {2u, 2u}}, primitive::Circle{.Segments = 8}, primitive::Cube{}, primitive::IcoSphere{.Subdivisions = 1}, primitive::UVSphere{.Slices = 12, .Stacks = 6}, primitive::QuadSphere{.Segments = 2}, primitive::Torus{.MajorSegments = 12, .MinorSegments = 6}, primitive::Cylinder{.Slices = 8}};
        for (uint32_t trial = 0u; trial < 500u; ++trial) {
            const auto shape = below(primitives.size());
            const auto id = f.Create(primitive::CreateMesh(primitives[shape]));
            auto chain = std::format("shape {}", shape);
            bool valid = true;
            for (size_t k = 0u, count = 1u + below(4); valid && k < count; ++k) {
                const auto &c = PlacingCases[below(PlacingCases.size())];
                const float scalar = below(4) == 0u ? 0.f : .02f * float(1u + below(3));
                const auto mode = below(3);
                const auto mesh = f.Get(id);
                const auto selection = test::SelectionWhere(mesh, [&](he::VH v) { return mode == 0u || (mode == 1u ? test::Position(mesh, v).x > 0.f : (*v % 3u) != 0u); });
                chain += std::format(", {} by {} on selection {}", c.Name, scalar, mode);
                (void)ExecuteGeometryTopology(f.Scene, std::array{TaskOf(c, id, scalar, -scalar, selection)});
                std::string why;
                valid = f.Store().Audit(why);
                expect(valid) << chain << why;
                if (!valid) break;
                const auto after = f.Get(id);
                const bool finite = Finite(after);
                const bool distinct = test::DistinctCorners(after);
                valid = finite && distinct;
                expect(finite) << chain << "leaves a position that is not finite";
                expect(distinct) << chain << "leaves a face that holds a vertex twice";
            }
            f.Store().Release(id);
        }
    };
    "regions meeting only at vertices inset independently and extrude together"_test = [] {
        GeometryFixture f;
        using Case = std::pair<MeshData, std::vector<std::vector<uint32_t>>>;
        const auto fan = primitive::CreateMesh(primitive::Circle{.Segments = 6u, .Fill = primitive::FillType::Fan}).Data;
        // The last has an unselected face between its parts at an open boundary vertex.
        for (const auto &[data, parts] : {Case{Grid(2u, "aaaa"), {{0u}, {3u}}}, Case{fan, {{0u}, {2u}, {4u}}}, Case{fan, {{0u, 1u}, {3u}}}, Case{Grid(2u, "aa a"), {{0u}, {2u}}}}) {
            const auto all = parts | std::views::join | std::ranges::to<std::vector>();
            const auto id = f.Create(MeshData{data});
            const auto selection = FaceSelection(f.Get(id), all);
            auto expected = Points(f.Get(id));
            for (const auto v : selection.Vertices) expected.push_back(Key(test::Position(f.Get(id), he::VH{v})));
            f.Run({.SourceId = id, .Op = MeshTopologyOp::ExtrudeRegion, .Selection = selection});
            expect(std::ranges::is_permutation(Points(f.Get(id)), expected));
            f.Store().Release(id);

            for (auto task : {MeshTopologyTask{.Param0 = .1f}, MeshTopologyTask{.Param0 = .1f, .Param1 = .05f, .Flags = TopologyFlagEvenOffset}}) {
                task.Op = MeshTopologyOp::InsetRegion;
                const auto inset = [&](const std::vector<uint32_t> &faces) {
                    const auto id = f.Create(MeshData{data});
                    task.SourceId = id;
                    task.Selection = FaceSelection(f.Get(id), faces);
                    f.Run(task);
                    const auto mesh = f.Get(id);
                    auto result = std::pair{ExactShapeOf(f.Store(), id).Positions, Shapes(mesh, Element::Face, AllHandles(mesh).Faces)};
                    f.Store().Release(id);
                    return result;
                };
                auto [positions, faces] = inset(all);
                expect(inset(all).first == positions);
                size_t count = data.Positions.size();
                decltype(faces) alone;
                for (const auto &part : parts) {
                    const auto [vertices, inset_faces] = inset(part);
                    count += vertices.size() - data.Positions.size();
                    alone.append_range(inset_faces);
                }
                std::ranges::sort(alone);
                expect(positions.size() == count && std::ranges::includes(alone, faces));
            }
        }
    };
    "a dissolve restores a region that one loop cannot represent, and its neighbor keeps their shared vertices"_test = [] {
        GeometryFixture f;
        // Dissolves the edges between squares of one letter.
        const auto dissolved = [&](uint32_t side, std::string squares, std::pair<uint32_t, uint32_t> kept = {}, uint32_t flags = 0u) {
            const auto id = f.Create(Grid(side, squares));
            std::erase(squares, ' ');
            std::vector<uint32_t> edges;
            {
                const auto mesh = f.Get(id);
                const auto region = [&](he::HH h) { return squares[mesh.FaceOrdinal(test::Face(mesh, h))]; };
                for (const auto e : mesh.edges()) {
                    const auto h = test::Halfedge(mesh, e), opposite = test::Opposite(mesh, h);
                    const auto [a, b] = test::EdgeVertices(mesh, e);
                    if (opposite && region(h) == region(opposite) && std::minmax(*a, *b) != kept) edges.push_back(*e);
                }
            }
            const auto result = f.Run({.SourceId = id, .Op = MeshTopologyOp::DissolveEdges, .Flags = flags, .Selection = GeometrySelection{.Edges = edges}});
            const auto mesh = f.Get(result.GeometryId);
            std::vector<size_t> sizes;
            for (const auto face : mesh.faces()) sizes.push_back(test::Valence(mesh, face));
            std::ranges::sort(sizes);
            return sizes;
        };
        // The region surrounds a hole that meets its outer boundary at a vertex.
        expect(dissolved(3u, " aaa aaaa") == std::vector<size_t>(7u, 4u));
        // An edge that stays joins the outer boundary to the hole.
        expect(dissolved(3u, "aaaa aaaa", {1u, 5u}) == std::vector<size_t>(8u, 4u));
        expect(dissolved(3u, "aaaa aaaa", {1u, 5u}, TopologyFlagKeepVertices) == std::vector<size_t>(8u, 4u));
        // The ring stays, so the two squares beside it keep the vertex between them.
        std::vector<size_t> expected(15u, 4u);
        expected.back() = 5u;
        expect(dissolved(4u, "aaabacabaaadefgh") == expected);
    };
    "an unwrap lays faces apart, each with near its share of the area"_test = [] {
        GeometryFixture f;
        const auto check = [&](MeshData data, float angle = .8f, uint32_t padding = 4u, double least_fill = .1) {
            const auto id = f.Create(std::move(data));
            const auto mesh = f.Get(id);
            const auto corners = mtl::Drained<std::vector<vec2>>(f.Buffers, [&](mtl::ComputeChain &chain, auto then) { RecordUnwrap(f.Store(), GetMeshPipelines(f.Scene), chain, id, angle, padding, then); });
            std::vector<std::vector<vec2>> faces;
            for (const auto face : mesh.faces()) {
                auto &uvs = faces.emplace_back();
                for (const auto h : test::FaceHalfedges(mesh, face)) uvs.push_back(corners[*h]);
            }
            for (const auto axis : {&vec2::x, &vec2::y}) {
                const auto [lo, hi] = std::ranges::minmax(faces | std::views::join | std::views::transform(axis));
                expect(lo >= 0.f && hi <= 1.f && hi - lo > .5f) << lo << hi;
            }
            // Two convex faces are apart if all corners of one lie outside a side of the other. Treat a corner within 1e-6 of a side as outside it, since faces that meet along a line cross there by float rounding.
            const auto outside = [](const std::vector<vec2> &face, const std::vector<vec2> &other) {
                for (size_t k = 0u; k < face.size(); ++k) {
                    const auto p = face[k], side = face[(k + 1u) % face.size()] - p;
                    if (std::ranges::all_of(other, [&](vec2 q) { return side.x * (q.y - p.y) - side.y * (q.x - p.x) <= 1e-6f * std::hypot(side.x, side.y); })) return true;
                }
                return false;
            };
            uint32_t over = 0u;
            double surface = 0., fill = 0.;
            std::vector<double> ratios;
            for (size_t i = 0u; i < faces.size(); ++i) {
                const auto &uvs = faces[i];
                for (size_t j = 0u; j < i; ++j) over += !outside(uvs, faces[j]) && !outside(faces[j], uvs);
                double laid = 0.;
                for (size_t k = 1u; k + 1u < uvs.size(); ++k) laid += .5 * double((uvs[k].x - uvs[0].x) * (uvs[k + 1u].y - uvs[0].y) - (uvs[k].y - uvs[0].y) * (uvs[k + 1u].x - uvs[0].x));
                const double area = Length(test::AreaVector(mesh, mesh.FaceAt(uint32_t(i))));
                ratios.push_back(laid / area);
                fill += laid;
                surface += area;
            }
            // A face turned over in the layout has a negative area, so its share fails the lower bound.
            const auto [least, greatest] = std::ranges::minmax(ratios | std::views::transform([&](double ratio) { return ratio * surface / fill; }));
            expect(over == 0u && fill > least_fill && least > .45 && greatest < 1.6) << faces.size() << "faces overlap" << over << "fill" << fill << "shares" << least << greatest;
            f.Store().Release(id);
            return faces;
        };
        for (const PrimitiveParameters shape : {PrimitiveParameters{primitive::IcoSphere{}}, PrimitiveParameters{primitive::Cube{}}, PrimitiveParameters{primitive::Torus{}}}) check(primitive::CreateMesh(shape).Data);
        // A strip that winds past a full turn with all faces facing one way overlaps itself when projected along that direction.
        MeshData ramp, fan{{{0.f, 0.f, .1f}}};
        for (uint32_t i = 0u; i <= 120u; ++i) {
            const float angle = float(i) * std::numbers::pi_v<float> / 24.f, height = .0025f * float(i);
            for (const float radius : {.5f, 1.f}) ramp.Positions.push_back({radius * std::cos(angle), radius * std::sin(angle), height});
            fan.Positions.push_back(ramp.Positions.back());
            if (i == 0u) continue;
            for (const auto &face : {std::array{2u * i - 2u, 2u * i - 1u, 2u * i + 1u}, std::array{2u * i - 2u, 2u * i + 1u, 2u * i}}) ramp.AddFace(face);
            fan.AddFace(std::array{0u, i, i + 1u});
        }
        check(std::move(ramp));
        check(std::move(fan));
        // The padding of one chart per face alone would overflow the square, so the charts pack with less.
        check(primitive::CreateMesh(primitive::UVSphere{}).Data, 0.f, 64u, .05);
        // Even at angle zero a tilted plane has one chart.
        auto plane = primitive::CreateMesh(primitive::Plane{.Subdivisions = {24u, 24u}}).Data;
        for (auto &p : plane.Positions) p = {.6f * p.x - .8f * p.z, .48f * p.x + .8f * p.y + .36f * p.z, .64f * p.x - .6f * p.y + .48f * p.z};
        const auto vertices = plane.Positions.size();
        const auto flat = check(std::move(plane), 0.f);
        const auto distinct = flat | std::views::join | std::views::transform([](vec2 uv) { return std::pair{uv.x, uv.y}; }) | std::ranges::to<std::set>();
        expect(distinct.size() == vertices);
    };
    "a bevel of some edges of a closed mesh leaves it closed"_test = [] {
        GeometryFixture f;
        const std::array<std::pair<std::string_view, PrimitiveParameters>, 5> shapes{{{"Cube", primitive::Cube{}}, {"IcoSphere", primitive::IcoSphere{.Subdivisions = 1}}, {"UVSphere", primitive::UVSphere{.Slices = 12, .Stacks = 6}}, {"QuadSphere", primitive::QuadSphere{.Segments = 2}}, {"Torus", primitive::Torus{.MajorSegments = 12, .MinorSegments = 6}}}};
        for (const auto &[shape_name, shape] : shapes) {
            for (const uint32_t segments : {1u, 3u}) {
                for (uint32_t mode = 0u; mode < 10u; ++mode) {
                    boost::ut::test(std::format("{} {} segments selection {}", shape_name, segments, mode)) = [&] {
                        const auto id = f.Create(primitive::CreateMesh(shape));
                        const auto mesh = f.Get(id);
                        auto selection = test::SelectionWhere(mesh, [&](he::VH v) { return mode == 0u ? test::Position(mesh, v).x > 0.f : (*v % 3u) != 0u; });
                        if (mode >= 2u) {
                            if (mode - 2u >= selection.Edges.size()) return;
                            const auto ends = test::EdgeVertices(mesh, he::EH{selection.Edges[mode - 2u]});
                            selection = {.Vertices = {std::min(*ends[0], *ends[1]), std::max(*ends[0], *ends[1])}, .Edges = {selection.Edges[mode - 2u]}};
                        }
                        f.Run({.SourceId = id, .Op = MeshTopologyOp::BevelEdges, .Param0 = .05f, .Steps = segments, .Selection = selection});
                        expect(f.Get(id).HasClosedSurface());
                        f.Store().Release(id);
                    };
                }
            }
        }
    };
    "an edge bevel leaves an edge that is not between two faces as it is"_test = [] {
        GeometryFixture f;
        const auto area = [&](uint32_t id) {
            const auto mesh = f.Get(id);
            float total = 0.f;
            for (const auto face : mesh.faces()) {
                const auto vertices = test::FaceVertices(mesh, face) | std::ranges::to<std::vector>();
                vec3 sum{};
                for (size_t k = 1u; k + 1u < vertices.size(); ++k) sum += Cross(test::Position(mesh, vertices[k]) - test::Position(mesh, vertices[0]), test::Position(mesh, vertices[k + 1u]) - test::Position(mesh, vertices[0]));
                total += .5f * Length(sum);
            }
            return total;
        };
        // A planar bevel preserves the outline and enclosed area.
        for (const auto &shape : {PrimitiveParameters{primitive::Plane{.Subdivisions = {2u, 2u}}}, PrimitiveParameters{primitive::Circle{.Segments = 8}}}) {
            for (const uint32_t segments : {1u, 3u}) {
                for (const bool half : {false, true}) {
                    const auto id = f.Create(primitive::CreateMesh(shape));
                    const auto mesh = f.Get(id);
                    const float before = area(id);
                    f.Run({.SourceId = id, .Op = MeshTopologyOp::BevelEdges, .Param0 = .05f, .Steps = segments, .Selection = test::SelectionWhere(mesh, [&](he::VH v) { return !half || test::Position(mesh, v).x > -.5f; })});
                    expect(std::abs(area(id) - before) < 1e-4f) << "area" << area(id) << "from" << before;
                }
            }
        }
        // Bevel must preserve the three quads sharing a nonmanifold edge.
        const auto book = f.Create(MeshData{{{0.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {-1.f, 0.f, 1.f}, {-1.f, 1.f, 1.f}, {-1.f, 0.f, -1.f}, {-1.f, 1.f, -1.f}}, {{0u, 2u, 3u, 1u}, {0u, 1u, 5u, 4u}, {0u, 6u, 7u, 1u}}});
        const auto unbeveled = ExactShapeOf(f.Store(), book);
        const auto spine = test::SelectionWhere(f.Get(book), [](he::VH v) { return *v < 2u; });
        expect(fatal(spine.Edges.size() == 1u));
        f.Run({.SourceId = book, .Op = MeshTopologyOp::BevelEdges, .Param0 = .1f, .Selection = spine});
        expect(SameMesh(ExactShapeOf(f.Store(), book), unbeveled));
    };
    "a bevel reads its own elements of a selection that holds other elements too"_test = [] {
        GeometryFixture f;
        // Reuse handles after two subdivisions to target different elements.
        const auto handles = [](uint32_t count) { return std::views::iota(0u, count) | std::ranges::to<std::vector>(); };
        const GeometrySelection every{.Vertices = handles(8u), .Edges = handles(12u), .Faces = handles(6u)};
        const auto beveled = [&](MeshTopologyOp op, const GeometrySelection &selection) {
            const auto id = f.Create(primitive::CreateMesh(primitive::Cube{}));
            for (uint32_t level = 0u; level < 2u; ++level) f.Run({.SourceId = id, .Op = MeshTopologyOp::Subdivide, .Param0 = 1.f, .Flags = TopologyFlagSelectAll});
            f.Run({.SourceId = id, .Op = op, .Param0 = .02f, .Steps = 3u, .Selection = selection});
            return ExactShapeOf(f.Store(), id);
        };
        for (const auto &[op, own] : {std::pair{MeshTopologyOp::BevelVertices, GeometrySelection{.Vertices = every.Vertices}}, std::pair{MeshTopologyOp::BevelEdges, GeometrySelection{.Edges = every.Edges}}}) {
            expect(SameMesh(beveled(op, own), beveled(op, every)));
        }
    };
    "a face carries the tangents its texture coordinates give it after a topology operator, or none"_test = [] {
        GeometryFixture f;
        const auto flat = [] {
            MeshSource source{.Data = Patchwork()};
            std::vector<vec2> uvs;
            for (auto &position : source.Data.Positions) {
                position.z = 0.f;
                uvs.push_back({.25f * position.x, .25f * position.y});
            }
            source.Attrs.Custom.push_back(TexcoordAttribute("st", uvs, AttributeDomain::Vertex));
            test::AddTangents(source.Attrs, std::vector<vec4>(source.Data.Positions.size(), vec4{1.f, 0.f, 0.f, 1.f}));
            return source;
        };
        std::vector<TopologyCase> cases{TopologyCases.begin(), TopologyCases.end()};
        cases.push_back({"CatmullClark", {}, {.Op = MeshTopologyOp::Subdivide, .Param0 = 1.f, .Flags = TopologyFlagSelectAll | TopologyFlagSurface | uint32_t(FaceVaryingInterpolation::All) << TopologyFaceVaryingShift}});
        cases.push_back({"CurvedSubdivide", {}, {.Op = MeshTopologyOp::Subdivide, .Param0 = 1.f, .Flags = TopologyFlagSelectAll | TopologyFlagBezier}});
        const auto expect_followed = [&](uint32_t result) {
            const auto &meshes = f.Store();
            const Mesh mesh{meshes, result};
            const auto tangents = meshes.FindTangents(result);
            if (tangents == InvalidOffset) return;
            const auto &a = meshes.Arenas();
            const auto ranges = meshes.GetHandleValues(result, MeshStore::ElementDomain::Face, a.FaceRanges);
            const auto uvs = test::Texcoords(meshes, result);
            uint32_t carried = 0u, stray = 0u;
            for (const auto face : mesh.faces()) {
                const auto range = ranges[*face];
                const auto vertices = test::FaceVertices(mesh, face) | std::ranges::to<std::vector>();
                // Derive the U direction from the first corner triple with nonzero spatial and UV area.
                // Expect no tangent on zero-area faces.
                vec3 along{};
                bool area = false;
                for (uint32_t k = 1u; k + 1u < vertices.size() && Length(along) == 0.f; ++k) {
                    const auto p1 = test::Position(mesh, vertices[k]) - test::Position(mesh, vertices[0]), p2 = test::Position(mesh, vertices[k + 1u]) - test::Position(mesh, vertices[0]);
                    if (Length(Cross(p1, p2)) <= 1e-8f) continue;
                    area = true;
                    const auto uv0 = uvs[range.x];
                    const auto uv1 = uvs[range.x + k] - uv0, uv2 = uvs[range.x + k + 1u] - uv0;
                    const float det = uv1.x * uv2.y - uv2.x * uv1.y;
                    if (std::abs(det) > 1e-8f) along = Normalize((p1 * uv2.y - p2 * uv1.y) * (det < 0.f ? -1.f : 1.f));
                }
                if (!area) continue;
                for (uint32_t h = range.x; h < range.y; ++h) {
                    const auto tangent = meshes.AttributeView<vec4>(tangents)[h];
                    const vec3 direction{tangent.x, tangent.y, tangent.z};
                    if (Length(direction) == 0.f) continue;
                    ++carried;
                    if (Length(along) == 0.f || Dot(Normalize(direction), along) < 1.f - 1e-3f) ++stray;
                }
            }
            expect(stray == 0u) << stray << "of" << carried << "tangents differ from their face's texture direction";
        };
        for (const auto &c : cases) {
            boost::ut::test(std::string{c.Name}) = [&] {
                const auto id = f.Create(flat());
                auto task = (c.Task.Flags & TopologyFlagSelectAll) ? std::optional{c.Task} : PlanCase(c, f.Scene, f.Get(id));
                expect(fatal(task.has_value()));
                task->SourceId = id;
                expect_followed(f.Run(*task).GeometryId);
            };
        }
        boost::ut::test("Simplify") = [&] {
            const auto id = f.Create(flat());
            expect(SimplifyGeometry(f.Scene, id, AllHandles(f.Get(id)), 0.f, .5f, [&](const MeshTopologyTask &task) { f.Run(task); }));
            expect_followed(id);
        };
    };
    "face attributes and sharpness read mask selections like handle lists"_test = [] {
        GeometryFixture f;
        MaskWriter masks{f.Buffers};
        "face attributes"_test = [&] {
            const auto uvs = [] {
                MeshAttributes attributes;
                std::vector<vec2> texcoords;
                const auto count = uint32_t(Patchwork().Positions.size());
                for (uint32_t i = 0u; i < count; ++i) texcoords.push_back({float(i) / float(count), 1.f - float(i) / float(count)});
                attributes.Custom.push_back(TexcoordAttribute("st", texcoords, AttributeDomain::Vertex));
                return attributes;
            };
            const auto listed_id = f.Create({.Data = Patchwork(), .Attrs = uvs()}), masked_id = f.Create({.Data = Patchwork(), .Attrs = uvs()});
            const PositionOperationTarget listed{.StoreId = listed_id, .Selection = Region(f.Get(listed_id))};
            const PositionOperationTarget masked{.StoreId = masked_id, .Selection = masks.Write(f.Store(), masked_id, Region(f.Get(masked_id)))};
            mtl::ComputeChain chain{f.Store().BufferContext()};
            expect(EncodeFaceAttributeOperation(f.Store(), GetMeshPipelines(f.Scene), chain, listed, false, "st", 1u).has_value());
            expect(EncodeFaceAttributeOperation(f.Store(), GetMeshPipelines(f.Scene), chain, masked, false, "st", 1u).has_value());
            chain.Submit();
            f.Audit();
            const auto corner_uvs = [&](uint32_t id) {
                std::vector<vec2> result;
                for (const auto face : f.Get(id).faces())
                    for (const auto corner : test::FaceHalfedges(f.Get(id), face)) result.push_back(test::Texcoords(f.Store(), id)[*corner]);
                return result;
            };
            expect(std::ranges::equal(corner_uvs(listed_id), corner_uvs(masked_id)));
        };
        struct SharpnessCase {
            EditSharpnessOperation Op;
            Element Domain;
            bool (*Sharp)(const Mesh &, const GeometrySelection &, uint32_t);
        };
        const std::array<SharpnessCase, 5> sharpness_cases{{
            {EditSharpnessOperation::SetSelectedFaces, Element::Face, [](const Mesh &, const GeometrySelection &s, uint32_t h) { return std::ranges::binary_search(s.Faces, h); }},
            {EditSharpnessOperation::SetSelectedEdges, Element::Edge, [](const Mesh &, const GeometrySelection &s, uint32_t h) { return std::ranges::binary_search(s.Edges, h); }},
            {EditSharpnessOperation::SetVertexEdges, Element::Edge, [](const Mesh &mesh, const GeometrySelection &s, uint32_t h) {
                 return std::ranges::any_of(test::EdgeVertices(mesh, he::EH{h}), [&](he::VH v) { return std::ranges::binary_search(s.Vertices, *v); });
             }},
            {EditSharpnessOperation::SetAllFaces, Element::Face, [](const Mesh &, const GeometrySelection &, uint32_t) { return true; }},
            {EditSharpnessOperation::SmoothByAngle, Element::Edge, [](const Mesh &mesh, const GeometrySelection &, uint32_t h) {
                 const auto half = test::Halfedge(mesh, he::EH{h}), opposite = test::Opposite(mesh, half);
                 const auto face = test::Face(mesh, half), other = opposite ? test::Face(mesh, opposite) : he::FH{};
                 return face && other && Dot(test::Normal(mesh, face), test::Normal(mesh, other)) < std::cos(.1f);
             }},
        }};
        for (const auto &c : sharpness_cases) {
            boost::ut::test("sharpness " + std::to_string(uint32_t(c.Op))) = [&] {
                const auto listed_id = f.Create(Patchwork()), masked_id = f.Create(Patchwork());
                const auto region = Region(f.Get(listed_id));
                const SharpnessOperationTarget listed{listed_id, region};
                const SharpnessOperationTarget masked{masked_id, masks.Write(f.Store(), masked_id, Region(f.Get(masked_id)))};
                const auto face_normals = [&](uint32_t id) {
                    std::vector<vec3> result;
                    for (const auto face : f.Get(id).faces()) result.push_back(test::Normal(f.Get(id), face));
                    return result;
                };
                const auto normals = face_normals(listed_id);
                mtl::ComputeChain chain{f.Store().BufferContext()};
                const auto listed_change = ExecuteGeometrySharpness(f.Scene, chain, listed, c.Op, true, .1f);
                const auto masked_change = ExecuteGeometrySharpness(f.Scene, chain, masked, c.Op, true, .1f);
                f.Audit();
                expect(listed_change.has_value());
                expect(masked_change.has_value());
                const auto sharpness = [&](uint32_t id) {
                    std::vector<uint8_t> result;
                    for (const auto face : f.Get(id).faces()) result.push_back(f.Store().SharpFaces(id).GetOr(*face));
                    for (const auto edge : f.Get(id).edges()) result.push_back(f.Store().SharpEdges(id).GetOr(*edge));
                    return result;
                };
                expect(std::ranges::equal(sharpness(listed_id), sharpness(masked_id)));
                const auto mesh = f.Get(listed_id);
                bool sharp_face = false, sharp_edge = false;
                for (const auto face : mesh.faces()) {
                    const bool sharp = f.Store().SharpFaces(listed_id).GetOr(*face);
                    expect((c.Domain == Element::Face && c.Sharp(mesh, region, *face)) == sharp) << "face" << *face;
                    sharp_face |= sharp;
                }
                for (const auto edge : mesh.edges()) {
                    const bool sharp = f.Store().SharpEdges(listed_id).GetOr(*edge);
                    expect((c.Domain == Element::Edge && c.Sharp(mesh, region, *edge)) == sharp) << "edge" << *edge;
                    sharp_edge |= sharp;
                }
                expect(!(sharp_face || sharp_edge) || f.Store().GetCornerClassMode(listed_id) != uint32_t(CornerClassMode::UniformVertex));
                expect(face_normals(listed_id) == normals);
                expect(f.Store().GetSelectedElements(listed_id, Element::Vertex).Count() == 0u);
                expect(!f.Store().Get(listed_id).MeshletData);
                expect(f.Scene.Living.empty());
                const SharpnessOperationTarget unselected{listed_id, GeometrySelection{}};
                expect(ExecuteGeometrySharpness(f.Scene, chain, unselected, c.Op, true, .1f).has_value() == (c.Op < EditSharpnessOperation::SetSelectedFaces));
            };
        }
    };
    "a mesh that grows past the mesh behind it keeps its selection, leaves the other mesh unchanged, and restores to its old place"_test = [] {
        store::History history;
        GeometryFixture f;
        MaskWriter masks{f.Buffers};
        auto &meshes = f.Store();
        meshes.Track(history);
        const auto id = f.Create(primitive::CreateMesh(primitive::UVSphere{.Slices = 40, .Stacks = 20}).Data);
        const auto behind = f.Create(primitive::CreateMesh(primitive::UVSphere{.Radius = 2.f, .Slices = 40, .Stacks = 20}).Data);
        const auto first = meshes.Get(id).Vertices.Blocks.Values.Offset, unmoved = meshes.Get(behind).Vertices.Blocks.Values.Offset;
        const auto hash = meshes.CanonicalHash(behind);
        expect(fatal(first < unmoved));
        const auto state = meshes.KeepState();
        const auto original = meshes.CanonicalHash(id);
        expect(fatal(f.Run({.SourceId = id, .Op = MeshTopologyOp::Poke, .Param0 = .1f, .Flags = TopologyFlagSelectAll}).Changed));
        f.Audit();
        expect(fatal(meshes.Get(id).Vertices.Blocks.Values.Offset > unmoved));
        expect(meshes.Get(behind).Vertices.Blocks.Values.Offset == unmoved && meshes.CanonicalHash(behind) == hash);
        const auto mesh = f.Get(id);
        GeometrySelection above;
        for (const auto v : mesh.vertices())
            if (test::Position(mesh, v).y > .5f) above.Vertices.push_back(*v);
        std::ranges::sort(above.Vertices);
        const auto selected = [&](he::VH v) { return std::ranges::binary_search(above.Vertices, *v); };
        expect(std::ranges::any_of(above.Vertices, [](uint32_t v) { return v < 3u * MeshElementBlockSize; }) && above.Vertices.back() >= 3u * MeshElementBlockSize);
        const auto written = masks.Write(meshes, id, above);
        {
            mtl::ComputeChain chain{meshes.BufferContext()};
            meshes.DeriveSelectionMasks(f.Scene, chain, id, written, Element::Vertex);
            chain.Submit();
        }
        GeometrySelection derived;
        for (const auto edge : mesh.edges()) {
            const auto [from, to] = test::EdgeVertices(mesh, edge);
            if (selected(from) && selected(to)) derived.Edges.push_back(*edge);
        }
        for (const auto face : mesh.faces())
            if (std::ranges::all_of(test::FaceVertices(mesh, face), selected)) derived.Faces.push_back(*face);
        std::ranges::sort(derived.Edges);
        std::ranges::sort(derived.Faces);
        expect(fatal(!derived.Edges.empty() && !derived.Faces.empty()));
        expect(std::ranges::equal(ReadMasks(meshes, id, Element::Vertex, written.Vertices), above.Vertices));
        expect(std::ranges::equal(ReadMasks(meshes, id, Element::Edge, written.Edges), derived.Edges));
        expect(std::ranges::equal(ReadMasks(meshes, id, Element::Face, written.Faces), derived.Faces));
        decltype(Points(mesh)) kept;
        for (const auto v : mesh.vertices())
            if (!selected(v)) kept.push_back(Key(test::Position(mesh, v)));
        const auto result = f.Run({.SourceId = id, .Op = MeshTopologyOp::DeleteVertices, .Selection = written});
        expect(result.Changed);
        auto survivors = Points(f.Get(result.GeometryId));
        std::ranges::sort(kept);
        std::ranges::sort(survivors);
        expect(std::ranges::equal(survivors, kept));
        // Growth after a deletion fills the dead handles first.
        const auto faces = f.Get(id).FaceCount();
        expect(fatal(f.Run({.SourceId = id, .Op = MeshTopologyOp::Poke, .Param0 = .1f, .Flags = TopologyFlagSelectAll}).Changed));
        f.Audit();
        expect(f.Get(id).FaceCount() > faces);
        expect(meshes.Get(behind).Vertices.Blocks.Values.Offset == unmoved && meshes.CanonicalHash(behind) == hash);
        // Another mesh uses the old place between two restores that share their readers.
        MeshStore::StateReaders readers;
        expect(meshes.RestoreRecord(state, behind, readers, false).has_value());
        const auto other = CloneRecord(f.Scene, behind);
        expect(meshes.Get(other).Vertices.Blocks.Values.Offset == first);
        meshes.Release(other);
        expect(meshes.RestoreRecord(state, id, readers, false).has_value());
        expect(meshes.Get(id).Vertices.Blocks.Values.Offset == first && meshes.CanonicalHash(id) == original);
    };
    "mixed sources weld wire endpoints onto a surface and keep their corner attributes"_test = [] {
        GeometryFixture f;
        for (const bool weld : {false, true}) {
            MeshSource source{.Weld = weld};
            source.Data.Positions = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {2, 0, 0}, {3, 0, 0}, {0, 0, 0}};
            source.Data.AddFace(std::array{0u, 1u, 2u});
            source.Data.Edges = {{5, 3}, {3, 4}};
            std::vector<vec2> uvs;
            for (uint32_t i = 0u; i < source.Data.Positions.size(); ++i) uvs.push_back({float(i), .25f});
            source.Attrs.Custom.push_back(TexcoordAttribute("st", uvs, AttributeDomain::Vertex));
            const auto id = f.Create(std::move(source));
            const auto mesh = f.Get(id);
            expect(mesh.VertexCount() == (weld ? 5u : 6u) && mesh.EdgeCount() == 5u && mesh.FaceCount() == 1u);
            const auto uv = [uvs = test::Texcoords(f.Store(), id)](he::HH h) { return uvs[*h]; };
            for (const auto face : mesh.faces())
                for (const auto h : test::FaceHalfedges(mesh, face)) expect(uv(h) == vec2{float(mesh.VertexOrdinal(test::ToVertex(mesh, h))), .25f});
            for (const auto edge : mesh.edges()) {
                const auto h = test::Halfedge(mesh, edge);
                if (test::Face(mesh, h)) continue;
                for (const auto corner : {h, test::Opposite(mesh, h)}) {
                    const auto p = test::Position(mesh, test::ToVertex(mesh, corner));
                    expect(uv(corner).x == (p.x == 0.f ? 5.f : p.x + 1.f));
                }
            }
        }
    };
}

int main(int argc, char **argv) {
    if (argc > 1) cfg<override> = {.filter = argv[1]};
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    Paths::Init(MESHEDITOR_BUILD_DIR, MESHEDITOR_BUILD_DIR);
    RegisterGeometryOperationsTests();
    RegisterManifoldOracleTests();
    RegisterSubdivisionOracleTests();
    return RunSuites();
}
