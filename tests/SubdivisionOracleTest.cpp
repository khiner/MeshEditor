#include "GeometryFixture.h"
#include "MeshProperties.h"
#include "MeshWalk.h"
#include "TopologyCases.h"
#include "mesh/Primitives.h"
#include "mesh/Subdivision.h"
#include "mesh/TopologyOperations.h"
#include "usd/Scene.h"
#include "usd/SceneImport.h"

#include <opensubdiv/far/primvarRefiner.h>
#include <opensubdiv/far/topologyDescriptor.h>

#include <numeric>

using boost::ut::expect;
using numeric::dvec3;
using namespace OpenSubdiv;

namespace {
// Positions and corner values match the reference within these fractions of the base mesh's extents.
constexpr double PositionTolerance = 1e-4, ValueTolerance = 1e-4;

// A base mesh for the comparison, with its crease sharpness and hole faces by ordinal.
struct OracleMesh {
    std::string Name;
    MeshSource Source;
    std::function<float(uint32_t)> EdgeCrease{}, VertexCrease{};
    std::vector<uint32_t> Holes{};
};

// An n by n grid of unit quads in the XY plane.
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
// Corner values from each corner's position, shifted by `offset` of each face and corner position.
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
    return {.Data = std::move(data), .Attrs = {.TexCoords0 = SourceValues<vec2>{std::move(uvs), SourceDomain::Corner}}};
}
// A grid whose corner values part along one edge path from the center vertex to the boundary, which leaves the center a dart.
MeshSource DartGrid() {
    return WithCornerValues(Grid(4u), [](vec3 center, vec3 p) { return center.x > 2.f && center.y > 2.f ? vec2{0.f, .5f * (p.y - 2.f)} : vec2{0.f}; });
}

// A two by two grid with a fin, a third face on the edge between the grid's middle vertices on one side.
MeshData FinGrid() {
    auto data = Grid(2u);
    data.Positions.push_back({1.f, 0.f, 1.f});
    data.Positions.push_back({1.f, 1.f, 1.f});
    data.AddFace(std::array{1u, 4u, 10u, 9u});
    return data;
}
// A two by two grid whose first face winds the other way, which leaves its two inner edges with two faces winding one way.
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
    meshes.push_back({"UVSphere", primitive::CreateMesh(primitive::UVSphere{.Slices = 6u, .Stacks = 4u}, true)});
    meshes.push_back({"IcoSphere", primitive::CreateMesh(primitive::IcoSphere{.Subdivisions = 1u}, true)});
    meshes.push_back({"Torus", primitive::CreateMesh(primitive::Torus{.MajorSegments = 6u, .MinorSegments = 4u}, true)});
    meshes.push_back({"Circle", primitive::CreateMesh(primitive::Circle{.Segments = 5u}, true)});
    meshes.push_back({"Creased cube", primitive::CreateMesh(primitive::Cube{}, true), edge_pattern, vertex_pattern});
    meshes.push_back({"Creased edges", DartGrid(), edge_pattern});
    meshes.push_back({"Creased vertices", primitive::CreateMesh(primitive::Cylinder{.Slices = 5u}, true), {}, vertex_pattern});
    meshes.push_back({"Holes", DartGrid(), {}, {}, {0u, 5u, 10u}});
    meshes.push_back({"Creased holes", primitive::CreateMesh(primitive::Cube{}, true), edge_pattern, {}, {2u}});
    meshes.push_back({"Fin", WithCornerValues(FinGrid(), island)});
    meshes.push_back({"Flipped face", WithCornerValues(FlippedGrid(), island)});
    return meshes;
}

struct OracleMode {
    SubdivisionRules Rules;
    std::string Name() const {
        constexpr std::array Boundaries{"none", "edgeOnly", "edgeAndCorner"};
        constexpr std::array FaceVaryings{"none", "cornersOnly", "cornersPlus1", "cornersPlus2", "boundaries", "all"};
        if (Rules.Scheme == SubdivisionScheme::Bilinear) return "bilinear";
        return std::format("catmullClark {} {} {}", Boundaries[uint32_t(Rules.Boundary)], FaceVaryings[uint32_t(Rules.FaceVarying)], Rules.Triangles == TriangleSubdivision::Smooth ? "smooth" : "catmullClark");
    }
};
std::vector<OracleMode> OracleModes() {
    std::vector<OracleMode> modes{{{.Scheme = SubdivisionScheme::Bilinear}}};
    for (const auto boundary : {BoundaryInterpolation::None, BoundaryInterpolation::EdgeOnly, BoundaryInterpolation::EdgeAndCorner})
        for (uint32_t fvar = 0u; fvar <= uint32_t(FaceVaryingInterpolation::All); ++fvar)
            for (const auto triangles : {TriangleSubdivision::CatmullClark, TriangleSubdivision::Smooth}) {
                modes.push_back({{SubdivisionScheme::CatmullClark, boundary, FaceVaryingInterpolation(fvar), triangles}});
            }
    return modes;
}

using Uv = std::array<double, 2>;
// One level of a refined mesh: each face's vertices, positions, and each face corner's value.
struct Refined {
    std::vector<dvec3> Positions;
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

// Each vertex ordinal's index among the vertices on faces, in ordinal order, or InvalidOffset for a vertex on no face.
// OpenSubdiv refines only the faces, so the comparison leaves out a vertex on no face: an isolated vertex, or one that only wire edges reach.
std::vector<uint32_t> FaceVertexIndices(const Mesh &mesh) {
    std::vector<uint32_t> index(mesh.VertexCount(), InvalidOffset);
    for (const auto face : mesh.faces())
        for (const auto v : test::FaceVertices(mesh, face)) index[mesh.VertexOrdinal(v)] = 0u;
    for (uint32_t next = 0u; auto &i : index)
        if (i != InvalidOffset) i = next++;
    return index;
}

// The reference refinement of the base mesh's own topology, values and creases, at each level up to `levels`, without its hole faces.
// A vertex on a face and a wire edge is infinitely sharp, as Blender makes it, since OpenSubdiv takes no wire edges.
std::vector<Refined> Reference(const MeshStore &meshes, uint32_t id, const SubdivisionRules &rules, uint32_t levels) {
    const Mesh mesh{meshes, id};
    const auto &a = meshes.Arenas();
    const auto &record = meshes.Get(id);
    const auto index = FaceVertexIndices(mesh);
    std::vector<int> sizes;
    std::vector<Far::Index> loops, value_indices;
    std::vector<Value> values;
    std::map<std::tuple<uint32_t, float, float>, Far::Index> value_of;
    for (const auto face : mesh.faces()) {
        sizes.push_back(int(test::Valence(mesh, face)));
        for (const auto h : test::FaceHalfedges(mesh, face)) {
            const auto v = index[mesh.VertexOrdinal(test::ToVertex(mesh, h))];
            loops.push_back(Far::Index(v));
            const auto uv = a.CornerUvs[0].Get(record.CornerUvs[0], *h);
            const auto [it, inserted] = value_of.try_emplace({v, uv.x, uv.y}, Far::Index(values.size()));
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
    const auto scheme = rules.Scheme == SubdivisionScheme::Bilinear ? Sdc::SCHEME_BILINEAR : Sdc::SCHEME_CATMARK;
    const std::unique_ptr<Far::TopologyRefiner> refiner{Far::TopologyRefinerFactory<Far::TopologyDescriptor>::Create(descriptor, {scheme, options})};
    refiner->RefineUniform(Far::TopologyRefiner::UniformOptions{int(levels)});
    std::vector<Point> points(refiner->GetNumVerticesTotal());
    for (const auto v : mesh.vertices())
        if (const auto i = index[mesh.VertexOrdinal(v)]; i != InvalidOffset) points[i].P = dvec3{test::Position(mesh, v)};
    values.resize(refiner->GetNumFVarValuesTotal(0));
    const Far::PrimvarRefinerReal<double> primvars{*refiner};
    std::vector<Refined> result;
    Point *point = points.data();
    Value *value = values.data();
    for (uint32_t level = 1u; level <= levels; ++level) {
        Point *next_point = point + refiner->GetLevel(int(level) - 1).GetNumVertices();
        Value *next_value = value + refiner->GetLevel(int(level) - 1).GetNumFVarValues(0);
        primvars.Interpolate(int(level), point, next_point);
        primvars.InterpolateFaceVarying(int(level), value, next_value, 0);
        point = next_point;
        value = next_value;
        const auto &topology = refiner->GetLevel(int(level));
        Refined &refined = result.emplace_back();
        for (int v = 0; v < topology.GetNumVertices(); ++v) refined.Positions.push_back(point[v].P);
        for (int face = 0; face < topology.GetNumFaces(); ++face) {
            if (topology.IsFaceHole(face)) continue;
            const auto face_vertices = topology.GetFaceVertices(face);
            const auto face_values = topology.GetFaceFVarValues(face, 0);
            auto &loop = refined.Faces.emplace_back();
            auto &corner_values = refined.Values.emplace_back();
            for (int i = 0; i < face_vertices.size(); ++i) {
                loop.push_back(uint32_t(face_vertices[i]));
                corner_values.push_back(value[face_values[i]].V);
            }
        }
    }
    return result;
}

// The name of the Vec2 corner attribute that holds the texture coordinates.
constexpr std::string_view CornerUv{"uv"};

// The mesh's faces outside the hole attribute, with the positions of its vertices on faces.
// Its corner values pair the first coordinate of the corner attribute uv with the second of the texture coordinates, so both carried forms meet the reference.
Refined Cooked(const MeshStore &meshes, uint32_t id, uint32_t holes = InvalidOffset) {
    const Mesh mesh{meshes, id};
    const auto &a = meshes.Arenas();
    const auto &record = meshes.Get(id);
    const auto index = FaceVertexIndices(mesh);
    Refined refined;
    for (const auto v : mesh.vertices())
        if (index[mesh.VertexOrdinal(v)] != InvalidOffset) refined.Positions.emplace_back(test::Position(mesh, v));
    const auto uv = meshes.AttributeView<vec2>(meshes.FindAttribute(id, CornerUv));
    for (const auto face : mesh.faces()) {
        if (holes != InvalidOffset && meshes.AttributeView<bool>(holes)[*face]) continue;
        auto &loop = refined.Faces.emplace_back();
        auto &values = refined.Values.emplace_back();
        for (const auto h : test::FaceHalfedges(mesh, face)) {
            loop.push_back(index[mesh.VertexOrdinal(test::ToVertex(mesh, h))]);
            values.push_back({uv[*h].x, a.CornerUvs[0].Get(record.CornerUvs[0], *h).y});
        }
    }
    return refined;
}

// Expects the cooked level to hold the reference's vertices within the tolerance, its faces as the same loops of those vertices, and their corner values within the tolerance.
void ExpectEqual(const Refined &cooked, const Refined &reference, double extent, double value_extent, std::string_view label) {
    expect(cooked.Positions.size() == reference.Positions.size()) << label << "has" << cooked.Positions.size() << "vertices, the reference" << reference.Positions.size();
    expect(cooked.Faces.size() == reference.Faces.size()) << label << "has" << cooked.Faces.size() << "faces, the reference" << reference.Faces.size();
    if (cooked.Positions.size() != reference.Positions.size() || cooked.Faces.size() != reference.Faces.size()) return;
    const double tolerance = PositionTolerance * extent;
    std::vector<uint32_t> order(cooked.Positions.size());
    std::iota(order.begin(), order.end(), 0u);
    std::ranges::sort(order, {}, [&](uint32_t v) { return cooked.Positions[v].x; });
    std::vector<uint32_t> cooked_of(reference.Positions.size(), InvalidOffset);
    for (uint32_t r = 0u; r < reference.Positions.size(); ++r) {
        const auto p = reference.Positions[r];
        auto it = std::ranges::lower_bound(order, p.x - tolerance, {}, [&](uint32_t v) { return cooked.Positions[v].x; });
        double best = tolerance;
        for (; it != order.end() && cooked.Positions[*it].x <= p.x + tolerance; ++it) {
            const double distance = Length(cooked.Positions[*it] - p);
            if (distance <= best) {
                best = distance;
                cooked_of[r] = *it;
            }
        }
        expect(cooked_of[r] != InvalidOffset) << label << "has no vertex at reference vertex" << r << p.x << p.y << p.z;
    }
    if (std::ranges::contains(cooked_of, InvalidOffset)) return;
    // Coincident vertices, within a hundredth of the tolerance, are one point, which the least cooked vertex at its position identifies.
    const double coincident = .01 * tolerance;
    std::vector<uint32_t> point_of(cooked.Positions.size());
    for (uint32_t v = 0u; v < cooked.Positions.size(); ++v) {
        const auto p = cooked.Positions[v];
        point_of[v] = v;
        for (auto it = std::ranges::lower_bound(order, p.x - coincident, {}, [&](uint32_t w) { return cooked.Positions[w].x; }); it != order.end() && cooked.Positions[*it].x <= p.x + coincident; ++it) {
            if (Length(cooked.Positions[*it] - p) <= coincident) point_of[v] = std::min(point_of[v], *it);
        }
    }
    // Each face loop of points takes its least rotation, with its corner values in the same order.
    using Loop = std::vector<uint32_t>;
    const auto canonical = [&](const Loop &vertices, std::vector<Uv> values) {
        Loop loop;
        for (const auto v : vertices) loop.push_back(point_of[v]);
        auto least = loop;
        uint32_t first = 0u;
        for (uint32_t i = 1u; i < loop.size(); ++i) {
            std::ranges::rotate(loop, loop.begin() + 1);
            if (loop < least) {
                least = loop;
                first = i;
            }
        }
        std::ranges::rotate(values, values.begin() + first);
        return std::pair{std::move(least), std::move(values)};
    };
    std::multimap<Loop, std::vector<Uv>> cooked_faces;
    for (uint32_t face = 0u; face < cooked.Faces.size(); ++face) cooked_faces.insert(canonical(cooked.Faces[face], cooked.Values[face]));
    const double value_tolerance = ValueTolerance * value_extent;
    for (uint32_t face = 0u; face < reference.Faces.size(); ++face) {
        Loop loop;
        for (const auto v : reference.Faces[face]) loop.push_back(cooked_of[v]);
        const auto [key, values] = canonical(loop, reference.Values[face]);
        const auto [first, last] = cooked_faces.equal_range(key);
        expect(first != last) << label << "lacks reference face" << face;
        if (first == last) continue;
        // Faces on coincident points compare by the one whose values match, if any.
        const auto held = [&](const std::vector<Uv> &cooked_values, uint32_t i) {
            return std::abs(cooked_values[i][0] - values[i][0]) <= value_tolerance && std::abs(cooked_values[i][1] - values[i][1]) <= value_tolerance;
        };
        const auto it = std::find_if(first, last, [&](const auto &cooked_face) { return std::ranges::all_of(std::views::iota(0u, uint32_t(values.size())), [&](uint32_t i) { return held(cooked_face.second, i); }); });
        const auto &cooked_values = (it == last ? first : it)->second;
        for (uint32_t i = 0u; i < values.size(); ++i) {
            const auto [u, v] = cooked_values[i];
            expect(std::abs(u - values[i][0]) <= value_tolerance && std::abs(v - values[i][1]) <= value_tolerance)
                << label << "face" << face << "corner" << i << "holds" << u << v << "and the reference" << values[i][0] << values[i][1];
        }
    }
}

// Expects each of `levels` refinements of the mesh under `rules`, and the last level once its holes drop, to equal OpenSubdiv's.
void ExpectRefinesAsReference(GeometryFixture &f, uint32_t id, const SubdivisionRules &rules, uint32_t levels, std::string_view label) {
    auto &meshes = f.Store();
    {
        const Mesh mesh{meshes, id};
        const auto uv = meshes.AddAttribute(id, AttributeDomain::Corner, AttributeType::Vec2, CornerUv).value();
        const auto &record = meshes.Get(id);
        for (const auto face : mesh.faces())
            for (const auto h : test::FaceHalfedges(mesh, face)) meshes.SetAttribute<vec2>(uv, *h, std::array{meshes.Arenas().CornerUvs[0].Get(record.CornerUvs[0], *h)});
    }
    const auto reference = Reference(meshes, id, rules, levels);
    const auto base_level = Cooked(meshes, id, FindSubdivisionAttribute(meshes, id, HoleName));
    const double extent = test::Extent(base_level.Positions);
    double value_extent = 0.0;
    for (const auto &values : base_level.Values)
        for (const auto [u, v] : values) value_extent = std::max({value_extent, std::abs(u), std::abs(v)});
    const auto plan = PlanSubdivision(meshes, id, levels, rules);
    for (const auto &[level, task] : std::views::enumerate(plan.Levels)) {
        f.Run(task);
        ExpectEqual(Cooked(f.Store(), id, plan.HoleAttribute), reference[level], extent, value_extent, std::format("{} level {}", label, level + 1u));
    }
    if (auto task = HoleTask(f.Store(), id, plan.HoleAttribute, plan.AddsHoles)) f.Run(std::move(*task));
    // Only the faces of the last level outside the holes remain.
    const auto final_level = Cooked(f.Store(), id);
    expect(final_level.Faces.size() == reference.back().Faces.size() && Mesh{f.Store(), id}.FaceCount() == reference.back().Faces.size()) << label;
}
} // namespace

// The stages whose subdivision meshes author creases, corners, holes, rules or face-varying texture coordinates.
constexpr std::array CorpusSubdivisionStages{
    "external/usd-museum/museum.usda",
    "external/usd-assets/full_assets/OpenChessSet/assets/Pawn/Pawn_geom.usd",
    "external/usd-assets/full_assets/OpenChessSet/assets/Bishop/Bishop_geom.usd",
    "external/usd-assets/docs/PrimvarInterpolation/primvar_interpolation.usda",
    "external/usd-assets/test_assets/RelationshipEncapsulationTests/SublayeredInternalReferenceTest/hardware.modeling.usda",
    "external/usd-assets/test_assets/schemaTests/usdGeom/meshes/subdiv_bilinear/subdiv_bilinear.usda",
    "tests/fixtures/usd/primvars.usda",
};

// One test per mesh and rule set, each named for both, and one per corpus stage, whose imported subdivision meshes with their creases, corners and holes refine as OpenSubdiv refines them, all on one fixture.
void RegisterSubdivisionOracleTests() {
    constexpr uint32_t Levels = 3u;
    const auto fixture = std::make_shared<std::optional<GeometryFixture>>();
    for (const auto &base : OracleMeshes()) {
        for (const auto &mode : OracleModes()) {
            boost::ut::test(std::format("subdivision equals OpenSubdiv: {} {}", base.Name, mode.Name())) = [fixture, base, mode] {
                if (!*fixture) fixture->emplace();
                auto &f = **fixture;
                const auto id = f.Create(base.Source);
                auto &meshes = f.Store();
                {
                    const Mesh mesh{meshes, id};
                    // Each element's value by its ordinal.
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
                ExpectRefinesAsReference(f, id, mode.Rules, Levels, base.Name);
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
            if (!*fixture) fixture->emplace();
            auto &f = **fixture;
            const auto opened = usd::Open(std::filesystem::path{MESHEDITOR_SOURCE_DIR} / stage);
            expect(opened.has_value());
            if (!opened) return;
            auto scene = usd::ReadScene(*opened);
            expect(scene.has_value());
            if (!scene) return;
            uint32_t compared = 0;
            for (auto &mesh : scene->Meshes) {
                if (!mesh.Subdivision || mesh.Kind != usd::MeshKind::Polygons || mesh.Data.Positions.empty()) continue;
                ++compared;
                // The first texture coordinate set carries the corner values, or zeros without one.
                const auto corners = mesh.Data.FaceCorners.size();
                mesh.Attrs.TexCoords0 = mesh.Texcoords.empty() ? SourceValues<vec2>{std::vector<vec2>(corners), SourceDomain::Corner} : std::move(mesh.Texcoords.front().Values);
                const auto id = f.Create({.Data = std::move(mesh.Data), .Attrs = std::move(mesh.Attrs)});
                usd::WriteEdgeCreases(f.Store(), id, *mesh.Subdivision);
                ExpectRefinesAsReference(f, id, mesh.Subdivision->Rules, CorpusLevels, mesh.Path);
                f.Store().Release(id);
            }
            expect(compared > 0u);
        };
    }
}
