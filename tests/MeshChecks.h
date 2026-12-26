#pragma once

#include "MeshWalk.h"

#include <boost/ut.hpp>

#include <map>

namespace test {
inline std::string Describe(std::span<const vec3> points) {
    std::string text;
    for (const auto p : points) text += std::format("({:g} {:g} {:g}) ", p.x, p.y, p.z);
    return text;
}
// Recount live elements to verify selection roots, hidden sets and bounds.
inline void ExpectSelectionIndex(const MeshStore &meshes, uint32_t id) {
    if (!meshes.Get(id).SelectionSummary.Count) return;
    const Mesh mesh{meshes, id};
    const std::array elements{Element::Vertex, Element::Edge, Element::Face};
    const std::array domains{MeshStore::ElementDomain::Vertex, MeshStore::ElementDomain::Edge, MeshStore::ElementDomain::Face};
    for (uint32_t d = 0u; d < elements.size(); ++d) {
        const auto selection = meshes.GetSelectedElements(id, elements[d]);
        const auto hidden = meshes.GetHiddenElements(id, elements[d]);
        std::vector<uint32_t> expected_hidden, actual_hidden;
        std::vector<uint32_t> expected, actual;
        uint32_t live_count = 0u;
        vec3 sum{};
        // The summed lengths bound the rounding of a sum whose terms cancel.
        float magnitude = 0.f;
        AABB bounds;
        WithDomain(meshes.Arenas(), domains[d], [&](const auto &arena) {
            arena.ForEach(DomainRange(meshes.Get(id), domains[d]), [&](ElementHandle handle, uint32_t) {
                const auto v = handle.Value;
                ++live_count;
                const bool selected = selection.Contains(v);
                if (selected) expected.push_back(v);
                if (hidden.Contains(v)) {
                    expected_hidden.push_back(v);
                    boost::ut::expect(!selected);
                }
                if (d == 0u) {
                    const auto p = test::Position(mesh, he::VH{v});
                    bounds.Min = Min(bounds.Min, p);
                    bounds.Max = Max(bounds.Max, p);
                    if (selected) {
                        sum += p;
                        magnitude += Length(p);
                    }
                } else if (d == 2u) {
                    for (const auto vertex : test::FaceVertices(mesh, he::FH{v})) {
                        const auto p = test::Position(mesh, vertex);
                        bounds.Min = Min(bounds.Min, p);
                        bounds.Max = Max(bounds.Max, p);
                    }
                }
            });
        });
        std::ranges::sort(expected);
        selection.ForEach([&](uint32_t v) { actual.push_back(v); });
        boost::ut::expect(actual == expected);
        boost::ut::expect(selection.Count() == expected.size());
        const auto &root = meshes.GetSelectionRoot(id, elements[d]);
        boost::ut::expect(root.LiveCount == live_count);
        std::ranges::sort(expected_hidden);
        hidden.ForEach([&](uint32_t h) { actual_hidden.push_back(h); });
        boost::ut::expect(actual_hidden == expected_hidden);
        boost::ut::expect(root.Hidden == expected_hidden.size());
        boost::ut::expect(hidden.Count() == expected_hidden.size());
        boost::ut::expect(Length(root.PositionSum - sum) < 0.0001f * (1.f + magnitude));
        boost::ut::expect(root.Bounds == bounds) << "domain" << d << "root" << Describe(std::array{root.Bounds.Min, root.Bounds.Max}) << "elements" << Describe(std::array{bounds.Min, bounds.Max});
    }
}

// Compare wires and points with loose edges and isolated vertices and check triangles at the finest level.
inline void ExpectRenderedGeometry(const MeshStore &meshes, const Mesh &mesh) {
    std::array<uint32_t, 3> expected{mesh.TriangleIndexCount() / 3u, 0u, 0u};
    for (const auto edge : mesh.edges()) expected[1] += !mesh.GetConnectivity().FaceOf(test::Halfedge(mesh, edge));
    for (const auto vertex : mesh.vertices()) expected[2] += mesh.GetConnectivity().Incoming(vertex).y == 0u;
    std::array<uint32_t, 3> actual{};
    const auto &render = meshes.Render();
    const auto &record = meshes.Get(mesh.GetStoreId());
    const auto elements = render.MeshletTriangleIds.Get(record.MeshletTriangles.Values), corners = render.MeshletVertexCorners.Get(record.MeshletVertices.Values);
    uint32_t misplaced = 0u;
    render.Meshlets.ForEach(record.MeshletData, [&](ElementHandle, uint32_t address) {
        const auto &cluster = render.Meshlets.Get({address, 1u})[0];
        // Coarse clusters repeat points of the finest.
        if (cluster.Topology != 2u || cluster.RefinedGroup == InvalidOffset) actual[cluster.Topology] += cluster.TriangleCount;
        for (uint32_t i = 0u; cluster.Topology == 1u && i < cluster.TriangleCount; ++i) {
            const auto [from, to] = test::EdgeVertices(mesh, he::EH{elements[cluster.TriangleOffset + i]});
            misplaced += std::minmax(corners[cluster.VertexOffset + 2u * i], corners[cluster.VertexOffset + 2u * i + 1u]) != std::minmax(*from, *to);
        }
    });
    boost::ut::expect(misplaced == 0u) << misplaced << "lines drawn away from their edges";
    if (meshes.Get(mesh.GetStoreId()).GroupData.Count) actual[0] = expected[0];
    boost::ut::expect(actual == expected) << "rendered" << actual[0] << actual[1] << actual[2] << "elements" << expected[0] << expected[1] << expected[2];
}

// Triangle corners are halfedge handles.
inline std::vector<uvec3> RenderTriangles(const MeshStore &meshes, const Mesh &mesh, he::FH face, uint32_t count) {
    const auto &a = meshes.Arenas();
    const auto first = meshes.GetHandleValues(mesh.GetStoreId(), MeshStore::ElementDomain::Face, a.FaceTriangles)[*face];
    return meshes.GetHandleValues(mesh.GetStoreId(), MeshStore::ElementDomain::Triangle, a.Triangles).subspan(first, count) | std::ranges::to<std::vector>();
}
inline bool Simple(std::span<const vec3> points, vec3 normal, float extent) {
    const auto n = points.size();
    for (size_t i = 0u; i < n; ++i)
        for (size_t j = 0u; j < i; ++j)
            if (Length(points[i] - points[j]) <= 1e-6f * extent) return false;
    const auto u = Normalize(points[1] - points[0]), v = Cross(normal, u);
    const auto plane = [&](vec3 p) { return std::array{Dot(p - points[0], u), Dot(p - points[0], v)}; };
    const auto orient = [](std::array<float, 2> a, std::array<float, 2> b, std::array<float, 2> c) { return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]); };
    for (size_t i = 0u; i < n; ++i)
        for (size_t j = i + 2u; j < n; ++j) {
            if (i == 0u && j + 1u == n) continue;
            const auto a = plane(points[i]), b = plane(points[(i + 1u) % n]), c = plane(points[j]), d = plane(points[(j + 1u) % n]);
            if (orient(a, b, c) * orient(a, b, d) < 0.f && orient(c, d, a) * orient(c, d, b) < 0.f) return false;
        }
    return true;
}
// Require directed triangle edges to cancel against the face loop and simple planar faces to have consistent winding and single coverage.
// Exclude faces narrower than the triangulation epsilon because every possible triangle is within that tolerance.
inline void ExpectPolygonTessellation(const MeshStore &meshes, const Mesh &mesh) {
    for (const auto face : mesh.faces()) {
        std::vector<vec3> points;
        for (const auto vertex : test::FaceVertices(mesh, face)) points.push_back(test::Position(mesh, vertex));
        const auto origin = points.front();
        vec3 area{};
        for (uint32_t i = 1u; i + 1u < points.size(); ++i) area += Cross(points[i] - origin, points[i + 1u] - origin);
        const auto length = Length(area);
        if (!(length > 0.f)) continue;
        const auto normal = area / length;
        float extent = 0.f, height = 0.f, magnitude = 0.f;
        for (const auto p : points) {
            extent = std::max(extent, Length(p - origin));
            height = std::max(height, std::abs(Dot(p - origin, normal)));
            magnitude = std::max({magnitude, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
        }
        const bool planar = length > RelativePrecision * magnitude * extent && height <= 1e-5f * extent && Simple(points, normal, extent);
        // Accumulate area in double because float error in thin triangles can exceed the area tolerance.
        const numeric::dvec3 double_normal{normal};
        const auto signed_area = [&](vec3 a, vec3 b, vec3 c) { return Dot(Cross(numeric::dvec3{b} - numeric::dvec3{a}, numeric::dvec3{c} - numeric::dvec3{a}), double_normal); };
        double polygon_area = 0.0;
        for (uint32_t i = 1u; i + 1u < points.size(); ++i) polygon_area += signed_area(origin, points[i], points[i + 1u]);
        double triangle_area = 0.0;
        std::map<std::pair<uint32_t, uint32_t>, int> boundary;
        const auto edge = [&](uint32_t a, uint32_t b, int weight) { boundary[std::minmax(a, b)] += a < b ? weight : -weight; };
        std::set<uint32_t> corners;
        for (const auto h : test::FaceHalfedges(mesh, face)) {
            corners.insert(*h);
            edge(*mesh.GetConnectivity().Previous(h), *h, -1);
        }
        for (const auto triangle : RenderTriangles(meshes, mesh, face, uint32_t(points.size() - 2u))) {
            for (uint32_t k = 0u; k < 3u; ++k) {
                boost::ut::expect(corners.contains(triangle[k]));
                edge(triangle[k], triangle[(k + 1u) % 3u], 1);
            }
            const auto [a, b, c] = test::TrianglePositions(mesh, triangle);
            const auto area = signed_area(a, b, c);
            if (planar && area < -polygon_area * 1e-5) boost::ut::expect(false) << "triangle winds outside polygon" << Describe(points) << "triangle" << Describe(std::array{a, b, c}) << "area" << area;
            triangle_area += std::abs(area);
        }
        if (planar && !(std::abs(triangle_area - polygon_area) <= polygon_area * 1e-4)) boost::ut::expect(false) << "render triangles overlap or leave a gap" << Describe(points) << "triangles" << triangle_area << "polygon" << polygon_area;
        for (const auto &[ends, count] : boundary) boost::ut::expect(count == 0) << "triangle edge differs from polygon boundary" << ends.first << ends.second;
    }
}
} // namespace test
