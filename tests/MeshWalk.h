#pragma once

#include "mesh/MeshStore.h"

namespace test {
inline Mesh::VH ToVertex(const Mesh &mesh, Mesh::HH h) {
    return Mesh::VH{mesh.GetStore().GetHandleValues(mesh.GetStoreId(), MeshStore::ElementDomain::Halfedge, mesh.GetStore().Arenas().FaceCorners)[*h]};
}
// Use the preceding halfedge to locate the origin on boundaries without an opposite.
inline Mesh::VH FromVertex(const Mesh &mesh, Mesh::HH h) {
    const auto &c = mesh.GetConnectivity();
    if (const auto opposite = c.Opposite(h)) return ToVertex(mesh, opposite);
    const auto previous = c.Previous(h);
    return previous ? ToVertex(mesh, previous) : Mesh::VH{};
}
inline Mesh::HH Halfedge(const Mesh &mesh, Mesh::EH e) { return mesh.GetConnectivity().EdgeHalfedge(*e); }
inline std::array<Mesh::VH, 2> EdgeVertices(const Mesh &mesh, Mesh::EH e) {
    const auto h = Halfedge(mesh, e);
    return {FromVertex(mesh, h), ToVertex(mesh, h)};
}
inline Mesh::HH Opposite(const Mesh &mesh, Mesh::HH h) { return mesh.GetConnectivity().Opposite(h); }
inline Mesh::FH Face(const Mesh &mesh, Mesh::HH h) { return mesh.GetConnectivity().FaceOf(h); }
// Zero-fill words beyond the attribute width.
inline AttributeValue AttributeWords(const MeshStore &meshes, uint32_t attribute, uint32_t handle) {
    return WithAttributeScalar(meshes.GetAttribute(attribute).Type, [&]<AttributeScalar T>() { return Words(meshes.AttributeView<T>(attribute)[handle]); });
}
inline void SetAttributeWords(MeshStore &meshes, uint32_t attribute, uint32_t handle, std::span<const uint32_t> words) {
    WithAttributeScalar(meshes.GetAttribute(attribute).Type, [&]<AttributeScalar T>() {
        T value{};
        std::memcpy(&value, words.data(), std::min(sizeof(T), words.size_bytes()));
        meshes.SetAttribute<T>(attribute, handle, std::span{&value, 1u});
    });
}
inline const vec3 &Position(const Mesh &mesh, Mesh::VH v) { return mesh.VertexValues()[*v].Position; }
inline vec3 Normal(const Mesh &mesh, Mesh::FH f) { return mesh.GetStore().GetHandleValues(mesh.GetStoreId(), MeshStore::ElementDomain::Face, mesh.GetStore().Arenas().BaseFaceNormals)[*f]; }
inline vec3 EdgeCenter(const Mesh &mesh, Mesh::EH e) {
    const auto [from, to] = EdgeVertices(mesh, e);
    return .5f * (Position(mesh, from) + Position(mesh, to));
}
inline std::array<vec3, 3> TrianglePositions(const Mesh &mesh, uvec3 corners) {
    const auto at = [&mesh](uint32_t c) { return Position(mesh, ToVertex(mesh, Mesh::HH{c})); };
    return {at(corners.x), at(corners.y), at(corners.z)};
}

// Stop on returning to the first halfedge or reaching a missing neighbor.
struct Circulation {
    using Step = Mesh::HH (*)(const Mesh &, Mesh::HH);
    struct Iterator {
        using difference_type = std::ptrdiff_t;
        using value_type = Mesh::HH;
        const Mesh *M{};
        Step Advance{};
        Mesh::HH Current{}, Start{};
        Mesh::HH operator*() const { return Current; }
        Iterator &operator++() {
            Current = Advance(*M, Current);
            if (Current == Start) Current = Mesh::HH{};
            return *this;
        }
        Iterator operator++(int) {
            auto before = *this;
            ++*this;
            return before;
        }
        bool operator==(const Iterator &other) const { return Current == other.Current; }
    };
    const Mesh *M;
    Step Advance;
    Mesh::HH Start;
    Iterator begin() const { return {M, Advance, Start, Start}; }
    Iterator end() const { return {M, Advance, Mesh::HH{}, Start}; }
};
inline Mesh::HH NextInFace(const Mesh &mesh, Mesh::HH h) { return mesh.GetConnectivity().Next(h); }
inline Circulation FaceHalfedges(const Mesh &mesh, Mesh::FH f) { return {&mesh, NextInFace, mesh.GetConnectivity().FaceHalfedge(*f)}; }
inline auto FaceVertices(const Mesh &mesh, Mesh::FH f) {
    return FaceHalfedges(mesh, f) | std::views::transform([&mesh](Mesh::HH h) { return ToVertex(mesh, h); });
}
inline uint32_t Valence(const Mesh &mesh, Mesh::FH f) { return uint32_t(std::ranges::distance(FaceHalfedges(mesh, f))); }
inline bool DistinctCorners(const Mesh &mesh) {
    for (const auto face : mesh.faces()) {
        auto loop = std::ranges::to<std::vector>(FaceVertices(mesh, face) | std::views::transform([](Mesh::VH v) { return *v; }));
        std::ranges::sort(loop);
        if (std::ranges::adjacent_find(loop) != loop.end()) return false;
    }
    return true;
}
inline vec3 Centroid(const Mesh &mesh, Mesh::FH f) {
    vec3 centroid{0};
    uint32_t count = 0;
    for (const auto v : FaceVertices(mesh, f)) {
        centroid += Position(mesh, v);
        ++count;
    }
    return centroid / float(count);
}
inline vec3 AreaVector(const Mesh &mesh, Mesh::FH f) {
    std::vector<vec3> corners;
    for (const auto v : FaceVertices(mesh, f)) corners.push_back(Position(mesh, v));
    vec3 area{};
    for (size_t i = 0; i < corners.size(); ++i) area += Cross(corners[i], corners[(i + 1) % corners.size()]);
    return .5f * area;
}
inline NamedAttributeView<vec2> Texcoords(const MeshStore &meshes, uint32_t id, std::string_view name = "st") { return meshes.AttributeView<vec2>(meshes.FindTexcoords(id, name)); }
inline vec4 ColorAt(const MeshStore &meshes, uint32_t id, uint32_t handle) {
    const auto color = meshes.AttributeView<vec3>(meshes.FindAttribute(id, ColorName))[handle];
    return {color.x, color.y, color.z, meshes.AttributeView<float>(meshes.FindAttribute(id, OpacityName))[handle]};
}
inline void AddColors(MeshAttributes &attributes, std::span<const vec4> colors, bool on_corners = true) {
    const auto rgb = colors | std::views::transform([](const vec4 &c) { return vec3{c.x, c.y, c.z}; }) | std::ranges::to<std::vector>();
    const auto opacity = colors | std::views::transform(&vec4::w) | std::ranges::to<std::vector>();
    for (auto a : {CustomAttributeOf(ColorName, AttributeType::Vec3, std::as_bytes(std::span{rgb})), CustomAttributeOf(OpacityName, AttributeType::Float, std::as_bytes(std::span{opacity}))}) {
        a.OnCorners = on_corners;
        attributes.Custom.push_back(std::move(a));
    }
}
inline void AddTangents(MeshAttributes &attributes, std::span<const vec4> tangents) {
    auto a = CustomAttributeOf(TangentName, AttributeType::Vec4, std::as_bytes(tangents));
    a.OnCorners = true;
    attributes.Custom.push_back(std::move(a));
}
} // namespace test
