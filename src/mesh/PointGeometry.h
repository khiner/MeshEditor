#pragma once

#include "SortUnique.h"
#include "gpu/PointGeometry.h"
#include "mesh/GeometrySelection.h"

#include <algorithm>
#include <expected>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

struct PointView {
    std::span<const uint32_t> Words;
    explicit operator bool() const { return !Words.empty(); }
    const PointGeometry &operator*() const { return *reinterpret_cast<const PointGeometry *>(Words.data()); }
    const PointGeometry *operator->() const { return &**this; }
    template<class T> std::span<const T> Get(uint32_t offset, uint32_t count) const {
        return offset ? std::span{reinterpret_cast<const T *>(Words.data() + offset), count} : std::span<const T>{};
    }
    auto Strands() const {
        return std::views::iota(0u, (*this)->Curves) | std::views::transform([view = *this](uint32_t c) { return StrandAt(view.Words, *view, c); });
    }
    auto Ids() const { return Get<uvec2>((*this)->Ids, (*this)->Controls); }
    auto Tangents() const { return Get<vec3>((*this)->Tangents, (*this)->Controls); }
    uint32_t Size(PointDomain domain) const { return PointFieldSize(domain, **this); }
    uint32_t Owner(uint32_t v) const { return (*this)->Owners ? Words[(*this)->Owners + v] : 0u; }
    Strand Curve(uint32_t v) const { return StrandAt(Words, **this, Owner(v)); }
    CurveStencil Span(uint32_t v) const {
        const auto &g = **this;
        return StencilOf(g.Basis, g.Wrap, g.Curves ? Curve(v) : Strand{}, v);
    }
    auto Indices(PointField field) const { return Get<int32_t>(field.Indices, Size(field.Domain)); }
    template<class T> T Value(PointField field, uint32_t i, T fallback) const {
        if (!field.Offset) return fallback;
        return Get<T>(field.Offset, field.Count)[field.Indices ? Words[field.Indices + i] : i];
    }
    template<class T> auto Hull(PointField field, uint32_t v, CurveStencil span, T fallback) const {
        return FieldHull(field.Domain, (*this)->Basis, span, Owner(v), [&](uint32_t i) { return Value(field, i, fallback); });
    }
};

// The neighboring blocks cover shared boundaries and opposite Bezier handles, including the periodic seam.
inline void SelectedPointBlocks(std::vector<uint32_t> &blocks, PointView shape, std::span<const SelectionBlock> masks, bool neighbors) {
    blocks.clear();
    const auto add = [&](uint32_t v) { blocks.push_back(v / MeshElementBlockSize); };
    for (uint32_t block = 0; block < masks.size(); ++block) {
        const auto &bits = masks[block];
        if (!std::ranges::any_of(bits, [](auto word) { return word != 0; })) continue;
        blocks.push_back(block);
        if (!neighbors) continue;
        const auto first = block * MeshElementBlockSize, end = std::min(first + MeshElementBlockSize, shape->Controls);
        const auto left = shape.Curve(first), right = shape.Curve(end - 1);
        if (first > left.First) add(first - 1);
        if (end < right.First + right.Count) add(end);
        if (shape->Wrap == CurveWrap::Periodic) {
            if (left.First < first && left.First + left.Count <= end + 1) add(left.First);
            if (right.First + right.Count > end && right.First + 1 >= first) add(right.First + right.Count - 1);
        }
    }
    if (neighbors) SortUnique(blocks);
}

struct PointLayout {
    PointGeometry Geometry{};
    uint32_t Words{PointHeaderWords};
    template<class T> uint32_t Allocate(size_t count) {
        static_assert(sizeof(T) % 4 == 0 && alignof(T) <= 4);
        if (count > (InvalidOffset - Words) / (sizeof(T) / 4)) throw std::length_error("Point geometry exceeds address space");
        return std::exchange(Words, Words + uint32_t(count * (sizeof(T) / 4)));
    }
    void Topology() {
        Allocate<uint32_t>(Geometry.Curves);
        Geometry.Owners = Geometry.Curves ? Allocate<uint32_t>(Geometry.Controls) : 0;
    }
    template<class T> PointField Field(PointDomain domain) {
        const auto count = PointFieldSize(domain, Geometry);
        return {domain, Allocate<T>(count), count};
    }
    // Remapped fields are dense. Keep radius last so changing its domain only moves the prefix once.
    void Pack(bool ids, auto domain) {
        auto &g = Geometry;
        Topology();
        const auto field = [&]<class T>(PointField PointGeometry::*member, T) {
            const auto d = domain(member);
            return d ? Field<T>(*d) : PointField{};
        };
        g.Orientation = field(&PointGeometry::Orientation, vec3{});
        g.Color = field(&PointGeometry::Color, vec3{});
        g.Opacity = field(&PointGeometry::Opacity, 0.f);
        if (g.Basis == PointBasis::Hermite) g.Tangents = Allocate<vec3>(g.Controls);
        g.Ids = ids ? Allocate<uvec2>(g.Controls) : 0;
        g.Radius = field(&PointGeometry::Radius, 0.f);
    }
};

struct PointBuilder : PointLayout {
    std::vector<uint32_t> Storage;

    template<class T> T *At(uint32_t offset) {
        Storage.resize(Words);
        return reinterpret_cast<T *>(Storage.data() + offset);
    }
    template<class T> uint32_t Append(std::span<const T> values) {
        const auto offset = Allocate<T>(values.size());
        std::ranges::copy(values, At<T>(offset));
        return offset;
    }
    std::vector<uint32_t> Finish() {
        *At<PointGeometry>(0) = Geometry;
        return std::move(Storage);
    }

    std::expected<void, std::string> Topology(PointBasis basis, CurveWrap wrap, uint32_t vertices, std::span<const int32_t> counts) {
        auto &g = Geometry;
        g.Basis = basis;
        g.Wrap = wrap;
        g.Controls = vertices;
        if (basis == PointBasis::Points) return {};
        if (wrap == CurveWrap::Pinned && !InteriorBasis(basis)) return std::unexpected{"requires B-spline or Catmull-Rom for pinned curves"};
        g.Curves = uint32_t(counts.size());
        PointLayout::Topology();
        auto *owners = At<uint32_t>(g.Owners);
        uint32_t first = 0;
        for (uint32_t i = 0; i < g.Curves; ++i) {
            const auto n = uint32_t(counts[i]);
            if (n > vertices - first || !ValidStrand(g, n)) return std::unexpected{"has invalid curveVertexCounts for its basis and wrap"};
            std::fill_n(owners + first, n, i);
            first += n;
            Storage[PointHeaderWords + i] = first;
        }
        if (first != vertices) return std::unexpected{"has curveVertexCounts that do not sum to the point count"};
        return {};
    }
};
