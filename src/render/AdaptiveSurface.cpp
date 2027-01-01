#include "render/AdaptiveSurface.h"

#include "Profile.h"
#include "gpu/MeshletBoundsJob.h"
#include "gpu/MeshletLimit.h"
#include "gpu/SubdivisionMask.h"
#include "gpu/WideTree.h"
#include "mesh/MeshPipelines.h"
#include "mesh/MeshStore.h"
#include "metal/Dispatch.h"
#include "metal/PhysicalPages.h"
#include "numeric/MatrixMath.h"
#include "render/LodNodeRefit.h"

#include <bit>
#include <cmath>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace {
// Exact dyadic coordinates leave space for half edges at non-quad roots and transition vertices.
constexpr uint32_t Unit = 1u << SurfaceDomain::Bits;

void Check(bool valid) {
    if (!valid) throw std::invalid_argument("Invalid Catmull-Clark surface topology");
}
uint32_t IndexOf(uint64_t i) {
    if (i >= InvalidOffset) throw std::length_error("Subdivision surface address overflow");
    return uint32_t(i);
}

template<typename T>
NamedAttributeView<T> Tag(const Mesh &mesh, std::string_view name) {
    const auto &store = mesh.GetStore();
    const auto id = FindSubdivisionAttribute(store, mesh.GetStoreId(), name);
    return id == InvalidOffset ? NamedAttributeView<T>{} : store.AttributeView<T>(id);
}

// A bilinear UV chart is unchanged by Catmull-Clark if the transverse slopes agree
// across each smooth edge. Opposite face centers then average to the edge midpoint,
// and the edge and face averages at every interior vertex equal the vertex itself.
// This identity holds on the child quads as well. Linear boundaries need no test.
bool BilinearUvs(const Mesh &mesh, uint32_t source, NamedAttributeView<int32_t> index) {
    const auto &store = mesh.GetStore();
    for (auto name : {HoleName, EdgeCreaseName, VertexCreaseName})
        if (FindSubdivisionAttribute(store, mesh.GetStoreId(), name) != InvalidOffset) return false;
    const auto &conn = mesh.GetConnectivity();
    const auto uv = store.AttributeView<vec2>(source);
    const auto same = [&](he::HH h, he::HH t) { return index.GetOr(*h) == index.GetOr(*t) && uv.GetOr(*h) == uv.GetOr(*t); };
    const auto smooth = [&](he::HH h, he::HH t) {
        const auto a = uv.GetOr(*conn.Next(h)), b = uv.GetOr(*h), c = uv.GetOr(*conn.Previous(conn.Previous(t)));
        return double(a.x) + c.x == 2. * b.x && double(a.y) + c.y == 2. * b.y;
    };
    for (auto face : mesh.faces()) {
        const auto [begin, end] = conn.FaceRange(*face);
        if (end - begin != 4u) return false;
        for (uint32_t i = begin; i < end; ++i) {
            const he::HH h{i}, t = conn.Opposite(h);
            if (!t || *t < i || !conn.FaceOf(t)) continue;
            if (!same(h, conn.Previous(t)) || !same(t, conn.Previous(h))) continue;
            if (!smooth(h, t) || !smooth(t, h)) return false;
        }
    }
    return true;
}
} // namespace

// Map corners to their representative within each vertex fan. Both an authored split
// and a difference in value break continuity, as in the topology operator.
SurfaceChannel SurfaceChannelOf(const Mesh &mesh, const SubdivisionRules &rules, uint32_t attribute) {
    using Rule = SurfaceChannel::Rule;
    const auto &store = mesh.GetStore();
    const auto &a = store.GetAttribute(attribute);
    const auto mode = a.Interpolation;
    if (a.Domain == AttributeDomain::Vertex) return {mode == SurfaceInterpolation::Varying ? Rule::LinearVertex : Rule::Smooth};
    Check(a.Domain == AttributeDomain::Corner);
    const bool smooth = mode == SurfaceInterpolation::Vertex;
    if (!smooth && (rules.FaceVarying == FaceVaryingInterpolation::All || (mode != SurfaceInterpolation::Automatic && mode != SurfaceInterpolation::FaceVarying)))
        return {Rule::LinearCorner};
    const auto id = mesh.GetStoreId();
    const auto indices = FindCornerIndices(store, id, a.NameView());
    const auto index = indices == InvalidOffset ? NamedAttributeView<int32_t>{} : store.AttributeView<int32_t>(indices);
    if (!smooth && a.Type == AttributeType::Vec2 && rules.FaceVarying == FaceVaryingInterpolation::Boundaries &&
        rules.Boundary != BoundaryInterpolation::None && BilinearUvs(mesh, attribute, index)) return {Rule::LinearCorner};
    const auto vertices = mesh.CornerVertices();
    SurfaceChannel channel{smooth ? Rule::CornerVertex : Rule::FaceVarying};
    std::vector<uint32_t> first(mesh.VertexValues().size(), InvalidOffset), next;
    channel.Indices.reserve(mesh.HalfEdgeCount());
    WithAttributeScalar(a.Type, [&]<typename T> {
        const auto values = store.AttributeView<T>(attribute);
        ForEachSurfaceCorner(mesh, [&](uint32_t h) {
            auto &head = first[vertices[h]];
            auto i = head;
            for (; i != InvalidOffset; i = next[i]) {
                auto other = channel.Handles[i];
                if (index.GetOr(h) == index.GetOr(other) && values.GetOr(h) == values.GetOr(other)) break;
            }
            if (i == InvalidOffset) {
                Check(!smooth || head == InvalidOffset);
                channel.Split |= head != InvalidOffset;
                next.push_back(head);
                i = head = IndexOf(channel.Handles.size());
                channel.Handles.push_back(h);
            }
            channel.Indices.push_back(i);
        });
    });
    if (smooth || (!channel.Split && mesh.HasClosedSurface())) return {Rule::CornerVertex, {}, std::move(channel.Handles)};
    return channel;
}

namespace {

uint32_t ControlCount(const SurfaceTable &t) {
    return IndexOf(t.Inputs.size() + t.Rows.size() - 1);
}
uint32_t FinishRow(SurfaceTable &t) {
    Check(t.Rows.back() < t.Weights.size());
    t.Rows.push_back(IndexOf(t.Weights.size()));
    return ControlCount(t) - 1;
}
void FinishStage(SurfaceTable &t) {
    const auto end = ControlCount(t);
    if (end > (t.Stages.empty() ? t.Inputs.size() : t.Stages.back())) t.Stages.push_back(end);
}

} // namespace

// Stencils are local to a cage. A cache can publish the same topology from different arena blocks on every frame.
store::Hash128 SurfaceTopology(const Mesh &mesh, const SubdivisionRules &p, std::span<const SurfaceChannel> channels) {
    const auto &store = mesh.GetStore();
    const auto id = mesh.GetStoreId();
    const auto &conn = mesh.GetConnectivity();
    const auto &record = store.Get(id);
    const auto vertices = mesh.CornerVertices();
    const auto holes = Tag<bool>(mesh, HoleName);
    const auto corners = Tag<float>(mesh, VertexCreaseName);
    const auto creases = Tag<float>(mesh, EdgeCreaseName);
    // Hash the live topology in bounded chunks. Arena padding and material
    // assignments are independent of the masks and the dyadic partition.
    std::array<uint32_t, 1024> words;
    size_t count = 0;
    store::Hash128 result{};
    const auto append = [&](auto data) {
        const auto hash = store::HashBytes(std::as_bytes(data));
        result = {store::Mix64(result.A ^ hash.A), store::Mix64(result.B + hash.B)};
    };
    const auto add = [&](std::initializer_list<uint32_t> values) {
        if (count + values.size() > words.size()) {
            append(std::span{words}.first(count));
            count = 0;
        }
        for (auto word : values) words[count++] = word;
    };
    add({uint32_t(p.Boundary), uint32_t(p.Triangles), uint32_t(p.FaceVarying)});
    add({uint32_t(mesh.VertexValues().size()), uint32_t(conn.EdgeHalfedgeValues.size()), mesh.FaceCount()});
    for (auto f : mesh.faces()) {
        const auto [start, end] = conn.FaceRange(*f);
        add({*f, start, end, uint32_t(holes.GetOr(*f))});
        for (uint32_t h = start; h < end; ++h) {
            const auto v = vertices[h], e = conn.HalfedgeEdgeValues[h];
            add({v, e, std::bit_cast<uint32_t>(corners.GetOr(v)), std::bit_cast<uint32_t>(creases.GetOr(e))});
        }
    }
    // A wire attached to a different face corner changes which limit vertex is pinned.
    if (record.RenderTopologies & 2u)
        for (auto edge : mesh.edges()) {
            const auto h = conn.EdgeHalfedge(*edge);
            if (!conn.FaceOf(h)) add({*edge, vertices[*h], vertices[*conn.Opposite(h)]});
        }
    if (record.RenderTopologies & 4u)
        for (auto v : mesh.vertices())
            if (!conn.Incoming(v).y) add({*v});
    append(std::span{words}.first(count));
    for (const auto &channel : channels) {
        const std::array header{uint32_t(channel.Interpolation), uint32_t(channel.Indices.size()), uint32_t(channel.Handles.size())};
        append(std::span{header});
        append(std::span{channel.Indices});
        append(std::span{channel.Handles});
    }
    return result;
}

bool AdaptiveGeometry(const Mesh &mesh) {
    const auto &record = mesh.GetStore().Get(mesh.GetStoreId());
    return mesh.FaceCount() && !record.CageDeform && !record.PointData.Count;
}

static std::vector<uint32_t> EdgeIncidence(const Mesh &mesh) {
    const auto &conn = mesh.GetConnectivity();
    std::vector<uint32_t> sides(conn.EdgeHalfedgeValues.size());
    ForEachSurfaceCorner(mesh, [&](uint32_t h) { ++sides[conn.HalfedgeEdgeValues[h]]; });
    return sides;
}

bool CanCompileSurface(const Mesh &mesh, BoundaryInterpolation boundary) {
    const auto &conn = mesh.GetConnectivity();
    const auto holes = Tag<bool>(mesh, HoleName);
    // An empty result must stay with the polygon operator so the cage never shows through.
    const auto vertices = mesh.CornerVertices();
    std::vector<bool> open;
    if (boundary == BoundaryInterpolation::None && conn.UnpairedCornerCount) {
        open.resize(mesh.VertexValues().size());
        const auto sharp = Tag<float>(mesh, EdgeCreaseName);
        const auto sides = EdgeIncidence(mesh);
        for (auto e : mesh.edges()) {
            if (sides[*e] != 1 || sharp.GetOr(*e) >= 10.f) continue;
            const auto h = conn.EdgeHalfedge(*e);
            open[vertices[*h]] = open[vertices[*conn.Previous(h)]] = true;
        }
    }
    for (auto f : mesh.faces()) {
        if (holes.GetOr(*f)) continue;
        const auto [first, end] = conn.FaceRange(*f);
        if (open.empty() || std::ranges::none_of(vertices.subspan(first, end - first), [&](uint32_t v) { return open[v]; })) return true;
    }
    return false;
}

namespace {
// Each child is the quad at a parent corner. A level retains just the stars of
// the vertices of unresolved faces. These also supply every diagonal of a regular net.
struct Sector {
    uint32_t V, E, F, Link, Spoke{InvalidOffset};
};
SurfaceDomain ChildDomain(SurfaceDomain d, uint32_t corner) {
    d.Span /= 2;
    if (corner == 1 || corner == 2) d.X += d.Span;
    if (corner >= 2) d.Y += d.Span;
    return d;
}
struct SplineFace {
    uint32_t First, Size;
    SurfaceDomain Domain;
    uint32_t Center{InvalidOffset};
    uint32_t Patch{InvalidOffset};
};
struct SplineEdge {
    uint32_t A{InvalidOffset}, B{InvalidOffset}, Count{};
    float Sharp{};
    uint32_t Center{InvalidOffset}, Half[2]{InvalidOffset, InvalidOffset};
    uint32_t Run{InvalidOffset};
    bool Split{};
};
struct SplineVertex {
    float Sharp{};
    uint32_t First{InvalidOffset}, Count{}, Child{InvalidOffset};
    bool Broken{}, Active{}, Straight{}, Refine{}, Irregular{}, Transient{};
    uint32_t Knot{InvalidOffset};
    uvec2 Plane{InvalidOffset, InvalidOffset};
};
struct SplineLevel {
    std::vector<Sector> Corners;
    std::vector<SplineFace> Faces;
    std::vector<SplineEdge> Edges;
    std::vector<SplineVertex> Vertices;

    auto Ring(const SplineFace &f) const { return std::span{Corners}.subspan(f.First, f.Size); }
    uint32_t Next(uint32_t h) const {
        const auto &f = Faces[Corners[h].F];
        return h + 1 == f.First + f.Size ? f.First : h + 1;
    }
    uint32_t Prev(uint32_t h) const {
        const auto &f = Faces[Corners[h].F];
        return h == f.First ? h + f.Size - 1 : h - 1;
    }
    uint32_t Across(uint32_t h) const {
        const auto &e = Edges[Corners[h].E];
        return h == e.A || e.B == InvalidOffset ? e.B : e.A;
    }
    void Add(uint32_t v, uint32_t e) {
        auto &a = Vertices[v];
        auto &b = Edges[e];
        const auto h = IndexOf(Corners.size());
        Corners.push_back({v, e, IndexOf(Faces.size() - 1), a.First});
        a.First = h;
        ++a.Count;
        if (!b.Count++) b.A = h;
        else b.B = h;
    }
    void Connect(bool base, BoundaryInterpolation boundary) {
        for (auto &e : Edges) {
            if (!e.Count) continue;
            if (e.Count == 2 && Corners[e.A].V != Corners[e.B].V) continue;
            e.B = InvalidOffset;
            if (!base) continue;
            if (boundary == BoundaryInterpolation::None && e.Count == 1 && e.Sharp < 10.f) {
                for (auto h : {e.A, Prev(e.A)})
                    for (auto c = Vertices[Corners[h].V].First; c != InvalidOffset; c = Corners[c].Link)
                        Faces[Corners[c].F].Domain.Root = InvalidOffset;
            }
            e.Sharp = 10.f;
        }
        for (auto &v : Vertices) {
            if (!v.Count) continue;
            auto first = v.First;
            for (auto h = first; h != InvalidOffset; h = Corners[h].Link)
                if (Across(h) == InvalidOffset) {
                    first = h;
                    break;
                }
            uint32_t count = 0;
            auto h = first;
            do {
                h = Across(Next(h));
                ++count;
            } while (h != first && h != InvalidOffset && count < v.Count);
            v.Broken = count != v.Count || (h == InvalidOffset && Edges[Corners[first].E].Count > 1);
            if (v.Broken) {
                if (!base) continue;
                // Keep a crease where sheets pass between the same two non-manifold edges.
                uint32_t a = InvalidOffset, b = InvalidOffset;
                for (auto c = v.First; c != InvalidOffset; c = Corners[c].Link) {
                    if (Across(c) != InvalidOffset) continue;
                    const auto from = Corners[c].E;
                    auto end = c;
                    while (Across(Next(end)) != InvalidOffset) end = Across(Next(end));
                    const auto to = Corners[Next(end)].E;
                    if (a == InvalidOffset) {
                        a = std::min(from, to);
                        b = std::max(from, to);
                    }
                    if (from == to || a != std::min(from, to) || b != std::max(from, to) || Edges[from].Count <= 2 || Edges[to].Count != Edges[from].Count) {
                        v.Sharp = 10.f;
                        break;
                    }
                }
                if (a == InvalidOffset) v.Sharp = 10.f;
                continue;
            }
            v.First = first;
            if (base && v.Count == 1 && boundary == BoundaryInterpolation::EdgeAndCorner) v.Sharp = 10.f;
        }
    }
    template<class Fn> void Fan(const SplineVertex &v, Fn fn) const {
        auto h = v.First;
        for (uint32_t i = 0; i < v.Count; ++i) {
            fn(h);
            h = v.Broken ? Corners[h].Link : Across(Next(h));
        }
    }
    // Each edge contributes once, including the last edge of an open fan.
    // A broken crease can have several sheets sharing the same two ends.
    void FanEdges(const SplineVertex &v, auto visit) const {
        uint32_t a = InvalidOffset, b = InvalidOffset;
        Fan(v, [&](uint32_t h) {
            const auto edge = [&](uint32_t k, bool out) {
                const auto e = Corners[k].E;
                if (v.Broken && Across(k) == InvalidOffset) {
                    if (e == a || e == b) return;
                    (a == InvalidOffset ? a : b) = e;
                }
                visit(e, h, out);
            };
            edge(h, false);
            if (Across(Next(h)) == InvalidOffset) edge(Next(h), true);
        });
    }
};

// The first split defines all bilinear roots. Share one mean per polygon
// and one midpoint per vertex-interpolated edge or face-varying side.
void CompileLinear(const Mesh &mesh, const SplineLevel &l, const SurfacePlan &plan, SurfaceTable &out, bool vertex) {
    if (vertex) out.Inputs = plan.Inputs;
    else {
        out.Inputs.reserve(l.Corners.size());
        ForEachSurfaceCorner(mesh, [&](uint32_t h) { out.Inputs.push_back(h); });
    }
    std::vector<uint32_t> mids;
    const auto input = [&](uint32_t h) { return vertex ? l.Corners[h].V : h; };
    out.LinearRoots.reserve(plan.Roots.size());
    for (const auto &f : l.Faces) {
        const auto first = f.First;
        if (f.Size == 4) {
            out.LinearRoots.push_back({input(first), input(first + 1), input(first + 2), input(first + 3)});
            continue;
        }
        const auto end = first + f.Size;
        for (auto h = first; h < end; ++h) out.Weights.push_back({input(h), 1.f / f.Size});
        const auto center = FinishRow(out);
        const auto base = out.LinearRoots.size();
        if (vertex && mids.empty()) mids.resize(l.Edges.size(), InvalidOffset);
        for (auto h = first; h < end; ++h) {
            const auto k = l.Next(h);
            const auto edge = l.Corners[k].E;
            auto mid = vertex ? mids[edge] : InvalidOffset;
            if (mid == InvalidOffset) {
                out.Weights.push_back({input(h), .5f});
                out.Weights.push_back({input(k), .5f});
                mid = FinishRow(out);
                if (vertex) mids[edge] = mid;
            }
            out.LinearRoots.push_back({input(h), mid, center, h == first ? 0u : out.LinearRoots.back().y});
        }
        out.LinearRoots[base].w = out.LinearRoots.back().y;
    }
    FinishStage(out);
    if (out.Stages.empty() && std::ranges::all_of(out.Inputs, [&](auto i) { return i < out.Inputs.size(); })) {
        for (auto &root : out.LinearRoots)
            for (uint32_t j = 0; j < 4; ++j) root[j] = out.Inputs[root[j]];
        std::iota(out.Inputs.begin(), out.Inputs.end(), 0u);
    }
}

struct SectorMask {
    uint32_t A{InvalidOffset}, B{};
    float Sharp{};
};

// Masks and control indices are per value, so a seam never disconnects positions.
struct SplineField {
    SurfaceTable *Table;
    bool Geometry;
    std::vector<uint32_t> Values, NextValues, Points, Mids, Means;
    std::vector<SectorMask> Masks;
    std::vector<uint8_t> Seams;
    std::vector<uint32_t> Order;
    using Mode = FaceVaryingInterpolation;

    void Initialize(const SplineLevel &level) {
        const auto n = level.Corners.size();
        Check(Values.size() == n);
        Frames.clear();
        Points.assign(n, InvalidOffset);
        Mids.assign(n, InvalidOffset);
        Means.assign(level.Faces.size(), InvalidOffset);
        Masks.assign(n, {});
        Seams.assign(level.Edges.size(), 0);
        if (Geometry) return;
        for (auto [i, e] : std::views::enumerate(level.Edges))
            Seams[i] = e.B == InvalidOffset ? e.Count > 1 : Values[e.A] != Values[level.Prev(e.B)] || Values[e.B] != Values[level.Prev(e.A)];
    }
    bool Cut(const SplineLevel &l, uint32_t h) const {
        const auto e = l.Corners[h].E;
        return Seams[e] || l.Edges[e].Sharp >= 10.f;
    }
    // A regular interior has four quads. A boundary has two on its smooth side.
    // A pinned corner has one. All other configurations need another step.
    void Classify(const SplineLevel &l, SplineVertex &v, Mode mode) {
        Order.clear();
        bool finite = v.Sharp > 0 && v.Sharp < 10.f;
        bool quads = true, seam = false;
        uint32_t hard = 0;
        l.Fan(v, [&](uint32_t h) {
            Order.push_back(h);
            const auto &c = l.Corners[h];
            quads &= l.Faces[c.F].Size == 4;
            const auto s = l.Edges[c.E].Sharp;
            finite |= s > 0 && s < 10.f;
            seam |= Seams[c.E];
            hard += s >= 10.f;
        });
        v.Transient = finite;
        const auto n = v.Count;
        const bool open = l.Across(v.First) == InvalidOffset;
        hard += uint32_t(open);
        const bool linear = mode == Mode::Boundaries;
        const bool corners = mode != Mode::None;
        const bool mismatch = !Geometry && (seam || (open && (linear || (corners && n == 1))));
        const auto regular = [&](uint32_t h, bool pinned, bool crease, bool smooth) {
            if (l.Faces[l.Corners[h].F].Domain.Root == InvalidOffset) return true;
            if (finite || !quads) return false;
            const bool a = Cut(l, h), b = Cut(l, l.Next(h));
            if (a && b) return pinned;
            if (!a && !b) return smooth && n == 4;
            if (!crease) return false;
            if (a) {
                auto next = l.Across(l.Next(h));
                return next != InvalidOffset && Cut(l, l.Next(next));
            }
            auto prev = l.Across(h);
            return prev != InvalidOffset && Cut(l, l.Prev(prev));
        };
        // A split non-manifold edge contributes an independent two-face
        // boundary to each sheet, even when the parent vertex was pinned.
        if (v.Broken && v.Straight && mismatch) {
            for (auto h : Order) {
                if (!Cut(l, h)) continue;
                const auto other = l.Across(l.Next(h));
                Check(other != InvalidOffset);
                Masks[h] = Masks[other] = {l.Prev(h), l.Next(other), float(linear)};
            }
            return;
        }
        if (!mismatch || v.Broken || linear) {
            for (auto h : Order) {
                auto &mask = Masks[h];
                if (mismatch) mask = {h, h, 1.f};
                const bool crease = mismatch ? linear && v.Straight : (hard == 2 || v.Broken) && !v.Sharp;
                v.Irregular |= !regular(h, v.Sharp >= 10.f || hard > 2 || mismatch, crease, !mismatch && !hard && !v.Sharp && !v.Broken);
            }
            return;
        }
        // Group equal values in fan order. An edge is a seam at both ends
        // even when only the far endpoint has distinct values (a dart).
        std::vector<SubdivisionSpan> spans;
        std::unordered_map<uint32_t, uint32_t> wide;
        for (uint32_t i = 0; i < n; ++i) {
            const auto h = Order[i];
            // Reuse the mask index until the span is complete.
            auto &index = Masks[h].A;
            index = uint32_t(spans.size());
            if (n > 16) index = wide.try_emplace(Values[h], index).first->second;
            else {
                const auto it = std::ranges::find(Order, Values[h], [&](auto k) { return Values[k]; });
                if (*it != h) index = Masks[*it].A;
            }
            if (index == spans.size()) spans.emplace_back();
            auto &s = spans[index];
            ++s.Size;
            if ((i == 0 && open) || Seams[l.Corners[h].E]) {
                ++s.Starts;
                s.First = h;
            } else s.Crease(l.Edges[l.Corners[h].E].Sharp);
            if ((i + 1 == n && open) || Seams[l.Corners[l.Next(h)].E]) s.Last = h;
        }
        const bool plus2 = mode == Mode::CornersPlus2, dependent = plus2 || mode == Mode::CornersPlus1;
        bool fixed = v.Sharp >= 10.f || (dependent && spans.size() > 2) || (plus2 && spans.size() == 1 && !open);
        if (dependent && spans.size() == 2)
            for (const auto &s : spans) fixed |= s.Pinned(plus2);
        for (auto h : Order) {
            const auto index = Masks[h].A;
            const auto &s = spans[index];
            const bool pin = fixed || s.Pinned(corners);
            auto active = s;
            if (dependent && spans.size() == 2 && !s.Sharp && !v.Sharp) active = spans[1 - index];
            active.Crease(v.Sharp);
            const float w = pin || active.Hold ? 1.f : active.Blend();
            Masks[h] = {l.Prev(s.First), l.Next(s.Last), w};
            v.Irregular |= !regular(h, pin, !pin, false);
        }
    }

    SurfacePatch Net(const SplineLevel &l, const SplineFace &f) const {
        SurfacePatch p{};
        constexpr uint32_t indices[4][4] = {{5, 1, 2, 0}, {6, 7, 11, 3}, {10, 14, 13, 15}, {9, 8, 4, 12}};
        for (uint32_t j = 0; j < 4; ++j) {
            auto h = f.First + j;
            const auto &[center, a, b, diag] = indices[j];
            p.Controls[center] = Values[h];
            auto out = l.Next(h);
            if (Cut(l, out)) {
                p.Boundary |= 1u << j;
                continue;
            }
            const auto side = l.Across(out), s = l.Next(side);
            p.Controls[a] = Values[s];
            p.Controls[b] = Values[l.Next(s)];
            if (!Cut(l, h)) p.Controls[diag] = Values[l.Next(l.Next(l.Across(s)))];
        }
        return p;
    }
    void Add(uint32_t i, float w) {
        if (w) {
            Check(i != InvalidOffset);
            Table->Weights.push_back({i, w});
        }
    }
    uint32_t Mean(const SplineLevel &l, uint32_t f) {
        auto &i = Means[f];
        if (i != InvalidOffset) return i;
        const auto &face = l.Faces[f];
        for (uint32_t j = 0; j < face.Size; ++j) Add(Values[face.First + j], 1.f / face.Size);
        return i = FinishRow(*Table);
    }
    uint32_t Mid(const SplineLevel &l, uint32_t h, bool smooth) {
        const auto &c = l.Corners[h];
        const auto &e = l.Edges[c.E];
        auto &id = Mids[Seams[c.E] ? h : e.A];
        if (id != InvalidOffset) return id;
        const auto other = l.Across(h);
        const float w = other == InvalidOffset || Seams[c.E] ? 0.f : SubdivisionFaceWeight(smooth, l.Faces[c.F].Size == 3, l.Faces[l.Corners[other].F].Size == 3, e.Sharp);
        Add(Values[h], .5f - w);
        Add(Values[l.Prev(h)], .5f - w);
        if (w) {
            Add(Means[c.F], w);
            Add(Means[l.Corners[other].F], w);
        }
        return id = FinishRow(*Table);
    }
    uint32_t Point(const SplineLevel &l, uint32_t h, bool limit) {
        auto &id = Points[h];
        if (id != InvalidOffset) return id;
        const auto &v = l.Vertices[l.Corners[h].V];
        const auto &rule = Masks[h];
        if (rule.A != InvalidOffset) {
            if (rule.Sharp == 1.f) return id = Values[h];
            auto &sector = Points[l.Next(rule.A)];
            if (sector != InvalidOffset) return id = sector;
            const float w = limit ? 1.f / 6.f : .125f * (1.f - rule.Sharp);
            Add(Values[h], 1.f - 2 * w);
            Add(Values[rule.A], w);
            Add(Values[rule.B], w);
            return id = sector = FinishRow(*Table);
        }
        if (v.Sharp >= 10.f) return id = Values[h];
        SubdivisionFan fan{};
        l.FanEdges(v, [&](uint32_t e, uint32_t, bool) { fan.Add(e, l.Edges[e].Sharp); });
        const auto mask = fan.Mask(v.Count, v.Sharp, limit);
        if (mask.Vertex == 1.f) return id = Values[h];
        // Limit rings contain only quads. Fold their means into the center,
        // edge neighbors and diagonals without a separate evaluation stage.
        const float diagonal = limit ? .25f * mask.FaceWeight() : 0.f;
        Add(Values[h], mask.Vertex + v.Count * diagonal);
        l.FanEdges(v, [&](uint32_t e, uint32_t k, bool out) { Add(Values[out ? l.Next(k) : l.Prev(k)], mask.EdgeWeight(e) + 2.f * diagonal); });
        if (mask.Smooth) l.Fan(v, [&](uint32_t k) {
            if (limit) Add(Values[l.Next(l.Next(k))], diagonal);
            else Add(Means[l.Corners[k].F], mask.FaceWeight());
        });
        id = FinishRow(*Table);
        l.Fan(v, [&](uint32_t k) { if (Values[k] == Values[h]) Points[k] = id; });
        return id;
    }

    // One oriented limit frame per smooth fan or crease sector. The two rows
    // represent points offset from the limit so translation cancels on the GPU.
    std::vector<uvec2> Frames;
    void SectorOf(const SplineLevel &l, uint32_t h, auto visit) const {
        const auto &v = l.Vertices[l.Corners[h].V];
        for (uint32_t i = 0; !Cut(l, h); ++i) {
            if (i == v.Count) return l.Fan(v, visit);
            h = l.Prev(l.Across(h));
        }
        for (;;) {
            visit(h);
            if (Cut(l, l.Next(h))) return;
            h = l.Across(l.Next(h));
        }
    }
    uvec2 Frame(const SplineLevel &l, uint32_t h) {
        if (Frames.empty()) Frames.assign(Values.size(), {InvalidOffset, InvalidOffset});
        if (Frames[h].x != InvalidOffset) return Frames[h];
        Order.clear();
        SectorOf(l, h, [&](uint32_t k) { Order.push_back(k); });
        const auto first = Order.front();
        const auto &v = l.Vertices[l.Corners[h].V];
        const auto p = Points[h];
        const auto n = IndexOf(Order.size());
        const bool open = Cut(l, first);
        const auto prev = [&](uint32_t a) { return Values[l.Prev(a)]; };
        const auto next = [&](uint32_t a) { return Values[l.Next(a)]; };
        const auto diag = [&](uint32_t a) { return next(l.Next(a)); };
        if (v.Plane.x != InvalidOffset) return v.Plane;
        if (n == 1 || (open && v.Sharp >= 10.f)) return {next(Order.back()), prev(first)};
        const double angle = std::numbers::pi * (open ? 1 : 2) / n;
        const auto c = std::cos(angle);
        const auto row = [&](bool second) {
            Add(p, 1.f);
            if (open && !second) {
                Add(next(Order.back()), .5f);
                Add(prev(first), -.5f);
                return FinishRow(*Table);
            }
            const float w = float(open ? 1. / (n * (3. + c)) : 1. / n);
            if (open) {
                const double r = (1. + c) / std::sin(angle);
                Add(Values[h], float(4 * r * (c - 1)) * w);
                const auto b = float(-r * (1. + 2 * c)) * w;
                Add(prev(first), b);
                Add(next(Order.back()), b);
            }
            // The transverse boundary mode and both closed modes share the same harmonic stencil.
            const float a = open ? 1.f : float(4. / (1. + c + std::cos(angle * .5) * std::sqrt(2. * (9. + c))));
            float current = second ? 0.f : w;
            for (uint32_t i = 0; i < n; ++i) {
                const double t = (i + 1) * angle;
                const float following = float(second ? std::sin(t) : std::cos(t)) * (second && !open ? -w : w);
                Add(prev(Order[i]), 4.f * current);
                Add(diag(Order[i]), a * (current + following));
                current = following;
            }
            return FinishRow(*Table);
        };
        const uvec2 result{row(false), row(true)};
        for (auto a : Order) Frames[a] = result;
        return result;
    }
};

// Bound all descendants on this side of each seam. Sectors at a wide vertex
// share one set of support indices and one geometric envelope.
void Support(SurfacePlan &plan, const SplineLevel &l, SplineField &a, const SplineFace &f, SurfacePatch &p, std::vector<uint32_t> &rings) {
    auto &support = plan.Support;
    uint32_t center = InvalidOffset;
    for (uint32_t i = 0; i < 4; ++i) {
        const auto h = f.First + i;
        if (a.Geometry) {
            auto frame = a.Frame(l, h);
            p.Controls[4 + i] = frame.x;
            p.Controls[8 + i] = frame.y;
        }
        if (l.Vertices[l.Corners[h].V].Count > SurfaceRingThreshold) center = h;
    }
    const auto start = IndexOf(support.size());
    const auto incident = [&](uint32_t h, auto visit) {
        if (a.Geometry) l.Fan(l.Vertices[l.Corners[h].V], visit);
        else a.SectorOf(l, h, visit);
    };
    const auto include = [&](uint32_t h) {
        incident(h, [&](uint32_t k) { support.append_range(std::span{a.Values}.subspan(l.Faces[l.Corners[k].F].First, 4)); });
    };
    if (center == InvalidOffset) {
        for (uint32_t i = 0; i < 4; ++i) include(f.First + i);
    } else {
        if (rings.empty()) rings.resize(l.Corners.size(), InvalidOffset);
        if (rings[center] != InvalidOffset) {
            auto &prior = a.Table->Patches[rings[center]];
            p.Controls[14] = 1;
            p.Controls[15] = std::exchange(prior.Controls[15], f.Patch);
            p.Boundary = prior.Boundary;
            p.LimitCorners = prior.LimitCorners;
            p.Controls[12] = prior.Controls[12];
            p.Controls[13] = prior.Controls[13];
            return;
        }
        include(center);
        const auto around = [&](uint32_t h) {
            rings[h] = f.Patch;
            for (int i = 0; i < 3; ++i) {
                h = l.Next(h);
                include(h);
            }
        };
        incident(center, around);
    }
    auto begin = support.begin() + start;
    std::sort(begin, support.end());
    support.erase(std::unique(begin, support.end()), support.end());
    p.Controls[12] = p.Boundary = start;
    p.Controls[13] = p.LimitCorners = IndexOf(support.size()) - start;
    if (center != InvalidOffset && a.Geometry) {
        p.Boundary = IndexOf(plan.Rings.size());
        plan.Rings.push_back({start, p.LimitCorners});
        p.LimitCorners = SurfaceRing;
    }
}

// A shared edge has one run, optionally split at its midpoint. The next
// level inherits each half directly, including on non-manifold sheets.
void ConnectSides(SurfacePlan &plan, SplineLevel &l, uint32_t span) {
    const auto knot = [&](uint32_t h) {
        auto &id = l.Vertices[l.Corners[h].V].Knot;
        if (id == InvalidOffset) id = plan.CornerCount++;
        return id;
    };
    auto &intervals = plan.Intervals;
    for (const auto &f : l.Faces) {
        if (f.Patch == InvalidOffset) continue;
        auto &chart = plan.Charts[f.Patch];
        for (uint32_t s = 0; s < 4; ++s) {
            const auto h = f.First + s, k = l.Next(h);
            auto &e = l.Edges[l.Corners[k].E];
            const auto v = knot(h), w = knot(k);
            if (e.Run == InvalidOffset) {
                e.Run = IndexOf(intervals.size());
                intervals.push_back({0, v, 4 * f.Patch + s});
                if (e.Split) intervals.push_back({span / 2, plan.CornerCount++, 4 * f.Patch + s});
                intervals.push_back({span, w});
            }
            auto &side = chart.Sides[s];
            side = {e.Run, e.Run + 1 + uint32_t(e.Split), span};
            if (intervals[e.Run].Vertex != v) std::swap(side.Begin, side.End);
            Check(intervals[side.Begin].Vertex == v && intervals[side.End].Vertex == w);
        }
    }
}

// The temporary neighborhood can supply several fields. Keep only the
// dependencies of each field's actual spans, frames and hulls in the arena.
void Compact(SurfacePlan &plan, SplineField &field) {
    auto &t = *field.Table;
    if (t.Stages.empty()) return;
    const auto inputs = IndexOf(t.Inputs.size());
    const auto count = ControlCount(t);
    std::vector<uint32_t> map(count - inputs, InvalidOffset);
    const auto reads = [&](auto visit) {
        for (auto &sector : t.Sectors)
            for (auto &x : sector.Net) visit(x);
        for (auto &p : t.Patches) {
            const uint32_t n = !p.LimitCorners ? 16 : field.Geometry ? 12 :
                                                                       4;
            for (uint32_t i = 0; i < n; ++i) visit(p.Controls[i]);
            // The first sector owns a wide ring. Later ones refer back to it.
            if (p.LimitCorners && !p.Controls[14]) {
                const auto next = p.Controls[12] + p.Controls[13];
                for (auto i = p.Controls[12]; i < next; ++i) visit(plan.Support[i]);
            }
        }
    };
    const auto mark = [&](uint32_t x) { if (x >= inputs) map[x - inputs] = 0; };
    reads(mark);
    bool compact = false;
    for (uint32_t i = count - inputs; i--;) {
        if (map[i]) {
            compact = true;
            continue;
        }
        for (auto j = t.Rows[i]; j < t.Rows[i + 1]; ++j) mark(t.Weights[j].Vertex);
    }
    if (!compact) return;
    const auto remap = [&](uint32_t &x) { if (x >= inputs) x = map[x - inputs]; };
    uint32_t term = 0, row = 0, from = 0, stages = 0;
    for (auto end : t.Stages) {
        const auto before = row;
        for (; from < end - inputs; ++from) {
            if (map[from]) continue;
            map[from] = inputs + row;
            for (auto j = t.Rows[from]; j < t.Rows[from + 1]; ++j) {
                auto weight = t.Weights[j];
                remap(weight.Vertex);
                t.Weights[term++] = weight;
            }
            t.Rows[++row] = term;
        }
        if (row > before) t.Stages[stages++] = inputs + row;
    }
    t.Weights.resize(term);
    t.Rows.resize(row + 1);
    t.Stages.resize(stages);
    reads(remap);
}

// Child quads begin at the inherited corner, but retain the parameter axes of the root.
void Subdivide(const SurfacePlan &plan, SplineLevel &l, SplineLevel &child, std::span<SplineField> fields, bool smooth) {
    for (auto &field : fields) field.NextValues.clear();
    const auto assign = [](uint32_t &id, auto &items, float sharp = 0.f) {
        if (id == InvalidOffset) {
            id = IndexOf(items.size());
            items.emplace_back().Sharp = sharp;
        }
        return id;
    };
    for (uint32_t h = 0; h < l.Corners.size(); ++h) {
        auto &c = l.Corners[h];
        auto &v = l.Vertices[c.V];
        if (!v.Refine) continue;
        const auto k = l.Next(h);
        auto &out = l.Corners[k];
        auto &e = l.Edges[c.E], &b = l.Edges[out.E];
        auto &f = l.Faces[c.F];
        auto domain = f.Domain;
        auto i = h - f.First;
        if (f.Size != 4) {
            if (domain.Root != InvalidOffset) domain.Root += i;
            i = 0;
        } else domain = ChildDomain(domain, i);
        child.Faces.push_back({IndexOf(4 * child.Faces.size()), 4, domain});
        auto &points = child.Vertices;
        const uint32_t vs[] = {assign(v.Child, points, TopoChildSharpness(v.Sharp)), assign(b.Center, points), assign(f.Center, points), assign(e.Center, points)};
        points[b.Center].Straight = points[e.Center].Straight = true;
        points[v.Child].Straight = v.Straight;
        points[v.Child].Knot = v.Knot;
        const auto half = [&](SplineEdge &s) {
            const auto id = assign(s.Half[l.Corners[s.A].V == c.V], child.Edges, TopoChildSharpness(s.Sharp));
            if (s.Run != InvalidOffset && s.Split) {
                child.Vertices[s.Center].Knot = plan.Intervals[s.Run + 1].Vertex;
                child.Edges[id].Run = s.Run + (plan.Intervals[s.Run].Vertex != v.Knot);
            }
            return id;
        };
        const uint32_t es[] = {half(e), half(b), assign(out.Spoke, child.Edges), assign(c.Spoke, child.Edges)};
        const auto corners = [&](auto visit) {
            for (uint32_t j = 0; j < 4; ++j) visit((j + 4 - i) % 4);
        };
        corners([&](auto r) { child.Add(vs[r], es[r]); });
        for (auto &a : fields) {
            const uint32_t q[] = {a.Point(l, h, false), a.Mid(l, k, smooth), a.Means[c.F], a.Mid(l, h, smooth)};
            // The two partials at a smooth one-face corner become collinear.
            // Its first two boundary midpoints still span the one-sided plane.
            if (a.Geometry && v.Count == 1 && !v.Broken)
                child.Vertices[v.Child].Plane = v.Plane.x == InvalidOffset ? uvec2{q[1], q[3]} : v.Plane;
            corners([&](auto r) { a.NextValues.push_back(q[r]); });
        }
    }
    for (auto &a : fields) {
        FinishStage(*a.Table);
        a.Values.swap(a.NextValues);
    }
}

// Once an exceptional vertex is isolated, each incident sector has a regular
// positive quadrant. The same center mask and the two neighboring quadrants
// suffice for all subsequent steps, including one-sided field seams.
void CompileFans(SurfacePlan &plan, const SplineLevel &l, std::span<SplineField> fields, uint32_t depth) {
    std::vector<uint32_t> indices(l.Corners.size(), InvalidOffset);
    for (const auto &v : l.Vertices) {
        if (!v.Irregular || v.Transient) continue;
        const auto first = IndexOf(plan.Corners.size());
        plan.Fans.push_back({first, v.Count, depth});
        l.Fan(v, [&](uint32_t h) {
            indices[h] = IndexOf(plan.Corners.size()) - first;
            const auto &f = l.Faces[l.Corners[h].F];
            plan.Corners.push_back({f.Patch, h - f.First});
        });
        // All fields use the same geometric crease unless a seam cuts this sector.
        const auto ray = [&](uint32_t k, bool out) { return indices[k] * 2 + uint32_t(out); };
        SubdivisionFan fan{};
        l.FanEdges(v, [&](uint32_t e, uint32_t h, bool out) { fan.Add(ray(h, out), l.Edges[e].Sharp); });
        for (auto &a : fields) {
            l.Fan(v, [&](uint32_t h) {
                const auto &f = l.Faces[l.Corners[h].F];
                auto &s = a.Table->Sectors.emplace_back();
                const auto n = l.Next(h), d = l.Next(n), p = l.Prev(h);
                s.Net[0] = a.Values[h];
                s.Net[1] = a.Values[n];
                s.Net[3] = a.Values[p];
                s.Net[4] = a.Values[d];
                // The opposite two sides and the outer diagonal are regular.
                const auto x = l.Across(d), y = l.Across(p);
                if (x != InvalidOffset) {
                    s.Net[2] = a.Values[l.Next(x)];
                    s.Net[5] = a.Values[l.Next(l.Next(x))];
                } else Check(f.Patch == InvalidOffset);
                if (y != InvalidOffset) {
                    s.Net[6] = a.Values[l.Next(l.Next(y))];
                    s.Net[7] = a.Values[l.Next(y)];
                    const auto z = l.Across(l.Next(y));
                    if (z != InvalidOffset) s.Net[8] = a.Values[l.Next(l.Next(z))];
                    else Check(f.Patch == InvalidOffset);
                } else Check(f.Patch == InvalidOffset);
                s.Next = a.Cut(l, n) ? InvalidOffset : indices[l.Across(n)];
                s.Prev = a.Cut(l, h) ? InvalidOffset : indices[l.Prev(l.Across(h))];
                const auto &mask = a.Masks[h];
                if (mask.A != InvalidOffset) {
                    if (mask.Sharp != 1.f) {
                        s.A = ray(l.Next(mask.A), false);
                        s.B = ray(l.Prev(mask.B), true);
                    }
                } else if (v.Sharp < 10.f && fan.Sharp < 3) {
                    s.A = fan.Sharp == 2 ? fan.Ends[0] : InvalidOffset;
                    s.B = fan.Sharp == 2 ? fan.Ends[1] : fan.Sharp;
                }
            });
        }
    }
}

void CheckPatches(uint64_t count, uint32_t limit) {
    if (count > limit) throw std::length_error("Subdivision patch limit exceeded");
}

uint64_t TableBytes(const SurfacePlan &plan, bool capacity = false) {
    const auto bytes = [capacity]<class T>(const std::vector<T> &values) {
        return sizeof(T) * (capacity ? values.capacity() : values.size() + !values.empty());
    };
    const auto table = [&](const SurfaceTable &t) { return bytes(t.Sectors) + bytes(t.Inputs) + bytes(t.LinearRoots) + bytes(t.Patches) + bytes(t.Rows) + bytes(t.Weights) + bytes(t.Stages); };
    auto size = bytes(plan.Fans) + bytes(plan.Corners) + table(plan) + bytes(plan.Charts) + bytes(plan.Intervals) + bytes(plan.Support) + bytes(plan.Wires) + bytes(plan.Isolated) + bytes(plan.Rings) + bytes(plan.Roots) + bytes(plan.Domains);
    for (const auto &field : plan.Channels) size += table(field);
    return size;
}

void CheckBytes(uint64_t size, uint64_t allowance) {
    if (size > allowance) throw std::length_error("Subdivision storage limit exceeded");
}

void CompilePatches(SurfacePlan &plan, SplineLevel l, const SubdivisionRules &rules, std::span<const SurfaceChannel> channels, uint32_t max_patches, uint64_t allowance) {
    std::vector<SplineField> fields{{&plan, true}};
    fields.front().Values.assign_range(l.Corners | std::views::transform(&Sector::V));
    for (auto [i, c] : std::views::enumerate(channels)) {
        if (c.Interpolation != SurfaceChannel::Rule::FaceVarying) continue;
        auto &t = plan.Channels[i];
        t.Inputs = c.Handles;
        fields.push_back({&t, false});
        fields.back().Values.append_range(c.Indices);
    }
    for (uint32_t depth = 0;; ++depth) {
        l.Connect(!depth, rules.Boundary);
        for (auto &a : fields) a.Initialize(l);
        for (const auto &f : l.Faces)
            if (f.Domain.Root != InvalidOffset)
                for (auto &c : l.Ring(f)) l.Vertices[c.V].Active = true;
        for (auto &v : l.Vertices)
            if (v.Active)
                for (auto &a : fields) a.Classify(l, v, rules.FaceVarying);
        // After two steps the exceptional corners are isolated. A finite
        // crease can still create irregular neighbors. Finish only those
        // neighborhoods whose masks are stationary across the entire star.
        if (depth >= 2)
            for (const auto &f : l.Faces) {
                if (f.Domain.Root == InvalidOffset) continue;
                const auto corners = l.Ring(f);
                if (std::ranges::count_if(corners, [&](auto c) { return l.Vertices[c.V].Irregular; }) > 1)
                    for (auto c : corners) l.Vertices[c.V].Transient = true;
            }
        // All sides of a newly isolated corner start inside the split star.
        // Earlier patches and intervals are shared by every cut.
        if (plan.Fans.empty()) {
            plan.FixedPatches = IndexOf(plan.Domains.size());
            plan.FixedEdges = IndexOf(plan.Intervals.size());
        }
        uint64_t children = 0;
        std::vector<uint32_t> residual;
        for (auto [i, f] : std::views::enumerate(l.Faces)) {
            if (f.Domain.Root == InvalidOffset) continue;
            const auto corners = l.Ring(f);
            const auto singular = std::ranges::find_if(corners, [&](const auto &c) { return l.Vertices[c.V].Irregular; });
            const bool regular = singular == corners.end();
            if (!regular && (depth < 2 || l.Vertices[singular->V].Transient)) {
                children += f.Size;
                for (auto &c : corners) {
                    auto &v = l.Vertices[c.V];
                    v.Refine = true;
                    l.Edges[c.E].Split = true;
                }
                continue;
            }
            const auto &root = plan.Roots[f.Domain.Root];
            f.Patch = IndexOf(plan.Domains.size());
            Check(f.Patch < InvalidOffset / 4);
            plan.Domains.push_back(f.Domain);
            auto &chart = plan.Charts.emplace_back();
            for (auto &a : fields) {
                auto &patch = a.Table->Patches.emplace_back();
                if (regular) patch = a.Net(l, f);
                else {
                    patch.LimitCorners = 1;
                    chart.EndCap = depth;
                }
                if (a.Geometry) patch.Face = root.Face;
            }
            if (chart.EndCap) residual.push_back(uint32_t(i));
            f.Domain.Root = InvalidOffset;
        }
        CheckPatches(plan.Domains.size() + children, max_patches);
        // Both levels and the finished rows coexist during a split.
        CheckBytes(TableBytes(plan, true) + l.Corners.capacity() * sizeof(Sector) + l.Faces.capacity() * sizeof(SplineFace) + l.Edges.capacity() * sizeof(SplineEdge) + l.Vertices.capacity() * sizeof(SplineVertex) + children * (4 * sizeof(Sector) + sizeof(SplineFace) + sizeof(SurfaceDomain) + sizeof(SurfaceChart) + fields.size() * sizeof(SurfacePatch)), allowance);
        ConnectSides(plan, l, Unit >> depth);
        if (!children && residual.empty()) break;
        for (auto &a : fields) {
            for (const auto &v : l.Vertices)
                if (v.Refine)
                    l.Fan(v, [&](uint32_t h) { a.Mean(l, l.Corners[h].F); });
            FinishStage(*a.Table);
        }
        if (!residual.empty()) {
            for (auto &a : fields) {
                for (auto i : residual) {
                    const auto &face = l.Faces[i];
                    auto &patch = a.Table->Patches[face.Patch];
                    for (uint32_t j = 0; j < 4; ++j) patch.Controls[j] = a.Point(l, face.First + j, true);
                }
                FinishStage(*a.Table);
                std::vector<uint32_t> rings;
                for (auto i : residual) Support(plan, l, a, l.Faces[i], a.Table->Patches[l.Faces[i].Patch], rings);
                FinishStage(*a.Table);
                if (children) std::ranges::fill(a.Points, InvalidOffset);
            }
            CompileFans(plan, l, fields, depth);
            if (!children) break;
        }
        Check(depth < SurfaceDomain::Isolation);
        SplineLevel child;
        Subdivide(plan, l, child, fields, rules.Triangles == TriangleSubdivision::Smooth);
        l = std::move(child);
    }
    for (auto &a : fields) Compact(plan, a);
    std::vector<uint32_t> owners(plan.CornerCount, InvalidOffset);
    for (uint32_t p = 0; p < plan.Charts.size(); ++p)
        for (uint32_t s = 0; s < 4; ++s) {
            const auto &run = plan.Charts[p].Sides[s];
            auto &owner = owners[plan.Intervals[run.Begin].Vertex];
            if (owner == InvalidOffset) owner = 4 * p + s;
        }
    for (auto &edge : plan.Intervals) edge.CornerOwner = owners[edge.Vertex];
}

} // namespace

SurfacePlan CompileSurface(const Mesh &mesh, const SubdivisionRules &rules, std::span<const SurfaceChannel> channels, uint32_t max_patches, uint64_t allowance) {
    const profile::CpuScope scope{"CompileSurface"};
    SurfacePlan plan;
    Check(rules.Scheme == SubdivisionScheme::CatmullClark);
    if (!mesh.FaceCount()) return plan;
    const auto &conn = mesh.GetConnectivity();
    const auto vertices = mesh.CornerVertices();
    const auto crease = Tag<float>(mesh, EdgeCreaseName), corner = Tag<float>(mesh, VertexCreaseName);
    const auto hole = Tag<bool>(mesh, HoleName);
    // Each root needs at least one quad. Boundary interpolation "none"
    // removes faces during connection, so defer that case to the level walk.
    if (mesh.HalfEdgeCount() > max_patches && (rules.Boundary != BoundaryInterpolation::None || !conn.UnpairedCornerCount)) {
        uint64_t roots = 0;
        for (auto face : mesh.faces()) {
            if (hole.GetOr(*face)) continue;
            const auto [first, end] = conn.FaceRange(*face);
            roots += end - first == 4 ? 1 : end - first;
        }
        CheckPatches(roots, max_patches);
    }
    CheckBytes(conn.EdgeHalfedgeValues.size() * sizeof(SplineEdge) + mesh.VertexValues().size() * sizeof(uint32_t) + mesh.VertexCount() * sizeof(SplineVertex) + mesh.FaceCount() * sizeof(SplineFace) + mesh.HalfEdgeCount() * (sizeof(Sector) + channels.size() * sizeof(uint32_t)), allowance);
    SplineLevel level;
    auto &handles = plan.Inputs;
    level.Edges.resize(conn.EdgeHalfedgeValues.size());
    level.Corners.reserve(mesh.HalfEdgeCount());
    level.Faces.reserve(mesh.FaceCount());
    level.Vertices.reserve(mesh.VertexCount());
    std::vector<uint32_t> ranks(mesh.VertexValues().size(), InvalidOffset);
    plan.Channels.resize(channels.size());
    const auto vertex = [&](uint32_t v) {
        auto &r = ranks.at(v);
        if (r == InvalidOffset) {
            r = IndexOf(handles.size());
            handles.push_back(v);
            level.Vertices.emplace_back();
        }
        return r;
    };
    for (const auto face : mesh.faces()) {
        const auto [first, end] = conn.FaceRange(*face);
        const auto n = end - first;
        Check(n >= 3);
        const auto root_id = hole.GetOr(*face) ? InvalidOffset : IndexOf(plan.Roots.size());
        level.Faces.push_back({IndexOf(level.Corners.size()), n, {root_id, 0, 0, Unit}});
        for (uint32_t h = first; h < end; ++h) level.Add(vertex(vertices[h]), conn.HalfedgeEdgeValues[h]);
        if (n == 4) plan.Roots.push_back({*face, first});
        else
            for (auto h = first; h < end; ++h) plan.Roots.push_back({*face, h, true});
    }
    const auto sharp = [&](float value) {
        Check(std::isfinite(value));
        return std::clamp(value, 0.f, 10.f);
    };
    for (uint32_t i = 0; i < handles.size(); ++i) level.Vertices[i].Sharp = sharp(corner.GetOr(handles[i]));
    for (auto edge : mesh.edges()) {
        auto h = conn.EdgeHalfedge(*edge);
        if (conn.FaceOf(h)) level.Edges[*edge].Sharp = sharp(crease.GetOr(*edge));
        else {
            plan.Wires.push_back(*edge);
            for (auto k : {h, conn.Opposite(h)}) {
                const auto v = ranks[vertices[*k]];
                if (v != InvalidOffset) level.Vertices[v].Sharp = 10.f;
            }
        }
    }
    if (handles.size() < mesh.VertexCount())
        for (auto v : mesh.vertices())
            if (!conn.Incoming(v).y) plan.Isolated.push_back(*v);
    uint32_t r = 0;
    for (const auto &f : level.Faces) {
        bool discontinuous = f.Domain.Root == InvalidOffset;
        for (auto &c : level.Ring(f)) {
            const auto &e = level.Edges[c.E];
            discontinuous |= level.Vertices[c.V].Sharp > 0 || e.Sharp > 0 || e.Count > 2 || (e.Count == 2 && level.Corners[e.A].V == level.Corners[e.B].V);
        }
        for (uint32_t j = 0; j < (f.Size == 4 ? 1u : f.Size); ++j) plan.Roots[r++].Sharp = discontinuous;
    }
    using Rule = SurfaceChannel::Rule;
    for (auto [i, c] : std::views::enumerate(channels)) {
        // Both gathers follow first use in face order.
        if (c.Interpolation == Rule::CornerVertex) plan.Channels[i].Inputs = c.Handles;
        if (c.Interpolation == Rule::LinearVertex || c.Interpolation == Rule::LinearCorner)
            CompileLinear(mesh, level, plan, plan.Channels[i], c.Interpolation == Rule::LinearVertex);
    }
    CompilePatches(plan, std::move(level), rules, channels, max_patches, allowance);
    // A regular cage already is its control buffer. Use source indices in the
    // nets and apply the same permutation to vertex-interpolated corner reads.
    if (plan.Stages.empty() && std::ranges::none_of(plan.Patches, &SurfacePatch::LimitCorners) &&
        std::ranges::all_of(handles, [&](auto h) { return h < handles.size(); })) {
        for (auto &p : plan.Patches)
            for (auto &x : p.Controls) x = handles[x];
        for (auto [i, c] : std::views::enumerate(channels))
            if (c.Interpolation == Rule::CornerVertex)
                for (auto [j, h] : std::views::enumerate(handles)) plan.Channels[i].Inputs[h] = c.Handles[j];
        std::iota(handles.begin(), handles.end(), 0u);
    }
    profile::RecordCounter("SurfacePatches", plan.Patches.size());
    profile::RecordCounter("SurfaceWeights", plan.Weights.size());
    return plan;
}

namespace {
// Use the same knots and oriented intervals as SurfaceConnect. Only points
// strictly inside a patch need a local grid index.
uint64_t LatticeKey(const SurfaceStorage &table, uint32_t p, const SurfaceGrid &grid, uint32_t x, uint32_t y) {
    const auto d = table.Domains[p];
    const auto step = Unit / grid.Size;
    const auto u = x * step - d.X, v = y * step - d.Y;
    if (u && v && u < d.Span && v < d.Span)
        return (uint64_t(InvalidOffset) << 32) | (grid.First + y * (grid.Size + 1) + x);
    const auto [side, t] = SurfaceBoundary(u, v, d.Span);
    const auto r = table.Charts[p].Sides[side];
    const auto edges = table.Intervals;
    const auto value = CoordinateAt(edges, r, t / (d.Span / r.Span));
    const auto j = IntervalAt(edges, r, value);
    if (edges[j].Coordinate == value) return edges[j].Vertex;
    if (edges[j + 1].Coordinate == value) return edges[j + 1].Vertex;
    return (uint64_t(j + 1) << 32) | value;
}

// Both a cage and a cut occupy one arena range. Align each array to its
// element size for Metal indexing and return the unused padding on commit.
struct TableWriter {
    SurfaceArena &Arena;
    RangeAllocator::Transaction Transaction{Arena.BeginAllocation()};
    Range Block;
    uint64_t Cursor;

    TableWriter(SurfaceArena &arena, uint64_t bytes, uint64_t scratch) : Arena(arena) {
        CheckBytes(scratch, arena.Remaining());
        Block = arena.Allocate(IndexOf((bytes + 3) / 4), (arena.Allowance - scratch) & ~(PhysicalPageBytes - 1));
        Cursor = uint64_t(Block.Offset) * 4;
    }
    template<class T> Range Take(size_t count) {
        if (!count) return {};
        const auto first = IndexOf((Cursor + sizeof(T) - 1) / sizeof(T));
        Cursor = uint64_t(IndexOf(first + count)) * sizeof(T);
        Check(Cursor <= 4ull * (Block.Offset + Block.Count));
        return {first, uint32_t(count)};
    }
    template<class T> Range Append(const std::vector<T> &values) {
        auto range = Take<T>(values.size());
        std::ranges::copy(values, Arena.Buffer.GetMutableSpan<T>(range).begin());
        return range;
    }
    Range Commit() {
        Arena.Shrink(Block, IndexOf(Cursor / 4) - Block.Offset);
        Transaction.Commit();
        return Block;
    }
};
} // namespace

SurfaceStorage::~SurfaceStorage() { Arena->Release(Allocation); }

SurfaceStorage::SurfaceStorage(std::shared_ptr<SurfaceArena> arena, const SurfacePlan &plan)
    : Arena(std::move(arena)), Data(Arena->Buffer), FixedPatches(plan.FixedPatches), FixedEdges(plan.FixedEdges), Corners(plan.CornerCount) {
    TableWriter writer{*Arena, TableBytes(plan), TableBytes(plan, true)};
    const auto fans = writer.Append(plan.Fans);
    Fans = Data.GetSpan<SurfaceFan>(fans);
    Sectors = Data.GetSpan<SurfaceCorner>(writer.Append(plan.Corners));
    const auto pack = [&]<class T>(const std::vector<T> &values) {
        auto r = writer.Append(values);
        return SurfaceArray<T>{{r.Offset}, r.Count, Data.GetSpan<T>().data()};
    };
    Patches = pack(plan.Patches);
    Charts = pack(plan.Charts);
    Intervals = pack(plan.Intervals);
    Support = writer.Append(plan.Support);
    Wires = Data.GetSpan<uint32_t>(writer.Append(plan.Wires));
    Isolated = Data.GetSpan<uint32_t>(writer.Append(plan.Isolated));
    Rings = writer.Append(plan.Rings);
    uint32_t span = Unit;
    for (const auto &chart : plan.Charts)
        for (const auto &side : chart.Sides) span = std::min(span, side.Span);
    BalancePasses = std::min(SurfaceDomain::Bits, MaxSurfaceDepth + std::countr_zero(Unit / span));
    Domains = pack(plan.Domains);
    const auto basis = [&](const SurfaceTable &table, uint32_t patch) {
        Range inputs{InvalidOffset, IndexOf(table.Inputs.size())};
        if (&table != &plan && table.Inputs == plan.Inputs) inputs = Position.Inputs;
        else if (!table.Stages.empty() || !std::ranges::equal(table.Inputs, std::views::iota(0u, inputs.Count))) inputs = writer.Append(table.Inputs);
        const auto roots = writer.Append(table.LinearRoots);
        const auto weights = writer.Append(table.Weights);
        const auto rows = writer.Take<uint32_t>(table.Rows.size());
        auto dest = Arena->GetMutable(rows);
        std::ranges::transform(table.Rows, dest.begin(), [&](uint32_t i) { return IndexOf(uint64_t(weights.Offset) + i); });
        return SurfaceBasis{rows.Offset, ControlCount(table), inputs, OffsetOrInvalid(roots), {roots.Count ? Domains.Offset : patch}, Support.Offset, Data.Slot, Data.GetSpan<uint32_t>(writer.Append(table.Stages)), {fans.Offset, 0}, writer.Append(table.Sectors).Offset};
    };
    Position = basis(plan, Patches.Offset);
    for (const auto &field : plan.Channels) {
        const auto patch = field.Patches.empty() ? Patches.Offset : writer.Append(field.Patches).Offset;
        if (!field.Patches.empty() || !field.LinearRoots.empty()) Fields.push_back(basis(field, patch));
        else if (!field.Inputs.empty()) Fields.emplace_back(Position).Inputs = writer.Append(field.Inputs);
        else Fields.push_back(Position);
    }
    Roots = Data.GetSpan<SurfaceRoot>(writer.Append(plan.Roots));
    Allocation = writer.Commit();
}

// A cut shares the entire stencil program with the cage. Only selected domains,
// adjacency and references to evaluated controls depend on the requested steps.
SurfaceStorage::SurfaceStorage(std::shared_ptr<const SurfaceStorage> base, std::span<const uint32_t> depths, uint32_t max_patches)
    : Arena(base->Arena), Base(std::move(base)), Fans(Base->Fans), Sectors(Base->Sectors), Data(Base->Data), Rings(Base->Rings),
      Corners(Base->Corners), BalancePasses(Base->BalancePasses),
      Roots(Base->Roots), Wires(Base->Wires), Isolated(Base->Isolated), Position(Base->Position), Fields(Base->Fields) {
    Check(!Base->Base && depths.size() == Fans.size());
    uint64_t splits = 0, controls = 0;
    for (auto [i, f] : std::views::enumerate(Fans)) {
        const auto steps = depths[i];
        Check(steps <= SurfaceDomain::Isolation - f.Depth);
        if (!steps) continue;
        BalancePasses = std::max(BalancePasses, std::min(SurfaceDomain::Bits, MaxSurfaceDepth + f.Depth + steps));
        controls += uint64_t(f.Count) * (16 * steps + 9) + 1;
        for (auto sector : Sectors.subspan(f.First, f.Count))
            if (sector.Patch != InvalidOffset) splits += steps;
    }
    const auto count = IndexOf(Base->Patches.Count + 3 * splits);
    CheckPatches(count, max_patches);
    Check(count < InvalidOffset / 4);
    const auto prefix = Base->FixedPatches, edges = Base->FixedEdges;
    const auto lines = IndexOf(Base->Intervals.Count - edges + 12 * splits);
    IndexOf(controls + Position.Count);
    for (const auto &field : Fields)
        if (field.LinearRoots == InvalidOffset) IndexOf(controls + field.Count);
    const auto separate = [&](const SurfaceBasis &a) { return a.LinearRoots == InvalidOffset && a.Patches.Offset != Base->Position.Patches.Offset; };
    const auto tables = 1ull + std::ranges::count_if(Fields, separate);
    const auto bytes = (uint64_t(count - prefix) + 1) * (sizeof(SurfaceChart) + sizeof(SurfaceDomain) + tables * sizeof(SurfacePatch)) +
        (uint64_t(lines) + 1) * sizeof(SurfaceInterval) + (Fans.size() + 1) * sizeof(SurfaceFanRun) + 4ull * Base->Support.Count;
    TableWriter writer{*Arena, bytes, uint64_t(lines) * sizeof(SurfaceInterval) + uint64_t(Corners) * sizeof(uint32_t)};
    const auto runRange = writer.Take<SurfaceFanRun>(Fans.size());
    auto runs = Data.GetMutableSpan<SurfaceFanRun>(runRange);
    Runs = runs;
    uint32_t first = 0;
    for (auto [i, f] : std::views::enumerate(Fans)) {
        runs[i] = {first, depths[i]};
        if (depths[i]) first = IndexOf(uint64_t(first) + f.Count * (16ull * depths[i] + 9) + 1);
    }
    const auto extend = [&]<typename T>(SurfaceArray<T> &dst, SurfaceArray<T> src) {
        const auto range = writer.Take<T>(count - prefix);
        auto tail = Data.GetMutableSpan<T>(range);
        std::copy_n(src.Data + src.Offset + prefix, src.Count - prefix, tail.data());
        dst = {{range.Offset - prefix, src.Offset, prefix}, count, src.Data};
        return tail;
    };
    auto domains = extend(Domains, Base->Domains);
    auto charts = extend(Charts, Base->Charts);
    Support = writer.Take<uint32_t>(Base->Support.Count);
    auto support = Arena->GetMutable(Support);
    std::ranges::copy(Data.GetSpan<uint32_t>(Base->Support), support.begin());

    // Insert a shared midpoint just once, even when both sides request it.
    // Use the two owner words as next and flattened index until the runs close.
    std::vector<SurfaceInterval> nodes;
    nodes.reserve(lines);
    for (auto i = edges; i < Base->Intervals.Count; ++i) {
        const auto e = Base->Intervals[i];
        if (e.Coordinate) nodes.back().Owner = IndexOf(nodes.size());
        nodes.push_back({e.Coordinate, e.Vertex});
    }
    const auto split = [&](SurfaceSideRun r) {
        Check(r.Begin >= edges && r.End >= edges);
        auto a = r.Begin - edges, b = r.End - edges;
        if (nodes[a].Coordinate > nodes[b].Coordinate) std::swap(a, b);
        const auto mid = std::midpoint(nodes[a].Coordinate, nodes[b].Coordinate);
        while (nodes[nodes[a].Owner].Coordinate < mid) a = nodes[a].Owner;
        if (nodes[nodes[a].Owner].Coordinate != mid) {
            b = nodes[a].Owner;
            nodes[a].Owner = IndexOf(nodes.size());
            nodes.push_back({mid, Corners++, b});
        }
        return edges + nodes[a].Owner;
    };
    const auto subdivide = [&](uint32_t parent, uint32_t corner, uint32_t start) {
        const auto d = domains[parent - prefix];
        const auto old = charts[parent - prefix];
        const uint32_t mid = Corners++;
        SurfaceSideRun spokes[4];
        uint32_t midpoints[4];
        for (uint32_t j = 0; j < 4; ++j) {
            const auto r = old.Sides[j];
            midpoints[j] = split(r);
            const uint32_t vertex = nodes[midpoints[j] - edges].Vertex;
            const auto at = IndexOf(nodes.size());
            spokes[j] = {at + edges, at + edges + 1, r.Span / 2};
            nodes.push_back({0, vertex, at + 1});
            nodes.push_back({r.Span / 2, mid});
        }
        for (uint32_t k = 0; k < 4; ++k) {
            const auto j = (corner + k) % 4, prev = (j + 3) % 4;
            const auto out = k ? start + k - 1 : parent;
            domains[out - prefix] = ChildDomain(d, j);
            auto &chart = charts[out - prefix];
            chart.EndCap = k ? 0 : old.EndCap + 1;
            const auto a = old.Sides[j], b = old.Sides[prev], q = spokes[prev];
            chart.Sides[j] = {a.Begin, midpoints[j], a.Span / 2};
            chart.Sides[(j + 1) % 4] = spokes[j];
            chart.Sides[(j + 2) % 4] = {q.End, q.Begin, q.Span};
            chart.Sides[prev] = {midpoints[prev], b.End, b.Span / 2};
        }
    };
    const auto build = [&](SurfaceBasis &basis, bool geometry) {
        const auto sectors = Data.GetSpan<SurfaceSector>({basis.Sectors, IndexOf(Sectors.size())});
        auto original = Base->Patches;
        original.Offset = basis.Patches.Offset;
        SurfaceArray<SurfacePatch> result;
        auto patches = extend(result, original);
        if (geometry) Patches = result;
        basis.Patches = result;
        basis.Support = Support.Offset;
        basis.Fans.Count = IndexOf(Fans.size());
        basis.Runs = runRange.Offset;
        std::vector<uint32_t> remap(basis.Count, InvalidOffset);
        auto next = Base->Patches.Count;
        for (auto [i, fan] : std::views::enumerate(Fans)) {
            const auto run = runs[i];
            if (!run.Steps) continue;
            const auto stride = 16 * fan.Count;
            const auto end = basis.Count + run.First + run.Steps * stride;
            const auto local = sectors.subspan(fan.First, fan.Count);
            for (uint32_t s = 0; s < fan.Count; ++s)
                for (uint32_t k = 0; k < 9; ++k)
                    remap[local[s].Net[k]] = end - stride + 16 * s + 4 * (k / 3) + k % 3;
            for (uint32_t s = 0; s < fan.Count; ++s) {
                const auto [p, corner] = Sectors[fan.First + s];
                if (p == InvalidOffset) continue;
                auto &cap = patches[p - prefix];
                const auto &sector = local[s];
                const auto shift = [&](int j) { return (corner + j) % 4; };
                if (sector.A == InvalidOffset && sector.B) cap.Controls[corner] = end + 9 * fan.Count;
                if (!cap.Controls[14]) {
                    for (auto &h : support.subspan(cap.Controls[12], cap.Controls[13])) {
                        Check(remap[h] != InvalidOffset);
                        h = remap[h];
                    }
                }
                for (uint32_t j = 1; j < 4; ++j) {
                    const auto point = end + 9 * s + j - 1;
                    cap.Controls[shift(j)] = point;
                    if (geometry) {
                        cap.Controls[4 + shift(j)] = point + 3;
                        cap.Controls[8 + shift(j)] = point + 6;
                    }
                }
                for (uint32_t step = 0; step < run.Steps; ++step) {
                    if (geometry) subdivide(p, corner, next);
                    const auto row = basis.Count + run.First + step * stride;
                    for (int j = 1; j < 4; ++j) {
                        auto &patch = patches[next++ - prefix];
                        patch = {.Face = cap.Face};
                        if (j == 1 && sector.Next == InvalidOffset) patch.Boundary |= 1u << shift(0);
                        if (j == 3 && sector.Prev == InvalidOffset) patch.Boundary |= 1u << shift(3);
                        for (int k = 0; k < 16; ++k) {
                            const int u = k % 4, v = k / 4;
                            const int axes[]{u, v, 3 - u, 3 - v};
                            const int x = axes[corner] - (j == 3), y = axes[shift(1)] - (j == 1);
                            const auto adjacent = x < 0 ? sector.Prev : y < 0 ? sector.Next :
                                                                                s;
                            if (adjacent != InvalidOffset)
                                patch.Controls[k] = row + 16 * adjacent + (x < 0 ? 4 + y : y < 0 ? 4 * x + 1 :
                                                                                                   4 * y + x);
                        }
                    }
                }
            }
        }
        Check(next == count);
        basis.Count = IndexOf(basis.Count + controls);
    };
    build(Position, true);
    for (auto &field : Fields) {
        if (field.LinearRoots != InvalidOffset) field.Patches = Domains;
        else if (separate(field)) build(field, false);
        else {
            const auto inputs = field.Inputs;
            field = Position;
            field.Inputs = inputs;
        }
    }
    const auto range = writer.Take<SurfaceInterval>(nodes.size());
    auto intervals = Data.GetMutableSpan<SurfaceInterval>(range);
    Intervals = {{range.Offset - edges, Base->Intervals.Offset, edges}, edges + range.Count, Base->Intervals.Data};
    uint32_t at = 0;
    for (uint32_t first = 0; first < nodes.size(); ++first) {
        if (nodes[first].Coordinate) continue;
        for (auto j = first; j != InvalidOffset; j = nodes[j].Owner) {
            nodes[j].CornerOwner = at;
            intervals[at++] = {nodes[j].Coordinate, nodes[j].Vertex};
        }
    }
    Check(at == nodes.size());
    std::vector<uint32_t> owners(Corners, InvalidOffset);
    for (auto i = edges; i < Base->Intervals.Count; ++i) {
        const auto &e = Base->Intervals[i];
        if (e.CornerOwner < 4 * prefix) owners[e.Vertex] = e.CornerOwner;
    }
    for (uint32_t p = prefix; p < count; ++p)
        for (uint32_t j = 0; j < 4; ++j) {
            auto &r = charts[p - prefix].Sides[j];
            const auto id = 4 * p + j;
            if (r.Begin >= edges) {
                r.Begin = edges + nodes[r.Begin - edges].CornerOwner;
                r.End = edges + nodes[r.End - edges].CornerOwner;
                for (auto k = std::min(r.Begin, r.End); k < std::max(r.Begin, r.End); ++k)
                    intervals[k - edges].Owner = std::min(intervals[k - edges].Owner, id);
            }
            auto &owner = owners[Intervals[r.Begin].Vertex];
            owner = std::min(owner, id);
        }
    for (auto &e : intervals) e.CornerOwner = owners[e.Vertex];
    Allocation = writer.Commit();
}

SurfaceBuffers::SurfaceBuffers(mtl::BufferContext &ctx)
    : Positions(ctx, 0), Normals(ctx, 0), Corners(ctx, 0), Triangles(ctx, 0), Meshlets(ctx, 0),
      LocalTriangles(ctx, 0), Nodes(ctx, 0), CornerFaces(ctx, 0), RayIndices(ctx, 0),
      Streams(ctx, BytesOf(SurfaceStreams{Meshlets.Slot, Nodes.Slot, Corners.Slot, LocalTriangles.Slot})), Values(ctx, 0), LooseShading(ctx, 0),
      Edges(ctx, 0), Placements(ctx, 0), Blocks(ctx, 0), Requests(ctx, 0), Clips(ctx, 0), Dirty(ctx, 0), Points(ctx, 0), FieldControls(ctx, 0), FieldDepths(ctx, 0), FieldDirty(ctx, 0),
      Tiles(ctx, 0), Envelopes(ctx, 0), Sites(ctx, 0), Links(ctx, 0), Grids(ctx, 0), Offsets(ctx, 0), Diagonals(ctx, 0), FiniteValues(ctx, 0), Heights(ctx, 0), HeightTiles(ctx, 0) {}

SurfaceEmit SurfaceBuffers::Bindings(const SurfacePartition &cut) const {
    return {.Points = cut.Controls.ValuesSlot, .Patches = cut.Table->Data.Slot, .Sites = Sites.Slot, .Tiles = Tiles.Slot, .Positions = Positions.Slot, .Normals = Normals.Slot, .Corners = Corners.Slot, .Triangles = Triangles.Slot, .LocalTriangles = LocalTriangles.Slot, .FirstPatch = cut.Patches.Offset, .CornerFaces = CornerFaces.Slot, .Support = cut.Table->Support.Offset, .Envelopes = Envelopes.Slot, .ControlBase = cut.Controls.Offset, .FirstEnvelope = cut.FirstEnvelope, .FirstRing = cut.FirstEnvelope + cut.Patches.Count, .PatchBase = cut.Table->Patches, .Grids = Grids.UsedSize ? Grids.Slot : InvalidSlot, .Offsets = Offsets.Slot, .Heights = Heights.Slot, .Diagonals = Diagonals.Slot, .Placement = Placements.Slot};
}

void SurfaceBuffers::Begin() {
    for (auto *buffer : {&Points, &Dirty, &Edges, &Blocks, &Placements, &Requests, &Envelopes, &Grids, &Sites, &Links, &Offsets, &Diagonals, &FiniteValues})
        buffer->SetUsedSize(0);
}

namespace {
template<class T> Range Extend(mtl::Buffer &buffer, uint64_t count) {
    const auto first = buffer.Count<T>();
    buffer.SetUsedSize(size_t(IndexOf(uint64_t(first) + count)) * sizeof(T));
    return {first, uint32_t(count)};
}
} // namespace

void SurfaceBuffers::Append(SurfacePartition &cut, const std::shared_ptr<const SurfaceStorage> &table, const SurfacePartition *pose, bool share_bounds, bool borrow) {
    cut.Table = table;
    cut.Patches = Extend<SurfacePlacement>(Placements, table->Patches.Count);
    cut.Intervals = Extend<SurfaceEdge>(Edges, table->Intervals.Count);
    cut.Blocks = Extend<SurfaceBlock>(Blocks, (cut.Patches.Count + SurfaceBlockSize - 1) / SurfaceBlockSize);
    Requests.SetUsedSize(size_t(Placements.Count<SurfacePlacement>()) * sizeof(uint32_t));
    cut.Borrow = borrow && table->Position.Direct();
    if (!cut.Borrow) cut.Controls = pose ? pose->Controls : NamedAttributeRef{Points.Slot, Extend<vec3>(Points, table->Position.Count).Offset};
    cut.SharedBounds = pose && share_bounds;
    cut.FirstEnvelope = cut.SharedBounds ? pose->FirstEnvelope : Extend<SurfaceEnvelope>(Envelopes, cut.Patches.Count + table->Rings.Count).Offset;
    if (Grids.UsedSize) std::ranges::fill(Grids.SetCount<SurfaceGrid>(Placements.Count<SurfacePlacement>()).subspan(cut.Patches.Offset), SurfaceGrid{});
}

namespace {
void SurfaceThreads(mtl::ComputeChain &chain, const mtl::ComputePipeline &pipeline, auto job, uint32_t count) {
    job.Count = count;
    mtl::GatherPass(chain, pipeline, job, count);
}

void SurfaceGroups(mtl::ComputeChain &chain, const mtl::ComputePipeline &pipeline, const auto &job, uint32_t groups) {
    mtl::GatherPass(chain, pipeline, std::span{&job, 1u}, std::array{groups}, 32u);
}

void EvaluateControls(mtl::ComputeChain &chain, const MeshPipelines &pipelines, const SurfaceBasis &basis, SurfaceControlJob job, bool position, SlotOffset demand = {}, float tolerance = 0) {
    const auto pass = position ? MeshPass::SurfaceControls : MeshPass::SurfaceFieldControls;
    const auto first = job.ControlBase;
    uint32_t start = 0;
    const auto stage = [&](uint32_t end, uint32_t offset) {
        job.RowBase = offset;
        job.ControlBase = first + start;
        job.Gather = !start;
        if (end > start) SurfaceThreads(chain, pipelines[pass], job, end - start);
        job.Source = job.Controls;
        job.SourceBase = first;
        job.Components = 4;
        start = end;
    };
    stage(basis.Inputs.Count, basis.Inputs.Offset);
    for (auto end : basis.Stages) stage(end, basis.FirstRow + start - basis.Inputs.Count);
    if (basis.Fans.Count) {
        const SurfaceFanJob fan{basis.Table, job.Controls, first, basis.Fans.Offset, basis.Sectors, basis.Runs, job.Dirty, start, demand.Slot, demand.Offset, 0, tolerance};
        SurfaceGroups(chain, pipelines[position ? MeshPass::SurfaceFans : MeshPass::SurfaceFieldFans], fan, basis.Fans.Count);
    } else Check(start == basis.Count);
}
} // namespace

// Independent cages share a rolling workspace. Contributing poses and fields
// update the same fan maxima in order. A ring never crosses a workspace boundary.
void SurfaceMeasurements::Measure(const MeshPipelines &pipelines, uint64_t available) {
    if (!Count) return;
    std::ranges::fill(Demand.SetCount<uint32_t>(Count), 0u);
    if (Sources.empty()) return;
    auto &ctx = Demand.Ctx;
    available -= std::min<uint64_t>(available, Demand.Contents().size());
    const auto room = std::bit_floor(std::min<uint64_t>(available, uint64_t(InvalidOffset) * sizeof(vec3)));
    mtl::Buffer work{ctx, 0, mtl::BufferLifetime::Workspace};
    mtl::ComputeChain chain{ctx};
    uint64_t cursor = 0, peak = 0;
    for (auto group : Sources | std::views::chunk_by([](auto &a, auto &b) { return a.First == b.First; })) {
        const auto &base = group.front().Base;
        const auto largest = std::ranges::max(base.Fans, {}, &SurfaceFan::Count).Count;
        const auto width = [&](const SurfaceBasis &b) { return &b == &base.Position ? sizeof(vec3) : sizeof(vec4); };
        uint64_t bytes = 0, minimum = 0;
        for (const auto &f : group) {
            const uint64_t count = f.Basis.Count;
            minimum = std::max(minimum, (count + uint64_t(32) * largest) * width(f.Basis));
            bytes = std::max(bytes, (count + std::min(uint64_t(32) * base.Sectors.size(), std::max(count, uint64_t(32) * largest))) * width(f.Basis));
        }
        if (minimum > room) {
            Demand.GetMutableSpan<uint32_t>()[group.front().First] = InvalidOffset;
            continue;
        }
        bytes = std::min(bytes, room);
        if (cursor + bytes > room) {
            chain.RecordLanes();
            cursor = 0;
        }
        peak = std::max(peak, cursor + bytes);
        chain.Lane([&] {
            for (const auto &f : group) {
                const auto &basis = f.Basis;
                const auto offset = IndexOf(cursor / width(basis));
                const auto capacity = (bytes / width(basis) - basis.Count) / 32;
                const bool position = &basis == &base.Position;
                EvaluateControls(chain, pipelines, basis, {basis.Table, work.Slot, f.Source.ValuesSlot, f.Source.Offset, f.Components, 0, offset, InvalidSlot}, position);
                for (uint32_t first = 0; first < base.Fans.size();) {
                    const auto begin = base.Fans[first].First;
                    uint32_t end = first;
                    while (end < base.Fans.size() && base.Fans[end].First + base.Fans[end].Count - begin <= capacity) ++end;
                    const SurfaceFanJob pc{basis.Table, work.Slot, offset, basis.Fans.Offset + first, basis.Sectors, InvalidOffset, InvalidSlot, basis.Count, Demand.Slot, f.First + first, begin, f.Tolerance};
                    SurfaceGroups(chain, pipelines[position ? MeshPass::SurfaceFans : MeshPass::SurfaceFieldFans], pc, end - first);
                    first = end;
                }
            }
        });
        // Both packed positions and four-component field controls start at an element boundary.
        constexpr auto alignment = std::lcm(sizeof(vec3), sizeof(vec4));
        cursor = (cursor + bytes + alignment - 1) / alignment * alignment;
    }
    // The jobs use a bindless slot. Allocate its backing only once, after
    // the last range is known, without copying any intermediate controls.
    work.SetUsedSize(peak);
    chain.Submit();
}

void SurfaceBuffers::UpdateControls(mtl::ComputeChain &chain, const MeshPipelines &pipelines, const SurfaceBasis &basis, NamedAttributeRef source, NamedAttributeRef destination, bool sparse, SlotOffset demand, float tolerance) {
    Dirty.SetUsedSize(sparse ? Points.Count<vec3>() : 0u);
    EvaluateControls(chain, pipelines, basis, {basis.Table, destination.ValuesSlot, source.ValuesSlot, source.Offset, 3, 0, destination.Offset, sparse ? Dirty.Slot : InvalidSlot}, true, demand, tolerance);
}

void SurfaceBuffers::SampleSites(mtl::ComputeChain &chain, const MeshPipelines &pipelines, const SurfacePartition &cut) {
    if (!cut.Sites.Count) return;
    const auto count = Sites.Count<uint32_t>();
    Positions.SetUsedSize(size_t(count) * sizeof(vec3));
    Normals.SetUsedSize(Positions.UsedSize);
    Corners.SetUsedSize(size_t(count) * sizeof(uint32_t));
    CornerFaces.SetUsedSize(Corners.UsedSize);
    auto pc = Bindings(cut);
    pc.FirstSite = cut.Sites.Offset;
    chain.Lane([&] { SurfaceThreads(chain, pipelines[MeshPass::SurfaceSites], pc, cut.Sites.Count); });
}

// A field's control offset is the same for the lattice and for the final cut.
void SurfaceBuffers::Fields(mtl::ComputeChain &chain, const MeshPipelines &pipelines, FieldPass pass, std::span<const Field> fields, bool refresh) {
    if (pass == FieldPass::Controls) {
        std::ranges::fill(FieldDepths.SetCount<uvec2>(fields.empty() ? 0u : Placements.Count<SurfacePlacement>()), uvec2{});
        FieldDirty.SetUsedSize(Dirty.UsedSize ? FieldControls.Count<vec4>() : 0u);
    }
    // Linked placements with different cuts can still read the same attribute.
    std::map<std::array<uint32_t, 8>, uint32_t> controls;
    std::vector<SurfaceFieldJob> bounds;
    uint32_t next = 0;
    for (const auto &f : fields) {
        const auto &draw = f.Draw;
        const auto &basis = f.Basis;
        const bool direct = !f.Components || (basis.Direct() && !f.Height);
        auto dirty = InvalidSlot;
        // Only a refresh assigns control addresses. Every sampling pass reuses
        // them, even for a new camera cut or a different set of visible draws.
        if (pass == FieldPass::Controls && !direct) {
            const auto [it, fresh] = controls.try_emplace(std::array{basis.Table, basis.FirstRow, basis.Runs, basis.Inputs.Offset, f.Source.ValuesSlot, f.Source.Offset, f.Components, uint32_t(f.Height != nullptr)}, next);
            f.Control = it->second;
            if (fresh) next = IndexOf(uint64_t(next) + basis.Count);
            if (next <= FieldDirty.UsedSize) dirty = FieldDirty.Slot;
            if (fresh) chain.Lane(f.Demand.Slot == InvalidSlot ? draw.Patches.Offset : f.Demand.Offset, [&] {
                EvaluateControls(chain, pipelines, basis, {basis.Table, FieldControls.Slot, f.Source.ValuesSlot, f.Source.Offset, f.Components, 0, f.Control, dirty}, false, f.Demand, f.Tolerance);
            });
        }
        auto patches = basis.Patches;
        patches.Offset -= draw.Patches.Offset;
        patches.Prefix -= draw.Patches.Offset;
        patches.Split += draw.Patches.Offset;
        const SurfaceFieldRef input{basis.Table, direct ? f.Source.ValuesSlot : FieldControls.Slot, patches, direct ? f.Source.Offset : f.Control, basis.LinearRoots, direct ? f.Components : 4u};
        const SurfaceFieldJob job{input, f.Components && (pass == FieldPass::Controls || refresh) ? FieldDepths.Slot : InvalidSlot, Tiles.Slot, f.Components, draw.Patches.Offset, draw.Tiles.Offset, f.Normal ? Normals.Slot : Values.Slot, f.FirstValue, f.Tolerance, uint32_t(f.Normal), Sites.Slot, Grids.Slot, draw.Sites.Offset, basis.Support, f.Reuse ? Placements.Slot : InvalidSlot, dirty};
        if (pass == FieldPass::Controls) {
            if (f.Height) f.Height->Field = input;
            bounds.push_back(job);
            bounds.back().Count = draw.Patches.Count;
        } else if (pass == FieldPass::Sites) {
            if (draw.Sites.Count) chain.Lane([&] { SurfaceThreads(chain, pipelines[MeshPass::SurfaceFieldSites], job, draw.Sites.Count); });
        } else if (draw.Tiles.Count) chain.Lane([&] { SurfaceGroups(chain, pipelines[MeshPass::SurfaceFieldSamples], job, draw.Tiles.Count); });
    }
    if (pass == FieldPass::Controls) {
        FieldControls.SetUsedSize(uint64_t(next) * sizeof(vec4));
        // Finish shared producers before ordering field reductions within each draw.
        chain.RecordLanes();
        for (const auto &job : bounds)
            chain.Lane(job.FirstPatch, [&] { mtl::GatherPass(chain, pipelines[MeshPass::SurfaceFieldBounds], job, job.Count); });
    }
    chain.RecordLanes();
}

void SurfaceBuffers::SampleMotion(mtl::ComputeChain &chain, const MeshPipelines &pipelines, const SurfaceBuffers &layout, const SurfacePartition &sharp, const SurfacePartition &pose, uint32_t vertex_shift, NamedAttributeRef controls, SlotOffset lattice) {
    auto pc = Bindings(pose);
    if (controls.ValuesSlot != InvalidSlot) {
        pc.Points = controls.ValuesSlot;
        pc.ControlBase = controls.Offset;
        if (lattice.Slot == InvalidSlot) pc.Grids = InvalidSlot;
    }
    pc.Tiles = layout.Tiles.Slot;
    pc.Corners = layout.Corners.Slot;
    pc.Normals = pc.Triangles = InvalidSlot;
    pc.FirstTile = sharp.Tiles.Offset;
    pc.VertexShift = vertex_shift;
    pc.PatchShift = pose.Patches.Offset - sharp.Patches.Offset;
    pc.MotionDomains = pose.Table->Domains;
    pc.MotionRoots = lattice;
    SurfaceGroups(chain, pipelines[pc.Grids != InvalidSlot ? MeshPass::SurfaceOffsetMeshlets : MeshPass::SurfaceMeshlets], pc, sharp.Tiles.Count);
}

void SurfaceBuffers::Resample(mtl::ComputeChain &chain, const MeshPipelines &pipelines, std::span<SurfacePartition *const> cuts, bool recut, bool sparse) {
    if (cuts.empty()) return;
    const auto each = [&](auto fn) { return cuts | std::views::transform(fn) | std::ranges::to<std::vector>(); };
    const auto samples = each([&](auto *cut) {
        auto pc = Bindings(*cut);
        pc.FirstTile = cut->Tiles.Offset;
        pc.RayIndices = RayIndices.UsedSize ? RayIndices.Slot : InvalidSlot;
        if (!recut) pc.Triangles = InvalidSlot;
        if (!recut && sparse) pc.Dirty = Dirty.Slot;
        return pc;
    });
    // Place and Connect read the same jobs. Connect and sampling traverse the same tiles.
    const auto tiles = mtl::UploadJobTable(chain, std::span{samples}, each([](auto *cut) { return cut->Tiles.Count; }));
    if (recut) {
        const auto jobs = each([&](auto *cut) { return Job(*cut); });
        auto connect = tiles;
        connect.Constants.Jobs = chain.Upload(std::as_bytes(std::span{jobs}), alignof(SurfaceCutJob));
        const auto patches = each([](auto *cut) { return cut->Patches.Count; });
        chain.Jobs(pipelines[MeshPass::SurfacePlace], mtl::JobTiles(chain, connect.Constants.Jobs, patches), 32u);
        chain.Jobs(pipelines[MeshPass::SurfaceConnect], connect, 32u);
    }
    chain.Jobs(pipelines[Grids.UsedSize ? MeshPass::SurfaceOffsetMeshlets : MeshPass::SurfaceMeshlets], tiles, 32u);
}

// Copy only the exact draw payload out of the transient graph read. Each refined face is a quad.
// Keep its two original triangles together, including the operator's choice of diagonal.
void SurfaceBuffers::AppendFixed(SurfacePartition &draw, const Mesh &mesh, uint32_t draw_id, bool rays) {
    const auto &store = mesh.GetStore();
    const auto id = mesh.GetStoreId();
    const auto &record = store.Get(draw_id);
    const auto &a = store.Arenas();
    const auto &conn = mesh.GetConnectivity();
    using D = MeshStore::ElementDomain;
    const auto vertices = mesh.CornerVertices();
    const auto firsts = store.GetHandleValues(id, D::Face, a.FaceTriangles);
    const auto triangles = store.GetHandleValues(id, D::Triangle, a.Triangles);
    const auto parents = store.AttributeView<int32_t>(store.FindAttribute(id, CageFaceName));
    const auto materials = store.FacePrimitives(id);
    const auto normals = store.GetCornerNormalView(id);
    draw.Vertices = Extend<vec3>(Positions, mesh.VertexValues().size());
    draw.Corners = Extend<uint32_t>(Corners, 4ull * mesh.FaceCount());
    draw.Triangles = Extend<uvec3>(Triangles, 2ull * mesh.FaceCount());
    draw.Meshlets.Offset = Meshlets.Count<MeshletRecord>();
    const auto positions = Positions.GetMutableSpan<vec3>(draw.Vertices);
    for (auto v : mesh.vertices()) positions[*v] = mesh.VertexValues()[*v].Position;
    const auto indices = Corners.GetMutableSpan<uint32_t>();
    const auto faces = CornerFaces.SetCount<uint32_t>(indices.size());
    const auto shading = Normals.SetCount<vec3>(indices.size());
    const auto tris = Triangles.GetMutableSpan<uvec3>();
    const auto local = LocalTriangles.SetCount<MeshletTriangle>(tris.size());
    const auto ray = RayIndices.SetCount<uvec3>(rays ? tris.size() : 0u);
    uint32_t h = draw.Corners.Offset, t = draw.Triangles.Offset;
    MeshletRecord *cluster = nullptr;
    for (auto f : mesh.faces()) {
        const auto primitive = store.PrimitiveRoute(record, materials.GetOr(*f), 0u);
        const auto range = conn.FaceRange(*f);
        Check(range.y - range.x == 4u && primitive != InvalidOffset);
        if (!cluster || cluster->Primitive != primitive || cluster->VertexCount + 4u > uint32_t(MeshletLimit::MaxVertices) ||
            cluster->TriangleCount + 2u > uint32_t(MeshletLimit::MaxTriangles)) {
            cluster = &Meshlets.SetCount<MeshletRecord>(Meshlets.Count<MeshletRecord>() + 1u).back();
            *cluster = {.TriangleOffset = t - draw.Triangles.Offset, .VertexOffset = h, .LocalTriangleOffset = t, .Primitive = primitive};
        }
        for (uint32_t i = 0; i < 4; ++i) {
            indices[h + i] = draw.Vertices.Offset + vertices[range.x + i];
            faces[h + i] = uint32_t(parents[*f]);
            shading[h + i] = normals[range.x + i];
        }
        for (uint32_t i = 0; i < 2; ++i, ++t) {
            const auto tri = triangles[firsts[*f] + i];
            for (uint32_t c = 0; c < 3; ++c) {
                const auto j = tri[c] - range.x;
                Check(j < 4u);
                tris[t][c] = h + j;
                local[t][c] = uint8_t(cluster->VertexCount + j);
                if (rays) ray[t][c] = indices[h + j];
            }
        }
        cluster->VertexCount += 4;
        cluster->TriangleCount += 2;
        h += 4;
    }
    draw.Meshlets.Count = Meshlets.Count<MeshletRecord>() - draw.Meshlets.Offset;
}

void SurfaceBuffers::Refit(mtl::ComputeChain &chain, const MeshPipelines &pipelines, std::span<SurfacePartition *const> owners, std::span<const Range> changes, bool rebuild) {
    const auto count = Meshlets.Count<MeshletRecord>();
    if (!count) return Nodes.SetUsedSize(0);
    uint32_t nodes = 0;
    const Range all{0, count};
    if (changes.empty()) changes = std::span{&all, 1u};
    std::vector<MeshletBoundsJob> refits;
    std::vector<uint32_t> groups;
    for (const auto range : changes) {
        refits.push_back(MeshletBoundsJob{.Count = range.Count, .FirstMeshlet = range.Offset, .MeshletSlot = Meshlets.Slot, .MeshletVertexSlot = Corners.Slot, .LocalTrianglesSlot = LocalTriangles.Slot, .VertexSlot = Positions.Slot});
        groups.push_back((range.Count + MeshletBoundsTile - 1) / MeshletBoundsTile);
    }
    chain.Jobs(pipelines[MeshPass::MeshletBoundsRefit], mtl::UploadJobTable(chain, std::span<const MeshletBoundsJob>{refits}, groups), MeshletBoundsTile);
    // A recut can shift the child ranges and the live bits of the dense traversal tree.
    if (rebuild) changes = std::span{&all, 1u};
    LodNodeRefits trees;
    for (auto *draw : owners) {
        const auto range = draw->Meshlets;
        draw->FirstNode = nodes;
        const auto size = TreeNodeCount(range.Count), first = TreeFirstItem(size);
        const LodNodeRefitJob tree{.Nodes = {Nodes.Slot, nodes}, .FirstItem = first, .ChildEnd = first + range.Count, .FirstMeshlet = range.Offset, .MeshletLiveSlot = InvalidSlot, .MeshletSlot = Meshlets.Slot};
        while (!changes.empty() && changes.front().Offset + changes.front().Count <= range.Offset) changes = changes.subspan(1);
        for (auto run : changes) {
            if (run.Offset >= range.Offset + range.Count) break;
            const auto begin = std::max(run.Offset, range.Offset) - range.Offset;
            const auto end = std::min(run.Offset + run.Count, range.Offset + range.Count) - range.Offset;
            if (begin < end) trees.Add(tree, TreeParent(first + begin), TreeParent(first + end - 1));
        }
        nodes += size;
    }
    Nodes.SetUsedSize(nodes * sizeof(LodNode));
    trees.Encode(chain, pipelines);
}

// Wire vertices use the same mask in the last limit pass as in a split.
// Accumulate both neighbors from the old positions before moving any point.
uint32_t SurfaceLoose::Append(const Mesh &mesh, uint32_t levels, uint32_t first_meshlet, const SurfaceStorage *table, uint32_t routes, std::span<const vec3> posed, std::span<const uint32_t> vertex_sites, std::span<const vec3> offsets) {
    const auto &store = mesh.GetStore();
    const auto id = mesh.GetStoreId();
    const auto &record = store.Get(routes);
    const auto &conn = mesh.GetConnectivity();
    const auto corners = mesh.CornerVertices();
    const auto primitives = store.VertexPrimitives(id);
    const auto colors = store.VertexAttribute<vec3>(id, ColorName);
    const auto opacity = store.VertexAttribute<float>(id, OpacityName);
    const auto varying = [&](std::string_view name) {
        const auto attr = store.FindAttribute(id, name);
        return attr != InvalidOffset && store.GetAttribute(attr).Interpolation == SurfaceInterpolation::Varying;
    };
    const bool color_linear = varying(ColorName), opacity_linear = varying(OpacityName);
    const auto normals = store.GetCornerNormalView(id);
    const auto points = mesh.VertexValues();
    const auto first = IndexOf(Positions.size());
    struct Segment {
        uint32_t A, B, Handle, Primitive;
    };
    std::vector<Segment> lines;
    std::unordered_map<uint32_t, uint32_t> indices;
    std::vector<uint32_t> degrees;
    const auto add = [&](uint32_t v) {
        auto [it, inserted] = indices.try_emplace(v, IndexOf(Positions.size()));
        if (inserted) {
            Positions.push_back(posed.empty() ? points[v].Position : posed[v]);
            Shading.push_back({normals.VertexNormals[v], vec4{colors.GetOr(v, vec3{1.f}), opacity.GetOr(v, 1.f)}});
            degrees.push_back(conn.Incoming({v}).y);
        }
        return it->second;
    };
    // Reuse the sparse handle lists across cuts and poses. Exact polygon reads have their own topology.
    const auto wire = [&](uint32_t e) {
        const auto h = conn.EdgeHalfedge(e);
        const auto a = corners[*conn.Opposite(h)], b = corners[*h];
        lines.push_back({add(a), add(b), e, store.PrimitiveRoute(record, primitives.GetOr(a), 1u)});
    };
    if (table) {
        for (auto e : table->Wires) wire(e);
    } else {
        for (auto e : mesh.edges())
            if (!conn.FaceOf(conn.EdgeHalfedge(*e))) wire(*e);
    }
    for (uint32_t level = 0; levels && !lines.empty() && level <= levels; ++level) {
        struct Neighbors {
            vec3 Position{};
            vec4 Color{};
            uint32_t Count{};
        };
        std::vector<Neighbors> neighbors(degrees.size());
        const auto connect = [&](uint32_t a, uint32_t b) {
            auto &n = neighbors[a - first];
            n.Position += Positions[b];
            n.Color += Shading[b].Color;
            ++n.Count;
        };
        const auto count = lines.size();
        for (size_t i = 0; i < count; ++i) {
            const auto [a, b, handle, primitive] = lines[i];
            connect(a, b);
            connect(b, a);
            if (level == levels) continue;
            const auto mid = IndexOf(Positions.size());
            Positions.push_back(.5f * (Positions[a] + Positions[b]));
            Shading.push_back({{}, .5f * (Shading[a].Color + Shading[b].Color)});
            degrees.push_back(2);
            lines[i].B = mid;
            lines.push_back({mid, b, handle, primitive});
        }
        for (auto [i, sum] : std::views::enumerate(neighbors)) {
            if (sum.Count != 2u || degrees[i] != 2u) continue;
            auto &point = Positions[first + i];
            point = .75f * point + .125f * sum.Position;
            auto &color = Shading[first + i].Color;
            const auto smooth = .75f * color + .125f * sum.Color;
            if (!color_linear)
                for (int c = 0; c < 3; ++c) color[c] = smooth[c];
            if (!opacity_linear) color.w = smooth.w;
        }
    }
    // Displacement is evaluated after wire refinement. Only endpoints shared with a face move.
    if (!vertex_sites.empty())
        for (const auto &[v, index] : indices)
            if (vertex_sites[v] != InvalidOffset) Positions[index] += offsets[vertex_sites[v]];
    MeshletRecord *cluster = nullptr;
    uint32_t count = 0;
    const auto emit = [&](uint32_t topology, uint32_t primitive, uint32_t handle, uint32_t a, uint32_t b = InvalidOffset) {
        if (!cluster || cluster->Topology != topology || cluster->Primitive != primitive || cluster->TriangleCount == 16)
            cluster = &Clusters.emplace_back(first_meshlet + count++, MeshletRecord{.TriangleOffset = IndexOf(Handles.size()), .VertexOffset = IndexOf(Vertices.size()), .Primitive = primitive, .Topology = topology}).second;
        ++cluster->TriangleCount;
        cluster->VertexCount += topology == 1u ? 2u : 1u;
        Handles.push_back(handle);
        Vertices.push_back(a);
        if (topology == 1u) Vertices.push_back(b);
    };
    for (auto [a, b, h, primitive] : lines) emit(1u, primitive, h, a, b);
    const auto point = [&](uint32_t v) { emit(2u, store.PrimitiveRoute(record, primitives.GetOr(v), 2u), v, add(v)); };
    if (table) {
        for (auto v : table->Isolated) point(v);
    } else {
        for (auto v : mesh.vertices())
            if (!conn.Incoming(v).y) point(*v);
    }
    IndexOf(uint64_t(first_meshlet) + count);
    return count;
}

void SurfaceBuffers::WriteLoose(const SurfaceLoose &loose) {
    if (loose.Positions.empty()) {
        LooseShading.SetUsedSize(0);
        return;
    }
    const auto first = Positions.Count<vec3>();
    auto &streams = Streams.GetMutableSpan<SurfaceStreams>().front();
    streams.LooseShading = LooseShading.Slot;
    streams.FirstLoose = first;
    LooseShading.SetUsedSize(0);
    LooseShading.Update(BytesOf(loose.Shading));
    // Triangle corners and triangle IDs are dense. Only wires and points need explicit handles.
    const auto base = Corners.Count<uint32_t>();
    const auto handles = IndexOf(base + loose.Vertices.size());
    const auto records = Meshlets.GetMutableSpan<MeshletRecord>();
    for (const auto &[i, cluster] : loose.Clusters) {
        records[i] = cluster;
        records[i].VertexOffset += base;
        records[i].TriangleOffset += handles;
    }
    Positions.Update(BytesOf(loose.Positions), Positions.UsedSize);
    auto vertices = Corners.SetCount<uint32_t>(handles).subspan(base);
    std::ranges::transform(loose.Vertices, vertices.begin(), [first](uint32_t v) { return first + v; });
    Corners.Update(BytesOf(loose.Handles), Corners.UsedSize);
}

// Join incident patches through the same corner owners used by the GPU cut.
std::vector<uint32_t> SurfaceStorage::OffsetOwners(std::span<const uint8_t> forced) const {
    std::vector<uint32_t> parent(Patches.size());
    std::iota(parent.begin(), parent.end(), 0u);
    const auto find = [&](uint32_t i) {
        while (i != parent[i]) i = parent[i] = parent[parent[i]];
        return i;
    };
    for (uint32_t p = 0; p < Patches.size(); ++p)
        for (const auto &run : Charts[p].Sides) {
            const auto a = find(p), b = find(Intervals[run.Begin].CornerOwner / 4);
            parent[std::max(a, b)] = std::min(a, b);
        }
    std::vector<bool> finite(Patches.size());
    for (uint32_t p = 0; p < Patches.size(); ++p) {
        parent[p] = find(p);
        if (Roots[Domains[p].Root].Sharp || Patches[p].LimitCorners || (!forced.empty() && forced[p]))
            finite[parent[p]] = true;
    }
    for (auto &owner : parent)
        if (finite[owner]) owner = InvalidOffset;
    return parent;
}

// Use the patch inside each cell at a crease, independent of the camera cut.
// Auto has one viewport split and at most two capture splits. Follow the
// polygon masks' winning parent at each split, before collapsing any weights.
// Corner order in this array is the same as the displacement sites.
void SurfaceStorage::GridValues(const Mesh &mesh, uint32_t levels, const SubdivisionRules &rules, uint32_t source, std::span<const SurfaceGrid> grids, uint32_t first_site, std::span<uint32_t> values) const {
    const auto &store = mesh.GetStore();
    const auto &attr = store.GetAttribute(source);
    const bool corner = attr.Domain == AttributeDomain::Corner;
    const bool crease = IsSubdivisionAttribute(attr);
    const auto vertices = mesh.CornerVertices();
    const auto &conn = mesh.GetConnectivity();
    const auto sharp = Tag<float>(mesh, EdgeCreaseName);
    const auto read = [&](uint32_t h) {
        const auto id = corner ? h : vertices[h];
        if (crease) {
            float w = store.AttributeView<float>(source).GetOr(id);
            for (uint32_t i = 0; i < levels; ++i) w = TopoChildSharpness(w);
            return std::bit_cast<uint32_t>(w);
        }
        if (attr.Type == AttributeType::Bool) return uint32_t(store.AttributeView<bool>(source).GetOr(id));
        return uint32_t(store.AttributeView<int32_t>(source).GetOr(id));
    };
    const auto sides = !crease && !corner && !mesh.HasClosedSurface() ? EdgeIncidence(mesh) : std::vector<uint32_t>{};
    // Interior edge provenance lists the representative's start first.
    // A boundary uses the two-source midpoint rule, which selects its end.
    const auto edge = [&](uint32_t h) {
        if (crease) return 0u;
        if (corner) return read(h);
        const auto e = conn.HalfedgeEdgeValues[h];
        const auto rep = conn.EdgeHalfedge(e), other = conn.Opposite(rep);
        if (!other || (!sides.empty() && sides[e] != 2)) return read(*rep);
        if (rules.Triangles == TriangleSubdivision::Smooth && attr.Interpolation != SurfaceInterpolation::Varying) {
            const auto a = conn.FaceRange(*conn.FaceOf(rep)), b = conn.FaceRange(*conn.FaceOf(other));
            const auto n = a.y - a.x, m = b.y - b.x;
            const float w = SubdivisionFaceWeight(true, n == 3, m == 3, sharp.GetOr(e));
            if (w / float(std::min(n, m)) > .5f - w) return read(n <= m ? a.x : b.x);
        }
        return read(*conn.Previous(rep));
    };
    using Quad = std::array<uint32_t, 4>;
    for (uint32_t p = 0; p < Domains.size(); ++p) {
        const auto d = Domains[p];
        if (d.X || d.Y) continue;
        const auto &root = Roots[d.Root];
        auto dst = values.subspan(grids[p].First - first_site);

        const auto first = conn.FaceRange(root.Face).x;
        const bool quad = !root.Subface;
        const uint32_t size = grids[p].Size;
        const auto put = [&](uint32_t x, uint32_t y, uint32_t rotation, const Quad &values) {
            for (uint32_t i = 0; i < 4; ++i) dst[4 * (y * size + x) + ((i + rotation) & 3)] = values[i];
        };
        for (uint32_t i = 0; i < (quad ? 4u : 1u); ++i) {
            const auto h = root.First + i;
            const auto next = *conn.Next({h}), prev = *conn.Previous({h});
            const auto x = [](uint32_t c) { return ((c + 1u) >> 1) & 1u; };
            const auto y = [](uint32_t c) { return (c >> 1) & 1u; };
            const Quad parent{read(h), edge(next), crease ? 0u : read(first), edge(h)};
            if (levels == 1u) {
                put(x(i), y(i), i, parent);
                continue;
            }
            // The lowest child halfedge represents a shared edge. Radial
            // edges compare sibling order, outer edges compare parent faces.
            const auto from = [&](uint32_t c) {
                if (corner) return false;
                if (c == 1u) return h < next;
                if (c == 2u) return h < prev;
                const auto side = c ? h : next;
                const auto twin = conn.Opposite({side});
                const auto e = conn.HalfedgeEdgeValues[side];
                if (!sides.empty() && sides[e] > 1 && (!twin || sides[e] != 2))
                    return vertices[side] != vertices[*conn.EdgeHalfedge(e)];
                return twin && root.Face < *conn.FaceOf(twin);
            };
            const auto mid = [&](uint32_t c) { return crease ? 0u : parent[from(c) ? c : (c + 1u) & 3u]; };
            for (uint32_t j = 0; j < 4; ++j) {
                const auto c = (i + j) & 3u;
                put(2 * x(i) + x(c), 2 * y(i) + y(c), c,
                    {parent[j], mid(j), crease ? 0u : parent[0], mid((j + 3) & 3u)});
            }
        }
    }
}

Range SurfaceBuffers::AppendLattice(SurfacePartition &cut, uint32_t levels, std::span<const uint32_t> owners, std::span<const uint8_t> reserve, std::span<const uint32_t> corners, std::span<uint32_t> vertex_sites) {
    const auto &plan = *cut.Table;
    const auto first_patch = cut.Patches.Offset;
    const auto start = Sites.Count<uint32_t>();
    auto count = start;
    struct Grid {
        uint32_t First{InvalidOffset}, Size{};
    };
    std::vector<Grid> roots(plan.Roots.size());
    std::unordered_map<uint64_t, uint32_t> heads;
    const bool first = !Grids.UsedSize;
    auto grids = Grids.SetCount<SurfaceGrid>(Placements.Count<SurfacePlacement>());
    if (first) std::ranges::fill(grids, SurfaceGrid{});
    for (uint32_t p = 0; p < plan.Domains.size(); ++p) {
        auto &grid = grids[first_patch + p];
        grid = {.Source = first_patch};
        if (!owners.empty() && owners[p] != InvalidOffset) {
            grid.Owner = first_patch + owners[p];
            if (reserve.empty() || !reserve[owners[p]]) continue;
        }
        const auto d = plan.Domains[p];
        auto &root = roots[d.Root];
        if (root.First == InvalidOffset) {
            const auto &face = plan.Roots[d.Root];
            const uint32_t depth = levels - face.Subface;
            if (depth >= 15) throw std::length_error("Subdivision displacement lattice exceeds 32-bit site addresses");
            root.Size = 1u << depth;
            root.First = count;
            count = IndexOf(count + 4ull * root.Size * root.Size);
            if (!vertex_sites.empty()) {
                // The outer corners of a root coincide with the original wire endpoints.
                const uint32_t last = root.Size - 1, cells[]{0, last, root.Size * root.Size - 1, last * root.Size};
                for (uint32_t i = 0; i < (face.Subface ? 1u : 4u); ++i)
                    vertex_sites[corners[face.First + i]] = root.First + 4 * cells[i] + i;
            }
        }
        const uint32_t step = Unit / root.Size;
        grid = {.First = root.First, .Size = root.Size, .U = float(d.X) / step, .V = float(d.Y) / step, .Span = float(d.Span) / step, .Owner = grid.Owner, .Source = first_patch};
    }
    auto sites = Sites.SetCount<uint32_t>(count);
    auto links = Links.SetCount<uint32_t>(count);
    std::ranges::fill(sites.subspan(start), InvalidOffset);
    for (uint32_t p = 0; p < plan.Domains.size(); ++p) {
        const auto &root = grids[first_patch + p];
        if (!root.Size) continue;
        const auto d = plan.Domains[p];
        const uint32_t step = Unit / root.Size;
        for (uint32_t y = d.Y / step; y * step < d.Y + d.Span; ++y)
            for (uint32_t x = d.X / step; x * step < d.X + d.Span; ++x)
                for (uint32_t c = 0; c < 4; ++c) {
                    const auto u = (x + uint32_t(c == 1 || c == 2)) * step, v = (y + uint32_t(c >= 2)) * step;
                    if (u < d.X || u > d.X + d.Span || v < d.Y || v > d.Y + d.Span) continue;
                    const uint32_t i = root.First + 4u * (y * root.Size + x) + c;
                    if (sites[i] != InvalidOffset) continue;
                    sites[i] = first_patch + p;
                    const auto address = LatticeKey(plan, p, root, u / step, v / step);
                    const auto [it, added] = heads.try_emplace(address, i);
                    links[i] = added ? i : std::exchange(links[it->second], i);
                }
    }
    Check(!std::ranges::contains(sites.subspan(start), InvalidOffset));
    Offsets.SetUsedSize(sites.size() * sizeof(vec3));
    Diagonals.SetUsedSize(sites.size() / 4);
    return cut.Sites = {start, IndexOf(sites.size()) - start};
}

// Each 8x8 block encloses the texels and finite differences needed by both filters.
// Each following level folds another 8x8 blocks, up to the entire image.
void SurfaceBuffers::BuildHeightTiles(mtl::ComputeChain &chain, const MeshPipelines &pipelines, uint32_t index, uvec2 extent, bool reuse) {
    uint32_t input = InvalidOffset;
    EachHeightLevel(extent, [&](uvec2 size, uint64_t count) {
        const auto block = Extend<HeightTile>(HeightTiles, count);
        if (reuse) return;
        const HeightTilePass pc{Heights.Slot, index, input, block.Offset, size};
        SurfaceGroups(chain, pipelines[MeshPass::SurfaceHeightTiles], pc, block.Count);
        input = block.Offset;
    });
}

bool SurfaceBuffers::CheckOffsets(mtl::ComputeChain &chain, const MeshPipelines &pipelines, const SurfacePartition &cut) {
    const auto patches = cut.Patches;
    bool direct = false;
    for (auto &grid : Grids.GetMutableSpan<SurfaceGrid>(patches)) {
        direct |= grid.Owner != InvalidOffset;
        grid.Rejected = grid.Changed = 0;
    }
    if (!direct) return false;
    auto pc = Bindings(cut);
    chain.Lane([&] { SurfaceThreads(chain, pipelines[MeshPass::SurfaceOffsetBounds], pc, patches.Count); });
    return true;
}

void SurfaceBuffers::UpdateBounds(mtl::ComputeChain &chain, const MeshPipelines &pipelines, const SurfacePartition &cut) {
    if (!cut.Patches.Count || cut.SharedBounds) return;
    auto pc = Bindings(cut);
    if (Dirty.UsedSize && !cut.Borrow) {
        pc.Dirty = Dirty.Slot;
        if (FieldDepths.UsedSize) pc.Fields = FieldDepths.Slot;
    }
    const auto rings = cut.Table->Rings;
    chain.Lane([&] {
        if (rings.Count) {
            const SurfaceRingJob job{pc.Patches, rings.Offset, pc.Support, pc.Points, pc.ControlBase, pc.Envelopes, pc.FirstRing};
            SurfaceThreads(chain, pipelines[MeshPass::SurfaceRingBounds], job, rings.Count);
        }
        SurfaceThreads(chain, pipelines[MeshPass::SurfaceBounds], pc, cut.Patches.Count);
    });
}

SurfaceCutJob SurfaceBuffers::Job(const SurfacePartition &partition, SurfaceProjection projection, uint32_t bias) const {
    const auto &table = *partition.Table;
    return {
        .Charts = table.Charts, .Intervals = table.Intervals, .Placement = Placements.Slot, .Blocks = Blocks.Slot, .Requests = Requests.Slot,
        .Patches = table.Data.Slot, .First = partition.Patches.Offset, .Count = partition.Patches.Count,
        .FirstInterval = partition.Intervals.Offset, .FirstBlock = partition.Blocks.Offset, .Passes = table.BalancePasses, .Bias = bias,
        .Edges = Edges.Slot, .ControlBase = partition.Controls.Offset, .FirstEnvelope = partition.FirstEnvelope, .PatchBase = table.Patches,
        .Tiles = Tiles.Slot, .Corners = Corners.Slot, .Meshlets = Meshlets.Slot,
        .FirstVertex = partition.Vertices.Offset, .FirstTriangle = partition.Triangles.Offset, .FirstTile = partition.Tiles.Offset,
        .Refresh = projection.Refresh, .Bounds = Envelopes.Slot, .Support = table.Support.Offset, .Controls = partition.Controls.ValuesSlot,
        .Grids = Grids.UsedSize ? Grids.Slot : InvalidSlot, .Fields = FieldDepths.UsedSize ? FieldDepths.Slot : InvalidSlot,
        .Clips = Clips.Slot, .FirstClip = projection.Clips.Offset, .ClipCount = projection.Clips.Count,
        .HalfExtent = projection.HalfExtent, .Tolerance = projection.Tolerance, .Near = projection.Near, .SecondaryScale = projection.SecondaryScale,
        .FacePrimitives = partition.FacePrimitives, .Routes = partition.Routes, .IntervalCount = partition.Intervals.Count,
    };
}

// A changing draw enables its entire tile range on the next relaxation.
// The last active draw bounds the indirect dispatch. Earlier inactive draws exit immediately.
void SurfaceBuffers::Schedule(mtl::ComputeChain &chain, const MeshPipelines &pipelines, std::span<SurfaceCutJob> jobs) {
    if (jobs.empty()) return;
    chain.RecordLanes();
    const auto count = IndexOf(jobs.size());
    const auto rounds = std::ranges::max(jobs, {}, &SurfaceCutJob::Passes).Passes;
    const auto range = chain.Scratch.Allocate(IndexOf(uint64_t(count) + 3 * (rounds - 1)));
    auto state = chain.Scratch.GetMutable(range);
    std::ranges::fill(state, 1u);
    for (uint32_t i = count; i < range.Count; i += 3) state[i] = 0;
    for (auto [i, job] : std::views::enumerate(jobs)) {
        job.Active = range.Offset + uint32_t(i);
        job.Arguments = range.Offset + count;
    }
    const auto data = chain.Upload(std::as_bytes(jobs), alignof(SurfaceCutJob));
    std::vector<uint32_t> sizes(count);
    const auto tiles = [&](auto size) {
        std::ranges::transform(jobs, sizes.begin(), size);
        return mtl::JobTiles(chain, data, sizes);
    };
    constexpr auto width = SurfaceBalanceWidth;
    auto patches = tiles([](auto &j) { return 1 + (j.Count - 1) / width; });
    const auto edges = tiles([](auto &j) { return 1 + (j.IntervalCount - 1) / width; });
    const auto blocks = tiles([](auto &j) { return 1 + (j.Count - 1) / (SurfaceBlockSize * width); });
    if (std::ranges::any_of(jobs, &SurfaceCutJob::ClipCount)) chain.Jobs(pipelines[MeshPass::SurfaceProject], patches, width);
    chain.Jobs(pipelines[MeshPass::SurfaceClearEdges], edges, width);
    const auto &balance = pipelines[MeshPass::SurfaceBalance];
    for (uint32_t round = 0; round <= rounds; ++round) {
        patches.Constants.Parameter = round;
        if (round < 2) chain.Jobs(balance, patches, width);
        else chain.IndirectJobs(balance, patches, range.Offset + count + 3 * (round - 2), width);
    }
    chain.Jobs(pipelines[MeshPass::SurfaceCount], patches, width);
    chain.Jobs(pipelines[MeshPass::SurfacePack], blocks, width);
}

uint64_t SurfaceShare(std::span<uint64_t> costs, uint64_t capacity) {
    std::ranges::sort(costs);
    auto left = uint32_t(costs.size());
    for (auto cost : costs) {
        const auto share = capacity / left;
        if (cost > share) return share;
        capacity -= cost;
        --left;
    }
    return costs.empty() ? 0u : costs.back();
}

// Read each block once. Even a cut too large to pack can request more isolation.
SurfaceBuffers::Summary SurfaceBuffers::Measure(const SurfacePartition &draw, uint32_t budget) const {
    uint64_t vertices = draw.Table->Corners, tiles = 0, corners = 0, triangles = 0, meshlets = 0;
    Summary result;
    for (const auto &block : Blocks.GetSpan<SurfaceBlock>(draw.Blocks)) {
        result.Dirty |= block.Dirty;
        result.Reduced = std::min(result.Reduced, block.Reduced);
        vertices += block.Size.Vertices;
        tiles += block.Size.Tiles;
        corners += block.Size.Corners;
        triangles += block.Size.Triangles;
        meshlets += block.Size.Meshlets;
    }
    if (!(result.Dirty & SurfaceChange::Failed) && triangles <= budget)
        result.Size = {IndexOf(vertices), IndexOf(tiles), IndexOf(corners), IndexOf(triangles), IndexOf(meshlets)};
    return result;
}

// Use the same layout for preflight and allocation.
static void Outputs(auto &out, const SurfaceSize &size, bool rays, auto add) {
    add(out.Tiles, size_t(size.Tiles) * sizeof(SurfaceTile));
    add(out.Corners, size_t(size.Corners) * sizeof(uint32_t));
    add(out.Positions, size_t(size.Vertices) * sizeof(vec3));
    add(out.Normals, size_t(size.Corners) * sizeof(vec3));
    add(out.CornerFaces, size_t(size.Corners) * sizeof(uint32_t));
    add(out.Triangles, size_t(size.Triangles) * sizeof(uvec3));
    add(out.RayIndices, rays ? size_t(size.Triangles) * sizeof(uvec3) : 0);
    add(out.Meshlets, size_t(size.Meshlets) * sizeof(MeshletRecord));
    add(out.LocalTriangles, size_t(size.Triangles) * sizeof(MeshletTriangle));
}

uint64_t SurfaceBuffers::InputBytes() const {
    uint64_t bytes = 0;
    for (auto *b : {&Points, &Dirty, &Edges, &Blocks, &Placements, &Requests, &Clips, &Envelopes, &Grids, &Sites, &Links, &Offsets, &Diagonals, &FiniteValues, &Heights, &HeightTiles, &FieldDepths, &FieldDirty, &FieldControls, &Streams})
        bytes += b->Contents().size();
    // Allow a partial page per pooled output including the tree, attributes
    // and loose shading. Each stream is shared across all draws in the view.
    Outputs(*this, {}, false, [&](const auto &, uint64_t) { bytes += PhysicalPageBytes - 1; });
    return bytes + 3 * (PhysicalPageBytes - 1);
}

uint64_t SurfaceBuffers::OutputBytes(const SurfaceSize &size, bool rays, bool reserve) {
    uint64_t bytes = 0;
    Outputs(*this, size, rays, [&](mtl::Buffer &buffer, uint64_t n) {
        bytes += n;
        if (reserve) buffer.SetUsedSize(n);
    });
    return bytes;
}

// Meshlets stay in traversal order. Only rays and lights enumerate every triangle in a draw.
void SurfaceBuffers::Pack(SurfacePartition &draw, SurfaceSize &cursor, const SurfaceSize &size, std::vector<Range> *changes, bool dense, bool spacing) {
    using C = SurfaceChange;
    if (!size.Tiles) {
        draw.Tiles = draw.Vertices = draw.Corners = draw.Triangles = draw.Meshlets = {};
        return;
    }
    auto blocks = Blocks.GetMutableSpan<SurfaceBlock>(draw.Blocks);
    const bool spaced = spacing && changes && blocks.size() > 1 &&
        !std::ranges::all_of(blocks, [](auto &block) { return block.Dirty & C::Geometry; });
    // A retained gap is at most twice the following count. Check the whole
    // draw once so the block prefix sum needs no per-component overflow tests.
    const uint64_t scale = spaced ? 3 : 1;
    IndexOf(cursor.Vertices + scale * size.Vertices);
    IndexOf(cursor.Corners + scale * size.Corners);
    IndexOf(cursor.Triangles + scale * size.Triangles);
    IndexOf(uint64_t(cursor.Meshlets) + size.Meshlets);
    IndexOf(uint64_t(cursor.Tiles) + size.Tiles);
    // Allow one average patch of growth before each block. Reclaim large
    // gaps on shrink so overhead stays bounded by the current cut.
    const auto retain = [&](uint32_t end, uint32_t old, uint32_t count) {
        if (!spaced) return end;
        const auto gap = (count + SurfaceBlockSize - 1) / SurfaceBlockSize;
        if (!draw.Spaced || uint64_t(old) > end + 2ull * gap) return end + gap;
        return std::max(old, end);
    };
    const auto knots = draw.Table->Corners;
    if (cursor.Vertices) cursor.Vertices = retain(cursor.Vertices, draw.Vertices.Offset, knots);
    const auto first = cursor;
    cursor.Vertices += knots;
    for (auto &block : blocks) {
        const auto prev = changes ? block.First : SurfaceSize{};
        cursor.Vertices = retain(cursor.Vertices, prev.Vertices, block.Size.Vertices);
        cursor.Corners = retain(cursor.Corners, prev.Corners, block.Size.Corners);
        if (!dense) cursor.Triangles = retain(cursor.Triangles, prev.Triangles, block.Size.Triangles);
        if (!changes || first.Vertices != draw.Vertices.Offset || cursor.Corners != prev.Corners ||
            (block.Size.Vertices && cursor.Vertices != prev.Vertices)) block.Dirty |= C::Topology;
        if (cursor.Triangles != prev.Triangles) block.Dirty |= C::Indices;
        if (cursor.Tiles != prev.Tiles) block.Dirty |= C::Connect;
        if (cursor.Meshlets != prev.Meshlets || first.Triangles != draw.Triangles.Offset) block.Dirty |= C::Place;
        if (changes && ((block.Dirty & (C::Topology | C::Geometry)) || cursor.Meshlets != prev.Meshlets))
            AppendRange(*changes, {cursor.Meshlets, block.Size.Meshlets});
        block.First = cursor;
        cursor.Vertices += block.Size.Vertices;
        cursor.Tiles += block.Size.Tiles;
        cursor.Corners += block.Size.Corners;
        cursor.Triangles += block.Size.Triangles;
        cursor.Meshlets += block.Size.Meshlets;
    }
    draw.Spaced = spaced;
    draw.Tiles = {first.Tiles, size.Tiles};
    draw.Vertices = {first.Vertices, cursor.Vertices - first.Vertices};
    draw.Corners = {first.Corners, cursor.Corners - first.Corners};
    draw.Triangles = {first.Triangles, cursor.Triangles - first.Triangles};
    draw.Meshlets = {first.Meshlets, size.Meshlets};
}
