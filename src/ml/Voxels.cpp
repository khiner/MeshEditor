#include "ml/Geometry.h"
#include "ml/Models.h"

#include "FlatKeyMap.h"
#include "mesh/EdgeKey.h"

#include <atomic>
#include <bit>
#include <limits>
#include <ranges>

namespace ml {
namespace {
// z, y and x
using Voxel = std::array<int32_t, 3>;
std::span<const Voxel> Voxels(std::span<const int32_t> coords) { return {reinterpret_cast<const Voxel *>(coords.data()), coords.size() / 3u}; }
// Bit 0 of `corner` steps along z, bit 1 along y, and bit 2 along x.
Voxel Corner(const Voxel &at, uint32_t corner) { return {at[0] + int32_t(corner & 1u), at[1] + int32_t(corner >> 1u & 1u), at[2] + int32_t(corner >> 2u)}; }
size_t CellOf(const Voxel &at, size_t side) { return (size_t(at[0]) * side + size_t(at[1])) * side + size_t(at[2]); }
Voxel VoxelAt(auto at) { return {int32_t(std::floor(at[0])), int32_t(std::floor(at[1])), int32_t(std::floor(at[2]))}; }
Voxel Child(const Voxel &at, uint32_t child) { return Corner({at[0] * 2, at[1] * 2, at[2] * 2}, child); }
// Runs of consecutive elements with the same value of a member
auto RunsBy(auto &&values, auto member) {
    return values | std::views::chunk_by([=](const auto &a, const auto &b) { return a.*member == b.*member; });
}
struct VoxelRows : FlatKeyMap {
    explicit VoxelRows(std::span<const Voxel> voxels) : Count(uint32_t(voxels.size())) {
        Reset(3u, 0u);
        auto table = Entered(std::bit_ceil(std::max(size_t{Count} * 2u, size_t{64u})), Count, [&](uint32_t row) { return std::bit_cast<std::array<uint32_t, 3>>(voxels[row]); }, [](auto...) {});
        const auto *words = reinterpret_cast<const uint32_t *>(voxels.data());
        Assign({words, words + voxels.size() * 3u}, std::move(table));
    }
    // Count for a missing voxel
    uint32_t Row(const Voxel &voxel) {
        const auto *row = Find(reinterpret_cast<const uint32_t *>(voxel.data()));
        return row ? *row : Count;
    }
    void Add(const Voxel &voxel) { Insert(reinterpret_cast<const uint32_t *>(voxel.data()), Count++); }
    uint32_t Count;
};
} // namespace

std::vector<int32_t> VoxelNeighbors(std::span<const int32_t> coords) {
    const auto voxels = Voxels(coords);
    VoxelRows rows{voxels};
    std::vector<int32_t> table(voxels.size() * 27u);
    ParallelEach(voxels.size(), [&](size_t row) {
        const auto [z, y, x] = voxels[row];
        for (int32_t k = 0; k < 27; ++k) table[row * 27u + size_t(k)] = int32_t(rows.Row({z + k / 9 - 1, y + k / 3 % 3 - 1, x + k % 3 - 1}));
    });
    return table;
}

void KeptChildren(std::span<const int32_t> coords, std::span<const float> logits, std::vector<int32_t> &rows, std::vector<int32_t> &children) {
    for (uint32_t child = 0u; child < logits.size(); ++child) {
        if (logits[child] > 0.f) rows.push_back(int32_t(child)), children.append_range(Child(Voxels(coords)[child / 8u], child % 8u));
    }
}

namespace {
constexpr uint32_t None{UINT32_MAX};
// Quads in a part of the surface, and lattice points in a pocket
constexpr uint32_t MinPart{32}, MaxPocket{4096};

// The voxels around a crossed grid edge, in cyclic order
using Quad = std::array<uint32_t, 4>;

vec3 Unit(vec3 a) { return Length(a) > 0.f ? Normalize(a) : vec3{0.f, 0.f, 1.f}; }

// Bitmap of the cells that contain a surface voxel, Side cells per axis over the unit cube at the origin
struct Occupancy {
    static constexpr int32_t Side{256};
    explicit Occupancy(std::span<const Voxel> voxels) : Bits(size_t(Side) * Side * Side) {
        constexpr int32_t Across{int32_t(ObjectGrid) / Side};
        for (const auto [z, y, x] : voxels) Bits[CellOf({z / Across, y / Across, x / Across}, Side)] = true;
    }
    // Rays that escape along `out` less those along -out: five on each side, one straight and four tilted, from two cells past `at`
    int32_t Openness(vec3 at, vec3 out) const {
        const auto first = Unit(Cross(out, std::abs(out[0]) < .9f ? vec3{1.f, 0.f, 0.f} : vec3{0.f, 1.f, 0.f})), second = Cross(out, first), past = out * 2.f;
        at = (at + .5f) * float(Side);
        int32_t open = 0;
        for (const vec3 tilt : {vec3{}, first, -first, second, -second}) open += Escapes(at + past, Normalize(out + tilt)) - Escapes(at - past, Normalize(tilt - out));
        return open;
    }

private:
    // In cells
    bool Escapes(vec3 at, vec3 along) const {
        for (int32_t step = 0; step < 4 * Side; ++step) {
            const auto cell = VoxelAt(at);
            if (std::ranges::min(cell) < 0 || std::ranges::max(cell) >= Side) return true;
            if (Bits[CellOf(cell, Side)]) return false;
            at += along * .5f;
        }
        return true;
    }
    std::vector<bool> Bits;
};

vec3 Center(const Quad &quad, std::span<const vec3> vertices) { return (vertices[quad[0]] + vertices[quad[1]] + vertices[quad[2]] + vertices[quad[3]]) * .25f; }
vec3 Normal(const Quad &quad, std::span<const vec3> vertices) { return Cross(vertices[quad[2]] - vertices[quad[0]], vertices[quad[3]] - vertices[quad[1]]); }

// Until KeepClear, a quad's index is its edge's axis times the voxel count, plus the least of its voxels.
struct QuadGrid {
    const std::vector<uint8_t> &Dropped;
    VoxelRows &Rows;
    // The quad along `axis` whose least voxel is `least`, or None
    uint32_t At(const Voxel &least, uint32_t axis) const {
        const auto row = Rows.Row(least), at = axis * Rows.Count + row;
        return row == Rows.Count || Dropped[at] ? None : at;
    }
};

void KeepClear(std::vector<Quad> &quads, std::span<const uint8_t> flags) {
    std::erase_if(quads, [&](const Quad &quad) { return flags[size_t(&quad - quads.data())] != 0u; });
}

// Drop the quads that double the surface: the smaller side of each pocket, a region of at most MaxPocket lattice points that quads enclose with the surface running past it on either side.
// An undivided region is a thin part of the object or a hollow in it, and keeps its quads.
void DropDoubling(std::span<const Quad> quads, std::vector<uint8_t> &dropped, std::span<const Voxel> voxels, const QuadGrid &grid) {
    // A bit per lattice point in coordinate order, set at the voxels' corners. Each axis has a point past the last corner, so a step from a corner stays on its line.
    // A corner's number is the count of corners before it. Other points have None.
    constexpr size_t Across{ObjectGrid + 2u}, Steps[]{Across * Across, Across, 1u};
    std::vector<uint64_t> corners(Across * Across * Across / 64u + 1u);
    ParallelEach(voxels.size() * 8u, [&](size_t at) {
        const auto bit = CellOf(Corner(voxels[at / 8u], at % 8u), Across);
        std::atomic_ref{corners[bit / 64u]}.fetch_or(uint64_t{1} << bit % 64u, std::memory_order_relaxed);
    });
    std::vector<uint32_t> before(corners.size() + 1u);
    for (size_t word = 0u; word < corners.size(); ++word) before[word + 1u] = before[word] + uint32_t(std::popcount(corners[word]));
    const auto point_at = [&](size_t bit) {
        const uint64_t word = corners[bit / 64u], mask = uint64_t{1} << bit % 64u;
        return word & mask ? before[bit / 64u] + uint32_t(std::popcount(word & (mask - 1u))) : None;
    };
    // The edge from a point along an axis joins its ends, unless a quad crosses it. A quad's edge ends at its voxel's far corner.
    std::vector<std::array<uint32_t, 2>> ends(quads.size());
    std::vector<uint32_t> joined(size_t(before.back()) * 3u);
    ParallelEach(corners.size(), [&](size_t word) {
        for (auto left = corners[word]; left != 0u; left &= left - 1u) {
            const size_t bit = word * 64u + size_t(std::countr_zero(left)), edge = size_t(point_at(bit)) * 3u;
            for (uint32_t axis = 0u; axis < 3u; ++axis) joined[edge + axis] = point_at(bit + Steps[axis]);
        }
    });
    ParallelEach(quads.size(), [&](size_t quad) {
        if (dropped[quad]) return;
        const size_t axis = quad / voxels.size(), far = CellOf(Corner(voxels[quad % voxels.size()], 7u), Across);
        ends[quad] = {point_at(far - Steps[axis]), point_at(far)};
        joined[size_t(ends[quad][0]) * 3u + axis] = None;
    });
    Sets regions{before.back()};
    const auto join = [&](uint32_t a, uint32_t b) {
        a = regions.Of(a), b = regions.Of(b);
        if (regions.Size[a] < regions.Size[b]) std::swap(a, b);
        regions.Join(a, b);
    };
    for (size_t edge = 0u; edge < joined.size(); ++edge) {
        if (joined[edge] != None) join(uint32_t(edge / 3u), joined[edge]);
    }
    for (uint32_t quad = 0u; quad < quads.size(); ++quad) {
        if (dropped[quad]) continue;
        const auto a = regions.Of(ends[quad][0]), b = regions.Of(ends[quad][1]);
        if (a == b || regions.Size[a] + regions.Size[b] > MaxPocket) continue;
        dropped[quad] = 1u;
        join(a, b);
    }
    struct Wall {
        uint32_t Size, Pocket, Quad;
        // The quads at each of its four edges, itself included: at most four, then None
        std::array<std::array<uint32_t, 4>, 4> Shared{};
        auto operator<=>(const Wall &) const = default;
    };
    std::vector<Wall> walls;
    for (uint32_t quad = 0u; quad < quads.size(); ++quad) {
        if (dropped[quad]) continue;
        const auto a = regions.Of(ends[quad][0]), b = regions.Of(ends[quad][1]);
        if (a == b) continue;
        for (const auto pocket : {a, b}) {
            if (regions.Size[pocket] <= MaxPocket) walls.push_back({regions.Size[pocket], pocket, quad});
        }
    }
    ParallelSort(std::span{walls});
    ParallelEach(walls.size(), [&](size_t wall) {
        const auto &quad = quads[walls[wall].Quad];
        for (uint32_t corner = 0u; corner < 4u; ++corner) {
            const auto a = voxels[quad[corner]], b = voxels[quad[(corner + 1u) % 4u]];
            const uint32_t along = a[0] != b[0] ? 0u : a[1] != b[1] ? 1u :
                                                                      2u;
            for (uint32_t side = 0u; side < 4u; ++side) {
                const uint32_t across = (along + 1u + side / 2u) % 3u;
                auto least = std::min(a, b);
                least[across] -= int32_t(side % 2u);
                walls[wall].Shared[corner][side] = grid.At(least, 3u - along - across);
            }
        }
    });
    std::vector<uint32_t> place(quads.size(), None);
    for (const std::span pocket : RunsBy(walls, &Wall::Pocket)) {
        const auto held = pocket | std::views::filter([&](const Wall &wall) { return !dropped[wall.Quad]; }) | std::ranges::to<std::vector>();
        if (held.empty()) continue;
        for (uint32_t wall = 0u; wall < held.size(); ++wall) place[held[wall].Quad] = wall;
        // Two walls are on one side when only the pocket's walls share their common edge.
        Sets sides{held.size()};
        for (uint32_t wall = 0u; wall < held.size(); ++wall) {
            for (const auto &shared : held[wall].Shared) {
                auto others = shared | std::views::filter([&](uint32_t other) { return other != None && !dropped[other]; });
                if (std::ranges::any_of(others, [&](uint32_t other) { return place[other] == None; })) continue;
                for (const auto other : others) sides.Join(wall, place[other]);
            }
        }
        const auto fewest = uint32_t(std::ranges::min_element(sides.Size, {}, [](uint32_t size) { return size - 1u; }) - sides.Size.begin());
        for (uint32_t wall = 0u; wall < held.size(); ++wall) {
            place[held[wall].Quad] = None;
            dropped[held[wall].Quad] = sides.Size[fewest] < held.size() && sides.Of(wall) == fewest;
        }
    }
}

// The model marks a surface that is nearly flat along the grid at two heights. Merge such layers, one voxel apart, into the one that sees out of the object from more quads. Return the voxel that stands for each.
std::vector<uint32_t> OneLayer(std::span<const Quad> quads, std::span<const Voxel> voxels, const QuadGrid &grid, std::span<const vec3> vertices, const Occupancy &occupied, std::span<const float> colors) {
    constexpr float MostApart{.1f};
    const auto color = [&](uint32_t voxel) { return Points(colors.subspan(size_t(voxel) * SurfaceValues, 3u))[0]; };
    struct Layer {
        uint32_t Other{None}; // The quad one step along the axis, if the two merge
        int32_t Openness; // Positive if the other quad sees out of the object more, negative if this one does
    };
    std::vector<Layer> layers(quads.size());
    ParallelEach(quads.size(), [&](size_t at) {
        if (grid.Dropped[at]) return;
        const auto axis = uint32_t(at / voxels.size());
        const auto &least = voxels[at % voxels.size()];
        const auto after = [&](Voxel from, uint32_t along) {
            ++from[along];
            return grid.At(from, along);
        };
        const auto other = after(least, axis);
        if (other == None) return;
        for (const uint32_t across : {(axis + 1u) % 3u, (axis + 2u) % 3u}) {
            // Opposite walls of a tube one voxel wide stay separate, so a thin rod keeps its surface.
            auto before = least;
            --before[across];
            if (after(before, across) != None && after(least, across) != None) return;
        }
        for (uint32_t corner = 0u; corner < 4u; ++corner) {
            // Layers of different colors are two surfaces, such as a sleeve over an arm, and stay separate.
            const auto apart = Abs(color(quads[at][corner]) - color(quads[other][corner]));
            if (std::max({apart.x, apart.y, apart.z}) > MostApart) return;
        }
        vec3 out{};
        out[axis] = 1.f;
        layers[at] = {other, occupied.Openness(Center(quads[at], vertices), out)};
    });
    Sets same{voxels.size()};
    std::vector<uint32_t> outer(voxels.size(), 0u);
    // Merge axis of each set, at its root
    constexpr uint8_t NoAxis{3};
    std::vector<uint8_t> lies(voxels.size(), NoAxis);
    for (size_t at = 0u; at < quads.size(); ++at) {
        const auto [other, openness] = layers[at];
        if (other == None) continue;
        const auto axis = uint8_t(at / voxels.size());
        const auto &quad = quads[at], &others = quads[other];
        // Merge a set's voxels along a single axis, or a surface that runs across the grid would close up along two.
        const auto along = [&](uint32_t voxel) { return lies[same.Of(voxel)] == NoAxis || lies[same.Of(voxel)] == axis; };
        if (!std::ranges::all_of(quad, along) || !std::ranges::all_of(others, along)) continue;
        for (uint32_t corner = 0u; corner < 4u; ++corner) {
            if (openness != 0) ++outer[openness < 0 ? quad[corner] : others[corner]];
            same.Join(others[corner], quad[corner]);
            lies[same.Of(quad[corner])] = axis;
        }
    }
    std::vector<uint32_t> stands(voxels.size());
    std::iota(stands.begin(), stands.end(), 0u);
    for (uint32_t voxel = 0u; voxel < voxels.size(); ++voxel) {
        if (auto &best = stands[same.Parent[voxel] = same.Of(voxel)]; outer[voxel] > outer[best]) best = voxel;
    }
    for (auto &set : same.Parent) set = stands[set];
    return std::move(same.Parent);
}

// A quad's side. Lesser and Greater are the quad's corners at the edge's lesser and greater vertices, each as four times the quad plus the corner.
struct Side {
    uint64_t Edge;
    uint32_t Lesser, Greater;
    uint32_t Quad() const { return Lesser / 4u; }
    // Whether the quad runs from the edge's lesser vertex to its greater
    bool Forward() const { return Greater % 4u == (Lesser + 1u) % 4u; }
    bool operator<(const Side &other) const { return Edge != other.Edge ? Edge < other.Edge : Lesser < other.Lesser; }
};
uint32_t NextCorner(uint32_t at) { return at / 4u * 4u + (at + 1u) % 4u; }
// In edge order. A triangle's repeated corner has no side.
std::vector<Side> SidesOf(std::span<const Quad> quads) {
    std::vector<Side> sides;
    sides.reserve(quads.size() * 4u);
    for (uint32_t at = 0u; at < quads.size() * 4u; ++at) {
        const uint32_t next = NextCorner(at), from = quads[at / 4u][at % 4u], to = quads[at / 4u][next % 4u];
        if (from != to) sides.push_back({EdgeKey(from, to), from < to ? at : next, from < to ? next : at});
    }
    ParallelSort(std::span{sides});
    return sides;
}

// Quads start with either winding. Turn each patch to the side from which more of its quads see out of the object.
// The model marks some edges the surface does not cross, each making a few quads that hang from the surface by edges of three quads.
// Drop a small patch when that leaves no edge with a single quad, smaller patches first, so the larger of two that cover one gap stays.
void OrientPatches(std::vector<Quad> &quads, std::span<const vec3> vertices, const Occupancy &occupied) {
    const auto count = uint32_t(quads.size());
    // Elements 2n and 2n + 1 are a quad and its flip. A patch and its flip are two sets, whose roots are also a quad and its flip.
    Sets windings{size_t(count) * 2u};
    const auto patch_of = [&](uint32_t quad) { return windings.Of(2u * quad) / 2u; };
    const auto turned = [&](uint32_t quad) { return windings.Of(2u * quad) % 2u; };
    // Quads that agree run opposite ways along the edge they share.
    const auto join = [&](const Side &a, const Side &b) {
        if (patch_of(a.Quad()) == patch_of(b.Quad())) return;
        const uint32_t disagree = a.Forward() == b.Forward();
        windings.Join(2u * a.Quad(), 2u * b.Quad() + disagree), windings.Join(2u * a.Quad() + 1u, 2u * b.Quad() + 1u - disagree);
    };
    const auto sides = SidesOf(quads);
    auto edges = RunsBy(sides, &Side::Edge);
    // Quads with a side at an edge that other than two quads share. A patch of only these is a strip one or two quads wide.
    std::vector<uint8_t> rim(count, 0u);
    for (const auto around : edges) {
        if (around.size() == 2u) join(around[0], around[1]);
        else
            for (const auto &side : around) rim[side.Quad()] = 1u;
    }
    std::vector<uint32_t> rims(count, 0u);
    for (uint32_t quad = 0u; quad < count; ++quad) rims[patch_of(quad)] += rim[quad];
    struct Hang {
        uint32_t Size, Patch, Edge;
        auto operator<=>(const Hang &) const = default;
    };
    std::vector<Hang> hangs;
    std::vector<uint32_t> left;
    for (const auto around : edges) {
        if (around.size() == 2u) continue;
        for (const auto &side : around) {
            const auto patch = patch_of(side.Quad()), size = windings.Size[2u * patch];
            if (size < MinPart || rims[patch] == size) hangs.push_back({size, patch, uint32_t(left.size())});
        }
        left.push_back(uint32_t(around.size()));
    }
    ParallelSort(std::span{hangs});
    std::vector<uint8_t> spare(count, 0u), dropped(count);
    for (const auto patch : RunsBy(hangs, &Hang::Patch)) {
        const bool whole = std::ranges::all_of(RunsBy(patch, &Hang::Edge), [&](const auto edge) { return left[edge.front().Edge] - edge.size() != 1u; });
        for (const auto &hang : patch) left[hang.Edge] -= uint32_t(whole);
        spare[patch.front().Patch] = whole;
    }
    for (uint32_t quad = 0u; quad < count; ++quad) dropped[quad] = spare[patch_of(quad)];
    for (const auto around : edges) {
        if (around.size() <= 2u) continue;
        auto kept = around | std::views::filter([&](const Side &side) { return !dropped[side.Quad()]; });
        if (std::ranges::distance(kept) == 2) join(*kept.begin(), *std::ranges::next(kept.begin()));
    }
    std::vector<int32_t> seen(count), votes(count, 0);
    ParallelEach(count, [&](size_t quad) { seen[quad] = occupied.Openness(Center(quads[quad], vertices), Unit(Normal(quads[quad], vertices))); });
    for (uint32_t quad = 0u; quad < count; ++quad) votes[patch_of(quad)] += turned(quad) ? -seen[quad] : seen[quad];
    for (uint32_t quad = 0u; quad < count; ++quad) {
        // Swapping the second and fourth corners flips the quad and keeps its diagonals.
        if (turned(quad) != uint32_t(votes[patch_of(quad)] < 0)) std::swap(quads[quad][1], quads[quad][3]);
    }
    KeepClear(quads, dropped);
}

// Split vertices so no edge has more than two quads, and return each new vertex's voxel.
// Around an edge of more than two quads, join neighbors that face away from the space between them, which is inside the object.
std::vector<uint32_t> SplitSheets(std::vector<Quad> &quads, std::span<const vec3> vertices) {
    const auto corners = uint32_t(quads.size() * 4u);
    Sets vertex_of{corners};
    for (uint32_t at = 0u; at < corners; ++at) {
        // A triangle's repeated corner is one vertex.
        if (quads[at / 4u][at % 4u] == quads[at / 4u][(at + 1u) % 4u]) vertex_of.Join(at, NextCorner(at));
    }
    const auto sides = SidesOf(quads);
    // A side's direction around its edge, and whether its quad faces the direction of increasing angle
    struct Turn {
        Side At;
        float Angle;
        bool Faces;
    };
    const auto join = [&](const Side &a, const Side &b) { vertex_of.Join(a.Lesser, b.Lesser), vertex_of.Join(a.Greater, b.Greater); };
    for (const std::span around : RunsBy(sides, &Side::Edge)) {
        if (around.size() == 2u) join(around[0], around[1]);
        if (around.size() <= 2u) continue;
        const auto lesser = vertices[uint32_t(around[0].Edge >> 32u)], greater = vertices[uint32_t(around[0].Edge)];
        const auto axis = Unit(greater - lesser);
        const auto across = [&](const Side &side) {
            const auto way = Center(quads[side.Quad()], vertices) - (lesser + greater) * .5f;
            return way - axis * Dot(way, axis);
        };
        const auto first_way = Unit(across(around[0])), second_way = Cross(axis, first_way);
        std::vector<Turn> turns;
        for (const auto &side : around) {
            const auto way = across(side);
            turns.push_back({side, std::atan2(Dot(way, second_way), Dot(way, first_way)), Dot(Normal(quads[side.Quad()], vertices), Cross(axis, way)) > 0.f});
        }
        std::ranges::sort(turns, {}, &Turn::Angle);
        for (size_t at = 0u; at < turns.size(); ++at) {
            const auto &next = turns[(at + 1u) % turns.size()];
            if (!turns[at].Faces && next.Faces) join(turns[at].At, next.At);
        }
    }
    auto parts = vertex_of;
    for (uint32_t at = 0u; at < corners; ++at) parts.Join(at / 4u * 4u, at);
    std::vector<uint32_t> voxels, made(corners, None);
    std::vector<uint8_t> small(quads.size());
    for (uint32_t at = 0u; at < corners; ++at) {
        if (at % 4u == 0u) small[at / 4u] = parts.Size[parts.Of(at)] < 4u * MinPart;
        if (small[at / 4u]) continue;
        auto &voxel = quads[at / 4u][at % 4u];
        auto &vertex = made[vertex_of.Of(at)];
        if (vertex == None) vertex = uint32_t(voxels.size()), voxels.push_back(voxel);
        voxel = vertex;
    }
    KeepClear(quads, small);
    return voxels;
}
} // namespace

ColoredMesh DualGridMesh(std::span<const float> features, std::span<const int32_t> coords, std::span<const float> colors) {
    const auto voxels = Voxels(coords);
    const auto count = uint32_t(voxels.size());
    std::vector<float> weights(count);
    std::vector<vec3> vertices(count);
    ParallelEach(count, [&](size_t row) {
        const auto *feature = features.data() + row * 7u;
        for (uint32_t axis = 0u; axis < 3u; ++axis) vertices[row][axis] = (float(voxels[row][axis]) + 2.f / (1.f + std::exp(-feature[axis])) - .5f) / float(ObjectGrid) - .5f;
        weights[row] = feature[6] > 20.f ? feature[6] : std::log1p(std::exp(feature[6]));
    });
    VoxelRows rows{voxels};
    std::vector<Quad> quads(size_t(count) * 3u);
    std::vector<uint8_t> dropped(quads.size());
    ParallelEach(quads.size(), [&](size_t at) {
        const auto axis = uint32_t(at / count), row = uint32_t(at % count), first = 1u << (axis + 1u) % 3u, second = 1u << (axis + 2u) % 3u;
        dropped[at] = features[size_t(row) * 7u + 3u + axis] <= 0.f;
        if (dropped[at]) return;
        const auto row_at = [&](uint32_t corner) { return rows.Row(Corner(voxels[row], corner)); };
        quads[at] = {row, row_at(second), row_at(first | second), row_at(first)};
        dropped[at] = std::ranges::contains(quads[at], count);
    });
    const QuadGrid grid{dropped, rows};
    DropDoubling(quads, dropped, voxels, grid);
    const Occupancy occupied{voxels};
    const auto same = OneLayer(quads, voxels, grid, vertices, occupied, colors);
    KeepClear(quads, dropped);
    // Drop collapsed and repeated quads. A quad of three voxels stays as a triangle with one corner repeated.
    std::vector<std::pair<Quad, uint32_t>> ordered(quads.size());
    ParallelEach(quads.size(), [&](size_t at) {
        auto &quad = quads[at];
        for (auto &voxel : quad) voxel = same[voxel];
        const auto beside = (quad[0] == quad[1]) + (quad[1] == quad[2]) + (quad[2] == quad[3]) + (quad[3] == quad[0]);
        dropped[at] = beside > 1 || quad[0] == quad[2] || quad[1] == quad[3];
        ordered[at] = {quad, uint32_t(at)};
        std::ranges::sort(ordered[at].first);
    });
    ParallelSort(std::span{ordered});
    for (size_t at = 1u; at < ordered.size(); ++at) dropped[ordered[at].second] |= ordered[at].first == ordered[at - 1u].first;
    KeepClear(quads, dropped);
    OrientPatches(quads, vertices, occupied);
    const auto split = SplitSheets(quads, vertices);
    ColoredMesh mesh;
    mesh.Positions.resize(split.size() * 3u), mesh.Indices.reserve(quads.size() * 6u);
    ParallelEach(split.size(), [&](size_t vertex) {
        // The model's third axis is up, +Y here, and its second points away from the viewer.
        const auto &at = vertices[split[vertex]];
        std::ranges::copy(std::array{at[0], at[2], -at[1]}, &mesh.Positions[vertex * 3u]);
    });
    for (const auto &quad : quads) {
        const auto weight = [&](uint32_t corner) { return weights[split[quad[corner]]]; };
        const auto order = weight(0u) * weight(2u) > weight(1u) * weight(3u) ? std::array{0u, 1u, 2u, 0u, 2u, 3u} : std::array{0u, 1u, 3u, 3u, 1u, 2u};
        for (uint32_t first = 0u; first < 6u; first += 3u) {
            const uint32_t a = quad[order[first]], b = quad[order[first + 1u]], c = quad[order[first + 2u]];
            if (a != b && b != c && c != a) mesh.Indices.insert(mesh.Indices.end(), {a, b, c});
        }
    }
    return mesh;
}

std::vector<int32_t> RowsWithin(std::span<const int32_t> rows, std::span<const int32_t> table, uint32_t width, uint32_t rings) {
    const auto count = int32_t(table.size() / width);
    std::vector<uint8_t> reached(size_t(count), 0u);
    for (const auto row : rows) reached[row] = 1u;
    std::vector<int32_t> within{rows.begin(), rows.end()};
    for (size_t ring = 0u, first = 0u; ring < rings; ++ring) {
        for (const size_t last = within.size(); first < last; ++first) {
            for (const auto beside : table.subspan(size_t(within[first]) * width, width)) {
                if (beside < count && !std::exchange(reached[beside], uint8_t{1u})) within.push_back(beside);
            }
        }
    }
    const auto added = within.begin() + ptrdiff_t(rows.size());
    std::sort(added, within.end());
    std::inplace_merge(within.begin(), added, within.end());
    return within;
}
std::vector<int32_t> TableAmong(std::span<const int32_t> rows, std::span<const int32_t> among, std::span<const int32_t> table, uint32_t width, size_t count) {
    std::vector<int32_t> place(count + 1u, int32_t(among.size()));
    for (size_t at = 0u; at < among.size(); ++at) place[among[at]] = int32_t(at);
    std::vector<int32_t> placed(rows.size() * width);
    ParallelEach(placed.size(), [&](size_t at) { placed[at] = place[table[size_t(rows[at / width]) * width + at % width]]; });
    return placed;
}

namespace {
using Point = numeric::dvec3;
Point PointAt(const Voxel &at) { return {double(at[0]), double(at[1]), double(at[2])}; }
struct Plane {
    Point Normal;
    double Offset;
};
// The summed squared distance from x to the added planes and points is x · Curve x + 2 Slope · x, up to a constant.
struct VoxelFit {
    std::array<Point, 3> Curve{};
    Point Slope{}, Sum{};
    uint32_t Crossings{};
    // 1 for each axis along which a triangle crosses the edge the voxel owns
    vec3 Crossed{};
    void Add(const Plane &plane, double weight = 1.) {
        for (uint32_t axis = 0u; axis < 3u; ++axis) Curve[axis] += weight * plane.Normal[axis] * plane.Normal;
        Slope += weight * plane.Offset * plane.Normal;
    }
    void Add(const Point &point, double weight) {
        for (uint32_t axis = 0u; axis < 3u; ++axis) Curve[axis][axis] += weight;
        Slope -= weight * point;
    }
    // The least point of the box, inside it or else the best on its faces, edges and corners
    Point Least(const Point &low, const Point &high) const {
        Point best = low;
        double least = std::numeric_limits<double>::infinity();
        // Base-three digits: each axis is free, or fixed to the box's low or high side.
        for (uint32_t face = 0u; face < 27u && (face != 1u || std::isinf(least)); ++face) {
            const std::array fixed{face % 3u, face / 3u % 3u, face / 9u};
            auto rows = Curve;
            auto right = -Slope;
            for (uint32_t axis = 0u; axis < 3u; ++axis) {
                if (fixed[axis]) rows[axis] = Point{}, rows[axis][axis] = 1., right[axis] = (fixed[axis] == 1u ? low : high)[axis];
            }
            const auto a = Cross(rows[1], rows[2]), b = Cross(rows[2], rows[0]), c = Cross(rows[0], rows[1]);
            const auto at = (right[0] * a + right[1] * b + right[2] * c) / Dot(rows[0], a);
            bool inside = true;
            for (uint32_t axis = 0u; axis < 3u; ++axis) inside &= fixed[axis] || (at[axis] >= low[axis] && at[axis] <= high[axis]);
            const double error = Dot(at, Point{Dot(Curve[0], at), Dot(Curve[1], at), Dot(Curve[2], at)} + 2. * Slope);
            if (inside && error < least) least = error, best = at;
        }
        return best;
    }
};
} // namespace

void MeshVoxels(std::span<const float> positions, std::span<const uint32_t> triangles, std::vector<int32_t> &coords, std::vector<float> &features) {
    const size_t count = triangles.size() / 3u;
    constexpr double Grid{ObjectGrid};
    // The model's axes, in voxels from the grid's corner
    const auto point = [&](uint32_t vertex) {
        const auto &p = Points(positions)[vertex];
        return Point{(double(p.x) + .5) * Grid, (-double(p.z) + .5) * Grid, (double(p.y) + .5) * Grid};
    };
    struct Triangle {
        std::array<Point, 3> Corners;
        Plane Surface;
        // Bounds in voxels, empty for a triangle without area
        Voxel Low{}, High{-1, -1, -1};
    };
    std::vector<Triangle> placed(count);
    std::vector<uint64_t> edges(count * 3u);
    ParallelEach(count, [&](size_t t) {
        for (uint32_t e = 0u; e < 3u; ++e) edges[3u * t + e] = EdgeKey(triangles[3u * t + e], triangles[3u * t + (e + 1u) % 3u]);
        auto &[p, plane, low, high] = placed[t];
        p = {point(triangles[3u * t]), point(triangles[3u * t + 1u]), point(triangles[3u * t + 2u])};
        const auto normal = Cross(p[1] - p[0], p[2] - p[1]);
        const double length = Length(normal);
        if (!(length > 0.) || !std::isfinite(length)) return;
        plane = {normal / length, -Dot(normal / length, p[0])};
        low = VoxelAt(Max(Min(Min(p[0], p[1]), p[2]), 0.)), high = VoxelAt(Min(Max(Max(p[0], p[1]), p[2]), Grid - 1.));
    });
    // An open edge is used by a single triangle.
    ParallelSort(std::span{edges});
    std::vector<uint64_t> open;
    for (const auto same : edges | std::views::chunk_by(std::equal_to{})) {
        if (same.size() == 1u) open.push_back(same.front());
    }

    // Each thread fills the voxels of one slab along the mesh's longest axis, from the triangles in order, so a voxel's sums are the same for any thread count.
    constexpr int32_t Thick{int32_t(ObjectGrid / Runs)};
    const auto [least, most] = Bounds(Points(positions));
    const auto size = most - least;
    const auto split = LongestAxis(std::array{size.x, size.z, size.y});
    struct Slab {
        std::vector<int32_t> Coords;
        std::vector<float> Features;
    };
    std::array<Slab, Runs> slabs;
    ParallelFor(Runs, [&](uint32_t slab) {
        const int32_t first_cell = int32_t(slab) * Thick, last_cell = first_cell + Thick - 1;
        const auto cut = [&](int32_t cell, uint32_t axis, int32_t last) { return axis == split ? std::clamp(cell, first_cell, last) : cell; };
        auto &[slab_coords, slab_features] = slabs[slab];
        VoxelRows rows{{}};
        std::vector<VoxelFit> fits;
        std::vector<const Triangle *> near;
        for (const auto &triangle : placed) {
            if (triangle.Low[split] <= std::min(triangle.High[split], last_cell) && triangle.High[split] >= first_cell) near.push_back(&triangle);
        }

        // A triangle crosses the grid edges at integer coordinates that project inside it along the edge's axis.
        for (const auto *triangle : near) {
            const auto &[p, plane, low, high] = *triangle;
            for (uint32_t along = 0u; along < 3u; ++along) {
                const uint32_t u = (along + 1u) % 3u, v = (along + 2u) % 3u;
                const auto side = p[1] - p[0], other = p[2] - p[0];
                const double area = side[u] * other[v] - side[v] * other[u];
                if (std::abs(area) < 1e-12) continue;
                // The edge at (i, j) is shared by the voxels one step before it along either axis.
                for (int32_t i = cut(low[u] + 1, u, last_cell + 1); i <= cut(high[u], u, last_cell + 1); ++i) {
                    for (int32_t j = cut(low[v] + 1, v, last_cell + 1); j <= cut(high[v], v, last_cell + 1); ++j) {
                        const double from_u = double(i) - p[0][u], from_v = double(j) - p[0][v];
                        const double b1 = (from_u * other[v] - from_v * other[u]) / area, b2 = (side[u] * from_v - side[v] * from_u) / area;
                        if (b1 < 0. || b2 < 0. || b1 + b2 > 1.) continue;
                        Point crossing;
                        crossing[u] = double(i), crossing[v] = double(j), crossing[along] = p[0][along] + b1 * side[along] + b2 * other[along];
                        const auto deep = int32_t(std::floor(crossing[along]));
                        if (deep < 0 || deep >= int32_t(ObjectGrid)) continue;
                        // The voxel with the edge at its far corner owns it.
                        for (int32_t k = 0; k < 4; ++k) {
                            Voxel cell;
                            cell[u] = i - 1 + (k >> 1), cell[v] = j - 1 + (k & 1), cell[along] = deep;
                            if (cut(cell[split], split, last_cell) != cell[split]) continue;
                            const auto row = rows.Row(cell);
                            if (row == rows.Count) rows.Add(cell), fits.emplace_back(), slab_coords.append_range(cell);
                            auto &fit = fits[row];
                            fit.Add(plane);
                            fit.Sum += crossing;
                            ++fit.Crossings;
                            if (k == 0) fit.Crossed[along] = 1.f;
                        }
                    }
                }
            }
        }

        // Add each triangle's plane again to every voxel it passes through.
        for (const auto *triangle : near) {
            const auto &[p, plane, low, high] = *triangle;
            const auto &normal = plane.Normal;
            const Point sides[3]{p[1] - p[0], p[2] - p[1], p[0] - p[2]};
            // For a voxel on the plane: whether, projected along each axis, no edge of the triangle has it outside
            const auto meets = [&](const Voxel &cell) {
                for (uint32_t along = 0u; along < 3u; ++along) {
                    Point axis{};
                    axis[along] = normal[along] < 0. ? -1. : 1.;
                    for (uint32_t e = 0u; e < 3u; ++e) {
                        const auto inward = Cross(axis, sides[e]);
                        if (Dot(inward, PointAt(cell) - p[e]) + Dot(Max(inward, 0.), Point{1.}) < 0.) return false;
                    }
                }
                return true;
            };
            const uint32_t along = LongestAxis(Abs(normal)), u = (along + 1u) % 3u, v = (along + 2u) % 3u;
            const auto slope = -normal / normal[along];
            Voxel cell;
            for (cell[u] = cut(low[u], u, last_cell); cell[u] <= cut(high[u], u, last_cell); ++cell[u]) {
                for (cell[v] = cut(low[v], v, last_cell); cell[v] <= cut(high[v], v, last_cell); ++cell[v]) {
                    const double depth = -(plane.Offset + normal[u] * cell[u] + normal[v] * cell[v]) / normal[along];
                    const double least = depth + std::min(slope[u], 0.) + std::min(slope[v], 0.), most = depth + std::max(slope[u], 0.) + std::max(slope[v], 0.);
                    const int32_t last = std::min(int32_t(std::floor(most)), cut(high[along], along, last_cell));
                    for (cell[along] = std::max(int32_t(std::ceil(least)) - 1, cut(low[along], along, last_cell)); cell[along] <= last; ++cell[along]) {
                        if (!meets(cell)) continue;
                        if (const auto row = rows.Row(cell); row != rows.Count) fits[row].Add(plane);
                    }
                }
            }
        }

        // An open edge pulls the vertices of the voxels it passes through toward its line.
        constexpr double OpenEdgeWeight{.2};
        for (const auto edge : open) {
            const Point start = point(uint32_t(edge >> 32u)), end = point(uint32_t(edge));
            const double length = Distance(start, end);
            if (std::min(start[split], end[split]) >= double(last_cell + 1) || std::max(start[split], end[split]) < double(first_cell) || !(length > 1e-6 * Grid)) continue;
            const auto along = (end - start) / length;
            auto cell = VoxelAt(start);
            Point next;
            for (uint32_t axis = 0u; axis < 3u; ++axis) next[axis] = (along[axis] < 0. ? start[axis] - cell[axis] : cell[axis] + 1 - start[axis]) / std::abs(along[axis]);
            for (;;) {
                if (const auto row = rows.Row(cell); row != rows.Count) {
                    // The squared distance to a line is that to a point on it less that to the plane across it there.
                    fits[row].Add(start, OpenEdgeWeight), fits[row].Add(Plane{along, -Dot(along, start)}, -OpenEdgeWeight);
                }
                const uint32_t axis = LongestAxis(-next);
                if (next[axis] > length) break;
                cell[axis] += along[axis] < 0. ? -1 : 1, next[axis] += 1. / std::abs(along[axis]);
            }
        }

        // The mean of the crossings constrains a vertex that the planes leave free.
        constexpr double MeanWeight{1e-2};
        for (size_t row = 0u; row < fits.size(); ++row) {
            auto &fit = fits[row];
            fit.Add(fit.Sum / double(fit.Crossings), MeanWeight * double(fit.Crossings));
            const auto low = PointAt(Voxels(slab_coords)[row]);
            slab_features.append_range(Floats(std::array{vec3{Clamp(fit.Least(low, low + 1.) - low, 0., 1.)}, fit.Crossed}));
        }
    });
    for (const auto &slab : slabs) coords.append_range(slab.Coords), features.append_range(slab.Features);
}

void VoxelParents(std::span<const int32_t> coords, std::vector<int32_t> &above, std::vector<int32_t> &rows) {
    const auto voxels = Voxels(coords);
    auto parents = voxels | std::views::transform([](const Voxel &at) { return Voxel{at[0] >> 1, at[1] >> 1, at[2] >> 1}; }) | std::ranges::to<std::vector>();
    ParallelSort(std::span{parents});
    parents.erase(std::ranges::unique(parents).begin(), parents.end());
    VoxelRows parent_rows{parents};
    rows.resize(voxels.size());
    ParallelEach(rows.size(), [&](size_t row) {
        const auto [z, y, x] = voxels[row];
        // As in Corner
        rows[row] = int32_t(parent_rows.Row({z >> 1, y >> 1, x >> 1}) * 8u) + (z & 1) + (y & 1) * 2 + (x & 1) * 4;
    });
    above.append_range(parents | std::views::join);
}

std::vector<float> VoxelValues(std::span<const float> values, std::span<const int32_t> coords, std::span<const float> positions) {
    VoxelRows rows{Voxels(coords)};
    const auto points = Points(positions);
    std::vector<float> found(points.size() * SurfaceValues, 0.f);
    ParallelEach(points.size(), [&](size_t point) {
        const auto &p = points[point];
        const auto at = vec3{p.x + .5f, -p.z + .5f, p.y + .5f} * float(ObjectGrid) - .5f;
        const auto base = VoxelAt(at);
        const auto past = at - vec3{base[0], base[1], base[2]};
        float total = 0.f;
        auto *out = found.data() + point * SurfaceValues;
        for (uint32_t corner = 0u; corner < 8u; ++corner) {
            const auto row = rows.Row(Corner(base, corner));
            if (row == rows.Count) continue;
            float weight = 1.f;
            for (uint32_t axis = 0u; axis < 3u; ++axis) weight *= corner >> axis & 1u ? past[axis] : 1.f - past[axis];
            for (uint32_t value = 0u; value < SurfaceValues; ++value) out[value] += weight * values[size_t(row) * SurfaceValues + value];
            total += weight;
        }
        for (uint32_t value = 0u; value < SurfaceValues && total > 0.f; ++value) out[value] /= total;
    });
    return found;
}
} // namespace ml
