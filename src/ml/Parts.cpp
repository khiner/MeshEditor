#include "ml/Compiled.h"
#include "ml/Geometry.h"
#include "ml/Models.h"

#include "SortUnique.h"
#include "mesh/EdgeKey.h"
#include "mesh/TriangulatedFaces.h"

#include <functional>
#include <random>

// Mesh placement, plane sampling and the face joining rule follow the code of PartField's authors, in MeshEditorML's models/partfield.
namespace ml {
namespace {
constexpr uint32_t PartPoints{100'000}, PartPlaneSide{128}, PartFeatures{448};
// Half the side of the model's cube
constexpr float Reach{.9f};
// The axes of each plane's columns and rows
constexpr uint32_t Axes[3][2]{{0u, 1u}, {1u, 2u}, {0u, 2u}};

// Bilinear, with the cube's faces at the centers of the plane's outer texels, as in the authors' code.
void AddFeature(std::span<const float> planes, vec3 place, float weight, float *feature) {
    for (uint32_t plane = 0u; plane < 3u; ++plane) {
        uint32_t low[2];
        float past[2];
        for (uint32_t axis = 0u; axis < 2u; ++axis) {
            const float at = std::clamp((place[Axes[plane][axis]] + 1.f) * .5f * float(PartPlaneSide - 1u), 0.f, float(PartPlaneSide - 1u));
            low[axis] = std::min(uint32_t(at), PartPlaneSide - 2u), past[axis] = at - float(low[axis]);
        }
        const float *texels = planes.data() + size_t(plane) * PartPlaneSide * PartPlaneSide * PartFeatures;
        for (uint32_t corner = 0u; corner < 4u; ++corner) {
            const uint32_t column = low[0] + (corner & 1u), row = low[1] + (corner >> 1u);
            const float share = weight * (corner & 1u ? past[0] : 1.f - past[0]) * (corner >> 1u ? past[1] : 1.f - past[1]);
            const float *texel = texels + (size_t(row) * PartPlaneSide + column) * PartFeatures;
            for (uint32_t value = 0u; value < PartFeatures; ++value) feature[value] += share * texel[value];
        }
    }
}
// PartPoints points in the model's cube, centered at the origin, to a plane for each two axes: PartPlaneSide rows of PartPlaneSide texels of PartFeatures floats
std::vector<float> PartPlanes(std::span<const float> points) {
    return Run([&] -> std::vector<float> {
        const auto &function = FunctionOf("mesh2parts.mlx");
        // The argument selects the function's trace: a feature per point, or the planes from the features averaged over each plane's texels.
        const auto read = function({View(points, {int(PartPoints), 3})})[0];
        const size_t width = size_t(read.shape(-1)), texels = size_t(PartPlaneSide) * PartPlaneSide;
        const auto features = Floats(read, PartPoints * width);
        const float *feature = features.data<float>();
        // The average follows `laid` in MeshEditorML's models/partfield/native.py.
        std::vector<uint32_t> cells(points.size());
        for (size_t i = 0u; i < cells.size(); ++i) cells[i] = uint32_t(std::floor(std::clamp(points[i] / 2.f / float(1. + 10e-6) + .5f, 0.f, float(1. - 10e-6)) * float(PartPlaneSide)));
        std::vector<float> laid(3u * texels * width, 0.f);
        // A run adds the points of its own texels in point order, so the sums are the same for any number of runs.
        ParallelRanges(3u * texels, 3u * Runs, [&](size_t first, size_t last) {
            const size_t plane = first / texels;
            std::vector<uint32_t> counts(last - first, 0u);
            for (size_t point = 0u; point < PartPoints; ++point) {
                const size_t texel = plane * texels + cells[point * 3u + Axes[plane][0]] + size_t(PartPlaneSide) * cells[point * 3u + Axes[plane][1]];
                if (texel < first || texel >= last) continue;
                ++counts[texel - first];
                for (size_t value = 0u; value < width; ++value) laid[texel * width + value] += feature[point * width + value];
            }
            for (size_t texel = first; texel < last; ++texel) {
                for (size_t value = 0u; value < width; ++value) laid[texel * width + value] /= float(std::max(counts[texel - first], 1u));
            }
        });
        std::vector<float> planes(3u * texels * PartFeatures);
        Copied(function({View<float>(laid, {3 * int(PartPlaneSide), int(PartPlaneSide), int(width)})})[0], planes);
        return planes;
    },
               2u * CacheBytes);
}
} // namespace

std::optional<std::vector<uint32_t>> MeshParts(const FacedMesh &mesh) {
    const auto &[positions, sizes, corners, _] = mesh;
    const size_t faces = sizes.size();
    if (!Installed("mesh2parts")) return {};
    // A face's triangles are consecutive.
    const auto triangles = TriangulatedVertices(positions, sizes, corners);
    const size_t triangle_count = triangles.size() / 3u;
    if (triangle_count == 0u) return {};
    std::vector<size_t> first_triangle(faces + 1u, 0u);
    for (size_t face = 0u; face < faces; ++face) first_triangle[face + 1u] = first_triangle[face] + std::max(sizes[face], 2u) - 2u;

    const auto placed = Fitted(Points(positions), 2.f * Reach);
    if (placed.empty()) return {};
    const auto corner = [&](size_t triangle, uint32_t which) { return placed[triangles[3u * triangle + which]]; };

    auto area_before = AreasBefore(placed, triangles);
    const double area = area_before[triangle_count];
    if (!(area > 0.) || !std::isfinite(area)) return {};
    std::vector<vec3> points(PartPoints);
    // Use the engine's raw output, which the standard specifies, so a mesh has the same points on every machine.
    std::mt19937 random{uint32_t(triangle_count)};
    const auto next = [&] { return float(random() >> 8u) * (1.f / 16777216.f); };
    for (uint32_t point = 0u; point < PartPoints; ++point) {
        // One point per equal share of the area.
        const double reached = (double(point) + double(next())) / double(PartPoints) * area;
        const size_t triangle = std::min(size_t(std::ranges::upper_bound(area_before, reached) - area_before.begin()), triangle_count) - 1u;
        const float along = std::sqrt(next()), across = next();
        points[point] = (1.f - along) * corner(triangle, 0u) + along * (1.f - across) * corner(triangle, 1u) + along * across * corner(triangle, 2u);
    }
    auto planes = PartPlanes(Floats(points));
    if (planes.empty()) return {};
    points = {};

    // Sample each triangle at the centroids of up to 64 subtriangles with sides of about a texel.
    std::vector<float> features(faces * PartFeatures, 0.f);
    ParallelEach(faces, [&](size_t face) {
        float *feature = features.data() + face * PartFeatures;
        const double face_area = area_before[first_triangle[face + 1u]] - area_before[first_triangle[face]];
        for (size_t triangle = first_triangle[face]; triangle < first_triangle[face + 1u]; ++triangle) {
            const vec3 p = corner(triangle, 0u), q = corner(triangle, 1u), r = corner(triangle, 2u);
            const float longest = std::max({Distance(p, q), Distance(q, r), Distance(r, p)});
            const auto rows = uint32_t(std::clamp(std::ceil(longest * .5f * float(PartPlaneSide - 1u)), 1.f, 8.f));
            const float weight = face_area > 0. ? float((area_before[triangle + 1u] - area_before[triangle]) / face_area) / float(rows * rows) : 1.f;
            const auto read = [&](uint32_t i, uint32_t j, float past) {
                const float b = (float(i) + past) / float(rows), c = (float(j) + past) / float(rows);
                AddFeature(planes, (1.f - b - c) * p + b * q + c * r, weight, feature);
            };
            for (uint32_t i = 0u; i < rows; ++i) {
                for (uint32_t j = 0u; i + j < rows; ++j) {
                    read(i, j, 1.f / 3.f);
                    if (i + j + 1u < rows) read(i, j, 2.f / 3.f);
                }
            }
        }
        const double squares = std::inner_product(feature, feature + PartFeatures, feature, 0., std::plus{}, [](double a, double b) { return a * b; });
        const float scale = squares > 0. ? float(1. / std::sqrt(squares)) : 0.f;
        for (uint32_t value = 0u; value < PartFeatures; ++value) feature[value] *= scale;
    });
    area_before = {};
    planes = {};

    // A group is a face or two joined groups.
    const size_t groups = 2u * faces - 1u;
    std::vector<std::vector<uint32_t>> beside(groups);
    Sets surfaces{faces};
    const auto link = [&](uint32_t a, uint32_t b) { beside[a].push_back(b), beside[b].push_back(a), surfaces.Join(a, b); };
    {
        std::vector<std::pair<uint64_t, uint32_t>> edges;
        edges.reserve(corners.size());
        for (size_t face = 0u, first = 0u; face < faces; first += sizes[face++]) {
            for (uint32_t edge = 0u; edge < sizes[face]; ++edge) {
                const uint32_t a = corners[first + edge], b = corners[first + (edge + 1u) % sizes[face]];
                if (a != b) edges.emplace_back(EdgeKey(a, b), uint32_t(face));
            }
        }
        std::ranges::sort(edges);
        // Chain the faces of an edge, which connects all of them.
        for (size_t at = 1u; at < edges.size(); ++at) {
            const auto &[before, face] = edges[at - 1u];
            if (before == edges[at].first && face != edges[at].second) link(face, edges[at].second);
        }
    }
    // Link each connected surface's first face to the next surface's first face, in face order, as the authors do.
    // Linking nearby surfaces instead scored far lower on the authors' evaluation set.
    for (uint32_t face = 1u, before = 0u; face < faces; ++face) {
        if (surfaces.Of(face) != surfaces.Of(0u)) link(std::exchange(before, face), face);
    }

    // Ward linkage over linked groups, as the authors use it.
    // A group's feature sum is stored in the row of one of its faces.
    std::vector<uint32_t> row(groups), size(groups, 1u);
    std::iota(row.begin(), row.begin() + ptrdiff_t(faces), 0u);
    struct Offer {
        float Cost;
        uint32_t A, B;
        auto operator<=>(const Offer &) const = default;
    };
    const auto sum_of = [&](uint32_t group) { return features.data() + size_t(row[group]) * PartFeatures; };
    // A heap, least first
    std::vector<Offer> offers;
    Sets joined{groups};
    const auto gone = [&](const Offer &offer) { return joined.Parent[offer.A] != offer.A || joined.Parent[offer.B] != offer.B; };
    const auto offered = [&](uint32_t a, uint32_t b) {
        const float *x = sum_of(a), *y = sum_of(b);
        const float over_a = 1.f / float(size[a]), over_b = 1.f / float(size[b]);
        float squares = 0.f;
        for (uint32_t value = 0u; value < PartFeatures; ++value) {
            // Summing in any order lets the loop compile to vector code.
#pragma clang fp reassociate(on)
            const float apart = x[value] * over_a - y[value] * over_b;
            squares += apart * apart;
        }
        return Offer{squares * float(double(size[a]) * size[b] / (double(size[a]) + size[b])), a, b};
    };
    for (uint32_t face = 0u; face < faces; ++face) {
        SortUnique(beside[face]);
        for (const uint32_t other : beside[face]) {
            if (face < other) offers.push_back(offered(face, other));
        }
    }
    std::vector<uint32_t> seen(groups, ~0u), joins;
    joins.reserve(2u * (faces - 1u));
    for (uint32_t made = uint32_t(faces), drop = made; made < groups; ++made) {
        if (made == drop) {
            // Dropping the offers of joined groups, each time an eighth of the remaining joins are made, costs less than popping each.
            // The first pass orders the heap.
            std::erase_if(offers, gone);
            std::ranges::make_heap(offers, std::greater{});
            drop = made + uint32_t(groups - made) / 8u + 1u;
        }
        Offer least;
        do {
            if (offers.empty()) return {};
            std::ranges::pop_heap(offers, std::greater{});
            least = offers.back(), offers.pop_back();
        } while (gone(least));
        const uint32_t a = least.A, b = least.B;
        joins.insert(joins.end(), {a, b});
        std::transform(sum_of(a), sum_of(a) + PartFeatures, sum_of(b), sum_of(a), std::plus{});
        row[made] = row[a], size[made] = size[a] + size[b];
        joined.Parent[a] = joined.Parent[b] = made;
        seen[made] = made;
        for (const uint32_t from : {a, b}) {
            for (const uint32_t other : beside[from]) {
                const uint32_t group = joined.Of(other);
                if (seen[group] == made) continue;
                seen[group] = made;
                beside[made].push_back(group);
                offers.push_back(offered(group, made));
                std::ranges::push_heap(offers, std::greater{});
            }
            beside[from] = {};
        }
    }
    return joins;
}
} // namespace ml
