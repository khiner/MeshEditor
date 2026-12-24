#include "ml/Compiled.h"
#include "ml/Geometry.h"
#include "ml/Models.h"

#include "File.h"
#include "mesh/EdgeKey.h"
#include "mesh/TriangulatedFaces.h"
#include "npy.h"
#include "numeric/Accelerate.h"

#include <bit>
#include <format>
#include <limits>
#include <random>
#include <unordered_map>
#include <unordered_set>

#include <spawn.h>
#include <sys/wait.h>

extern char **environ;

namespace ml {
namespace {
namespace fs = std::filesystem;
using Vec = numeric::dvec3;

// QuadQueries is the query points per decoder call.
constexpr uint32_t QuadPoints{4096}, QuadLatent{32}, QuadQueries{25000}, QuadFieldCount{8};
// As in the model's own program
constexpr size_t Samples{50000};
constexpr int Neighbors{32}, Smoothings{10};
// FineEdge is a fraction of the mesh's diagonal.
constexpr double FineEdge{.002};
constexpr size_t MostTriangles{1'200'000};

// The sampled points centered on their mean, scaled into a unit sphere and rotated to their principal axes, least variance first.
struct Frame {
    Vec Center;
    double Scale;
    Vec Axes[3]; // Frame axes in mesh coordinates
    Vec Turned(Vec v) const { return {Dot(v, Axes[0]), Dot(v, Axes[1]), Dot(v, Axes[2])}; }
    Vec ToFrame(Vec p) const { return Turned((p - Center) / Scale); }
    // For directions: no translation
    Vec ToMesh(Vec v) const { return Scale * (Axes[0] * v[0] + Axes[1] * v[1] + Axes[2] * v[2]); }
};

// Sign each eigenvector of the covariance so its largest component is positive, as the library the model was trained with does.
Frame FrameOf(std::span<const Vec> points) {
    Frame frame{.Axes = {{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}};
    for (const auto &p : points) frame.Center += p / double(points.size());
    double farthest = 0.;
    for (const auto &p : points) farthest = std::max(farthest, Length(p - frame.Center));
    frame.Scale = std::max(farthest * .999, 1e-12);
    // The solve replaces the covariance with its eigenvectors, smallest eigenvalue first.
    std::array<Vec, 3> spread{};
    double values[3];
    for (const auto &p : points) {
        const auto d = p - frame.Center;
        for (uint32_t j = 0u; j < 3u; ++j) spread[j] += d[j] * d;
    }
    if (!numeric::SelfAdjointEigenSolve(&spread[0].x, values, 3u)) return frame;
    for (uint32_t j = 0u; j < 3u; ++j) frame.Axes[j] = (spread[j][LongestAxis(Abs(spread[j]))] < 0. ? -1. : 1.) * spread[j];
    return frame;
}

// Farthest point sampling, starting at the first point.
// A balanced k-d tree stores each node's box and its point farthest from the chosen ones.
// A chosen point changes only the nodes whose box is nearer to it than that distance.
std::vector<uint32_t> Farthest(std::span<const Vec> points, size_t count) {
    const size_t leaves = std::bit_ceil(std::max<size_t>(points.size() / 16u, 1u));
    constexpr double Infinity{std::numeric_limits<double>::infinity()};
    struct Node {
        Vec Low{Infinity}, High{-Infinity};
        double Far{Infinity};
        uint32_t At{0u};
        // Of equally far points, the one with the lowest index
        void Take(double far, uint32_t at) {
            if (far > Far || (far == Far && at < At)) Far = far, At = at;
        }
    };
    std::vector<Node> nodes(2u * leaves);
    // Node n's children are 2n and 2n + 1, and the nodes of a depth split the points evenly.
    const auto first = [&](size_t node) { return points.size() * (node - std::bit_floor(node)) / std::bit_floor(node); };
    const auto last = [&](size_t node) { return points.size() * (node + 1u - std::bit_floor(node)) / std::bit_floor(node); };
    std::vector<uint32_t> order(points.size());
    std::iota(order.begin(), order.end(), 0u);
    for (size_t node = 1u; node < nodes.size(); ++node) {
        const auto held = std::span{order}.subspan(first(node), last(node) - first(node));
        auto &box = nodes[node];
        for (const auto at : held) box.Low = Min(box.Low, points[at]), box.High = Max(box.High, points[at]);
        if (node >= leaves) continue;
        const auto axis = LongestAxis(box.High - box.Low);
        std::ranges::nth_element(held, held.begin() + ptrdiff_t(last(2u * node) - first(node)), {}, [&](uint32_t at) { return points[at][axis]; });
    }
    std::vector<Vec> placed(points.size());
    for (size_t i = 0u; i < points.size(); ++i) placed[i] = points[order[i]];
    std::vector<double> nearest(points.size(), Infinity);
    const auto choose = [&](this const auto &self, size_t node, const Vec &chosen) -> void {
        auto &here = nodes[node];
        if (Distance2(chosen, Clamp(chosen, here.Low, here.High)) >= here.Far) return;
        here.Far = -1.;
        if (node < leaves) {
            for (const auto child : {2u * node, 2u * node + 1u}) self(child, chosen), here.Take(nodes[child].Far, nodes[child].At);
            return;
        }
        for (size_t i = first(node); i < last(node); ++i) {
            nearest[i] = std::min(nearest[i], Distance2(placed[i], chosen));
            here.Take(nearest[i], order[i]);
        }
    };
    std::vector<uint32_t> chosen{0u};
    while (chosen.size() < std::min(count, points.size())) {
        choose(1u, points[chosen.back()]);
        chosen.push_back(nodes[1].At);
    }
    for (uint32_t i = 0u; chosen.size() < count; ++i) chosen.push_back(chosen[i]);
    return chosen;
}

// Of shape (1, QuadPoints, QuadLatent), for the first QuadPoints points, smoothed as the model's own program does
mx::array StartingNoise(std::span<const vec3> points, std::span<const vec3> normals, uint32_t seed) {
    constexpr int Count{QuadPoints}, Latent{QuadLatent};
    std::mt19937_64 random{seed};
    std::normal_distribution<float> normal;
    std::vector<float> drawn(size_t(Count) * Latent);
    for (auto &value : drawn) value = normal(random);
    const auto rows = mx::concatenate({View(Floats(points.first(Count)), {Count, 1, 3}), .1f * View(Floats(normals.first(Count)), {Count, 1, 3})}, 2);
    const auto apart = mx::sum(mx::square(rows - mx::transpose(rows, {1, 0, 2})), 2);
    // Weigh each point's nearest neighbors, itself included, by a Gaussian whose sigma is twice the distance to the nearest other.
    const auto sorted = mx::sort(apart, 1);
    const auto near = [&](int nth) { return mx::slice(sorted, {0, nth}, {Count, nth + 1}); };
    auto weights = mx::where(apart <= near(Neighbors - 1), mx::exp(-apart / (2.f * mx::maximum(4.f * near(1), mx::array{1e-12f}))), mx::array{0.f});
    weights = weights / mx::sum(weights, 1, true);
    auto noise = View<float>(drawn, {Count, Latent});
    // Alternate shrinking and inflating passes to keep the noise's spread. The GPU's product is accurate to only half precision.
    for (int pass = 0; pass < Smoothings; ++pass) {
        const float weight = pass % 2 == 0 ? .4507499669f : -.4720265626f;
        noise = weight * mx::matmul(weights, noise, mx::Device::cpu) + (1.f - weight) * noise;
    }
    return Evaluated(mx::expand_dims(noise, 0));
}

void Refine(std::vector<Vec> &positions, std::vector<uint32_t> &triangles, double edge) {
    while (triangles.size() / 3u * 4u <= MostTriangles) {
        std::vector<double> lengths;
        lengths.reserve(triangles.size());
        for (size_t t = 0u; t < triangles.size(); t += 3u) {
            for (size_t c = 0u; c < 3u; ++c) lengths.push_back(Distance(positions[triangles[t + c]], positions[triangles[t + (c + 1u) % 3u]]));
        }
        std::ranges::nth_element(lengths, lengths.begin() + ptrdiff_t(lengths.size() / 2u));
        if (lengths[lengths.size() / 2u] <= 2.2 * edge) break;
        std::unordered_map<uint64_t, uint32_t> middles;
        const auto middle = [&](uint32_t a, uint32_t b) {
            const auto [found, added] = middles.try_emplace(EdgeKey(a, b), uint32_t(positions.size()));
            if (added) positions.push_back((positions[a] + positions[b]) * .5);
            return found->second;
        };
        std::vector<uint32_t> finer;
        finer.reserve(triangles.size() * 4u);
        for (size_t t = 0u; t < triangles.size(); t += 3u) {
            const uint32_t a = triangles[t], b = triangles[t + 1u], c = triangles[t + 2u], ab = middle(a, b), bc = middle(b, c), ca = middle(c, a);
            finer.insert(finer.end(), {a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca});
        }
        triangles = std::move(finer);
    }
}

// The extraction program drops a triangle that repeats an earlier one's directed edge, so the fields must be those of the triangles it keeps.
void DropRepeatedEdges(std::vector<uint32_t> &triangles) {
    std::unordered_set<uint64_t> edges;
    edges.reserve(triangles.size());
    size_t kept = 0u;
    for (size_t t = 0u; t < triangles.size(); t += 3u) {
        const uint32_t corners[]{triangles[t], triangles[t + 1u], triangles[t + 2u]};
        const auto edge = [&](size_t c) { return uint64_t(corners[c]) << 32u | corners[(c + 1u) % 3u]; };
        if (edges.contains(edge(0u)) || edges.contains(edge(1u)) || edges.contains(edge(2u))) continue;
        for (size_t c = 0u; c < 3u; ++c) edges.insert(edge(c));
        std::ranges::copy(corners, triangles.begin() + ptrdiff_t(kept));
        kept += 3u;
    }
    triangles.resize(kept);
}

// `arguments` starts with the program's name.
bool Ran(const fs::path &program, std::vector<std::string> arguments) {
    std::vector<char *> pointers;
    for (auto &argument : arguments) pointers.push_back(argument.data());
    pointers.push_back(nullptr);
    pid_t process{};
    if (posix_spawn(&process, program.c_str(), nullptr, nullptr, pointers.data(), environ) != 0) return false;
    int status{-1};
    while (waitpid(process, &status, 0) < 0 && errno == EINTR) {}
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}
// Return QuadFieldCount floats per query point: the chart distance, its companion, and two offsets of three floats.
// `points` and `normals` hold a farthest point sample of four times QuadPoints points, whose first QuadPoints are one as well.
std::vector<float> QuadFields(std::span<const vec3> points, std::span<const vec3> normals, uint32_t seed, std::span<const vec3> queries) {
    // The model's own program takes about 200 adaptive steps, for a layout no better by its measures.
    // The end time and step count of each stretch. The steps are shortest at the start, where the velocity changes fastest and an error grows about tenfold by the end.
    static constexpr std::pair<float, int> Stretches[]{{.2f, 14}, {.65f, 8}, {1.f, 10}};
    // The autoencoders' attention scores take 512 MB a layer, which the cache keeps from one layer to the next.
    return Run([&] -> std::vector<float> {
        auto latent = StartingNoise(points, normals, seed);
        const auto &function = FunctionOf("mesh2quads.mlx");
        // The arguments select the function's trace: surface conditioning, flow velocity, latent decoding, or fields at points.
        const auto rows = [](std::span<const vec3> values) { return View(Floats(values), {1, int(values.size()), 3}); };
        const auto added = Evaluated(function({rows(points.first(QuadPoints)), rows(normals.first(QuadPoints)), rows(points), rows(normals)})[0]);
        // Second-order Adams-Bashforth: a step uses the velocity of the step before it as well.
        std::optional<mx::array> before;
        float from = 0.f, last = 0.f;
        for (const auto &[until, steps] : Stretches) {
            const float step = (until - from) / float(steps);
            for (int i = 0; i < steps; ++i) {
                const auto velocity = function({latent, mx::full({1}, from + step * float(i), mx::float32), added})[0];
                const float back = before ? step / last / 2.f : 0.f;
                latent = latent + (before ? velocity * mx::array{1.f + back} - *before * mx::array{back} : velocity) * mx::array{step};
                mx::eval(latent, velocity);
                before = velocity, last = step;
            }
            from = until;
        }
        const auto read = Evaluated(function({latent})[0]);
        std::vector<float> fields;
        fields.reserve(queries.size() * QuadFieldCount);
        for (size_t first = 0u; first < queries.size(); first += QuadQueries) {
            const auto part = queries.subspan(first, std::min<size_t>(QuadQueries, queries.size() - first));
            std::vector<vec3> asked(part.begin(), part.end());
            asked.resize(QuadQueries);
            const auto found = Floats(function({read, rows(asked)})[0], size_t(QuadQueries) * QuadFieldCount);
            fields.insert(fields.end(), found.data<float>(), found.data<float>() + part.size() * QuadFieldCount);
        }
        return fields;
    },
               3u * CacheBytes);
}
} // namespace

bool WriteMeshQuads(const FacedMesh &mesh, uint32_t seed, const fs::path &file) {
    const File::TemporaryDirectory scratch{fs::absolute(file).parent_path()};
    if (scratch.Path.empty() || !Installed("mesh2quads")) return false;
    auto faces = TriangulatedVertices(mesh.Positions, mesh.Sizes, mesh.Corners);
    if (faces.empty()) return false;
    const auto places = Points(mesh.Positions);
    std::vector<Vec> vertices(places.begin(), places.end());

    const auto area_before = AreasBefore(places, faces);
    const double total = area_before.back();
    if (!(total > 0.)) return false;
    std::mt19937_64 random{0u};
    std::uniform_real_distribution<double> uniform;
    std::vector<Vec> sampled(Samples), sampled_normals(Samples);
    for (size_t s = 0u; s < Samples; ++s) {
        const auto t = size_t(std::lower_bound(area_before.begin() + 1, area_before.end(), uniform(random) * total) - area_before.begin()) - 1u;
        const double root = std::sqrt(uniform(random)), along = uniform(random), a = 1. - root, b = root * (1. - along), c = root * along;
        const auto &p = vertices[faces[t * 3u]], &q = vertices[faces[t * 3u + 1u]], &r = vertices[faces[t * 3u + 2u]];
        const auto normal = Cross(q - p, r - p);
        sampled[s] = a * p + b * q + c * r;
        sampled_normals[s] = Length(normal) > 0. ? Normalize(normal) : Vec{0., 0., 1.};
    }
    const auto frame = FrameOf(sampled);
    std::vector<vec3> points, normals;
    for (const auto index : Farthest(sampled, QuadPoints * 4u)) points.emplace_back(frame.ToFrame(sampled[index])), normals.emplace_back(frame.Turned(sampled_normals[index]));

    const auto [low, high] = Bounds(places);
    SplitFans(vertices, faces);
    Refine(vertices, faces, FineEdge * Distance(Vec{low}, Vec{high}));
    DropRepeatedEdges(faces);
    const size_t count = faces.size() / 3u;
    std::vector<vec3> queries;
    for (size_t t = 0u; t < faces.size(); t += 3u) queries.emplace_back(frame.ToFrame((vertices[faces[t]] + vertices[faces[t + 1u]] + vertices[faces[t + 2u]]) / 3.));
    auto fields = QuadFields(points, normals, seed, queries);
    if (fields.empty()) return false;

    const auto surface = scratch.Path / "surface.ply", features = scratch.Path / "fields", quads = scratch.Path / "quads.ply";
    // Each face is its corner count and its corners.
    std::vector<std::array<uint32_t, 4>> rows;
    for (size_t t = 0u; t < faces.size(); t += 3u) rows.push_back({3u, faces[t], faces[t + 1u], faces[t + 2u]});
    const auto header = std::format("ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty double x\nproperty double y\nproperty double z\nelement face {}\nproperty list uint int vertex_indices\nend_header\n", vertices.size(), count);
    std::error_code failed;
    if (!WriteRuns(surface, std::array{std::as_bytes(std::span{header}), std::as_bytes(std::span{vertices}), std::as_bytes(std::span{rows})}) || !fs::create_directory(features, failed)) return false;

    // The extraction program reads the fields as a folder of npy files, with the offsets in the mesh's axes and the frame as a matrix.
    for (size_t at = 0u; at < fields.size(); at += QuadFieldCount) {
        for (const size_t offset : {at + 2u, at + 5u}) std::ranges::copy(Floats(std::array{vec3{frame.ToMesh({fields[offset], fields[offset + 1u], fields[offset + 2u]})}}), &fields[offset]);
    }
    std::vector<float> matrix;
    for (int i = 0; i < 3; ++i) matrix.append_range(std::array{float(frame.Axes[0][i] * frame.Scale), float(frame.Axes[1][i] * frame.Scale), float(frame.Axes[2][i] * frame.Scale), float(frame.Center[i])});
    const auto write = [&](const char *name, std::span<const float> rows, uint32_t stride, uint32_t first, uint32_t width) {
        std::vector<float> values;
        for (size_t at = first; at < rows.size(); at += stride) values.append_range(rows.subspan(at, width));
        const auto header = npy::encode_header(std::array{uint32_t(rows.size() / stride), width});
        return WriteRuns(features / name, std::array{std::as_bytes(std::span{header}), std::as_bytes(std::span{values})});
    };
    const auto write_field = [&](const char *name, uint32_t first, uint32_t width) { return write(name, fields, QuadFieldCount, first, width); };
    if (!write_field("cdf.npy", 0u, 1u) || !write_field("dcdf.npy", 1u, 1u) || !write_field("offset.npy", 2u, 3u) || !write_field("offsetc.npy", 5u, 3u) || !write("invT.npy", matrix, 4u, 0u, 4u)) return false;
    // Arguments as in the model's own program, without its division's, which the export replaces. A separate process, so a crash leaves the app running.
    // It skips the file unless it has quads within its reach of the mesh.
    return Ran(ModelsFolder() / "mesh2quads.extraction", {"QuadExtraction", "-i", surface.string(), "-f", features.string(), "-o", quads.string(), "--ringsize=8", "--verbose=false", "-a", "150", "--div=0", "-t", "0.1"}) && (fs::rename(quads, file, failed), !failed);
}
} // namespace ml
