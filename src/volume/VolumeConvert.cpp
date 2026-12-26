#include "volume/VolumeConvert.h"

#include "Parallel.h"
#include "TransformMath.h"
#include "gpu/VolumeConvert.h"
#include "mesh/Mesh.h"
#include "mesh/MeshStore.h"
#include "mesh/PointGeometry.h"
#include "mesh/ScratchPasses.h"
#include "state/Registry.h"
#include "volume/VolumeStore.h"

#include <numeric>

namespace {
using vdb::Coord;
constexpr uint64_t MaxAxisCells = 1u << 15, MaxListed = 1u << 28, MaxPoints = 1u << 26, MaxLatticePoints = 1u << 30;
constexpr uint32_t CellsPerRun = 1u << 16, ElementsPerRun = 1u << 12, BrickRows = 64;
constexpr uint32_t HalfWords = vdb::BrickVoxels / 2;

Coord operator+(Coord a, Coord b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
vdb::GridHeader HeaderOf(const VoxelizeOptions &o) {
    return {.Name = o.Name, .Half = true, .Class = o.LevelSet ? vdb::GridClass::LevelSet : vdb::GridClass::Fog, .Background = WordsOf(AttributeType::Float, true, vec3{o.LevelSet ? o.Band * o.VoxelSize : 0.f}), .Transform = VoxelTransform(o.VoxelSize)};
}

// Also reports whether a mesh overlaps itself.
using TakeVoxels = std::function<void(std::optional<VoxelGrid>, bool overlaps)>;
struct Voxelization {
    state::Registry &R;
    mtl::ComputeChain &Chain;
    VoxelizePushConstants Pc;
    vdb::Coord FirstBrick;
    VoxelizeOptions Options;
    TakeVoxels Then;
    size_t BrickCount{};
    std::vector<uint8_t> Interior{}; // By cell

    template<typename T> std::span<T> Scratch(uint32_t offset, size_t count) const { return {reinterpret_cast<T *>(Chain.Scratch.GetMutable({offset, uint32_t(count * sizeof(T) / sizeof(uint32_t))}).data()), count}; }
    void Run(MeshPass pass, uint32_t threads, uint32_t width = 256u) const { Chain.Threads(GetMeshPipelines(R)[pass], Pc, threads, width); }
};

// Store the evaluated bricks and the interior.
std::optional<VoxelGrid> StoreVoxels(const Voxelization &v) {
    const auto &options = v.Options;
    const auto bricks = v.Scratch<VoxelizeBrick>(v.Pc.Bricks, v.BrickCount);
    NewBricks stored{
        .Origins = bricks | std::views::transform([&](const VoxelizeBrick &b) { return vdb::Scale(v.FirstBrick + Coord{int32_t(b.Cell.x), int32_t(b.Cell.y), int32_t(b.Cell.z)}, vdb::BrickSide); }) | std::ranges::to<std::vector>(),
        .Values = v.Scratch<const uint32_t>(v.Pc.Values, v.BrickCount * HalfWords),
        .Active = v.Scratch<const vdb::BrickMask>(v.Pc.Active, v.BrickCount),
    };
    AppendTiles(stored.Tiles, {v.FirstBrick, v.Pc.Cells}, v.Interior, !options.LevelSet);
    stored.TileValues.assign(stored.Tiles.size(), WordsOf(AttributeType::Float, true, vec3{options.LevelSet ? -options.Band * options.VoxelSize : options.Density}));
    return StoreBricks(v.R.Resources.get<VolumeStore>(), HeaderOf(options), std::move(stored));
}

// Turn the crossings in each brick's rows into the winding numbers where the rows start, and mark the cells inside the surface.
void SweepRows(Voxelization &v) {
    const auto [nx, ny, nz] = std::array{v.Pc.Cells.x, v.Pc.Cells.y, v.Pc.Cells.z};
    const auto bricks = v.Scratch<const VoxelizeBrick>(v.Pc.Bricks, v.BrickCount);
    const auto windings = v.Scratch<int32_t>(v.Pc.Windings, v.BrickCount * BrickRows);
    // Bricks are in the order of their cells.
    ParallelFor(ny * nz, [&](uint32_t row) {
        const auto row_of = [](const VoxelizeBrick &b, uint32_t y_count) { return b.Cell.y + y_count * b.Cell.z; };
        auto b = std::ranges::lower_bound(bricks, row, {}, [&](const VoxelizeBrick &brick) { return row_of(brick, ny); }) - bricks.begin();
        std::array<int32_t, BrickRows> winding{};
        for (uint32_t x = 0; x < nx; ++x) {
            if (size_t(b) == bricks.size() || row_of(bricks[b], ny) != row) break;
            if (bricks[b].Cell.x != x) {
                v.Interior[size_t{row} * nx + x] = winding[0] != 0;
                continue;
            }
            for (uint32_t k = 0; k < BrickRows; ++k) winding[k] += std::exchange(windings[b * BrickRows + k], winding[k]);
            ++b;
        }
    });
}

void Evaluate(std::shared_ptr<Voxelization> v) {
    v->Pc.Values = TakeScratch(v->Chain, uint64_t{v->BrickCount} * HalfWords).Offset;
    v->Pc.Active = TakeScratch(v->Chain, uint64_t{v->BrickCount} * vdb::ActiveWords).Offset;
    v->Run(MeshPass::VoxelizeValues, uint32_t(v->BrickCount * vdb::BrickVoxels), vdb::BrickVoxels);
    v->Chain.AfterSubmit([v] { v->Then(StoreVoxels(*v), v->Scratch<uint32_t>(v->Pc.Overlaps, 1)[0] != 0u); });
}

// List the elements near each brick in the band.
void ListBricks(std::shared_ptr<Voxelization> v) {
    const auto cells = vdb::CellCount({v->FirstBrick, v->Pc.Cells});
    const auto counts = v->Scratch<uint32_t>(v->Pc.Counts, cells);
    const auto nearest = v->Scratch<const int32_t>(v->Pc.Nearest, cells);
    v->Interior.resize(cells);
    const auto runs = TileCount(cells, CellsPerRun);
    struct Run {
        size_t Bricks{};
        uint64_t Listed{};
    };
    std::vector<Run> first(runs + 1);
    ParallelRuns(cells, CellsPerRun, [&](uint32_t k, size_t from, size_t to) {
        auto &run = first[k + 1];
        for (auto c = from; c < to; ++c) {
            run.Bricks += counts[c] != 0;
            run.Listed += counts[c];
            if (v->Pc.Spheres) v->Interior[c] = float(nearest[c]) / VoxelizeSteps <= -(v->Pc.Inner + BrickReach);
        }
    });
    for (uint32_t k = 0; k < runs; ++k) {
        first[k + 1].Bricks += first[k].Bricks;
        first[k + 1].Listed += first[k].Listed;
    }
    v->BrickCount = first.back().Bricks;
    if (first.back().Listed > MaxListed || v->BrickCount * HalfWords * sizeof(uint32_t) > v->R.Resources.get<const VolumeStore>().Budget) return v->Then({}, false);
    v->Pc.Bricks = TakeScratch(v->Chain, v->BrickCount * sizeof(VoxelizeBrick) / sizeof(uint32_t)).Offset;
    v->Pc.List = TakeScratch(v->Chain, first.back().Listed).Offset;
    const auto bricks = v->Scratch<VoxelizeBrick>(v->Pc.Bricks, v->BrickCount);
    const auto next = v->Scratch<uint32_t>(v->Pc.Counts, cells); // The scratch buffer can have moved
    ParallelRuns(cells, CellsPerRun, [&](uint32_t k, size_t from, size_t to) {
        auto [b, listed] = first[k];
        for (auto c = from; c < to; ++c) {
            const auto count = std::exchange(next[c], uint32_t(listed));
            if (!count) continue;
            const auto cell = vdb::CellAt({{}, v->Pc.Cells}, c);
            bricks[b++] = {.Cell = {uint32_t(cell[0]), uint32_t(cell[1]), uint32_t(cell[2])}, .First = uint32_t(listed), .Count = count};
            listed += count;
        }
    });
    if (!v->BrickCount) return v->Then(StoreVoxels(*v), false);
    v->Run(MeshPass::VoxelizeList, v->Pc.ElementCount);
    if (v->Pc.Spheres) return Evaluate(v);
    v->Pc.Windings = TakeScratch(v->Chain, uint64_t{v->BrickCount} * BrickRows).Offset;
    v->Run(MeshPass::VoxelizeRows, uint32_t(v->BrickCount * BrickRows));
    v->Chain.AfterSubmit([v] {
        SweepRows(*v);
        Evaluate(v);
    });
}

AABB BoundsOf(size_t count, uint32_t per_run, auto &&include) {
    std::vector<AABB> boxes(TileCount(count, per_run));
    ParallelRuns(count, per_run, [&](uint32_t k, size_t from, size_t to) {
        for (auto i = from; i < to; ++i) include(boxes[k], i);
    });
    AABB box;
    for (const auto &b : boxes) Include(box, b);
    return box;
}

// `write` stores elements in voxels, given the function from object space to them and its scale.
void Voxelize(state::Registry &r, mtl::ComputeChain &chain, const AABB &bounds, bool spheres, uint32_t count, VoxelizeOptions options, TakeVoxels then, auto &&write) {
    if (!count) return then({}, false);
    options.VoxelSize = VoxelSizeOf(options.VoxelSize, bounds.Max - bounds.Min);
    const auto offset = options.Offset / options.VoxelSize;
    const auto inner = options.LevelSet ? options.Band + std::abs(offset) : options.Falloff / options.VoxelSize, outer = options.LevelSet ? inner : 0.f;
    // The distance to a mesh has no sign until its rows are swept, and the rows need the bricks at the surface.
    const auto width = std::max(inner, 1.f);
    const auto v = std::make_shared<Voxelization>(Voxelization{r, chain, {.Spheres = spheres, .Inner = spheres ? inner : width, .Outer = spheres ? outer : width, .LevelSet = options.LevelSet, .Band = options.Band, .Offset = offset, .Scale = options.LevelSet ? options.VoxelSize : options.Density, .Falloff = options.LevelSet ? 0.f : inner}, {}, options, std::move(then)});
    Coord first, last;
    for (int a = 0; a < 3; ++a) {
        const auto lo = std::floor((bounds.Min[a] / options.VoxelSize - .5f - outer) / float(vdb::BrickSide)), hi = std::floor((bounds.Max[a] / options.VoxelSize + .5f + outer) / float(vdb::BrickSide));
        if (!(std::abs(lo) < float(1 << 27) && hi - lo < float(MaxAxisCells))) return v->Then({}, false);
        first[a] = int32_t(lo);
        last[a] = int32_t(hi);
    }
    const auto cells = vdb::CellsBetween(first, last, MaxBrickCells);
    if (!cells) return v->Then({}, false);
    const auto cell_count = uint32_t(CellCount(*cells));
    v->FirstBrick = first;
    v->Pc.Cells = cells->Count;
    v->Pc.Scratch = chain.Scratch.Buffer.Slot;
    v->Pc.ElementCount = count;
    const auto elements = TakeScratch(chain, uint64_t{count} * (spheres ? 4u : 9u));
    v->Pc.Elements = elements.Offset;
    v->Pc.Overlaps = TakeScratch(chain, 1).Offset;
    v->Pc.Nearest = TakeScratch(chain, cell_count).Offset;
    v->Pc.Counts = TakeScratch(chain, cell_count).Offset;
    const auto scale = 1. / options.VoxelSize;
    write(chain.Scratch.GetMutable(elements).data(), [&](vec3 p) {
        vec3 out;
        for (int a = 0; a < 3; ++a) out[a] = float(p[a] * scale - .5 - double(v->FirstBrick[a]) * vdb::BrickSide);
        return out; }, float(scale));
    FillScratch(chain, GetMeshPipelines(r), std::array{ScratchFillRun{v->Pc.Nearest, cell_count, uint32_t(INT32_MAX)}, ScratchFillRun{v->Pc.Counts, cell_count, 0u}, ScratchFillRun{v->Pc.Overlaps, 1u, 0u}});
    v->Run(MeshPass::VoxelizeNearest, count);
    v->Run(MeshPass::VoxelizeList, count);
    chain.AfterSubmit([v] { ListBricks(v); });
}
// `corners` returns the positions of a triangle's corners.
void VoxelizeTriangles(state::Registry &r, mtl::ComputeChain &chain, uint32_t count, VoxelizeOptions options, TakeVoxels then, auto &&corners) {
    const auto bounds = BoundsOf(count, ElementsPerRun, [&](AABB &box, size_t i) {
        for (const auto p : corners(i)) Include(box, {p, p});
    });
    Voxelize(r, chain, bounds, false, count, options, std::move(then), [&](uint32_t *words, auto &&to_voxels, float) {
        auto *out = reinterpret_cast<vec3 *>(words);
        ParallelRuns(count, ElementsPerRun, [&](uint32_t, size_t from, size_t to) {
            for (auto i = from; i < to; ++i)
                for (uint32_t c = 0; const auto p : corners(i)) out[3 * i + c++] = to_voxels(p);
        });
    });
}
void VoxelizeMesh(state::Registry &r, mtl::ComputeChain &chain, const Mesh &mesh, VoxelizeOptions options, TakeVoxels then) {
    const auto vertices = mesh.VertexValues();
    const auto triangles = mesh.TriangleVertices();
    const auto view = mesh.DerivedTriangles();
    std::vector<uint32_t> handles;
    if (view.size() != view.Values.size())
        for (auto it = view.begin(); it != view.end(); ++it) handles.push_back(it.Handle());
    VoxelizeTriangles(r, chain, view.size(), options, std::move(then), [&](size_t i) {
        const auto corners = triangles.TriangleAtHandle(handles.empty() ? uint32_t(i) : handles[i]);
        return std::array{vertices[corners[0]].Position, vertices[corners[1]].Position, vertices[corners[2]].Position};
    });
}

// The edges of a cube that belong to each vertex, for every set of corners that are inside.
// A vertex has the edges between a region of inside corners and a region of outside corners.
// Edges of the cube connect the corners of a region, and diagonals of its faces also connect outside corners.
constexpr auto SurfaceCases = [] {
    std::array<uint32_t, 256> cases{};
    for (uint32_t sides = 0; sides < 256; ++sides) {
        const auto inside = [&](uint32_t corner) { return (sides >> corner & 1u) != 0u; };
        std::array<uint32_t, 8> region{0, 1, 2, 3, 4, 5, 6, 7};
        for (uint32_t a = 0; a < 8; ++a)
            for (uint32_t b = 0; b < a; ++b)
                if (inside(a) == inside(b) && std::popcount(a ^ b) <= (inside(a) ? 1 : 2)) {
                    const auto from = region[a], to = region[b];
                    std::ranges::replace(region, from, to);
                }
        std::array<uint32_t, 4> vertices{};
        uint32_t count = 0, bits = 0, whole = SurfaceNoFace;
        for (uint32_t e = 0; e < 12; ++e) {
            const auto axis = e >> 2u, a = (e & 1u) << (axis + 1u) % 3u | (e >> 1u & 1u) << (axis + 2u) % 3u, b = a | 1u << axis;
            if (inside(a) == inside(b)) continue;
            const auto regions = 1u << region[a] | 1u << region[b];
            const auto vertex = uint32_t(std::ranges::find(vertices.begin(), vertices.begin() + count, regions) - vertices.begin());
            if (vertex == count) vertices[count++] = regions;
            bits |= vertex << 2u * e;
        }
        for (uint32_t face = 0; face < 6; ++face) {
            const auto axis = face >> 1u, a = (face & 1u) << axis, b = a | 1u << (axis + 1u) % 3u, c = a | 1u << (axis + 2u) % 3u;
            if (inside(a) != inside(b) && region[a] == region[b | c] && region[b] == region[c]) whole = face;
        }
        cases[sides] = bits | count << SurfaceVertexCountShift | whole << SurfaceFaceShift;
    }
    return cases;
}();

const VolumeStore::Grid &GridOf(state::Registry &r, const VoxelGrid &grid) { return *FindGrid(r.Resources.get<VolumeStore>(), grid.Content); }
template<typename Constants> Constants ConstantsOf(const VolumeStore &store, const mtl::ComputeChain &chain, const VolumeStore::Grid &grid) {
    Constants pc;
    pc.Store = BuffersOf(store);
    pc.Scratch = chain.Scratch.Buffer.Slot;
    pc.Grid = uint32_t(&grid - store.Grids.data());
    pc.Below = IsLevelSet(grid);
    return pc;
}
uint32_t UploadCoords(mtl::ComputeChain &chain, std::span<const Coord> coords) { return chain.Upload(BytesOf(coords)).Offset; }
} // namespace

numeric::Matrix4 VoxelTransform(float voxel_size) { return ToMatrix64({mat3{voxel_size}, vec3{.5f * voxel_size}}); }

void RecordMeshToVolume(state::Registry &r, mtl::ComputeChain &chain, const Mesh &mesh, VoxelizeOptions options, TakeGrid then) {
    VoxelizeMesh(r, chain, mesh, options, [&r, &chain, mesh, options, then = std::move(then)](std::optional<VoxelGrid> grid, bool overlaps) mutable {
        if (!grid || !overlaps) return then(std::move(grid));
        // The surface of an overlapping part is also inside the volume, which makes distances near it too small.
        // Measure them from the surface around all parts, which the signs of the distances give.
        options.VoxelSize = float(GridOf(r, *grid).Transform[0]);
        auto measure = Continue(std::move(then), [&r, &chain, options](const VoxelGrid &distances, TakeGrid then) { RecordMeasure(r, chain, distances, options, std::move(then)); });
        if (options.LevelSet) return measure(std::move(grid), overlaps);
        VoxelizeMesh(r, chain, mesh, {.LevelSet = true, .VoxelSize = options.VoxelSize}, std::move(measure));
    });
}

void RecordSurfaceToVolume(state::Registry &r, mtl::ComputeChain &chain, const MeshData &surface, VoxelizeOptions options, TakeGrid then) {
    if (!surface.FaceCount()) return then(StoreBricks(r.Resources.get<VolumeStore>(), HeaderOf(options), {}));
    VoxelizeTriangles(r, chain, 2 * surface.FaceCount(), options, [then = std::move(then)](std::optional<VoxelGrid> made, bool) { then(std::move(made)); }, [&](size_t i) {
        const auto quad = surface.Face(uint32_t(i / 2));
        const auto &p = surface.Positions;
        return std::array{p[quad[0]], p[quad[1 + i % 2]], p[quad[2 + i % 2]]}; });
}
void RecordMeasure(state::Registry &r, mtl::ComputeChain &chain, const VoxelGrid &grid, VoxelizeOptions options, TakeGrid then) {
    RecordVolumeToMesh(r, chain, grid, 0.f, Continue(std::move(then), [&r, &chain, options](const MeshData &surface, TakeGrid then) { RecordSurfaceToVolume(r, chain, surface, options, std::move(then)); }));
}

void RecordPointsToVolume(state::Registry &r, mtl::ComputeChain &chain, const Mesh &mesh, PointView points, VoxelizeOptions options, TakeGrid then) {
    const auto vertices = mesh.VertexValues();
    const auto handles = HandleList(mesh.vertices());
    const auto radius = points->Radius;
    const auto radius_of = [&](size_t i) { return points.Value(radius, PointFieldSize(radius.Domain, *points) == 1u ? 0u : handles[i], 1.f); };
    const auto count = uint32_t(handles.size());
    const auto bounds = BoundsOf(count, ElementsPerRun, [&](AABB &box, size_t i) {
        const auto p = vertices[handles[i]].Position;
        Include(box, {p - radius_of(i), p + radius_of(i)});
    });
    Voxelize(r, chain, bounds, true, count, options, [then = std::move(then)](std::optional<VoxelGrid> grid, bool) { then(std::move(grid)); }, [&](uint32_t *words, auto &&to_voxels, float scale) {
        auto *out = reinterpret_cast<vec4 *>(words);
        ParallelRuns(count, ElementsPerRun, [&](uint32_t, size_t from, size_t to) {
            for (auto i = from; i < to; ++i) {
                const auto p = to_voxels(vertices[handles[i]].Position);
                out[i] = {p.x, p.y, p.z, radius_of(i) * scale};
            }
        }); });
}

void RecordVolumeToMesh(state::Registry &r, mtl::ComputeChain &chain, const VoxelGrid &source, float threshold, std::function<void(std::optional<MeshData>)> then) {
    const auto &store = r.Resources.get<const VolumeStore>();
    const auto &grid = GridOf(r, source);
    auto pc = ConstantsOf<SurfacePushConstants>(store, chain, grid);
    pc.Threshold = pc.Below ? 0.f : threshold;
    const auto inside = [&](const AttributeValue &value) { return pc.Below ? ReadAs(grid.Type, value).x < pc.Threshold : ReadAs(grid.Type, value).x > pc.Threshold; };
    const auto blocks = inside(grid.Background) ? std::vector<Coord>{} : CrossingBricks(store, grid, TileValues(store, grid) | std::views::transform(inside) | std::ranges::to<std::vector<bool>>());
    if (blocks.empty()) return then(MeshData{});
    if (blocks.size() * vdb::BrickVoxels > UINT32_MAX) return then({});
    pc.BlockCount = uint32_t(blocks.size());
    pc.Blocks = UploadCoords(chain, blocks);
    pc.Cases = chain.Upload(BytesOf(SurfaceCases)).Offset;
    const auto object_from_voxel = numeric::Multiply(source.Transform, grid.Transform);
    pc.ObjectFromVoxel = ToAffine(object_from_voxel);
    pc.Flip = Determinant(pc.ObjectFromVoxel.Linear) < 0.f;
    // Find a brick's block through its node.
    const auto lattice = NodesOf(LatticeRecord(store, grid.Lattice));
    std::vector<uint32_t> nodes(CellCount(lattice), InvalidOffset);
    const auto node_of = [&](Coord voxel) -> uint32_t & { return nodes[CellIndex(lattice, vdb::Shift(voxel, VolumeNodeLog2))]; };
    uint32_t node_count = 0;
    for (const auto &block : blocks)
        if (auto &node = node_of(block); node == InvalidOffset) node = node_count++;
    pc.Children = TakeScratch(chain, uint64_t{node_count} * VolumeNodeBricks).Offset;
    const auto children = chain.Scratch.GetMutable({pc.Children, node_count * VolumeNodeBricks});
    for (uint32_t b = 0; b < blocks.size(); ++b) children[node_of(blocks[b]) * VolumeNodeBricks + vdb::BrickInNode(vdb::Shift(blocks[b], VolumeBrickLog2))] = b;
    pc.Nodes = chain.Upload(BytesOf(nodes)).Offset;
    const auto threads = pc.BlockCount * vdb::BrickVoxels;
    pc.Cubes = TakeScratch(chain, threads).Offset;
    const auto counts = TakeScratch(chain, 2ull * (pc.BlockCount + 1));
    pc.VertexCounts = counts.Offset;
    pc.QuadCounts = counts.Offset + pc.BlockCount + 1;
    chain.Scratch.GetMutable(counts)[pc.BlockCount] = chain.Scratch.GetMutable(counts).back() = 0u;
    chain.Threads(GetMeshPipelines(r)[MeshPass::SurfaceCubes], pc, threads, vdb::BrickVoxels);
    ScanScratch(chain, GetMeshPipelines(r), std::array{Range{pc.VertexCounts, pc.BlockCount + 1}, Range{pc.QuadCounts, pc.BlockCount + 1}});
    chain.AfterSubmit([&r, &chain, pc, threads, then = std::move(then)] mutable {
        const auto vertices = chain.Scratch.Get({pc.QuadCounts - 1, 1})[0], quads = chain.Scratch.Get({pc.QuadCounts + pc.BlockCount, 1})[0];
        const auto positions = TakeScratch(chain, 3ull * vertices), corners = TakeScratch(chain, 4ull * quads);
        pc.Positions = positions.Offset;
        pc.Corners = corners.Offset;
        chain.Threads(GetMeshPipelines(r)[MeshPass::SurfaceEmit], pc, threads, vdb::BrickVoxels);
        chain.AfterSubmit([&chain, positions, corners, vertices, quads, then = std::move(then)] {
            MeshData mesh{ReadScratch<vec3>(chain, positions.Offset, vertices)};
            std::ranges::copy(chain.Scratch.Get(corners), mesh.AddFaces(quads, 4u).begin());
            then(std::move(mesh));
        });
    });
}

void RecordVolumeToPoints(state::Registry &r, mtl::ComputeChain &chain, const VoxelGrid &source, ScatterOptions options, std::function<void(std::optional<std::vector<vec3>>)> then) {
    const auto &store = r.Resources.get<const VolumeStore>();
    const auto &grid = GridOf(r, source);
    const auto &lattice = store.Lattices[grid.Lattice];
    auto pc = ConstantsOf<ScatterPushConstants>(store, chain, grid);
    const auto object_from_voxel = numeric::Multiply(source.Transform, grid.Transform);
    bool singular = false;
    pc.VoxelFromObject = ToAffine(numeric::InverseAffine(object_from_voxel, &singular));
    if (singular || Empty(lattice)) return then(std::vector<vec3>{});
    pc.ObjectFromVoxel = ToAffine(object_from_voxel);
    pc.Threshold = pc.Below ? 0.f : options.Threshold;
    pc.Seed = options.Seed;
    uint64_t blocks;
    if (options.Spacing > 0.f) {
        const auto bounds = BoundsOf(store, grid, source.Transform);
        uint64_t count = 1;
        for (int a = 0; a < 3; ++a) {
            const auto first = std::ceil(bounds.Min[a] / options.Spacing), side = std::floor(bounds.Max[a] / options.Spacing) - first + 1.f;
            if (!(side < float(MaxLatticePoints))) return then({});
            pc.LatticeFirst[a] = first * options.Spacing;
            pc.LatticeCount[a] = uint32_t(std::max(side, 0.f));
            count *= pc.LatticeCount[a];
            if (!count) return then(std::vector<vec3>{});
            if (count > MaxLatticePoints) return then({});
        }
        pc.Spacing = options.Spacing;
        blocks = TileCount(count, ScatterBlockPoints);
    } else {
        pc.PointsPerVoxel = options.Density * std::abs(Determinant(pc.ObjectFromVoxel.Linear));
        std::vector origins{std::from_range, BricksOf(store, grid.Lattice)};
        const auto tiles = TilesOf(store, grid.Lattice);
        const auto values = TileValues(store, grid);
        for (size_t t = 0; t < values.size(); ++t) {
            const auto value = ReadAs(grid.Type, values[t]).x;
            if (pc.Below ? value >= 0.f : value <= 0.f) continue;
            const auto &tile = tiles[t];
            if (origins.size() + uint64_t{tile.Side} * tile.Side * tile.Side / vdb::BrickVoxels > MaxBrickCells) return then({});
            vdb::ForEachBrick(tile, false, [&](Coord origin) { origins.push_back(origin); });
        }
        blocks = origins.size();
        if (!blocks) return then(std::vector<vec3>{});
        pc.Blocks = UploadCoords(chain, origins);
    }
    if (blocks * ScatterBlockPoints > UINT32_MAX) return then({});
    const auto counts = TakeScratch(chain, blocks + 1);
    pc.Counts = counts.Offset;
    chain.Scratch.GetMutable(counts).back() = 0u;
    const auto threads = uint32_t(blocks * ScatterBlockPoints);
    chain.Threads(GetMeshPipelines(r)[MeshPass::ScatterPoints], pc, threads, ScatterBlockPoints);
    chain.AfterSubmit([&r, &chain, pc, counts, threads, then = std::move(then)] mutable {
        const auto offsets = chain.Scratch.GetMutable(counts);
        const auto total = std::accumulate(offsets.begin(), offsets.end(), uint64_t{0});
        if (total > MaxPoints) return then({});
        std::exclusive_scan(offsets.begin(), offsets.end(), offsets.begin(), 0u);
        const auto positions = TakeScratch(chain, 3 * total);
        pc.Positions = positions.Offset;
        chain.Threads(GetMeshPipelines(r)[MeshPass::ScatterPoints], pc, threads, ScatterBlockPoints);
        chain.AfterSubmit([&chain, positions, total, then = std::move(then)] { then(ReadScratch<vec3>(chain, positions.Offset, total)); });
    });
}
