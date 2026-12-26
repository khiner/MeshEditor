#include "volume/VolumeEdit.h"

#include "Parallel.h"
#include "TransformMath.h"
#include "mesh/MeshStore.h"
#include "mesh/ScratchPasses.h"
#include "state/Registry.h"

namespace {
using vdb::Coord, vdb::ForEachBrick, vdb::ForEachCoord, vdb::Offset, vdb::Scale, vdb::Shift;
constexpr float MaxOffset = 8.f; // In voxels, per measurement of a level set
constexpr float MaxSamples = 32.f; // Along each axis of a new voxel
constexpr uint64_t MaxFieldBricks = 1u << 21;

// A grid with its record under its name and vector type in the volume. Another grid can take its place in the store.
struct Edited : GridSource {
    VolumeStore::Grid Record;
};
Edited EditedOf(state::Registry &r, const VoxelGrid &grid) {
    auto &store = r.Resources.get<VolumeStore>();
    Edited edited{SourceOf(store, grid), *FindGrid(store, grid.Content)};
    edited.Record.Name = grid.Name;
    edited.Record.Vectors = VectorsOf(store, grid);
    return edited;
}

// Of a level set with the name and the size of the voxels of a grid.
VoxelizeOptions MeasureOf(const VoxelGrid &grid, float voxel_size) { return {.LevelSet = true, .VoxelSize = voxel_size, .Name = grid.Name}; }

// Evaluate an edit at the voxels that reads of other grids reach.
void RecordReads(state::Registry &r, mtl::ComputeChain &chain, const VoxelEditPushConstants &pc, std::span<const GridRead> reads, const vdb::GridHeader &made, const numeric::Matrix4 &placed, TakeGrid then) {
    if (auto topology = ReachedBricks(r.Resources.get<const VolumeStore>(), reads)) RecordEdit(r, chain, pc, {std::move(*topology), made.Transform, placed, true, true}, made, std::move(then));
    else then({});
}

// Average along the last of the axes, and then the ones before it.
void SmoothAxes(state::Registry &r, mtl::ComputeChain &chain, const VoxelGrid &grid, float radius, std::vector<uint32_t> axes, bool half, TakeGrid then) {
    if (axes.empty()) return then(grid);
    const auto source = EditedOf(r, grid);
    const auto axis = axes.back();
    axes.pop_back();
    const VoxelEditPushConstants pc{.Edit = VoxelEdit::Smooth, .Read = {source.Grid}, .Axis = axis, .Radius = radius / Length(ToAffine(source.ObjectFromVoxel).Linear[axis])};
    GridRead read{.Grid = source.Grid};
    read.Reach[axis] = std::floor(pc.Radius);
    auto made = source.Record;
    made.Half = half && axes.empty();
    RecordReads(r, chain, pc, {&read, 1}, made, grid.Transform, Continue(std::move(then), [&r, &chain, radius, axes = std::move(axes), half](const VoxelGrid &smoothed, TakeGrid then) { SmoothAxes(r, chain, smoothed, radius, axes, half, std::move(then)); }));
}

// The voxels of a brick that lie up to `n` voxels, at most 7, before or after a set along one axis, by the brick that holds them.
std::array<vdb::BrickMask, 3> SpreadAlong(const vdb::BrickMask &mask, uint32_t axis, uint32_t n) {
    std::array<vdb::BrickMask, 3> spread{{{}, mask, {}}};
    auto &[before, inside, after] = spread;
    constexpr uint64_t Rows = 0x0101010101010101;
    for (uint32_t d = 1; d <= n; ++d) {
        for (uint32_t x = 0; x < vdb::BrickSide; ++x) {
            const auto w = mask[x];
            if (axis == 0) {
                (x + d < 8 ? inside : after)[(x + d) & 7] |= w;
                (x >= d ? inside : before)[(x - d) & 7] |= w;
            } else if (axis == 1) {
                inside[x] |= w << 8 * d | w >> 8 * d;
                after[x] |= w >> 8 * (8 - d);
                before[x] |= w << 8 * (8 - d);
            } else {
                const uint64_t low = Rows * ((1u << d) - 1u), high = Rows * ((0xFFu << (8 - d)) & 0xFFu);
                inside[x] |= (w & ~high) << d | (w & ~low) >> d;
                after[x] |= (w & high) >> (8 - d);
                before[x] |= (w & low) << (8 - d);
            }
        }
    }
    return spread;
}
} // namespace

void RecordEdit(state::Registry &r, mtl::ComputeChain &chain, VoxelEditPushConstants pc, EditVoxels voxels, vdb::GridHeader made, TakeGrid then) {
    const auto &store = r.Resources.get<const VolumeStore>();
    const auto &[bricks, active, tiles] = voxels.Topology;
    const auto words = vdb::BrickWords(made.Type, made.Half);
    if (!FitsBudget(store, voxels.Topology, words)) return then({});
    pc.Store = BuffersOf(store);
    pc.Scratch = chain.Scratch.Buffer.Slot;
    pc.ObjectFromVoxel = ToAffine(numeric::Multiply(voxels.Placed, voxels.Transform));
    pc.Type = made.Type;
    pc.Half = made.Half;
    pc.LevelSet = IsLevelSet(made);
    pc.Every = voxels.Every;
    pc.ByValue = voxels.ByValue;
    if (pc.Background == InvalidOffset) pc.Background = chain.Upload(BytesOf(made.Background)).Offset;
    auto corners = bricks;
    corners.append_range(tiles | std::views::transform(&vdb::Tile::Origin));
    pc.Corners = chain.Upload(BytesOf(corners)).Offset;
    pc.BrickCount = uint32_t(bricks.size());
    pc.Active = pc.Every && pc.ByValue ? TakeScratch(chain, uint64_t{pc.BrickCount} * vdb::ActiveWords).Offset : chain.Upload(BytesOf(active)).Offset;
    const bool stored = pc.Edit == VoxelEdit::Field; // Including the tiles
    if (!stored) {
        pc.Bricks = TakeScratch(chain, uint64_t{pc.BrickCount} * words).Offset;
        pc.Tiles = TakeScratch(chain, uint64_t{tiles.size()} * 3).Offset;
    }
    if (const auto threads = pc.BrickCount * vdb::BrickVoxels + (stored ? 0u : uint32_t(tiles.size()))) chain.Threads(GetMeshPipelines(r)[MeshPass::EditVoxels], pc, threads, vdb::BrickVoxels);
    chain.AfterSubmit([&r, &chain, pc, words, voxels = std::move(voxels), made = std::move(made), then = std::move(then)] mutable {
        const auto value_at = [&](uint32_t offset) -> AttributeValue {
            const auto value = chain.Scratch.Get({offset, 3});
            if (made.Type == AttributeType::Int || made.Type == AttributeType::Bool) return {value[0]};
            return WordsOf(made.Type, made.Half, std::bit_cast<vec3>(std::array{value[0], value[1], value[2]}));
        };
        made.Background = value_at(pc.Background);
        made.Transform = voxels.Transform;
        const auto *active = reinterpret_cast<const vdb::BrickMask *>(chain.Scratch.Get({pc.Active, pc.BrickCount * vdb::ActiveWords}).data());
        NewBricks out{.Origins = std::move(voxels.Topology.Bricks), .Values = chain.Scratch.Get({pc.Bricks, pc.BrickCount * words}), .Active = {active, pc.BrickCount}};
        const auto band = std::bit_cast<float>(made.Background[0]);
        for (uint32_t t = 0; auto tile : voxels.Topology.Tiles) {
            auto value = value_at(pc.Tiles + 3 * t++);
            if (pc.LevelSet) value[0] = std::bit_cast<uint32_t>(std::clamp(std::bit_cast<float>(value[0]), -band, band));
            if (pc.ByValue && value == made.Background) continue;
            if (pc.ByValue) tile.Active = !pc.LevelSet || std::bit_cast<float>(value[0]) != -band;
            out.Tiles.push_back(tile);
            out.TileValues.push_back(value);
        }
        then(StoreBricks(r.Resources.get<VolumeStore>(), std::move(made), std::move(out), voxels.Placed));
    });
}

void RecordResample(state::Registry &r, mtl::ComputeChain &chain, const VoxelGrid &grid, float voxel_size, TakeGrid then) {
    const auto source = EditedOf(r, grid);
    const auto bounds = BoundsOf(r.Resources.get<const VolumeStore>(), source.Record, grid.Transform);
    const auto size = VoxelSizeOf(voxel_size, bounds.Max - bounds.Min);
    bool singular = false;
    const auto stored_from_object = numeric::InverseAffine(grid.Transform, &singular);
    if (!(size > 0.f) || !std::isfinite(size) || singular) return then(grid);
    if (IsLevelSet(source.Record)) return RecordMeasure(r, chain, grid, MeasureOf(grid, size), std::move(then));
    const auto object_from_voxel = VoxelTransform(size);
    VoxelEditPushConstants pc{.Edit = VoxelEdit::Sample, .Read = {source.Grid, ReadOf(source, object_from_voxel).GridFromPoint}};
    GridRead read{source.Grid, pc.Read.GridFromPoint};
    for (int a = 0; a < 3; ++a) {
        const auto samples = std::clamp(std::ceil(Length(pc.Read.GridFromPoint.Linear[a]) - 1e-3f), 1.f, MaxSamples);
        pc.Samples[a] = uint32_t(samples);
        read.Reach += (.5f - .5f / samples) * Abs(pc.Read.GridFromPoint.Linear[a]);
    }
    auto made = source.Record;
    made.Class = CenteredClass(made);
    made.Transform = numeric::Multiply(stored_from_object, object_from_voxel);
    RecordReads(r, chain, pc, {&read, 1}, made, grid.Transform, std::move(then));
}

void RecordSmooth(state::Registry &r, mtl::ComputeChain &chain, const VoxelGrid &grid, float radius, TakeGrid then) {
    const auto source = EditedOf(r, grid);
    const auto linear = ToAffine(source.ObjectFromVoxel).Linear;
    std::vector<uint32_t> axes;
    for (uint32_t a = 0; a < 3; ++a)
        if (radius >= Length(linear[a])) axes.push_back(a);
    if (axes.empty() || !IsLevelSet(source.Record)) return SmoothAxes(r, chain, grid, radius, std::move(axes), source.Record.Half, std::move(then));
    // Averages near the surface read distances up to the radius away.
    const auto options = MeasureOf(grid, MeanVoxelSize(source.ObjectFromVoxel));
    auto wide = options;
    wide.Band += std::ceil(radius / options.VoxelSize);
    RecordMeasure(r, chain, grid, wide, Continue(std::move(then), [&r, &chain, radius, options](const VoxelGrid &measured, TakeGrid then) {
                      SmoothAxes(r, chain, measured, radius, {0, 1, 2}, false, Continue(std::move(then), [&r, &chain, options](const VoxelGrid &smoothed, TakeGrid then) { RecordMeasure(r, chain, smoothed, options, std::move(then)); }));
                  }));
}

void RecordClip(state::Registry &r, mtl::ComputeChain &chain, const VoxelGrid &grid, vec3 min, vec3 max, bool invert, TakeGrid then) {
    const auto source = EditedOf(r, grid);
    const auto scale = MeanVoxelSize(grid.Transform);
    const GridRead read{source.Grid};
    auto topology = ReachedBricks(r.Resources.get<const VolumeStore>(), {&read, 1});
    if (!topology) return then({});
    // A tile near the box's sides can hold several values.
    const auto reach = IsLevelSet(source.Record) ? scale * std::bit_cast<float>(source.Record.Background[0]) : 0.f;
    std::erase_if(topology->Tiles, [&](const vdb::Tile &tile) {
        const auto box = BoundsOf(std::pair{tile.Origin, Offset(tile.Origin, int32_t(tile.Side) - 1)}, source.ObjectFromVoxel);
        bool inside = true, outside = false;
        for (int a = 0; a < 3; ++a) {
            inside &= box.Min[a] >= min[a] + reach && box.Max[a] <= max[a] - reach;
            outside |= box.Max[a] < min[a] - reach || box.Min[a] > max[a] + reach;
        }
        if (inside || outside) return false;
        topology->Bricks.push_back(tile.Origin);
        return true;
    });
    RecordEdit(r, chain, {.Edit = VoxelEdit::Clip, .Read = {source.Grid}, .Min = min, .Max = max, .Invert = invert, .DistanceScale = scale > 0.f ? 1.f / scale : 1.f}, {std::move(*topology), source.Record.Transform, grid.Transform, true, true}, source.Record, std::move(then));
}

void RecordDeactivate(state::Registry &r, mtl::ComputeChain &chain, const VoxelGrid &grid, float tolerance, TakeGrid then) {
    const auto source = EditedOf(r, grid);
    RecordEdit(r, chain, {.Edit = VoxelEdit::Deactivate, .Read = {source.Grid}, .Tolerance = tolerance}, {TopologyOf(r.Resources.get<const VolumeStore>(), source.Record.Lattice), source.Record.Transform, grid.Transform, true, true}, source.Record, std::move(then));
}

void RecordActivate(state::Registry &r, mtl::ComputeChain &chain, const VoxelGrid &grid, uint32_t count, TakeGrid then) {
    const auto &store = r.Resources.get<const VolumeStore>();
    const auto source = EditedOf(r, grid);
    // List the bricks with active voxels after every brick of the grid.
    auto [origins, active, tiles] = TopologyOf(store, source.Record.Lattice);
    for (const auto &tile : tiles)
        if (tile.Active) ForEachBrick(tile, true, [&](Coord origin) { origins.push_back(origin); });
    active.resize(origins.size(), vdb::FullBrick);
    if (origins.empty()) return then(grid);

    // Number the bricks of the box that the voxels can reach.
    const auto reach = int32_t((count + 7) / 8);
    const auto brick_of = [](Coord origin) { return Shift(origin, VolumeBrickLog2); };
    const auto bounds = vdb::BoundsOf(origins);
    const auto box = vdb::CellsBetween(Offset(brick_of(bounds.first), -reach), Offset(brick_of(bounds.second), reach), MaxBrickCells);
    if (!box) return then({});
    std::vector<uint32_t> numbers(CellCount(*box), InvalidOffset);
    const auto number_of = [&](Coord origin) -> uint32_t & { return numbers[CellIndex(*box, brick_of(origin))]; };
    for (uint32_t b = 0; b < origins.size(); ++b) number_of(origins[b]) = b;
    for (uint32_t axis = 0; axis < 3; ++axis) {
        for (uint32_t left = count; left;) {
            const auto n = std::min(left, 7u);
            left -= n;
            const auto before = std::exchange(active, std::vector<vdb::BrickMask>(active.size()));
            for (uint32_t b = 0; b < before.size(); ++b) {
                const auto spread = SpreadAlong(before[b], axis, n);
                for (int32_t k = 0; k < 3; ++k) {
                    if (std::ranges::all_of(spread[k], [](uint64_t w) { return !w; })) continue;
                    auto at = origins[b];
                    at[axis] += (k - 1) * 8;
                    auto &number = number_of(at);
                    if (number == InvalidOffset) {
                        number = uint32_t(active.size());
                        active.emplace_back();
                        origins.push_back(at);
                    }
                    for (size_t w = 0; w < spread[k].size(); ++w) active[number][w] |= spread[k][w];
                }
            }
        }
    }
    // A brick in an active tile is part of the tile, and one in an inactive tile takes its value.
    vdb::Topology grown;
    std::vector<bool> split(tiles.size());
    for (uint32_t b = 0; b < origins.size(); ++b) {
        const auto in = TileAt(store, source.Record.Lattice, origins[b]);
        if (in && tiles[*in].Active) continue;
        if (in) split[*in] = true;
        grown.Bricks.push_back(origins[b]);
        grown.Active.push_back(active[b]);
    }
    for (uint32_t t = 0; t < tiles.size(); ++t) {
        if (!split[t]) grown.Tiles.push_back(tiles[t]);
        else
            ForEachBrick(tiles[t], false, [&](Coord origin) {
                if (!Holds(*box, brick_of(origin)) || number_of(origin) == InvalidOffset) grown.Tiles.push_back({origin, vdb::BrickSide});
            });
    }
    // No value is within a negative tolerance of the background, so every voxel keeps its own.
    RecordEdit(r, chain, {.Edit = VoxelEdit::Deactivate, .Read = {source.Grid}, .Tolerance = -1.f}, {std::move(grown), source.Record.Transform, grid.Transform, true}, source.Record, std::move(then));
}

void RecordOffset(state::Registry &r, mtl::ComputeChain &chain, const VoxelGrid &grid, float distance, TakeGrid then) {
    const auto size = MeanVoxelSize(SourceOf(r.Resources.get<const VolumeStore>(), grid).ObjectFromVoxel);
    const auto step = std::clamp(distance, -MaxOffset * size, MaxOffset * size);
    auto options = MeasureOf(grid, size);
    options.Offset = step;
    RecordMeasure(r, chain, grid, options, [&r, &chain, rest = distance - step, then = std::move(then)](std::optional<VoxelGrid> moved) {
        const auto &store = r.Resources.get<const VolumeStore>();
        // Nothing is left of a surface that moved inward past its middle.
        if (moved && rest != 0.f && !Empty(store.Lattices[FindGrid(store, moved->Content)->Lattice])) RecordOffset(r, chain, *moved, rest, then);
        else then(std::move(moved));
    });
}

void RecordCombine(state::Registry &r, mtl::ComputeChain &chain, VolumeCombine operation, const VoxelGrid &grid, const VoxelGrid &other, TakeGrid then) {
    const auto a = EditedOf(r, grid), b = EditedOf(r, other);
    const bool surfaces = operation == VolumeCombine::Union || operation == VolumeCombine::Intersection || operation == VolumeCombine::Difference;
    const bool aligned = a.ObjectFromVoxel == b.ObjectFromVoxel;
    // Compare distances of one unit and band.
    if (surfaces && !(aligned && grid.Transform == other.Transform && a.Record.Background == b.Record.Background)) {
        const auto options = MeasureOf(grid, MeanVoxelSize(a.ObjectFromVoxel));
        return RecordMeasure(r, chain, grid, options, Continue(std::move(then), [&r, &chain, operation, other, options](const VoxelGrid &first, TakeGrid then) {
                                 RecordMeasure(r, chain, other, options, Continue(std::move(then), [&r, &chain, operation, first](const VoxelGrid &second, TakeGrid then) { RecordCombine(r, chain, operation, first, second, std::move(then)); }));
                             }));
    }
    VoxelEditPushConstants pc{.Edit = VoxelEdit::Combine, .Read = ReadOf(a, a.ObjectFromVoxel), .Other = ReadOf(b, a.ObjectFromVoxel), .Operation = operation};
    auto made = a.Record;
    auto placed = grid.Transform;
    if (a.Record.Type == AttributeType::Vec3 || b.Record.Type == AttributeType::Vec3) {
        // Combine vectors in object space.
        made.Transform = a.ObjectFromVoxel;
        placed = numeric::Identity4;
        if (made.Type != AttributeType::Vec3) made.Vectors = b.Record.Vectors;
        made.Type = AttributeType::Vec3;
        pc.Faces = aligned && IsStaggered(a.Record) && IsStaggered(b.Record) && KeepsAxes(a.Vectors) && KeepsAxes(b.Vectors);
        if (!pc.Faces) made.Class = CenteredClass(made);
    }
    if (IsLevelSet(a.Record) && !surfaces) made.Class = vdb::GridClass::Unknown;
    const auto first = TransformVector(a.Vectors, ReadAs(a.Record.Type, a.Record.Background)), second = TransformVector(b.Vectors, ReadAs(b.Record.Type, b.Record.Background));
    made.Background = WordsOf(made.Type, made.Half, {CombineValues(operation, first.x, second.x), CombineValues(operation, first.y, second.y), CombineValues(operation, first.z, second.z)});
    RecordReads(r, chain, pc, std::array{GridRead{a.Grid}, GridRead{b.Grid, pc.Other.GridFromPoint}}, made, placed, std::move(then));
}

void RecordDerivative(state::Registry &r, mtl::ComputeChain &chain, VolumeDerivative derivative, const VoxelGrid &grid, std::string_view name, TakeGrid then) {
    const auto source = EditedOf(r, grid);
    const VoxelEditPushConstants pc{
        .Edit = VoxelEdit::Differentiate,
        .Read = {.Grid = source.Grid, .Vectors = source.Vectors},
        .Derivative = derivative,
        .VoxelFromObject = ReadOf(source).GridFromPoint,
    };
    const GridRead read{.Grid = source.Grid, .Reach = vec3{1.f}};
    // Differences over small voxels exceed the range of halves.
    vdb::GridHeader made{.Name = std::string{name}, .Transform = source.ObjectFromVoxel};
    made.Type = derivative == VolumeDerivative::Divergence ? AttributeType::Float : derivative == VolumeDerivative::Laplacian ? source.Record.Type :
                                                                                                                                AttributeType::Vec3;
    // Differences of unit normals aren't unit length, and differences of positions don't move.
    const auto differences = source.Record.Vectors == vdb::VectorType::CovariantNormalized ? vdb::VectorType::Covariant :
        source.Record.Vectors == vdb::VectorType::Position                                 ? vdb::VectorType::Contravariant :
                                                                                             source.Record.Vectors;
    made.Vectors = derivative == VolumeDerivative::Laplacian ? differences : derivative == VolumeDerivative::Divergence ? vdb::VectorType::Unset :
                                                                                                                          vdb::VectorType::Covariant;
    RecordReads(r, chain, pc, {&read, 1}, made, numeric::Identity4, std::move(then));
}

void RecordAdvect(state::Registry &r, mtl::ComputeChain &chain, const VoxelGrid &grid, const VoxelGrid &velocity, float seconds, uint32_t steps, TakeGrid then) {
    const auto source = EditedOf(r, grid), moves = EditedOf(r, velocity);
    VoxelEditPushConstants pc{
        .Edit = VoxelEdit::Advect,
        .Read = ReadOf(source),
        .Other = {moves.Grid, ReadOf(moves).GridFromPoint, {{ToAffine(velocity.Transform).Linear, {}}, VectorChange::Transform}},
        .Step = seconds / float(steps),
        .Steps = steps,
    };
    if (IsLevelSet(source.Record)) {
        const auto options = MeasureOf(grid, MeanVoxelSize(source.ObjectFromVoxel));
        return RecordVolumeToMesh(r, chain, grid, 0.f, Continue(std::move(then), [&r, &chain, pc, options](MeshData surface, TakeGrid then) mutable {
                                      const auto count = uint32_t(surface.Positions.size());
                                      pc.Store = BuffersOf(r.Resources.get<const VolumeStore>());
                                      pc.Scratch = chain.Scratch.Buffer.Slot;
                                      pc.Positions = chain.Upload(BytesOf(surface.Positions)).Offset;
                                      if (count) chain.Threads(GetMeshPipelines(r)[MeshPass::MovePoints], pc, count);
                                      chain.AfterSubmit([&r, &chain, points = pc.Positions, count, options, surface = std::move(surface), then = std::move(then)] mutable {
                                          surface.Positions = ReadScratch<vec3>(chain, points, count);
                                          RecordSurfaceToVolume(r, chain, surface, options, std::move(then));
                                      });
                                  }));
    }
    pc.Step = -pc.Step;
    GridRead read{.Grid = source.Grid};
    const auto voxel_from_vector = pc.Read.GridFromPoint.Linear * pc.Other.Vectors.Matrix.Linear;
    const auto largest = LargestMagnitude(r.Resources.get<const VolumeStore>(), moves.Record);
    for (int c = 0; c < 3; ++c) read.Reach += std::abs(seconds) * largest * Abs(voxel_from_vector[c]);
    auto made = source.Record;
    made.Class = CenteredClass(made);
    RecordReads(r, chain, pc, {&read, 1}, made, grid.Transform, std::move(then));
}

std::optional<std::vector<std::byte>> WriteVolume(state::Registry &r, std::vector<VoxelGrid> grids) {
    const auto &store = r.Resources.get<const VolumeStore>();
    for (auto &grid : grids) {
        if (!IsStaggered(*FindGrid(store, grid.Content)) || KeepsAxes(VectorTransformOf(store, grid))) continue;
        auto centered = mtl::Drained<std::optional<VoxelGrid>>(r.Resources.get<const MeshStore>().BufferContext(), [&](auto &chain, auto then) {
            const auto source = EditedOf(r, grid);
            auto made = source.Record;
            made.Class = CenteredClass(made);
            const GridRead read{source.Grid};
            RecordReads(r, chain, {.Edit = VoxelEdit::Sample, .Read = {source.Grid}}, {&read, 1}, made, grid.Transform, std::move(then));
        });
        if (!centered) return {};
        grid = std::move(*centered);
    }
    return WriteGrids(store, grids);
}

void RecordSampleElements(state::Registry &r, mtl::ComputeChain &chain, uint32_t mesh, const VoxelGrid &grid, uint32_t positions, uint32_t output) {
    const auto &store = r.Resources.get<const VolumeStore>();
    const auto source = SourceOf(store, grid);
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &attribute = meshes.GetAttribute(output);
    const SampleElementsJob job{BuffersOf(store), ReadOf(source), BlocksOf(meshes, mesh, ElementDomainOf(attribute.Domain)), meshes.AttributeRef(positions), meshes.AttributeRef(output), attribute.Type};
    if (job.Blocks.Count) mtl::GatherPass(chain, GetMeshPipelines(r)[MeshPass::SampleElements], job, job.Blocks.Count * MeshElementBlockSize);
}

std::optional<EditVoxels> VoxelsOf(const VolumeStore &store, std::span<const VoxelGrid *const> grids, bool varies, bool vectors) {
    const auto &first = *grids.front();
    const auto object_from_voxel = SourceOf(store, first).ObjectFromVoxel;
    EditVoxels voxels{.Transform = vectors ? object_from_voxel : FindGrid(store, first.Content)->Transform, .Placed = vectors ? numeric::Identity4 : first.Transform};
    std::set<uint32_t> lattices;
    for (const auto *grid : grids) {
        if (SourceOf(store, *grid).ObjectFromVoxel != object_from_voxel) {
            varies = true;
            continue;
        }
        const auto &stored = *FindGrid(store, grid->Content);
        voxels.Every = voxels.ByValue |= IsLevelSet(stored);
        lattices.insert(stored.Lattice);
    }
    auto &topology = voxels.Topology = UnionOf(store, lattices);
    if (!voxels.Every) std::erase_if(topology.Tiles, [](const vdb::Tile &tile) { return !tile.Active; });
    if (!varies) return voxels;
    uint64_t count = topology.Bricks.size();
    for (const auto &tile : topology.Tiles) count += uint64_t{tile.Side} * tile.Side * tile.Side / vdb::BrickVoxels;
    if (count > MaxFieldBricks) return {};
    for (const auto &tile : std::exchange(topology.Tiles, {})) {
        ForEachBrick(tile, false, [&](Coord origin) {
            topology.Bricks.push_back(origin);
            topology.Active.push_back(tile.Active ? vdb::FullBrick : vdb::BrickMask{});
        });
    }
    return voxels;
}

std::optional<EditVoxels> BoxVoxels(vec3 min, vec3 max, float voxel_size, bool varies) {
    constexpr float MaxAxisVoxels = 1u << 18;
    const auto extent = max - min;
    const auto size = VoxelSizeOf(voxel_size, extent);
    if (!(std::min({extent.x, extent.y, extent.z}) >= 0.f) || !(size > 0.f)) return {};
    Coord first, last;
    for (int a = 0; a < 3; ++a) {
        const auto lo = std::ceil(min[a] / size - .5f), hi = std::floor(max[a] / size - .5f);
        if (!(std::abs(lo) < float(1 << 30) && hi - lo < MaxAxisVoxels)) return {};
        first[a] = int32_t(lo);
        last[a] = int32_t(hi);
    }
    const auto bricks = vdb::CellsBetween(Shift(first, VolumeBrickLog2), Shift(last, VolumeBrickLog2), MaxBrickCells);
    if (!bricks) return {};
    EditVoxels voxels{.Transform = VoxelTransform(size), .Placed = numeric::Identity4, .ByValue = true};
    // A brick inside the box is a tile unless the values vary.
    std::vector<uint8_t> tiled;
    ForEachCoord(bricks->First, Shift(last, VolumeBrickLog2), [&](Coord brick) {
        const auto origin = Scale(brick, vdb::BrickSide);
        std::array<uint32_t, 3> inside; // A bit per voxel along each axis
        for (int a = 0; a < 3; ++a) inside[a] = 0xFFu << std::max(first[a] - origin[a], 0) & 0xFFu >> std::max(origin[a] + int32_t(vdb::BrickSide) - 1 - last[a], 0);
        if (tiled.emplace_back(!varies && (inside[0] & inside[1] & inside[2]) == 0xFFu)) return;
        voxels.Topology.Bricks.push_back(origin);
        auto &mask = voxels.Topology.Active.emplace_back();
        for (uint32_t x = 0; x < vdb::BrickSide; ++x)
            for (uint32_t y = 0; y < vdb::BrickSide; ++y)
                if (inside[0] >> x & inside[1] >> y & 1u) mask[x] |= uint64_t{inside[2]} << 8u * y;
    });
    AppendTiles(voxels.Topology.Tiles, *bricks, tiled, true);
    return voxels;
}
