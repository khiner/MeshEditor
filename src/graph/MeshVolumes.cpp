#include "graph/MeshVolumes.h"
#include "TransformMath.h"
#include "animation/Keying.h"
#include "graph/MaterialGraphs.h"
#include "mesh/MeshCreate.h"
#include "metal/Dispatch.h"
#include "ops/Evaluate.h"
#include "render/GpuBufferOps.h"
#include "render/GpuSceneState.h"
#include "render/MaterialComponents.h"
#include "render/RenderStores.h"
#include "viewport/Viewport.h"
#include "volume/FogVoxels.h"
#include "volume/VolumeConvert.h"
#include "volume/VolumeStore.h"

#include <ranges>
#include <set>
#include <unordered_set>

namespace graph {
namespace {
constexpr float DefaultAlbedo = .18f; // Storm's fallback volume material
constexpr uint64_t MaxExpandedBricks = 1u << 15; // Bricks evaluated where a volume's grids have none

constexpr uint32_t PartBit(VolumePart part) { return 1u << uint32_t(part); }

// Voxels that cover the bounds of a closed mesh.
struct InsideLattice {
    AABB Bounds;
    numeric::Matrix4 ObjectFromVoxel;
    vdb::Coord Count;
};
struct Contribution {
    GridSource Source; // Without a grid for a value that is the same everywhere in the volume
    PartColors Parts{};
};

// The voxel coordinates of `voxel_from_object` where a filtered read of the grid can reach values, which is up to one voxel away.
AABB ReachOf(const VolumeStore &store, const GridSource &source, const numeric::Matrix4 &voxel_from_object) {
    const auto &lattice = store.Lattices[store.Grids[source.Grid].Lattice];
    return TransformBox(ToAffine(numeric::Multiply(voxel_from_object, source.ObjectFromVoxel)), {ToVec3(lattice.Min) - 1.f, ToVec3(lattice.Max) + 1.f});
}

bool Any(vec3 v) { return v != vec3{}; }

// A volume can evaluate every brick between two voxels.
bool Expands(vdb::Coord min, vdb::Coord max) { return vdb::CellsBetween(vdb::Shift(min, VolumeBrickLog2), vdb::Shift(max, VolumeBrickLog2), MaxExpandedBricks).has_value(); }

InsideLattice LatticeOf(const AABB &bounds, float voxel_size) {
    const auto extent = bounds.Max - bounds.Min;
    auto size = VoxelSizeOf(voxel_size, extent);
    InsideLattice out{.Bounds = bounds};
    for (;; size *= 1.1f) {
        // Reads at the bounds filter with one more voxel.
        const auto count = extent / size;
        if (std::max({count.x, count.y, count.z}) > float(1u << 20)) continue;
        out.Count = CeilCoord(count);
        if (Expands({-1, -1, -1}, out.Count)) break;
    }
    out.ObjectFromVoxel = VoxelTransform(size);
    for (int a = 0; a < 3; ++a) out.ObjectFromVoxel[12 + a] += bounds.Min[a];
    return out;
}

// Drop contributions of nothing and put those with extinction first. Return a fill with their counts.
VolumeFill SortContributions(std::vector<Contribution> &contributions) {
    std::erase_if(contributions, [](const auto &c) { return std::ranges::none_of(c.Parts, Any); });
    const auto rest = std::ranges::stable_partition(contributions, [](const auto &c) { return Any(c.Parts[size_t(VolumePart::Absorption)]) || Any(c.Parts[size_t(VolumePart::Scattering)]); });
    return {.Draw = {.TermCount = uint32_t(contributions.size()), .DepthTerms = uint32_t(rest.begin() - contributions.begin())}};
}
VolumeTerm TermOf(const Contribution &c, const numeric::Matrix4 &object_from_voxel) {
    const auto part = [&](VolumePart p) { return c.Parts[size_t(p)]; };
    return {
        .Grid = c.Source.Grid,
        .Extinction = part(VolumePart::Absorption) + part(VolumePart::Scattering),
        .Scattering = part(VolumePart::Scattering),
        .Emission = part(VolumePart::Emission) + part(VolumePart::AddedEmission),
        .Phase = part(VolumePart::Phase),
        .GridFromVoxel = ReadOf(c.Source, object_from_voxel).GridFromPoint,
    };
}

VolumeFill MakeInside(std::vector<Contribution> contributions, const InsideLattice &inside) {
    auto fill = SortContributions(contributions);
    fill.Draw.Interior = VolumeInterior::Even;
    const auto object_from_bounds = ToMatrix64(ToAffine(Transform{.P = inside.Bounds.Min, .S = inside.Bounds.Max - inside.Bounds.Min}));
    for (const auto &c : contributions) {
        fill.Terms.push_back(TermOf(c, object_from_bounds));
        if (c.Source.Grid != InvalidOffset) fill.Draw.Interior = VolumeInterior::Varying;
    }
    return fill;
}

// The velocity of a volume's voxels in metres per second, or null.
const GridSource *VelocityOf(const VolumeStore &store, std::span<const VoxelGrid> named, std::span<const GridSource> grids) {
    for (const auto name : VelocityNames)
        for (size_t g = 0; g < grids.size(); ++g)
            if (named[g].Name == name && grids[g].Grid != InvalidOffset && store.Grids[grids[g].Grid].Type == AttributeType::Vec3) return &grids[g];
    return nullptr;
}

// `grids` holds every grid of the volume, and the first of them supplies the voxels of a volume without another.
VolumeFill MakeFill(const VolumeStore &store, std::vector<Contribution> contributions, std::span<const GridSource> grids, const GridSource *velocity) {
    auto fill = SortContributions(contributions);
    const auto held = std::ranges::find_if(contributions, [](const auto &c) { return c.Source.Grid != InvalidOffset; });
    const auto &primary = held == contributions.end() ? grids.front() : held->Source;
    bool singular = false;
    const auto voxel_from_object = numeric::InverseAffine(primary.ObjectFromVoxel, &singular);
    if (singular || contributions.empty()) return {};
    fill.Draw.ObjectFromVoxel = ToAffine(primary.ObjectFromVoxel);
    fill.Draw.CellGrid = InvalidOffset;
    bool shared_cells = true;
    for (const auto &c : contributions) {
        const auto &source = c.Source;
        const bool varies = source.Grid != InvalidOffset;
        fill.Terms.push_back(TermOf(c, primary.ObjectFromVoxel));
        if (fill.Terms.back().Extinction != vec3{}) {
            if (fill.Draw.CellGrid == InvalidOffset) fill.Draw.CellGrid = source.Grid;
            shared_cells &= varies && store.Grids[source.Grid].Lattice == store.Grids[primary.Grid].Lattice && source.ObjectFromVoxel == primary.ObjectFromVoxel;
        }
        if (varies) Include(fill.Draw.Bounds, ReachOf(store, source, voxel_from_object));
        else
            for (const auto &grid : grids) Include(fill.Draw.Bounds, ReachOf(store, grid, voxel_from_object));
    }
    if (!shared_cells) fill.Draw.CellGrid = InvalidOffset;
    if (velocity) {
        fill.Draw.Velocity = velocity->Grid;
        fill.Draw.VelocityFromVoxel = ReadOf(*velocity, primary.ObjectFromVoxel).GridFromPoint;
        fill.Draw.VoxelFromVelocity = ToAffine(voxel_from_object).Linear * velocity->Vectors.Matrix.Linear;
        fill.Draw.Speed = LargestMagnitude(store, store.Grids[velocity->Grid]);
    }
    return fill;
}

// What each attribute of a volume program reads. One without a source keeps its default value, and a source without a grid is zero everywhere.
using GridReads = std::vector<std::optional<GridSource>>;
bool Held(const std::optional<GridSource> &read) { return read && read->Grid != InvalidOffset; }

bool SameFill(const std::pair<const FillKey, VolumeFill> &a, const std::pair<const FillKey, VolumeFill> &b) { return a.first == b.first && a.second.Inputs == b.second.Inputs; }

// Evaluate parts of a volume program per voxel, inside a mesh or where the grids have values.
// Return a contribution for each grid that is not zero everywhere.
// Parts that are all multiples of one scalar share a grid.
std::vector<Contribution> ComputeParts(state::Registry &r, const VolumeCode &code, const OpValueBlock *block, const MaterialVolume &material, const GridReads &reads, std::span<const GridSource> grids, const InsideLattice *inside, uint32_t parts, double frame) {
    auto &store = r.Resources.get<VolumeStore>();
    const auto &shading = ShadingRegistry(r);
    const auto held = reads | std::views::filter(Held) | std::views::transform([](const auto &read) { return *read; }) | std::ranges::to<std::vector>();
    const auto primary = inside ? GridSource{.ObjectFromVoxel = inside->ObjectFromVoxel} : held.empty() ? grids.front() :
                                                                                                          held.front();
    // A part that is not zero without the grids needs voxels everywhere, and one that depends on the position can't be constant in a tile.
    bool everywhere = held.empty();
    for (uint32_t bits = parts; bits; bits &= bits - 1u) {
        const auto part = std::countr_zero(bits);
        everywhere |= Any(material.Points.front()[part]);
        for (size_t a = 0; a < reads.size(); ++a) everywhere |= !reads[a] && Any(material.Points[1u + reads.size() + a][part]);
    }
    const bool expand = code.Needs & OpNeedsPosition;

    std::vector<store::Hash128> key{material.Inputs, HashOf(uint32_t(everywhere))};
    for (const auto &read : reads) {
        if (Held(read)) key.append_range(std::array{store.Grids[read->Grid].Content, HashOf(read->ObjectFromVoxel), HashOf(read->Vectors)});
        else key.push_back(HashOf(uint32_t(read.has_value())));
    }
    if (inside) key.push_back(HashOf(std::pair{inside->ObjectFromVoxel, inside->Count}));
    else if (everywhere)
        for (const auto &grid : grids) key.append_range(std::array{store.Grids[grid.Grid].Content, HashOf(grid.ObjectFromVoxel)});
    const auto inputs = HashOf(key);
    const auto content = [&](VolumePart part) { return HashOf(std::array{inputs, HashOf(uint32_t(part))}); };
    const auto shared = content(VolumePart::Count);

    std::vector<VolumePart> placed_parts;
    std::vector<VolumeStore::Placed> placed;
    std::optional<vdb::Topology> topology;
    for (uint32_t bits = FindGrid(store, shared) ? 0u : parts; bits; bits &= bits - 1u) {
        const auto part = VolumePart(std::countr_zero(bits));
        if (FindGrid(store, content(part))) continue;
        if (!topology && inside) topology = BoxTopology({-1, -1, -1}, inside->Count);
        else if (!topology) {
            const auto voxel_from_object = numeric::InverseAffine(primary.ObjectFromVoxel);
            AABB box;
            for (const auto &grid : grids) Include(box, ReachOf(store, grid, voxel_from_object));
            const auto first = FloorCoord(box.Min), last = CeilCoord(box.Max);
            const bool aligned = std::ranges::all_of(held, [&](const auto &s) { return s.ObjectFromVoxel == primary.ObjectFromVoxel; });
            const bool tiles = std::ranges::any_of(held, [&](const auto &s) { return LatticeRecord(store, store.Grids[s.Grid].Lattice).TileCount; });
            if ((everywhere || !aligned || (expand && tiles)) && Expands(first, last)) topology = BoxTopology(first, last);
            else {
                std::set<uint32_t> lattices;
                for (const auto &s : held)
                    if (s.ObjectFromVoxel == primary.ObjectFromVoxel) lattices.insert(store.Grids[s.Grid].Lattice);
                topology = UnionOf(store, lattices);
            }
        }
        auto grid = PlaceGrid(store, content(part), {.Type = AttributeType::Vec3, .Half = true, .Class = vdb::GridClass::Fog, .Transform = primary.ObjectFromVoxel}, *topology);
        if (!grid) continue;
        placed_parts.push_back(part);
        placed.push_back(std::move(*grid));
    }
    if (!placed.empty()) {
        const auto &lattice = placed.front().Record;
        const auto index_slot = store.Index.Buffer.Slot;
        OpVoxelsPushConstants pc{
            .Program = {.Index = *code.Program, .Needs = code.Needs, .Values = {shading.Resources.get<const GpuBuffers>().OpValues.Buffer.Slot, (block ? block->Block.Offset : 0u) + code.Base}},
            .Frame = float(frame),
            .Time = float(animation::FrameSeconds(shading, frame)),
            .Corners = {index_slot, lattice.Bricks},
            .Cubes = {index_slot, lattice.Tiles},
            .BrickCount = lattice.BrickCount,
            .TileCount = lattice.TileCount,
            .Type = AttributeType::Vec3,
            .Half = true,
            .Output = store.Values.Buffer.Slot,
        };
        for (const auto &[part, grid] : std::views::zip(placed_parts, placed)) {
            pc.Bricks[uint32_t(part)] = grid.Held.Values.Offset;
            pc.Tiles[uint32_t(part)] = grid.Held.Values.Offset + lattice.BrickCount * vdb::BrickWords(grid.Held.Type, grid.Held.Half);
        }
        const auto images = code.Images | std::views::transform([&](const OpImage &image) { return DocumentImage(shading, image).Texture; }) | std::ranges::to<std::vector>();
        mtl::ComputeChain chain{r.Resources.get<MeshStore>().BufferContext()};
        ops::RecordVoxels(chain, ops::GetDrivers(r), store, reads, images, primary.ObjectFromVoxel, pc);
        chain.Submit();
        std::vector<vec3> multiples;
        if (placed.size() == size_t(std::popcount(parts))) {
            if (auto scalar = PlaceGrid(store, shared, {.Half = true, .Class = vdb::GridClass::Fog, .Transform = primary.ObjectFromVoxel}, *topology)) {
                multiples = WriteCommonScalar(*scalar, placed);
                scalar->Held.Multiples.resize(multiples.empty() ? 0 : size_t(VolumePart::Count));
                for (const auto &[part, multiple] : std::views::zip(placed_parts, multiples)) scalar->Held.Multiples[size_t(part)] = multiple;
                PublishComputed(store, std::move(*scalar));
            }
        }
        for (auto &&[part, grid] : std::views::zip(placed_parts, placed)) {
            if (multiples.empty()) {
                grid.Held.Multiples.resize(size_t(VolumePart::Count));
                grid.Held.Multiples[size_t(part)] = vec3{1.f};
            }
            PublishComputed(store, std::move(grid));
        }
    }
    std::vector<Contribution> out;
    const auto contribute = [&](store::Hash128 held_content) {
        const auto *grid = FindGrid(store, held_content);
        if (!grid) return false;
        Contribution c{.Source = {uint32_t(grid - store.Grids.data()), primary.ObjectFromVoxel}};
        std::ranges::copy(grid->Multiples, c.Parts.begin());
        out.push_back(c);
        return true;
    };
    if (contribute(shared)) return out;
    for (uint32_t bits = parts; bits; bits &= bits - 1u) contribute(content(VolumePart(std::countr_zero(bits))));
    return out;
}
// The level sets that a volume draws as surfaces. A volume that also holds fog draws the fog.
std::vector<const VoxelGrid *> DrawnLevelSets(const VolumeStore &volumes, std::span<const VoxelGrid> grids) {
    std::vector<const VoxelGrid *> drawn;
    for (const auto &grid : grids) {
        const auto *stored = FindGrid(volumes, grid.Content);
        if (!stored || AttributeComponents(stored->Type) != 1u) continue;
        if (stored->Class == vdb::GridClass::Fog) return {};
        if (IsLevelSet(*stored)) drawn.push_back(&grid);
    }
    return drawn;
}
} // namespace

std::vector<bool> DrawLevelSets(state::Registry &r, std::span<uint32_t *const> records) {
    struct Drawn {
        size_t Index;
        store::Hash128 Content;
        std::vector<MeshData> Surfaces;
    };
    auto &meshes = r.Resources.get<MeshStore>();
    const auto &volumes = r.Resources.get<const VolumeStore>();
    std::vector<Drawn> drawn;
    drawn.reserve(records.size()); // The chain writes into the surfaces.
    std::vector<bool> changed(records.size());
    std::optional<mtl::ComputeChain> chain;
    for (size_t i = 0u; i < records.size(); ++i) {
        const auto &record = meshes.Get(*records[i]);
        if (record.Grids.empty()) continue;
        const auto grids = DrawnLevelSets(volumes, record.Grids);
        std::vector<store::Hash128> contents;
        for (const auto *grid : grids) contents.append_range(std::array{grid->Content, HashOf(grid->Transform)});
        const auto content = contents.empty() ? store::Hash128{} : HashOf(contents);
        if (content == record.Surface) continue;
        changed[i] = true;
        for (const auto &[grid, surface] : std::views::zip(grids, drawn.emplace_back(Drawn{i, content, std::vector<MeshData>(grids.size())}).Surfaces)) {
            if (!chain) chain.emplace(meshes.BufferContext());
            RecordVolumeToMesh(r, *chain, *grid, 0.f, [&surface](std::optional<MeshData> made) {
                if (made) surface = std::move(*made);
            });
        }
    }
    if (drawn.empty()) return changed;
    if (chain) chain->Drain();
    std::vector<MeshSource> sources;
    for (auto &[i, _, surfaces] : drawn) {
        const auto id = *records[i];
        const auto materials = meshes.Arenas().PrimitiveMaterials.Get(meshes.Get(id).PrimitiveMaterials);
        auto &source = sources.emplace_back(MeshSource{.Primitives = {.MaterialIndices = {materials.begin(), materials.end()}}, .Grids = meshes.Get(id).Grids});
        for (auto &surface : surfaces) {
            const auto first = uint32_t(source.Data.Positions.size());
            source.Data.Positions.append_range(surface.Positions);
            std::ranges::transform(surface.FaceCorners, source.Data.AddFaces(surface.FaceCount(), 4u).begin(), [first](uint32_t corner) { return first + corner; });
        }
    }
    const auto made = CreateMeshes(r, sources);
    ShadeNewMeshes(r);
    for (size_t k = 0u; k < drawn.size(); ++k) {
        auto &id = *records[drawn[k].Index];
        meshes.Release(std::exchange(id, made[k].StoreId));
        meshes.WriteRecord(id).Surface = drawn[k].Content;
    }
    return changed;
}

std::optional<FillKey> FillKeyOf(const state::Registry &r, const MeshStore::Record &mesh, uint32_t slot) {
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    const auto assignments = InstancePrimitiveMaterials(r.Resources.get<const MeshStore>(), buffers, mesh.PrimitiveMaterials, buffers.Instances.RecordBuffer.GetSpan<InstanceRecord>()[slot].MaterialOffset);
    if (IsFog(mesh)) return FillKey{assignments.empty() ? 0u : assignments.front()};
    const auto materials = GetMaterials(ShadingRegistry(r));
    const auto fills = std::ranges::find_if(assignments, [&](uint32_t index) { return index < materials.size() && FillsMesh(materials[index]); });
    if (fills == assignments.end()) return {};
    const auto *voxels = r.try_get<const FogVoxels>(buffers.Instances.Owners[slot]);
    return FillKey{*fills, voxels ? voxels->Size : 0.f};
}

void TrimVoxels(state::Registry &r) {
    auto &volumes = r.Resources.get<VolumeStore>();
    if (UsedBytes(volumes) <= volumes.Budget) return;
    const auto &meshes = r.Resources.get<const MeshStore>();
    std::vector<store::Hash128> held;
    for (uint32_t id = 0; id < meshes.RecordCount(); ++id)
        if (const auto *record = meshes.TryGet(id)) held.append_range(record->Grids | std::views::transform(&VoxelGrid::Content));
    for (const auto [_, volume] : r.view<const MeshVolume>().each())
        for (const auto &[_, fill] : volume.Fills)
            for (const auto &term : fill.Terms)
                if (term.Grid != InvalidOffset) held.push_back(volumes.Grids[term.Grid].Content);
    const auto released = GridsOverBudget(volumes, held);
    if (released.empty()) return;
    WaitForRender(r);
    ReleaseGrids(volumes, released);
}

void SettleMaterialVolumes(state::Registry &r, double frame) {
    if (!OwnsShading(r)) return;
    const auto seconds = animation::FrameSeconds(r, frame);
    struct Pending {
        state::Entity Material;
        MaterialVolume Volume;
        Range Words;
    };
    std::vector<Pending> pending;
    std::optional<mtl::ComputeChain> chain;
    const auto &values = r.Resources.get<const GpuBuffers>().OpValues;
    for (const auto [material, program] : r.view<const MaterialProgram>().each()) {
        const auto *old = r.try_get<const MaterialVolume>(material);
        const auto *code = program.Volume.get();
        if (!code || !code->Program) continue;
        const auto *block = r.try_get<const OpValueBlock>(material);
        const bool timed = code->Needs & OpNeedsTime;
        std::vector<OpImageTexture> images;
        for (const auto &image : code->Images) images.push_back(DocumentImage(r, image).Texture);
        const auto inputs = HashOf(std::array{
            HashOf(std::array{*code->Program, code->Needs, code->Base}),
            HashOf(images),
            store::HashBytes(block ? std::as_bytes(values.Get(block->Block)) : std::span<const std::byte>{}),
            HashOf(std::array{timed ? frame : 0., timed ? seconds : 0.}),
        });
        if (old && old->Inputs == inputs) continue;
        if (!chain) chain.emplace(r.Resources.get<MeshStore>().BufferContext());
        const auto words = ops::RecordPoints(*chain, ops::GetDrivers(r), {.Index = *code->Program, .Needs = code->Needs, .Values = {values.Buffer.Slot, (block ? block->Block.Offset : 0u) + code->Base}}, images, uint32_t(code->Attributes.size()), code->Words, 2u * uint32_t(code->Attributes.size()) + 2u, float(frame), float(seconds));
        pending.push_back({material, {.Inputs = inputs}, words});
    }
    if (chain) chain->Submit();
    for (auto &[material, volume, range] : pending) {
        const auto points = std::span{reinterpret_cast<const std::array<PartColors, 2> *>(chain->Scratch.Get(range).data()), range.Count * sizeof(uint32_t) / sizeof(std::array<PartColors, 2>)};
        for (uint32_t part = 0; part < VolumePartCount; ++part) volume.Parts |= uint32_t(Any(points.front()[1][part])) << part;
        volume.Points = points | std::views::elements<0> | std::ranges::to<std::vector>();
        r.emplace_or_replace<MaterialVolume>(material, std::move(volume));
    }
    std::vector<state::Entity> removed;
    for (const auto [material, _] : r.view<const MaterialVolume>().each()) {
        const auto *program = r.try_get<const MaterialProgram>(material);
        if (!program || !program->Volume || !program->Volume->Program) removed.push_back(material);
    }
    for (const auto material : removed) r.remove<MaterialVolume>(material);
}

void SyncMeshVolumes(state::Registry &r, double frame, bool bindings_changed) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    auto &store = r.Resources.get<VolumeStore>();
    const auto &shading = ShadingRegistry(r);
    const bool find_fills = bindings_changed && std::ranges::any_of(GetMaterials(shading), FillsMesh);
    if (store.Contents.empty() && r.view<const MeshVolume>().empty() && !find_fills) return;
    // Combine the parts of a volume program that add up values with those evaluated per voxel.
    const auto contributions_of = [&](state::Entity entity, const VolumeCode &code, const MaterialVolume &material, const GridReads &reads, std::span<const GridSource> drawn, const InsideLattice *inside) {
        const auto count = uint32_t(reads.size());
        const auto &points = material.Points;
        // Sum the changes that single attributes make. They hold for every value of a part that is a sum.
        const auto change = [&](uint32_t point, size_t part) { return points[point][part] - points.front()[part]; };
        // Every part is the same everywhere in a mesh for a program that doesn't read the position.
        const bool even = inside && !(code.Needs & OpNeedsPosition);
        const auto base = [&](size_t part) {
            if (even) return points.back()[part];
            auto value = points.front()[part];
            for (uint32_t a = 0; a < count; ++a)
                if (!reads[a]) value += change(1u + count + a, part);
            return value;
        };
        auto sums = even ? material.Parts : code.Sums & material.Parts;
        // The program reads vectors in object space at the centers of voxels, so multiples of their stored values may not add up to its parts.
        for (uint32_t a = 0; a < count; ++a) {
            if (!Held(reads[a]) || (reads[a]->Vectors.Change == VectorChange::None && !IsStaggered(store.Grids[reads[a]->Grid]))) continue;
            for (uint32_t part = 0; part < VolumePartCount; ++part)
                if (Any(change(1u + a, part))) sums &= ~PartBit(VolumePart(part));
        }
        std::vector<Contribution> out;
        const auto contribute = [&](const GridSource &source, auto &&value) {
            Contribution c{.Source = source};
            for (size_t part = 0; part < c.Parts.size(); ++part)
                if (sums >> part & 1u) c.Parts[part] = value(part);
            out.push_back(c);
        };
        contribute({}, base);
        for (uint32_t a = 0; a < count; ++a)
            if (Held(reads[a])) contribute(*reads[a], [&](size_t part) { return change(1u + a, part); });
        if (const auto rest = material.Parts & ~sums) out.append_range(ComputeParts(r, code, shading.try_get<const OpValueBlock>(entity), material, reads, drawn, inside, rest, frame));
        return out;
    };
    const auto fill_of = [&](const VolumeFill *old, FillKey key, const std::optional<AABB> &inside, std::span<const VoxelGrid> named, std::span<const GridSource> grids, store::Hash128 content) -> VolumeFill {
        const auto entity = MaterialAt(shading, key.Material);
        const auto *material = entity == state::Null ? nullptr : shading.try_get<const MaterialVolume>(entity);
        const auto *code = material ? shading.get<const MaterialProgram>(entity).Volume.get() : nullptr;
        const auto attributes = code ? AttributesOf(shading, *code) : std::vector<ops::Attribute>{};
        std::string names;
        for (const auto &a : attributes) names += a.Name + '\0';
        const auto inputs = HashOf(std::array{content, material ? material->Inputs : store::Hash128{}, HashOf(std::span{names}), inside ? HashOf(std::pair{*inside, key.VoxelSize}) : store::Hash128{}});
        if (old && old->Inputs == inputs) return *old;

        // Level sets hold distances, and other grids can be empty.
        const auto fog = [&](const GridSource &g) { return g.Grid != InvalidOffset && store.Grids[g.Grid].Class != vdb::GridClass::LevelSet; };
        const auto drawn = grids | std::views::filter(fog) | std::ranges::to<std::vector>();
        if (inside ? !code : drawn.empty()) return {.Inputs = inputs};
        const auto lattice = inside.transform([&](const AABB &bounds) { return LatticeOf(bounds, key.VoxelSize); });
        const auto find = [&](std::string_view name) -> const GridSource * {
            const auto at = std::ranges::find(named, name, &VoxelGrid::Name);
            return at == named.end() ? nullptr : &grids[at - named.begin()];
        };
        std::vector<Contribution> contributions;
        if (!code) {
            const auto add = [&](std::string_view name, PartColors parts) {
                if (const auto *grid = find(name); grid && fog(*grid)) contributions.push_back({*grid, parts});
            };
            add("density", {vec3{1.f - DefaultAlbedo}, vec3{DefaultAlbedo}});
            add("emission", {vec3{}, vec3{}, vec3{}, vec3{1.f}});
        } else {
            GridReads reads;
            for (const auto &attribute : attributes) {
                const auto *grid = find(attribute.Name);
                reads.push_back(grid ? std::optional{fog(*grid) ? *grid : GridSource{}} : std::nullopt);
            }
            contributions = contributions_of(entity, *code, *material, reads, drawn, lattice ? &*lattice : nullptr);
        }
        auto fill = lattice ? MakeInside(std::move(contributions), *lattice) : MakeFill(store, std::move(contributions), drawn, VelocityOf(store, named, grids));
        fill.Inputs = inputs;
        return fill;
    };
    std::vector<std::pair<state::Entity, MeshVolume>> changed;
    std::unordered_set<state::Entity> held;
    for (const auto [e, models] : r.view<const ModelsBuffer>().each()) {
        const auto *old = r.try_get<const MeshVolume>(e);
        const auto *record = models.InstanceCount && DrawsMesh(r, e) ? TryRecordOf(r, e) : nullptr;
        const bool mesh = record && !IsFog(*record);
        if (!record || (mesh && !find_fills && !(old && old->Inside))) continue;
        MeshVolume volume;
        for (uint32_t i = 0; i < models.InstanceCount; ++i)
            if (const auto key = FillKeyOf(r, *record, models.InstanceRange.Offset + i)) volume.Fills.try_emplace(*key);
        if (mesh) {
            if (volume.Fills.empty() || record->PointData.Count || !GetMesh(r, e).HasClosedSurface()) continue;
            if (old && old->Inside && !r.all_of<MeshLayoutDirty>(e)) volume.Inside = old->Inside;
            else {
                auto &box = volume.Inside.emplace();
                const auto &vertices = meshes.Arenas().Vertices;
                vertices.ForEach(record->Vertices, [&](ElementHandle, uint32_t address) {
                    const auto p = vertices.Get({address, 1u})[0].Position;
                    Include(box, {p, p});
                });
            }
            const auto extent = volume.Inside->Max - volume.Inside->Min;
            if (!(extent.x > 0.f && extent.y > 0.f && extent.z > 0.f)) continue;
        }
        held.insert(e);
        std::vector<GridSource> grids;
        std::vector<store::Hash128> contents;
        const auto named = mesh ? std::span<const VoxelGrid>{} : std::span{record->Grids};
        for (const auto &grid : named) {
            const auto *stored = FindGrid(std::as_const(store), grid.Content);
            if (stored && Empty(store.Lattices[stored->Lattice])) stored = nullptr;
            grids.push_back(stored ? SourceOf(store, grid) : GridSource{});
            contents.push_back(GridKey(grid));
        }
        const auto content = HashOf(contents);
        if (const auto shown = std::ranges::find_if(grids, [](const auto &g) { return g.Grid != InvalidOffset; }); shown != grids.end()) {
            if (old && old->Density.Inputs == content) volume.Density = old->Density;
            else {
                // The grid named density or else the first that holds numbers.
                std::optional<GridSource> density;
                for (const auto &[grid, source] : std::views::zip(named, grids)) {
                    if (source.Grid == InvalidOffset || store.Grids[source.Grid].Class == vdb::GridClass::LevelSet || store.Grids[source.Grid].Type == AttributeType::Vec3) continue;
                    if (!density || grid.Name == "density") density = source;
                }
                if (density) volume.Density = MakeFill(store, {{*density, {vec3{.2f}, vec3{.8f}}}}, {&*density, 1}, nullptr);
                volume.Density.Inputs = content;
            }
            volume.Lattice = store.Grids[shown->Grid].Lattice;
            volume.ObjectFromVoxel = ToAffine(shown->ObjectFromVoxel);
        } else if (!mesh) volume.Fills.clear();
        for (auto &[key, fill] : volume.Fills) {
            const auto *last = old && old->Fills.contains(key) ? &old->Fills.at(key) : nullptr;
            fill = fill_of(last, key, volume.Inside, named, grids, content);
        }
        if (old && old->Inside.has_value() == mesh && std::ranges::equal(old->Fills, volume.Fills, SameFill) && old->Density.Inputs == volume.Density.Inputs && old->Lattice == volume.Lattice) continue;
        changed.emplace_back(e, std::move(volume));
    }
    std::vector<state::Entity> removed;
    for (const auto [e, _] : r.view<const MeshVolume>().each())
        if (!held.contains(e)) removed.push_back(e);
    for (auto &[e, volume] : changed) {
        // The layout of a mesh doesn't depend on what fills it.
        if (!volume.Inside) r.emplace_or_replace<MeshLayoutDirty>(e);
        r.emplace_or_replace<MeshVolume>(e, std::move(volume));
    }
    for (const auto e : removed) r.remove<MeshVolume>(e);
    if (!changed.empty() || !removed.empty()) r.Resources.get<GpuSceneState>().OverlayJobsDirty = true;
    TrimVoxels(r);
}
} // namespace graph
