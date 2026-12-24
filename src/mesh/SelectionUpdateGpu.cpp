#include "mesh/MeshStore.h"

#include "Profile.h"
#include "mesh/MeshPipelines.h"
#include "mesh/ScratchChunks.h"
#include "metal/Dispatch.h"

namespace {
// Seeds and marks cover the selection domains, then halfedges.
constexpr std::array SeedDomains{MeshStore::ElementDomain::Vertex, MeshStore::ElementDomain::Edge, MeshStore::ElementDomain::Face, MeshStore::ElementDomain::Halfedge};
std::array<std::span<const uint32_t>, 4> SeedWords(const MeshStore &meshes, uint32_t id) {
    std::array<std::span<const uint32_t>, 4> words;
    for (uint32_t d = 0u; d < words.size(); ++d) words[d] = WithDomain(meshes.Arenas(), SeedDomains[d], [&](const auto &arena) { return arena.LiveWords(DomainRange(meshes.Get(id), SeedDomains[d])); });
    return words;
}
// A vertex fan visits at most one face and two edges per incoming corner.
uint64_t MarkBound(const MeshStore &meshes, const MeshStore::SelectionUpdate &update) {
    const auto live = SeedWords(meshes, update.StoreId);
    const auto fans = meshes.GetHandleValues(update.StoreId, MeshStore::ElementDomain::Vertex, meshes.Arenas().VertexCorners);
    const auto faces = meshes.GetHandleValues(update.StoreId, MeshStore::ElementDomain::Face, meshes.Arenas().FaceRanges);
    uint64_t bound = 0u;
    for (const auto &seed : update.Seeds) {
        bound += seed.Domain != SelectionHalfedgeDomain;
        const auto seeded = seed.Bits & live[seed.Domain][seed.Word];
        if (seed.Domain == 1u || seed.Domain == SelectionHalfedgeDomain) {
            bound += uint64_t(std::popcount(seeded)) * (seed.Domain == 1u ? 4u : 3u);
        } else {
            for (auto bits = seeded; bits; bits &= bits - 1u) {
                const auto handle = seed.Word * 32u + uint32_t(std::countr_zero(bits));
                bound += seed.Domain == 0u ? 3ull * fans[handle].y : 2ull * (faces[handle].y - faces[handle].x);
            }
        }
    }
    return bound;
}
std::array<Range, 3> SelectionBlocks(const MeshStore::Record &record) { return {record.Vertices.Blocks.Values, record.EdgeData.Blocks.Values, record.FaceData.Blocks.Values}; }
} // namespace

void MeshStore::UpdateSelectionTrees(uint32_t id, const std::array<std::vector<uint32_t>, 3> &changed) {
    const auto blocks = SelectionBlocks(Records.at(id));
    const std::array leaves{&Buffers.VertexAggregates, &Buffers.EdgeAggregates, &Buffers.FaceAggregates};
    for (uint32_t d = 0u; d < 3u; ++d) Buffers.SelectionTrees.Update(3u * id + d, changed[d], leaves[d]->Get(blocks[d]));
}

void MeshStore::UpdateSelection(state::Registry &r, mtl::ComputeChain &chain, std::span<const SelectionUpdate> updates) {
    if (updates.empty()) return;
    static constexpr char Updates{};
    chain.Gather(&Updates, std::vector(updates.begin(), updates.end()), 0u, [this, &r, &chain](std::vector<SelectionUpdate> gathered) { RecordSelectionUpdate(r, chain, std::move(gathered)); });
}

void MeshStore::RecordSelectionUpdate(state::Registry &r, mtl::ComputeChain &chain, std::vector<SelectionUpdate> updates) {
    const profile::CpuScope scope{"UpdateSelection"};
    const auto &pipelines = GetMeshPipelines(r);
    std::vector<SelectionMeshUpdate> meshes;
    std::vector<uint32_t> ids;
    meshes.reserve(updates.size());
    ids.reserve(updates.size());
    uint64_t seed_count = 0u, entry_bound = 0u;
    for (auto &update : updates) {
        const auto &record = Records.at(update.StoreId);
        const auto held = SelectionBlocks(record);
        // Erased elements can leave listed blocks past the mesh's blocks in use.
        for (uint32_t d = 0u; d < 3u; ++d) std::erase_if(update.Blocks[d], [&](uint32_t block) { return block >= held[d].Count; });
        std::erase_if(update.Seeds, [&](const SelectionSeed &seed) { return seed.Word / MeshElementBlockWords >= (seed.Domain == SelectionHalfedgeDomain ? record.FaceCorners.Blocks.Values.Count : held[seed.Domain].Count); });
        meshes.emplace_back(SelectionMeshUpdate{
            .Connectivity = GetConnectivityRef(update.StoreId),
            .FaceCount = record.FaceData.Count,
            .Source = update.Source == Element::None ? InvalidOffset : SelectionIndexOf(update.Source),
            .Masks = {MaskBinding({&Buffers.VertexSelection, held[0].Offset}), MaskBinding({&Buffers.EdgeSelection, held[1].Offset}), MaskBinding({&Buffers.FaceSelection, held[2].Offset})},
        });
        ids.emplace_back(update.StoreId);
        seed_count += update.Seeds.size();
        const auto owned = uint64_t(held[0].Count) + held[1].Count + held[2].Count;
        entry_bound += std::min(owned, MarkBound(*this, update)) + update.Blocks[0].size() + update.Blocks[1].size() + update.Blocks[2].size();
    }
    const auto dirty_words = std::bit_ceil(std::max(2ull, 2ull * entry_bound));
    constexpr uint32_t MeshWords = sizeof(SelectionMeshUpdate) / sizeof(uint32_t);
    if (dirty_words + meshes.size() * MeshWords + seed_count * 4u + 3u + (2u + MeshElementBlockWords) * entry_bound >= InvalidOffset) {
        throw std::length_error("Selection update workspace exceeds canonical addressing.");
    }
    const Range mesh_range{uint32_t(dirty_words), uint32_t(meshes.size() * MeshWords)};
    const Range seed_range{mesh_range.Offset + mesh_range.Count, uint32_t(seed_count * 3u)};
    const Range seed_updates{seed_range.Offset + seed_range.Count, uint32_t(seed_count)};
    const Range list_range{seed_updates.Offset + seed_updates.Count, uint32_t(3u + 2u * entry_bound)};
    // Copy staged GPU masks on the host to capture Persistent pages.
    const bool derives = std::ranges::any_of(meshes, [](const SelectionMeshUpdate &mesh) { return mesh.Source != InvalidOffset; });
    const Range staged_range{list_range.Offset + list_range.Count, derives ? uint32_t(MeshElementBlockWords * entry_bound) : 0u};
    const auto work_words = uint64_t(staged_range.Offset + staged_range.Count);
    const auto work = std::make_shared<mtl::Buffer>(BufferContext(), work_words * sizeof(uint32_t), mtl::BufferLifetime::Workspace);
    profile::RecordCounter("SelectionWorkspaceBytes", work_words * sizeof(uint32_t));
    {
        const auto words = work->SetCount<uint32_t>(uint32_t(work_words));
        std::ranges::copy(std::as_bytes(std::span{meshes}), std::as_writable_bytes(words.subspan(mesh_range.Offset, mesh_range.Count)).begin());
        auto seeds = std::as_writable_bytes(words.subspan(seed_range.Offset, seed_range.Count)).begin();
        auto owners = words.subspan(seed_updates.Offset, seed_updates.Count).begin();
        const auto list = words.subspan(list_range.Offset, list_range.Count);
        const auto dirty = words.first(dirty_words);
        uint32_t count = 0u;
        for (uint32_t u = 0u; u < updates.size(); ++u) {
            seeds = std::ranges::copy(std::as_bytes(std::span{updates[u].Seeds}), seeds).out;
            owners = std::fill_n(owners, updates[u].Seeds.size(), u);
        }
        for (uint32_t u = 0u; u < updates.size(); ++u) {
            const auto held = SelectionBlocks(Records[updates[u].StoreId]);
            for (uint32_t d = 0u; d < 3u; ++d) {
                for (const auto block : updates[u].Blocks[d]) {
                    const auto entry = (d << 30u) | (held[d].Offset + block), key = entry + 1u;
                    auto slot = HashMix(key) & uint32_t(dirty_words - 1u);
                    while (dirty[slot] && dirty[slot] != key) slot = (slot + 1u) & uint32_t(dirty_words - 1u);
                    if (dirty[slot] == key) continue;
                    dirty[slot] = key;
                    list[3u + 2u * count] = entry;
                    list[4u + 2u * count++] = u;
                }
            }
        }
        std::ranges::copy(std::array{count, 1u, 1u}, list.begin());
    }
    const SelectionUpdatePushConstants pc{
        .VerticesSlot = Buffers.Vertices.Buffer.Slot,
        .Live = {Buffers.Vertices.Live.Buffer.Slot, Buffers.EdgeHalfedges.Live.Buffer.Slot, Buffers.FaceTriangles.Live.Buffer.Slot, Buffers.FaceCorners.Live.Buffer.Slot},
        .Leaves = {Buffers.VertexAggregates.Buffer.Slot, Buffers.EdgeAggregates.Buffer.Slot, Buffers.FaceAggregates.Buffer.Slot},
        .Hidden = {Buffers.VertexHidden.Buffer.Slot, Buffers.EdgeHidden.Buffer.Slot, Buffers.FaceHidden.Buffer.Slot},
        .DirtyMask = uint32_t(dirty_words - 1u),
        .WorkSlot = work->Slot,
        .Updates = mesh_range.Offset,
        .Seeds = seed_range.Offset,
        .SeedUpdates = seed_updates.Offset,
        .List = list_range.Offset,
        .SeedCount = uint32_t(seed_count),
        .Staged = derives ? staged_range.Offset : InvalidOffset,
    };
    {
        const profile::CpuScope mark_scope{"SelectionMark"};
        chain.Groups(pipelines[MeshPass::MarkSelectionNeighbors], pc, TileCount(seed_count * 32u, TileElements));
    }
    const profile::CpuScope update_scope{"SelectionUpdateBlocks"};
    chain.Indirect(pipelines[MeshPass::UpdateSelectionBlocks], pc, *work, uint64_t(list_range.Offset) * sizeof(uint32_t));
    chain.AfterSubmit([this, work, list_range, staged_range, meshes = std::move(meshes), ids = std::move(ids)] {
        const profile::CpuScope scope{"SelectionIndexUpdate"};
        const auto list = work->GetSpan<uint32_t>(list_range);
        profile::RecordCounter("SelectionUpdatedBlocks", list[0]);
        const auto staged = work->GetSpan<uint32_t>(staged_range);
        std::vector<std::array<std::vector<uint32_t>, 3>> blocks(meshes.size());
        std::vector<std::array<std::vector<std::pair<uint32_t, uint32_t>>, 3>> derived(meshes.size()); // (block, list entry)
        for (uint32_t i = 0u; i < list[0]; ++i) {
            const auto entry = list[3u + 2u * i], u = list[4u + 2u * i], d = entry >> 30u;
            const auto block = (entry & ((1u << 30u) - 1u)) - SelectionBlocks(Records[ids[u]])[d].Offset;
            blocks[u][d].push_back(block);
            if (meshes[u].Source != InvalidOffset && d != meshes[u].Source) derived[u][d].emplace_back(block, i);
        }
        for (uint32_t u = 0u; u < meshes.size(); ++u) {
            for (uint32_t d = 0u; d < 3u; ++d) {
                if (derived[u][d].empty()) continue;
                std::ranges::sort(derived[u][d]);
                auto next = derived[u][d].begin();
                EditSelectionBlocks(ids[u], SelectionElements[d], derived[u][d] | std::views::keys | std::ranges::to<std::vector>(), [&](uint32_t, auto &words) {
                    std::ranges::copy(staged.subspan((next++)->second * MeshElementBlockWords, MeshElementBlockWords), words.begin());
                });
            }
        }
        for (uint32_t i = 0u; i < meshes.size(); ++i) UpdateSelectionTrees(ids[i], blocks[i]);
    });
}

void MeshStore::DeriveSelectionMasks(state::Registry &r, mtl::ComputeChain &chain, uint32_t id, const GeometryMasks &masks, Element source) const {
    const auto &record = Records.at(id);
    const auto source_index = SelectionIndexOf(source);
    // Pack the domain in the upper two bits of each block entry.
    struct MeshEntries {
        SelectionMeshUpdate Mesh;
        std::vector<uint32_t> Entries;
    };
    MeshEntries derived{.Mesh = {
                            .Connectivity = GetConnectivityRef(id),
                            .FaceCount = record.FaceData.Count,
                            .Source = source_index,
                            .Masks = {MaskBinding(masks.Vertices), MaskBinding(masks.Edges), MaskBinding(masks.Faces)},
                        }};
    for (uint32_t d = 0u; d < 3u; ++d) {
        const auto held = SelectionBlocks(record)[d];
        for (uint32_t b = 0u; d != source_index && b < held.Count; ++b) derived.Entries.push_back((d << 30u) | (held.Offset + b));
    }
    if (derived.Entries.empty()) return;
    // Dispatch one threadgroup per entry across lanes.
    const auto &pipeline = GetMeshPipelines(r)[MeshPass::UpdateSelectionBlocks];
    // Reserve three list header words plus a record and two words per entry for each update.
    const auto words = sizeof(SelectionMeshUpdate) / sizeof(uint32_t) + 2u * derived.Entries.size() + 3u;
    chain.Gather(&pipeline, std::vector{std::move(derived)}, words, [this, &chain, &pipeline](std::vector<MeshEntries> gathered) {
        std::vector<SelectionMeshUpdate> meshes;
        std::vector<uint32_t> list{0u, 1u, 1u};
        for (const auto &update : gathered) {
            meshes.push_back(update.Mesh);
            for (const auto entry : update.Entries) list.insert(list.end(), {entry, uint32_t(meshes.size() - 1u)});
        }
        const auto count = list[0] = uint32_t(list.size() - 3u) / 2u;
        const auto updates = chain.Upload(std::as_bytes(std::span{meshes}));
        const auto entries = chain.Upload(std::as_bytes(std::span{list}));
        const SelectionUpdatePushConstants pc{
            .VerticesSlot = Buffers.Vertices.Buffer.Slot,
            .Live = {Buffers.Vertices.Live.Buffer.Slot, Buffers.EdgeHalfedges.Live.Buffer.Slot, Buffers.FaceTriangles.Live.Buffer.Slot, Buffers.FaceCorners.Live.Buffer.Slot},
            .Leaves = {InvalidSlot, InvalidSlot, InvalidSlot},
            .Hidden = {InvalidSlot, InvalidSlot, InvalidSlot},
            .WorkSlot = updates.Slot,
            .Updates = updates.Offset,
            .List = entries.Offset,
        };
        chain.Groups(pipeline, pc, count);
    });
}

void MeshStore::ReconcileSelection(state::Registry &r, mtl::ComputeChain &chain, std::span<const Change> changes) {
    std::vector<SelectionUpdate> updates;
    for (const auto &change : changes) {
        const auto id = change.StoreId;
        if (id >= Records.size() || !Records[id].Alive || !Records[id].SelectionSummary.Count) {
            Buffers.SelectionTrees.Release(std::span{&id, 1u});
            continue;
        }
        auto &update = updates.emplace_back(SelectionUpdate{.StoreId = id});
        std::ranges::copy(std::span{change.Blocks}.first(3u), update.Blocks.begin());
        // Update restored blocks absent from the tree.
        for (uint32_t d = 0u; d < 3u; ++d) {
            for (auto block = Buffers.SelectionTrees.LeafCount(3u * id + d); block < SelectionBlocks(Records[id])[d].Count; ++block) update.Blocks[d].push_back(block);
        }
        // Update the bounds of faces whose vertices moved or whose corners changed.
        for (const auto d : {0u, SelectionHalfedgeDomain}) {
            for (const auto block : change.Blocks[d]) {
                for (uint32_t w = 0u; w < MeshElementBlockWords; ++w) update.Seeds.push_back({d, block * MeshElementBlockWords + w, ~0u});
            }
        }
    }
    UpdateSelection(r, chain, updates);
}

void MeshStore::RebuildSelectionIndex(std::span<const uint32_t> ids) {
    Buffers.SelectionTrees.Release(ids);
    for (const auto id : ids) UpdateSelectionTrees(id, {});
}

Range MeshStore::GatherSelectedElements(state::Registry &r, mtl::ComputeChain &chain, uint32_t id, Element element, BufferArena<uint32_t> &output) const {
    const auto selection = GetSelectedElements(id, element);
    std::vector<uint32_t> blocks;
    const auto count = selection.ForEachBlock([&](uint32_t block, uint32_t before) {
        blocks.push_back(block);
        blocks.push_back(before);
    });
    const auto handles = output.Allocate(count);
    if (!count) return handles;
    const auto range = chain.Scratch.Allocate(blocks);
    const SelectionGatherPushConstants pc{
        .Blocks = {chain.Scratch.Buffer.Slot, range.Offset},
        .Output = {output.Buffer.Slot, handles.Offset},
        .MaskSlot = GetSelectionSlot(element),
        .Base = SelectionBlocks(Records.at(id))[SelectionIndexOf(element)].Offset * MeshElementBlockSize,
        .Count = uint32_t(blocks.size() / 2u),
    };
    chain.Groups(GetMeshPipelines(r)[MeshPass::GatherSelectedElements], pc, pc.Count);
    return handles;
}
