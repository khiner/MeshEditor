#include "render/MeshTopologyRepair.h"
#include "Profile.h"
#include "mesh/MeshTopologyEdit.h"
#include "metal/Dispatch.h"
#include "render/ClusterLodRepair.h"
#include "render/GpuSceneState.h"
#include "render/MeshletBoundsRefit.h"
#include "render/MeshletBuildGpu.h"
#include "render/MeshletOwners.h"
#include "render/MeshletPatchWork.h"
#include "render/MeshletStorage.h"
#include "render/SceneUpdates.h"
#include "state/Registry.h"

#include <map>

namespace {
void PushBlock(std::vector<uint32_t> &blocks, uint32_t handle, size_t first) {
    const auto block = handle / MeshElementBlockSize;
    if (blocks.size() == first || blocks.back() != block) blocks.push_back(block);
}
uint32_t UniqueTail(std::vector<uint32_t> &values, size_t first) {
    std::ranges::sort(values.begin() + first, values.end());
    values.erase(std::ranges::unique(values.begin() + first, values.end()).begin(), values.end());
    return uint32_t(values.size() - first);
}
std::vector<Range> HandleRuns(std::span<const uint32_t> sorted) {
    std::vector<Range> runs;
    for (const auto handle : sorted) AppendRange(runs, {handle, 1u});
    return runs;
}

struct OwnerFragments {
    MeshStore::Record *Owner;
    std::span<const MeshletPatchPartition> Partitions;
    std::span<const uint32_t> Retired{};
    uint32_t Topology{};
};

void AppendHandles(std::vector<uint32_t> &handles, std::span<const Range> runs) {
    for (const auto run : runs) handles.append_range(std::views::iota(run.Offset, run.Offset + run.Count));
}

// Return the clusters added for each owner's partitions.
// Their records are written when the chain is submitted.
std::vector<std::vector<Range>> BuildFragments(state::Registry &r, mtl::ComputeChain &chain, std::span<const OwnerFragments> owners, std::span<MeshletBuildSource> fresh = {}) {
    auto &meshes = r.Resources.get<MeshStore>();
    size_t fragment_count = 0u;
    for (const auto &owner : owners) fragment_count += owner.Partitions.size();
    std::vector<MeshStore::Record> fragments(fragment_count);
    try {
        std::vector<MeshletBuildSource> sources;
        sources.reserve(fragment_count + fresh.size());
        std::vector<std::vector<uint32_t>> blocks(owners.size());
        struct Seed {
            const MeshletPatchPartition *Partition;
            uint32_t Domain, Blocks;
        };
        std::vector<Seed> seeds;
        seeds.reserve(fragment_count);
        uint64_t seed_words = 0u;
        for (uint32_t o = 0u; o < owners.size(); ++o) {
            auto &owner = *owners[o].Owner;
            const auto topology = owners[o].Topology;
            const auto domain = meshes.WithRenderDomain(owner, topology, [](const auto &arena, ElementSetRef set) { return arena.HandleBound(set); });
            auto &owner_blocks = blocks[o];
            for (const auto &partition : owners[o].Partitions) {
                const auto first = owner_blocks.size();
                for (const auto element : partition.Elements) PushBlock(owner_blocks, element, first);
                const auto &seed = seeds.emplace_back(Seed{&partition, domain, topology == 0u ? UniqueTail(owner_blocks, first) : uint32_t(owner_blocks.size() - first)});
                seed_words += ElementWorkWords(domain, seed.Blocks);
                auto &fragment = fragments[sources.size()];
                fragment.StoreId = owner.StoreId;
                sources.push_back({.Destination = &fragment, .Topology = topology, .ElementCount = uint32_t(partition.Elements.size()), .Owner = &owner, .Primitive = partition.Primitive, .Group = partition.Group, .Near = partition.Near});
            }
            if (!std::ranges::is_sorted(owner_blocks)) SortUnique(owner_blocks);
        }
        sources.insert(sources.end(), fresh.begin(), fresh.end());
        chain.Scratch.ReserveAdditional(seed_words + MeshletBuildScratchWords(meshes, sources));
        for (uint32_t i = 0u; i < fragment_count; ++i) {
            sources[i].Elements = SeedElementWorkHandles(chain.Scratch, seeds[i].Domain, seeds[i].Partition->Elements, seeds[i].Blocks);
        }
        BuildGpuMeshlets(r, chain, sources);
        std::vector<std::vector<Range>> added(owners.size());
        std::vector<MeshletOwnersJob> owner_jobs;
        for (uint32_t o = 0u, first = 0u; o < owners.size(); ++o) {
            const auto &[owner, partitions, retired, topology] = owners[o];
            RetireMeshletOwners(r, *owner, retired, {});
            added[o] = AdoptMeshletFragments(r, *owner, topology, std::span{fragments}.subspan(first, partitions.size()), partitions, blocks[o], owner_jobs);
            first += uint32_t(partitions.size());
        }
        RecordMeshletOwners(r, chain, owner_jobs);
        return added;
    } catch (...) {
        std::vector<MeshStore::Record *> released;
        released.reserve(fragments.size());
        for (auto &fragment : fragments) released.push_back(&fragment);
        meshes.ReleaseRender(released);
        throw;
    }
}

// Appends the owner writes of the clusters that keep elements to `owner_jobs` and their bounds refits to `bounds`.
// Return the retired clusters.
std::vector<uint32_t> RepairElementMeshletDeletion(state::Registry &r, BufferArena<uint32_t> &scratch, MeshStore::Record &owner, uint32_t topology, std::span<const uint32_t> elements, std::vector<MeshletOwnersJob> &owner_jobs, std::vector<MeshletBoundsRefitJob> &bounds) {
    const profile::CpuScope scope{"ElementMeshletDeletion"};
    auto &meshes = r.Resources.get<MeshStore>();
    auto &render = meshes.Render();
    const auto endpoints = topology == 1u ? 2u : 1u;
    const auto entries = meshes.WithRenderDomain(owner, topology, [](const auto &arena, ElementSetRef set) { return arena.Entries(set); });
    const auto owners = render.ElementMeshlets[topology].View(owner.ElementMeshlets[topology]);
    std::vector<uint32_t> clusters;
    for (const auto element : elements) clusters.push_back(owners[element]);
    SortUnique(clusters);
    const auto address = [&](uint32_t cluster) { return render.Meshlets.Address(owner.MeshletData, ElementHandle{cluster}).Value(); };
    RetireMeshletOwners(r, owner, clusters, elements);
    std::vector<uint32_t> kept, kept_addresses, empty, kept_blocks;
    std::vector<Range> id_tails, corner_tails;
    for (const auto cluster : clusters) {
        auto record = render.Meshlets.Get({address(cluster), 1u})[0];
        const auto ids = render.MeshletTriangleIds.GetMutable({owner.MeshletTriangles.Values.Offset + record.TriangleOffset, record.TriangleCount});
        const auto references = render.MeshletVertexCorners.GetMutable({owner.MeshletVertices.Values.Offset + record.VertexOffset, record.VertexCount});
        uint32_t count = 0u;
        for (uint32_t n = 0u; n < record.TriangleCount; ++n) {
            // An id whose block left the record's table identifies an erased element.
            const auto id = ids[n], local = id / MeshElementBlockSize;
            if (local >= entries.size() || entries[local] == InvalidOffset || std::ranges::binary_search(elements, id)) continue;
            ids[count] = id;
            for (uint32_t c = 0u; c < endpoints; ++c) references[count * endpoints + c] = references[n * endpoints + c];
            kept_blocks.push_back(local);
            ++count;
        }
        render.Primitives.GetMutable({render.Primitives.Address(owner.PrimitiveData, ElementHandle{record.Primitive}).Value(), 1u})[0].TriangleCount -= record.TriangleCount - count;
        if (!count) {
            empty.push_back(cluster);
            continue;
        }
        id_tails.push_back({record.TriangleOffset + count, record.TriangleCount - count});
        corner_tails.push_back({record.VertexOffset + count * endpoints, (record.TriangleCount - count) * endpoints});
        record.TriangleCount = count;
        record.VertexCount = count * endpoints;
        render.Meshlets.GetMutable({address(cluster), 1u})[0] = record;
        kept.push_back(cluster);
        kept_addresses.push_back(address(cluster));
    }
    meshes.ReleasePayloadRuns(owner, RenderPayload::TriangleIds, std::move(id_tails));
    meshes.ReleasePayloadRuns(owner, RenderPayload::VertexCorners, std::move(corner_tails));
    SortUnique(kept_blocks);
    std::ranges::sort(kept_addresses);
    PrepareMeshletOwners(r, owner, topology, HandleRuns(kept), kept_blocks, owner_jobs);
    if (!kept.empty()) bounds.push_back({&owner, &scratch, SeedElementWorkHandles(scratch, render.Meshlets.Capacity(), kept_addresses)});
    RetireMeshletStorage(r, owner, empty);
    if (empty.empty()) ++owner.MeshletRevision;
    return empty;
}
} // namespace

void RepairElementMeshlets(state::Registry &r, mtl::ComputeChain &chain, std::span<const ElementMeshletRepair> repairs) {
    auto &meshes = r.Resources.get<MeshStore>();
    const auto &a = meshes.Arenas();
    std::vector<std::vector<MeshletPatchPartition>> partitions(repairs.size());
    std::vector<OwnerFragments> additions;
    std::vector<LodNodeChange> changes;
    std::vector<MeshletOwnersJob> owner_jobs;
    std::vector<MeshletBoundsRefitJob> bounds;
    for (uint32_t i = 0u; i < repairs.size(); ++i) {
        auto &owner = meshes.WriteRecord(repairs[i].StoreId);
        const auto store_id = owner.StoreId, topology = repairs[i].Topology;
        const bool lines = topology == 1u;
        const auto domain = lines ? MeshStore::ElementDomain::Edge : MeshStore::ElementDomain::Vertex;
        const auto halfedge = [&](uint32_t h) { return meshes.HandleAddress(store_id, MeshStore::ElementDomain::Halfedge, ElementHandle{h}).Value(); };
        const auto &added = repairs[i].Added, &removed = repairs[i].Removed;
        if (!removed.empty()) changes.push_back({store_id, RepairElementMeshletDeletion(r, chain.Scratch, owner, topology, removed, owner_jobs, bounds)});
        if (added.empty()) continue;
        // A line draws with the primitive of its first endpoint, where its first halfedge starts.
        const auto primitives = a.VertexPrimitives.View(owner.VertexPrimitives);
        const auto material_of = [&](uint32_t element) {
            const auto vertex = lines ? a.FaceCorners.Get({halfedge(a.OppositeHalfedges.Get({halfedge(a.EdgeHalfedges.Get({meshes.HandleAddress(store_id, domain, ElementHandle{element}).Value(), 1u})[0]), 1u})[0]), 1u})[0] : element;
            return primitives.GetOr(vertex);
        };
        std::map<uint32_t, std::vector<uint32_t>> by_material;
        for (const auto element : added) by_material[material_of(element)].push_back(element);
        auto &owner_partitions = partitions[i];
        owner_partitions.reserve(by_material.size());
        for (auto &[material, members] : by_material) {
            const auto primitive = EnsureMeshletPrimitive(r, owner, material, topology);
            owner_partitions.push_back({.Primitive = primitive, .Elements = std::move(members)});
        }
        additions.push_back({&owner, owner_partitions, {}, topology});
    }
    RecordMeshletOwners(r, chain, owner_jobs);
    RefitCanonicalMeshletBounds(r, chain, bounds);
    if (!additions.empty()) {
        const auto added = BuildFragments(r, chain, additions);
        for (uint32_t o = 0u; o < additions.size(); ++o) AppendHandles(changes.emplace_back(LodNodeChange{.StoreId = additions[o].Owner->StoreId}).Meshlets, added[o]);
    }
    RefitLodNodes(r, chain, changes);
}

namespace {
struct TriangleRepair {
    state::Entity Entity;
    MeshletPatchInput Input;
};

void RepairTriangleRender(state::Registry &r, mtl::ComputeChain &chain, std::span<const TriangleRepair> repairs, std::span<MeshletBuildSource> fresh) {
    const profile::CpuScope scope{"TriangleRenderRepair"};
    auto &meshes = r.Resources.get<MeshStore>();
    std::vector<const TriangleRepair *> repaired;
    std::vector<MeshletPatch> patches;
    for (const auto &repair : repairs) {
        auto patch = PlanMeshletPatch(r, EditRecordOf(r, repair.Entity), chain.Scratch, repair.Input);
        if (repair.Input.Clusters.empty() && patch.Partitions.empty()) continue;
        profile::RecordCounter("EditTouchedMeshlets", repair.Input.Clusters.size());
        profile::RecordCounter("EditPatchPartitions", patch.Partitions.size());
        repaired.push_back(&repair);
        patches.push_back(std::move(patch));
    }
    if (patches.empty()) return BuildGpuMeshlets(r, chain, fresh);
    std::vector<OwnerFragments> owners;
    owners.reserve(patches.size());
    for (uint32_t i = 0u; i < patches.size(); ++i) owners.push_back({&EditRecordOf(r, repaired[i]->Entity), patches[i].Partitions, repaired[i]->Input.Clusters});
    const auto added = BuildFragments(r, chain, owners, fresh);
    std::vector<ClusterGroupSeeds> seeds;
    seeds.reserve(patches.size());
    for (uint32_t i = 0u; i < patches.size(); ++i) seeds.push_back({repaired[i]->Entity, patches[i].Groups});
    auto changes = InvalidateClusterGroups(r, seeds);
    for (uint32_t i = 0u; i < patches.size(); ++i) {
        auto &owner = *owners[i].Owner;
        const auto clusters = repaired[i]->Input.Clusters;
        r.emplace_or_replace<ClusterLodDemand>(repaired[i]->Entity);
        ReplaceGroupClusters(meshes, owner, patches[i], clusters, added[i]);
        RetireMeshletStorage(r, owner, clusters);
        changes[i].Meshlets.append_range(clusters);
        const auto before = changes[i].Meshlets.size();
        AppendHandles(changes[i].Meshlets, added[i]);
        profile::RecordCounter("TopologyAddedMeshlets", changes[i].Meshlets.size() - before);
    }
    RefitLodNodes(r, chain, changes);
    chain.Submit();
}
} // namespace

void RepairTopologyRender(state::Registry &r, mtl::ComputeChain &chain, std::span<const std::pair<state::Entity, const MeshTopologyEdit *>> edits, std::span<MeshletBuildSource> fresh) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    std::vector<TriangleRepair> repairs;
    std::vector<std::vector<uint32_t>> clusters(edits.size()), sources(edits.size());
    std::vector<Range> added(edits.size());
    for (uint32_t i = 0u; const auto &[entity, topology] : edits) {
        const auto &record = meshes.Get(topology->StoreId);
        // Retain meshlets with unchanged uniform keys unless the edit retired a representative corner.
        const bool stable_keys = topology->Op == MeshTopologyOp::ExtrudeVertices || topology->Op == MeshTopologyOp::DeleteLoose ||
            (topology->Op == MeshTopologyOp::AddPrimitives && !topology->AddedTriangleCount) ||
            ((topology->Op == MeshTopologyOp::InsetRegion || topology->Op == MeshTopologyOp::InsetIndividual || TopologyClassifiesEdges(topology->Op)) &&
             !(record.CornerAttributes & MeshAttributeBit_Normal) &&
             topology->OriginalClassMode == record.Classification &&
             record.Classification != uint32_t(CornerClassMode::Mixed));
        clusters[i] = ChangedClusters(r, record, chain.Scratch, topology->ChangedTriangles.Triangles, topology->Output->Replaced[1], topology->Output->Replaced[0], stable_keys);
        const auto owners = meshes.Render().ElementMeshlets[0].View(record.ElementMeshlets[0]);
        for (const auto source : chain.Scratch.Get(topology->SourceTriangles)) sources[i].push_back(source == InvalidOffset ? InvalidOffset : owners[source]);
        added[i] = {topology->FirstTriangle, topology->AddedTriangleCount};
        repairs.push_back({entity, {.Clusters = clusters[i], .Removed = topology->Output->Replaced[1], .Added = std::span{&added[i], 1u}, .Sources = sources[i]}});
        ++i;
    }
    RepairTriangleRender(r, chain, repairs, fresh);
}

bool RetiresEveryCluster(state::Registry &r, const MeshTopologyEdit &edit) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &record = meshes.Get(edit.StoreId);
    // Fewer changed triangles than finest clusters leave a cluster live.
    if (!record.Level0Count || edit.ChangedTriangles.Count < record.Level0Count || edit.ChangedTriangles.Triangles.Storage.Slot == InvalidSlot) return false;
    const auto owners = meshes.Render().ElementMeshlets[0].View(record.ElementMeshlets[0]);
    IndexMarks clusters;
    uint32_t count = 0u;
    ForEachWorkElement(edit.Chain.Scratch, edit.ChangedTriangles.Triangles, [&](uint32_t triangle) {
        if (const auto owner = owners[triangle]; owner != InvalidOffset) count += clusters.Mark(owner);
    });
    return count == record.Level0Count;
}

void AccumulateTriangleEdits(state::Registry &r, AccumulatedTriangleEdits &edits, const MeshTopologyEdit &edit) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &storage = edit.Chain.Scratch;
    // Retain render owners of existing triangles until edit completion and assign new owners during repair.
    const auto owners = meshes.Render().ElementMeshlets[0].View(meshes.Get(edit.StoreId).ElementMeshlets[0]);
    const auto first = edit.FirstTriangle, end = first + edit.AddedTriangleCount;
    const auto grow = [](std::vector<uint32_t> &words, uint32_t bound) {
        const auto size = (bound + MeshElementBlockSize - 1u) / MeshElementBlockSize * MeshElementBlockWords;
        if (words.size() < size) words.resize(size);
    };
    grow(edits.Emitted, end);
    if (edits.Sources.size() < end) edits.Sources.resize(end);
    const auto emitted = [&](uint32_t triangle) { return triangle / 32u < edits.Emitted.size() && (edits.Emitted[triangle / 32u] >> (triangle % 32u) & 1u); };
    const auto sources = storage.Get(edit.SourceTriangles);
    for (auto t = first; t < end; ++t) {
        const auto source = sources[t - first];
        edits.Sources[t] = source == InvalidOffset ? InvalidOffset : emitted(source) ? edits.Sources[source] :
                                                                                       owners[source];
    }
    if (edit.ChangedTriangles.Triangles.Storage.Slot != InvalidSlot) {
        ForEachWorkElement(storage, edit.ChangedTriangles.Triangles, [&](uint32_t triangle) {
            if (!emitted(triangle)) edits.ClusterCount += edits.Clusters.Mark(owners[triangle]);
        });
    }
    ForEachWorkBlock(storage, edit.Output->Replaced[1], [&](uint32_t block, auto masks) {
        grow(edits.Removed, (block + 1u) * MeshElementBlockSize);
        grow(edits.Emitted, (block + 1u) * MeshElementBlockSize);
        for (uint32_t w = 0u; w < MeshElementBlockWords; ++w) {
            auto &emitted_word = edits.Emitted[block * MeshElementBlockWords + w];
            edits.Removed[block * MeshElementBlockWords + w] |= masks[w] & ~emitted_word;
            emitted_word &= ~masks[w];
        }
    });
    for (auto t = first; t < end; ++t) edits.Emitted[t / 32u] |= 1u << (t % 32u);
}

void AccumulateChangedTriangles(state::Registry &r, AccumulatedTriangleEdits &edits, uint32_t store_id, const BufferArena<uint32_t> &storage, ElementWork triangles) {
    if (triangles.Storage.Slot == InvalidSlot) return;
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto owners = meshes.Render().ElementMeshlets[0].View(meshes.Get(store_id).ElementMeshlets[0]);
    ForEachWorkElement(storage, triangles, [&](uint32_t triangle) {
        if (triangle / 32u < edits.Emitted.size() && (edits.Emitted[triangle / 32u] >> (triangle % 32u) & 1u)) return;
        edits.ClusterCount += edits.Clusters.Mark(owners[triangle]);
    });
}

void RepairTopologyRender(state::Registry &r, mtl::ComputeChain &chain, std::span<const std::pair<state::Entity, const AccumulatedTriangleEdits *>> accumulated) {
    std::vector<std::vector<uint32_t>> clusters, sources;
    std::vector<std::vector<Range>> added;
    clusters.reserve(accumulated.size());
    sources.reserve(accumulated.size());
    added.reserve(accumulated.size());
    std::vector<TriangleRepair> repairs;
    for (const auto &[entity, edits] : accumulated) {
        const auto emitted = SetBitHandles(edits->Emitted);
        auto &own = sources.emplace_back();
        for (const auto t : emitted) own.push_back(edits->Sources[t]);
        repairs.push_back({entity, {.Clusters = clusters.emplace_back(edits->Clusters.Ascending()), .Removed = SeedElementWorkWords(chain.Scratch, edits->Removed), .Added = added.emplace_back(HandleRuns(emitted)), .Sources = own}});
    }
    RepairTriangleRender(r, chain, repairs, {});
}

void RepairFaceRender(state::Registry &r, mtl::ComputeChain &chain, std::span<const std::pair<state::Entity, FaceTriangles>> changes) {
    std::vector<TriangleRepair> repairs;
    std::vector<state::Entity> entities;
    std::vector<std::vector<uint32_t>> clusters;
    clusters.reserve(changes.size());
    for (const auto &[entity, changed] : changes) {
        if (!changed.Count) continue;
        const auto &owner = RecordOf(r, entity);
        if (owner.ExtrasFaces.Count || !owner.PrimitiveData) throw std::invalid_argument("Local face repair requires published render ownership.");
        RefreshMeshBinding(r, owner.StoreId);
        repairs.push_back({entity, {.Clusters = clusters.emplace_back(ChangedClusters(r, owner, chain.Scratch, changed.Triangles, {}, {}, false))}});
        entities.push_back(entity);
    }
    if (repairs.empty()) return;
    RepairTriangleRender(r, chain, repairs, {});
    RepointMeshInstances(r, entities);
}
