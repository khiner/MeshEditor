#include "object/ObjectOps.h"
#include "Profile.h"
#include "assets/MeshImport.h"
#include "project/Assets.h"
#include "scene/Instance.h"

#include "Path.h"
#include "armature/ArmatureComponents.h"
#include "assets/MaterialImport.h"
#include "audio/AudioSamples.h"
#include "graph/ItemGraph.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshCreate.h"
#include "object/PendingSync.h"
#include "physics/PhysicsTypes.h"
#include "render/GpuBufferOps.h"
#include "render/GpuSceneState.h"
#include "render/ObjectGeometry.h"
#include "scene/SceneGraph.h"
#include "scene/SceneGraphOps.h"
#include "viewport/ViewportEvents.h"

namespace {
void ClearRelationships(state::Registry &r, std::span<const state::Entity> entities) {
    const auto unlink = [&](state::Entity e) {
        for (const auto child : Children{&r, e} | std::ranges::to<std::vector>()) SetParent(r, child, state::Null);
        Unlink(r, e);
    };
    for (const auto e : entities) {
        unlink(e);
        if (const auto *arm = r.try_get<ArmatureObject>(e)) {
            for (const auto bone : arm->BoneEntities) unlink(bone);
        }
    }
}
} // namespace

void Destroy(state::Registry &r, state::Entity e) {
    Destroy(r, std::span{&e, 1u});
}

void Destroy(state::Registry &r, std::span<const state::Entity> entities) {
    if (entities.empty()) return;
    const profile::CpuScope scope{"DestroyObjects"};
    DestroyBlocksOf(r, entities);
    auto &pending = r.Resources.emplace<PendingObjectRemovals>();
    ClearRelationships(r, entities);
    std::vector<state::Entity> destroyed;
    destroyed.reserve(entities.size());
    for (const auto e : entities) {
        if (!r.valid(e)) continue;
        if (const auto *geometry = r.try_get<ObjectGeometry>(e)) {
            if (HasMesh(r, geometry->Entity) || DrawsMesh(r, geometry->Entity) || r.all_of<ObjectExtrasTag>(geometry->Entity)) pending.Buffers.emplace(geometry->Entity);
        }
        if (const auto *collider = r.try_get<const ColliderShape>(e); collider && r.valid(collider->MeshEntity)) pending.Buffers.emplace(collider->MeshEntity);
        const auto try_add_armature_data = [&](state::Entity data_entity) {
            if (r.valid(data_entity)) pending.Armatures.emplace(data_entity);
        };
        if (const auto *armature = r.try_get<ArmatureObject>(e)) try_add_armature_data(armature->Entity);
        if (const auto *armature_modifier = r.try_get<ArmatureModifier>(e)) try_add_armature_data(armature_modifier->ArmatureEntity);
        if (const auto *bone_attachment = r.try_get<BoneAttachment>(e)) try_add_armature_data(bone_attachment->ArmatureEntity);

        if (r.all_of<ArmatureObject>(e)) {
            const auto &arm = r.get<ArmatureObject>(e);
            destroyed.push_back(arm.JointEntity);
            for (const auto bone_entity : arm.BoneEntities) {
                const auto &joints = r.get<const BoneJointEntities>(bone_entity);
                destroyed.insert(destroyed.end(), {joints.Head, joints.Tail});
            }

            destroyed.append_range(arm.BoneEntities);
        }

        graph::RemoveSubgraphs(r, e);
        destroyed.push_back(e);
    }
    SortUnique(destroyed);
    const profile::CpuScope component_scope{"DestroyObjectComponents"};
    for (const auto [owner, links] : r.view<const LightLinks>(state::Stored).each()) {
        const auto removed = [&](const auto &rule) { return std::ranges::any_of(rule.first, [&](auto e) { return std::ranges::binary_search(destroyed, e); }); };
        if (std::ranges::any_of(links.Light.Rules, removed) || std::ranges::any_of(links.Shadow.Rules, removed))
            r.patch<LightLinks>(owner, [&](auto &changed) {
                std::erase_if(changed.Light.Rules, removed);
                std::erase_if(changed.Shadow.Rules, removed);
            });
    }
    // Recorded strikes are document entities owned by the object or placement being removed.
    const auto owners = destroyed.size();
    for (const auto &[id, hit] : r.view<const AudioStrike>().each())
        if (std::ranges::binary_search(std::span{destroyed}.first(owners), hit.Owner)) destroyed.push_back(id);
    r.destroy(destroyed);
}

void Reset(PendingObjectRemovals &pending, state::Registry &) { pending = {}; }
void Reset(PendingSlots &pending, state::Registry &) { pending = {}; }

void ProcessObjectRemovals(state::Registry &r) {
    auto *pending = r.Resources.find<PendingObjectRemovals>();
    if (!pending) return;
    const profile::CpuScope scope{"ProcessObjectRemovals"};
    while (!pending->Buffers.empty() || !pending->Armatures.empty() || !pending->Dependents.empty()) {
        auto &geometry = pending->Buffers, &armatures = pending->Armatures;
        for (const auto [_, drawn] : r.view<const ObjectGeometry>().each()) geometry.erase(drawn.Entity);
        for (const auto [_, collider] : r.view<const ColliderShape>().each()) geometry.erase(collider.MeshEntity);
        for (const auto [_, arm] : r.view<const ArmatureObject>().each()) armatures.erase(arm.Entity);
        for (const auto [_, modifier] : r.view<const ArmatureModifier>().each()) armatures.erase(modifier.ArmatureEntity);
        for (const auto [_, attachment] : r.view<const BoneAttachment>().each()) armatures.erase(attachment.ArmatureEntity);
        auto removed = std::exchange(pending->Dependents, {});
        removed.append_range(geometry);
        removed.append_range(armatures);
        geometry.clear();
        armatures.clear();
        SortUnique(removed);
        std::erase_if(removed, [&](state::Entity e) { return !r.valid(e); });
        r.destroy(removed);
    }
    // Removing pose state restores undeformed meshes for that armature.
    if (!pending->DeformRanges.empty()) {
        for (const auto [_, geometry, modifier] : r.view<const ObjectGeometry, const ArmatureModifier>().each()) {
            if (!r.valid(modifier.ArmatureObjectEntity) || !r.all_of<ArmaturePoseState>(modifier.ArmatureObjectEntity)) r.emplace_or_replace<MeshLayoutDirty>(geometry.Entity);
        }
    }
    auto &meshes = r.Resources.get<MeshStore>();
    auto &buffers = r.Resources.get<GpuBuffers>();
    meshes.Release(pending->StoreIds);
    FreeInstances(r, std::move(pending->InstanceRanges));
    buffers.ArmatureDeformBuffer.Release(std::move(pending->DeformRanges));
    buffers.MorphWeightBuffer.Release(std::move(pending->MorphRanges));
    buffers.BoundsReduceEntries.Release(std::move(pending->BoundsEntryRanges));
    buffers.NormalDeriveEntries.Release(std::move(pending->DeriveEntryRanges));
    buffers.PreludeTiles.Release(std::move(pending->PreludeTileRanges));
    meshes.ReleaseSoundVertices(std::move(pending->SoundVertexRanges));
    r.Resources.erase<PendingObjectRemovals>();
}

void ClearMeshes(state::Registry &r) {
    Destroy(r, SortedEntities(r.view<ObjectGeometry>(state::Exclude<SubElementOf>)));
}

std::expected<std::pair<state::Entity, state::Entity>, std::string> ImportMesh(state::Registry &r, const std::filesystem::path &path, const MeshObjectCreateInfo &info, bool deduplicate) {
    const auto stored_path = project::ResolveAsset(r, path);
    auto result = ReadMeshFile(stored_path);
    if (!result) return std::unexpected{result.error()};

    if (!result->Materials.empty()) {
        const auto imported = ImportObjPlyMaterials(r, result->Materials, stored_path);
        if (!imported) return std::unexpected{imported.error()};
        for (auto &material : result->Primitives.MaterialIndices) material = (*imported)[material];
    }

    auto created = CreateMesh(r, {.Data = std::move(result->Mesh), .Attrs = std::move(result->Attrs), .Primitives = std::move(result->Primitives), .Weld = deduplicate});
    const auto entities = ::AddMesh(r, created.StoreId, info);
    if (!created.AuthoredCornerNormals.empty()) r.emplace<AuthoredCornerNormals>(entities.first, std::move(created.AuthoredCornerNormals));
    r.emplace<Path>(entities.first, path);
    return entities;
}

void RequestImportMesh(state::Registry &r, std::filesystem::path path, MeshObjectCreateInfo info) {
    r.emplace_or_replace<PendingImportMesh>(state::Document, std::move(path), std::move(info));
}
