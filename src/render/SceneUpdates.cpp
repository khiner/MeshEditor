#include "render/SceneUpdates.h"
#include "Parallel.h"
#include "Profile.h"
#include "SortUnique.h"
#include "armature/ArmatureComponents.h"
#include "gpu/LightRecord.h"
#include "graph/MaterialGraphs.h"
#include "mesh/MeshChanges.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshStores.h"
#include "object/PendingSync.h"
#include "render/ClusterLodRepair.h"
#include "render/GpuBufferOps.h"
#include "render/GpuBuffers.h"
#include "render/GpuSceneState.h"
#include "render/LodNodeEdit.h"
#include "render/MaterialComponents.h"
#include "render/MaterialLodAttributes.h"
#include "render/MaterialPatterns.h"
#include "render/MaterialTextureSchema.h"
#include "render/MeshletBuild.h"
#include "render/MeshletBuildGpu.h"
#include "render/ObjectGeometry.h"
#include "render/RenderChanges.h"
#include "render/RenderStores.h"
#include "scene/Entity.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionState.h"
#include "viewport/InteractionComponents.h"
#include "viewport/Viewport.h"
#include "viewport/ViewportConsumerFence.h"

bool HiddenIn(const state::Registry &r, state::Entity e, state::Entity scene) { return r.all_of<Hidden>(e) || !InScene(r, e, scene); }

uint8_t InstanceStateBits(const state::Registry &r, state::Entity e) {
    return (r.all_of<Selected>(e) ? ElementStateSelected : 0) | (r.all_of<Active>(e) ? ElementStateActive : 0) | (r.all_of<Hidden>(e) ? InstanceStateHidden : 0);
}

namespace {
uint8_t SceneState(const state::Registry &r, state::Entity e, state::Entity scene, uint8_t base) {
    return uint8_t(base | (InScene(r, e, scene) ? 0u : InstanceStateHidden));
}
} // namespace

void WriteInstanceState(const state::Registry &r, state::Entity e, uint32_t slot, uint8_t base) {
    for (const auto [scene, shown] : r.view<const SceneBuffers>().each()) shown.States.GetMutableSpan<uint8_t>()[slot] = SceneState(r, e, scene, base);
}

bool IsSilhouetteEligible(const state::Registry &r, state::Entity mesh_entity) {
    if (!r.valid(mesh_entity) || r.any_of<ObjectExtrasTag, ArmatureObject, BoneJoint>(mesh_entity) || !DrawsMesh(r, mesh_entity)) return false;
    return r.Resources.get<const MeshStore>().Arenas().FaceTriangles.Count(RecordOf(r, mesh_entity).FaceData) > 0u;
}

void RetallyMesh(state::Registry &r, state::Entity mesh_entity) {
    const auto id = DrawnStoreId(r, mesh_entity);
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &render = meshes.Render();
    if (const auto *tallied = r.try_get<const TalliedRecord>(mesh_entity); tallied && tallied->StoreId != id) {
        if (MeshEntityOf(r, tallied->StoreId) == state::Null) buffers.Retally(tallied->StoreId, {});
        r.remove<TalliedRecord>(mesh_entity);
    }
    const auto *mb = id ? meshes.TryGet(*id) : nullptr;
    if (!mb) return;
    r.emplace_or_replace<TalliedRecord>(mesh_entity, *id);
    const auto *models = r.try_get<const ModelsBuffer>(mesh_entity);
    const Range range = models ? Range{models->InstanceRange.Offset, models->InstanceCount} : Range{};
    std::vector<std::span<const uint8_t>> scene_states;
    for (const auto [_, shown] : r.view<const SceneBuffers>().each()) scene_states.push_back(shown.States.GetSpan<uint8_t>(range));
    const auto drawn = [&](uint32_t i) { return std::ranges::any_of(scene_states, [i](std::span<const uint8_t> states) { return (states[i] & InstanceStateHidden) == 0u; }); };
    // A drawn selected instance of an eligible mesh takes the Silhouette flag, except the mesh's primary edit instance.
    const auto outlined = [&] {
        const auto takes = [&](uint32_t i) { return std::ranges::any_of(scene_states, [i](std::span<const uint8_t> states) { return (states[i] & (ElementStateSelected | InstanceStateHidden)) == ElementStateSelected; }); };
        const auto selected = uint32_t(std::ranges::count_if(std::views::iota(0u, range.Count), takes));
        if (!selected || !IsSilhouetteEligible(r, mesh_entity)) return 0u;
        const auto &primaries = r.get<const EditPrimaries>(state::Document).All;
        const auto primary = primaries.find(mesh_entity);
        // A restore reconciles meshes before the restored primary instance takes its render instance.
        const auto *primary_instance = primary == primaries.end() ? nullptr : r.try_get<const RenderInstance>(primary->second);
        if (!primary_instance) return selected;
        const auto slot = primary_instance->BufferIndex;
        return slot - range.Offset < range.Count && takes(slot - range.Offset) ? selected - 1u : selected;
    };
    const auto flags = mb->RenderTopologies != 0u ? render.MeshRecords.Get({*id, 1u})[0].Display.Flags : 0u;
    buffers.Retally(*id, {
                             .Flags = flags,
                             .Instances = uint32_t(std::ranges::count_if(std::views::iota(0u, range.Count), drawn)),
                             .Outlined = outlined(),
                             .Nodes = meshes.LodNodeCount(*mb),
                             .Meshlets = meshes.MeshletCount(*mb),
                             .Depth = mb->LodDepth,
                             .Topologies = mb->RenderTopologies,
                             .SharpEdges = (flags & uint32_t(MeshletInstanceFlag::EditOverlay)) != 0u && meshes.GetEdgeSharpnessSummary(*id).Any,
                         });
}

void RepointMeshInstances(state::Registry &r, std::span<const state::Entity> mesh_entities) {
    const auto &buffers = r.Resources.get<GpuBuffers>();
    for (const auto mesh_entity : mesh_entities) {
        r.emplace_or_replace<MeshLayoutDirty>(mesh_entity);
        r.emplace_or_replace<MeshDisplayDirty>(mesh_entity);
        const auto *models = r.try_get<const ModelsBuffer>(mesh_entity);
        if (!models || !models->InstanceCount) continue;
        const auto first = models->InstanceRange.Offset;
        const auto ids = buffers.Instances.ObjectIdBuffer.GetSpan<uint32_t>({first, models->InstanceCount});
        const auto records = buffers.Instances.RecordBuffer.GetMutableSpan<InstanceRecord>({first, models->InstanceCount});
        const auto *mesh_buffers = TryRecordOf(r, mesh_entity);
        const auto mesh = mesh_buffers && mesh_buffers->RenderTopologies != 0u ? mesh_buffers->StoreId : InvalidOffset;
        for (uint32_t i = 0u; i < ids.size(); ++i) {
            if (!ids[i]) continue;
            const auto object_entity = r.EntityAt(ObjectIndex(ids[i]));
            if (object_entity == state::Null) continue;
            const auto *ri = r.try_get<const RenderInstance>(object_entity);
            if (!ri || ri->Entity != mesh_entity || ri->BufferIndex != first + i) continue;
            records[i].Mesh = mesh;
        }
        RetallyMesh(r, mesh_entity);
    }
}

uint32_t MaterialAttributes(const state::Registry &r, uint32_t material, uint32_t debug_channels, bool authored_tangents) {
    const auto patterns = PatternRecords(r.Resources.get<const MaterialPatterns>());
    return MaterialLodAttributes(GetMaterials(r)[material], debug_channels, authored_tangents) | (material < patterns.size() ? PatternLodAttributes(patterns[material], authored_tangents) : 0u);
}

bool RefreshMaterialLodAttributes(state::Registry &r) {
    const auto debug = r.Resources.get<const GpuSceneState>().Displays.DebugChannels;
    std::vector<std::array<uint32_t, 2>> required(GetMaterials(r).size());
    for (uint32_t i = 0; i < required.size(); ++i) required[i] = {MaterialAttributes(r, i, debug, false), MaterialAttributes(r, i, debug, true)};
    auto &cached = r.Resources.get<GpuSceneState>().RequiredMaterialAttributes;
    if (required == cached) return false;
    cached = std::move(required);
    return true;
}

namespace {
// Textures when a material reads a texture coordinate set, UvSets when one reads a set other than the first, and TextureChannels when one reads its textures in a layout other than glTF's.
PbrFeatureMask TextureFeatures(const state::Registry &r) {
    constexpr uint32_t LaterSets = MeshAttributeBit_TexCoord1 | MeshAttributeBit_TexCoord2 | MeshAttributeBit_TexCoord3;
    // A computed normal or anisotropy takes its tangent frame from the surface's tangent, or from the coordinates its normal texture would read.
    constexpr uint32_t FrameInputs = (1u << uint32_t(PbrInput::Normal)) | (1u << uint32_t(PbrInput::ClearcoatNormal)) | (1u << uint32_t(PbrInput::AnisotropyStrength)) | (1u << uint32_t(PbrInput::AnisotropyRotation));
    const auto debug = r.Resources.get<const GpuSceneState>().Displays.DebugChannels;
    const auto patterns = PatternRecords(r.Resources.get<const MaterialPatterns>());
    const auto materials = GetMaterials(r);
    uint32_t attributes = 0u;
    for (uint32_t i = 0; i < materials.size() && !(attributes & LaterSets); ++i) {
        attributes |= MaterialAttributes(r, i, debug, true);
        if (i < patterns.size() && (patterns[i].Inputs & FrameInputs)) attributes |= uint32_t(MeshAttributeBit_TexCoord0) << std::min(uint32_t(materials[i].NormalTexture.TexCoord), 3u);
    }
    const bool channels = !std::ranges::all_of(materials, PacksLikeGltf);
    return (attributes & (MeshAttributeBit_TexCoord0 | LaterSets) ? FeatureBit(PbrFeature::Textures) : 0u) | (attributes & LaterSets ? FeatureBit(PbrFeature::UvSets) : 0u) |
        (channels ? FeatureBit(PbrFeature::TextureChannels) : 0u);
}
} // namespace

void SyncInstanceMaterials(state::Registry &r) {
    auto &buffers = r.Resources.get<GpuBuffers>();
    const bool has_bindings = !r.view<const ObjectMaterialVariants>().empty();
    if (!has_bindings && !buffers.InstanceMaterials.Buffer.UsedSize) return;
    buffers.InstanceMaterials.Reset();
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto records = buffers.Instances.RecordBuffer.GetMutableSpan<InstanceRecord>();
    const auto &scene = r.Resources.get<const GpuSceneState>();
    const auto patterns = PatternRecords(r.Resources.get<const MaterialPatterns>());
    const auto &shading = ShadingRegistry(r);
    const auto entities = std::ranges::any_of(patterns, [](const auto &p) { return p.Program.Attributes.Slot != InvalidSlot; }) ?
        MaterialsByIndex(shading) :
        std::vector<state::Entity>{};
    const auto named = [&](uint32_t material) -> std::span<const ops::Attribute> {
        const auto *program = material < entities.size() ? shading.try_get<const graph::MaterialProgram>(entities[material]) : nullptr;
        return program && program->Program ? std::span<const ops::Attribute>{program->Attributes} : std::span<const ops::Attribute>{};
    };
    std::vector<uint32_t> material_indices;
    std::vector<const MaterialBindings *> bindings, prototype_bindings;
    std::vector<state::Entity> sources;
    const auto gather = [&](std::vector<const MaterialBindings *> &ordered, state::Entity object) {
        const auto *owner = r.try_get<const ObjectMaterialVariants>(object);
        if (!owner) return;
        for (const auto &set : owner->Sets) {
            if (const auto selected = set.Variants.find(set.Selection); selected != set.Variants.end()) ordered.push_back(&selected->second);
        }
        if (!owner->Base.empty()) ordered.push_back(&owner->Base);
    };
    for (const auto [object, placement] : r.view<const RenderInstance>().each()) {
        if (placement.BufferIndex == InvalidOffset) continue;
        auto &record = records[placement.BufferIndex];
        record.MaterialOffset = InvalidOffset;
        record.MaterialLodPinned = 0u;
        if (!has_bindings || record.Mesh == InvalidOffset) continue;
        const auto &mesh = meshes.Get(record.Mesh);
        const auto defaults = meshes.Arenas().PrimitiveMaterials.Get(mesh.PrimitiveMaterials);
        if (defaults.empty()) continue;
        bindings.clear();
        prototype_bindings.clear();
        for (auto owner = object; owner != state::Null; owner = ParentOrNull(r, owner)) {
            gather(bindings, owner);
            for (auto copy = r.try_get<const CopyOf>(owner); copy; copy = r.try_get<const CopyOf>(copy->SourceEntity)) gather(prototype_bindings, copy->SourceEntity);
        }
        bindings.append_range(prototype_bindings);
        if (bindings.empty()) continue;
        sources.clear();
        for (auto source = object; source != state::Null;) {
            sources.push_back(source);
            const auto *copy = r.try_get<const CopyOf>(source);
            source = copy ? copy->SourceEntity : state::Null;
        }
        const auto opinion = [&](uint32_t slot, BindingPurpose purpose) -> std::optional<state::Entity> {
            for (const auto *opinions : bindings) {
                for (const auto source : sources) {
                    if (const auto found = opinions->find({source, slot, purpose}); found != opinions->end()) return found->second;
                }
            }
            return {};
        };
        material_indices.assign(defaults.begin(), defaults.end());
        bool changed = false;
        for (uint32_t slot = 0; slot < defaults.size(); ++slot) {
            auto material = opinion(slot, BindingPurpose::Full);
            if (!material || *material == state::Null) material = opinion(slot, BindingPurpose::All);
            if (material) {
                material_indices[slot] = MaterialIndexOf(r, *material);
                changed |= material_indices[slot] != defaults[slot];
            }
        }
        if (!changed) continue;
        record.MaterialOffset = buffers.InstanceMaterials.Allocate(material_indices).Offset;
        const bool tangents = (mesh.CornerAttributes & MeshAttributeBit_Tangent) != 0u;
        const auto required = [&](uint32_t material) {
            return material < scene.RequiredMaterialAttributes.size() ? scene.RequiredMaterialAttributes[material][tangents] :
                                                                       MaterialAttributes(r, material, scene.Displays.DebugChannels, tangents);
        };
        meshes.ForEachPrimitive(mesh, [&](ElementHandle, const PrimitiveRecord &primitive) {
            const auto slot = primitive.PrimitiveIndex;
            if (record.MaterialLodPinned || primitive.Topology != 0u || slot >= defaults.size() || defaults[slot] == material_indices[slot]) return;
            const auto material = material_indices[slot];
            const auto base = defaults[slot];
            const auto base_attributes = named(base);
            const bool new_named_attribute = std::ranges::any_of(named(material), [&](const auto &attribute) {
                return std::ranges::none_of(base_attributes, [&](const auto &input) {
                    return input.Name == attribute.Name && input.Type == attribute.Type && input.Source == attribute.Source;
                });
            });
            record.MaterialLodPinned = (required(material) & ~(required(base) | primitive.LodAttributes)) != 0u || new_named_attribute;
        });
    }
}

void DeriveMaterialFeatures(state::Registry &r) {
    r.Resources.get<GpuSceneState>().TextureFeatures = TextureFeatures(r);
    const auto &patterns = r.Resources.get<const MaterialPatterns>();
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    const auto materials = GetMaterials(r);
    for (const auto scene : r.view<const SceneBuffers>()) {
        auto &shown = r.edit<SceneBuffers>(scene);
        const auto drawn = DrawnMaterialFeatures(patterns, meshes, buffers, materials, shown.States.GetSpan<uint8_t>());
        shown.MaterialFeatures = drawn.Features;
        shown.TransparentPatterns = drawn.TransparentPatterns;
    }
}

void RefreshClusterLodAttributes(state::Registry &r, mtl::ComputeChain &chain, std::span<const state::Entity> mesh_entities) {
    auto &meshes = r.Resources.get<MeshStore>();
    auto &render = meshes.Render();
    const auto debug = r.Resources.get<const GpuSceneState>().Displays.DebugChannels;
    std::unordered_map<state::Entity, std::unordered_map<uint32_t, uint32_t>> placement_attributes;
    // Every selectable finish contributes inputs to the shared hierarchy, so switching does not change its cut.
    for (const auto [_, overrides] : r.view<const ObjectMaterialVariants>().each()) {
        ForEachMaterialBinding(overrides, [&](const MaterialBindingSlot &slot, state::Entity material) {
            if (slot.Purpose == BindingPurpose::Preview || material == state::Null || !r.valid(slot.Object)) return;
            const auto *geometry = r.try_get<const ObjectGeometry>(slot.Object);
            if (!geometry) return;
            const auto *record = TryRecordOf(r, geometry->Entity);
            if (!record) return;
            const bool tangents = (record->CornerAttributes & MeshAttributeBit_Tangent) != 0u;
            placement_attributes[geometry->Entity][slot.Slot] |= MaterialAttributes(r, MaterialIndexOf(r, material), debug, tangents);
        });
    }
    std::vector<ClusterGroupSeeds> seeds;
    std::vector<uint32_t> changed;
    for (const auto entity : mesh_entities) {
        const auto *owner = TryRecordOf(r, entity);
        if (!owner) continue;
        if (!ClusterLodApplies((owner->RenderTopologies & 1u) != 0u, owner->Level0Count)) continue;
        const auto assignments = meshes.Arenas().PrimitiveMaterials.Get(owner->PrimitiveMaterials);
        const bool authored_tangents = (owner->CornerAttributes & MeshAttributeBit_Tangent) != 0u;
        const bool coarse = meshes.ClusterGroupCount(*owner) != 0u;
        const auto placement = placement_attributes.find(entity);
        changed.clear();
        meshes.ForEachPrimitive(*owner, [&](ElementHandle id, const PrimitiveRecord &primitive) {
            if (primitive.Topology != 0u) return;
            const uint32_t material = primitive.PrimitiveIndex < assignments.size() ? assignments[primitive.PrimitiveIndex] : 0u;
            uint32_t required = MaterialAttributes(r, material, debug, authored_tangents);
            if (placement != placement_attributes.end()) {
                if (const auto it = placement->second.find(primitive.PrimitiveIndex); it != placement->second.end()) required |= it->second;
            }
            if (required == primitive.LodAttributes) return;
            if (coarse) changed.push_back(id.Value);
            render.Primitives.GetMutable({render.Primitives.Address(owner->PrimitiveData, id).Value(), 1u})[0].LodAttributes = required;
        });
        if (changed.empty()) continue;
        std::ranges::sort(changed);
        auto &groups = seeds.emplace_back(ClusterGroupSeeds{.Entity = entity}).Groups;
        render.ClusterGroups.ForEach(owner->GroupData, [&](ElementHandle group, ElementAddress address) {
            const auto &links = render.GroupLinks.Get({address.Value(), 1u})[0];
            if (!links.MemberCount) return;
            const auto member = render.GroupClusterIds.Get(owner->GroupClusters.Values)[links.MemberOffset];
            const auto primitive = render.Meshlets.Get({render.Meshlets.Address(owner->MeshletData, ElementHandle{member}).Value(), 1u})[0].Primitive;
            if (std::ranges::binary_search(changed, primitive)) groups.push_back(group.Value);
        });
    }
    auto touched = InvalidateClusterGroups(r, seeds);
    std::vector<LodNodeRefit> refits;
    for (uint32_t i = 0u; i < seeds.size(); ++i) {
        touched[i].erase(std::ranges::unique(touched[i]).begin(), touched[i].end());
        refits.push_back(EditLodNodes(r, EditRecordOf(r, seeds[i].Entity), {}, {}, touched[i]));
    }
    RecordLodNodeRefits(r, chain, refits);
}

void BuildMeshlets(state::Registry &r, mtl::ComputeChain &chain, std::span<const state::Entity> mesh_entities, std::span<const state::Entity> bone_entities) {
    if (mesh_entities.empty() && bone_entities.empty()) return;
    for (const auto e : mesh_entities) ReleaseMeshEditWork(r, e);
    const profile::CpuScope scope{"BuildMeshlets"};
    auto &meshes = r.Resources.get<MeshStore>();
    std::vector<MeshletBuildSource> sources;
    sources.reserve(mesh_entities.size() * 3u + bone_entities.size());
    for (const auto entity : mesh_entities) AppendRecordSources(sources, meshes, *DrawnStoreId(r, entity));
    std::vector<state::Entity> bones;
    for (const auto entity : bone_entities) {
        auto &mb = EditRecordOf(r, entity);
        if (mb.ExtrasFaces.Count == 0u) continue;
        bones.push_back(entity);
        sources.push_back({
            .Destination = &mb,
            .Topology = 0u,
            .ElementCount = mb.ExtrasFaces.Count / 3u,
        });
    }
    BuildGpuMeshlets(r, chain, sources);
    RefreshClusterLodAttributes(r, chain, mesh_entities);
    RepointMeshInstances(r, mesh_entities);
    RepointMeshInstances(r, bones);
    for (const auto e : mesh_entities) r.emplace_or_replace<ClusterLodDemand>(e);
}

bool BuildDemandedClusterLods(state::Registry &r, mtl::ComputeChain &chain) {
    if (r.DocumentReadOnly || r.view<const ClusterLodDemand>().empty()) return false;
    auto &meshes = r.Resources.get<MeshStore>();
    auto &render = meshes.Render();
    // Arena offsets follow commit order, which is the demand set's entity order.
    std::vector<state::Entity> demanded;
    for (const auto entity : r.view<const ClusterLodDemand>() | std::ranges::to<std::vector>()) {
        const auto *mb = DrawsMesh(r, entity) ? TryRecordOf(r, entity) : nullptr;
        if (!mb || meshes.ClusterGroupCount(*mb) != 0u || !ClusterLodApplies(Mesh{meshes, mb->StoreId}.FaceCount() > 0u, meshes.MeshletCount(*mb))) r.remove<ClusterLodDemand>(entity);
        else demanded.push_back(entity);
    }
    if (r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit && !demanded.empty()) {
        const auto &primaries = r.get<const EditPrimaries>(state::Document).All;
        std::erase_if(demanded, [&](state::Entity e) { return primaries.contains(e); });
    }
    if (demanded.empty()) return false;
    for (const auto entity : demanded) r.remove<ClusterLodDemand>(entity);
    const profile::CpuScope scope{"BuildClusterLods"};
    RefreshClusterLodAttributes(r, chain, demanded);
    const auto count = uint32_t(demanded.size());
    std::vector<MeshletBuildInputs> inputs;
    inputs.reserve(count);
    std::vector<std::vector<uint32_t>> live_triangles(count), live_primitive_counts(count);
    for (uint32_t i = 0u; i < count; ++i) {
        const auto entity = demanded[i];
        const auto &mb = RecordOf(r, entity);
        const auto mesh = GetMesh(r, entity);
        if (mb.MeshletRevision > 1u || mb.RenderTopologies != 1u) {
            auto &triangles = live_triangles[i];
            auto &primitive_counts = live_primitive_counts[i];
            meshes.ForEachPrimitive(mb, [&](ElementHandle, const PrimitiveRecord &primitive) {
                if (primitive.Topology != 0u) return;
                const auto start = triangles.size();
                if (primitive.LodFinestNode != InvalidOffset) {
                    meshes.ForEachLodMember(mb, render.LodNodes.Get({render.LodNodes.Address(mb.NodeData, ElementHandle{primitive.LodFinestNode}).Value(), 1u})[0], [&](uint32_t cluster) {
                        const auto &record = render.Meshlets.Get({render.Meshlets.Address(mb.MeshletData, ElementHandle{cluster}).Value(), 1u})[0];
                        const auto ids = render.MeshletTriangleIds.Get(mb.MeshletTriangles.Values).subspan(record.TriangleOffset, record.TriangleCount);
                        triangles.insert(triangles.end(), ids.begin(), ids.end());
                    });
                }
                primitive_counts.push_back(uint32_t(triangles.size() - start));
            });
        }
        auto corners = meshes.GetTriangleCorners(mesh.GetStoreId());
        corners.Handles = mb.MeshletRevision > 1u || mb.RenderTopologies != 1u ? std::span<const uint32_t>{live_triangles[i]} : render.MeshletTriangleIds.Get(mb.MeshletTriangles.Values);
        inputs.push_back(CaptureMeshletInputs(mesh, meshes, corners));
    }
    std::vector<ClusterLodBuild> lods(count);
    ParallelFor(count, [&](uint32_t i) { lods[i] = BuildMeshletClusterLod(meshes, RecordOf(r, demanded[i]), inputs[i], live_primitive_counts[i]); });
    std::vector<MeshStore::Record *> owners;
    owners.reserve(count);
    for (const auto entity : demanded) owners.push_back(&EditRecordOf(r, entity));
    CommitClusterLods(r, owners, lods);
    RepointMeshInstances(r, demanded);
    return true;
}

bool SyncShownScenes(state::Registry &r) {
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto shown = ShownScenes(r);
    std::vector<state::Entity> held{std::from_range, r.view<const SceneBuffers>()};
    // A destroyed scene took its buffers with it.
    bool changed = held.size() != std::exchange(buffers.ShownSceneCount, uint32_t(shown.size()));
    for (const auto scene : held) {
        if (!std::ranges::binary_search(shown, scene)) changed |= r.remove<SceneBuffers>(scene) != 0u;
    }
    const auto slot_count = buffers.Instances.TransformBuffer.Count<Transform>();
    for (const auto scene : shown) {
        if (r.all_of<SceneBuffers>(scene)) continue;
        changed = true;
        const auto bytes = r.emplace<SceneBuffers>(scene, mtl::Buffer{buffers.Ctx, 0}, mtl::Buffer{buffers.Ctx, sizeof(LightRecord)}, mtl::Buffer{buffers.Ctx, 0}).States.SetCount<uint8_t>(slot_count);
        std::ranges::fill(bytes, uint8_t{0});
        for (const auto [e, render] : r.view<const RenderInstance>().each()) {
            if (render.BufferIndex != UINT32_MAX) bytes[render.BufferIndex] = SceneState(r, e, scene, InstanceStateBits(r, e));
        }
    }
    if (!changed) return false;
    for (const auto mesh_entity : r.view<const ModelsBuffer>()) RetallyMesh(r, mesh_entity);
    return true;
}

bool DeriveRenderInstances(state::Registry &r, bool rescope) {
    std::vector<std::pair<state::Entity, std::span<uint8_t>>> scene_states;
    for (const auto [scene, shown] : r.view<const SceneBuffers>().each()) scene_states.emplace_back(scene, shown.States.GetMutableSpan<uint8_t>());
    std::vector<state::Entity> retallied;
    const auto write_hidden = [&](state::Entity e, const RenderInstance &render) {
        if (render.BufferIndex == UINT32_MAX) return;
        bool changed = false;
        for (const auto &[scene, states] : scene_states) {
            auto &state = states[render.BufferIndex];
            const auto next = uint8_t((state & ~InstanceStateHidden) | (HiddenIn(r, e, scene) ? InstanceStateHidden : 0u));
            changed |= next != state;
            state = next;
        }
        if (changed) retallied.push_back(render.Entity);
    };
    for (const auto e : r.Resources.get<const RenderChanges>().InstanceVisibility.Entities) {
        if (!r.valid(e)) continue;
        const auto *geometry = r.try_get<const ObjectGeometry>(e);
        if (const auto *render = r.try_get<const RenderInstance>(e)) {
            if (geometry && render->Entity == geometry->Entity) {
                write_hidden(e, *render);
                continue;
            }
            r.remove<RenderInstance>(e);
        }
        if (geometry) r.emplace<RenderInstance>(e, geometry->Entity, UINT32_MAX);
    }
    if (rescope) {
        for (const auto [e, render] : r.view<const RenderInstance>().each()) write_hidden(e, render);
    }
    SortUnique(retallied);
    for (const auto mesh_entity : retallied) RetallyMesh(r, mesh_entity);
    return !retallied.empty();
}

namespace {
uint32_t SlotPosition(std::span<const uint32_t> list, std::span<const uint32_t> object_ids, uint32_t slot) {
    return uint32_t(std::ranges::lower_bound(list, object_ids[slot], std::ranges::greater{}, [&](uint32_t s) { return object_ids[s]; }) - list.begin());
}

void RebaseRenderInstances(state::Registry &r, std::span<const uint32_t> object_ids, Range slots) {
    for (uint32_t slot = slots.Offset; slot < slots.Offset + slots.Count; ++slot) r.edit<RenderInstance>(r.EntityAt(ObjectIndex(object_ids[slot]))).BufferIndex = slot;
}

void MergeInsertedSlots(GpuBuffers &buffers, std::vector<uint32_t> inserted) {
    auto &list = buffers.GpuInstanceSlots;
    const auto object_ids = buffers.Instances.ObjectIdBuffer.GetSpan<uint32_t>();
    std::ranges::sort(inserted, std::ranges::greater{}, [&](uint32_t slot) { return object_ids[slot]; });
    const auto old_count = list.Count<uint32_t>();
    const auto slots = list.SetCount<uint32_t>(old_count + uint32_t(inserted.size()));
    std::ranges::copy(inserted, slots.begin() + old_count);
    std::ranges::inplace_merge(slots, slots.begin() + old_count, std::ranges::greater{}, [&](uint32_t s) { return object_ids[s]; });
}
} // namespace

SyncResult SyncModelsBuffers(state::Registry &r) {
    const profile::CpuScope scope{"SyncModelsBuffers"};
    auto &buffers = r.Resources.get<GpuBuffers>();
    auto &meshes = r.Resources.get<MeshStore>();
    auto &scene = r.Resources.get<GpuSceneState>();
    // Released records leave the flag totals before new records build.
    for (const auto id : meshes.TakeReleased()) buffers.Retally(id, {});
    std::vector<state::Entity> new_mesh_entities, new_extras_entities;
    std::vector<uint8_t> listed;
    for (auto e : r.Resources.get<const MeshChanges>().NewBufferEntity) {
        if (!r.valid(e)) continue;
        const auto id = DrawnStoreId(r, e);
        if (!id || meshes.Get(*id).RenderTopologies != 0u) continue;
        if (*id >= listed.size()) listed.resize(*id + 1u);
        if (std::exchange(listed[*id], uint8_t{1})) continue;
        if (HasMesh(r, e)) new_mesh_entities.emplace_back(e);
        else if (r.all_of<ObjectExtrasTag>(e) || r.all_of<ArmatureObject>(e) || r.all_of<BoneJoint>(e)) new_extras_entities.emplace_back(e);
    }

    const auto relayout = [&](state::Entity buffer_entity) { r.emplace_or_replace<MeshLayoutDirty>(buffer_entity); };

    bool slots_changed = false;
    if (auto *pending = r.Resources.find<PendingSlotRemovals>()) {
        auto &removals = pending->Instances;
        auto &retired = pending->Retired;
        std::ranges::sort(retired);
        SortUnique(removals);
        const auto object_ids = buffers.Instances.ObjectIdBuffer.GetSpan<uint32_t>();
        const auto list = buffers.GpuInstanceSlots.GetMutableSpan<uint32_t>();
        // Each removed slot's drawing-order entry, found by the ID it contains before its buffer compacts.
        std::vector<uint32_t> erased_positions;
        erased_positions.reserve(removals.size());
        for (const auto &removal : removals) erased_positions.push_back(SlotPosition(list, object_ids, removal.Index));
        std::erase_if(removals, [&](const auto &removal) {
            return !r.valid(removal.Owner) || std::ranges::binary_search(retired, removal.Owner) || !r.all_of<ModelsBuffer>(removal.Owner);
        });
        auto by_owner = removals | std::views::chunk_by([](const auto &a, const auto &b) { return a.Owner == b.Owner; }); // NOLINT(misc-const-correctness)
        // Every entry is found before any buffer compacts, while each slot still contains its ID.
        struct SlotMove {
            uint32_t Position, Slot;
        };
        std::vector<SlotMove> moves;
        for (const auto erased : by_owner) {
            const auto &mb = r.get<const ModelsBuffer>(erased.front().Owner);
            uint32_t shift = 0u;
            auto next = erased.begin();
            for (auto slot = erased.front().Index; slot < mb.InstanceRange.Offset + mb.InstanceCount; ++slot) {
                if (next != erased.end() && next->Index == slot) {
                    ++shift;
                    ++next;
                    continue;
                }
                moves.push_back({SlotPosition(list, object_ids, slot), slot - shift});
            }
        }
        std::vector<std::pair<state::Entity, Range>> compacted;
        for (const auto erased : by_owner) {
            const auto owner = erased.front().Owner;
            auto &mb = r.edit<ModelsBuffer>(owner);
            // The survivors move to the front of the range, and the slots past them hold no instance.
            const Range active{mb.InstanceRange.Offset, mb.InstanceCount};
            ForEachSurvivorRun(active, erased, [&](uint32_t from, uint32_t to, uint32_t count) { CopyInstances(r, from, to, count); }, &PendingSlotRemovals::Removal::Index);
            const auto erased_count = uint32_t(std::ranges::size(erased));
            ClearInstanceStates(r, {active.Offset + active.Count - erased_count, erased_count});
            mb.InstanceCount -= erased_count;
            const auto first = erased.front().Index;
            compacted.emplace_back(owner, Range{first, mb.InstanceRange.Offset + mb.InstanceCount - first});
        }
        for (const auto &move : moves) list[move.Position] = move.Slot;
        for (const auto position : erased_positions) list[position] = InvalidOffset;
        buffers.GpuInstanceSlots.SetCount<uint32_t>(uint32_t(std::ranges::remove(list, InvalidOffset).begin() - list.begin()));
        for (const auto &[owner, moved] : compacted) {
            RebaseRenderInstances(r, object_ids, moved);
            relayout(owner);
            RetallyMesh(r, owner);
        }
        for (const auto owner : retired) {
            if (!r.valid(owner)) continue;
            relayout(owner);
            RetallyMesh(r, owner);
        }
        slots_changed = !erased_positions.empty();
        removals.clear();
        retired.clear();
    }

    std::vector<std::pair<state::Entity, state::Entity>> placements;
    for (auto entity : r.Resources.get<const RenderChanges>().InstanceCreated) {
        if (!r.valid(entity)) continue;
        if (const auto *ri = r.try_get<const RenderInstance>(entity); ri && ri->BufferIndex == UINT32_MAX) placements.emplace_back(ri->Entity, entity);
    }
    std::ranges::sort(placements);
    auto groups = placements | std::views::chunk_by([](const auto &a, const auto &b) { return a.first == b.first; }); // NOLINT(misc-const-correctness)
    const auto new_capacity = [&](state::Entity buffer_entity, uint32_t n) {
        const auto *models = r.try_get<const ModelsBuffer>(buffer_entity);
        if (!models) return n;
        const auto total = models->InstanceCount + n;
        return total > models->InstanceRange.Count ? std::max(models->InstanceRange.Count * 2, total) : 0u;
    };
    uint32_t capacity = 0u;
    for (const auto group : groups) capacity += new_capacity(group.front().first, uint32_t(std::ranges::size(group)));
    auto block = AllocateInstances(r, capacity);
    const auto carve = [&](uint32_t count) {
        const Range range{block.Offset, count};
        block.Offset += count;
        return range;
    };
    // The settle pass writes the returned instances' transform slots before submission.
    std::vector<state::Entity> newly_inserted;
    newly_inserted.reserve(placements.size());
    std::vector<uint32_t> object_ids, inserted_slots;
    std::vector<uint8_t> bases;
    std::vector<InstanceRecord> instance_records;
    for (const auto group : groups) {
        const auto buffer_entity = group.front().first;
        const auto n = uint32_t(std::ranges::size(group));
        const auto grown = new_capacity(buffer_entity, n);
        if (!r.all_of<ModelsBuffer>(buffer_entity)) r.emplace<ModelsBuffer>(buffer_entity, ModelsBuffer{carve(grown), 0});
        auto &mb = r.edit<ModelsBuffer>(buffer_entity);
        const auto new_total = mb.InstanceCount + n;
        if (new_total > mb.InstanceRange.Count) {
            const auto old_range = mb.InstanceRange;
            mb.InstanceRange = carve(grown);
            CopyInstances(r, old_range.Offset, mb.InstanceRange.Offset, mb.InstanceCount);
            const auto ids = buffers.Instances.ObjectIdBuffer.GetSpan<uint32_t>();
            const auto list = buffers.GpuInstanceSlots.GetMutableSpan<uint32_t>();
            for (uint32_t i = 0u; i < mb.InstanceCount; ++i) list[SlotPosition(list, ids, old_range.Offset + i)] = mb.InstanceRange.Offset + i;
            RebaseRenderInstances(r, ids, {mb.InstanceRange.Offset, mb.InstanceCount});
            FreeInstances(r, old_range);
            slots_changed = true;
        }
        object_ids.resize(n);
        bases.resize(n);
        instance_records.assign(n, {});
        const auto base_index = mb.InstanceRange.Offset + mb.InstanceCount;
        const auto *mesh_buffers = TryRecordOf(r, buffer_entity);
        const auto mesh_record = mesh_buffers && mesh_buffers->RenderTopologies != 0u ? mesh_buffers->StoreId : InvalidOffset;
        for (uint32_t j = 0; j < n; ++j) {
            const auto object_entity = group[j].second;
            r.edit<RenderInstance>(object_entity).BufferIndex = base_index + j;
            inserted_slots.push_back(base_index + j);
            object_ids[j] = ObjectId(object_entity);
            bases[j] = InstanceStateBits(r, object_entity);
            instance_records[j] = {
                .Mesh = mesh_record,
                .ObjectId = ObjectId(object_entity),
            };
        }
        // Transform slots stay unwritten here, and the world-transform recompute and the bone display pass write them before submit.
        buffers.Instances.ObjectIdBuffer.Update(BytesOf(object_ids), uint64_t(base_index) * sizeof(uint32_t));
        for (const auto [scene, shown] : r.view<const SceneBuffers>().each()) {
            const auto states = shown.States.GetMutableSpan<uint8_t>({base_index, n});
            for (uint32_t j = 0; j < n; ++j) states[j] = SceneState(r, group[j].second, scene, bases[j]);
        }
        buffers.Instances.RecordBuffer.Update(BytesOf(instance_records), uint64_t(base_index) * sizeof(InstanceRecord));
        std::ranges::fill(buffers.Instances.GetMutableBounds({base_index, n}), AABB{});
        mb.InstanceCount = new_total;
        for (const auto &[_, object_entity] : group) newly_inserted.push_back(object_entity);
        relayout(buffer_entity);
        RetallyMesh(r, buffer_entity);
    }
    if (!inserted_slots.empty()) MergeInsertedSlots(buffers, std::move(inserted_slots));
    slots_changed |= !newly_inserted.empty();
    if (slots_changed) scene.OverlayJobsDirty = true;
    return {std::move(newly_inserted), std::move(new_mesh_entities), std::move(new_extras_entities), slots_changed};
}

bool SyncViewportRenderResources(state::Registry &r, state::Entity viewport_entity, uvec2 extent) {
    const auto render_extent = std::bit_cast<mtl::Extent2D>(extent);
    if (render_extent.Width == 0 || render_extent.Height == 0) return false;
    auto &viewport = r.edit<Viewport>(viewport_entity);
    const bool want_transmission = RealTransmission(r, viewport_entity, FrameDisplay(r, viewport_entity), viewport.Shading.Features);
    auto &targets = viewport.Targets;

    const auto &ctx = r.Resources.get<const mtl::Context>();
    const auto &samplers = viewport.Samplers;
    auto &slots = r.Resources.get<mtl::BindlessSet>();
    const auto set_sampler = [&](uint32_t slot, SampledTexture sampled) { slots.SetSampler({SlotType::Sampler, slot}, sampled.Texture, sampled.Sampler); };
    if (targets.BuiltColorExtent() == render_extent) {
        if (!targets.EnsureTransmissionResources(ctx, render_extent, want_transmission)) return false;
        set_sampler(samplers.Transmission, targets.TransmissionSampler());
        return true;
    }

    // The ImGui consumer finishes sampling the old resources before they are recreated.
    (void)ctx.Wait(r.Resources.get<const ViewportConsumerFence>().Value);
    targets.SetExtent(ctx, render_extent, slots, viewport.Overlays);
    targets.EnsureTransmissionResources(ctx, render_extent, want_transmission);
    {
        const profile::CpuScope scope{"UpdateSamplerSlots"};
        set_sampler(samplers.Silhouette, targets.Nearest(&targets.Screen->SilhouetteImage));
        set_sampler(samplers.SceneColor, targets.SceneColorSampler());
        set_sampler(samplers.OverlayColor, targets.OverlayColorSampler());
        set_sampler(samplers.Transmission, targets.TransmissionSampler());
        set_sampler(samplers.MotionBlurOutput, targets.MotionBlurOutputSampler());
        set_sampler(samplers.Velocity, targets.Nearest(nullptr));
        set_sampler(samplers.SceneDepth, targets.SceneDepthSampler());
        set_sampler(samplers.DepthPyramid, targets.DepthPyramidSampler());
        set_sampler(samplers.OutlineOccluderPyramid, targets.OutlineOccluderPyramidSampler());
    }
    return true;
}
