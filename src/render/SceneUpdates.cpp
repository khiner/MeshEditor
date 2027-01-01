#include "render/SceneUpdates.h"
#include "Parallel.h"
#include "Profile.h"
#include "animation/AnimationChanges.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "armature/ArmatureComponents.h"
#include "graph/Graph.h"
#include "graph/MaterialGraphs.h"
#include "graph/OpNodes.h"
#include "mesh/MeshChanges.h"
#include "mesh/MeshStores.h"
#include "object/PendingSync.h"
#include "render/ClusterLodRepair.h"
#include "render/GpuBufferOps.h"
#include "render/GpuSceneState.h"
#include "render/LodNodeRefit.h"
#include "render/MaterialComponents.h"
#include "render/MaterialLodAttributes.h"
#include "render/MaterialPatterns.h"
#include "render/MeshletBuild.h"
#include "render/MeshletBuildGpu.h"
#include "render/ObjectGeometry.h"
#include "render/RenderChanges.h"
#include "render/RenderStores.h"
#include "scene/Collections.h"
#include "scene/Instance.h"
#include "scene/SceneChanges.h"
#include "scene/SceneGraph.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionState.h"
#include "viewport/InteractionComponents.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/Viewport.h"
#include "viewport/ViewportConsumerFence.h"

namespace {
// A parent places a node through a geometry graph, a placement or an Instance subgraph root.
// Exclude ordinary child relationships.
bool ParentPlaces(const state::Registry &r, std::span<const PlacedNode> nodes, uint32_t n) {
    const auto &node = nodes[n];
    if (node.Parent == InvalidOffset) return false;
    const auto &parent = nodes[node.Parent];
    return node.At != InvalidOffset || parent.At != InvalidOffset || ParentOrNull(r, node.Source) != parent.Source;
}

bool PlacedHiddenWhen(const state::Registry &r, state::Entity e, const auto &hidden) {
    if (hidden(e)) return true;
    const auto at = PlacedAtOf(r, e);
    if (!at) return false;
    if (PlacedHiddenWhen(r, at->Owner, hidden)) return true;
    // Check sources along placement ancestry only.
    // A part without a parent node is below the node placing its scope.
    const auto nodes = std::span{at->Placed->Nodes};
    auto node = at->Node;
    for (bool places = true; node != InvalidOffset;) {
        const auto &placed = nodes[node];
        if (places && PlacedHiddenWhen(r, placed.Source, hidden)) return true;
        places = placed.Parent == InvalidOffset || ParentPlaces(r, nodes, node);
        node = placed.Parent != InvalidOffset ? placed.Parent : placed.Placer;
    }
    return false;
}

} // namespace

bool PlacedHidden(const state::Registry &r, state::Entity e) {
    return PlacedHiddenWhen(r, e, [&](state::Entity node) { return r.all_of<Hidden>(node); });
}

bool VisibleDuring(const state::Registry &r, state::Entity e, double start, double end) {
    // Visibility is held. While a source or ancestor hides the object, skip directly
    // to its next key. A static blocker rules out the entire remaining interval.
    const auto target = animation::Target<&Visibility::Visible>();
    double time = start;
    while (time <= end) {
        double next = std::numeric_limits<double>::infinity();
        const auto hidden = [&](state::Entity node) {
            if (state::IsDerived(node)) return r.all_of<Hidden>(node);
            for (auto at = node; at != state::Null; at = ParentOrNull(r, at)) {
                if (const auto *channel = animation::ActiveChannel(r, at, target)) {
                    float visible{};
                    animation::EvaluateChannel(*channel, time, {&visible, 1});
                    if (visible) continue;
                    auto key = std::ranges::upper_bound(channel->Times, time);
                    if (key != channel->Times.end()) next = *key;
                    return true;
                }
                if (!LocallyVisible(r, at)) return true;
            }
            return false;
        };
        if (!PlacedHiddenWhen(r, e, hidden)) return true;
        time = next;
    }
    return false;
}

uint8_t SceneBuffers::PassState(const state::Registry &r, state::Entity e) const {
    if (!Queries) return 0;
    const auto &[render, camera, prune, matte] = *Queries;
    if (!render.Contains(r, e)) return InstanceStateHidden;
    if (prune.Root || !prune.Rules.empty() || !prune.Paths.empty())
        for (auto at = e; at != state::Null; at = ParentOrNull(r, at))
            if (prune.Contains(r, at)) return InstanceStateHidden;
    if (!camera.Contains(r, e)) return InstanceCameraHidden;
    return matte.Contains(r, e) ? InstanceMatte : 0;
}

bool SceneBuffers::Filtered(const state::Registry &r, state::Entity e) const {
    if (Queries) return (PassState(r, e) & InstanceStateHidden) != 0;
    if (!HiddenObjects.empty() && MatchesPlacement(r, e, [&](state::Entity site) { return HiddenObjects.contains_index(state::Index(site)); })) return true;
    if (FilterMatches.empty()) return Isolated;
    return Isolated != MatchesPlacement(r, e, [&](state::Entity site) { return FilterMatches.contains_index(state::Index(site)); });
}

bool HiddenIn(const state::Registry &r, state::Entity e, state::Entity scene) {
    const auto *shown = r.try_get<const SceneBuffers>(scene);
    return PlacedHidden(r, e) || !InScene(r, e, scene) || (shown && shown->Filtered(r, e));
}

uint8_t SelectionBits(const state::Registry &r, std::pair<state::Entity, uint32_t> owner) {
    const auto [object, placement] = owner;
    const auto *placements = placement != InvalidOffset ? r.try_get<const PlacementSelection>(object) : nullptr;
    const bool selected = r.all_of<Selected>(object) || (placements && placements->Placements.contains(placement));
    const bool active = r.all_of<Active>(object) || (placements && placements->Active == placement);
    return (selected ? ElementStateSelected : 0) | (active ? ElementStateActive : 0);
}

uint8_t WriteInstanceState(const state::Registry &r, state::Entity e, uint32_t first, std::span<const uint8_t> selection) {
    const bool hidden = PlacedHidden(r, e);
    uint8_t changed = 0u;
    for (const auto [scene, shown] : r.view<const SceneBuffers>().each()) {
        const bool absent = hidden || !InScene(r, e, scene);
        shown.Each([&](const SceneBuffers &policy) {
            const auto visibility = absent || (!policy.Queries && policy.Filtered(r, e)) ? InstanceStateHidden : uint8_t{};
            const auto states = policy.States.GetMutableSpan<uint8_t>({first, uint32_t(selection.size())});
            const auto *owners = !visibility && policy.Queries ? &r.Resources.get<const GpuBuffers>().Instances.Owners : nullptr;
            for (size_t i = 0; i < selection.size(); ++i) {
                const auto bits = owners ? policy.PassState(r, (*owners)[first + i]) : visibility;
                if (const auto next = uint8_t(selection[i] | bits); next != states[i]) {
                    changed |= states[i] ^ next;
                    states[i] = next;
                }
            }
        });
    }
    return changed;
}

uint8_t WriteSlotStates(state::Registry &r, const state::IndexSet &owners, bool all, std::unordered_set<state::Entity> &armatures) {
    if (!all && owners.empty()) return 0u;
    uint8_t changed = 0u;
    std::vector<state::Entity> retallied;
    const auto &slot_owners = r.Resources.get<const GpuBuffers>().Instances.Owners;
    // The armature of a bone or joint, whose slot state the bone pass writes, or null for another entity.
    const auto armature_of = [&](state::Entity e) {
        const auto *part = r.try_get<const BoneSubPartOf>(e);
        return part || r.all_of<BoneIndex>(e) ? FindArmatureObject(r, part ? part->BoneEntity : e) : state::Null;
    };
    // Whether the hidden bit of a bone or joint slot differs from where its owner draws hidden in a shown scene.
    const auto stale = [&](uint32_t slot) {
        for (const auto [scene, shown] : r.view<const SceneBuffers>().each()) {
            const auto owner = slot_owners[slot];
            if (((shown.States.GetSpan<uint8_t>()[slot] & InstanceStateHidden) != 0u) != HiddenIn(r, owner, scene)) return true;
            for (const auto &[_, entry] : shown.Outputs) {
                const auto expected = PlacedHidden(r, owner) || !InScene(r, owner, scene) ? InstanceStateHidden : entry.PassState(r, owner);
                if ((entry.States.GetSpan<uint8_t>()[slot] & (InstanceStateHidden | InstanceCameraHidden | InstanceMatte)) != expected) return true;
            }
        }
        return false;
    };
    // Write consecutive selection states from first, either a document entity or the first placement of a block node.
    // Delegate bone and joint slots to the bone pass on rescope only for stale hidden bits.
    const auto restate = [&](state::Entity first, const RenderInstance &ri, std::span<const uint8_t> selection) {
        if (const auto armature = armature_of(first); armature != state::Null) {
            for (uint32_t p = 0; p < selection.size(); ++p) {
                if (!all || stale(ri.BufferIndex + p)) armatures.insert(p == 0 ? armature : armature_of(slot_owners[ri.BufferIndex + p]));
            }
            return;
        }
        if (const auto bits = WriteInstanceState(r, first, ri.BufferIndex, selection)) {
            changed |= bits;
            retallied.push_back(ri.Entity);
        }
    };
    const auto each = [&](const auto &view, auto &&write) {
        if (all) std::ranges::for_each(view, write);
        else state::ForEachMarked(view, owners, write);
    };
    each(r.view<const RenderInstance>(state::Documents), [&](state::Entity owner) {
        const auto &ri = r.get<const RenderInstance>(owner);
        if (ri.BufferIndex == UINT32_MAX) return;
        const auto bits = SelectionBits(r, {owner, InvalidOffset});
        restate(owner, ri, {&bits, 1u});
    });
    // Inherit object or placement selection within a block.
    std::vector<uint8_t> selection;
    each(r.view<const PlacedEntities>(state::Documents), [&](state::Entity object) {
        const auto &block = r.BlockAt(r.get<const PlacedEntities>(object).First);
        selection.assign(block.Count, SelectionBits(r, {object, InvalidOffset}));
        if (const auto *selected = r.try_get<const PlacementSelection>(object); selected && !r.all_of<Instance>(object)) {
            for (auto p : selected->Placements)
                if (p < block.Count) selection[p] |= ElementStateSelected;
            if (selected->Active < block.Count) selection[selected->Active] |= ElementStateActive;
        }
        ForEachDrawingNode(r, block, [&](state::Entity first, const RenderInstance &ri) { restate(first, ri, selection); });
    });
    SortUnique(retallied);
    for (const auto mesh_entity : retallied) RetallyMesh(r, mesh_entity);
    return changed;
}

bool IsSilhouetteEligible(const state::Registry &r, state::Entity mesh_entity) {
    if (!r.valid(mesh_entity) || r.any_of<ObjectExtrasTag, ArmatureObject, BoneJoint>(mesh_entity) || !DrawsMesh(r, mesh_entity)) return false;
    const auto &record = RecordOf(r, mesh_entity);
    return record.FaceData.Count > 0u || !record.Grids.empty() || r.Resources.get<const MeshStore>().HasSplats(record.StoreId);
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
    for (const auto [_, shown] : r.view<const SceneBuffers>().each()) shown.Each([&](const SceneBuffers &policy) { scene_states.push_back(policy.States.GetSpan<uint8_t>(range)); });
    const auto drawn = [&](uint32_t i) { return std::ranges::any_of(scene_states, [i](std::span<const uint8_t> states) { return (states[i] & InstanceStateHidden) == 0u; }); };
    // A drawn selected instance of an eligible mesh takes the Silhouette flag, except the mesh's primary edit instance.
    const auto outlined = [&] {
        const auto takes = [&](uint32_t i) { return std::ranges::any_of(scene_states, [i](std::span<const uint8_t> states) { return (states[i] & (ElementStateSelected | InstanceStateHidden)) == ElementStateSelected; }); };
        const auto selected = uint32_t(std::ranges::count_if(std::views::iota(0u, range.Count), takes));
        if (!selected || !IsSilhouetteEligible(r, mesh_entity)) return 0u;
        const auto &primaries = r.get<const EditPrimaries>(state::Document).Drawn;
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
                             .Nodes = (render.Meshlets.HandleBound(mb->MeshletData) + TreeWidth - 1u) / TreeWidth,
                             .Meshlets = mb->MeshletData.Count,
                             .Depth = TreeDepth(mb->LodNodes.Count),
                             .Topologies = mb->RenderTopologies,
                             .SharpEdges = (flags & uint32_t(MeshletInstanceFlag::EditOverlay)) != 0u && meshes.HasSharpEdges(*id),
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
        const auto owners = std::span{buffers.Instances.Owners}.subspan(first, models->InstanceCount);
        const auto records = buffers.Instances.RecordBuffer.GetMutableSpan<InstanceRecord>({first, models->InstanceCount});
        const auto *mesh_buffers = TryRecordOf(r, mesh_entity);
        const auto mesh = mesh_buffers && mesh_buffers->RenderTopologies != 0u ? mesh_buffers->StoreId : InvalidOffset;
        for (uint32_t i = 0u; i < owners.size(); ++i) {
            if (owners[i] != state::Null) records[i].Mesh = mesh;
        }
        RetallyMesh(r, mesh_entity);
    }
}

namespace {
// Select a mesh's attributes for its coarse levels to preserve, as PrimitiveRecord::LodAttributes.
uint32_t LodAttributesOf(const state::Registry &r, const MeshStore::Record &mesh, uint32_t material) {
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &scene = r.Resources.get<const GpuSceneState>();
    // RefreshMaterialReads has not run for a material added in this update.
    const bool listed = material < scene.MaterialReads.size();
    const auto added = listed ? MaterialReads{} : graph::MaterialReadsOf(r, material, scene.Displays.DebugChannels);
    const auto &reads = listed ? scene.MaterialReads[material] : added;
    uint32_t attributes = 0u;
    for (uint32_t rank = 0u; const auto attribute : meshes.SurfaceAttributesOf(mesh.StoreId)) {
        if (std::ranges::binary_search(reads, meshes.GetAttribute(attribute).NameView())) attributes |= LodAttributeBit(rank);
        ++rank;
    }
    return attributes;
}
} // namespace

bool RefreshMaterialReads(state::Registry &r) {
    auto &scene = r.Resources.get<GpuSceneState>();
    const auto materials = GetMaterials(r);
    scene.HasDisplacementValues = false;
    std::vector<MaterialReads> reads(materials.size());
    for (uint32_t i = 0; i < reads.size(); ++i) {
        scene.HasDisplacementValues |= HasDisplacementValue(materials[i]) && materials[i].DisplacementScale != 0.f;
        reads[i] = graph::MaterialReadsOf(r, i, scene.Displays.DebugChannels);
    }
    if (reads == scene.MaterialReads) return false;
    scene.MaterialReads = std::move(reads);
    return true;
}

namespace {
// Shading decodes the coordinates most textures read once per pixel, and UvSets decodes the others where a texture reads them.
// Use TextureChannels for layouts differing from glTF.
PbrFeatureMask TextureFeatures(const state::Registry &r, uint32_t &texture_uv) {
    const auto debug = r.Resources.get<const GpuSceneState>().Displays.DebugChannels;
    const auto materials = GetMaterials(r);
    const auto patterns = PatternRecords(r.Resources.get<const MaterialPatterns>());
    std::vector<uint32_t> readers;
    bool frame = Shows(debug, DebugChannel::TangentW), channels = false;
    for (uint32_t i = 0; i < materials.size(); ++i) {
        const bool graph_frame = i < patterns.size() && (patterns[i].Inputs & FrameInputs);
        ForEachTextureUv(materials[i], debug, graph_frame, [&](uint32_t uv) {
            if (uv >= readers.size()) readers.resize(uv + 1u);
            ++readers[uv];
        });
        frame |= ReadsTangentFrame(materials[i], debug, graph_frame);
        channels |= !PacksLikeGltf(materials[i]);
    }
    texture_uv = readers.empty() ? 0u : uint32_t(std::ranges::max_element(readers) - readers.begin());
    return (readers.empty() ? 0u : FeatureBit(PbrFeature::Textures)) | (readers.size() - std::ranges::count(readers, 0u) > 1u ? FeatureBit(PbrFeature::UvSets) : 0u) |
        (frame ? FeatureBit(PbrFeature::TangentFrame) : 0u) | (channels ? FeatureBit(PbrFeature::TextureChannels) : 0u);
}
} // namespace

void SyncDisplacement(state::Registry &r, bool bindings_changed, bool patterns_changed, bool time_changed, bool moved) {
    auto &scene = r.Resources.get<GpuSceneState>();
    const auto active = r.view<const MeshDisplacement>();
    const bool displaced = std::exchange(r.Resources.get<MaterialPatterns>().DisplacementEdited, false);
    if (!bindings_changed) {
        patterns_changed &= displaced;
        const auto changed = (time_changed ? OpNeedsTime : 0u) | (moved ? OpNeedsWorld : 0u);
        if (!patterns_changed && !(changed & scene.DisplacementNeeds)) return;
        for (const auto [e, use] : active.each()) {
            if (!patterns_changed && !(use.Needs & changed)) continue;
            if (use.PerInstance && (use.Needs & changed & OpNeedsWorld)) r.emplace_or_replace<MeshLayoutDirty>(e);
            else r.emplace_or_replace<MeshBoundsDirty>(e);
        }
        return;
    }
    const auto programs = DisplacementRecords(r.Resources.get<const MaterialPatterns>());
    const bool enabled = (!programs.empty() || scene.HasDisplacementValues) && r.get<const Interaction>(state::Document).Mode != InteractionMode::Edit;
    if (!enabled && active.empty()) return;
    const auto materials = GetMaterials(r);
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    const auto instances = buffers.Instances.RecordBuffer.GetSpan<InstanceRecord>();
    scene.DisplacementNeeds = 0;
    for (const auto [e, models] : r.view<const ModelsBuffer>().each()) {
        const auto *mesh = enabled && models.InstanceCount ? TryRecordOf(r, e) : nullptr;
        MeshDisplacement use;
        bool displaced = false;
        if (mesh && mesh->TriangleData.Count) {
            bool defaults = false;
            const auto count = buffers.InstanceMaterials.Buffer.UsedSize ? models.InstanceCount : 1u;
            for (const auto &in : instances.subspan(models.InstanceRange.Offset, count)) {
                use.PerInstance |= in.MaterialOffset != InvalidOffset;
                if (in.MaterialOffset == InvalidOffset && std::exchange(defaults, true)) continue;
                ForEachTriangleMaterial(meshes, buffers, *mesh, in.MaterialOffset, [&](uint32_t index) {
                    if (index >= materials.size() || materials[index].DisplacementScale == 0.f) return;
                    if (index < programs.size() && programs[index].Program.Index != InvalidOffset) {
                        displaced = true;
                        const auto &program = programs[index].Program;
                        use.Needs |= program.Needs;
                        use.PerInstance |= program.Attributes.Slot != InvalidSlot || (program.Needs & OpNeedsWorld);
                    } else displaced |= HasDisplacementValue(materials[index]);
                });
            }
        }
        const auto *old = r.try_get<const MeshDisplacement>(e);
        if (!displaced && !old) continue;
        use.PerInstance &= models.InstanceCount > 1;
        if (!displaced || !old || old->PerInstance || use.PerInstance) r.emplace_or_replace<MeshLayoutDirty>(e);
        else r.emplace_or_replace<MeshBoundsDirty>(e);
        if (displaced) {
            r.emplace_or_replace<MeshDisplacement>(e, use);
            scene.DisplacementNeeds |= use.Needs;
        } else r.remove<MeshDisplacement>(e);
    }
}

void SyncInstanceMaterials(state::Registry &r) {
    auto &buffers = r.Resources.get<GpuBuffers>();
    const bool has_bindings = !r.view<const ObjectMaterialVariants>().empty();
    if (!has_bindings && !buffers.InstanceMaterials.Buffer.UsedSize) return;
    buffers.InstanceMaterials.Reset();
    buffers.InstanceMaterialHash = {};
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto records = buffers.Instances.RecordBuffer.GetMutableSpan<InstanceRecord>();
    std::vector<uint32_t> material_indices;
    std::map<state::Entity, CollectionQuery> memberships;
    std::vector<const ObjectMaterialVariants *> sites;
    std::vector<const MaterialBindings *> bindings, source_bindings;
    const auto gather = [&](std::vector<const MaterialBindings *> &ordered, state::Entity object) {
        const auto *owner = r.try_get<const ObjectMaterialVariants>(object);
        if (!owner) return;
        if (!owner->Site.empty()) sites.push_back(owner);
        for (const auto &set : owner->Sets) {
            if (const auto selected = set.Variants.find(set.Selection); selected != set.Variants.end()) ordered.push_back(&selected->second);
        }
        if (!owner->Base.empty()) ordered.push_back(&owner->Base);
    };
    // Apply binding opinions along the object ancestry first, then those of the corresponding placement sources.
    std::vector<state::Entity> sources;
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
        source_bindings.clear();
        sites.clear();
        for (auto owner = object; owner != state::Null; owner = ParentOrNull(r, owner)) {
            gather(bindings, owner);
            if (const auto base = r.BaseOf(owner); base != state::Null) gather(source_bindings, base);
        }
        bindings.append_range(source_bindings);
        if (bindings.empty() && sites.empty()) continue;
        sources.assign({object});
        if (const auto base = r.BaseOf(object); base != state::Null) sources.push_back(base);
        const auto placed_source = PlacedSource(r, object);
        const auto *subject = r.try_get<const ObjectMaterialVariants>(placed_source);
        const auto &subsets = MaterialSubsetsOf(r, placed_source);
        const auto opinion = [&](uint32_t slot, BindingPurpose purpose) -> std::optional<state::Entity> {
            for (const auto *opinions : bindings) {
                for (const auto source : sources) {
                    if (const auto found = opinions->find({source, slot, purpose}); found != opinions->end()) return found->second;
                }
            }
            std::optional<state::Entity> winner;
            const auto &path = subsets.Path(slot);
            const auto resolve = [&](const ObjectMaterialVariants *site, uint32_t at) {
                // A strong direct binding can displace a descendant, then a collection at the same site outranks it.
                const auto opinions = site->BindingsAt(at);
                const auto direct = std::ranges::find_if(opinions, [&](const auto &b) { return b.Purpose == purpose && b.Set == state::Null && b.Material != state::Null; });
                const bool local = direct != opinions.end() && (!winner || direct->Strong);
                if (local) winner = direct->Material;
                for (const auto &binding : opinions) {
                    if (binding.Purpose != purpose || binding.Set == state::Null || (winner && !local && !binding.Strong)) continue;
                    auto [it, first] = memberships.try_emplace(binding.Set);
                    if (first) it->second = ResolveCollection(r, {binding.Set}, state::Null, {CollectionSubjects::Materials});
                    if (!it->second.Contains(r, object, path)) continue;
                    winner = binding.Material;
                    break;
                }
            };
            if (subject && !path.empty()) resolve(subject, slot);
            for (const auto *site : sites) resolve(site, 0);
            return winner;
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
        // The packed list can stay identical when an override moves to another instance.
        const store::Term term{placement.BufferIndex, store::HashBytes(std::as_bytes(std::span{material_indices}))};
        buffers.InstanceMaterialHash.A += term.L0;
        buffers.InstanceMaterialHash.B += term.L1;
        meshes.ForEachPrimitive(mesh, [&](ElementHandle, const PrimitiveRecord &primitive) {
            const auto slot = primitive.PrimitiveIndex;
            if (record.MaterialLodPinned || primitive.Topology != 0u || slot >= defaults.size() || defaults[slot] == material_indices[slot]) return;
            const auto material = material_indices[slot];
            const auto base = defaults[slot];
            record.MaterialLodPinned = (LodAttributesOf(r, mesh, material) & ~(LodAttributesOf(r, mesh, base) | primitive.LodAttributes)) != 0u;
        });
    }
}

// Identify inputs that can switch lobes between shutter samples or timeline frames.
// Index by component so a channel can cover part of a field or multiple fields.
static uint64_t AnimatedInputs(const AnimationClip &clip) {
    static const auto inputs = [] {
        std::array<uint64_t, sizeof(PBRMaterial) / sizeof(float)> slots{};
        for (uint32_t i = 0; i < uint32_t(PbrInput::Count); ++i) {
            const auto target = animation::SurfaceTarget(PbrInput(i));
            for (uint32_t j = 0; j < target.Count; ++j) slots[target.Offset / sizeof(float) + j] |= PbrInputBit(PbrInput(i));
        }
        for (size_t i = 0; i < 2; ++i) slots[offsetof(PBRMaterial, DisplacementUV) / sizeof(float) + i] = PbrInputBit(PbrInput::Displacement);
        slots[offsetof(PBRMaterial, DisplacementScale) / sizeof(float)] = PbrInputBit(PbrInput::Displacement);
        slots[offsetof(PBRMaterial, SpecularWorkflow) / sizeof(float)] = PbrInputBit(PbrInput::Metallic);
        for (auto offset : {offsetof(PBRMaterial, AlphaMode), offsetof(PBRMaterial, AlphaCutoff), offsetof(PBRMaterial, Presence)})
            slots[offset / sizeof(float)] = PbrInputBit(PbrInput::Alpha);
        return slots;
    }();
    uint64_t mask{};
    for (const auto &channel : clip.Channels) {
        const auto &target = channel.Target;
        if (target.Component != animation::StoreOf<PBRMaterial>()) continue;
        for (uint32_t j = 0; j < target.Count; ++j) mask |= inputs[target.Offset / sizeof(float) + j];
    }
    return mask;
}

void DeriveMaterialFeatures(state::Registry &r) {
    auto &patterns = r.Resources.get<MaterialPatterns>();
    r.Resources.get<GpuSceneState>().TextureFeatures = TextureFeatures(r, patterns.TextureUv);
    const auto &meshes = r.Resources.get<const MeshStore>();
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto materials = GetMaterials(r);
    std::vector<uint64_t> animated;
    for (const auto [_, material, clips] : r.view<const Material, const AnimationClips>().each()) {
        const auto *clip = animation::ActiveClip(r, clips);
        if (!clip) continue;
        if (animated.empty()) animated.resize(materials.size());
        animated[material.Index] = AnimatedInputs(*clip);
    }
    auto &displaced = r.Resources.get<GpuSceneState>().AnimatedDisplacement;
    displaced = std::ranges::any_of(animated, [](uint64_t inputs) { return inputs & PbrInputBit(PbrInput::Displacement); });
    patterns.Animated.clear();
    if (!r.Resources.get<const AnimationChanges>().GraphInputs.empty())
        for (const auto [_, material, program, block] : r.view<const Material, const graph::MaterialProgram, const graph::OpValueBlock>().each()) {
            bool keyed = false;
            for (const auto &binding : program.Bindings)
                if (binding.Channel(r)) {
                    displaced |= binding.Displaced;
                    keyed = true;
                }
            if (keyed && program.Inputs) patterns.Animated.push_back({material.Index, block.Block});
        }
    for (const auto scene : r.view<const SceneBuffers>()) {
        r.edit<SceneBuffers>(scene).Each([&](SceneBuffers &shown) {
            auto usage = DrawnMaterials(patterns, meshes, buffers, materials, shown.States.GetSpan<uint8_t>(), animated);
            if (shown.Materials.Intersection != usage.Intersection) ++buffers.RayLayoutRevision;
            shown.Materials = std::move(usage);
        });
    }
}

void RefreshClusterLodAttributes(state::Registry &r, mtl::ComputeChain &chain, std::span<const state::Entity> mesh_entities) {
    auto &meshes = r.Resources.get<MeshStore>();
    auto &render = meshes.Render();
    std::unordered_map<state::Entity, std::unordered_map<uint32_t, uint32_t>> placement_attributes;
    // Include all selectable finishes in the shared hierarchy to preserve the cut across switches.
    for (const auto [owner, overrides] : r.view<const ObjectMaterialVariants>().each()) {
        ForEachMaterialBinding(r, owner, overrides, [&](const MaterialBindingSlot &slot, state::Entity material) {
            if (slot.Purpose == BindingPurpose::Preview || material == state::Null || !r.valid(slot.Object)) return;
            const auto *geometry = r.try_get<const ObjectGeometry>(slot.Object);
            if (!geometry) return;
            const auto *record = TryRecordOf(r, geometry->Entity);
            if (!record) return;
            placement_attributes[geometry->Entity][slot.Slot] |= LodAttributesOf(r, *record, MaterialIndexOf(r, material));
        });
    }
    std::vector<ClusterGroupSeeds> seeds;
    std::vector<uint32_t> changed;
    for (const auto entity : mesh_entities) {
        const auto *owner = TryRecordOf(r, entity);
        if (!owner) continue;
        if (!ClusterLodApplies(meshes, *owner)) continue;
        const auto assignments = meshes.Arenas().PrimitiveMaterials.Get(owner->PrimitiveMaterials);
        const bool coarse = owner->GroupData.Count != 0u;
        const auto placement = placement_attributes.find(entity);
        changed.clear();
        meshes.ForEachPrimitive(*owner, [&](ElementHandle id, const PrimitiveRecord &primitive) {
            if (primitive.Topology != 0u) return;
            const uint32_t material = primitive.PrimitiveIndex < assignments.size() ? assignments[primitive.PrimitiveIndex] : 0u;
            uint32_t required = LodAttributesOf(r, *owner, material);
            if (placement != placement_attributes.end()) {
                if (const auto it = placement->second.find(primitive.PrimitiveIndex); it != placement->second.end()) required |= it->second;
            }
            if (required == primitive.LodAttributes) return;
            if (coarse) changed.push_back(id.Value);
            render.Primitives.GetMutable({render.Primitives.Base(owner->PrimitiveData) + id.Value, 1u})[0].LodAttributes = required;
        });
        if (changed.empty()) continue;
        std::ranges::sort(changed);
        auto &groups = seeds.emplace_back(ClusterGroupSeeds{.Entity = entity}).Groups;
        render.ClusterGroups.ForEach(owner->GroupData, [&](ElementHandle group, uint32_t address) {
            const auto &links = render.GroupLinks.Get({address, 1u})[0];
            if (!links.MemberCount) return;
            const auto member = render.GroupClusterIds.Get(owner->GroupClusters.Values)[links.MemberOffset];
            const auto primitive = render.Meshlets.Get({render.Meshlets.Base(owner->MeshletData) + member, 1u})[0].Primitive;
            if (std::ranges::binary_search(changed, primitive)) groups.push_back(group.Value);
        });
    }
    RefitLodNodes(r, chain, InvalidateClusterGroups(r, seeds));
}

void BuildMeshlets(state::Registry &r, mtl::ComputeChain &chain, std::span<const state::Entity> mesh_entities, std::span<const state::Entity> bone_entities) {
    if (mesh_entities.empty() && bone_entities.empty()) return;
    for (const auto e : mesh_entities) ReleaseMeshEditWork(r, e);
    const profile::CpuScope scope{"BuildMeshlets"};
    auto &meshes = r.Resources.get<MeshStore>();
    std::vector<MeshletBuildSource> sources;
    sources.reserve(mesh_entities.size() * 3u + bone_entities.size());
    for (const auto entity : mesh_entities) {
        // Placement points supply shading attributes, but only their prototypes draw.
        const auto *placed = r.try_get<const graph::GraphPlacements>(entity);
        const auto *live = r.try_get<const EvaluatedMesh>(entity);
        if ((!placed || placed->SurfacePreview) && !(live && live->Deferred.Shared())) AppendRecordSources(sources, meshes, *DrawnStoreId(r, entity));
    }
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

selection::PrimaryEditObjectMap SurfacePreviews(const state::Registry &r) {
    selection::PrimaryEditObjectMap previews;
    if (r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit) {
        for (const auto &[mesh, object] : r.get<const EditPrimaries>(state::Document).Drawn) {
            const auto *placement = r.try_get<const graph::GraphPlacements>(mesh);
            if (placement && placement->SurfacePreview) previews.emplace(placement->MeshEntity, object);
        }
    }
    return previews;
}

bool BuildDemandedClusterLods(state::Registry &r, mtl::ComputeChain &chain) {
    if (r.DocumentReadOnly || r.view<const ClusterLodDemand>().empty()) return false;
    // The identity placement can own a second cage when a polygon reader is active.
    // Neither its adaptive cut nor its exact fallback traverses simplified cage meshlets.
    for (const auto &[owner, live, placement] : r.view<const EvaluatedMesh, const graph::GraphPlacements>().each())
        if (live.Deferred.Levels && placement.SurfacePreview) r.remove<ClusterLodDemand>(placement.MeshEntity);
    auto &meshes = r.Resources.get<MeshStore>();
    auto &render = meshes.Render();
    // Arena offsets follow commit order, which is the demand set's entity order.
    std::vector<state::Entity> demanded;
    for (const auto entity : r.view<const ClusterLodDemand>() | std::ranges::to<std::vector>()) {
        const auto *mb = DrawsMesh(r, entity) ? TryRecordOf(r, entity) : nullptr;
        const auto *live = r.try_get<const EvaluatedMesh>(entity);
        if (!mb || (live && live->Deferred.Levels) || mb->GroupData.Count != 0u || !ClusterLodApplies(meshes, *mb)) r.remove<ClusterLodDemand>(entity);
        else demanded.push_back(entity);
    }
    if (r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit && !demanded.empty()) {
        const auto &primaries = r.get<const EditPrimaries>(state::Document).Drawn;
        // Both the cage and its shaded placement are pinned to their finest meshlets.
        const auto previews = SurfacePreviews(r);
        std::erase_if(demanded, [&](state::Entity e) { return primaries.contains(e) || previews.contains(e); });
    }
    if (demanded.empty()) return false;
    for (const auto entity : demanded) r.remove<ClusterLodDemand>(entity);
    const profile::CpuScope scope{"BuildClusterLods"};
    RefreshClusterLodAttributes(r, chain, demanded);
    const auto count = uint32_t(demanded.size());
    std::vector<MeshletBuildInputs> inputs;
    inputs.reserve(count);
    std::vector<std::vector<LodPrimitive>> primitives;
    std::vector<std::vector<uint32_t>> live_triangles(count);
    for (uint32_t i = 0u; i < count; ++i) {
        const auto entity = demanded[i];
        const auto &mb = RecordOf(r, entity);
        const auto mesh = GetMesh(r, entity);
        primitives.push_back(LodPrimitives(meshes, mb));
        if (meshes.HasSplats(mb.StoreId)) {
            inputs.emplace_back();
            continue;
        }
        const auto triangle_ids = render.MeshletTriangleIds.Get(mb.MeshletTriangles.Values);
        auto corners = meshes.GetTriangleCorners(mesh.GetStoreId());
        // A first build of faces alone stores its triangles in meshlet order.
        if (mb.MeshletRevision > 1u || mb.RenderTopologies != 1u) {
            for (const auto &primitive : primitives[i]) {
                for (const auto meshlet : primitive.Meshlets) {
                    const auto &record = render.Meshlets.Get({render.Meshlets.Base(mb.MeshletData) + meshlet, 1u})[0];
                    live_triangles[i].append_range(triangle_ids.subspan(record.TriangleOffset, record.TriangleCount));
                }
            }
            corners.Handles = live_triangles[i];
        } else corners.Handles = triangle_ids;
        inputs.push_back(CaptureMeshletInputs(mesh, meshes, corners));
    }
    std::vector<ClusterLodBuild> lods(count);
    ParallelFor(count, [&](uint32_t i) { lods[i] = BuildMeshletClusterLod(meshes, RecordOf(r, demanded[i]), inputs[i], primitives[i]); });
    std::vector<MeshStore::Record *> owners;
    owners.reserve(count);
    for (const auto entity : demanded) owners.push_back(&EditRecordOf(r, entity));
    if (profile::Enabled) {
        for (uint32_t i = 0; i < count; ++i) {
            profile::RecordCounter("LodSourceMeshlets", owners[i]->Level0Count);
            profile::RecordCounter("LodProxyMeshlets", lods[i].Clusters.size());
            profile::RecordCounter("LodGroups", lods[i].Groups.size());
        }
    }
    CommitClusterLods(r, chain, owners, primitives, lods);
    RepointMeshInstances(r, demanded);
    return true;
}

static state::Entity PolicyOf(const state::Registry &r, state::Entity viewport) {
    const auto *view = r.try_get<const ViewCameraState>(viewport);
    if (!view || view->Output.Settings == state::Null) return state::Null;
    const auto pass = view->Output.Pass;
    return pass != state::Null && r.valid(pass) && r.all_of<PassCollections>(pass) ? pass : state::Document;
}

const SceneBuffers &ViewBuffers(const state::Registry &r, state::Entity viewport) {
    const auto &scene = r.get<const SceneBuffers>(SceneOf(r, viewport));
    if (!scene.Outputs.empty())
        if (auto it = scene.Outputs.find(PolicyOf(r, viewport)); it != scene.Outputs.end()) return it->second;
    return scene;
}

bool SyncShownScenes(state::Registry &r) {
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto shown = ShownScenes(r);
    std::vector<state::Entity> held{std::from_range, r.view<const SceneBuffers>()};
    bool changed = held.size() != std::exchange(buffers.ShownSceneCount, uint32_t(shown.size()));
    for (const auto scene : held) {
        if (!std::ranges::binary_search(shown, scene)) changed |= r.remove<SceneBuffers>(scene) != 0u;
    }
    const auto slot_count = buffers.Instances.TransformBuffer.Count<Affine>();
    for (const auto scene : shown) {
        const auto initialize = [&](SceneBuffers &entry) {
            changed = true;
            std::ranges::fill(entry.States.SetCount<uint8_t>(slot_count), uint8_t{0});
        };
        if (!r.all_of<SceneBuffers>(scene)) initialize(r.emplace<SceneBuffers>(scene, mtl::Buffer{buffers.Ctx, 0}));
        if (!r.all_of<RenderOutputs>(state::Document) && r.get<const SceneBuffers>(scene).Outputs.empty()) continue;
        auto &views = r.edit<SceneBuffers>(scene).Outputs;
        const auto &changes = r.Resources.get<const SceneChanges>();
        std::vector<state::Entity> used;
        for (const auto vp : r.view<const Viewport>()) {
            if (!Displayed(r, vp) || SceneOf(r, vp) != scene) continue;
            auto policy = PolicyOf(r, vp);
            if (policy == state::Null) continue;
            if (policy == state::Document) {
                const auto *filter = r.try_get<const ViewportFilters>(scene);
                if (!filter || changes.IgnoreFilters || (filter->Solo == state::Null && filter->Muted.empty() && filter->HiddenObjects.empty())) continue;
            }
            used.push_back(policy);
            auto it = views.find(policy);
            if (it == views.end()) {
                it = views.try_emplace(policy, mtl::Buffer{buffers.Ctx, 0}).first;
                initialize(it->second);
            }
        }
        changed |= std::erase_if(views, [&](const auto &pair) { return !std::ranges::contains(used, pair.first); }) != 0;
    }
    return changed;
}

void DeriveRenderInstances(state::Registry &r) {
    for (const auto e : r.Resources.get<const RenderChanges>().Geometry.Documents()) {
        if (!r.valid(e)) continue;
        const auto *geometry = r.try_get<const ObjectGeometry>(e);
        if (const auto *render = r.try_get<const RenderInstance>(e)) {
            if (geometry && render->Entity == geometry->Entity) continue;
            r.remove<RenderInstance>(e);
        }
        if (geometry) r.emplace<RenderInstance>(e, geometry->Entity, UINT32_MAX);
    }
}

namespace {
void RebaseSlots(state::Registry &r, Range slots) {
    const auto &owners = r.Resources.get<const GpuBuffers>().Instances.Owners;
    for (uint32_t slot = slots.Offset; slot < slots.Offset + slots.Count; ++slot) r.edit<RenderInstance>(owners[slot]).BufferIndex = slot;
}

// Draw blocks before document entities, both by descending object ID, with descending placement and node order within each block.
void ListDrawingOrder(state::Registry &r) {
    std::vector<std::pair<uint32_t, uint32_t>> blocks, own;
    for (const auto &block : r.Blocks) blocks.emplace_back(ObjectId(block.Owner), block.First);
    std::ranges::sort(blocks, std::ranges::greater{});
    for (const auto [e, ri] : r.view<const RenderInstance>(state::Documents).each()) {
        if (ri.BufferIndex != UINT32_MAX) own.emplace_back(ObjectId(e), ri.BufferIndex);
    }
    std::ranges::sort(own, std::ranges::greater{});
    std::vector<uint32_t> order, firsts;
    for (const auto [_, first] : blocks) {
        const auto &block = r.BlockAt(first);
        firsts.clear();
        ForEachDrawingNode(r, block, [&](state::Entity, const RenderInstance &ri) { firsts.push_back(ri.BufferIndex); });
        for (uint32_t p = block.Count; p-- > 0;) {
            for (auto at = firsts.rbegin(); at != firsts.rend(); ++at) order.push_back(*at + p);
        }
    }
    for (const auto [_, slot] : own) order.push_back(slot);
    std::ranges::copy(order, r.Resources.get<GpuBuffers>().GpuInstanceSlots.SetCount<uint32_t>(uint32_t(order.size())).begin());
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
    if (auto *pending = r.Resources.find<PendingSlots>()) {
        auto &retired = pending->Retired;
        std::ranges::sort(retired);
        auto &released = pending->Released;
        std::ranges::sort(released, {}, &Range::Offset);
        // Skip released ranges of retired meshes.
        struct Removal {
            state::Entity Owner;
            Range Slots;
        };
        std::vector<Removal> removals;
        if (!released.empty()) {
            std::vector<std::pair<uint32_t, state::Entity>> ranges;
            for (const auto [mesh_entity, models] : r.view<const ModelsBuffer>().each()) {
                if (models.InstanceCount != 0u && !std::ranges::binary_search(retired, mesh_entity)) ranges.emplace_back(models.InstanceRange.Offset, mesh_entity);
            }
            std::ranges::sort(ranges);
            for (const auto run : released) {
                const auto at = std::ranges::upper_bound(ranges, run.Offset, {}, &std::pair<uint32_t, state::Entity>::first);
                if (at == ranges.begin()) continue;
                const auto mesh_entity = std::prev(at)->second;
                if (const auto &models = r.get<const ModelsBuffer>(mesh_entity); run.Offset < models.InstanceRange.Offset + models.InstanceCount) removals.push_back({mesh_entity, run});
            }
            std::ranges::sort(removals, {}, [](const Removal &removal) { return std::pair{removal.Owner, removal.Slots.Offset}; });
        }
        std::vector<Range> erased;
        for (const auto group : removals | std::views::chunk_by([](const auto &a, const auto &b) { return a.Owner == b.Owner; })) {
            const auto owner = group.front().Owner;
            auto &mb = r.edit<ModelsBuffer>(owner);
            // Compact surviving slots to the front and clear trailing slots.
            const Range active{mb.InstanceRange.Offset, mb.InstanceCount};
            erased.assign_range(group | std::views::transform(&Removal::Slots));
            ForEachSurvivorRun(active, erased, [&](uint32_t from, uint32_t to, uint32_t count) { CopyInstances(r, from, to, count); });
            uint32_t erased_count = 0;
            for (const auto run : erased) erased_count += run.Count;
            ClearInstances(r, {active.Offset + active.Count - erased_count, erased_count});
            mb.InstanceCount -= erased_count;
            const auto first = erased.front().Offset;
            RebaseSlots(r, {first, mb.InstanceRange.Offset + mb.InstanceCount - first});
            relayout(owner);
            RetallyMesh(r, owner);
        }
        for (const auto owner : retired) {
            if (!r.valid(owner)) continue;
            relayout(owner);
            RetallyMesh(r, owner);
        }
        slots_changed = !released.empty();
        released.clear();
        retired.clear();
    }

    // Allocate one slot per document instance or one consecutive range per drawing node in new blocks.
    struct Placement {
        state::Entity MeshEntity, Entity;
        uint32_t Count;
    };
    std::vector<Placement> placements;
    std::vector<state::Entity> newly_inserted;
    for (const auto entity : r.Resources.get<const RenderChanges>().InstanceCreated.Documents()) {
        if (!r.valid(entity)) continue;
        if (const auto *ri = r.try_get<const RenderInstance>(entity); ri && ri->BufferIndex == UINT32_MAX) {
            placements.push_back({ri->Entity, entity, 1u});
            newly_inserted.push_back(entity);
        }
    }
    auto &made = r.Resources.get<InstanceChanges>().Made;
    SortUnique(made);
    std::vector<state::Entity> blocks;
    for (const auto object : std::exchange(made, {})) {
        const auto *placed = r.valid(object) ? r.try_get<const PlacedEntities>(object) : nullptr;
        if (!placed) continue;
        const auto &block = r.BlockAt(placed->First);
        bool allocated = false;
        for (uint32_t k = 0; k < placed->Nodes.size(); ++k) {
            const auto e = r.BlockEntity(block, k, 0);
            if (placed->Nodes[k].MeshEntity == state::Null || r.all_of<RenderInstance>(e)) continue;
            placements.push_back({placed->Nodes[k].MeshEntity, e, block.Count});
            allocated = true;
        }
        if (allocated) blocks.push_back(object);
    }
    std::ranges::sort(placements, {}, [](const Placement &p) { return std::pair{p.MeshEntity, state::Integral(p.Entity)}; });
    auto groups = placements | std::views::chunk_by([](const auto &a, const auto &b) { return a.MeshEntity == b.MeshEntity; }); // NOLINT(misc-const-correctness)
    const auto new_capacity = [&](state::Entity buffer_entity, uint32_t n) {
        const auto *models = r.try_get<const ModelsBuffer>(buffer_entity);
        if (!models) return n;
        const auto total = models->InstanceCount + n;
        return total > models->InstanceRange.Count ? std::max(models->InstanceRange.Count * 2, total) : 0u;
    };
    const auto slot_count = [](const auto &group) { return std::ranges::fold_left(group | std::views::transform(&Placement::Count), 0u, std::plus{}); };
    uint32_t capacity = 0u;
    for (const auto group : groups) capacity += new_capacity(group.front().MeshEntity, slot_count(group));
    auto block = AllocateInstances(r, capacity);
    const auto carve = [&](uint32_t count) {
        const Range range{block.Offset, count};
        block.Offset += count;
        return range;
    };
    std::vector<InstanceRecord> instance_records;
    auto &owners = buffers.Instances.Owners;
    for (const auto group : groups) {
        const auto buffer_entity = group.front().MeshEntity;
        const auto n = slot_count(group);
        const auto grown = new_capacity(buffer_entity, n);
        if (!r.all_of<ModelsBuffer>(buffer_entity)) r.emplace<ModelsBuffer>(buffer_entity, ModelsBuffer{carve(grown), 0});
        auto &mb = r.edit<ModelsBuffer>(buffer_entity);
        const auto new_total = mb.InstanceCount + n;
        if (new_total > mb.InstanceRange.Count) {
            const auto old_range = mb.InstanceRange;
            mb.InstanceRange = carve(grown);
            CopyInstances(r, old_range.Offset, mb.InstanceRange.Offset, mb.InstanceCount);
            RebaseSlots(r, {mb.InstanceRange.Offset, mb.InstanceCount});
            FreeInstances(r, old_range);
        }
        instance_records.assign(n, {});
        const auto base_index = mb.InstanceRange.Offset + mb.InstanceCount;
        const auto *mesh_buffers = TryRecordOf(r, buffer_entity);
        const auto mesh_record = mesh_buffers && mesh_buffers->RenderTopologies != 0u ? mesh_buffers->StoreId : InvalidOffset;
        auto slot = base_index;
        for (const auto &placement : group) {
            // Use one slot per document entity and consecutive slots with the owner's object ID per drawing node.
            const auto *placed_block = r.BlockOf(placement.Entity);
            const auto first = state::EntitySlot(placement.Entity), run = slot;
            if (placed_block) r.EmplaceRun<RenderInstance>(first, placement.Count, [&](uint32_t p) { return RenderInstance{buffer_entity, run + p}; });
            else r.edit<RenderInstance>(placement.Entity).BufferIndex = slot;
            const auto id = ObjectId(placed_block ? placed_block->Owner : placement.Entity);
            for (uint32_t p = 0; p < placement.Count; ++p, ++slot) {
                owners[slot] = p == 0 ? placement.Entity : r.EntityAt(state::DerivedIndex(first + p));
                instance_records[slot - base_index] = {.Mesh = mesh_record, .ObjectId = id};
            }
        }
        // Defer transforms and states to world-transform, slot-state and bone display passes before submission.
        buffers.Instances.RecordBuffer.Update(BytesOf(instance_records), uint64_t(base_index) * sizeof(InstanceRecord));
        std::ranges::fill(buffers.Instances.GetMutableBounds({base_index, n}), AABB{});
        mb.InstanceCount = new_total;
        relayout(buffer_entity);
        RetallyMesh(r, buffer_entity);
        slots_changed = true;
    }
    if (slots_changed) {
        ListDrawingOrder(r);
        scene.OverlayJobsDirty = true;
    }
    SortUnique(newly_inserted);
    return {std::move(newly_inserted), std::move(new_mesh_entities), std::move(new_extras_entities), std::move(blocks), slots_changed};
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
