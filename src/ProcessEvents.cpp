#include "ProcessEvents.h"
#include "action/Core.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshCreate.h"
#include "mesh/MeshPipelines.h"
#include "mesh/Neighborhood.h"
#include "mesh/SelectedChains.h"
#include "metal/Gpu.h"
#include "physics/ColliderUpdate.h"
#include "render/RenderStores.h"
#include "render/SceneUpdates.h"

#include "Parallel.h"
#include "Profile.h"
#include "SortUnique.h"
#include "TransformMath.h"
#include "animation/AnimationChanges.h"
#include "animation/Clips.h"
#include "animation/Evaluate.h"
#include "animation/Keying.h"
#include "animation/MorphWeights.h"
#include "armature/Armature.h"
#include "armature/ArmatureChanges.h"
#include "armature/ArmatureComponents.h"
#include "audio/SoundVertexChanges.h"
#include "audio/SoundVertices.h"
#include "editor/AudioIntegration.h"
#include "gpu/LightRecord.h"
#include "graph/Cook.h"
#include "graph/Graph.h"
#include "graph/MaterialGraphs.h"
#include "mesh/MeshChanges.h"
#include "mesh/Primitives.h"
#include "numeric/Angles.h"
#include "object/ObjectOps.h"
#include "physics/PhysicsChanges.h"
#include "physics/PhysicsSystem.h"
#include "physics/PhysicsTypes.h"
#include "render/ClusterLodRepair.h"
#include "render/GpuBuffers.h"
#include "render/GpuSceneState.h"
#include "render/Image.h"
#include "render/MaterialComponents.h"
#include "render/MeshletBoundsRefit.h"
#include "render/ObjectGeometry.h"
#include "render/Pipelines.h"
#include "render/RenderChanges.h"
#include "render/Textures.h"
#include "scene/Instance.h"
#include "scene/SceneChanges.h"
#include "scene/SceneGraph.h"
#include "selection/SelectionChanges.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionGpu.h"
#include "selection/SelectionState.h"
#include "timeline/Timeline.h"
#include "viewport/FrameState.h"
#include "viewport/GizmoDrag.h"
#include "viewport/InteractionComponents.h"
#include "viewport/RenderExtent.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/Viewport.h"
#include "viewport/ViewportChanges.h"
#include "viewport/ViewportComponents.h"
#include "viewport/ViewportEvents.h"
#include "viewport/ViewportOps.h"

#include <format>

using state::On;

using std::ranges::to;
using std::views::iota;

namespace {
using namespace he;

vec3 ComputeElementWorldPosition(const state::Registry &r, state::Entity object_entity, Element element, uint32_t handle, bool canonical) {
    const auto mesh = GetMesh(r, r.get<ObjectGeometry>(object_entity).Entity);
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &pipelines = GetMeshPipelines(r);
    const auto id = mesh.GetStoreId();
    std::vector<uint32_t> vertices;
    if (element == Element::Vertex) {
        vertices.push_back(canonical ? handle : *mesh.VertexAt(handle));
    } else if (element == Element::Edge) {
        const std::array edge{canonical ? handle : *mesh.EdgeAt(handle)};
        const auto ends = SelectedEdgeFacts(meshes, pipelines, id, edge, {}).front();
        vertices = {ends.From, ends.To};
    } else {
        const std::array face{canonical ? handle : *mesh.FaceAt(handle)};
        for (const auto &corner : FaceCorners(meshes, pipelines, id, face).Items) vertices.push_back(corner.Vertex);
    }
    vec3 center{};
    for (const auto &position : VertexPositions(meshes, id, vertices)) center += position;
    return TransformPoint(*WorldTransformOf(r, object_entity), vertices.empty() ? center : center / float(vertices.size()));
}

void SetEditMode(state::Registry &r, Element mode) {
    const auto current_mode = r.get<const EditMode>(state::Document).Value;
    if (current_mode == mode) return;

    std::vector<state::Entity> editing;
    if (r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit) {
        for (const auto mesh_entity : r.get<const SelectionFlags>(state::Document).Meshes) {
            if (r.all_of<MeshElementSelection>(mesh_entity)) editing.emplace_back(mesh_entity);
        }
    }
    r.patch<EditMode>(state::Document, [mode](auto &edit_mode) { edit_mode.Value = mode; });
    ConvertElementSelections(r, editing, mode);
    for (const auto mesh_entity : editing) action::nodes::CaptureActiveSelection(r, mesh_entity);
}

// Applies the pending element mode switch, mesh import and box select.
// In a selection edit, the mode switch and the box select capture the elements they leave selected into the edited node.
void ApplyPendingRequests(state::Registry &r) {
    if (const auto *pending = r.try_get<const PendingSetEditMode>(state::Document)) {
        const auto mode = pending->Mode;
        r.remove<PendingSetEditMode>(state::Document);
        SetEditMode(r, mode);
    }
    if (const auto *pending = r.try_get<PendingImportMesh>(state::Document)) {
        const auto path = pending->Path;
        const auto info = pending->Info;
        r.remove<PendingImportMesh>(state::Document);
        if (const auto imported = ImportMesh(r, path, info); !imported) action::Fail(r, imported.error());
    }
    if (const auto *pending = r.try_get<const PendingBoxSelect>(state::Document)) {
        const auto viewport = pending->Viewport;
        PrepareSelectionViewport(r, viewport);
        const auto extent = RenderExtentPx(r, viewport);
        const auto box_px = std::pair{SelectionPixel(vec2{extent.x, extent.y}, pending->Box.first), SelectionPixel(vec2{extent.x, extent.y}, pending->Box.second)};
        const bool additive = pending->Additive;
        r.remove<PendingBoxSelect>(state::Document);

        const auto &interaction = r.get<const Interaction>(state::Document);
        const bool element_mode = interaction.Mode == InteractionMode::Edit && !IsBoneEditMode(r);
        if (additive && !r.all_of<AdditiveBoxSelectBaseline>(state::Document)) {
            auto &baseline = r.emplace<AdditiveBoxSelectBaseline>(state::Document);
            if (interaction.Mode == InteractionMode::Pose || IsBoneEditMode(r)) {
                for (const auto e : r.view<BoneSelection>()) baseline.BoneSelections.emplace_back(e, r.get<BoneSelection>(e));
            } else if (!element_mode) {
                for (const auto e : r.view<Selected>()) baseline.SelectedEntities.emplace_back(e);
                for (const auto [e, selection] : r.view<const PlacementSelection>().each()) baseline.Placements.emplace(e, selection.Placements);
            }
        }
        if (element_mode) {
            const auto ranges = GetElementRangesForSelected(r);
            if (!additive) {
                for (const auto &range : ranges) r.remove<MeshActiveElement>(range.MeshEntity);
            }
            RunBoxSelectElements(r, viewport, ranges, r.get<const EditMode>(state::Document).Value, box_px, additive);
            for (const auto &range : ranges) action::nodes::CaptureActiveSelection(r, range.MeshEntity);
        } else {
            const bool bone_mode = interaction.Mode == InteractionMode::Pose || IsBoneEditMode(r);
            const auto hits = ResolveHits(r, RunBoxSelect(r, viewport, box_px), bone_mode, true);
            const auto *baseline = additive ? r.try_get<const AdditiveBoxSelectBaseline>(state::Document) : nullptr;
            // The position of each targeted entity in the targets.
            std::unordered_map<state::Entity, uint32_t> target;
            if (bone_mode) {
                std::vector<std::pair<state::Entity, BoneSelection>> parts;
                if (baseline) {
                    for (const auto &[e, sel] : baseline->BoneSelections) {
                        if (!r.valid(e) || !target.emplace(e, uint32_t(parts.size())).second) continue;
                        parts.emplace_back(e, sel);
                    }
                }
                for (const auto &hit : hits) {
                    const auto sel = BoneSelection::From(std::get<BoneHit>(hit).Part);
                    if (const auto [at, added] = target.emplace(HitEntity(hit), uint32_t(parts.size())); !added) {
                        auto &part = parts[at->second].second;
                        part = additive ? part | sel : sel;
                    } else {
                        parts.emplace_back(HitEntity(hit), sel);
                    }
                }
                std::vector<state::Entity> deselected;
                for (const auto e : r.view<const BoneSelection>()) {
                    if (!target.contains(e)) deselected.emplace_back(e);
                }
                for (const auto e : deselected) r.remove<BoneSelection>(e);
                for (const auto &[e, sel] : parts) {
                    const auto *current = r.try_get<const BoneSelection>(e);
                    if (!current) r.emplace<BoneSelection>(e, sel);
                    else if (*current != sel) r.replace<BoneSelection>(e, sel);
                }
            } else {
                // Intentional direct mutation outside Apply: the box resolves on the GPU after its action applied, and the selection takes what it holds.
                // A placement selection takes the boxed placements and keeps its active placement.
                std::map<state::Entity, std::set<uint32_t>> placements;
                std::vector<state::Entity> targets;
                const auto add = [&](state::Entity e) {
                    if (target.emplace(e, uint32_t(targets.size())).second) targets.push_back(e);
                };
                if (baseline) {
                    for (const auto e : baseline->SelectedEntities) {
                        if (r.valid(e)) add(e);
                    }
                    for (const auto &[e, selected] : baseline->Placements) {
                        if (r.valid(e)) placements.emplace(e, selected);
                    }
                }
                for (const auto &hit : hits) {
                    if (const auto *placement = std::get_if<PlacementHit>(&hit)) placements[placement->Entity.Value].insert(placement->Placement);
                    else add(HitEntity(hit));
                }
                std::vector<state::Entity> deselected;
                for (const auto e : r.view<const Selected>()) {
                    if (!target.contains(e)) deselected.emplace_back(e);
                }
                for (const auto e : deselected) r.remove<Selected>(e);
                for (const auto e : targets) {
                    if (!r.all_of<Selected>(e)) r.emplace<Selected>(e);
                }
                for (const auto e : r.view<const PlacementSelection>()) placements.try_emplace(e);
                for (auto &[e, selected] : placements) {
                    const auto *current = r.try_get<const PlacementSelection>(e);
                    const auto active = current ? current->Active : InvalidOffset;
                    if (selected.empty() && active == InvalidOffset) r.remove<PlacementSelection>(e);
                    else if (!current) r.emplace<PlacementSelection>(e, std::move(selected), active);
                    else if (current->Placements != selected) r.replace<PlacementSelection>(e, std::move(selected), active);
                }
            }
        }
    }
}

// The entities of the set with an active clip, sorted.
std::vector<state::Entity> AnimatedEntities(const state::Registry &r, const state::DirtySet &entities) {
    std::vector<state::Entity> animated;
    state::ForEachMarked(r.view<const AnimationClips>(), entities, [&](state::Entity e) {
        if (animation::ActiveClip(r, r.get<const AnimationClips>(e))) animated.push_back(e);
    });
    std::ranges::sort(animated);
    return animated;
}

// Whether a bone of the armature object has a constraint, which reads world transforms.
bool HasBoneConstraint(const state::Registry &r, const ArmatureObject &arm_obj) {
    return std::ranges::any_of(arm_obj.BoneEntities, [&](state::Entity b) {
        const auto *constraints = r.try_get<const BoneConstraints>(b);
        return constraints && !constraints->Stack.empty();
    });
}

// The armature objects of the bones of the set, sorted.
// A restore can give a block's base another kind before the block publishes again, so a placed bone can lack its armature here.
std::vector<state::Entity> ArmaturesOf(const state::Registry &r, const state::DirtySet &bones) {
    std::vector<state::Entity> armatures;
    for (const auto b : bones) {
        if (const auto *armature = r.try_get<const SubElementOf>(b); armature && r.all_of<BoneIndex>(b)) armatures.push_back(armature->Parent);
    }
    SortUnique(armatures);
    return armatures;
}

// Gives each armature object with bones and no pose state one, and returns the objects it gave one.
std::vector<state::Entity> CreatePoseStates(state::Registry &r) {
    std::vector<state::Entity> created;
    for (const auto [arm_obj_entity, arm_obj] : r.view<const ArmatureObject>().each()) {
        const auto *armature = r.try_get<const Armature>(arm_obj.Entity);
        if (!armature || armature->Bones.empty() || r.all_of<ArmaturePoseState>(arm_obj_entity)) continue;
        r.emplace<ArmaturePoseState>(arm_obj_entity, ArmaturePoseState{.BonePoseWorld = std::vector<mat4>(armature->Bones.size(), I4)});
        created.emplace_back(arm_obj_entity);
    }
    return created;
}

// Derives the pose of each bone of the armature object from its armature's rest, and outside Edit mode from its delta and constraints.
// Returns whether a bone's posed world transform changed.
bool PoseBones(state::Registry &r, state::Entity arm_obj_entity, bool edit_mode) {
    const auto &arm_obj = r.get<const ArmatureObject>(arm_obj_entity);
    const auto &armature = r.get<const Armature>(arm_obj.Entity);
    auto &pose_state = r.edit<ArmaturePoseState>(arm_obj_entity);
    const mat4 armature_world_inv = HasBoneConstraint(r, arm_obj) ? Inverse(ToMatrix(*WorldTransformOf(r, arm_obj_entity))) : I4;
    pose_state.BonePoseWorld.resize(armature.Bones.size(), I4);
    bool changed = false;
    for (uint32_t i = 0; i < arm_obj.BoneEntities.size(); ++i) {
        const auto b = arm_obj.BoneEntities[i];
        const auto &rest = armature.Bones[i].RestLocal;
        const uint32_t parent = armature.Bones[i].ParentIndex;
        const mat4 parent_pose_world = parent == InvalidBoneIndex ? I4 : pose_state.BonePoseWorld[parent];
        const auto local = edit_mode ? rest : [&] {
            const auto posed = ComposeWithDelta(rest, r.get<const BoneDelta>(b).Value);
            const auto *constraints = r.try_get<const BoneConstraints>(b);
            return constraints ? ApplyBoneConstraints(r, *constraints, posed, parent_pose_world, armature_world_inv) : posed;
        }();
        const Transform pose{local.P, local.R, rest.S};
        // The pose compares by its bits, so a value equal to the current one in other bits, such as a zero of the other sign, still writes, and a cold open derives the same bits.
        if (const auto *current = r.try_get<const PosedLocal>(b); !current) r.emplace<PosedLocal>(b, pose);
        else if (std::memcmp(&current->Value, &pose, sizeof(Transform)) != 0) r.replace<PosedLocal>(b, pose); // NOLINT(bugprone-suspicious-memory-comparison)
        const mat4 world = parent_pose_world * ToMatrix(local);
        changed |= pose_state.BonePoseWorld[i] != world;
        pose_state.BonePoseWorld[i] = world;
    }
    return changed;
}

// The instances of a scene partitioned by the links of its lights that exclude them.
// Each part with an excluding link is a link cell, whose instance mask bit lies above the plain and volume bits.
// A light skips the surfaces of the cells its light link excludes, and its shadow rays pass the cells its shadow link excludes.
struct LinkCells {
    std::vector<uint32_t> Slots; // The cell bit of each instance slot, empty when no link excludes an instance
    uint32_t EnvironmentShadowCells{};
    std::vector<std::string> Unlinked; // The links past the cell capacity, which act as if unlinked
};
constexpr uint32_t FirstLinkCellBit{2}, LinkCellCapacity{30};

// Adds each light's excluded cells to its record's LightCells and ShadowCells, with the records in the lights' order.
LinkCells LinkCellsOf(const state::Registry &r, state::Entity scene, std::span<const state::Entity> lights, std::span<LightRecord> records, uint32_t slot_count) {
    struct Link {
        const LinkCollection *Collection;
        uint32_t Light; // Its index in the lights, or their count for the environment's
        bool Shadow;
    };
    std::vector<Link> links;
    for (uint32_t i = 0; i < lights.size(); ++i) {
        if (const auto *of = r.try_get<const LightLinks>(lights[i])) {
            if (of->Light != LinkCollection{}) links.push_back({&of->Light, i, false});
            // A light whose shadow link excludes every object traces no shadow rays.
            if (!of->Shadow.IncludeRoot && std::ranges::none_of(of->Shadow.Rules, [](const auto &rule) { return rule.second; })) records[i].ShadowCells = ~0u;
            else if (of->Shadow != LinkCollection{}) links.push_back({&of->Shadow, i, true});
        }
    }
    if (const auto *of = r.try_get<const LightLinks>(scene); of && of->Shadow != LinkCollection{}) links.push_back({&of->Shadow, uint32_t(lights.size()), true});
    LinkCells cells;
    if (links.empty()) return cells;

    std::vector<state::Entity> objects(slot_count, state::Null);
    for (const auto [e, render] : r.view<const RenderInstance>().each()) {
        if (render.BufferIndex < slot_count) objects[render.BufferIndex] = e;
    }
    // The links that exclude each slot's instance, in link order.
    std::vector<std::vector<uint32_t>> signatures(slot_count);
    for (uint32_t l = 0; l < links.size(); ++l) {
        const auto &collection = *links[l].Collection;
        auto next = signatures;
        for (uint32_t slot = 0; slot < slot_count; ++slot) {
            bool included = collection.IncludeRoot;
            for (auto e = objects[slot]; e != state::Null; e = ParentOrNull(r, e)) {
                if (const auto rule = collection.Rules.find(e); rule != collection.Rules.end()) {
                    included = rule->second;
                    break;
                }
            }
            if (objects[slot] != state::Null && !included) next[slot].push_back(l);
        }
        std::set<std::vector<uint32_t>> distinct;
        for (const auto &signature : next) {
            if (!signature.empty()) distinct.insert(signature);
        }
        if (distinct.size() > LinkCellCapacity) {
            const auto &link = links[l];
            const auto owner = link.Light == lights.size() ? std::format("the image light of scene '{}'", GetName(r, scene)) : std::format("light '{}'", GetName(r, lights[link.Light]));
            cells.Unlinked.push_back(std::format("the {} link of {}", link.Shadow ? "shadow" : "light", owner));
            continue;
        }
        signatures = std::move(next);
    }
    std::map<std::vector<uint32_t>, uint32_t> bits;
    cells.Slots.assign(slot_count, 0u);
    for (uint32_t slot = 0; slot < slot_count; ++slot) {
        if (!signatures[slot].empty()) cells.Slots[slot] = bits.try_emplace(signatures[slot], 1u << (FirstLinkCellBit + uint32_t(bits.size()))).first->second;
    }
    if (bits.empty()) cells.Slots.clear();
    for (const auto &[signature, bit] : bits) {
        for (const auto l : signature) {
            const auto &link = links[l];
            if (link.Light == lights.size()) cells.EnvironmentShadowCells |= bit;
            else (link.Shadow ? records[link.Light].ShadowCells : records[link.Light].LightCells) |= bit;
        }
    }
    return cells;
}

} // namespace

void RequestRender(state::Registry &r, bool disoccludes) {
    for (const auto viewport : r.view<const Viewport>()) {
        if (disoccludes) RequestFrame(r, viewport);
        else r.edit<Viewport>(viewport).RenderRequested = true;
    }
}

void ProcessComponentEvents(state::Registry &r, EventPass pass) {
    const bool rendering = pass == EventPass::Sample || pass == EventPass::Render;
    // A gesture or playback leaves the coarse level-of-detail work its edits invalidate to the settle that follows it.
    const bool deferred = r.Resources.get<const FrameState>().GestureOpen || r.get<const TimelinePlayback>(state::Document).Playing;
    const auto &ctx = r.Resources.get<const mtl::Context>();
    auto &slots = r.Resources.get<mtl::BindlessSet>();
    auto &buffers = r.Resources.get<GpuBuffers>();
    auto &meshes = r.Resources.get<MeshStore>();
    auto &render = meshes.Render();
    auto &textures = r.Resources.get<TextureStore>();
    auto &environments = r.Resources.get<EnvironmentStore>();
    const auto &selection_changes = r.Resources.get<const SelectionChanges>();
    const auto &viewport_changes = r.Resources.get<const ViewportChanges>();
    const auto &scene_changes = r.Resources.get<const SceneChanges>();
    auto &armature_changes = r.Resources.get<ArmatureChanges>();
    const auto &animation_changes = r.Resources.get<const AnimationChanges>();
    const auto &mesh_changes = r.Resources.get<const MeshChanges>();
    const auto &render_changes = r.Resources.get<const RenderChanges>();
    const auto &sound_vertex_changes = r.Resources.get<const SoundVertexChanges>();
    const auto &physics_changes = r.Resources.get<const PhysicsChanges>();
    const profile::CpuScope profile_scope{"ProcessEvents"};

    // Submit before host reads of GPU results.
    mtl::ComputeChain chain{buffers.Ctx};
    // Classify: the new meshes' corner classification plans and normal membership.
    const auto classify = [&] { chain.Submit(); };
    // Construct: an edit commit's changed vertices, and the staged meshlet refits the hierarchy repair reads.
    const auto construct = [&] { chain.Submit(); };
    // Select: derived normals, selection aggregates and selection summaries.
    const auto select = [&] { chain.Submit(); };
    // End: every value the frame reads.
    const auto end = [&] { chain.Submit(); };

    // A change can change which materials a scene draws and the lobes they make live.
    bool shading_changed = pass == EventPass::Restore;
    const auto request = [&](bool disoccludes = true) {
        RequestRender(r, disoccludes);
        shading_changed = true;
    };
    // Motion, poses, weights and selection draw the materials already drawn.
    const auto redraw = [&r](bool disoccludes = true) { RequestRender(r, disoccludes); };

    std::unordered_set<state::Entity> bone_state_dirty;

    ProcessObjectRemovals(r);

    // Playback advances the current frame before the graphs cook and the poses evaluate at it.
    if (const auto &playback = r.get<const TimelinePlayback>(state::Document); playback.Playing && pass == EventPass::Frame && playback.CurrentFrame == r.get<const LastEvaluatedFrame>(state::Document).Value) {
        const auto &range = r.get<const TimelineRange>(state::Document);
        const auto &frame_state = r.Resources.get<const FrameState>();
        auto &pf = r.edit<PlaybackFrame>(state::Document).Value;
        const float step = frame_state.FixedFrameStep ? 1.f : frame_state.DeltaTime * range.Fps;
        pf += playback.Reverse ? -step : step;
        if (pf > float(range.EndFrame)) pf = float(range.StartFrame);
        else if (pf < float(range.StartFrame)) pf = float(range.EndFrame);
        const auto new_frame = int(std::floor(pf));
        if (new_frame != playback.CurrentFrame) r.patch<TimelinePlayback>(state::Document, [&](auto &p) { p.CurrentFrame = new_frame; });
    }
    // The animation evaluates at the current frame where it changed or the clips changed, and for each render sample.
    // A restore evaluates the poses alone, since history restores the other fields.
    const auto &playback = r.get<const TimelinePlayback>(state::Document);
    auto &pf = r.edit<PlaybackFrame>(state::Document).Value;
    if (pass == EventPass::Restore || (!rendering && !playback.Playing)) pf = float(playback.CurrentFrame);
    const int evaluated_from = r.edit<LastEvaluatedFrame>(state::Document).Value;
    const bool anim_advanced = pass != EventPass::Restore && !rendering && (playback.CurrentFrame != evaluated_from || !animation_changes.Edited.empty());
    const bool restore_poses = pass == EventPass::Restore && (playback.CurrentFrame != evaluated_from || AnyChanged(animation_changes.Edited, scene_changes.TransformDirty));
    if (anim_advanced || pass == EventPass::Restore) r.edit<LastEvaluatedFrame>(state::Document).Value = playback.CurrentFrame;
    // Display frames are 1-based, and motion-blur samples keep their fractional frame.
    const float eval_seconds = pass == EventPass::Sample ? std::max(0.f, pf - 1.f) / r.get<const TimelineRange>(state::Document).Fps : animation::FrameSeconds(r, playback.CurrentFrame);
    // A registry that borrows its shading leaves the textures, environments and sampler anisotropy to their owner.
    const bool owns_shading = OwnsShading(r);
    // The textures of the images that materials and ops read upload after the material programs compile, which tell the channels they read, and before the graphs cook, which sample them.
    const auto sync_textures = [&] {
        if (!owns_shading || (pass != EventPass::Restore && render_changes.Textures.empty() && !AnyChanged(render_changes.Materials))) return;
        std::vector<ImageRead> op_reads;
        // The program of a material graph tells which of its ops' reads take alpha, and every other op's read takes it.
        std::vector<state::Entity> alpha_images;
        for (const auto [e, op] : r.view<const graph::Op>().each()) {
            op_reads.append_range(op.Images | std::views::values);
            const auto *node = r.try_get<const graph::GraphNode>(e);
            if (!node || !r.all_of<graph::MaterialGraph>(node->Graph)) alpha_images.append_range(op.Images | std::views::values | std::views::transform(&ImageRead::ImageEntity));
        }
        for (const auto [_, program] : r.view<const graph::MaterialProgram>().each()) alpha_images.append_range(program.AlphaImages);
        auto sync = SyncTextures(r, op_reads, alpha_images);
        for (auto &failure : sync.Failures) action::Fail(r, std::move(failure));
        if (sync.Reduction) action::Warn(r, std::move(*sync.Reduction));
        if (!sync.Changed.empty()) {
            NoteImageTextures(r, sync.Changed);
            graph::NotePatternImages(r, sync.Changed);
            request();
        }
    };
    // Pending assignments and the active variant's materials write to the drawn records before the graphs cook, which read the materials each mesh draws.
    // A mesh the graphs first cook in this pass takes its assignment and its variant's materials once it has a drawn record.
    std::vector<state::Entity> uncooked_assignments;
    const auto assign_materials = [&](auto &&mesh_entities) {
        for (const auto mesh_entity : mesh_entities) {
            const auto *assignment = r.valid(mesh_entity) ? r.try_get<const MeshMaterialAssignment>(mesh_entity) : nullptr;
            if (!assignment) continue;
            if (!r.all_of<EvaluatedMesh>(mesh_entity)) {
                uncooked_assignments.push_back(mesh_entity);
                continue;
            }
            const auto stored = meshes.Arenas().PrimitiveMaterials.Get(meshes.Get(*DrawnStoreId(r, mesh_entity)).PrimitiveMaterials);
            const auto material = MaterialIndexOf(r, assignment->Material);
            if (assignment->PrimitiveIndex < stored.size() && stored[assignment->PrimitiveIndex] != material) meshes.EditPrimitiveMaterials(*DrawnStoreId(r, mesh_entity))[assignment->PrimitiveIndex] = material;
        }
    };
    assign_materials(mesh_changes.Material);
    std::vector<state::Entity> uncooked_variants;
    const auto select_variants = [&](auto &&mesh_entities) {
        const auto *mv = r.try_get<const MaterialVariants>(state::Document);
        const auto active = mv ? mv->Active : std::nullopt;
        for (const auto mesh_entity : mesh_entities) {
            if (!r.all_of<EvaluatedMesh>(mesh_entity)) {
                uncooked_variants.push_back(mesh_entity);
                continue;
            }
            const auto &mappings = r.get<const MaterialVariantMappings>(mesh_entity);
            const auto primitive_materials = meshes.EditPrimitiveMaterials(*DrawnStoreId(r, mesh_entity));
            for (size_t i = 0; i < std::min(mappings.DefaultMaterials.size(), primitive_materials.size()); ++i) {
                const auto &mapping = mappings.Mappings[i];
                primitive_materials[i] = MaterialIndexOf(r, active && *active < mapping.size() && mapping[*active] ? *mapping[*active] : mappings.DefaultMaterials[i]);
            }
        }
    };
    if (!render_changes.ActiveMaterialVariant.empty()) select_variants(r.view<const MaterialVariantMappings>());
    // In a selection edit, the requests read the edited node's input, which no cook changes, so they apply before the cook, which also cooks their capture.
    // Otherwise they read meshes this pass cooks, so they apply after it.
    const bool selection_editing = r.all_of<graph::SelectionEditing>(state::Document);
    if (selection_editing) ApplyPendingRequests(r);
    // The animated fields, which include bone deltas, evaluate before the graphs cook, which read them.
    // The poses whose inputs the actions and the frame changed derive before the cook for the same reason.
    // A pass that evaluates no other node poses evaluates those of the animated nodes whose pose inputs changed.
    if (anim_advanced || rendering) animation::EvaluateFields(r, eval_seconds);
    if (anim_advanced) r.clear<UnkeyedPose>();
    if (anim_advanced || rendering || restore_poses) animation::EvaluatePoses(r, eval_seconds);
    else animation::EvaluatePoses(r, eval_seconds, AnimatedEntities(r, scene_changes.PoseInputs));
    if (anim_advanced) redraw();
    // The pose inputs written later in the pass pose their nodes again before render state syncs.
    r.Resources.get<SceneChanges>().PoseInputs.clear();
    // The bones of a new pose state or of an armature whose deltas, constraints, rests or interaction mode changed derive here when no constraint reads a world transform.
    const bool posed_rest = r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit, pose_mode_changed = !viewport_changes.InteractionMode.empty();
    const auto early_created_pose_armatures = CreatePoseStates(r);
    const auto pose_triggered = [&] {
        if (pose_mode_changed) return SortedEntities(r.view<const ArmatureObject>());
        auto triggered = early_created_pose_armatures;
        for (const auto *bones : {&armature_changes.BonePose, &armature_changes.BoneConstraints}) triggered.append_range(ArmaturesOf(r, *bones));
        if (!armature_changes.Armature.empty()) {
            for (const auto [arm_obj_entity, arm_obj] : r.view<const ArmatureObject>().each()) {
                if (armature_changes.Armature.contains(arm_obj.Entity)) triggered.push_back(arm_obj_entity);
            }
        }
        SortUnique(triggered);
        return triggered;
    }();
    std::vector<state::Entity> early_posed_armatures, deformed_armatures;
    for (const auto arm_obj_entity : pose_triggered) {
        if (!r.all_of<ArmaturePoseState>(arm_obj_entity) || HasBoneConstraint(r, r.get<const ArmatureObject>(arm_obj_entity))) continue;
        early_posed_armatures.push_back(arm_obj_entity);
        if (PoseBones(r, arm_obj_entity, posed_rest) || pose_mode_changed || std::ranges::contains(early_created_pose_armatures, arm_obj_entity)) deformed_armatures.push_back(arm_obj_entity);
    }
    // The deltas written later in the pass pose their bones again after the world transforms.
    armature_changes.BonePose.clear();
    // The material graphs settle before the graphs cook, which read the attributes each material samples, and again after, for the attribute tables of the cooked records.
    // The instances publish after the cook, which places the objects the graphs generate, and after the animated fields, which port values start from.
    graph::SettleMaterialGraphs(r);
    sync_textures();
    SettleGeometryGraphs(r, pass);
    graph::SettleMaterialGraphs(r);
    if (pass != EventPass::Restore) CollectUnplacedSubgraphs(r);
    PublishSubgraphInstances(r, pass == EventPass::Restore);
    ProcessObjectRemovals(r);
    assign_materials(std::exchange(uncooked_assignments, {}));
    select_variants(std::exchange(uncooked_variants, {}));
    if (pass == EventPass::Restore) r.Resources.get<FrameState>().Scene = ActingScene(r);
    // The active viewport takes an action's view setup before the records derive from its display.
    if (const auto viewport = FindActiveViewport(r); viewport != state::Null) TakePendingViewSetup(r, viewport);
    else r.remove<PendingViewSetup>(state::Document);
    auto &scene_state = r.Resources.get<GpuSceneState>();
    const auto displays = VisibleDisplays(r);
    const bool displays_changed = std::exchange(scene_state.Displays, displays) != displays;
    // A newly shown scene's states take each slot's state from the slot state pass below, and each bone's from the bone pass.
    const bool scenes_changed = SyncShownScenes(r);
    if (scenes_changed) {
        for (const auto arm : r.view<const ArmatureObject>()) bone_state_dirty.insert(arm);
        request();
    }

    auto &frame_state = r.Resources.get<FrameState>();
    auto &gpu = r.Resources.get<mtl::Gpu>();
    auto &libraries = gpu.get<mtl::LibraryCache>();
    if (std::exchange(frame_state.RecompileShaders, false)) DropCompiledShaders(gpu);
    if (std::exchange(frame_state.ShaderEpoch, libraries.Epoch) != libraries.Epoch) {
        for (const auto [_, viewport] : r.view<Viewport>().each()) {
            if (viewport.Targets.RayTracing) viewport.Targets.RayTracing->Frames = 0;
            if (viewport.Targets.Shadows) viewport.Targets.Shadows->Frames = 0;
        }
        graph::ResetPrograms(r);
        if (owns_shading) RebuildStudioEnvironments(r);
        request();
    }

    if (owns_shading && !render_changes.SceneLighting.empty()) ReleaseOrphanEnvironments(r);
    // The source of each shown scene's image light loads once, and a source that fails leaves its scene the empty world.
    for (const auto scene : r.view<const SceneBuffers, const ImageLight>()) {
        if (!owns_shading) break;
        const auto &source = r.get<const ImageLight>(scene).Source;
        if (std::ranges::contains(environments.Imported, source, [](const auto &entry) -> const ImageLightSource & { return entry.first; })) continue;
        request();
        auto environment = MaterializeImageLight(r, source);
        if (!environment) action::Fail(r, std::format("Cannot load the image light: {}", environment.error()));
        environments.Imported.emplace_back(source, environment ? std::optional{std::move(*environment)} : std::nullopt);
    }
    // Process pending handlers before consuming the reactive trackers they update.
    if (!selection_editing) ApplyPendingRequests(r);
    // The animated nodes whose pose inputs changed after the cook, such as the placed entities the instances published, evaluate their poses before render state syncs.
    animation::EvaluatePoses(r, eval_seconds, AnimatedEntities(r, scene_changes.PoseInputs));

    // Render instances derive after publication, object removal and the animation updates of visibility.
    DeriveRenderInstances(r);
    auto sync = SyncModelsBuffers(r);
    if (sync.SlotsChanged) {
        request();
        // The primaries derive later in the pass, so a restore can leave a mesh here that it destroyed.
        for (const auto &[mesh_entity, _] : r.get<const EditPrimaries>(state::Document).All) {
            if (r.valid(mesh_entity)) r.emplace_or_replace<MeshDisplayDirty>(mesh_entity);
        }
    }
    if (!sync.NewlyInserted.empty()) {
        const auto records = buffers.Instances.RecordBuffer.GetMutableSpan<InstanceRecord>();
        for (const auto object_entity : sync.NewlyInserted) {
            if (const auto *force = r.try_get<const VertexForce>(object_entity)) records[r.get<const RenderInstance>(object_entity).BufferIndex].ExcitedVertex = force->Vertex;
        }
    }

    // The armature objects created after the cook, such as the placed entities the instances published, take their pose states here.
    const auto created_pose_armatures = [&] {
        auto created = CreatePoseStates(r);
        created.append_range(early_created_pose_armatures);
        return created;
    }();

    {
        uint32_t total_joints = 0;
        std::vector<state::Entity> pending_armatures;
        for (const auto [arm_obj_entity, arm_obj_comp] : r.view<const ArmatureObject>().each()) {
            const auto *pose_state = r.try_edit<ArmaturePoseState>(arm_obj_entity);
            if (!pose_state || !pose_state->GpuDeformRanges.empty()) continue;
            const auto *armature = r.try_get<const Armature>(arm_obj_comp.Entity);
            if (armature && !armature->Skins.empty()) {
                for (const auto &skin : armature->Skins) total_joints += skin.OrderedJointNodeIndices.size();
                pending_armatures.emplace_back(arm_obj_entity);
            }
        }
        buffers.ArmatureDeformBuffer.ReserveAdditional(total_joints);
        for (const auto arm_obj_entity : pending_armatures) {
            auto &pose_state = r.edit<ArmaturePoseState>(arm_obj_entity);
            const auto &armature = r.get<const Armature>(r.get<const ArmatureObject>(arm_obj_entity).Entity);
            pose_state.GpuDeformRanges.reserve(armature.Skins.size());
            for (const auto &skin : armature.Skins) {
                pose_state.GpuDeformRanges.emplace_back(buffers.ArmatureDeformBuffer.Allocate(skin.OrderedJointNodeIndices.size()));
            }
        }
        if (!pending_armatures.empty()) {
            for (const auto [_, geometry, modifier] : r.view<const ObjectGeometry, const ArmatureModifier>().each()) {
                if (std::ranges::contains(pending_armatures, modifier.ArmatureObjectEntity)) r.emplace_or_replace<MeshLayoutDirty>(geometry.Entity);
            }
            request();
        }
    }

    std::unordered_set<state::Entity> dirty_sound_selection_meshes;

    for (const auto object : armature_changes.SkinBinding) {
        if (const auto *geometry = r.try_get<const ObjectGeometry>(object)) r.emplace_or_replace<MeshLayoutDirty>(geometry->Entity);
    }

    if (auto shading = EncodeNewMeshShading(r, chain)) {
        classify();
        DeriveNewMeshShading(r, chain, *shading);
    }
    if (!r.view<const AuthoredCornerNormals>().empty()) {
        select();
        FinalizeAuthoredShading(r, chain);
    }
    // New, restored and rebuilt meshes and new bone meshes build their meshlets in one batch after the geometry block.
    std::vector<state::Entity> meshlet_meshes{sync.NewMeshEntities}, bone_mesh_entities;
    if (!sync.NewMeshEntities.empty()) request();

    if (!sync.NewExtrasEntities.empty()) {
        static const auto bone = primitive::BoneOctahedron(1.f);
        static const auto &bone_faces = bone.Mesh.FaceCorners;
        static const auto bone_verts = iota(0u, uint32_t(bone.Mesh.Positions.size())) | to<std::vector>();
        static const auto sphere = primitive::BoneSphereDisc();
        static const auto &sphere_faces = sphere.Mesh.FaceCorners;
        static const auto sphere_verts = iota(0u, uint32_t(sphere.Mesh.Positions.size())) | to<std::vector>();

        uint32_t total_face = 0, total_edge = 0;
        for (const auto entity : sync.NewExtrasEntities) {
            if (r.all_of<ArmatureObject>(entity)) {
                total_face += bone_faces.size();
                total_edge += bone.AdjacencyIndices.size();
            } else if (r.all_of<BoneJoint>(entity)) {
                total_face += sphere_faces.size();
                total_edge += sphere.OutlineIndices.size();
            }
        }
        render.ExtrasFaces.ReserveAdditional(total_face);
        render.ExtrasEdges.ReserveAdditional(total_edge);

        for (auto entity : sync.NewExtrasEntities) {
            if (r.all_of<ArmatureObject>(entity)) {
                meshes.SetExtrasIndices(*DrawnStoreId(r, entity), bone_faces, bone.AdjacencyIndices);
                bone_mesh_entities.emplace_back(entity);
            } else if (r.all_of<BoneJoint>(entity)) {
                meshes.SetExtrasIndices(*DrawnStoreId(r, entity), sphere_faces, sphere.OutlineIndices);
                bone_mesh_entities.emplace_back(entity);
            }
        }
        request();
    }

    if (scenes_changed || sync.SlotsChanged ||
        AnyChanged(render_changes.SceneLight, render_changes.InstanceVisibility, render_changes.InstanceDestroyed, scene_changes.Hierarchy, scene_changes.Membership)) {
        const auto light_entities = SortedEntities(r.view<const SceneLight, const ObjectGeometry, const RenderInstance>());
        const auto same_shape = [](const LightRecord &a, const LightRecord &b) {
            return a.Type == b.Type && a.Size == b.Size && a.Range == b.Range && a.InnerConeCos == b.InnerConeCos && a.OuterConeCos == b.OuterConeCos;
        };
        std::vector<LightRecord> records;
        std::vector<state::Entity> drawn;
        const auto slot_count = buffers.Instances.TransformBuffer.Count<Transform>();
        for (const auto scene : r.view<const SceneBuffers>()) {
            records.clear();
            drawn.clear();
            for (const auto entity : light_entities) {
                const auto slot = r.get<const RenderInstance>(entity).BufferIndex;
                if (slot == UINT32_MAX || HiddenIn(r, entity, scene)) continue;
                drawn.push_back(entity);
                const auto &light = r.get<const SceneLight>(entity);
                records.push_back({
                    .TransformSlotOffset = {buffers.Instances.TransformBuffer.Slot, slot},
                    .Range = light.Range,
                    .Color = light.Color,
                    .Intensity = light.Intensity,
                    .InnerConeCos = std::cos(light.InnerConeAngle),
                    .OuterConeCos = std::cos(light.OuterConeAngle),
                    .Type = light.Type,
                    .Size = light.Size,
                    .ShadowSize = light.Type == LightType::Directional ? numeric::Radians(std::clamp(light.AngularDiameter, 0.f, 360.f) * 0.5f) : light.Radius,
                });
            }
            auto cells = LinkCellsOf(r, scene, drawn, records, slot_count);
            auto &shown = r.edit<SceneBuffers>(scene);
            if (!std::ranges::equal(shown.Lights.GetSpan<LightRecord>(), records, same_shape)) scene_state.OverlayJobsDirty = true;
            std::ranges::copy(records, shown.Lights.SetCount<LightRecord>(uint32_t(records.size())).begin());
            std::ranges::copy(cells.Slots, shown.Links.SetCount<uint32_t>(uint32_t(cells.Slots.size())).begin());
            shown.EnvironmentShadowCells = cells.EnvironmentShadowCells;
            if (cells.Unlinked != shown.UnlinkedCollections) {
                for (const auto &link : cells.Unlinked) action::Warn(r, std::format("{} takes no link cell, since a scene holds at most {} distinct sets of linked objects. It acts as if it linked every object.", link, LinkCellCapacity));
                shown.UnlinkedCollections = std::move(cells.Unlinked);
            }
        }
        request();
    }

    if (!viewport_changes.TransformEnd.empty() && r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit && FindArmatureObject(r, FindActiveEntity(r)) == state::Null) {
        r.remove<PendingTransform>(state::Document);
    }

    UpdateMeshColliders(r);
    if (pass != EventPass::Restore) {
        std::vector<state::Entity> to_rederive;
        for (const auto e : physics_changes.ColliderPolicy) to_rederive.push_back(e);
        for (const auto mesh_entity : mesh_changes.Geometry) to_rederive.append_range(MeshCollidersOf(r, mesh_entity));
        SortUnique(to_rederive);
        // Fitted colliders read their meshes' vertex bounds from the selection aggregates.
        if (!to_rederive.empty()) select();
        RederiveColliders(r, to_rederive);
    }

    // Non-bone nodes recompose before physics and constraints read them, and bones recompose after their poses apply below.
    const auto &transform_dirty = scene_changes.TransformDirty;
    r.Resources.get<SceneChanges>().TransformDirtyLater.clear();
    std::vector<state::Entity> dirty_bones;
    {
        std::vector<state::Entity> roots;
        state::ForEachMarked(r.view<const BoneIndex>(), transform_dirty, [&](state::Entity e) { dirty_bones.push_back(e); });
        for (const auto e : transform_dirty.Documents()) {
            if (!r.all_of<BoneIndex>(e)) roots.push_back(e);
        }
        for (const auto e : sync.NewlyInserted) {
            if (!transform_dirty.contains(e) && !r.all_of<SubElementOf>(e)) roots.push_back(e);
        }
        if (!transform_dirty.empty() || !roots.empty()) RecomputeWorldTransforms(r, roots, r.view<const BodyPoseCache>() | to<std::vector>(), {}, &transform_dirty);
    }

    if (!rendering) {
        physics::ProcessChanges(r);
        ApplyCompletedModalSolves(r, pass);
    }

    { // Runs before InteractionMode changes apply because selection can change the mode.
        const auto interaction_mode = r.get<const Interaction>(state::Document).Mode;
        auto &enabled_modes = r.edit<EnabledInteractionModes>(state::Document).Value;
        if (r.view<const SoundVertices>().empty()) {
            if (interaction_mode == InteractionMode::Excite) SetInteractionMode(r, *enabled_modes.begin());
            enabled_modes.erase(InteractionMode::Excite);
        } else if (!sound_vertex_changes.Vertices.empty()) {
            enabled_modes.insert(InteractionMode::Excite);
            if (interaction_mode == InteractionMode::Excite) {
                for (const auto e : sound_vertex_changes.Vertices) {
                    if (const auto *geometry = r.valid(e) ? r.try_get<const ObjectGeometry>(e) : nullptr) dirty_sound_selection_meshes.insert(geometry->Entity);
                }
                request();
            } else if (!r.DocumentReadOnly) {
                // New sound vertices show in Excite mode, and a restore brings back the mode it held.
                SetInteractionMode(r, InteractionMode::Excite);
            }
        }
    }

    {
        const auto &selected_tracker = selection_changes.Selected;
        const auto &active_tracker = selection_changes.ActiveObject;
        const auto mode = r.get<const Interaction>(state::Document).Mode;
        if ((!selected_tracker.empty() || !active_tracker.empty()) && mode == InteractionMode::Edit) scene_state.EditPositionsPending = true;
        if (const auto element = r.get<const EditMode>(state::Document).Value; mode == InteractionMode::Edit && element != Element::None && !selected_tracker.empty()) {
            std::vector<state::Entity> converting;
            for (const auto e : selected_tracker) {
                const auto *geometry = r.valid(e) && r.all_of<Selected>(e) ? r.try_get<const ObjectGeometry>(e) : nullptr;
                if (!geometry || !r.all_of<MeshElementSelection>(geometry->Entity)) continue;
                const auto id = *DrawnStoreId(r, geometry->Entity);
                if (meshes.Get(id).SelectionSummary.Count && meshes.GetSelectionSummary(id).Mode != element) converting.push_back(geometry->Entity);
            }
            SortUnique(converting);
            if (!converting.empty()) select();
            ConvertElementSelections(r, converting, element);
        }
        if (!selected_tracker.empty() || (!active_tracker.empty() && mode != InteractionMode::Object)) redraw(mode == InteractionMode::Edit);

        // The slots that follow an object take its selection, and those that follow a source or owner its visibility.
        // New slots take their states here, and a rescope or a newly shown scene restates every slot.
        std::vector<state::Entity> reselected;
        for (const auto *tracker : {&selected_tracker, &active_tracker}) {
            for (const auto object_entity : *tracker) {
                reselected.push_back(object_entity);
                if (const auto arm = FindArmatureObject(r, object_entity); arm != state::Null) bone_state_dirty.insert(arm);
            }
        }
        SortUnique(reselected);
        const auto rehidden = render_changes.InstanceVisibility.Documents() | to<std::vector>();
        auto placed = sync.NewlyInserted;
        placed.append_range(sync.Made);
        SortUnique(placed);
        const bool rescoped = scenes_changed || AnyChanged(scene_changes.Hierarchy, scene_changes.Membership);
        const auto writes = WriteSlotStates(r, reselected, rehidden, placed, rescoped);
        for (const auto arm : writes.Armatures) bone_state_dirty.insert(arm);
        // A newly shown or removed scene changes where each slot draws, so every mesh retallies.
        if (scenes_changed) {
            for (const auto mesh_entity : r.view<const ModelsBuffer>()) RetallyMesh(r, mesh_entity);
        }
        if (writes.Changed & InstanceStateHidden) request();
        else if (writes.Changed || !reselected.empty() || !rehidden.empty()) redraw();
    }
    {
        const auto &bone_sel_tracker = selection_changes.BoneSelection;
        if (!bone_sel_tracker.empty()) {
            redraw(false);
            for (const auto bone_entity : bone_sel_tracker) {
                if (const auto arm = FindArmatureObject(r, bone_entity); arm != state::Null) bone_state_dirty.insert(arm);
            }
        }
    }
    const auto interaction_mode = r.get<const Interaction>(state::Document).Mode;
    const bool is_edit_mode = interaction_mode == InteractionMode::Edit;

    const auto orbit_to_active = [&](state::Entity object_entity, Element element, uint32_t handle, bool canonical) {
        const auto world_pos = ComputeElementWorldPosition(r, object_entity, element, handle, canonical);
        for (const auto [viewport, orbit, camera] : r.view<const OrbitToActive, const ViewCameraState>().each()) {
            if (!orbit.Value) continue;
            if (const auto dir = world_pos - camera.Active.Target; Dot(dir, dir) >= 1e-6f) {
                r.patch<ViewCameraState>(viewport, [&](ViewCameraState &state) { state.Active.SetTargetDirection(Normalize(dir)); });
            }
        }
    };

    if (const auto &tracker = selection_changes.MeshActiveElement; !tracker.empty()) {
        const auto edit_mode = r.get<const EditMode>(state::Document).Value;
        const auto active_entity = FindActiveEntity(r);
        const auto *active_geometry = r.try_get<ObjectGeometry>(active_entity);
        for (const auto mesh_entity : tracker) {
            if (const auto *active_element = r.try_get<MeshActiveElement>(mesh_entity);
                active_element && edit_mode != Element::None && active_geometry && active_geometry->Entity == mesh_entity) {
                orbit_to_active(active_entity, edit_mode, active_element->Handle, is_edit_mode);
            }
            if (interaction_mode == InteractionMode::Excite) dirty_sound_selection_meshes.insert(mesh_entity);
        }
    }
    for (const auto object_entity : sound_vertex_changes.VertexForce) {
        if (interaction_mode == InteractionMode::Excite) {
            if (const auto *inst = r.try_get<ObjectGeometry>(object_entity)) dirty_sound_selection_meshes.insert(inst->Entity);
        }
        if (const auto *ev = r.try_get<VertexForce>(object_entity)) orbit_to_active(object_entity, Element::Vertex, ev->Vertex, false);
    }
    for (const auto object_entity : sound_vertex_changes.Updated) {
        if (interaction_mode == InteractionMode::Excite) {
            if (const auto *inst = r.try_get<const ObjectGeometry>(object_entity)) dirty_sound_selection_meshes.insert(inst->Entity);
        }
    }
    // Camera overlays use the lenses evaluated by animation above.
    if (!render_changes.CameraLens.empty()) {
        scene_state.OverlayJobsDirty = true;
        request();
    }
    std::vector<state::Entity> material_meshes;
    // A mesh is tracked for its pending assignment, or for slots a deleted material left.
    for (const auto mesh_entity : mesh_changes.Material) {
        if (r.valid(mesh_entity) && r.all_of<EvaluatedMesh>(mesh_entity)) material_meshes.push_back(mesh_entity);
    }
    if (!render_changes.ActiveMaterialVariant.empty()) {
        for (const auto e : r.view<const MaterialVariantMappings>()) material_meshes.push_back(e);
    }
    // A geometry whose material slots changed shows them on its node.
    for (const auto mesh_entity : material_meshes) r.Resources.get<graph::GraphChanges>().Nodes.emplace(mesh_entity);
    const bool every_mesh = (AnyChanged(render_changes.Materials) || displays_changed) && RefreshMaterialLodAttributes(r);
    if (every_mesh || !render_changes.ObjectMaterials.empty()) {
        material_meshes.clear();
        for (const auto entity : r.view<const EvaluatedMesh>()) material_meshes.push_back(entity);
        for (const auto [_, owned] : r.view<const graph::GraphOwnedMesh>().each()) {
            if (r.valid(owned.MeshEntity)) material_meshes.push_back(owned.MeshEntity);
        }
    }
    if (!material_meshes.empty()) {
        SortUnique(material_meshes);
        if (pass != EventPass::Restore) RefreshClusterLodAttributes(r, chain, material_meshes);
        for (const auto e : material_meshes) r.emplace_or_replace<MeshDisplayDirty>(e);
        request();
    }
    // A gesture or playback keeps the position edit work its next frame reuses.
    if (!is_edit_mode && (!r.view<const MeshletPositionsDirty>().empty() || (!deferred && (!r.view<const MeshEditWork>().empty() || !r.view<const ClusterLodDirty>().empty())))) {
        auto edited = r.view<const MeshletPositionsDirty>() | to<std::vector>();
        if (!edited.empty() || !r.view<const ClusterLodDirty>().empty()) {
            StageDirtyPositionMeshlets(r, chain, edited);
            // Staged refits complete before their traversal nodes and memberships repair.
            construct();
            // The settle that ends a gesture repairs the coarse groups it left dirty, which draw as their finer clusters until then.
            if (!deferred) {
                const auto repaired = r.view<const ClusterLodDirty>() | to<std::vector>();
                RepairDirtyClusterGroups(r, chain, repaired);
                edited.insert(edited.end(), repaired.begin(), repaired.end());
            }
        }
        SortUnique(edited);
        RepointMeshInstances(r, edited);
        r.clear<MeshletPositionsDirty>();
        if (!deferred) r.clear<ClusterLodDirty>();
        if (!deferred) {
            for (const auto e : r.view<const MeshEditWork>() | to<std::vector>()) ReleaseMeshEditWork(r, e);
        }
        request();
    }
    if (AnyChanged(mesh_changes.TetMesh, physics_changes.BodyMesh)) {
        scene_state.OverlayJobsDirty = true;
        request();
    }
    if (const auto &tracker = mesh_changes.Geometry; !tracker.empty()) {
        const auto edit_mode = r.get<const EditMode>(state::Document).Value;
        std::vector<ElementRange> reset_ranges, carried_ranges;
        std::vector<state::Entity> edited, ready;
        for (const auto e : tracker) {
            const auto *dirty = r.try_get<const MeshGeometryDirty>(e);
            if (!dirty) continue;
            edited.push_back(e);
            if (dirty->RenderReady) ready.push_back(e);
            else if (!std::ranges::contains(sync.NewMeshEntities, e)) meshlet_meshes.push_back(e);
        }
        RepointMeshInstances(r, ready);
        // Selection bits resize after topology changes, and each mesh then clears invalid selections or derives retained ones.
        const auto resets = [&](state::Entity mesh_entity) {
            return r.get<const MeshGeometryDirty>(mesh_entity).Selection != EditSelectionAfter::Keep && r.all_of<MeshElementSelection>(mesh_entity) && edit_mode != Element::None;
        };
        std::vector<state::Entity> empty;
        for (auto mesh_entity : edited) {
            if (!resets(mesh_entity)) continue;

            const auto selection_after = r.get<const MeshGeometryDirty>(mesh_entity).Selection;
            const auto mesh = GetMesh(r, mesh_entity);
            const uint32_t count = mesh.ElementCount(edit_mode);
            if (count == 0) {
                empty.push_back(mesh_entity);
                continue;
            }

            auto &ranges = selection_after == EditSelectionAfter::Reset ? reset_ranges : carried_ranges;
            ranges.emplace_back(mesh_entity, count);
        }
        // A mesh without elements of the edit domain holds its empty selection in that domain.
        RefreshElementSelectionSummaries(r, empty, edit_mode);
        if (!reset_ranges.empty() || !carried_ranges.empty()) select();
        if (!reset_ranges.empty()) ApplyEditSelectionCommand(r, reset_ranges, edit_mode, EditSelectionOperation::Clear);
        if (!carried_ranges.empty()) ApplyEditSelectionCommand(r, carried_ranges, edit_mode, EditSelectionOperation::Derive);
        request();
    }
    BuildMeshlets(r, chain, meshlet_meshes, bone_mesh_entities);
    const auto &theme = r.get<const ViewportTheme>(state::Document);
    const float edge_width = theme.Sizes.EdgeWidth * 0.5f * r.Resources.get<const FrameState>().DisplayFramebufferScale.x;
    if (!viewport_changes.Theme.empty() || buffers.ViewportThemeUBO.GetSpan<ViewportThemeUbo>().front().EdgeWidth != edge_width) {
        const ViewportThemeUbo ubo{
            .Colors = theme.Colors,
            .Derived = DeriveThemeColors(theme),
            .AxisColors = theme.AxisColors,
            .EdgeWidth = edge_width,
            .SilhouetteEdgeWidth = theme.Sizes.SilhouetteEdgeWidth,
        };
        buffers.ViewportThemeUBO.Update(BytesOf(ubo));
        request();
    }
    if (displays_changed) {
        for (const auto e : r.view<const ModelsBuffer>()) r.emplace_or_replace<MeshDisplayDirty>(e);
        scene_state.OverlayJobsDirty = true;
        request();
    }
    if (const float requested = ClampMaxAnisotropy(ToMaxAnisotropy(r.get<const AnisotropicFilter>(state::Document).Value));
        owns_shading && requested != r.Resources.get<const ActiveSamplerAnisotropy>().Value) {
        r.Resources.get<ActiveSamplerAnisotropy>().Value = requested;
        BuildSamplers(ctx, slots, textures, requested);
        request();
    }
    const bool mode_changed = !viewport_changes.InteractionMode.empty();
    if (mode_changed) {
        for (const auto [_, geometry, __] : r.view<const ObjectGeometry, const ArmatureModifier>().each()) r.emplace_or_replace<MeshLayoutDirty>(geometry.Entity);
        for (const auto [_, geometry, __] : r.view<const ObjectGeometry, const MorphWeightRange>().each()) r.emplace_or_replace<MeshLayoutDirty>(geometry.Entity);
        request();
        for (const auto [_, geometry, __] : r.view<const ObjectGeometry, const SoundVertices>().each()) {
            r.emplace_or_replace<MeshDisplayDirty>(geometry.Entity);
            if (interaction_mode == InteractionMode::Excite) dirty_sound_selection_meshes.insert(geometry.Entity);
        }
        for (const auto arm : r.view<const ArmatureObject>()) bone_state_dirty.insert(arm);
    }

    {
        const auto &range = r.get<const TimelineRange>(state::Document);
        if (!rendering) {
            const auto frame = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
            if (physics::AdvancePlayback(r, evaluated_from, frame, range.EndFrame, range.Fps)) redraw();
            else if (std::ranges::any_of(sync.NewlyInserted, [&](auto e) { return r.all_of<BodyPoseCache>(e); }) || std::ranges::any_of(sync.Made, [&](state::Entity object) {
                         const auto &block = r.BlockAt(r.get<const PlacedEntities>(object).First);
                         return state::RunStores(r.storage<BodyPoseCache>(), block.First, block.Size());
                     })) {
                physics::SamplePosesAtFrame(r, float(frame));
            }
        }
    }
    // Evaluation writes materials and morph weights, so their consumers follow it.
    if (!render_changes.Materials.empty()) request();
    if (!render_changes.MorphWeights.empty()) {
        for (const auto [mesh_entity, pose] : r.view<const PosedLayout>().each()) {
            if (pose.MorphDeformOffset != InvalidOffset) r.emplace_or_replace<MeshBoundsDirty>(mesh_entity);
        }
        redraw();
    }
    {
        const bool is_object_mode = interaction_mode == InteractionMode::Object;
        for (const auto arm_obj_entity : bone_state_dirty) {
            if (!r.valid(arm_obj_entity)) continue;
            // A placed armature's bones and joints draw in the instance ranges of its source's.
            const auto drawing = PlacedSource(r, arm_obj_entity);
            if (!TryRecordOf(r, drawing)) continue;
            const auto &arm_obj = r.get<const ArmatureObject>(arm_obj_entity);
            r.emplace_or_replace<MeshDisplayDirty>(drawing);
            r.emplace_or_replace<MeshDisplayDirty>(r.get<const ArmatureObject>(drawing).JointEntity);
            const auto &bone_entities = arm_obj.BoneEntities;
            // In object mode the bones take the selection the armature's own slot follows, with Active only where it is selected.
            uint8_t max_state = 0;
            if (is_object_mode) {
                if (const auto bits = SelectionBits(r, SelectionOwner(r, arm_obj_entity)); bits & ElementStateSelected) max_state = bits;
            }
            const auto compute_state = [&](state::Entity b, BoneSel part) {
                if (is_object_mode) return max_state;
                const auto *parts = r.try_get<const BoneSelection>(b);
                const bool selected = is_edit_mode ?
                    parts && (part == BoneSel::Body ? parts->Body : part == BoneSel::Root ? parts->Root :
                                                                                            parts->Tip) :
                    r.all_of<BoneSelection>(b);
                uint8_t s = r.all_of<BoneActive>(b) ? ElementStateActive : 0;
                if (selected) s |= ElementStateSelected;
                return s;
            };

            // The bone and joint meshes retally the states that change here.
            std::vector<state::Entity> retallied;
            const auto write = [&](state::Entity e, uint8_t state) {
                const auto *ri = r.try_get<const RenderInstance>(e);
                if (!ri) return;
                const auto base = uint8_t(state | (PlacedHidden(r, e) ? InstanceStateHidden : 0u));
                if (WriteInstanceState(r, e, ri->BufferIndex, {&base, 1u})) retallied.push_back(ri->Entity);
            };
            for (const auto b : bone_entities) {
                write(b, compute_state(b, BoneSel::Body));
                const auto &joints = r.get<const BoneJointEntities>(b);
                for (const auto &[je, part] : {std::pair{joints.Head, BoneSel::Root}, {joints.Tail, BoneSel::Tip}}) write(je, compute_state(b, part));
            }
            SortUnique(retallied);
            for (const auto mesh_entity : retallied) RetallyMesh(r, mesh_entity);
            request();
        }

        const auto &constraint_changes = armature_changes.BoneConstraints;
        auto &constraint_targets = r.Resources.get<ConstraintTargets>().Armatures;
        if (!constraint_changes.empty() || pass == EventPass::Restore) {
            constraint_targets.clear();
            for (const auto [bone, constraints] : r.view<const BoneConstraints>().each()) {
                if (constraints.Stack.empty()) continue;

                const auto arm_obj_entity = r.get<const SubElementOf>(bone).Parent;
                const auto add = [&](state::Entity target) {
                    auto &armatures = constraint_targets[target];
                    if (!std::ranges::contains(armatures, arm_obj_entity)) armatures.push_back(arm_obj_entity);
                };
                add(arm_obj_entity);
                for (const auto &c : constraints.Stack) {
                    if (c.TargetEntity != state::Null) add(c.TargetEntity);
                }
            }
        }

        // The bones of an armature with a constraint derive here, after the world transforms the constraints read, and so do the bones of a new pose state and those whose delta or constraints a write after the cook changed.
        // A render, or a change of Edit mode within the pass, derives every armature's bones here.
        const bool rest_changed = is_edit_mode != posed_rest;
        const auto repose_armatures = ArmaturesOf(r, armature_changes.BonePose);
        const auto posed_armatures = [&] {
            if (rendering || rest_changed) return SortedEntities(r.view<const ArmatureObject>());
            auto armatures = created_pose_armatures;
            armatures.append_range(pose_triggered);
            armatures.append_range(repose_armatures);
            armatures.append_range(ArmaturesOf(r, constraint_changes));
            const auto &moved = scene_changes.WorldTransform;
            for (const auto &[target, constrained] : constraint_targets) {
                if (moved.contains(target)) armatures.append_range(constrained);
            }
            SortUnique(armatures);
            return armatures;
        }();
        for (const auto arm_obj_entity : posed_armatures) {
            // The constraint target map can hold an armature deleted since it was built.
            const auto *arm_obj = r.try_get<const ArmatureObject>(arm_obj_entity);
            if (!arm_obj || !r.all_of<ArmaturePoseState>(arm_obj_entity)) continue;
            // An armature posed before the cook poses again where a later write changed a delta or gave it a constraint, or where the Edit mode changed within the pass.
            if (!rest_changed && std::ranges::binary_search(early_posed_armatures, arm_obj_entity) && !std::ranges::binary_search(repose_armatures, arm_obj_entity) && !HasBoneConstraint(r, *arm_obj)) continue;
            if (PoseBones(r, arm_obj_entity, is_edit_mode) || mode_changed || std::ranges::contains(created_pose_armatures, arm_obj_entity)) deformed_armatures.push_back(arm_obj_entity);
        }
        SortUnique(deformed_armatures);
        std::vector<state::Entity> synced_armatures;
        for (const auto arm_obj_entity : deformed_armatures) {
            const auto *pose_state = r.try_get<const ArmaturePoseState>(arm_obj_entity);
            if (!pose_state) continue;
            if (!is_edit_mode) {
                const auto &armature = r.get<const Armature>(r.get<const ArmatureObject>(arm_obj_entity).Entity);
                for (uint32_t s = 0; s < pose_state->GpuDeformRanges.size(); ++s) {
                    ComputeDeformMatrices(armature, s, pose_state->BonePoseWorld, buffers.ArmatureDeformBuffer.GetMutable(pose_state->GpuDeformRanges[s]));
                }
                synced_armatures.push_back(arm_obj_entity);
            }
            redraw();
        }
        if (!synced_armatures.empty()) {
            for (const auto [mesh_entity, pose] : r.view<const PosedLayout>().each()) {
                if (std::ranges::any_of(pose.Armatures, [&](state::Entity armature) { return std::ranges::binary_search(synced_armatures, armature); })) r.emplace_or_replace<MeshBoundsDirty>(mesh_entity);
            }
        }

        {
            const auto &later = scene_changes.TransformDirtyLater;
            auto roots = std::move(dirty_bones);
            roots.append_range(later.Documents());
            state::ForEachMarked(r.view<const BoneIndex>(), later, [&](state::Entity e) {
                if (state::IsDerived(e)) roots.push_back(e);
            });
            if (!roots.empty() || !later.empty()) {
                std::vector<state::Entity> held;
                if (is_edit_mode && FindArmatureObject(r, FindActiveEntity(r)) != state::Null) held = r.view<const StartTransform>() | to<std::vector>();
                RecomputeWorldTransforms(r, roots, r.view<const BodyPoseCache>() | to<std::vector>(), held, &later);
            }
        }
        {
            const auto &moved = scene_changes.WorldTransform;
            std::span<Transform> transforms;
            const auto write = [&](state::Entity e) {
                const auto *display_scale = r.try_get<const BoneDisplayScale>(e);
                const auto *ri = display_scale ? r.try_get<const RenderInstance>(e) : nullptr;
                if (!ri || ri->BufferIndex == UINT32_MAX) return;
                const auto &wt = *WorldTransformOf(r, e);
                if (transforms.empty()) transforms = buffers.Instances.GetMutableTransforms();
                transforms[ri->BufferIndex] = Transform{wt.P, wt.R, vec3{display_scale->Value}};
                const auto *joints = r.try_get<const BoneJointEntities>(e);
                if (!joints) return;
                const float bone_length = display_scale->Value;
                const auto place_joint = [&](state::Entity joint, vec3 position) {
                    if (const auto *jri = joint != state::Null ? r.try_get<const RenderInstance>(joint) : nullptr) transforms[jri->BufferIndex] = Transform{position, {1, 0, 0, 0}, vec3{bone_length * 0.06f}};
                };
                place_joint(joints->Head, wt.P);
                place_joint(joints->Tail, wt.P + wt.R * vec3{0, bone_length, 0});
            };
            state::ForEachMarked(r.view<const BoneDisplayScale, const RenderInstance>(), moved, write);
            for (const auto e : sync.NewlyInserted) {
                if (!moved.contains(e)) write(e);
            }
            if (!moved.empty()) redraw();
        }
    }
    // The selection aggregates read this pass's world transforms.
    select();
    const bool normals = displays.VertexNormals || displays.FaceNormals;
    const auto selected_before = normals ? r.get<const SelectionFlags>(state::Document).Meshes : std::vector<state::Entity>{};
    const auto changed_primaries = UpdateSelectionState(r);
    for (const auto mesh_entity : changed_primaries) r.emplace_or_replace<MeshDisplayDirty>(mesh_entity);
    if (normals) {
        std::vector<state::Entity> changed;
        std::ranges::set_symmetric_difference(selected_before, r.get<const SelectionFlags>(state::Document).Meshes, std::back_inserter(changed));
        for (const auto mesh_entity : changed) {
            if (r.valid(mesh_entity)) r.emplace_or_replace<MeshDisplayDirty>(mesh_entity);
        }
    }
    // Demanded LODs build after meshlet publication and keep edit-mode pins.
    // The settle that ends a gesture or playback builds the ones it demanded.
    if (!deferred && BuildDemandedClusterLods(r, chain)) request();

    end();
    if (is_edit_mode && AnyChanged(viewport_changes.TransformPending, viewport_changes.TransformEnd)) scene_state.EditPositionsPending = true;

    if (AnyChanged(render_changes.SceneLighting, viewport_changes.EditMode, viewport_changes.TransformPending, viewport_changes.TransformEnd)) request();

    if (!dirty_sound_selection_meshes.empty()) {
        std::vector<std::pair<state::Entity, std::span<const uint32_t>>> sound_selections;
        sound_selections.reserve(dirty_sound_selection_meshes.size());
        std::unordered_map<state::Entity, std::span<const uint32_t>> sound_vertices_by_mesh;
        for (const auto [entity, geometry, excitable] : r.view<const ObjectGeometry, const SoundVertices>().each()) {
            sound_vertices_by_mesh.try_emplace(geometry.Entity, meshes.Arenas().SoundVertices.Get(excitable.Vertices));
        }
        for (const auto mesh_entity : dirty_sound_selection_meshes) {
            const auto it = sound_vertices_by_mesh.find(mesh_entity);
            sound_selections.emplace_back(mesh_entity, it != sound_vertices_by_mesh.end() ? it->second : std::span<const uint32_t>{});
        }
        ApplyEditSelectionLists(r, sound_selections, Element::Vertex);
        const auto records = buffers.Instances.RecordBuffer.GetMutableSpan<InstanceRecord>();
        const auto &owners = buffers.Instances.Owners;
        for (const auto mesh_entity : dirty_sound_selection_meshes) {
            if (r.valid(mesh_entity)) r.emplace_or_replace<MeshDisplayDirty>(mesh_entity);
            const auto *models = r.try_get<const ModelsBuffer>(mesh_entity);
            if (!models) continue;
            for (uint32_t slot = models->InstanceRange.Offset; slot < models->InstanceRange.Offset + models->InstanceCount; ++slot) {
                const auto *force = owners[slot] != state::Null ? r.try_get<const VertexForce>(owners[slot]) : nullptr;
                records[slot].ExcitedVertex = force ? force->Vertex : InvalidOffset;
            }
        }
        request();
    }
    if (scene_state.EditSelectionDirty) {
        // Face selection is shaded before stationary film accumulation.
        for (auto [_, viewport] : r.view<Viewport>().each()) {
            if (viewport.Targets.RayTracing) viewport.Targets.RayTracing->Frames = 0;
            if (viewport.Targets.Shadows) viewport.Targets.Shadows->Frames = 0;
        }
        for (auto [_, work] : r.view<MeshEditWork>().each()) work.CandidateReady = false;
        scene_state.EditPositionsPending = is_edit_mode;
        scene_state.EditSelectionDirty = false;
        request();
    }
    if (!r.view<const MeshLayoutDirty>().empty()) {
        LayOutMeshes(r);
        request();
    }
    const bool displays_refreshed = !r.view<const MeshDisplayDirty>().empty();
    if (displays_refreshed) {
        RefreshMeshDisplays(r);
        request();
    }
    // A mesh's outlined objects follow its primary edit object and its objects' selection and visibility.
    if (!changed_primaries.empty() || AnyChanged(selection_changes.Selected, selection_changes.ActiveObject, render_changes.InstanceVisibility)) {
        auto retallied = changed_primaries;
        // A placed entity draws its source's geometry, which its source's change retallies.
        for (const auto *changed : {&selection_changes.Selected, &selection_changes.ActiveObject, &render_changes.InstanceVisibility}) {
            for (const auto e : changed->Documents()) {
                if (const auto *geometry = r.valid(e) ? r.try_get<const ObjectGeometry>(e) : nullptr) retallied.push_back(geometry->Entity);
            }
        }
        SortUnique(retallied);
        for (const auto mesh_entity : retallied) {
            if (r.valid(mesh_entity) && r.all_of<ModelsBuffer>(mesh_entity)) RetallyMesh(r, mesh_entity);
        }
    }
    if (!rendering) {
        UpdateModalPlacement(r);
        UpdateAudioContacts(r);
    }
    if (!render_changes.ObjectMaterials.empty()) request();
    if (shading_changed) {
        SyncInstanceMaterials(r);
        DeriveMaterialFeatures(r);
    }
    for (const auto viewport : viewport_changes.View) RequestFrame(r, viewport);
    RecordWorldTransformChanges(r);
    graph::SettleItemGraphs(r, pass == EventPass::Restore);
    r.ClearChanges();
    r.clear<MeshGeometryDirty, MeshPositionsChanged, MeshMaterialAssignment, MeshDisplayDirty>();
    FinishCookPass(r);
}

void RegisterSceneComponentHandlers(state::Registry &r) {
    RegisterInstances(r);
    constexpr auto release_edit_work = [](state::Registry &r, state::Entity e) { r.remove<MeshEditWork>(e); };
    r.on_destroy<MeshHandle, release_edit_work>();
    r.on_destroy<EvaluatedMesh, release_edit_work>();
    r.on_destroy<MeshEditWork, &ReleaseMeshEditWorkRanges>();
    r.on_destroy<BoundsRun, &ReleaseMeshLayout>();
    auto &selection = r.Resources.emplace<SelectionChanges>();
    selection.Selected.bind(r).on<Selected>(On::Create | On::Destroy).on<PlacementSelection>(On::Create | On::Update | On::Destroy);
    selection.ActiveObject.bind(r).on<Active>(On::Create | On::Destroy);
    selection.BoneSelection.bind(r).on<BoneSelection>(On::Create | On::Update | On::Destroy).on<BoneActive>(On::Create | On::Destroy);
    selection.MeshActiveElement.bind(r).on<MeshActiveElement>(On::Create | On::Update);
    selection.Editing.bind(r).on<graph::SelectionEditing>(On::Create | On::Destroy);
    auto &mesh = r.Resources.emplace<MeshChanges>();
    mesh.Geometry.bind(r).on<MeshGeometryDirty>(On::Create).on<MeshPositionsChanged>(On::Create);
    mesh.Material.bind(r).on<MeshMaterialAssignment>(On::Create | On::Update);
    mesh.TetMesh.bind(r).on<TetBuffers>(On::Create | On::Update | On::Destroy);
    mesh.NewBufferEntity.bind(r).on<EvaluatedMesh>(On::Create).on<VertexStoreId>(On::Create);
    auto &sound_vertices = r.Resources.emplace<SoundVertexChanges>();
    sound_vertices.Vertices.bind(r).on<SoundVertices>(On::Create | On::Destroy);
    sound_vertices.Updated.bind(r).on<SoundVertices>(On::Update);
    sound_vertices.VertexForce.bind(r).on<VertexForce>(On::Create | On::Destroy);
    auto &render = r.Resources.emplace<RenderChanges>();
    render.InstanceVisibility.bind(r).on<ObjectGeometry>(On::Create | On::Update | On::Destroy).on<Hidden>(On::Create | On::Destroy);
    render.InstanceCreated.bind(r).on<RenderInstance>(On::Create);
    render.InstanceDestroyed.bind(r).on<RenderInstance>(On::Destroy);
    render.Materials.bind(r);
    render.ObjectMaterials.bind(r).on<ObjectMaterialVariants>(On::Create | On::Update | On::Destroy);
    render.ActiveMaterialVariant.bind(r).on<MaterialVariants>(On::Create | On::Update);
    render.Textures.bind(r).on<Image>(On::Create | On::Update | On::Destroy).on<Material>(On::Destroy).on<graph::Op>(On::Create | On::Update | On::Destroy);
    render.SceneLight.bind(r).on<SceneLight>(On::Create | On::Update).on<LightLinks>(On::Create | On::Update | On::Destroy).on<RenderInstance>(On::Create).on<Hidden>(On::Destroy);
    render.MorphWeights.bind(r);
    render.SceneLighting.bind(r).on<ImageLight>(On::Create | On::Update);
    render.CameraLens.bind(r).on<Perspective>(On::Create | On::Update).on<Orthographic>(On::Create | On::Update);
    auto &view = r.Resources.emplace<ViewportChanges>();
    view.InteractionMode.bind(r).on<Interaction>(On::Create | On::Update);
    view.EditMode.bind(r).on<EditMode>(On::Create | On::Update);
    view.TransformPending.bind(r).on<PendingTransform>(On::Create | On::Update | On::Destroy);
    view.TransformEnd.bind(r).on<StartTransform>(On::Destroy);
    view.Theme.bind(r).on<ViewportTheme>(On::Create | On::Update);
    view.View.bind(r);
    [&]<typename... Cs>(TypeList<Cs...>) { (view.View.on<Cs>(On::Create | On::Update), ...); }(ViewValues{});
    auto &scene = r.Resources.emplace<SceneChanges>();
    scene.WorldTransform.bind(r).on<BoneDisplayScale>(On::Update);
    scene.Parent.bind(r).on<SceneParent>(On::Create | On::Update | On::Destroy);
    scene.Hierarchy.bind(r).on<SceneParent>(On::Create | On::Update | On::Destroy).on<SceneChildren>(On::Create | On::Update | On::Destroy);
    scene.Membership.bind(r).on<SceneMembership>(On::Create | On::Update | On::Destroy);
    scene.Names.bind(r).on<Name>(On::Create | On::Destroy);
    scene.Destroyed.bind(r, state::Clearing::Explicit).on<ObjectKind>(On::Destroy).on<BoneIndex>(On::Destroy);
    scene.ScaleLocked.bind(r).on<ScaleLocked>(On::Create | On::Destroy);
    for (auto *set : {&scene.TransformDirty, &scene.TransformDirtyLater}) {
        set->bind(r)
            .on<Transform>(On::Create | On::Update)
            .on<PosedLocal>(On::Create | On::Update | On::Destroy)
            .on<UnkeyedPose>(On::Create | On::Update | On::Destroy)
            .on<SceneParent>(On::Create | On::Update | On::Destroy);
    }
    scene.PoseInputs.bind(r)
        .on<Transform>(On::Create | On::Update)
        .on<UnkeyedPose>(On::Create | On::Update | On::Destroy);
    auto &armature = r.Resources.emplace<ArmatureChanges>();
    armature.BonePose.bind(r).on<BoneDelta>(On::Create | On::Update | On::Destroy);
    armature.Armature.bind(r).on<Armature>(On::Update);
    armature.BoneConstraints.bind(r).on<BoneConstraints>(On::Create | On::Update | On::Destroy);
    armature.SkinBinding.bind(r).on<ArmatureModifier>(On::Create | On::Update | On::Destroy);
    r.Resources.emplace<ConstraintTargets>();
    auto &animation = r.Resources.emplace<AnimationChanges>();
    animation.Edited.bind(r)
        .on<AnimationClips>(On::Create | On::Update | On::Destroy)
        .on<Animations>(On::Update);
    animation.KeyframeSources.bind(r).on<TimelineRange>(On::Create | On::Update).on<MeshMaterialSlotSelection>(On::Create | On::Update | On::Destroy);
    // Nodes binds the components an item's title and references are derived from and a graph node's title and labels follow, Pages those that decide which items a page shows and how many subgraph nodes use each subgraph,
    // and Fields the destruction of each component a value port can address.
    auto &graph = r.Resources.emplace<graph::GraphChanges>();
    const auto bind = [&]<typename... Cs>(state::DirtySet &set, TypeList<Cs...>) {
        set.bind(r, state::Clearing::Explicit);
        (set.on<Cs>(On::Create | On::Update | On::Destroy), ...);
    };
    bind(
        graph.Nodes,
        TypeList<
            ObjectKind, BoneIndex, Scene, PhysicsMaterial, CollisionSystem, CollisionFilter, JointDescription, graph::SubgraphItems, graph::GeometryGraph,
            Name, SceneParent, ObjectGeometry, Instance, ArmatureModifier, BoneConstraints, PhysicsMotion, ColliderShape, ColliderMaterial, PhysicsJoint, TriggerNodes, CollisionExclusions,
            EvaluatedMesh, MeshHandle>{}
    );
    // A node kind with an operation is titled and labeled by it.
    graph::ForEachKind([&]<typename K> {
        if constexpr (requires { &K::Operation; }) graph.Nodes.on<K>(On::Update);
    });
    bind(graph.Pages, TypeList<SceneMembership, ArmatureObject, Material, Image, graph::SubgraphItems, graph::GraphPlacements, graph::GraphNode, graph::Subgraph>{});
    bind(graph.Cells, TypeList<graph::GraphLayout>{});
    action::TrackFieldRemovals(graph.Fields.bind(r, state::Clearing::Explicit));
}
