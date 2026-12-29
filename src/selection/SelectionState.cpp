#include "selection/SelectionState.h"
#include "render/SceneUpdates.h"

#include "TransformMath.h"
#include "animation/AnimationChanges.h"
#include "animation/Clips.h"
#include "armature/ArmatureComponents.h"
#include "audio/AudioSamples.h"
#include "graph/Graph.h"
#include "graph/MaterialGraphs.h"
#include "mesh/MeshChanges.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshStore.h"
#include "render/GpuSceneState.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "render/RenderChanges.h"
#include "scene/Entity.h"
#include "scene/SceneChanges.h"
#include "scene/SceneGraph.h"
#include "selection/SelectionChanges.h"
#include "selection/SelectionGpu.h"
#include "timeline/Timeline.h"
#include "viewport/InteractionComponents.h"
#include "viewport/Viewport.h"
#include "viewport/ViewportChanges.h"
#include "viewport/ViewportInteractionState.h"

ModeScope ScopeOf(const state::Registry &r) {
    const auto mode = r.get<const Interaction>(state::Document).Mode;
    const bool armature = !r.all_of<graph::SelectionEditing>(state::Document) && FindArmatureObject(r, FindActiveEntity(r)) != state::Null;
    const bool bone_edit = mode == InteractionMode::Edit && armature;
    return {mode, armature, bone_edit, bone_edit || (mode == InteractionMode::Pose && armature), mode == InteractionMode::Edit && !bone_edit};
}

namespace {
bool ShownIn(const state::Registry &r, state::Entity e, std::span<const state::Entity> scenes) {
    return std::ranges::any_of(scenes, [&](state::Entity scene) { return !HiddenIn(r, e, scene); });
}

// Objects carry a visible selection mask. Pose bones use their own selection.
bool IsTransformRoot(const state::Registry &r, state::Entity e, const state::IndexSet *visible) {
    for (auto parent = TransformParent(r, e); parent != state::Null; parent = TransformParent(r, parent))
        if (visible ? visible->contains_index(state::Index(parent)) : r.all_of<BoneSelection>(parent) && VisibleInViewport(r, parent)) return false;
    return true;
}

void ComputeRoots(const state::Registry &r, const ModeScope &scope, TransformRoots &out) {
    out.Roots.clear();
    if (scope.Bone) {
        for (auto e : r.view<const BoneSelection>())
            if (VisibleInViewport(r, e) && (scope.BoneEdit || IsTransformRoot(r, e, nullptr))) out.Roots.push_back(e);
    } else {
        const auto &visible = r.get<const SelectionFlags>(state::Document).Visible;
        state::ForEachMarked(r.view<const Selected>(state::Documents), visible, [&](auto e) {
            if (IsTransformRoot(r, e, &visible)) out.Roots.push_back(e);
        });
    }
}

void ComputePivot(const state::Registry &r, const ModeScope &scope, TransformRoots &out) {
    const auto active = scope.Bone ? FindActiveBone(r) : FindActiveEntity(r);
    const auto *active_world = VisibleInViewport(r, active) ? WorldTransformOf(r, active) : nullptr;
    out.PivotRotation = active_world ? RotationOf(*active_world) : quat{1, 0, 0, 0};
    vec3 sum{};
    uint32_t count = 0;
    // Use the selected head, tip or midpoint for bones and exclude entities outside the scene graph from position averages.
    for (const auto e : out.Roots) {
        const auto *world = WorldTransformOf(r, e);
        if (!world) continue;
        const auto *parts = scope.BoneEdit ? r.try_get<const BoneSelection>(e) : nullptr;
        if (!parts || parts->Root) {
            const auto *stack = out.Roots.size() == 1 ? r.try_get<const StackPose>(e) : nullptr;
            sum += stack && stack->Pivot ? TransformPoint(ParentWorld(r, e) * stack->Value, *stack->Pivot) : world->P;
            ++count;
        }
        if (parts && parts->Tip) {
            sum += world->P + Rotate(RotationOf(*world), vec3{0, r.get<const BoneDisplayScale>(e).Value, 0});
            ++count;
        }
    }
    out.PivotPosition = count > 0 ? sum / float(count) : vec3{};
}

bool PivotMoved(const state::Registry &r, const ModeScope &scope, const TransformRoots &roots) {
    const auto &scene = r.Resources.get<const SceneChanges>();
    const auto &moved = scene.WorldTransform;
    if (roots.Roots.size() == 1 && scene.TransformDirty.contains(roots.Roots.front())) return true;
    if (moved.empty()) return false;
    if (const auto active = scope.Bone ? FindActiveBone(r) : FindActiveEntity(r); active != state::Null && moved.contains(active)) return true;
    if (moved.size() < roots.Roots.size()) return std::ranges::any_of(moved, [&](state::Entity e) { return ContainsInIndexOrder(roots.Roots, e); });
    return std::ranges::any_of(roots.Roots, [&](state::Entity e) { return moved.contains(e); });
}

// Both paths count visible users per mesh. A single eye change can edit the
// sorted list in place, while bulk updates rebuild it once.
bool UpdateFlags(const state::Registry &r, const ModeScope &scope, SelectionFlags &out, bool rebuild, const state::IndexSet &changed) {
    const auto scene = FrameScene(r);
    bool roots = rebuild, meshes = rebuild;
    const auto update = [&](state::Entity e) {
        const bool visible = !HiddenIn(r, e, scene);
        if (visible == out.Visible.contains_index(state::Index(e))) return;
        if (visible) out.Visible.emplace(e);
        else out.Visible.erase(e);
        if (!roots) roots = IsTransformRoot(r, e, &out.Visible);
        const int delta = visible ? 1 : -1;
        if (r.all_of<ScaleLocked>(e)) out.Locked += delta;
        if (const auto *kind = r.try_get<const ObjectKind>(e); kind && kind->Value != ObjectType::Mesh) out.NonMesh += delta;
        const auto *geometry = r.try_get<const ObjectGeometry>(e);
        if (!geometry || !HasMesh(r, geometry->Entity)) return;
        const auto mesh = geometry->Entity;
        auto &count = out.Users[mesh];
        if (visible) {
            if (++count > 1) return;
        } else {
            if (--count) return;
            out.Users.erase(mesh);
        }
        if (rebuild || changed.size() > 1) meshes = true;
        else {
            const auto at = std::ranges::lower_bound(out.Meshes, mesh);
            if (visible) out.Meshes.insert(at, mesh);
            else out.Meshes.erase(at);
        }
    };
    const auto selected = r.view<const Selected>(state::Documents);
    if (rebuild) {
        out.Visible.clear();
        out.Users.clear();
        out.NonMesh = out.Locked = 0;
        for (auto e : selected) update(e);
    } else state::ForEachMarked(selected, changed, update);
    const auto *task = r.try_get<const graph::SelectionEditing>(state::Document);
    if (task) {
        out.Meshes.clear();
        if (!HiddenIn(r, task->Placement, scene)) out.Meshes.push_back(task->Mesh);
    } else if (meshes) {
        out.Meshes.assign_range(out.Users | std::views::keys);
        std::ranges::sort(out.Meshes);
    }
    // Other shown scenes draw the selection of their own objects.
    if (const auto shown = ShownScenes(r); std::ranges::all_of(shown, [&](state::Entity other) { return other == scene; })) out.ShownMeshes = out.Meshes;
    else if (task) out.ShownMeshes.assign(ShownIn(r, task->Placement, shown) ? 1u : 0u, task->Mesh);
    else {
        out.ShownMeshes.clear();
        for (const auto [e, geometry] : r.view<const ObjectGeometry, const Selected>().each()) {
            if (HasMesh(r, geometry.Entity) && ShownIn(r, e, shown)) out.ShownMeshes.push_back(geometry.Entity);
        }
        SortUnique(out.ShownMeshes);
    }
    out.AllMeshes = task || !out.NonMesh;
    out.Transformable = !task && (scope.Mode != InteractionMode::Edit || std::ranges::none_of(r.view<const ObjectGeometry, const ScaleLocked>().each(), [&](const auto &entry) { return std::ranges::binary_search(out.Meshes, std::get<1>(entry).Entity); }));
    out.Scalable = out.Transformable && !out.Locked;
    return roots;
}

void ComputeKeyframes(const state::Registry &r, const ModeScope &scope, std::span<const state::Entity> selected, SelectedKeyframes &out) {
    const double fps = r.get<const TimelineRange>(state::Document).Fps;
    auto &frames = out.Frames;
    frames.clear();
    const auto mark = [&](double t) {
        // A jump must land on the key even if converting back would round to its left limit.
        double frame = 1. + t * fps;
        if ((frame - 1.) / fps < t) frame = std::nextafter(frame, INFINITY);
        frames.push_back(frame);
    };
    const auto active_animation = r.get<const Animations>(state::Document).Active;
    for (const auto &[_, hit] : r.view<const AudioStrike>().each())
        if (hit.Animation == active_animation && std::ranges::contains(selected, hit.Owner)) mark(hit.Seconds);
    const auto times = [&](const AnimationChannel &channel) {
        for (const double t : channel.Times) mark(t);
    };
    const auto append = [&](state::Entity e) {
        for (const auto &channel : ChannelsOf(animation::ActiveClip(r, e))) times(channel);
    };
    // Show keys for selected bones in Pose mode and all bones of selected armatures in other modes.
    const bool posing = scope.Mode == InteractionMode::Pose && scope.Bone;
    for (const auto e : selected) {
        append(e);
        if (const auto *geometry = r.try_get<const ObjectGeometry>(e); geometry && r.all_of<graph::GeometryGraph>(geometry->Entity))
            for (auto node : graph::NodesOf(r, geometry->Entity)) append(node);
        const auto *armature = r.try_get<const ArmatureObject>(e);
        if (!armature) continue;
        append(armature->Entity);
        if (!posing)
            for (const auto bone : armature->BoneEntities) append(bone);
    }
    if (posing)
        for (const auto bone : r.view<const BoneSelection>()) append(bone);
    const auto append_material = [&](state::Entity material) {
        append(material);
        if (const auto *program = r.try_get<const graph::MaterialProgram>(material)) {
            for (const auto &binding : program->Bindings)
                if (const auto *ch = binding.Channel(r)) times(*ch);
            const auto readers = [&](const graph::MaterialCode &code) {
                for (const auto &image : code.Images)
                    if (image.Frame.Owner != state::Null) append(image.Frame.Owner);
                for (const auto &[_, e] : code.AttributeInputs) append(e);
            };
            readers(*program);
            if (program->Displacement) readers(*program->Displacement);
        }
    };
    // Material keys show for the material slot the active mesh displays.
    if (const auto active = FindActiveEntity(r); active != state::Null) {
        const auto *geometry = r.try_get<const ObjectGeometry>(active);
        if (const auto material = geometry ? DisplayedMaterial(r, geometry->Entity) : std::nullopt; material && *material != state::Null) append_material(*material);
    } else if (const auto node = FindActiveNode(r); node != state::Null && r.all_of<Material>(node)) {
        append_material(node);
    }
    SortUnique(frames);
}

void ComputeSelectedAncestors(const state::Registry &r, std::span<const state::Entity> selected, OutlinerRows &out) {
    out.SelectedAncestors.clear();
    const auto mark = [&](state::Entity selected) {
        // A marked ancestor already marked its own ancestors.
        for (auto parent = ParentOrNull(r, selected); parent != state::Null && out.SelectedAncestors.insert(parent).second;) parent = ParentOrNull(r, parent);
    };
    for (const auto e : selected) mark(e);
    for (const auto e : r.view<const BoneSelection>()) mark(e);
}

// Match Blender's case-insensitive outliner order with numeric digit runs and periods first.
int CompareNames(std::string_view a, std::string_view b) {
    const auto at = [](std::string_view s, size_t i) { return i < s.size() ? s[i] : '\0'; };
    const auto digit = [](char c) { return c >= '0' && c <= '9'; };
    const auto lower = [](char c) { return uint8_t(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c); };
    // Break numeric ties by the first difference in leading zero count.
    int tiebreaker = 0;
    for (size_t i = 0, j = 0;; ++i, ++j) {
        if (digit(at(a, i)) && digit(at(b, j))) {
            auto zi = i, zj = j;
            while (at(a, zi) == '0') ++zi;
            while (at(b, zj) == '0') ++zj;
            size_t n = 0;
            while (digit(at(a, zi + n)) && digit(at(b, zj + n))) ++n;
            if (digit(at(a, zi + n))) return 1;
            if (digit(at(b, zj + n))) return -1;
            if (const auto c = a.substr(zi, n).compare(b.substr(zj, n)); c != 0) return c < 0 ? -1 : 1;
            if (tiebreaker == 0 && zi - i != zj - j) tiebreaker = zi - i > zj - j ? 1 : -1;
            i = zi + n;
            j = zj + n;
        }
        if (at(a, i) == '\0' || at(b, j) == '\0') break;
        if (const auto ca = lower(at(a, i)), cb = lower(at(b, j)); ca != cb) {
            if (ca == '.') return -1;
            if (cb == '.') return 1;
            return ca < cb ? -1 : 1;
        }
    }
    if (tiebreaker != 0) return tiebreaker;
    const auto c = a.compare(b);
    return int(c > 0) - int(c < 0);
}
} // namespace

EditPrimaries ComputeEditPrimaries(const state::Registry &r) {
    if (const auto *task = r.try_get<const graph::SelectionEditing>(state::Document)) {
        if (HiddenIn(r, task->Placement, FrameScene(r))) return {};
        const selection::PrimaryEditObjectMap edited{{task->Mesh, task->Placement}};
        return {.Drawn = edited, .All = edited};
    }
    const auto active = FindActiveEntity(r);
    const auto scene = FrameScene(r);
    const auto shown = ShownScenes(r);
    const auto choose = [active](selection::PrimaryEditObjectMap &primaries, state::Entity mesh, state::Entity object) {
        auto &primary = primaries.try_emplace(mesh, object).first->second;
        if (object == active || (primary != active && object < primary)) primary = object;
    };
    EditPrimaries primaries;
    for (const auto [e, geometry, kind, _] : r.view<const ObjectGeometry, const Selected, const ObjectKind, const RenderInstance>().each()) {
        if (kind.Value != ObjectType::Mesh) continue;
        if (!HiddenIn(r, e, scene)) {
            choose(primaries.All, geometry.Entity, e);
            if (!r.all_of<ScaleLocked>(e)) choose(primaries.Transformable, geometry.Entity, e);
        } else if (ShownIn(r, e, shown)) choose(primaries.Drawn, geometry.Entity, e);
    }
    for (const auto &[mesh, object] : primaries.All) primaries.Drawn.insert_or_assign(mesh, object);
    return primaries;
}

bool MatchesSearch(std::string_view name, std::string_view filter, bool prefix) {
    const auto lower = [](unsigned char c) { return std::tolower(c); };
    return prefix ? std::ranges::starts_with(name, filter, {}, lower, lower) : std::ranges::contains_subrange(name, filter, {}, lower, lower);
}

// Scene and collection branches use the same parent links, ordering and disclosure state.
static void ObjectRows(const state::Registry &r, const OutlinerRows &tree, std::vector<OutlinerRows::Row> &rows, std::optional<std::span<const state::Entity>> roots, const state::IndexSet *matches = nullptr, const state::IndexSet *grouped = nullptr) {
    std::vector<std::pair<state::Entity, uint32_t>> pending;
    std::vector<std::pair<std::string, state::Entity>> level;
    const auto push = [&](auto &&entities, uint32_t depth) {
        const auto start = pending.size();
        level.clear();
        const auto append = [&](this const auto &self, state::Entity e) -> void {
            const bool assigned = depth == 0 && grouped && grouped->contains_index(state::Index(e));
            if (!assigned && (!matches || matches->contains_index(state::Index(e)))) {
                if (tree.Alphabetical) level.emplace_back(GetName(r, e), e);
                else pending.emplace_back(e, depth);
            }
            // Promote ungrouped children through grouped parents. Flat scene views promote every child.
            if (assigned || (!tree.ShowChildren && !roots))
                for (auto child : Children{&r, e})
                    if (!tree.ShowChildren || !r.all_of<BoneIndex>(child)) self(child);
        };
        for (auto e : entities) append(e);
        if (tree.Alphabetical) {
            std::ranges::stable_sort(level, [](const auto &a, const auto &b) { return CompareNames(a.first, b.first) < 0; });
            for (const auto &[_, e] : level) pending.emplace_back(e, depth);
        }
        std::ranges::reverse(std::span{pending}.subspan(start));
    };
    if (roots) push(*roots, 0u);
    else push(Children{&r, state::Null} | std::views::filter([&](state::Entity e) { return InScene(r, e, tree.Scene); }), 0u);
    while (!pending.empty()) {
        const auto [e, depth] = pending.back();
        pending.pop_back();
        const bool children = tree.ShowChildren && !std::ranges::empty(Children{&r, e});
        rows.push_back({e, depth, children});
        if (children && (matches || tree.Open.contains(e))) push(Children{&r, e}, depth + 1u);
    }
}

void BuildOutlinerRows(const state::Registry &r, OutlinerRows &out) {
    out.Scene = FrameScene(r);
    ++out.Revision;
    out.Rows.clear();
    state::IndexSet matches;
    if (!out.Search.empty())
        for (auto e : r.view<const Name>(state::Documents))
            if (MatchesSearch(GetName(r, e), out.Search)) {
                for (; e != state::Null && !matches.contains_index(state::Index(e)); e = ParentOrNull(r, e)) {
                    matches.emplace(e);
                    if (!out.ShowChildren) break;
                }
            }
    ObjectRows(r, out, out.Rows, {}, out.Search.empty() ? nullptr : &matches);
}

std::vector<OutlinerRows::Row> UngroupedObjectRows(const state::Registry &r, const OutlinerRows &tree, const state::IndexSet &grouped) {
    std::vector<OutlinerRows::Row> rows;
    ObjectRows(r, tree, rows, {}, nullptr, &grouped);
    return rows;
}

std::vector<OutlinerRows::Row> CollectionObjectRows(const state::Registry &r, const OutlinerRows &tree, std::span<const state::Entity> members, std::vector<uint32_t> &sceneOrder) {
    // A child already shown through its parent must not appear a second time at the same level.
    std::vector<state::Entity> roots;
    roots.reserve(members.size());
    for (auto e : members) {
        auto parent = !tree.ShowChildren ? state::Null : ParentOrNull(r, e);
        while (parent != state::Null && !std::ranges::binary_search(members, parent)) parent = ParentOrNull(r, parent);
        if (parent == state::Null) roots.push_back(e);
    }
    if (!tree.Alphabetical && roots.size() > 1) {
        if (sceneOrder.empty()) sceneOrder = SceneOrder(r);
        const auto order = [&](state::Entity e) { return state::IsDerived(e) ? UINT32_MAX : sceneOrder[state::Index(e)]; };
        if (!std::ranges::is_sorted(roots, {}, order)) std::ranges::stable_sort(roots, {}, order);
    }
    std::vector<OutlinerRows::Row> rows;
    rows.reserve(roots.size());
    ObjectRows(r, tree, rows, roots);
    return rows;
}

std::vector<state::Entity> UpdateSelectionState(state::Registry &r, bool rescope, const state::IndexSet &changed) {
    const auto &selection_changes = r.Resources.get<const SelectionChanges>();
    const auto &viewport_changes = r.Resources.get<const ViewportChanges>();
    const auto &scene_changes = r.Resources.get<const SceneChanges>();
    const auto &render_changes = r.Resources.get<const RenderChanges>();
    const auto &mesh_changes = r.Resources.get<const MeshChanges>();
    const auto &animation_changes = r.Resources.get<const AnimationChanges>();
    // Refresh scene membership on switches and remove destroyed nodes from all aggregates.
    const auto scene = FrameScene(r);
    const bool rescoped = r.get<const OutlinerRows>(state::Document).Scene != scene || state::AnyDocumentChanged(scene_changes.Membership, scene_changes.Destroyed);
    // Selection editing scopes the selection to the edited node's mesh.
    const bool selection = rescoped || AnyChanged(selection_changes.Selected, selection_changes.ActiveObject, selection_changes.BoneSelection, selection_changes.Editing);
    const bool interaction = AnyChanged(viewport_changes.InteractionMode);
    const bool parents = AnyChanged(scene_changes.Parent);
    const bool render_instances = AnyChanged(render_changes.InstanceCreated, render_changes.InstanceDestroyed, scene_changes.ScaleLocked, scene_changes.Hierarchy);
    const auto scope = ScopeOf(r);

    const bool primaries_changed = selection || interaction || rescope || render_instances || (!changed.empty() && scope.Mode != InteractionMode::Object);
    const bool flags_changed = primaries_changed || AnyChanged(viewport_changes.EditMode);
    const bool element_flags_changed = AnyChanged(mesh_changes.Geometry) || r.Resources.get<const GpuSceneState>().EditSelectionDirty;
    const bool keyframes_changed = selection || interaction || AnyChanged(animation_changes.Edited, animation_changes.KeyframeSources, mesh_changes.Material, render_changes.ActiveMaterialVariant);
    const bool ancestors_changed = selection || parents;
    if (keyframes_changed || ancestors_changed) {
        const auto selected = SelectedIn(r);
        if (keyframes_changed) ComputeKeyframes(r, scope, selected, r.edit<SelectedKeyframes>(state::Document));
        if (ancestors_changed) ComputeSelectedAncestors(r, selected, r.edit<OutlinerRows>(state::Document));
    }
    std::vector<state::Entity> changed_primaries;
    if (primaries_changed) {
        auto &primaries = r.edit<EditPrimaries>(state::Document);
        auto next = scope.Mode == InteractionMode::Edit ? ComputeEditPrimaries(r) : EditPrimaries{};
        for (const auto &[mesh_entity, object_entity] : primaries.Drawn) {
            if (const auto found = next.Drawn.find(mesh_entity); r.valid(mesh_entity) && (found == next.Drawn.end() || found->second != object_entity)) changed_primaries.push_back(mesh_entity);
        }
        for (const auto &[mesh_entity, _] : next.Drawn) {
            if (!primaries.Drawn.contains(mesh_entity)) changed_primaries.push_back(mesh_entity);
        }
        primaries = std::move(next);
    }

    // Editing a shape leaves the mesh's persistent rest-space aggregates intact.
    const auto &target = r.get<const ShapeTarget>(state::Document);
    if (scope.MeshEdit && target.Id && r.valid(target.Mesh) && (flags_changed || element_flags_changed || r.all_of<MeshLayoutDirty>(target.Mesh))) {
        auto &offset = r.edit<EditPrimaries>(state::Document).SelectedShapeOffset;
        offset = {};
        if (const auto *record = TryRecordOf(r, target.Mesh); record && record->StoredTargets()) {
            if (const auto *layer = FindLayer(record->Shapes, target.Id)) {
                const auto &store = r.Resources.get<const MeshStore>();
                store.GetSelectedElements(record->StoreId, Element::Vertex).ForEach([&](uint32_t v) {
                    offset += store.Arenas().Morph.Get(record->Morph, v, layer->Layer, record->MorphTargetCount).PositionDelta;
                });
            }
        }
    }
    bool roots_changed = parents;
    if (flags_changed || !changed.empty()) roots_changed |= UpdateFlags(r, scope, r.edit<SelectionFlags>(state::Document), flags_changed, changed);
    if (roots_changed) ComputeRoots(r, scope, r.edit<TransformRoots>(state::Document));
    // Preserve the initial pivot throughout the gesture.
    if (roots_changed || changed.contains_index(state::Index(FindActiveEntity(r))) || AnyChanged(viewport_changes.TransformEnd) ||
        (!r.all_of<StartPivot>(state::Document) && PivotMoved(r, scope, r.get<const TransformRoots>(state::Document)))) {
        ComputePivot(r, scope, r.edit<TransformRoots>(state::Document));
    }

    if (flags_changed || !changed.empty() || (element_flags_changed && scope.MeshEdit)) {
        auto &flags = r.edit<SelectionFlags>(state::Document);
        if (r.all_of<graph::SelectionEditing>(state::Document)) flags.HasTransformTarget = false;
        else if (scope.MeshEdit) {
            const auto element = r.get<const EditMode>(state::Document).Value;
            flags.HasTransformTarget = std::ranges::any_of(r.get<const EditPrimaries>(state::Document).Transformable | std::views::keys, [&](auto mesh) {
                const auto *stats = GetElementSelectionSummary(r, mesh, element);
                return stats && stats->SelectedCount;
            });
        } else flags.HasTransformTarget = scope.Bone ? !r.get<const TransformRoots>(state::Document).Roots.empty() : !flags.Visible.empty();
    }

    // Block publication leaves the document-only outliner unchanged.
    if (rescoped || state::AnyDocumentChanged(scene_changes.Hierarchy, scene_changes.Names)) BuildOutlinerRows(r, r.edit<OutlinerRows>(state::Document));
    r.Resources.get<SceneChanges>().Destroyed.clear();
    return changed_primaries;
}
