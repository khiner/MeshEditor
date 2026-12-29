#include "action/Scene.h"
#include "SortUnique.h"
#include "TransformMath.h"
#include "action/Errors.h"
#include "action/ScopeResolve.h"
#include "action/Selection.h"
#include "gpu/AABB.h"
#include "graph/Cook.h"
#include "graph/ItemGraph.h"
#include "materialx/Library.h"
#include "mesh/Mesh.h"
#include "object/ObjectOps.h"
#include "physics/PhysicsTypes.h"
#include "project/Assets.h"
#include "render/GpuBuffers.h"
#include "render/Image.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "render/RenderStores.h"
#include "render/SceneUpdates.h"
#include "scene/CollectionBrowser.h"
#include "scene/Instance.h"
#include "scene/SceneChanges.h"
#include "scene/SceneGraph.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionState.h"
#include "usd/Kept.h"
#include "usd/LightFields.h"
#include "usd/SceneImport.h"
#include "viewport/RenderExtent.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/Viewport.h"
#include "viewport/ViewportEvents.h"
#include "viewport/ViewportScene.h"

#include <format>

namespace action::scene {
std::vector<state::Entity> CollectionRoute(const state::Registry &r, state::Entity e) {
    if (!state::IsDerived(e)) return {e};
    const auto at = PlacedAtOf(r, e);
    if (!at || !r.all_of<Instance>(at->Owner)) return {};
    std::vector<state::Entity> path;
    for (auto k = at->Node; k != InvalidOffset; k = at->Placed->Nodes[k].Placer) {
        const auto &node = at->Placed->Nodes[k];
        if (node.At != InvalidOffset) return {};
        path.push_back(node.Source);
    }
    path.push_back(at->Owner);
    std::ranges::reverse(path);
    return path;
}

// Fit the scene into the middle half of the view and return false while GPU bounds are pending.
bool FrameGeometry(state::Registry &r, state::Entity viewport, float aspect_ratio, const CollectionQuery *members) {
    const auto &cam = r.get<const ViewCameraState>(viewport).Active;
    const auto *persp = std::get_if<Perspective>(&cam.Data);
    if (!persp) return true;

    const vec3 right = cam.Orientation * vec3{1, 0, 0}, up = cam.Orientation * vec3{0, 1, 0}, away = cam.Forward();
    const float ty = 0.5f * std::tan(persp->FieldOfViewRad * 0.5f), tx = aspect_ratio * ty;
    constexpr float lowest = std::numeric_limits<float>::lowest();
    float top = lowest, bottom = lowest, rgt = lowest, lft = lowest;
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    const auto scope = SceneOf(r, viewport);
    AABB scene;
    bool any_bounded_instance = false;
    const auto frame = [&](uint32_t slot, const Affine &world) {
        any_bounded_instance = true;
        const auto &local = buffers.Instances.GetBounds(slot);
        if (local.Min.x > local.Max.x || local.Min.y > local.Max.y || local.Min.z > local.Max.z) return;

        const auto m = ToMatrix(world);
        for (int c = 0; c < 8; ++c) {
            const vec3 v{m * vec4{(c & 1) ? local.Max.x : local.Min.x, (c & 2) ? local.Max.y : local.Min.y, (c & 4) ? local.Max.z : local.Min.z, 1.f}};
            scene.Min = Min(scene.Min, v);
            scene.Max = Max(scene.Max, v);
            const float a = Dot(v, right), b = Dot(v, up), f = Dot(v, away);
            top = std::max(top, b / ty + f);
            bottom = std::max(bottom, -b / ty + f);
            rgt = std::max(rgt, a / tx + f);
            lft = std::max(lft, -a / tx + f);
        }
    };
    // Include visible placements once their GPU bounds are available.
    for (const auto [e, ri, kind] : r.view<const RenderInstance, const ObjectKind>(state::Documents, state::Exclude<Hidden>).each()) {
        if (HiddenIn(r, e, scope) || (members && !members->Contains(r, e))) continue;
        if (const auto *world = WorldTransformOf(r, e); kind.Value == ObjectType::Mesh && ri.BufferIndex != UINT32_MAX && world) frame(ri.BufferIndex, *world);
    }
    const auto worlds = buffers.Instances.TransformBuffer.GetSpan<Affine>();
    for (const auto &block : r.Blocks) {
        ForEachDrawingNode(r, block, [&](state::Entity first, const RenderInstance &ri) {
            if (!HasMesh(r, ri.Entity) || HiddenIn(r, first, scope)) return;
            if (members && !MatchesPlacement(r, first, [&](auto e) { return members->Contains(r, e); })) return;
            for (uint32_t p = 0; p < block.Count; ++p) frame(ri.BufferIndex + p, worlds[ri.BufferIndex + p]);
        });
    }
    if (scene.Min.x > scene.Max.x || scene.Min.y > scene.Max.y || scene.Min.z > scene.Max.z) return !any_bounded_instance || !TimeDependentMeshes(r).empty();

    const auto center = (scene.Min + scene.Max) * 0.5f;
    const float ca = Dot(center, right), cb = Dot(center, up), cf = Dot(center, away);
    const float distance = std::max({top - cb / ty, bottom + cb / ty, rgt - ca / tx, lft + ca / tx}) - cf;
    if (distance <= 0.f) return true;

    // Preserve orientation so repeated framing gives the same view.
    r.patch<ViewCameraState>(viewport, [&](ViewCameraState &camera) {
        camera.Active.StopMoving();
        camera.Active.Target = center;
        camera.Active.Distance = distance;
    });
    return true;
}

namespace {
std::vector<state::Entity> TargetRoots(const state::Registry &r, const Target &target) {
    std::vector<state::Entity> roots;
    ForEachTarget(target, [&] { return FindActiveEntity(r); }, [&](auto &&fn) { for (const auto e : SelectedIn(r)) fn(e); }, [&](state::Entity e) {
        const auto root = MembershipRoot(r, e);
        if (root != state::Null) roots.push_back(root); });
    SortUnique(roots);
    return roots;
}
// Omit the component without bindings or variant definitions.
void PatchMaterialVariants(state::Registry &r, state::Entity owner, auto &&patch) {
    const auto &materials = r.patch<ObjectMaterialVariants>(owner, patch);
    if (materials.Empty()) r.remove<ObjectMaterialVariants>(owner);
}

// Use the same lookup for instance branches and material bindings.
std::optional<size_t> SetIndex(const auto *data, const std::string &name) {
    if (!data) return {};
    const auto it = std::ranges::find_if(data->Sets, [&](const auto &set) { return set.Name == name; });
    if (it == data->Sets.end()) return {};
    return it - data->Sets.begin();
}

state::Entity SelectSource(state::Registry &r, state::Entity owner, const std::string &prim, const std::string &set, const std::string &variant) {
    const auto selected = usd::SelectVariant(r, owner, prim, set, variant);
    if (selected) return *selected;
    Fail(r, std::format("Cannot select variant '{}' of set '{}': {}", variant, set, selected.error()));
    return state::Null;
}
using Edit = EditCollection;
using state::Entity, state::Null;

void BrowseScene(state::Registry &r, const Browse &a) {
    const auto scene = FrameScene(r);
    if (!r.all_of<CollectionView>(scene)) return;
    auto &b = CollectionBrowser::For(r);
    auto &view = r.edit<CollectionView>(scene);
    auto &tree = r.edit<OutlinerRows>(state::Document);
    switch (a.Operation) {
        case Browse::Focus:
            view.Focus = b.LastFocus = a.Target;
            if (a.Row >= 0 && a.Row < b.Count) b.FocusRow = a.Row;
            else b.FocusRow.reset();
            b.RenameRequested = a.Enabled;
            return;
        case Browse::Rules:
            view.Focus = a.Target;
            b.Rules = true;
            return;
        case Browse::Rename: b.RenameRequested = true; return;
        case Browse::Reveal:
            view.ShowCollections = true;
            view.Focus = a.Target;
            view.All |= a.Enabled;
            b.Rules = a.ShowRules;
            b.Reveal = b.Rebuild = true;
            if (tree.Search.empty()) return;
            tree.Search.clear();
            break;
        case Browse::ShowObject:
            view.ShowCollections = false;
            view.ShowObjects = tree.ShowChildren = true;
            tree.Search.clear();
            if (a.Role != CollectionRole::Named) b.Pending = {a.Target, a.Role};
            b.ScrollToObject = a.Target;
            for (auto at = ParentOrNull(r, a.Target); at != Null; at = ParentOrNull(r, at)) tree.Open.insert(at);
            break;
        case Browse::OpenBranch:
            if (a.Enabled) view.Open.insert(a.Path);
            else view.Open.erase(a.Path);
            b.Rebuild = true;
            return;
        case Browse::Collections:
            view.ShowCollections = a.Enabled;
            view.ShowObjects |= !a.Enabled;
            b.Rebuild = true;
            return;
        case Browse::Objects:
            view.ShowObjects = a.Enabled;
            view.ShowCollections |= !a.Enabled;
            b.Rebuild = true;
            return;
        case Browse::CurrentScene:
            view.All = !a.Enabled;
            b.Rebuild = true;
            return;
        case Browse::Children: tree.ShowChildren = a.Enabled; break;
        case Browse::Alphabetical: tree.Alphabetical = a.Enabled; break;
        case Browse::Resize: view.Rows = std::clamp(a.Rows, 5.f, 60.f); return;
    }
    BuildOutlinerRows(r, tree);
}

void ChangeViewportVisibility(state::Registry &r, const SetViewportVisibility &a) {
    using Op = SetViewportVisibility;
    const auto scene = FrameScene(r);
    if (!r.all_of<ViewportFilters>(scene)) return;
    r.patch<ViewportFilters>(scene, [&](ViewportFilters &v) {
        switch (a.Operation) {
            case Op::ClearFilters: v = {}; return;
            case Op::RevealObjects: v.HiddenObjects.clear(); return;
            case Op::Isolate:
                if (a.Target == Null || r.all_of<SceneCollection>(a.Target)) v.Solo = a.Target;
                return;
            case Op::HideSelected:
                v.HiddenObjects.insert_range(SelectedIn(r));
                v.HiddenObjects.insert_range(SelectedInstancers(r));
                return;
            case Op::HideUnselected:
                for (auto e : r.view<const ObjectKind>(state::Documents, state::Exclude<Selected, SubElementOf>)) {
                    const auto *p = r.try_get<const PlacementSelection>(e);
                    if ((!p || p->Placements.empty()) && InScene(r, e, scene)) v.HiddenObjects.insert(e);
                }
                return;
            case Op::Hide:
            case Op::Show: break;
        }
        const auto change = [&](auto &set, Entity e) {
            if (a.Operation == Op::Hide) set.insert(e);
            else set.erase(e);
        };
        if (r.all_of<SceneCollection>(a.Target)) return change(v.Muted, a.Target);
        if (!r.all_of<ObjectKind>(a.Target) || !InScene(r, a.Target, scene)) return;
        change(v.HiddenObjects, a.Target);
        if (!a.Children) return;
        std::vector<Entity> items{a.Target};
        for (size_t i = 0; i < items.size(); ++i)
            for (auto child : Children{&r, items[i]}) {
                if (state::IsDerived(child) || r.all_of<SubElementOf>(child)) continue;
                change(v.HiddenObjects, child);
                items.push_back(child);
            }
    });
}

void StoreRules(state::Registry &r, CollectionKey key, Collection data) {
    if (CircularCollection(r, key, data)) return Fail(r, "A collection cannot refer to itself through its includes or expression.");
    StoreCollection(r, key, std::move(data));
}

} // namespace

CollectionQuery QueryPattern(const state::Registry &r, CollectionKey key, std::string_view pattern) {
    const auto *data = DefinitionOf(r, key);
    if (!data) return {.Error = "Missing collection"};
    auto draft = *data;
    if (auto error = SetCollectionPattern(r, key, pattern, draft); !error.empty()) return {.Error = std::move(error)};
    if (CircularCollection(r, key, draft)) return {.Error = "This reference creates a cycle."};
    return ResolveCollection(r, key, Null, {}, &draft);
}

std::string_view TrimCollectionName(std::string_view input) {
    constexpr auto spaces = " \t\r\n";
    const auto first = input.find_first_not_of(spaces);
    return first == std::string_view::npos ? std::string_view{} : input.substr(first, input.find_last_not_of(spaces) - first + 1);
}

namespace {
// Keep friendly labels independent of the identifiers used in USD paths and expression references.
void NameCollection(const state::Registry &r, SceneCollection &set, std::string_view requested, Entity id = Null) {
    std::vector<std::string_view> labels, taken;
    for (const auto &[otherId, other] : r.view<const SceneCollection>().each()) {
        if (otherId == id || other.Owner != set.Owner || other.Site != set.Site) continue;
        labels.push_back(other.Label());
        taken.push_back(other.Name);
    }
    auto label = UniqueName(requested.empty() ? "Collection" : requested, labels);
    if (set.Site.empty() && set.Owner != Null && r.all_of<SceneLight>(set.Owner)) {
        taken.push_back("lightLink");
        taken.push_back("shadowLink");
    }
    auto identifier = usd::PropertyName(label);
    if (identifier.contains(':') && (!usd::ValidCollectionName(identifier) || (id != Null && CollectionUsers(r, {id}).Expression)))
        identifier = usd::PrimName(label);
    if (!usd::ValidCollectionName(identifier)) identifier += "_";
    set.Name = UniqueName(identifier, taken);
    set.DisplayName = label == set.Name ? std::string{} : std::move(label);
}

Entity AddCollection(state::Registry &r, std::string_view label, Collection rules) {
    SceneCollection set{.Rules = std::move(rules)};
    NameCollection(r, set, label);
    const auto id = r.create();
    r.emplace<SceneCollection>(id, std::move(set));
    const auto scene = FrameScene(r);
    if (r.all_of<CollectionView>(scene)) {
        auto &view = r.edit<CollectionView>(scene);
        view.Focus = id;
        view.ShowCollections = true;
        auto &tree = r.edit<OutlinerRows>(state::Document);
        if (!tree.Search.empty()) {
            tree.Search.clear();
            BuildOutlinerRows(r, tree);
        }
    }
    return id;
}

void SetTarget(Collection &rules, CollectionTarget target, bool include) {
    std::erase(rules.Targets(!include), target);
    auto &list = rules.Targets(include);
    if (!std::ranges::contains(list, target)) list.push_back(std::move(target));
}

bool WholeObject(const state::Registry &r, Entity e) {
    return !state::IsDerived(e) && r.all_of<ObjectKind>(e) && !r.all_of<SubElementOf>(e);
}

void AddSelected(const state::Registry &r, Collection &rules, bool include, Entity except, Entity single = Null) {
    auto selected = single == Null ? SelectedIn(r) : std::vector{single};
    std::erase_if(selected, [&](Entity e) { return e == except || !WholeObject(r, e) || (single != Null && !InScene(r, e, FrameScene(r))); });
    std::ranges::sort(selected);
    const auto direct = [](const CollectionTarget &t) { return t.Route.size() == 1 && t.Path.empty() && t.Set.Owner == Null ? t.Route.front() : Null; };
    state::IndexSet pending;
    for (auto e : selected) pending.emplace(e);
    const auto adding = [&](Entity e) { return pending.contains_index(state::Index(e)); };
    std::erase_if(rules.Targets(!include), [&](const auto &t) { return adding(direct(t)); });
    auto &list = rules.Targets(include);
    for (const auto &t : list) pending.erase(direct(t));
    for (auto e : selected)
        if (adding(e)) list.push_back({{e}});
}

void EditText(state::Registry &r, const CollectionText &a) {
    if (a.Operation == CollectionText::Rename) {
        const auto id = a.Key.Owner;
        const auto label = TrimCollectionName(a.Text);
        if (label.empty() || !DefinitionOf(r, {id}) || label == r.get<const SceneCollection>(id).Label()) return;
        r.patch<SceneCollection>(id, [&](auto &set) {
            if (set.SourceName.empty() && (set.Owner != Null || !set.Site.empty())) set.SourceName = set.Name;
            NameCollection(r, set, label, id);
        });
    } else if (a.Operation == CollectionText::New || a.Operation == CollectionText::FromSelection) {
        Collection rules{.Expand = Expansion::Exact};
        if (a.Operation == CollectionText::FromSelection) {
            AddSelected(r, rules, true, Null, a.Single);
            if (rules.Includes.empty()) return Fail(r, "Select objects for the new collection.");
        }
        AddCollection(r, TrimCollectionName(a.Text), std::move(rules));
    } else if (const auto *current = DefinitionOf(r, a.Key)) {
        auto data = *current;
        if (a.Operation == CollectionText::IncludePath || a.Operation == CollectionText::ExcludePath) {
            const auto active = FindActiveEntity(r);
            if (active == Null || !r.all_of<ObjectKind>(active) || !std::ranges::contains(CollectionPaths(r, active), a.Text)) return;
            SetTarget(data, {CollectionRoute(r, active), {}, a.Text}, a.Operation == CollectionText::IncludePath);
        } else if (auto error = SetCollectionPattern(r, a.Key, a.Text, data); !error.empty()) return Fail(r, error);
        StoreRules(r, a.Key, std::move(data));
    }
}

void ApplyMembers(state::Registry &r, const Edit &a) {
    const auto query = ResolveCollection(r, a.Key);
    if (!query.Error.empty()) return Fail(r, query.Error);
    if (a.Operation == Edit::Frame) {
        const auto viewport = FindActiveViewport(r);
        if (viewport == Null) return;
        if (LookThroughCamera(r, viewport) != Null || !std::holds_alternative<Perspective>(r.get<const ViewCameraState>(viewport).Active.Data))
            return Fail(r, "Frame members in a perspective viewport outside camera view.");
        FrameGeometry(r, viewport, AspectRatio(RenderExtentPx(r, viewport)), &query);
        return;
    }
    std::vector<std::pair<Entity, uint32_t>> targets;
    for (auto e : query.Members(r, FrameScene(r))) targets.push_back(SelectionOwner(r, e));
    SortUnique(targets);
    bool first = a.Operation == Edit::Select;
    if (first) selection::Apply(r, selection::DeselectAll{});
    for (const auto &[e, p] : targets) {
        if (std::exchange(first, false)) selection::Apply(r, selection::Select{e, p});
        else {
            const auto *placements = r.try_get<const PlacementSelection>(e);
            const bool selected = p == InvalidOffset ? r.all_of<Selected>(e) : placements && placements->Placements.contains(p);
            if (selected == (a.Operation == Edit::Deselect)) selection::Apply(r, selection::ToggleSelected{e, p});
        }
    }
}

void DeleteCollection(state::Registry &r, const Edit &a) {
    const auto key = a.Key;
    if (key.Role != CollectionRole::Named) return;
    const auto users = CollectionUsers(r, key);
    if (a.Operation == Edit::Delete && users.Count())
        return Fail(r, "Choose how to handle references before deleting this collection.");
    CollectionKey replacement;
    if (a.Operation == Edit::ReplaceUsers) {
        if (a.Route.empty()) return;
        replacement.Owner = a.Route.front();
        const auto *rules = DefinitionOf(r, replacement);
        if (!rules || replacement == key) return;
        if (users.Routed) return Fail(r, "Detach the instance-specific reference before replacing this collection.");
        if (users.Expression && r.get<const SceneCollection>(replacement.Owner).Name.contains(':'))
            return Fail(r, "Choose a simple identifier for an expression reference.");
        // Redirecting every edge to the replacement creates a cycle exactly when the replacement reaches the old key.
        if (CircularCollection(r, key, *rules)) return Fail(r, "This replacement would create a cycle in " + CollectionLabel(r, replacement));
        const auto destination = CollectionPath(r, replacement, true);
        for (const auto &[_, paths] : users.Inactive)
            if (std::ranges::contains(paths, destination)) return Fail(r, "The replacement creates a cycle in an inactive variant.");
    }
    const auto source = CollectionPath(r, key, true);
    const auto site = std::string_view(source).substr(0, source.find('.'));
    const auto owns = [&](const auto &entry) { return !entry.second.VariantSets.empty() && usd::HasPrefix(site, entry.first); };
    for (const auto [id, kept] : r.view<const usd::KeptPrims>().each()) {
        const bool used = users.Inactive.contains(id);
        bool affected = used || std::ranges::any_of(kept.Prims, owns);
        if (!affected) kept.ForEachBranch([&](const auto &, const auto &branch) { affected |= branch.Collections.contains(source); });
        if (!affected) continue;
        r.patch<usd::KeptPrims>(id, [&](auto &saved) {
            for (auto &entry : saved.Prims)
                if (owns(entry))
                    for (auto &set : entry.second.VariantSets | std::views::values) set.RemovedCollections.push_back(source);
            saved.ForEachBranch([&](const auto &, auto &branch) {
                branch.Collections.erase(source);
                if (used)
                    for (auto &[path, data] : branch.Collections) RedirectCollection(data, LightLinkRole(usd::CollectionName(path)), key, replacement);
            });
        });
    }
    for (const auto user : users.Live | std::views::keys) {
        if (user == key) continue;
        auto data = *DefinitionOf(r, user);
        RedirectCollection(data, user.Role, key, replacement);
        StoreCollection(r, user, std::move(data));
    }
    for (auto e : users.Materials) {
        PatchMaterialVariants(r, e, [&](auto &bindings) {
            if (replacement.Owner == Null) std::erase_if(bindings.Site, [&](const auto &binding) { return binding.Set == key.Owner; });
            else
                for (auto &binding : bindings.Site)
                    if (binding.Set == key.Owner) binding.Set = replacement.Owner;
        });
    }
    r.destroy(key.Owner);
}

void ChangeCollection(state::Registry &r, const Edit &a) {
    const auto key = a.Key;
    const auto *current = DefinitionOf(r, key);
    if (!current) return;
    const bool named = key.Role == CollectionRole::Named;
    if (a.Operation == Edit::Delete || a.Operation == Edit::ReplaceUsers || a.Operation == Edit::DetachUsers) return DeleteCollection(r, a);
    if (a.Operation >= Edit::Frame) return ApplyMembers(r, a);
    auto data = a.Operation == Edit::Reset || a.Operation == Edit::Capture || a.Operation == Edit::Share ? Collection{} : *current;
    const auto linkExpression = [&](Entity id) {
        data.Expression = "%:r0";
        data.References = {{.Set = {id}}};
    };
    switch (a.Operation) {
        case Edit::Duplicate:
        case Edit::Promote:
        case Edit::Capture: {
            if (a.Operation == Edit::Capture) {
                const auto query = ResolveCollection(r, key);
                if (!query.Error.empty()) return Fail(r, query.Error);
                data.Expand = Expansion::Exact;
                for (auto e : query.Members(r, FrameScene(r))) {
                    auto route = CollectionRoute(r, e);
                    if (route.empty()) return Fail(r, "Capture requires individually addressable objects.");
                    data.Includes.push_back({std::move(route)});
                }
            } else if (CollectionDefaultsToAll(key.Role) && !data.IncludeRoot) data.IncludeRoot = true;
            const auto stem = named ? CollectionLabel(r, key) : std::string{"Collection"};
            const auto id = AddCollection(r, NameStem(stem), std::move(data));
            if (a.Operation != Edit::Promote) return;
            const auto &added = r.get<const SceneCollection>(id);
            // Incoming references may use either field, independent of this role's mode.
            data = {.IncludeRoot = false, .Mode = added.Rules.Mode, .Expand = added.Rules.Expand, .Includes = {{.Set = {id}}}};
            if (!added.Rules.Expression.empty() || data.Mode == CollectionMode::Expression) linkExpression(id);
            break;
        }
        case Edit::Reset:
            if (CollectionDefaultsToAll(key.Role) != a.IncludeValue) data.IncludeRoot = a.IncludeValue;
            break;
        case Edit::Root:
            data.IncludeRoot = a.IncludeValue;
            if (data.Expand == Expansion::Exact) data.Expand = Expansion::Prims;
            break;
        case Edit::Mode: data.Mode = CollectionMode(a.Row); break;
        case Edit::Expand: data.Expand = Expansion(a.Row); break;
        case Edit::Set:
            if (a.Route.empty() || a.Route.front() == key.Owner || std::ranges::any_of(a.Route, [&](Entity e) { return state::IsDerived(e) || !r.valid(e); })) return;
            SetTarget(data, {a.Route}, a.IncludeValue);
            break;
        case Edit::Selection: AddSelected(r, data, a.IncludeValue, key.Owner); break;
        case Edit::Include:
        case Edit::Share: {
            if (a.Route.empty()) return;
            const auto id = a.Route.front();
            const auto *source = r.try_get<const SceneCollection>(id);
            if (!source || source->Dormant) return;
            if (a.Operation == Edit::Share) data.IncludeRoot = false;
            if (a.Operation == Edit::Share && UsesCollectionExpression(r, {id})) {
                if (source->Name.contains(':') || source->Name == "_")
                    return Fail(r, "Rename this collection with a simple identifier to reference its expression.");
                data.Mode = CollectionMode::Expression;
                linkExpression(id);
            } else if (!std::ranges::contains(data.Includes, CollectionKey{id}, &CollectionTarget::Set))
                data.Includes.push_back({.Set = {id}});
            break;
        }
        case Edit::Local: {
            const bool expression = UsesCollectionExpression(r, key);
            const auto *ref = SharedCollectionInput(data, key.Role, expression);
            if (!ref || !ref->Route.empty()) return;
            const auto *source = DefinitionOf(r, ref->Set);
            if (!source) return;
            const auto *other = SharedCollectionInput(data, key.Role, !expression);
            const bool both = other && *other == *ref;
            // A reference reads one field regardless of the target's mode. Keep local overrides on the other field.
            if (!expression || both) {
                data.Expand = source->Expand;
                data.IncludeRoot = source->IncludeRoot.value_or(CollectionDefaultsToAll(ref->Set.Role));
                data.Includes = source->Includes;
                data.Excludes = source->Excludes;
            }
            if (expression || both) {
                data.Expression = source->Expression;
                data.References = source->References;
            }
            break;
        }
        case Edit::UnlinkSelection:
            if (!named || !ExactList(data)) return;
            std::erase_if(data.Includes, [&](const auto &t) {
                return t.Route.size() == 1 && r.all_of<Selected>(t.Route.front()) && InScene(r, t.Route.front(), FrameScene(r));
            });
            break;
        case Edit::Remove:
        case Edit::Earlier:
        case Edit::Later: {
            auto &list = data.Targets(a.Operation != Edit::Remove || a.IncludeValue);
            if (a.Row >= list.size()) return;
            if (a.Operation == Edit::Remove) list.erase(list.begin() + a.Row);
            else if (const auto next = a.Operation == Edit::Earlier ? a.Row - 1 : a.Row + 1; next < list.size()) std::swap(list[a.Row], list[next]);
            else return;
            break;
        }
        default: return;
    }
    StoreRules(r, key, std::move(data));
}
// Only collect changes during Apply. The picker and drop targets use the same validation.
std::string PrepareAssignment(const state::Registry &r, const AssignCollection &a, std::vector<CollectionTarget> *add) {
    state::IndexSet present;
    if (auto error = CheckCollectionList(r, a.To, {.IndependentOf = a.From, .Members = add && a.Link == Null ? &present : nullptr}); !error.empty()) return error;
    if (a.Link != Null) {
        if (a.From != Null || !a.Route.empty()) return "Choose one list to link.";
        if (auto error = CheckCollectionList(r, a.Link, {.LinkTo = a.To}); !error.empty()) return error;
        if (std::ranges::contains(DefinitionOf(r, {a.To})->Includes, CollectionKey{a.Link}, &CollectionTarget::Set)) return "Already linked.";
        if (add) add->push_back({.Set = {a.Link}});
    } else if (a.Route.empty()) {
        if (a.From != Null) return "Choose a direct member to move.";
        auto selected = SelectedIn(r);
        if (selected.empty()) return "Select objects to add.";
        if (add) std::ranges::sort(selected);
        for (auto e : selected) {
            if (!WholeObject(r, e)) return "Select whole objects to add them.";
            if (add && !present.contains_index(state::Index(e))) add->push_back({{e}});
        }
    } else {
        for (auto e : a.Route)
            if (!WholeObject(r, e)) return "Object no longer available.";
        CollectionTarget item{a.Route};
        const auto e = CollectionObject(r, item);
        if (e == Null || !InScene(r, e, FrameScene(r)) || CollectionRoute(r, e) != a.Route) return "Select the instancer to edit all its placements.";
        if (a.From != Null) {
            state::IndexSet remaining;
            if (auto error = CheckCollectionList(r, a.From, {.IndependentOf = a.To, .Omit = &item, .Members = &remaining}); !error.empty()) return error;
            if (!std::ranges::contains(DefinitionOf(r, {a.From})->Includes, item)) return "Only direct list members can move.";
            if (remaining.contains_index(state::Index(e))) return "Another rule keeps this member in the source. Edit Rules.";
        }
        if (add && !present.contains_index(state::Index(e))) add->push_back(std::move(item));
    }
    return {};
}
} // namespace

std::string CheckAssignment(const state::Registry &r, const AssignCollection &a) { return PrepareAssignment(r, a, nullptr); }

void Apply(state::Registry &r, const Action &action) {
    std::visit(
        overloaded{
            [&](const OpenCollectionPicker &a) { CollectionBrowser::For(r).Picker.emplace(a.Target); },
            [&](const FilterCollectionPicker &a) {
                if (auto &m = CollectionBrowser::For(r).Picker) {
                    m->Filter = a.Text;
                    m->Choice = a.Choice;
                    m->Target.To = a.To;
                }
            },
            [&](const Browse &a) { BrowseScene(r, a); },
            [&](const ExpandCollections &a) {
                if (auto *view = r.try_edit<CollectionView>(FrameScene(r))) view->Open.insert_range(a.Paths);
            },
            [&](const ExpandObject &a) {
                auto e = a.Owner;
                if (a.Node != UINT32_MAX) {
                    const auto *placed = r.try_get<const PlacedEntities>(e);
                    if (!placed || a.Node >= placed->Nodes.size()) return;
                    const auto &block = r.BlockAt(placed->First);
                    if (a.Placement >= block.Count) return;
                    e = r.BlockEntity(block, a.Node, a.Placement);
                }
                auto &tree = r.edit<OutlinerRows>(state::Document);
                if (a.Open) tree.Open.insert(e);
                else tree.Open.erase(e);
                BuildOutlinerRows(r, tree);
            },
            [&](const BrowserText &a) {
                if (a.Input == BrowserText::Search) {
                    auto &tree = r.edit<OutlinerRows>(state::Document);
                    tree.Search = a.Text;
                    BuildOutlinerRows(r, tree);
                    return;
                }
                auto &b = CollectionBrowser::For(r);
                if (a.Input == BrowserText::Name) b.Name = a.Text;
                else {
                    b.Pattern = a.Text;
                    b.ClearDraft();
                    if (a.Preview.Owner != Null) {
                        auto query = QueryPattern(r, a.Preview, a.Text);
                        if (query.Error.empty()) b.Draft = query.Members(r, b.Scene);
                        else b.DraftError = std::move(query.Error);
                    }
                }
            },
            [&](const SetViewportVisibility &a) { ChangeViewportVisibility(r, a); },
            [&](const AssignCollection &a) {
                std::vector<CollectionTarget> additions;
                if (auto error = PrepareAssignment(r, a, &additions); !error.empty()) return Fail(r, error);
                if (a.From != Null) r.patch<SceneCollection>(a.From, [&](auto &set) { std::erase(set.Rules.Includes, CollectionTarget{a.Route}); });
                if (!additions.empty()) r.patch<SceneCollection>(a.To, [&](auto &set) { set.Rules.Includes.append_range(additions | std::views::as_rvalue); });
            },
            [&](const EditCollection &a) { ChangeCollection(r, a); },
            [&](const CollectionText &a) { EditText(r, a); },
            [&](const EditSiteBinding &a) {
                using Change = EditSiteBinding;
                if (!r.all_of<ObjectKind>(a.Owner) || state::IsDerived(a.Owner)) return;
                if (a.Operation == Change::Add) {
                    if (!r.all_of<SceneCollection>(a.Set) || !r.all_of<Material>(a.Material)) return;
                    r.get_or_emplace<ObjectMaterialVariants>(a.Owner);
                }
                if (!r.all_of<ObjectMaterialVariants>(a.Owner)) return;
                PatchMaterialVariants(r, a.Owner, [&](ObjectMaterialVariants &materials) {
                    auto &site = materials.Site;
                    const auto unique = [&](BindingPurpose purpose) {
                        const auto prefix = std::string{"material:binding:collection:"} +
                            (purpose == BindingPurpose::Full ? "full:" : purpose == BindingPurpose::Preview ? "preview:" :
                                                                                                              "");
                        for (unsigned i = 1;; ++i) {
                            auto name = prefix + "binding" + std::to_string(i);
                            if (!std::ranges::contains(site, name, &SiteMaterialBinding::Relationship)) return name;
                        }
                    };
                    if (a.Operation == Change::Add) {
                        const auto at = std::ranges::upper_bound(site, 0u, {}, &SiteMaterialBinding::Slot);
                        site.insert(at, SiteMaterialBinding{a.Set, a.Material, a.PurposeValue, false, unique(a.PurposeValue)});
                        return;
                    }
                    if (a.Row >= site.size()) return;
                    auto &binding = site[a.Row];
                    if (a.Operation == Change::Remove) site.erase(site.begin() + a.Row);
                    else if (a.Operation == Change::Earlier && a.Row && site[a.Row - 1].Slot == binding.Slot) std::swap(site[a.Row - 1], binding);
                    else if (a.Operation == Change::Later && a.Row + 1 < site.size() && site[a.Row + 1].Slot == binding.Slot) std::swap(site[a.Row + 1], binding);
                    else if (a.Operation == Change::Strength) binding.Strong = !binding.Strong;
                    else if (a.Operation == Change::Purpose && binding.Set != state::Null) {
                        binding.Purpose = a.PurposeValue;
                        binding.Relationship = unique(a.PurposeValue);
                    } else if (a.Operation == Change::Assign && r.all_of<Material>(a.Material)) binding.Material = a.Material;
                });
            },
            [&](const SetEnvironmentImage &a) {
                if (!r.all_of<SceneLight>(a.Scene) && !r.all_of<Scene>(a.Scene)) return;
                state::Entity image = state::Null;
                if (!a.Profile) {
                    auto loaded = AddImageFile(r, a.Path);
                    if (!loaded) return Fail(r, loaded.error());
                    image = *loaded;
                }
                if (r.all_of<Scene>(a.Scene)) {
                    r.get_or_emplace<ImageLight>(a.Scene);
                    r.patch<ImageLight>(a.Scene, [&](auto &light) { light.Source = LightTexture{image}; });
                    r.get_or_emplace<PendingViewSetup>(state::Document).WorldOpacity = 1.f;
                    return;
                }
                uint32_t index;
                r.get_or_emplace<LightAssets>(a.Scene);
                r.patch<LightAssets>(a.Scene, [&](auto &assets) {
                    index = a.Profile ? LightAssets::Index(assets.Profiles, project::AssetReference(r, a.Path).string()) :
                                        LightAssets::Index(assets.Images, LightTexture{image}, &LightTexture::ImageEntity);
                });
                usd::DisconnectLightInput(r, a.Scene, a.Profile ? offsetof(SceneLight, Profile) : offsetof(SceneLight, Map));
                r.patch<SceneLight>(a.Scene, [&](SceneLight &light) { (a.Profile ? light.Profile : light.Map) = index; });
            },
            [&](const SetEnvironmentColorSpace &a) {
                const auto space = mx::SpaceName(a.ColorSpace);
                if (!std::ranges::contains(mx::LinearRec709Spaces(), space)) return;
                if (const auto *light = r.try_get<const SceneLight>(a.Scene)) {
                    if (light->Map) r.patch<LightAssets>(a.Scene, [&](auto &refs) { refs.Images.at(light->Map - 1).ColorSpace = space; });
                } else if (const auto *world = r.try_get<const ImageLight>(a.Scene); world && std::holds_alternative<LightTexture>(world->Source))
                    r.patch<ImageLight>(a.Scene, [&](auto &changed) { std::get<LightTexture>(changed.Source).ColorSpace = space; });
            },
            [&](const DefineVariant &a) {
                if (!a.Name || !r.all_of<ObjectKind>(a.Owner)) return;
                const auto &[name, choice, graph] = *a.Name;
                if (name.empty() || choice.empty()) return;
                const auto *instance = r.try_get<const Instance>(a.Owner);
                const auto branch = SetIndex(instance, name), material = SetIndex(r.try_get<const ObjectMaterialVariants>(a.Owner), name);
                const auto *held = r.try_get<const usd::KeptPrims>(a.Owner);
                if ((graph == state::Null ? branch : material) || (held && std::ranges::any_of(held->Prims, [&](const auto &p) { return p.second.VariantSets.contains(name); })))
                    return Fail(r, "This object already has a variant set with that name.");
                const auto add = [&](auto &sets, auto index, auto value) {
                    auto &set = index ? sets[*index] : sets.emplace_back(name, graph == state::Null ? "" : choice);
                    if (!set.Variants.emplace(choice, std::move(value)).second) Fail(r, "This variant name is already in use.");
                };
                if (graph == state::Null) {
                    r.get_or_emplace<ObjectMaterialVariants>(a.Owner);
                    r.patch<ObjectMaterialVariants>(a.Owner, [&](auto &data) { add(data.Sets, material, MaterialBindings{}); });
                    return;
                }
                if (!instance || (instance->Sets.empty() && graph != instance->Base.Subgraph)) return;
                if (graph != instance->Primary().Subgraph && !graph::ReferenceAccepts(r, {a.Owner, graph::ReferenceKind::InstanceSubgraph}, graph)) return Fail(r, "Choose a scene subgraph that does not contain this instance.");
                r.patch<Instance>(a.Owner, [&](Instance &i) { add(i.Sets, branch, i.Sets.empty() ? std::exchange(i.Base, {}) : InstanceBranch{graph}); });
            },
            [&](const EditVariant &a) {
                auto owner = a.Owner;
                if (!a.Edit || !r.valid(owner)) return;
                const auto &[path, name, old, rename, replacement] = *a.Edit;
                const auto valid = [&](const auto &set) {
                    if (!set.Variants.contains(old)) return false;
                    if (!rename.empty()) return !set.Variants.contains(rename);
                    return set.Selection != old || replacement.empty() || (replacement != old && set.Variants.contains(replacement));
                };
                const auto edit = [&](auto &set) {
                    auto entry = set.Variants.extract(old);
                    if (!rename.empty()) {
                        entry.key() = rename;
                        set.Variants.insert(std::move(entry));
                    }
                    if (set.Selection == old) set.Selection = rename.empty() ? replacement : rename;
                    return set.Variants.empty();
                };
                if (!path.empty()) {
                    const auto lookup = [&] {
                        const auto *data = r.try_get<const usd::KeptPrims>(owner);
                        return data ? data->FindSet(path, name) : nullptr;
                    };
                    const auto *set = lookup();
                    if (!set || !valid(*set)) return;
                    if (rename.empty() && set->Selection == old) {
                        owner = SelectSource(r, owner, path, name, replacement);
                        if (!r.valid(owner)) return;
                        set = lookup(); // Switching can replace the object or convert a binding-only set.
                    }
                    if (set) {
                        r.patch<usd::KeptPrims>(owner, [&](auto &data) {
                            auto &sets = data.Prims.at(path).VariantSets;
                            auto &held = sets.at(name);
                            if (rename.empty()) held.Inactive.erase(held.Source(old));
                            if (edit(held)) sets.erase(name);
                        });
                        return;
                    }
                }
                const auto *instance = r.try_get<const Instance>(owner);
                if (const auto i = SetIndex(instance, name)) {
                    const auto &set = instance->Sets[*i];
                    if (!valid(set)) return;
                    const bool removing = rename.empty() && set.Selection == old;
                    if (removing && set.Variants.size() > 1 && replacement.empty()) return;
                    const bool restore_base = removing && set.Variants.size() == 1 && *i == 0;
                    if (restore_base && instance->Sets.size() > 1) return Fail(r, "Remove the additional sets first.");
                    r.patch<Instance>(owner, [&](Instance &data) {
                        if (restore_base) data.Base = std::move(data.Sets.front().Selected());
                        if (edit(data.Sets[*i])) data.Sets.erase(data.Sets.begin() + *i);
                    });
                } else {
                    const auto *materials = r.try_get<const ObjectMaterialVariants>(owner);
                    const auto index = SetIndex(materials, name);
                    if (!index || !valid(materials->Sets[*index])) return;
                    PatchMaterialVariants(r, owner, [&](auto &data) {
                        if (edit(data.Sets[*index])) data.Sets.erase(data.Sets.begin() + *index);
                    });
                }
            },
            [&](const SelectVariant &a) {
                if (!a.Name || !r.valid(a.Owner)) return;
                const auto &[prim, name, variant] = *a.Name;
                if (!prim.empty()) {
                    SelectSource(r, a.Owner, prim, name, variant);
                    return;
                }
                const auto select = [&]<class T>(const T *data, bool clearable) {
                    const auto i = SetIndex(data, name);
                    if (!i) return false;
                    const auto &set = data->Sets[*i];
                    if (set.Selection != variant && (variant.empty() ? clearable : set.Variants.contains(variant)))
                        r.patch<T>(a.Owner, [&](auto &edited) { edited.Sets[*i].Selection = variant; });
                    return true;
                };
                if (!select(r.try_get<const Instance>(a.Owner), false)) select(r.try_get<const ObjectMaterialVariants>(a.Owner), true);
            },
            [&](const BindVariantMaterial &a) {
                if (!a.Set || !r.all_of<ObjectKind>(a.Owner) || !r.all_of<ObjectGeometry>(a.Object)) return;
                if (a.Material && *a.Material != state::Null && !r.all_of<Material>(*a.Material)) return;
                const auto *materials = r.try_get<const ObjectMaterialVariants>(a.Owner);
                const auto set_index = SetIndex(materials, *a.Set);
                if (!a.Set->empty() && (!set_index || materials->Sets[*set_index].Selection.empty())) return;
                const auto *instance = r.try_get<const Instance>(a.Owner);
                bool included = std::ranges::contains(ObjectClosure(r, a.Owner), a.Object);
                if (instance) instance->ForEachPlacement([&](auto graph) { included |= SubgraphPlaces(r, graph, a.Object); });
                if (!included) return;
                if (!materials) r.emplace<ObjectMaterialVariants>(a.Owner);
                PatchMaterialVariants(r, a.Owner, [&](auto &m) {
                    const MaterialBindingSlot slot{a.Object, a.Slot, a.Purpose};
                    auto &bindings = set_index ? m.Sets[*set_index].Selected() : m.Base;
                    if (a.Material) bindings.insert_or_assign(slot, *a.Material);
                    else bindings.erase(slot);
                });
            },
            [&](const Add &a) {
                if (r.view<const Scene>().size() >= MaxScenes) return Fail(r, std::format("Cannot add more than {} scenes", MaxScenes));
                const auto e = r.create();
                r.emplace<Scene>(e);
                EmplaceUniqueName(r, e, a.Name);
            },
            [&](const Remove &a) {
                if (!r.all_of<Scene>(a.Scene)) return;
                if (r.view<const Scene>().size() == 1) return Fail(r, "Cannot remove the only scene");
                for (const auto subgraph : SortedEntities(r.view<const graph::SubgraphItems>())) {
                    if (graph::GraphRoot(r, subgraph) == a.Scene && SubgraphInstanced(r, subgraph)) UnplaceSubgraph(r, subgraph);
                }
                // Remove shared roots from this scene only and delete exclusive roots with their document descendants.
                std::vector<state::Entity> destroyed;
                const auto add_subtree = [&](this const auto &self, state::Entity e) -> void {
                    if (!r.all_of<SubElementOf>(e)) destroyed.push_back(e);
                    for (const auto child : Children{&r, e}) self(child);
                };
                for (const auto root : SortedEntities(r.view<const SceneMembership>())) {
                    const auto &scenes = r.get<const SceneMembership>(root).Scenes;
                    if (!std::ranges::contains(scenes, a.Scene)) continue;
                    if (scenes.size() == 1) add_subtree(root);
                    else r.patch<SceneMembership>(root, [&](auto &m) { std::erase(m.Scenes, a.Scene); });
                }
                Destroy(r, destroyed);
                // Switch affected viewports to the remaining scene with the lowest index.
                const auto remaining = *std::ranges::find_if(r.view<const Scene>(), [&](state::Entity e) { return e != a.Scene; });
                for (const auto [viewport, shown] : r.view<const ViewportScene>().each()) {
                    if (shown.Scene == a.Scene) r.replace<ViewportScene>(viewport, remaining);
                }
                graph::RemoveSubgraphs(r, a.Scene);
                r.destroy(a.Scene);
            },
            [&](const LinkSelected &a) {
                if (!r.all_of<Scene>(a.Scene)) return;
                for (const auto root : TargetRoots(r, a.Target)) {
                    if (!std::ranges::contains(r.get<const SceneMembership>(root).Scenes, a.Scene)) r.patch<SceneMembership>(root, [&](auto &m) { m.Scenes.push_back(a.Scene); });
                }
            },
            [&](const UnlinkSelected &a) {
                for (const auto root : TargetRoots(r, a.Target)) {
                    const auto &scenes = r.get<const SceneMembership>(root).Scenes;
                    if (scenes.size() > 1 && std::ranges::contains(scenes, a.Scene)) r.patch<SceneMembership>(root, [&](auto &m) { std::erase(m.Scenes, a.Scene); });
                }
            },
        },
        action
    );
}
} // namespace action::scene
