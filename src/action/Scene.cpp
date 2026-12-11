#include "action/Scene.h"
#include "SortUnique.h"
#include "action/Errors.h"
#include "action/ScopeResolve.h"
#include "graph/ItemGraph.h"
#include "materialx/Library.h"
#include "object/ObjectOps.h"
#include "render/Image.h"
#include "render/LightComponents.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "scene/SceneGraph.h"
#include "usd/SceneImport.h"
#include "viewport/ViewportEvents.h"
#include "viewport/ViewportScene.h"

#include <format>

namespace action::scene {
namespace {
// The distinct membership roots addressed by the action.
std::vector<state::Entity> TargetRoots(const state::Registry &r, const Target &target) {
    std::vector<state::Entity> roots;
    ForEachTarget(target, [&] { return FindActiveEntity(r); }, [&](auto &&fn) { for (const auto e : SelectedIn(r)) fn(e); }, [&](state::Entity e) {
        const auto root = MembershipRoot(r, e);
        if (root != state::Null) roots.push_back(root); });
    SortUnique(roots);
    return roots;
}
// An owner with neither bindings nor variant definitions needs no component.
void PatchMaterialVariants(state::Registry &r, state::Entity owner, auto &&patch) {
    const auto &materials = r.patch<ObjectMaterialVariants>(owner, patch);
    if (materials.Base.empty() && materials.Sets.empty()) r.remove<ObjectMaterialVariants>(owner);
}
} // namespace

void Apply(state::Registry &r, const Action &action) {
    std::visit(
        overloaded{
            [&](const SetEnvironmentImage &a) {
                if (!r.all_of<Scene>(a.Scene)) return;
                const auto image = AddImageFile(r, a.Path);
                if (!image) return Fail(r, image.error());
                auto light = r.all_of<ImageLight>(a.Scene) ? r.get<const ImageLight>(a.Scene) : ImageLight{};
                light.Source = EquirectangularImageLight{*image};
                r.emplace_or_replace<ImageLight>(a.Scene, std::move(light));
                // The active viewport shows the environment behind the scene under rendered lighting.
                r.get_or_emplace<PendingViewSetup>(state::Document).WorldOpacity = 1.f;
            },
            [&](const SetEnvironmentColorSpace &a) {
                const auto *light = r.try_get<const ImageLight>(a.Scene);
                if (!light) return;
                const auto *image = std::get_if<EquirectangularImageLight>(&light->Source);
                const auto space = mx::SpaceName(a.ColorSpace);
                if (!image || image->ColorSpace == space || !std::ranges::contains(mx::LinearRec709Spaces(), space)) return;
                r.patch<ImageLight>(a.Scene, [&](ImageLight &changed) { std::get<EquirectangularImageLight>(changed.Source).ColorSpace = space; });
            },
            [&](const DefineMaterialVariant &a) {
                if (!a.Name || !r.all_of<ObjectKind>(a.Owner) || r.all_of<CopyOf>(a.Owner) || a.Name->Set.empty() || a.Name->Variant.empty()) return;
                if (!r.all_of<ObjectMaterialVariants>(a.Owner)) {
                    if (a.Remove) return;
                    r.emplace<ObjectMaterialVariants>(a.Owner);
                }
                PatchMaterialVariants(r, a.Owner, [&](auto &materials) {
                    auto &sets = materials.Sets;
                    const auto set = std::ranges::find(sets, a.Name->Set, &MaterialVariantSet::Name);
                    if (set == sets.end()) {
                        if (!a.Remove) sets.push_back({.Name = a.Name->Set, .Variants = {{a.Name->Variant, {}}}});
                        return;
                    }
                    if (!a.Remove) {
                        set->Variants.try_emplace(a.Name->Variant);
                        return;
                    }
                    set->Variants.erase(a.Name->Variant);
                    if (set->Selection == a.Name->Variant) set->Selection.clear();
                    if (set->Variants.empty()) sets.erase(set);
                });
            },
            [&](const SelectVariant &a) {
                if (!a.Name || !r.valid(a.Owner)) return;
                if (!a.Name->Prim.empty()) {
                    if (const auto selected = usd::SelectVariant(r, a.Owner, a.Name->Prim, a.Name->Set, a.Name->Variant); !selected) Fail(r, std::format("Cannot select variant '{}' of set '{}': {}", a.Name->Variant, a.Name->Set, selected.error()));
                    return;
                }
                const auto *materials = r.try_get<const ObjectMaterialVariants>(a.Owner);
                if (!materials) return;
                const auto set = std::ranges::find(materials->Sets, a.Name->Set, &MaterialVariantSet::Name);
                if (set == materials->Sets.end() || (!a.Name->Variant.empty() && !set->Variants.contains(a.Name->Variant))) return;
                if (set->Selection == a.Name->Variant) return;
                const auto index = set - materials->Sets.begin();
                r.patch<ObjectMaterialVariants>(a.Owner, [&](auto &m) { m.Sets[index].Selection = a.Name->Variant; });
            },
            [&](const BindVariantMaterial &a) {
                if (!a.Set || !r.all_of<ObjectKind>(a.Owner) || r.all_of<CopyOf>(a.Owner) || !r.all_of<ObjectGeometry>(a.Object)) return;
                if (a.Material && *a.Material != state::Null && !r.all_of<Material>(*a.Material)) return;
                const auto *materials = r.try_get<const ObjectMaterialVariants>(a.Owner);
                std::optional<size_t> set_index;
                if (!a.Set->empty()) {
                    if (!materials) return;
                    const auto set = std::ranges::find(materials->Sets, *a.Set, &MaterialVariantSet::Name);
                    if (set == materials->Sets.end() || set->Selection.empty()) return;
                    set_index = set - materials->Sets.begin();
                }
                const auto *instance = r.try_get<const Instance>(a.Owner);
                // A cook can replace the objects a graph generates, so a binding takes no object at or below one, or below an instance's copy of one.
                const auto generated = [&] {
                    for (auto e = a.Object; e != state::Null; e = ParentOrNull(r, e))
                        if (std::ranges::binary_search(GeneratedBelow(r, ParentOrNull(r, e)), e)) return true;
                    return false;
                };
                const bool included = std::ranges::contains(ObjectClosure(r, a.Owner), a.Object) || (instance && !generated() && SubgraphCopies(r, instance->SubgraphEntity, a.Object));
                if (!included) return;
                if (!materials) r.emplace<ObjectMaterialVariants>(a.Owner);
                PatchMaterialVariants(r, a.Owner, [&](auto &m) {
                    const MaterialBindingSlot slot{a.Object, a.Slot, a.Purpose};
                    auto &bindings = set_index ? m.Sets[*set_index].Variants.at(m.Sets[*set_index].Selection) : m.Base;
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
                // A subgraph of the scene that an instance or a prototype uses moves to the document with its items.
                for (const auto subgraph : SortedEntities(r.view<const graph::SubgraphItems>())) {
                    if (graph::GraphRoot(r, subgraph) == a.Scene && SubgraphInstanced(r, subgraph)) UnplaceSubgraph(r, subgraph);
                }
                // A root in another scene leaves this one, and a root only in this one goes with its descendants.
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
                // A viewport showing the scene shows the lowest-index scene that remains.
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
