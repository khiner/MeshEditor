#include "action/Scene.h"
#include "SortUnique.h"
#include "action/Errors.h"
#include "action/ScopeResolve.h"
#include "graph/ItemGraph.h"
#include "materialx/Library.h"
#include "object/ObjectOps.h"
#include "project/Assets.h"
#include "render/Image.h"
#include "render/LightComponents.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "usd/Kept.h"
#include "usd/LightFields.h"
#include "usd/SceneImport.h"
#include "viewport/ViewportEvents.h"
#include "viewport/ViewportScene.h"

#include <format>

namespace action::scene {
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
    if (materials.Base.empty() && materials.Sets.empty()) r.remove<ObjectMaterialVariants>(owner);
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
} // namespace

void Apply(state::Registry &r, const Action &action) {
    std::visit(
        overloaded{
            [&](const EditLightLink &a) {
                if (!r.all_of<SceneLight>(a.Owner)) return;
                auto &links = r.get_or_emplace<LightLinks>(a.Owner);
                auto &group = a.Casters ? links.Shadow : links.Light;
                group.Expression.clear();
                switch (a.Operation) {
                    case EditLightLink::Root:
                        group.IncludeRoot = a.Include;
                        group.ExplicitOnly = false;
                        break;
                    case EditLightLink::Set:
                        if (!a.Route.empty() && a.Route.front() != a.Owner) group.Rules[a.Route] = a.Include;
                        break;
                    case EditLightLink::Remove: group.Rules.erase(a.Route); break;
                    case EditLightLink::Selection:
                        for (auto e : SelectedIn(r))
                            if (e != a.Owner && r.all_of<ObjectKind>(e)) group.Rules[{e}] = a.Include;
                        break;
                }
                if (links == LightLinks{}) r.remove<LightLinks>(a.Owner);
                else r.patch<LightLinks>(a.Owner);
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
