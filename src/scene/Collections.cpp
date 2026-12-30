#include "scene/Collections.h"
#include "CameraTypes.h"

#include "SortUnique.h"
#include "armature/ArmatureComponents.h"
#include "mesh/MeshComponents.h"
#include "physics/PhysicsChanges.h"
#include "physics/PhysicsTypes.h"
#include "render/LightComponents.h"
#include "render/MaterialComponents.h"
#include "render/RenderChanges.h"
#include "scene/Instance.h"
#include "scene/SceneChanges.h"
#include "scene/SceneGraph.h"
#include "usd/Kept.h"
#include "usd/LightFields.h"
#include "usd/SceneExport.h"
#include "usd/SceneImport.h"

using state::Entity, state::Null;

bool CollectionDefaultsToAll(CollectionRole role) {
    return role == CollectionRole::Receivers || role == CollectionRole::Casters || role == CollectionRole::RenderVisibility || role == CollectionRole::CameraVisibility;
}

const CollectionTarget *SharedCollectionInput(const Collection &data, CollectionRole role, bool expression) {
    const auto &inputs = data.Inputs(expression);
    if (inputs.size() != 1) return nullptr;
    if (expression ? data.Expression != "%:r0" : !data.Excludes.empty() || data.Root(CollectionDefaultsToAll(role))) return nullptr;
    const auto &ref = inputs.front();
    return ref.Set.Owner == Null ? nullptr : &ref;
}

void StoreCollection(state::Registry &r, CollectionKey key, Collection data) {
    if (key.Role == CollectionRole::Named) {
        r.patch<SceneCollection>(key.Owner, [&](auto &set) { set.Dormant = false; set.Rules = std::move(data); });
    } else if (IsPassRole(key.Role)) {
        r.patch<PassCollections>(key.Owner, [&](auto &pass) { pass.Rules[PassIndex(key.Role)] = std::move(data); });
    } else if (key.Role == CollectionRole::Colliders) {
        r.patch<CollisionFilter>(key.Owner, [&](auto &filter) {
            if (data == Collection{} && filter.GroupPath.empty()) filter.Members.reset();
            else filter.Members = std::move(data);
        });
    } else {
        auto &links = r.get_or_emplace<LightLinks>(key.Owner);
        links.Rules(key.Role) = std::move(data);
        if (links == LightLinks{}) r.remove<LightLinks>(key.Owner);
        else r.patch<LightLinks>(key.Owner);
    }
}

const Collection *DefinitionOf(const state::Registry &r, CollectionKey key) {
    if (!r.valid(key.Owner)) return nullptr;
    if (key.Role == CollectionRole::Named) {
        const auto *set = r.try_get<const SceneCollection>(key.Owner);
        return set && !set->Dormant ? &set->Rules : nullptr;
    }
    if (IsPassRole(key.Role)) {
        const auto *pass = r.try_get<const PassCollections>(key.Owner);
        return pass ? &pass->Rules[PassIndex(key.Role)] : nullptr;
    }
    static const Collection empty;
    if (key.Role == CollectionRole::Colliders) {
        const auto *filter = r.try_get<const CollisionFilter>(key.Owner);
        return !filter ? nullptr : filter->Members ? &*filter->Members :
                                                     &empty;
    }
    if (!r.all_of<SceneLight>(key.Owner)) return nullptr;
    const auto *links = r.try_get<const LightLinks>(key.Owner);
    return links ? &links->Rules(key.Role) : &empty;
}

std::string CollectionLabel(const state::Registry &r, CollectionKey key) {
    if (key.Role == CollectionRole::Named)
        if (const auto *set = r.try_get<const SceneCollection>(key.Owner)) return set->Dormant ? set->Label() + " (inactive)" : set->Label();
    if (!DefinitionOf(r, key)) return "Missing collection";
    if (IsPassRole(key.Role)) return r.get<const OutputDefinition>(key.Owner).Path + " / " + std::string{PassRoleNames[PassIndex(key.Role)]};
    if (key.Role == CollectionRole::Colliders) return r.get<const CollisionFilter>(key.Owner).Name + " / Colliders";
    return GetName(r, key.Owner) + (key.Role == CollectionRole::Casters ? " / Shadow casters" : " / Receivers");
}

std::string CollectionPath(const state::Registry &r, CollectionKey key, bool source) {
    if (key.Role == CollectionRole::Named ? !r.all_of<SceneCollection>(key.Owner) : !DefinitionOf(r, key)) return {};
    if (key.Role == CollectionRole::Colliders) {
        const auto &filter = r.get<const CollisionFilter>(key.Owner);
        return (filter.GroupPath.empty() ? "/Physics/" + usd::PrimName(filter.Name) : filter.GroupPath) + ".collection:colliders";
    }
    if (IsPassRole(key.Role)) return r.get<const OutputDefinition>(key.Owner).Path + ".collection:" + std::string{PassRoleNames[PassIndex(key.Role)]};
    if (key.Role != CollectionRole::Named)
        return usd::PrimPathOf(r, key.Owner) + (key.Role == CollectionRole::Casters ? ".collection:shadowLink" : ".collection:lightLink");
    const auto &set = r.get<const SceneCollection>(key.Owner);
    const auto path = set.Owner == Null ? (set.Site.empty() ? "/Collections" : set.Site) : usd::PrimPathOf(r, set.Owner) + set.Site;
    return path + ".collection:" + (source && !set.SourceName.empty() ? set.SourceName : set.Name);
}

namespace {
void ForDefinitions(const state::Registry &r, auto &&fn) {
    for (const auto [e, pass] : r.view<const PassCollections>().each())
        for (auto role : PassRoles) fn(CollectionKey{e, role}, pass.Rules[PassIndex(role)]);
    for (const auto [e, filter] : r.view<const CollisionFilter>().each())
        if (filter.Members) fn(CollectionKey{e, CollectionRole::Colliders}, *filter.Members);
    for (const auto [e, set] : r.view<const SceneCollection>().each()) fn(CollectionKey{e}, set.Rules);
    for (const auto [e, links] : r.view<const LightLinks>(state::Stored).each()) {
        fn(CollectionKey{e, CollectionRole::Receivers}, links.Light);
        fn(CollectionKey{e, CollectionRole::Casters}, links.Shadow);
    }
}

std::string OwnerPath(const state::Registry &r, CollectionKey key) {
    const auto path = CollectionPath(r, key);
    return path.substr(0, path.find('.'));
}

Entity ResolveRoute(const state::Registry &r, Entity context, std::span<const Entity> route) {
    if (route.empty()) return Null;
    auto e = route.front();
    if (context != Null) {
        if (const auto at = PlacedAtOf(r, context)) e = PlacedFor(r, at->Owner, e, at->Placement, at->Placed->Nodes[at->Node].Placer);
        else e = PlacedFor(r, context, e);
    }
    for (const auto source : route.subspan(1)) {
        const auto at = PlacedAtOf(r, e);
        e = at ? PlacedFor(r, at->Owner, source, at->Placement, at->Node) : PlacedFor(r, e, source);
        if (e == source) return Null;
    }
    return e;
}

// A native instance has addressable proxy paths. A point instancer has a single addressable prim.
bool NativeProxy(const PlacedEntities &placed, uint32_t node) {
    for (; node != InvalidOffset; node = placed.Nodes[node].Placer)
        if (placed.Nodes[node].At != InvalidOffset) return false;
    return true;
}

void ForSites(const state::Registry &r, auto &&fn) {
    for (auto e : r.view<const ObjectKind>(state::Documents, state::Exclude<SubElementOf>)) {
        fn(e);
        if (!r.all_of<Instance>(e)) continue;
        const auto *placed = r.try_get<const PlacedEntities>(e);
        if (!placed) continue;
        const auto &block = r.BlockAt(placed->First);
        for (uint32_t k = 0; k < placed->Nodes.size(); ++k) {
            const auto &node = placed->Nodes[k];
            if (NativeProxy(*placed, k) && r.all_of<ObjectKind>(node.Source) && !r.all_of<SubElementOf>(node.Source)) fn(r.BlockEntity(block, k, 0));
        }
    }
}

usd::PatternSite SiteFacts(const state::Registry &r, Entity e, bool facts) {
    usd::PatternSite site{usd::PrimPathOf(r, e)};
    if (!facts) return site;
    const auto source = PlacedSource(r, e);
    site.Type = usd::ObjectPrimType(r, source);
    if (const auto *light = r.try_get<const SceneLight>(source)) {
        if (light->Type == LightType::Mesh) site.Apis.push_back("MeshLightAPI");
        bool shaping = light->HasCone() || light->Profile, shadow = false;
        usd::LightFields(*light, 1, [&]<auto M>(std::string_view name, auto fallback, double) {
            if (light->*M == fallback) return;
            shaping |= name.starts_with("inputs:shaping:");
            shadow |= name.starts_with("inputs:shadow:");
        });
        if (shaping) site.Apis.push_back("ShapingAPI");
        if (shadow) site.Apis.push_back("ShadowAPI");
    }
    if (r.all_of<ArmatureModifier>(source)) site.Apis.push_back("SkelBindingAPI");
    if (const auto *body = r.try_get<const PhysicsMotion>(source)) {
        site.Apis.push_back("PhysicsRigidBodyAPI");
        if (body->Mass || body->CenterOfMass || body->InertiaDiagonal) site.Apis.push_back("PhysicsMassAPI");
    }
    if (r.all_of<CollisionExclusions>(source)) site.Apis.push_back("PhysicsFilteredPairsAPI");
    if (const auto *shape = r.try_get<const ColliderShape>(source)) {
        site.Apis.push_back("PhysicsCollisionAPI");
        if (shape->MeshEntity != Null) site.Apis.push_back("PhysicsMeshCollisionAPI");
    }
    if (const auto *kept = r.try_get<const usd::KeptPrims>(source))
        if (const auto at = kept->Prims.find(source == e ? site.Path : usd::PrimPathOf(r, source)); at != kept->Prims.end()) {
            site.Apis.append_range(at->second.ApiSchemas);
            if (!at->second.Type.empty()) site.Type = at->second.Type;
            if (const auto kind = at->second.Metadata.find("kind"); kind != at->second.Metadata.end() && !kind->second.Texts.empty()) site.Kind = kind->second.Texts.front();
            for (const auto &[name, set] : at->second.VariantSets) site.Variants.emplace(name, set.Selection);
        }
    if (const auto *instance = r.try_get<const Instance>(source))
        for (const auto &set : instance->Sets) site.Variants[set.Name] = set.Selection;
    if (const auto *materials = r.try_get<const ObjectMaterialVariants>(source)) {
        for (const auto &set : materials->Sets) site.Variants[set.Name] = set.Selection;
        if (!materials->Site.empty() || !materials->Base.empty()) site.Apis.push_back("MaterialBindingAPI");
    }
    return site;
}

SceneChanges::PatternInputs PatternInputs(const state::Registry &r, CollectionSubjects subjects, bool facts) {
    SceneChanges::PatternInputs inputs{.Inspect = subjects.Inspect};
    inputs.Paths.assign_range(subjects.Paths);
    std::vector<usd::PatternSite> sites;
    std::multimap<Entity, const SceneCollection *> definitions;
    if (facts) {
        auto &names = r.Resources.get<SceneChanges>().CollectionNames.emplace();
        for (const auto [id, set] : r.view<const SceneCollection>().each())
            if (!set.Dormant) {
                definitions.emplace(set.Owner, &set);
                names.emplace(id, CollectionPath(r, {id}));
            }
    }
    const auto collect = [&](Entity e) {
        const auto source = facts || subjects.Scope == CollectionSubjects::Materials ? PlacedSource(r, e) : e;
        const size_t base = sites.size();
        const auto append = [&](usd::PatternSite site, std::string_view suffix) {
            if (facts) {
                const auto [begin, end] = definitions.equal_range(source);
                for (auto i = begin; i != end; ++i)
                    if (i->second->Site == suffix) site.Apis.push_back("CollectionAPI:" + i->second->Name);
            }
            sites.push_back(std::move(site));
            inputs.Objects.emplace_back(e, suffix);
        };
        append(SiteFacts(r, e, facts), {});
        auto paths = subjects.Inspect == e ? subjects.Paths : std::span<const std::string>{};
        if (subjects.Inspect != e && subjects.Scope == CollectionSubjects::Materials) paths = MaterialSubsetsOf(r, source).Paths;
        for (const auto &suffix : paths) append({sites[base].Path + suffix, suffix.contains('.') ? "" : "GeomSubset"}, suffix);
    };
    // Transform, camera and light guides also own render slots. Only meshes receive shading.
    const auto candidates = [&](auto view) {
        state::IndexSet visited;
        for (auto e : view) {
            const auto *kind = r.try_get<const ObjectKind>(e);
            if (!kind || (subjects.Scope != CollectionSubjects::Colliders && kind->Value != ObjectType::Mesh) || r.all_of<SubElementOf>(e)) continue;
            if (state::IsDerived(e)) {
                const auto at = PlacedAtOf(r, e);
                if (!at || !r.all_of<Instance>(at->Owner) || !NativeProxy(*at->Placed, at->Node)) continue;
            }
            if (!facts) collect(e);
            else {
                // An expression can test any ancestor. Gather shared parents once.
                for (auto at = e; at != Null && !visited.contains_index(state::Index(at)); at = ParentOrNull(r, at)) {
                    visited.emplace(at);
                    if (r.all_of<ObjectKind>(at)) collect(at);
                }
            }
        }
    };
    if (subjects.Scope == CollectionSubjects::All) ForSites(r, collect);
    else if (subjects.Scope == CollectionSubjects::Colliders) candidates(r.view<const ColliderShape>());
    else candidates(r.view<const RenderInstance>());
    inputs.Index = usd::IndexPatternSites(std::move(sites), facts);
    return inputs;
}

bool MemberSite(const state::Registry &r, Entity e, Entity scene) {
    return r.all_of<ObjectKind>(e) && !r.all_of<SubElementOf>(e) && InScene(r, e, scene);
}

// Each occurrence contributes once. Resolve lists strongest first, but evaluate expressions
// on the way back up so shared inputs can release their masks after the last use.
struct Resolver {
    const state::Registry &R;
    const Collection *Draft{};
    const CollectionListRequest *List{};
    CollectionQuery Result;
    std::optional<std::map<std::string, Entity>> Literals;
    bool Any{};
    static CollectionQuery::Rule RuleFor(Expansion expansion) {
        if (expansion == Expansion::Exact) return CollectionQuery::Exact;
        return expansion == Expansion::Properties ? CollectionQuery::Properties : CollectionQuery::Subtree;
    }
    void Add(Entity context, const CollectionTarget &target, CollectionQuery::Rule rule) {
        if (target.Route.empty() && target.Path.contains(".collection:")) return;
        Any = true;
        if (target.Route.empty()) {
            if (!target.Path.starts_with('/') || target.Path.contains('.')) return;
            if (!Literals) {
                Literals.emplace();
                ForSites(R, [&](Entity e) { Literals->emplace(usd::PrimPathOf(R, e), e); });
            }
            if (const auto it = Literals->find(target.Path); it != Literals->end()) Result.Rules.try_emplace(it->second, rule);
        } else if (auto e = ResolveRoute(R, context, target.Route); e != Null) {
            if (target.Path.empty()) Result.Rules.try_emplace(e, rule);
            else Result.Paths[e].try_emplace(target.Path, rule);
        }
    }

    struct Node {
        const Collection *Data{};
        size_t Users{1}, Remaining{};
        bool Active{};
        std::vector<uint8_t> Matches;
    };
    using Input = std::pair<CollectionKey, Entity>;
    std::map<Input, Node> Nodes;
    std::vector<Node *> Order;

    // Edits only follow dependencies. During assignment the same walk collects direct members.
    void Walk(CollectionKey key, Entity occurrence, bool pattern, bool checkCycle = false) {
        const bool resolve = !checkCycle && !List;
        std::vector<decltype(Nodes)::iterator> stack;
        const auto push = [&](CollectionKey id, Entity context) {
            auto [it, fresh] = Nodes.try_emplace({id, context});
            auto &node = it->second;
            if (!fresh) {
                ++node.Users;
                if (node.Active && (!checkCycle || id == key)) Result.Error = "Circular collection reference through " + CollectionLabel(R, id);
                return;
            }
            const auto *data = key == id && Draft ? Draft : DefinitionOf(R, id);
            if (List && (!data || !ExactList(*data))) {
                Result.Error = "Use Rules to edit complex collections or their inputs.";
                return;
            }
            if (!data) return;
            node = {.Data = data, .Remaining = data->Inputs(pattern).size(), .Active = true};
            stack.push_back(it);
            if (pattern || !resolve) return;
            for (const auto &t : data->Excludes) Add(context, t, CollectionQuery::Exclude);
            if (!Result.Root && data->Root(CollectionDefaultsToAll(id.Role))) Result.Root = RuleFor(data->Expand);
        };
        push(key, occurrence);
        while (!stack.empty()) {
            auto &[input, node] = *stack.back();
            const auto &data = *node.Data;
            if (!node.Remaining) {
                if (pattern && resolve && !data.Expression.empty()) Order.push_back(&node);
                node.Active = false;
                stack.pop_back();
                continue;
            }
            const auto &t = data.Inputs(pattern)[--node.Remaining];
            if (t.Set.Owner == Null && !pattern) {
                if (resolve) Add(input.second, t, RuleFor(data.Expand));
                else if (List && List->Members && !(List->Omit && input.first == key && t == *List->Omit)) {
                    const auto e = CollectionObject(R, t);
                    if (e != Null && (List->Scene == Null || MemberSite(R, e, List->Scene))) List->Members->emplace(e);
                }
            } else if (pattern || !resolve) push(t.Set, Null);
            else if (t.Route.empty()) push(t.Set, input.second);
            else if (auto next = ResolveRoute(R, input.second, t.Route); next != Null) push(t.Set, next);
        }
    }

    bool UseExpression(CollectionKey key, Entity occurrence, bool modeOnly = false) {
        const auto *data = Draft ? Draft : DefinitionOf(R, key);
        if (!data) return false;
        if (data->Mode == CollectionMode::Expression) return true;
        if (modeOnly && (data->Mode == CollectionMode::Relationship || data->Expression.empty())) return false;
        Walk(key, occurrence, false);
        return data->Mode == CollectionMode::Automatic && !Any && !Result.Root && !data->Expression.empty();
    }

    void Evaluate(CollectionKey key, CollectionSubjects subjects) {
        Nodes.clear();
        Walk(key, Null, true);
        if (!Result.Error.empty() || Order.empty()) return;
        const bool facts = std::ranges::any_of(Order, [](auto *n) { return n->Data->Expression.contains('{'); });
        auto &inputs = R.Resources.get<SceneChanges>().Patterns[{subjects.Scope, facts}];
        if (!inputs.Index || subjects.Inspect != inputs.Inspect || !std::ranges::equal(subjects.Paths, inputs.Paths))
            inputs = PatternInputs(R, subjects, facts);
        // A pure reference can take the last user's answer without evaluating Sdf or copying the mask.
        std::vector<std::span<const uint8_t>> refs;
        for (auto *node : Order) {
            const auto &data = *node->Data;
            refs.clear();
            for (const auto &ref : data.References) refs.emplace_back(Nodes.at({ref.Set, Null}).Matches);
            if (data.Expression == "%:r0" && refs.size() == 1) {
                auto &source = Nodes.at({data.References.front().Set, Null});
                if (source.Users == 1) node->Matches = std::move(source.Matches);
                else node->Matches = source.Matches;
            } else {
                Result.Error = usd::MatchPattern(data.Expression, inputs.Index, refs, node->Matches);
                if (!Result.Error.empty()) return;
            }
            for (const auto &ref : data.References) {
                auto &source = Nodes.at({ref.Set, Null});
                if (!--source.Users) source.Matches = std::vector<uint8_t>{};
            }
        }
        const auto &matches = Nodes.at({key, Null}).Matches;
        for (size_t i = 0; i < matches.size(); ++i)
            if (matches[i]) {
                const auto &[e, path] = inputs.Objects[i];
                if (path.empty()) Result.Rules.emplace(e, CollectionQuery::Exact);
                else Result.Paths[e].emplace(path, CollectionQuery::Exact);
            }
    }
};
} // namespace

std::vector<std::string> CollectionPaths(const state::Registry &r, Entity e) {
    const auto source = PlacedSource(r, e);
    auto site = SiteFacts(r, source, true);
    for (const auto [_, set] : r.view<const SceneCollection>().each())
        if (!set.Dormant && set.Owner == source && set.Site.empty()) site.Apis.push_back("CollectionAPI:" + set.Name);
    std::vector<std::string> paths;
    for (const auto &name : usd::SchemaProperties(site)) paths.push_back("." + name);
    const auto &subsets = MaterialSubsetsOf(r, source);
    if (const auto *m = r.try_get<const ObjectMaterialVariants>(source))
        for (const auto &b : m->Site) paths.push_back(subsets.Path(b.Slot) + "." + b.Relationship);
    if (!subsets.Paths.empty()) {
        const auto subset = usd::SchemaProperties({{}, "GeomSubset"});
        for (const auto &path : subsets.Paths) {
            paths.push_back(path);
            for (const auto &name : subset) paths.push_back(path + "." + name);
        }
    }
    if (const auto *kept = r.try_get<const usd::KeptPrims>(source))
        if (const auto it = kept->Prims.find(site.Path); it != kept->Prims.end())
            for (const auto &[name, _] : it->second.Properties) paths.push_back("." + name);
    SortUnique(paths);
    return paths;
}

bool UsesCollectionExpression(const state::Registry &r, CollectionKey key) {
    return Resolver{r}.UseExpression(key, Null, true);
}

Entity CollectionObject(const state::Registry &r, const CollectionTarget &target) {
    return target.Route.empty() || !target.Path.empty() ? Null : ResolveRoute(r, Null, target.Route);
}

CollectionQuery ResolveCollection(const state::Registry &r, CollectionKey key, Entity occurrence, CollectionSubjects subjects, const Collection *draft) {
    Resolver resolver{r, draft};
    if (resolver.UseExpression(key, occurrence)) resolver.Evaluate(key, subjects);
    return std::move(resolver.Result);
}

std::string CheckCollectionList(const state::Registry &r, Entity id, CollectionListRequest request) {
    Resolver resolver{.R = r, .List = &request};
    resolver.Walk({id}, Null, false);
    if (!resolver.Result.Error.empty()) return resolver.Result.Error;
    const auto reaches = [&](Entity e) { return e != Null && resolver.Nodes.contains({{e}, Null}); };
    if (reaches(request.LinkTo)) return "This link would create a cycle.";
    if (reaches(request.IndependentOf)) return "These collections depend on each other. Edit Rules.";
    return {};
}

CollectionQuery::Match CollectionQuery::Lookup(const state::Registry &r, Entity e, std::string_view relative) const {
    const auto dot = relative.find('.');
    const bool property = dot != relative.npos;
    if (!relative.empty() && !Paths.empty()) {
        if (const auto paths = Paths.find(e); paths != Paths.end()) {
            const auto &rules = paths->second;
            if (const auto it = rules.find(relative); it != rules.end()) return {it->second != Exclude, e};
            if (property && dot)
                if (const auto it = rules.find(relative.substr(0, dot)); it != rules.end() && (it->second == Properties || it->second == Exclude))
                    return {it->second == Properties, e};
        }
    }
    for (auto at = e; at != Null; at = ParentOrNull(r, at)) {
        const auto it = Rules.find(at);
        if (it == Rules.end()) continue;
        if (it->second == Exclude) return {false, at};
        if (property ? it->second == Properties : it->second != Exact || (at == e && relative.empty())) return {true, at};
    }
    return {property ? Root == Properties : Root != Exclude, Null};
}

std::vector<Entity> CollectionQuery::Members(const state::Registry &r, Entity scene) const {
    std::vector<Entity> objects;
    // Expressions and exact lists already have their result in entity order.
    if (!Root && std::ranges::all_of(Rules, [](auto &item) { return item.second <= Exact; })) {
        for (auto [e, rule] : Rules)
            if (rule && MemberSite(r, e, scene)) objects.push_back(e);
        return objects;
    }
    ForSites(r, [&](Entity e) {
        if (InScene(r, e, scene) && Contains(r, e)) objects.push_back(e);
    });
    std::ranges::sort(objects);
    return objects;
}

const CollectionQuery &CachedQuery(const state::Registry &r, CollectionKey key) {
    auto &query = r.Resources.get<SceneChanges>().Results[{Null, key}].Query;
    if (!query) query = key.Owner == Null ? CollectionQuery{.Root = CollectionQuery::Subtree} : ResolveCollection(r, key);
    return *query;
}

const std::vector<Entity> &CollectionMembers(const state::Registry &r, Entity scene, CollectionKey key) {
    auto &members = r.Resources.get<SceneChanges>().Results[{scene, key}].Members;
    if (!members) {
        const auto &query = CachedQuery(r, key);
        members = query.Error.empty() ? query.Members(r, scene) : std::vector<Entity>{};
    }
    return *members;
}

bool AppendCollectionMask(const state::Registry &r, Entity scene, Entity id, state::IndexSet &matches) {
    const auto *rules = DefinitionOf(r, {id});
    if (!rules) return false;
    auto &pages = r.Resources.get<SceneChanges>().Results[{scene, {id}}].Pages;
    if (!pages) {
        state::IndexSet mask;
        if (rules->Expand != Expansion::Exact || !CheckCollectionList(r, id, {.Scene = scene, .Members = &mask}).empty()) {
            if (!CachedQuery(r, {id}).Error.empty()) return false;
            mask.clear();
            for (auto e : CollectionMembers(r, scene, {id})) mask.emplace(e);
        }
        pages.emplace();
        mask.ForEachPage(~uint64_t{0}, [&](uint32_t page, uint32_t bits) { pages->emplace_back(page, bits); });
    }
    for (auto [page, bits] : *pages) matches.Mark(page, bits);
    return true;
}

void UpdateCollectionUsers(state::Registry &r) {
    auto &scene = r.Resources.get<SceneChanges>();
    auto &physics = r.Resources.get<PhysicsChanges>();
    auto &render = r.Resources.get<RenderChanges>();
    const bool structure = AnyChanged(scene.CollectionSites, scene.Hierarchy, scene.Names, scene.Membership);
    scene.CollectionSites.clear();
    // Editing rules preserves the schema index. Adding, removing or renaming a definition changes hasAPI.
    auto &names = scene.CollectionNames;
    const auto changed = [&](Entity id) {
        const auto old = names->find(id);
        const auto *set = r.try_get<const SceneCollection>(id);
        if (!set || set->Dormant) return old != names->end();
        return old == names->end() || old->second != CollectionPath(r, {id});
    };
    const bool facts = names && (!scene.CollectionFacts.empty() || (!structure && std::ranges::any_of(scene.Collections, changed)));
    if (structure || !render.InstanceDestroyed.empty()) scene.ClearCollectionSites();
    else if (facts || !scene.Collections.empty()) {
        scene.InvalidateResults();
        if (facts) std::erase_if(scene.Patterns, [](const auto &entry) { return entry.first.second; });
    }
    auto &affected = scene.Collections;
    if (!structure && !facts && affected.empty() && physics.Colliders.empty()) return;
    if (!structure && (facts || !affected.empty())) {
        std::multimap<Entity, Entity> users;
        ForDefinitions(r, [&](CollectionKey key, const Collection &data) {
            if (facts && data.Expression.contains('{')) affected.emplace(key.Owner);
            data.ForEachReference([&](const auto &ref, bool) {
                if (ref.Set.Owner != Null) users.emplace(ref.Set.Owner, key.Owner);
            });
        });
        auto pending = affected | std::ranges::to<std::vector>();
        for (size_t i = 0; i < pending.size(); ++i)
            for (auto [it, end] = users.equal_range(pending[i]); it != end; ++it)
                if (!affected.contains(it->second)) {
                    affected.emplace(it->second);
                    pending.push_back(it->second);
                }
    }
    for (const auto [id, filter] : r.view<const CollisionFilter>().each())
        if (filter.Members && (structure || !physics.Colliders.empty() || affected.contains(id))) physics.CollisionFilterDef.emplace(id);
    if (!structure && affected.empty()) return;
    const auto lights = r.view<const LightLinks>(state::Stored);
    if (auto it = std::ranges::find_if(lights, [&](auto e) { return structure || affected.contains(e); }); it != lights.end()) render.LightLayout.emplace(*it);
    for (const auto [e, owner] : r.view<const ObjectMaterialVariants>().each())
        if (!owner.Site.empty() && (structure || std::ranges::any_of(owner.Site, [&](const auto &b) { return affected.contains(b.Set); })))
            render.ObjectMaterials.emplace(e);
}

std::map<CollectionKey, CollectionUsage> CollectionUserIndex(const state::Registry &r, CollectionKey only) {
    std::map<CollectionKey, CollectionUsage> users;
    const auto wanted = [&](CollectionKey key) { return key.Owner != Null && (only.Owner == Null || only == key); };
    const auto record = [&](const Collection &data, auto &&add) {
        data.ForEachReference([&](const auto &ref, bool expression) {
            if (!wanted(ref.Set)) return;
            auto &use = users[ref.Set];
            use.Expression |= expression;
            use.Routed |= !ref.Route.empty();
            add(use, expression);
        });
    };
    ForDefinitions(r, [&](CollectionKey source, const Collection &data) {
        record(data, [&](CollectionUsage &use, bool expression) {
            auto &ref = use.Live[source];
            (expression ? ref.Expression : ref.List) = true;
        });
    });
    for (const auto [id, owner] : r.view<const ObjectMaterialVariants>().each())
        for (const auto &binding : owner.Site)
            if (wanted({binding.Set})) users[{binding.Set}].Materials.insert(id);
    for (const auto [id, kept] : r.view<const usd::KeptPrims>().each())
        kept.ForEachBranch([&](const auto &, const auto &branch) {
            for (const auto &[path, data] : branch.Collections)
                record(data, [&](CollectionUsage &use, bool) { use.Inactive[id].insert(path); });
        });
    return users;
}

CollectionUsage CollectionUsers(const state::Registry &r, CollectionKey key) {
    return std::move(CollectionUserIndex(r, key)[key]);
}

bool CircularCollection(const state::Registry &r, CollectionKey key, const Collection &replacement) {
    const auto circular = [&](bool pattern) {
        if (replacement.Inputs(pattern).empty()) return false;
        Resolver check{r, &replacement};
        check.Walk(key, Null, pattern, true);
        return !check.Result.Error.empty();
    };
    return circular(false) || circular(true);
}

std::string CollectionExpression(const state::Registry &r, CollectionKey key, const Collection &data) {
    std::vector<std::string> refs;
    for (const auto &target : data.References) refs.push_back(target.Set.Owner == Null ? target.Path : CollectionPath(r, target.Set));
    return usd::PrintPattern(data.Expression, refs, OwnerPath(r, key));
}

std::string SetCollectionPattern(const state::Registry &r, CollectionKey key, std::string_view text, Collection &result) {
    usd::CollectionFields fields;
    if (auto error = usd::ParsePattern(text, OwnerPath(r, key), fields); !error.empty()) return error;
    result.Expression = std::move(fields.Expression);
    result.Mode = CollectionMode::Expression;
    result.References.clear();
    if (!fields.References.empty()) {
        std::map<std::string, CollectionKey> names;
        const auto add = [&](CollectionKey source) {
            const auto [it, fresh] = names.try_emplace(CollectionPath(r, source), source);
            if (!fresh && it->second != source) it->second = {};
        };
        ForDefinitions(r, [&](CollectionKey source, const Collection &) { add(source); });
        // A light with no authored links still provides both built-in collections.
        for (auto e : r.view<const SceneLight>(state::Documents, state::Exclude<LightLinks>))
            for (auto role : {CollectionRole::Receivers, CollectionRole::Casters}) add({e, role});
        for (const auto &path : fields.References) {
            const auto it = names.find(path);
            if (it == names.end()) return "No collection at " + path;
            if (it->second.Owner == Null) return "Ambiguous collection at " + path;
            result.References.push_back({.Set = it->second});
        }
    }
    return usd::ValidatePattern(result.Expression);
}

static void RemoveReferences(Collection &data, auto stale) {
    std::erase_if(data.Includes, stale);
    std::erase_if(data.Excludes, stale);
    std::vector<size_t> slots;
    for (size_t i = 0; i < data.References.size(); ++i)
        if (stale(data.References[i])) slots.push_back(i);
    if (slots.empty()) return;
    auto old = std::exchange(data.References, {});
    for (auto i : usd::RemovePatternReferences(data.Expression, slots)) data.References.push_back(std::move(old.at(i)));
}

void RedirectCollection(Collection &data, CollectionRole role, CollectionKey key, CollectionKey replacement) {
    const auto match = [&](const CollectionTarget &t) { return t.Set == key; };
    if (replacement.Owner != Null) return data.ForEachReference([&](auto &ref, bool) {
        if (match(ref)) ref.Set = replacement;
    });
    const auto *ref = SharedCollectionInput(data, role, data.Mode == CollectionMode::Expression);
    const bool sole = ref && match(*ref);
    RemoveReferences(data, match);
    if (sole && role != CollectionRole::Named && data.Includes.empty() && data.Excludes.empty() && data.Expression.empty()) data = {};
}

void RemoveCollectionTargets(state::Registry &r, std::span<const Entity> removed, std::span<const Entity> replacing) {
    state::IndexSet deleted;
    for (auto e : removed) deleted.emplace(e);
    for (auto e : replacing) deleted.erase(e);
    if (deleted.empty()) return;
    const auto dead = [&](Entity e) { return deleted.contains_index(state::Index(e)); };
    const auto stale = [&](const CollectionTarget &t) { return dead(t.Set.Owner) || std::ranges::any_of(t.Route, dead); };
    const auto affected = [&](const Collection &data) {
        return std::ranges::any_of(data.Includes, stale) || std::ranges::any_of(data.Excludes, stale) || std::ranges::any_of(data.References, stale);
    };
    for (const auto [e, kept] : r.view<const usd::KeptPrims>().each()) {
        if (dead(e)) continue;
        bool dirty = false;
        kept.ForEachBranch([&](const auto &, const auto &branch) { dirty |= std::ranges::any_of(branch.Collections | std::views::values, affected); });
        if (dirty) r.patch<usd::KeptPrims>(e, [&](auto &saved) {
            saved.ForEachBranch([&](const auto &, auto &branch) {
                for (auto &data : branch.Collections | std::views::values) RemoveReferences(data, stale);
            });
        });
    }
    for (const auto [e, set] : r.view<const SceneCollection>().each()) {
        const bool detach = dead(set.Owner);
        if (!detach && !affected(set.Rules)) continue;
        r.patch<SceneCollection>(e, [&](auto &next) {
            if (detach) {
                next.Site = usd::PrimPathOf(r, next.Owner) + next.Site;
                next.Owner = Null;
            }
            RemoveReferences(next.Rules, stale);
        });
    }
    for (const auto [e, pass] : r.view<const PassCollections>().each())
        if (std::ranges::any_of(pass.Rules, affected)) r.patch<PassCollections>(e, [&](auto &value) { for (auto &data : value.Rules) RemoveReferences(data, stale); });
    for (const auto [e, filter] : r.view<const CollisionFilter>().each()) {
        if (filter.Members && affected(*filter.Members)) r.patch<CollisionFilter>(e, [&](auto &value) { RemoveReferences(*value.Members, stale); });
    }
    for (const auto [e, links] : r.view<const LightLinks>(state::Stored).each())
        if (!dead(e) && (affected(links.Light) || affected(links.Shadow)))
            r.patch<LightLinks>(e, [&](auto &value) { RemoveReferences(value.Light, stale); RemoveReferences(value.Shadow, stale); });
}
