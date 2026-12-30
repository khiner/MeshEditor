#pragma once

#include "scene/CollectionData.h"
#include "scene/SceneSchema.h"
#include "state/Entity.h"

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <span>

namespace state {
struct IndexSet;
}

enum class CollectionRole : uint8_t { Named,
                                      Receivers,
                                      Casters,
                                      Colliders,
                                      RenderVisibility,
                                      CameraVisibility,
                                      Prune,
                                      Matte };
inline constexpr std::string_view PassRoleNames[]{"renderVisibility", "cameraVisibility", "prune", "matte"};
inline constexpr CollectionRole PassRoles[]{CollectionRole::RenderVisibility, CollectionRole::CameraVisibility, CollectionRole::Prune, CollectionRole::Matte};
constexpr bool IsPassRole(CollectionRole role) { return role >= CollectionRole::RenderVisibility; }
constexpr size_t PassIndex(CollectionRole role) { return size_t(role) - size_t(CollectionRole::RenderVisibility); }
constexpr CollectionRole PassRole(std::string_view name) {
    for (auto role : PassRoles)
        if (name == PassRoleNames[PassIndex(role)]) return role;
    return CollectionRole::Named;
}
struct CollectionKey {
    state::Entity Owner{state::Null};
    CollectionRole Role{};
    auto operator<=>(const CollectionKey &) const = default;
};
struct CollectionTarget {
    // A document object followed by source objects across instance boundaries.
    std::vector<state::Entity> Route;
    CollectionKey Set;
    std::string Path; // Unrepresented absolute site or suffix of a represented site.
    bool operator==(const CollectionTarget &) const = default;
};
using Collection = CollectionData<CollectionTarget>;
struct PassCollections {
    std::array<Collection, 4> Rules;
    bool operator==(const PassCollections &) const = default;
};

// An automatic list with a stored expression can change mode on its first or last edit.
inline bool ExactList(const Collection &c) {
    return c.Expand == Expansion::Exact && c.Excludes.empty() && c.Mode != CollectionMode::Expression &&
        (c.Mode == CollectionMode::Relationship || c.Expression.empty()) &&
        std::ranges::all_of(c.Includes, [](const auto &t) {
               return t.Path.empty() && (t.Set.Owner == state::Null ? !t.Route.empty() : t.Route.empty() && t.Set.Role == CollectionRole::Named);
           });
}

// Like selection, viewport visibility participates in history but never changes authored visibility.
struct ViewportFilters {
    state::Entity Solo{state::Null};
    std::set<state::Entity> Muted, HiddenObjects;
    bool operator==(const ViewportFilters &) const = default;
};

// Keep browser navigation independent of undo and redo.
struct CollectionView {
    state::Entity Focus{state::Null};
    std::set<uint64_t> Open;
    bool ShowCollections{true}, ShowObjects{true}, All{};
    float Rows{12};
    bool operator==(const CollectionView &) const = default;
};

struct SceneCollection {
    state::Entity Owner{state::Null};
    std::string Site, Name; // Name is the USD instance identifier.
    std::string DisplayName;
    const std::string &Label() const { return DisplayName.empty() ? Name : DisplayName; }
    Collection Rules;
    std::string SourceName; // Original instance name when a source collection has been renamed.
    bool Dormant{}; // Identity retained for references across variant changes.
    bool operator==(const SceneCollection &) const = default;
};
struct LightLinks {
    Collection Light, Shadow;
    auto &Rules(this auto &self, CollectionRole role) { return role == CollectionRole::Casters ? self.Shadow : self.Light; }
    bool operator==(const LightLinks &) const = default;
};

inline CollectionRole LightLinkRole(std::string_view name) {
    if (name == "lightLink") return CollectionRole::Receivers;
    if (name == "shadowLink") return CollectionRole::Casters;
    return CollectionRole::Named;
}
void StoreCollection(state::Registry &, CollectionKey, Collection);
const Collection *DefinitionOf(const state::Registry &, CollectionKey);
std::string CollectionLabel(const state::Registry &, CollectionKey);
std::string CollectionPath(const state::Registry &, CollectionKey, bool source = false);
std::string CollectionExpression(const state::Registry &, CollectionKey, const Collection &);
bool CollectionDefaultsToAll(CollectionRole);
const CollectionTarget *SharedCollectionInput(const Collection &, CollectionRole, bool expression);
void UpdateCollectionUsers(state::Registry &);
struct CollectionUsage {
    struct Reference {
        bool List{}, Expression{};
    };
    std::map<CollectionKey, Reference> Live;
    std::set<state::Entity> Materials;
    std::map<state::Entity, std::set<std::string>> Inactive;
    bool Expression{}, Routed{};
    size_t Count() const { return Live.size() + Materials.size() + Inactive.size(); }
};
std::map<CollectionKey, CollectionUsage> CollectionUserIndex(const state::Registry &, CollectionKey only = {});
CollectionUsage CollectionUsers(const state::Registry &, CollectionKey);
std::string SetCollectionPattern(const state::Registry &, CollectionKey, std::string_view, Collection &);
bool CircularCollection(const state::Registry &, CollectionKey, const Collection &);
bool UsesCollectionExpression(const state::Registry &, CollectionKey);
void RedirectCollection(Collection &, CollectionRole, CollectionKey from, CollectionKey to);
void RemoveCollectionTargets(state::Registry &, std::span<const state::Entity> removed, std::span<const state::Entity> replacing);

// Exact matches never interrupt inherited subtree expansion.
struct CollectionQuery {
    enum Rule : uint8_t { Exclude,
                          Exact,
                          Subtree,
                          Properties };
    Rule Root{};
    std::string Error;
    std::map<state::Entity, Rule> Rules;
    std::map<state::Entity, std::map<std::string, Rule, std::less<>>> Paths;
    struct Match {
        bool Included;
        state::Entity Origin;
    };
    Match Lookup(const state::Registry &, state::Entity, std::string_view relative = {}) const;
    bool Contains(const state::Registry &r, state::Entity e, std::string_view relative = {}) const { return Lookup(r, e, relative).Included; }
    std::vector<state::Entity> Members(const state::Registry &, state::Entity scene) const;
};
// Light and collision queries need only objects. Materials also match subsets.
// The inspector can request property paths on one object without enumerating the stage's properties.
struct CollectionSubjects {
    enum Domain : uint8_t { All,
                            Drawn,
                            Materials,
                            Colliders } Scope{};
    state::Entity Inspect{state::Null};
    std::span<const std::string> Paths{};
};
std::vector<std::string> CollectionPaths(const state::Registry &, state::Entity);
CollectionQuery ResolveCollection(const state::Registry &, CollectionKey, state::Entity occurrence = state::Null, CollectionSubjects = {}, const Collection *draft = nullptr);
// Only plain lists can be enumerated directly, without evaluating ordered include and exclude rules.
struct CollectionListRequest {
    state::Entity IndependentOf{state::Null}, LinkTo{state::Null};
    const CollectionTarget *Omit{};
    state::Entity Scene{state::Null};
    state::IndexSet *Members{};
};
std::string CheckCollectionList(const state::Registry &, state::Entity, CollectionListRequest);
state::Entity CollectionObject(const state::Registry &, const CollectionTarget &);
