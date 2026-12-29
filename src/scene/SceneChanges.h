#pragma once
#include "scene/Collections.h"
#include "state/DirtySet.h"
#include <memory>

namespace usd {
struct PatternIndex;
}

struct SceneChanges {
    state::DirtySet WorldTransform; // A world transform or a bone's display scale changed.
    state::DirtySet Parent;
    state::DirtySet LocalVisibility;
    state::DirtySet Hierarchy;
    state::DirtySet Membership;
    state::DirtySet Names;
    state::DirtySet Collections, CollectionSites, CollectionFacts;
    state::DirtySet Filters;
    uint64_t Revision{}, DisplayRevision{}, SelectionRevision{};
    struct Result {
        std::optional<CollectionQuery> Query;
        std::optional<std::vector<state::Entity>> Members;
        std::optional<std::vector<std::pair<uint32_t, uint32_t>>> Pages;
    };
    std::map<std::pair<state::Entity, CollectionKey>, Result> Results;
    void InvalidateResults() {
        Results.clear();
        ++Revision;
    }
    bool IgnoreFilters{}; // Offline output never applies workspace filters.
    std::shared_ptr<struct CollectionBrowser> Browser;
    struct PatternInputs {
        std::shared_ptr<const usd::PatternIndex> Index;
        std::vector<std::pair<state::Entity, std::string>> Objects;
        state::Entity Inspect{state::Null};
        std::vector<std::string> Paths;
    };
    std::optional<std::map<state::Entity, std::string>> CollectionNames;
    std::map<std::pair<CollectionSubjects::Domain, bool>, PatternInputs> Patterns;
    void ClearCollectionSites() {
        Patterns.clear();
        InvalidateResults();
    }
    state::DirtySet Destroyed; // Retain destroyed objects and bones until selection aggregates update
    state::DirtySet ScaleLocked, TransformDirty;
    state::DirtySet TransformDirtyLater; // TransformDirty marks since initial world composition
    state::DirtySet PoseInputs; // Transform, unkeyed pose or source changes since pre-cook pose evaluation
};

inline void Reset(SceneChanges &changes, state::Registry &) {
    changes.ClearCollectionSites();
    changes.CollectionNames.reset();
    changes.Browser.reset();
    changes.IgnoreFilters = false;
}

const CollectionQuery &CachedQuery(const state::Registry &, CollectionKey);
const std::vector<state::Entity> &CollectionMembers(const state::Registry &, state::Entity scene, CollectionKey);
bool AppendCollectionMask(const state::Registry &, state::Entity scene, state::Entity id, state::IndexSet &);
