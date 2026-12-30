#pragma once

#include "scene/Collections.h"
#include "scene/Entity.h"
#include "scene/SceneChanges.h"
#include "selection/SelectionState.h"
#include "state/Registry.h"

struct CollectionBrowser {
    using Entity = state::Entity;
    static constexpr auto Null = state::Null;
    static CollectionBrowser &For(const state::Registry &r) {
        auto &browser = r.Resources.get<SceneChanges>().Browser;
        if (!browser) browser = std::make_shared<CollectionBrowser>();
        const auto scene = FrameScene(r);
        if (browser->Scene != scene) *browser = {.Scene = scene, .LastFocus = r.get<const CollectionView>(scene).Focus};
        return *browser;
    }
    struct Entry {
        std::string Label, Path;
        Entity Id;
        std::vector<Entity> Direct;
        std::vector<Entry *> Children;
        Entry *Source{}; // Single-link aliases share their terminal list.
        Entry *Parent{}; // Deduplicate links during indexing, then keep the first route from a visible root.
        bool Listed{}, Simple{}, Expression{}, Nested{}, Visiting{};
        bool Leaf() const { return Simple && Children.empty(); }
        bool Includes(Entity e) const { return std::ranges::binary_search(Direct, e); }
    };
    struct Span {
        Entity Id, Parent;
        uint64_t Path;
        int Row, Depth;
        std::span<const OutlinerRows::Row> Objects;
        bool Cycle{};
    };
    Entity Scene{Null}, LastFocus{Null}, ScrollToObject{Null};
    uint64_t Revision{UINT64_MAX}, TreeRevision{};
    std::vector<uint32_t> SceneOrder;
    state::IndexSet Grouped;
    std::map<Entity, std::vector<OutlinerRows::Row>> Branches;
    std::optional<bool> IncludeOtherScenes;
    std::map<Entity, Entry> Entries; // Owns all entry pointers until the next Index().
    std::vector<Entry *> Order, Roots;
    std::map<CollectionKey, CollectionUsage> Users;
    Entity Inspect{Null};
    std::vector<std::string> Paths;
    std::map<CollectionKey, CollectionQuery> Properties;
    std::vector<Span> Rows;
    int Count{};
    static uint64_t Branch(uint64_t parent, Entity id) {
        return (parent ^ uint64_t(state::Integral(id))) * 1099511628211ull;
    }
    void ForEachBranchTo(Entity target, auto visit) const {
        const auto at = Entries.find(target);
        if (at == Entries.end()) return;
        std::vector<Entity> path;
        for (auto *entry = &at->second; entry; entry = entry->Parent) path.push_back(entry->Id);
        uint64_t prefix = 0;
        for (auto id : path | std::views::reverse) visit(prefix = Branch(prefix, id));
    }
    const Span &SpanAt(int row) const { return *std::prev(std::ranges::upper_bound(Rows, row, {}, &Span::Row)); }
    Entity StatsFor{Null};
    uint64_t DisplayRevision{}, SelectionRevision{};
    size_t Owners{}, Visible{}, Selected{};
    bool Rebuild{true}, Rules{};
    std::optional<int> FocusRow; // A linked collection can appear under multiple parents.
    bool Reveal{};
    CollectionKey Pending;
    std::optional<std::vector<Entity>> Selection;
    const std::vector<Entity> &SelectedObjects(const state::Registry &r) {
        if (!Selection) Selection = SelectedIn(r);
        return *Selection;
    }
    Entity SummaryObject{Null};
    bool SummarySelected{};
    struct Membership {
        Entity Id;
        std::string Detail;
        bool Removable{};
    };
    std::vector<Membership> Summary;
    float DetailWidth{};
};
