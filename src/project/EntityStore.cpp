#include "project/EntityStore.h"
#include "project/ComponentPool.h"
#include "project/store/History.h"
#include "state/Allocation.h"
#include "state/Registry.h"

namespace project {
EntityStore::EntityStore(state::Registry &r, store::History &history, const snapshot::SnapshotEntries &components) : R(r), Workspace(r, components), Table(r.AllocationState().Generations) {
    R.HistoryOwner = this;
    R.Capture = [](state::Registry &r, state::TypeId type, std::span<const state::PageMask> pages) {
        static_cast<EntityStore *>(r.HistoryOwner)->Capture(type, pages);
    };
    history.Workspace = &Workspace;
    Table.P.Trie.CollectChanged = true;
    history.Track(Table.P, "entity.table", 0);
    history.Track(r.AllocationState().Free.P, "entity.free", 0);
    // Track pools in name order so the persisted track layout is independent of schema slot numbers.
    for (const auto type : snapshot::TypesOf(snapshot::Role::Persistent)) {
        auto pool = std::make_unique<ComponentPool>(*this, type, components[type]);
        history.Track(*pool, "component." + std::string(components[type].Name), 1);
        Pools[type] = std::move(pool);
    }
}

EntityStore::~EntityStore() {
    R.Capture = nullptr;
    R.HistoryOwner = nullptr;
}

void EntityStore::Capture(state::TypeId type, std::span<const state::PageMask> pages) {
    // The document holds the values of document entities only.
    std::vector<state::PageMask> documents;
    if (std::ranges::any_of(pages, [](const state::PageMask &page) { return state::IsDerivedIndex(page.Page * state::Table::PageCount); })) {
        documents.assign_range(pages | std::views::filter([](const state::PageMask &page) { return !state::IsDerivedIndex(page.Page * state::Table::PageCount); }));
        if (documents.empty()) return;
        pages = documents;
    }
    Workspace.Capture(type, pages);
    if (!R.Restoring)
        if (const auto &pool = Pools[type]) {
            if (R.DocumentReadOnly) throw std::logic_error("Persistent component mutation during history restoration: " + std::string(pool->Encoding.Name));
            pool->Capture(pages);
        }
}

void EntityStore::BeginRestore() {
    ++R.Epoch;
    PreviousLength = Table.size();
    R.Restoring = true;
    Changes.clear();
    Table.P.Trie.ChangedSlots.clear();
}

std::vector<state::Entity> EntityStore::RemovedEntities() const {
    std::vector<state::Entity> removed;
    ForEachIdentityChange([&](uint32_t index) {
        const auto e = R.Living.entity_at(index);
        if (e != state::Null && e != R.EntityAt(index)) removed.push_back(e);
    });
    return removed;
}

void EntityStore::FinishRestore(std::span<const state::Entity> removed) {
    R.RemoveComponents(removed);
    // Only the changed generation pages can contain an entity whose liveness changed.
    ForEachIdentityChange([&](uint32_t index) {
        const auto before = R.Living.entity_at(index), after = R.EntityAt(index);
        if (before == after) return;
        if (before != state::Null) R.Living.erase(before);
        if (after != state::Null) R.Living.insert(after);
    });
    state::FinishRestore(R, Changes);
}
} // namespace project
