#pragma once

#include "state/DirtySet.h"
#include "state/Resources.h"
#include "state/View.h"

#include <algorithm>

namespace state {
struct Allocation;

// Dispatches the event of the entity's value, which it shows where `shown` holds, and repeats it to the entities that show its value.
void Notify(Registry &, TypeId, Event, Entity, bool shown = false);
void BeforeWrite(Registry &, TypeId, Entity);
// The entity's base where it shows the type's value, or null.
Entity ShownBase(const Registry &, TypeId, Entity);
// Marks each entity whose base is the entity and that stores no value of the type as showing it.
void ShowAtPlaces(Registry &, TypeId, Entity base);
// Notifies the destroy of the value the entity shows, then stops it showing the value, before the entity stores its own.
void Unshow(Registry &, TypeId, Entity);
// Ends a restore, which setting `Restoring` begins and whose pools remove each value before writing any.
// A destroy notifies at once, and each other event waits for this, which notifies each change: the created and updated stored values.
void FinishRestore(Registry &, std::span<const Change>);

// Calls `fn(page, mask)` for each index page of the Derived slots `[first, first + count)`.
void ForEachRunPage(uint32_t first, uint32_t count, auto &&fn) {
    for (auto slot = first; slot < first + count;) {
        const auto at = slot % IndexPage, n = std::min(IndexPage - at, first + count - slot);
        fn(DerivedIndex(slot) / IndexPage, PageBits(at, n));
        slot += n;
    }
}

// Whether an entity of the Derived slots `[first, first + count)` stores a value of the table.
inline bool RunStores(const Table &t, uint32_t first, uint32_t count) {
    bool stores = false;
    ForEachRunPage(first, count, [&](uint32_t page, uint32_t mask) { stores |= (t.mask(page) & mask) != 0u; });
    return stores;
}

// A run of Derived entities that repeats a list of bases `Count` times.
// The entities of each base are one run of `Count`: the entity at offset `node * Count + placement` shows the values of `Bases[node]`, and has no base where that one is null.
struct Block {
    uint32_t First, Count; // The run's first Derived slot, and how many times it repeats the bases
    std::vector<Entity> Bases;
    Entity Owner; // The entity whose publication made the block
    uint32_t Size() const { return Count * uint32_t(Bases.size()); }
    uint32_t Offset(uint32_t node, uint32_t placement) const { return node * Count + placement; }
};
// A place of a base in the blocks: the block's first slot and the node whose entities show the base.
struct Place {
    uint32_t First, Node;
    auto operator<=>(const Place &) const = default;
};
// The values a handler observes: the values entities store, or also the values they show.
enum class Observes : uint8_t { Stored,
                                Shown };

struct Registry {
    Registry();
    ~Registry();
    Registry(const Registry &) = delete;
    Registry &operator=(const Registry &) = delete;
    Resources Resources;
    std::array<Table, SchemaSize> Tables;
    std::vector<TypeId> Active; // Tables bound to a component type, in first-touch order.
    std::vector<TypeId> ShownTypes; // The active tables of shown types, in first-touch order.
    std::array<std::array<std::vector<DirtySet *>, 3>, SchemaSize> Dirty;
    std::vector<DirtySet *> Bound; // Every set bound to the registry, in bind order.
    struct Handler {
        void (*Fn)(Registry &, Entity);
        Observes Values;
    };
    std::array<std::array<std::vector<Handler>, 3>, SchemaSize> Handlers;
    // The allocation authority: the document's versioned generation table and ordered free list, and the unversioned Derived slots.
    std::unique_ptr<Allocation> AllocationStorage;
    Allocation &AllocationState() { return *AllocationStorage; } // NOLINT(readability-make-member-function-const)
    const Allocation &AllocationState() const { return *AllocationStorage; }
    Table Living; // The live document entities

    // The blocks, sorted by first slot, and the sorted places of each live base in them, at the base's entry in Places.
    std::vector<Block> Blocks;
    Table Places;
    void (*Capture)(Registry &, TypeId, std::span<const PageMask>){};
    void *HistoryOwner{};
    bool Restoring{}, DocumentReadOnly{}, RestoringEvents{};
    // The pages of the entities whose components each running destroy removes, outermost first.
    std::vector<std::span<const PageMask>> DyingPages{};
    // An action's Apply is running.
    bool Applying{};
    uint64_t Epoch{1};
    // Creates a document entity.
    Entity create();
    void destroy(Entity);
    void destroy(std::span<const Entity>);
    // Creates a block of the bases repeated `count` times, which `owner` holds, and returns its first slot.
    // Its entities take consecutive Derived slots, whose generations wrap where a document slot's retire.
    // Each entity shows each value of its base, and the dirty sets take each shown value's creation by page.
    uint32_t CreateBlock(Entity owner, std::vector<Entity> bases, uint32_t count);
    // Destroys the block that starts at the slot, with its entities, removing their values and notifying the dirty sets by page.
    // A handler runs for each entity whose own value it observes, or whose shown value where it observes shown values.
    void DestroyBlock(uint32_t first);
    // The block that starts at the slot.
    const Block &BlockAt(uint32_t first) const { return *std::ranges::lower_bound(Blocks, first, {}, &Block::First); }
    // The block holding the entity, or null for an entity in none.
    const Block *BlockOf(Entity e) const {
        if (!IsDerived(e) || Blocks.empty()) return nullptr;
        const auto slot = EntitySlot(e);
        const auto after = std::ranges::upper_bound(Blocks, slot, {}, &Block::First);
        if (after == Blocks.begin()) return nullptr;
        const auto &block = *std::prev(after);
        return slot < block.First + block.Size() ? &block : nullptr;
    }
    // The live entity of the block at the node and placement.
    Entity BlockEntity(const Block &block, uint32_t node, uint32_t placement) const { return EntityAt(DerivedIndex(block.First + block.Offset(node, placement))); }
    // Gives each Derived slot of `[first, first + count)` its own value `value(offset)`, inserting by page, and notifies the creations by page.
    template<typename C> void EmplaceRun(uint32_t first, uint32_t count, auto &&value) {
        auto &t = storage<C>();
        ForEachRunPage(first, count, [&](uint32_t page, uint32_t mask) {
            auto *values = reinterpret_cast<C *>(t.insert(page, mask, [&](uint32_t index) { return EntityAt(index); }));
            for (auto bits = mask; bits; bits &= bits - 1u) {
                const auto i = uint32_t(std::countr_zero(bits));
                std::construct_at(values + i, value(KindSlot(page * Table::PageCount + i) - first));
            }
        });
        NotifyRun(Type<C>(), Event::Create, first, count, false);
    }
    // Dispatches the event of the values of the Derived slots `[first, first + count)` by page, which the entities show where `shown` holds.
    void NotifyRun(TypeId, Event, uint32_t first, uint32_t count, bool shown);
    // Removes each value the document entities store.
    // An entity a restore removed, whose generation the restore already advanced, also leaves its places as a base.
    void RemoveComponents(std::span<const Entity>);
    bool valid(Entity e) const;
    // One past the highest index of either kind's slots.
    uint32_t EntityCapacity() const;
    // One past the highest index of the document slots.
    uint32_t DocumentCapacity() const;
    // The live entity at the index, or null.
    Entity EntityAt(uint32_t index) const;
    // Returns the registry to its empty state: every component, entity, change set, and scene-state resource.
    // Components drop without destroy handlers, since each resource resets whole.
    // Entity allocation restarts from zero so a replay reproduces the same identities.
    void Reset();
    // The non-const form binds the table to its component type, recording the table as active on first use.
    template<typename C> Table &storage() {
        if constexpr (std::same_as<std::remove_const_t<C>, Entity>) return Living;
        else {
            auto &t = Tables[Type<C>()];
            if (!t.Size) {
                t.template Bind<std::remove_const_t<C>>();
                Active.push_back(Type<C>());
                if constexpr (Shown<std::remove_const_t<C>>) ShownTypes.push_back(Type<C>());
            }
            return t;
        }
    }
    template<typename C> const Table &storage() const {
        if constexpr (std::same_as<std::remove_const_t<C>, Entity>) return Living;
        else return Tables[Type<C>()];
    }
    // Whether the entity holds a value of its own.
    template<typename C> bool stores(Entity e) const { return Tables[Type<C>()].contains(e); }
    // The entity's own value, or else the value it shows, or null.
    template<typename C> const C *try_get(Entity e) const {
        const auto &t = Tables[Type<C>()];
        const auto *p = t.template at<const C>(e);
        if constexpr (Shown<std::remove_const_t<C>>) {
            if (!p && !t.Showing.empty()) {
                const auto base = ShownBase(*this, Type<C>(), e);
                return base != Null ? try_get<C>(base) : nullptr;
            }
        }
        return p;
    }
    // A write to a shown value fails, since the entity has no value of its own.
    // A base value never changes in place: a new one replaces it through `store`.
    template<typename C> C &edit(Entity e) {
        BeforeWrite(*this, Type<C>(), e);
        auto *p = Tables[Type<C>()].template at<C>(e);
        assert(p);
        return *p;
    }
    template<typename C> C *try_edit(Entity e) { return stores<C>(e) ? &edit<C>(e) : nullptr; }
    template<typename C> const C &get(Entity e) const {
        auto *p = try_get<C>(e);
        assert(p);
        return *p;
    }
    template<typename... C> bool all_of(Entity e) const { return (... && (try_get<C>(e) != nullptr)); }
    template<typename... C> bool any_of(Entity e) const { return (... || (try_get<C>(e) != nullptr)); }
    template<typename C, typename... A> C &emplace(Entity e, A &&...a) {
        auto &t = storage<C>();
        BeforeWrite(*this, Type<C>(), e);
        auto *slot = t.insert(e);
        C *value;
        if constexpr (std::is_aggregate_v<C> && !std::is_constructible_v<C, A...>) value = ::new (slot) C{std::forward<A>(a)...};
        else value = std::construct_at(static_cast<C *>(slot), std::forward<A>(a)...);
        if constexpr (Shown<C>) {
            if (!Places.empty()) ShowAtPlaces(*this, Type<C>(), e);
        }
        Notify(*this, Type<C>(), Event::Create, e);
        return *value;
    }
    // Gives the entity its own value, in place of one it stores or shows.
    template<typename C, typename... A> C &store(Entity e, A &&...a) {
        if (stores<C>(e)) return replace<C>(e, std::forward<A>(a)...);
        if (!Shown<C> || ShownBase(*this, Type<C>(), e) == Null) return emplace<C>(e, std::forward<A>(a)...);
        C value{std::forward<A>(a)...};
        Unshow(*this, Type<C>(), e);
        return emplace<C>(e, std::move(value));
    }
    template<typename C, typename... A> C &replace(Entity e, A &&...a) {
        return patch<C>(e, [&](C &value) { value = C{std::forward<A>(a)...}; });
    }
    // Stores the value when it differs from the entity's own and returns whether it did.
    template<typename C> bool replace_if_changed(Entity e, const C &value) {
        if (stores<C>(e) && get<C>(e) == value) return false;
        emplace_or_replace<C>(e, value);
        return true;
    }
    // A write to a shown value fails at `emplace`.
    template<typename C, typename... A> C &emplace_or_replace(Entity e, A &&...a) {
        return stores<C>(e) ? replace<C>(e, std::forward<A>(a)...) : emplace<C>(e, std::forward<A>(a)...);
    }
    template<typename C, typename... A> C &get_or_emplace(Entity e, A &&...a) {
        return stores<C>(e) ? edit<C>(e) : emplace<C>(e, std::forward<A>(a)...);
    }
    template<typename C, typename... F> C &patch(Entity e, F &&...fn) {
        auto &value = edit<C>(e);
        (fn(value), ...);
        Notify(*this, Type<C>(), Event::Update, e);
        return value;
    }
    // Removes the entity's own value, after which it shows its base's value where the base has one.
    // A value a running destroy removes stays until the destroy erases it.
    bool remove(TypeId, Entity);
    template<typename... C> size_t remove(Entity e) { return (size_t{0} + ... + remove(Type<C>(), e)); }
    // Captures the type's occupied pages once and notifies each removed value, and each value shown through one, before its page is unlinked.
    void clear(TypeId);
    template<typename... C> void clear() { (clear(Type<C>()), ...); }
    // Stores on the entity, which has no base, a copy of each shown value the source stores and it does not.
    void StoreShownValues(Entity to, Entity from);
    // The live entity's base, which its block gives, or null.
    Entity BaseOf(Entity e) const {
        const auto *block = BlockOf(e);
        if (!block || !valid(e)) return Null;
        return block->Bases[(EntitySlot(e) - block->First) / block->Count];
    }
    // Calls `fn(page, mask)` for each index page of the entities whose base is the entity, by block.
    void ForEachShowing(Entity base, auto &&fn) const {
        const auto *held = Places.at<const std::vector<Place>>(base);
        if (!held) return;
        const auto places = *held;
        for (const auto [first, node] : places) {
            const auto &block = BlockAt(first);
            ForEachRunPage(first + block.Offset(node, 0), block.Count, fn);
        }
    }
    // Clears every managed set.
    void ClearChanges() {
        for (auto *set : Bound) {
            if (set->Clears == Clearing::Managed) set->clear();
        }
    }
    template<typename C, auto Fn> void connect(Event event, Observes values) {
        Handlers[Type<C>()][size_t(event)].push_back({[](Registry &r, Entity e) { std::invoke(Fn, r, e); }, values});
    }
    template<typename C, auto Fn> void on_construct(Observes values = Observes::Stored) { connect<C, Fn>(Event::Create, values); }
    template<typename C, auto Fn> void on_update(Observes values = Observes::Stored) { connect<C, Fn>(Event::Update, values); }
    template<typename C, auto Fn> void on_destroy(Observes values = Observes::Stored) { connect<C, Fn>(Event::Destroy, values); }
    template<typename... C, typename... X> auto view(ExcludeList<X...> = {}) {
        return View<Registry, ExcludeList<X...>, Listing::Shown, C...>{*this};
    }
    template<typename... C, typename... X> auto view(ExcludeList<X...> = {}) const {
        return View<const Registry, ExcludeList<X...>, Listing::Shown, const C...>{*this};
    }
    // The entities that store each listed component, leaving out the ones that show it, or only the document entities.
    template<typename... C, Listing L, typename... X> auto view(ListingTag<L>, ExcludeList<X...> = {}) { return View<Registry, ExcludeList<X...>, L, C...>{*this}; }
    template<typename... C, Listing L, typename... X> auto view(ListingTag<L>, ExcludeList<X...> = {}) const { return View<const Registry, ExcludeList<X...>, L, const C...>{*this}; }
};
// Calls `fn(block, page, mask)` for each block and each Derived index page where the set marks entities of the block, with the marks of those entities.
void ForEachMarkedBlock(const Registry &r, const IndexSet &set, auto &&fn) {
    auto block = r.Blocks.begin();
    set.ForEachPage(~DocumentPages, [&](uint32_t page, uint32_t mask) {
        const auto first = KindSlot(page * IndexPage);
        for (; block != r.Blocks.end() && block->First + block->Size() <= first; ++block) {}
        for (auto at = block; at != r.Blocks.end() && at->First < first + IndexPage; ++at) {
            const auto from = std::max(at->First, first), to = std::min(at->First + at->Size(), first + IndexPage);
            if (const auto held = mask & PageBits(from - first, to - from)) fn(*at, page, held);
        }
    });
}
} // namespace state
