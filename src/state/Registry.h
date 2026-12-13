#pragma once

#include "state/DirtySet.h"
#include "state/Resources.h"
#include "state/View.h"

#include <algorithm>

namespace state {
struct Allocation;

// Forward value events to entities that inherit the value and set shown for inherited events.
void Notify(Registry &, TypeId, Event, Entity, bool shown = false);
void BeforeWrite(Registry &, TypeId, Entity);
// Return the base supplying this value or null.
Entity ShownBase(const Registry &, TypeId, Entity);
// Mark the base's value as visible on entities without their own copy.
void ShowAtPlaces(Registry &, TypeId, Entity base);
// Notify destruction of the inherited value before storing a local replacement.
void Unshow(Registry &, TypeId, Entity);
// Remove old values before any writes during restore.
// Dispatch destruction immediately and defer creation and update events until restore completes.
void FinishRestore(Registry &, std::span<const Change>);

// Call fn(page, mask) for each page in the Derived slot range [first, first + count).
void ForEachRunPage(uint32_t first, uint32_t count, auto &&fn) {
    for (auto slot = first; slot < first + count;) {
        const auto at = slot % IndexPage, n = std::min(IndexPage - at, first + count - slot);
        fn(DerivedIndex(slot) / IndexPage, PageBits(at, n));
        slot += n;
    }
}

inline bool RunStores(const Table &t, uint32_t first, uint32_t count) {
    bool stores = false;
    ForEachRunPage(first, count, [&](uint32_t page, uint32_t mask) { stores |= (t.mask(page) & mask) != 0u; });
    return stores;
}

// Each base has Count consecutive Derived entities.
// Offset node * Count + placement inherits from Bases[node] unless that base is null.
struct Block {
    uint32_t First, Count;
    std::vector<Entity> Bases;
    Entity Owner; // Object that published the block
    uint32_t Size() const { return Count * uint32_t(Bases.size()); }
    uint32_t Offset(uint32_t node, uint32_t placement) const { return node * Count + placement; }
};
// Locate a base by the block's first slot and node index.
struct Place {
    uint32_t First, Node;
    auto operator<=>(const Place &) const = default;
};
// Handlers can observe stored values alone or include inherited values.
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
    std::unique_ptr<Allocation> AllocationStorage;
    Allocation &AllocationState() { return *AllocationStorage; } // NOLINT(readability-make-member-function-const)
    const Allocation &AllocationState() const { return *AllocationStorage; }
    Table Living; // The live document entities

    // Sort blocks by first slot and index each live base's sorted block positions in Places.
    std::vector<Block> Blocks;
    Table Places;
    void (*Capture)(Registry &, TypeId, std::span<const PageMask>){};
    void *HistoryOwner{};
    bool Restoring{}, DocumentReadOnly{}, RestoringEvents{};
    // Pages pending destruction, outermost call first.
    std::vector<std::span<const PageMask>> DyingPages{};
    bool Applying{};
    uint64_t Epoch{1};
    // Allocate a document identity.
    Entity create();
    void destroy(Entity);
    void destroy(std::span<const Entity>);
    // Return the first contiguous Derived slot of the owner's block with count placements per base.
    // Derived generations wrap and dirty sets receive creation events by page for inherited values.
    uint32_t CreateBlock(Entity owner, std::vector<Entity> bases, uint32_t count);
    // Remove the block and its entities, notifying dirty sets by page and handlers per observed value, including inherited values when enabled.
    void DestroyBlock(uint32_t first);
    const Block &BlockAt(uint32_t first) const { return *std::ranges::lower_bound(Blocks, first, {}, &Block::First); }
    // Return null for entities outside blocks.
    const Block *BlockOf(Entity e) const {
        if (!IsDerived(e) || Blocks.empty()) return nullptr;
        const auto slot = EntitySlot(e);
        const auto after = std::ranges::upper_bound(Blocks, slot, {}, &Block::First);
        if (after == Blocks.begin()) return nullptr;
        const auto &block = *std::prev(after);
        return slot < block.First + block.Size() ? &block : nullptr;
    }
    Entity BlockEntity(const Block &block, uint32_t node, uint32_t placement) const { return EntityAt(DerivedIndex(block.First + block.Offset(node, placement))); }
    // Store value(offset) per Derived slot in [first, first + count) and report creation by page.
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
    // Report stored or inherited events by page over the Derived slot range [first, first + count).
    void NotifyRun(TypeId, Event, uint32_t first, uint32_t count, bool shown);
    // Remove document components and clear base positions for identities whose generations advanced during restore.
    void RemoveComponents(std::span<const Entity>);
    bool valid(Entity e) const;
    // One past the highest index of either kind's slots.
    uint32_t EntityCapacity() const;
    // One past the highest index of the document slots.
    uint32_t DocumentCapacity() const;
    // The live entity at the index, or null.
    Entity EntityAt(uint32_t index) const;
    // Clear entities, components and changes and reset scene resources without running component destroy handlers.
    // Restart allocation at zero for reproducible replay.
    void Reset();
    // First mutable access binds the table to its type and marks it active.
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
    template<typename C> bool stores(Entity e) const { return Tables[Type<C>()].contains(e); }
    // Return the stored value, inherited value or null in that order.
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
    // Only stored values permit direct writes.
    // Replace base values through store.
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
    // Store a local value in place of the current stored or inherited value.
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
    // Return true if the entity's own value changed.
    template<typename C> bool replace_if_changed(Entity e, const C &value) {
        if (stores<C>(e) && get<C>(e) == value) return false;
        emplace_or_replace<C>(e, value);
        return true;
    }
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
    // Removing a local value exposes the base value if available.
    // Leave values pending destruction in place until erasure.
    bool remove(TypeId, Entity);
    template<typename... C> size_t remove(Entity e) { return (size_t{0} + ... + remove(Type<C>(), e)); }
    // Capture occupied pages once and notify stored and inherited removals before unlinking each page.
    void clear(TypeId);
    template<typename... C> void clear() { (clear(Type<C>()), ...); }
    // Copy missing values of shown types stored by the source to a destination without a base.
    void StoreShownValues(Entity to, Entity from);
    // Return the live entity's block base or null.
    Entity BaseOf(Entity e) const {
        const auto *block = BlockOf(e);
        if (!block || !valid(e)) return Null;
        return block->Bases[(EntitySlot(e) - block->First) / block->Count];
    }
    // Call fn(page, mask) per block page for entities that use this base.
    void ForEachShowing(Entity base, auto &&fn) const {
        const auto *held = Places.at<const std::vector<Place>>(base);
        if (!held) return;
        const auto places = *held;
        for (const auto [first, node] : places) {
            const auto &block = BlockAt(first);
            ForEachRunPage(first + block.Offset(node, 0), block.Count, fn);
        }
    }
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
    // Include only entities storing all listed components, optionally restricted to document entities.
    template<typename... C, Listing L, typename... X> auto view(ListingTag<L>, ExcludeList<X...> = {}) { return View<Registry, ExcludeList<X...>, L, C...>{*this}; }
    template<typename... C, Listing L, typename... X> auto view(ListingTag<L>, ExcludeList<X...> = {}) const { return View<const Registry, ExcludeList<X...>, L, const C...>{*this}; }
};
// Call fn(block, page, mask) with marked Derived indices per block page.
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
