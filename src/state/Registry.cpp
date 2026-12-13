#include "state/Registry.h"
#include "Range.h"
#include "SortUnique.h"
#include "state/Allocation.h"

#include <algorithm>

namespace state {
namespace {
constexpr uint32_t Alive = 1u << 31;
constexpr uint8_t DerivedAlive = 0x80u;
std::byte *Bytes(Table::Page &page) { return reinterpret_cast<std::byte *>(&page); }

// The slot's generation, with Alive while an entity holds it.
// A slot past its kind's table reads as 1, as if its generation 0 entity had died.
uint32_t SlotValue(const Allocation &a, bool derived, uint32_t slot) {
    if (!derived) return slot < a.Generations.size() ? a.Generations[slot] : 1u;
    const uint32_t value = slot < a.DerivedGenerations.size() ? a.DerivedGenerations[slot] : 1u;
    return value & DerivedAlive ? Alive | (value & ~DerivedAlive) : value;
}

std::vector<PageMask> RemovalPages(const Registry &r, std::span<const Entity> requested) {
    std::vector<Entity> entities{requested.begin(), requested.end()};
    if (!std::ranges::is_sorted(entities, {}, Index)) std::ranges::sort(entities, {}, Index);
    std::vector<PageMask> pages;
    for (const auto e : entities) {
        if (!r.Living.contains(e)) continue;
        const auto page = Index(e) / Table::PageCount;
        if (pages.empty() || pages.back().Page != page) pages.push_back({page, 0u});
        pages.back().Mask |= 1u << (Index(e) % Table::PageCount);
    }
    return pages;
}

std::vector<PageMask> OccupiedPages(const Table &table) {
    std::vector<PageMask> pages;
    for (uint32_t word = 0; word < table.Occupied.size(); ++word) {
        for (auto bits = table.Occupied[word]; bits; bits &= bits - 1u) {
            const auto page = word * 64u + uint32_t(std::countr_zero(bits));
            pages.push_back({page, table.mask(page)});
        }
    }
    return pages;
}

bool Held(const Registry &r, Event event) { return r.Restoring && !r.RestoringEvents && event != Event::Destroy; }

// The indices of the page whose components a running destroy removes.
uint32_t Dying(const Registry &r, uint32_t page) {
    uint32_t mask = 0;
    for (const auto pages : r.DyingPages) {
        const auto found = std::ranges::lower_bound(pages, page, {}, &PageMask::Page);
        if (found != pages.end() && found->Page == page) mask |= found->Mask;
    }
    return mask;
}

void Dispatch(Registry &r, TypeId type, Event event, Entity e, bool shown) {
    for (auto *dirty : r.Dirty[type][size_t(event)]) dirty->emplace(e);
    const auto &handlers = r.Handlers[type][size_t(event)];
    for (const auto &handler : std::views::reverse(handlers)) {
        if (!shown || handler.Values == Observes::Shown) handler.Fn(r, e);
    }
}
// Dispatches the event of the values of the page's entities in the mask, which they show where `shown` holds.
void DispatchPage(Registry &r, TypeId type, Event event, uint32_t page, uint32_t mask, bool shown) {
    if (!mask) return;
    for (auto *dirty : r.Dirty[type][size_t(event)]) dirty->Mark(page, mask);
    const auto &handlers = r.Handlers[type][size_t(event)];
    for (const auto &handler : std::views::reverse(handlers)) {
        if (shown && handler.Values != Observes::Shown) continue;
        for (auto bits = mask; bits; bits &= bits - 1u) handler.Fn(r, r.EntityAt(page * Table::PageCount + uint32_t(std::countr_zero(bits))));
    }
}

// Marks each entity whose base is the entity as not showing the type's value.
// An entity a running destroy removes keeps its mark until the destroy erases it.
void HideAtPlaces(Registry &r, TypeId type, Entity base) {
    auto &showing = r.Tables[type].Showing;
    r.ForEachShowing(base, [&](uint32_t page, uint32_t mask) { showing.Unmark(page, mask & ~Dying(r, page)); });
}

// Unmarks the indices of the pages in each managed set, which drops destroyed entities.
void UnmarkManaged(Registry &r, std::span<const PageMask> pages) {
    for (auto *set : r.Bound) {
        if (set->Clears != Clearing::Managed || set->empty()) continue;
        for (const auto [page, mask] : pages) set->Unmark(page, mask);
    }
}

// Removes the values of the document entities of the pages.
void RemoveComponentPages(Registry &r, std::span<const PageMask> pages, bool dying) {
    // Every removed value is notified before any is erased, so destroy handlers observe all of an entity's values.
    // Capture each type's affected pages once before callbacks mutate its values.
    // Destroy handlers may bind a new table, so the index walks a list that can grow.
    // A removed value notifies the entities that show it and outlive the destroy.
    r.DyingPages.push_back(pages);
    std::vector<std::pair<TypeId, std::vector<PageMask>>> notified;
    for (size_t i = 0; i < r.Active.size(); ++i) {
        const auto type = r.Active[i];
        auto &table = r.Tables[type];
        if (table.empty()) continue;
        std::vector<PageMask> affected;
        for (const auto [page, mask] : pages) {
            auto removed = table.mask(page) & mask;
            for (auto bits = removed; bits; bits &= bits - 1u) {
                const auto slot = uint32_t(std::countr_zero(bits));
                if (table.entity(page, slot) != r.Living.entity(page, slot)) removed &= ~(1u << slot);
            }
            if (removed) affected.push_back({page, removed});
        }
        if (affected.empty()) continue;
        if (r.Capture) r.Capture(r, type, affected);
        for (const auto [page, mask] : affected) {
            for (auto bits = mask; bits; bits &= bits - 1u) Notify(r, type, Event::Destroy, table.entity(page, std::countr_zero(bits)));
        }
        notified.emplace_back(type, std::move(affected));
    }
    r.DyingPages.pop_back();
    for (const auto &[type, affected] : notified) {
        auto &table = r.Tables[type];
        for (const auto [page, mask] : affected) {
            for (auto bits = table.Shows ? mask : 0u; bits; bits &= bits - 1u) HideAtPlaces(r, type, table.entity(page, uint32_t(std::countr_zero(bits))));
            if (const auto removed = table.mask(page) & mask) table.erase(page, removed);
        }
    }
    // A base that dies, or that a restore removed, leaves the places it had, and the blocks keep it as a base that shows nothing.
    // A live entity that loses its values keeps its places.
    for (const auto [page, mask] : pages) {
        for (auto bits = r.Places.mask(page) & mask; bits; bits &= bits - 1u) {
            const auto slot = uint32_t(std::countr_zero(bits));
            if (const auto e = r.Places.entity(page, slot); e == r.Living.entity(page, slot) && (dying || !r.valid(e))) r.Places.erase(e);
        }
    }
    UnmarkManaged(r, pages);
}
} // namespace
Table::Page &Table::Allocate(uint32_t p) {
    if (p >= Pages.size()) {
        Pages.resize(p + 1);
        Occupied.resize(p / 64 + 1);
    }
    if (!Pages[p]) {
        Pages[p] = new (::operator new(ValueOffset + PageCount * Size, std::align_val_t(Align))) Page{};
        Pages[p]->Owners.fill(Null);
        Occupied[p / 64] |= uint64_t{1} << p % 64;
    }
    return *Pages[p];
}
void *Table::insert(Entity e) {
    const auto index = Index(e), i = index % PageCount;
    assert(!Showing.contains_index(index));
    auto &page = Allocate(index / PageCount);
    assert(!(page.Mask & (1u << i)));
    page.Mask |= 1u << i;
    page.Owners[i] = e;
    ++Count;
    return Bytes(page) + ValueOffset + i * Size;
}
void Table::erase(Entity e) {
    assert(contains(e));
    erase(Index(e) / PageCount, 1u << (Index(e) % PageCount));
}
void Table::erase(uint32_t p, uint32_t mask) {
    auto &page = *Pages[p];
    mask &= page.Mask;
    Count -= uint32_t(std::popcount(mask));
    if (mask == page.Mask) {
        Release(p);
        return;
    }
    for (auto bits = mask; bits; bits &= bits - 1u) {
        const auto i = uint32_t(std::countr_zero(bits));
        if (Destroy) Destroy(Bytes(page) + ValueOffset + i * Size);
        page.Owners[i] = Null;
    }
    page.Mask &= ~mask;
}
void Table::Release(uint32_t p) {
    auto &page = *Pages[p];
    if (Destroy) {
        for (uint32_t i = 0; i < PageCount; ++i) {
            if (page.Mask & (1u << i)) Destroy(Bytes(page) + ValueOffset + i * Size);
        }
    }
    ::operator delete(&page, std::align_val_t(Align));
    Pages[p] = nullptr;
    Occupied[p / 64] &= ~(uint64_t{1} << p % 64);
}
void Table::clear() {
    for (uint32_t p = 0; p < Pages.size(); ++p) {
        if (Pages[p]) Release(p);
    }
    Pages.clear();
    Occupied.clear();
    Count = 0;
    Showing = {};
}
Registry::Registry() : AllocationStorage(std::make_unique<Allocation>()) { Places.Bind<std::vector<Place>>(); }
Registry::~Registry() { Resources.Clear(); }
DirtySet::~DirtySet() {
    if (Owner) {
        Untrack();
        std::erase(Owner->Bound, this);
    }
}
DirtySet &DirtySet::bind(Registry &r, Clearing clears) {
    Owner = &r;
    Clears = clears;
    r.Bound.push_back(this);
    return *this;
}
void DirtySet::Track(TypeId type, Event event) {
    assert(Owner);
    Owner->Dirty[type][size_t(event)].push_back(this);
    Bindings.emplace_back(type, event);
}
void DirtySet::Untrack() {
    for (auto [type, event] : Bindings) std::erase(Owner->Dirty[type][size_t(event)], this);
    Bindings.clear();
}
void BeforeWrite(Registry &r, TypeId type, Entity e) {
    if (r.Capture && !IsDerived(e)) {
        const PageMask page{Index(e) / Table::PageCount, 1u << (Index(e) % Table::PageCount)};
        r.Capture(r, type, std::span{&page, 1u});
    }
}
void Notify(Registry &r, TypeId type, Event event, Entity e, bool shown) {
    if (Held(r, event)) return;
    Dispatch(r, type, event, e, shown);
    const auto &t = r.Tables[type];
    if (r.Places.empty() || !t.Shows) return;
    r.ForEachShowing(e, [&](uint32_t page, uint32_t mask) { DispatchPage(r, type, event, page, mask & t.Showing.mask(page) & ~Dying(r, page), true); });
}
void Registry::NotifyRun(TypeId type, Event event, uint32_t first, uint32_t count, bool shown) {
    if (Held(*this, event)) return;
    ForEachRunPage(first, count, [&](uint32_t page, uint32_t mask) { DispatchPage(*this, type, event, page, mask, shown); });
}
Entity ShownBase(const Registry &r, TypeId type, Entity e) { return r.Tables[type].Showing.contains_index(Index(e)) ? r.BaseOf(e) : Null; }
void ShowAtPlaces(Registry &r, TypeId type, Entity base) {
    auto &t = r.Tables[type];
    r.ForEachShowing(base, [&](uint32_t page, uint32_t mask) { t.Showing.Mark(page, mask & ~t.mask(page)); });
}
void Unshow(Registry &r, TypeId type, Entity e) {
    if (ShownBase(r, type, e) == Null) return;
    Notify(r, type, Event::Destroy, e, true);
    r.Tables[type].Showing.Unmark(Index(e) / IndexPage, 1u << (Index(e) % IndexPage));
}
void FinishRestore(Registry &r, std::span<const Change> changes) {
    r.RestoringEvents = true;
    for (const auto &[type, e, event] : changes) {
        if (event != Event::Destroy) Notify(r, type, event, e);
    }
    r.RestoringEvents = r.Restoring = false;
}
// Null names the last Derived slot, which no entity holds.
bool Registry::valid(Entity e) const { return SlotValue(*AllocationStorage, IsDerived(e), EntitySlot(e)) == (Alive | Generation(e)); }
uint32_t Registry::EntityCapacity() const {
    const auto derived = uint32_t(AllocationStorage->DerivedGenerations.size());
    return std::max(DocumentCapacity(), derived ? DerivedIndex(derived - 1u) + 1u : 0u);
}
uint32_t Registry::DocumentCapacity() const {
    const auto documents = uint32_t(AllocationStorage->Generations.size());
    return documents ? DocumentIndex(documents - 1u) + 1u : 0u;
}
Entity Registry::EntityAt(uint32_t index) const {
    const auto value = SlotValue(*AllocationStorage, IsDerivedIndex(index), KindSlot(index));
    return value & Alive ? MakeEntity(index, value & ~Alive) : Null;
}
Entity IdentityAt(const Registry &r, uint32_t index) {
    const bool derived = IsDerivedIndex(index);
    const auto value = SlotValue(r.AllocationState(), derived, KindSlot(index));
    return MakeEntity(index, value & Alive ? value & ~Alive : (value - 1u) % (derived ? DerivedGenerationCount : GenerationCount));
}
Entity Registry::create() {
    if (DocumentReadOnly) throw std::logic_error("Entity creation during derived restoration");
    auto &a = *AllocationStorage;
    uint32_t slot;
    if (a.Free.empty()) {
        slot = uint32_t(a.Generations.size());
        if (slot >= DocumentSlots) throw std::length_error("Entity indices exhausted");
        a.Generations.PushBack(0);
    } else {
        slot = a.Free.Back();
        a.Free.PopBack();
    }
    a.Generations.Set(slot, a.Generations[slot] | Alive);
    const auto e = MakeEntity(DocumentIndex(slot), a.Generations[slot] & ~Alive);
    Living.insert(e);
    return e;
}
uint32_t Registry::CreateBlock(Entity owner, std::vector<Entity> bases, uint32_t count) {
    const auto stride = uint32_t(bases.size());
    if (uint64_t{count} * stride > DerivedSlots) throw std::length_error("Derived entity indices exhausted");
    const auto size = count * stride;
    auto &a = *AllocationStorage;
    const auto first = a.DerivedFree.Allocate(size).Offset;
    if (uint64_t{first} + size > DerivedSlots) {
        a.DerivedFree.Free({first, size});
        throw std::length_error("Derived entity indices exhausted");
    }
    if (a.DerivedGenerations.size() < first + size) a.DerivedGenerations.resize(first + size, uint8_t{0});
    for (auto &value : std::span{a.DerivedGenerations}.subspan(first, size)) value |= DerivedAlive;
    const auto &block = *Blocks.insert(std::ranges::lower_bound(Blocks, first, {}, &Block::First), Block{first, count, std::move(bases), owner});
    for (uint32_t node = 0; node < stride; ++node) {
        const auto base = block.Bases[node];
        if (base == Null) continue;
        assert(valid(base) && !IsDerived(base));
        auto *held = Places.at<std::vector<Place>>(base);
        if (!held) held = ::new (Places.insert(base)) std::vector<Place>{};
        held->insert(std::ranges::lower_bound(*held, Place{first, node}), {first, node});
    }
    // Every entity shows its base's values before any creation is notified.
    const auto shown_runs = [&](auto &&fn) {
        for (const auto type : ShownTypes) {
            for (uint32_t node = 0; node < stride; ++node) {
                if (Tables[type].contains(block.Bases[node])) fn(type, first + block.Offset(node, 0));
            }
        }
    };
    shown_runs([&](TypeId type, uint32_t run) { ForEachRunPage(run, count, [&](uint32_t page, uint32_t mask) { Tables[type].Showing.Mark(page, mask); }); });
    shown_runs([&](TypeId type, uint32_t run) { NotifyRun(type, Event::Create, run, count, true); });
    return first;
}
void Registry::StoreShownValues(Entity to, Entity from) {
    assert(BaseOf(to) == Null);
    for (const auto type : ShownTypes) {
        auto &t = Tables[type];
        if (!t.contains(from) || t.contains(to)) continue;
        BeforeWrite(*this, type, to);
        t.CopyConstruct(t.insert(to), t.value(from));
        if (!Places.empty()) ShowAtPlaces(*this, type, to);
        Notify(*this, type, Event::Create, to);
    }
}
void Registry::DestroyBlock(uint32_t first) {
    const auto size = BlockAt(first).Size();
    std::vector<PageMask> pages;
    ForEachRunPage(first, size, [&](uint32_t page, uint32_t mask) { pages.push_back({page, mask}); });
    // Every value is notified before any is erased, and no entity of a block is a base.
    DyingPages.push_back(pages);
    std::vector<TypeId> notified;
    for (size_t i = 0; i < Active.size(); ++i) {
        const auto type = Active[i];
        const auto &table = Tables[type];
        if (table.empty() && table.Showing.empty()) continue;
        bool removes = false;
        for (const auto [page, mask] : pages) {
            const auto stored = table.mask(page) & mask, shown = table.Showing.mask(page) & mask;
            DispatchPage(*this, type, Event::Destroy, page, stored, false);
            DispatchPage(*this, type, Event::Destroy, page, shown, true);
            removes |= (stored | shown) != 0u;
        }
        if (removes) notified.push_back(type);
    }
    DyingPages.pop_back();
    for (const auto type : notified) {
        auto &table = Tables[type];
        for (const auto [page, mask] : pages) {
            table.Showing.Unmark(page, mask);
            if (const auto removed = table.mask(page) & mask) table.erase(page, removed);
        }
    }
    UnmarkManaged(*this, pages);
    auto &a = *AllocationStorage;
    for (auto &value : std::span{a.DerivedGenerations}.subspan(first, size)) value = uint8_t(((value & ~DerivedAlive) + 1u) % DerivedGenerationCount);
    a.DerivedFree.Free({first, size});
    const auto block = std::ranges::lower_bound(Blocks, first, {}, &Block::First);
    for (uint32_t node = 0; node < block->Bases.size(); ++node) {
        auto *held = Places.at<std::vector<Place>>(block->Bases[node]);
        if (!held) continue;
        std::erase(*held, Place{first, node});
        if (held->empty()) Places.erase(block->Bases[node]);
    }
    Blocks.erase(block);
}
void Registry::destroy(Entity e) {
    destroy(std::span{&e, 1u});
}
void Registry::destroy(std::span<const Entity> entities) {
    if (DocumentReadOnly) throw std::logic_error("Entity destruction during derived restoration");
    for (const auto e : entities) assert(valid(e) && !IsDerived(e));
    const auto pages = RemovalPages(*this, entities);
    RemoveComponentPages(*this, pages, true);
    std::vector<uint32_t> freed;
    auto &generations = AllocationStorage->Generations;
    // Capture the generation pages of each run of document pages once, including partial component pages.
    const auto document_page = [](const PageMask &page) { return page.Page / 2u; };
    ForEachIndexRun(pages, [&](size_t first, size_t count) {
        const auto start = document_page(pages[first]) * Table::PageCount;
        const auto end = std::min<uint64_t>(generations.size(), (document_page(pages[first]) + count) * Table::PageCount);
        const auto values = std::span{reinterpret_cast<uint32_t *>(generations.P.Mutable(uint64_t(start) * sizeof(uint32_t), (end - start) * sizeof(uint32_t)).data()), size_t(end - start)};
        for (size_t j = first; j < first + count; ++j) {
            for (auto bits = pages[j].Mask; bits; bits &= bits - 1u) {
                const auto slot = KindSlot(pages[j].Page * Table::PageCount + uint32_t(std::countr_zero(bits)));
                auto &value = values[slot - start];
                value = (value & ~Alive) + 1u;
                if (value < GenerationCount - 1u) freed.push_back(slot);
            }
            Living.erase(pages[j].Page, pages[j].Mask);
        } }, document_page);
    auto &free = AllocationStorage->Free;
    const auto before = free.P.Length();
    free.P.Resize(before + freed.size() * sizeof(uint32_t));
    if (!freed.empty()) std::memcpy(free.P.Storage.data() + before, freed.data(), freed.size() * sizeof(uint32_t));
}
void Registry::RemoveComponents(std::span<const Entity> entities) {
    for (const auto e : entities) assert(!IsDerived(e));
    RemoveComponentPages(*this, RemovalPages(*this, entities), false);
}
bool Registry::remove(TypeId type, Entity e) {
    auto &t = Tables[type];
    if (!t.contains(e) || Dying(*this, Index(e) / Table::PageCount) >> (Index(e) % Table::PageCount) & 1u) return false;
    BeforeWrite(*this, type, e);
    Notify(*this, type, Event::Destroy, e);
    t.erase(e);
    if (t.Shows && !Blocks.empty()) {
        if (const auto base = BaseOf(e); base != Null && t.contains(base)) {
            t.Showing.Mark(Index(e) / IndexPage, 1u << (Index(e) % IndexPage));
            Notify(*this, type, Event::Create, e, true);
        } else {
            HideAtPlaces(*this, type, e);
        }
    }
    return true;
}
void Registry::clear(TypeId type) {
    auto &table = Tables[type];
    if (table.empty() && table.Showing.empty()) return;
    const auto pages = OccupiedPages(table);
    if (Capture && !pages.empty()) Capture(*this, type, pages);
    // Every value is notified before any is erased, since a shown value is its base's.
    for (uint32_t page = 0; page < std::max(table.pages(), uint32_t(table.Showing.Masks.size())); ++page) {
        DispatchPage(*this, type, Event::Destroy, page, table.Showing.mask(page), true);
        for (auto bits = table.mask(page); bits; bits &= bits - 1u) Dispatch(*this, type, Event::Destroy, table.entity(page, uint32_t(std::countr_zero(bits))), false);
    }
    for (const auto [page, _] : pages) {
        if (const auto mask = table.mask(page)) table.erase(page, mask);
    }
    table.Showing.clear();
}
void Registry::Reset() {
    for (const auto type : Active) {
        auto &table = Tables[type];
        if (Capture && !table.empty()) Capture(*this, type, OccupiedPages(table));
        if (!table.empty() || !table.Showing.empty()) table.clear();
    }
    Blocks.clear();
    Places.clear();
    ++Epoch;
    for (auto *set : Bound) set->clear();
    AllocationStorage->Generations.Clear();
    AllocationStorage->Free.Clear();
    AllocationStorage->DerivedGenerations.clear();
    AllocationStorage->DerivedFree.Reset();
    Living.clear();
    for (auto &slot : Resources.Slots) {
        if (slot.Value && slot.Reset) slot.Reset(slot.Value, *this);
    }
}
} // namespace state
