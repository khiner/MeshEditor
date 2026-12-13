#pragma once

#include "state/Entity.h"
#include "state/Slot.h"

#include <bit>
#include <cassert>
#include <vector>

namespace state {
struct PageMask {
    uint32_t Page{}, Mask{};
};

// A set of entity indices: one bit per index in each page of the index space, and one bit per page that has one.
struct IndexSet {
    std::vector<uint32_t> Masks;
    std::vector<uint64_t> Occupied;
    uint32_t Count{};
    size_t size() const { return Count; }
    bool empty() const { return Count == 0; }
    uint32_t mask(uint32_t page) const { return page < Masks.size() ? Masks[page] : 0u; }
    uint64_t occupied(uint32_t word) const { return word < Occupied.size() ? Occupied[word] : 0u; }
    bool contains_index(uint32_t index) const { return mask(index / IndexPage) >> (index % IndexPage) & 1u; }
    // Marks the indices of the mask in the page.
    void Mark(uint32_t page, uint32_t mask) {
        if (!mask) return;
        if (page >= Masks.size()) {
            Masks.resize(page + 1);
            Occupied.resize(page / 64 + 1);
        }
        auto &bits = Masks[page];
        Count += uint32_t(std::popcount(mask & ~bits));
        bits |= mask;
        Occupied[page / 64] |= uint64_t{1} << page % 64;
    }
    // Unmarks the indices of the mask in the page.
    void Unmark(uint32_t page, uint32_t mask) {
        if (page >= Masks.size()) return;
        auto &bits = Masks[page];
        Count -= uint32_t(std::popcount(bits & mask));
        bits &= ~mask;
        if (!bits) Occupied[page / 64] &= ~(uint64_t{1} << page % 64);
    }
    // Calls `fn(page, mask)` for each page with a marked index among the pages `pages` holds in each word of page bits.
    void ForEachPage(uint64_t pages, auto &&fn) const {
        for (uint32_t word = 0; word < Occupied.size(); ++word) {
            for (auto bits = Occupied[word] & pages; bits; bits &= bits - 1u) {
                const auto page = word * 64u + uint32_t(std::countr_zero(bits));
                fn(page, Masks[page]);
            }
        }
    }
    void clear() {
        ForEachPage(~uint64_t{0}, [&](uint32_t page, uint32_t) { Masks[page] = 0; });
        Occupied.assign(Occupied.size(), 0u);
        Count = 0;
    }
};

// Paged sparse set of raw values.
// Each page contains its slot owners and then the values.
// Small pages keep unrelated sparse components inexpensive and addresses stable.
struct Table {
    static constexpr uint32_t PageCount = IndexPage;
    struct Page {
        uint32_t Mask{};
        std::array<Entity, PageCount> Owners;
    };
    uint32_t Size{}, Align{alignof(Page)}, ValueOffset{sizeof(Page)}, Count{};
    void (*Destroy)(void *){};
    // Constructs a copy of a value in uninitialized storage, for a shown type.
    void (*CopyConstruct)(void *, const void *){};
    std::string_view Name; // The bound value type's name.
    std::vector<uint64_t> Occupied; // One bit per allocated page.
    std::vector<Page *> Pages;
    bool Shows{}; // The bound type's Shown trait.
    IndexSet Showing; // A shown type's entities that show their base's value.
    Table() = default;
    Table(const Table &) = delete;
    Table &operator=(const Table &) = delete;
    ~Table() { clear(); }
    // Describes the value type.
    // An unbound table contains no value bytes.
    // A table binds to one type, so two types declaring the same slot fail here.
    template<typename C> void Bind() {
        Name = TypeName<C>();
        Size = sizeof(C);
        Align = uint32_t(std::max(alignof(C), alignof(Page)));
        ValueOffset = (uint32_t(sizeof(Page)) + Align - 1) / Align * Align;
        if constexpr (!std::is_trivially_destructible_v<C>) Destroy = [](void *p) { std::destroy_at(static_cast<C *>(p)); };
        Shows = state::Shown<C>;
        if constexpr (state::Shown<C>) CopyConstruct = [](void *p, const void *value) { std::construct_at(static_cast<C *>(p), *static_cast<const C *>(value)); };
    }
    uint32_t pages() const { return uint32_t(Pages.size()); }
    uint32_t mask(uint32_t page) const { return page < Pages.size() && Pages[page] ? Pages[page]->Mask : 0; }
    uint64_t occupied(uint32_t word) const { return word < Occupied.size() ? Occupied[word] : 0; }
    Entity entity(uint32_t page, uint32_t slot) const { return Pages[page]->Owners[slot]; }
    Entity entity_at(uint32_t index) const {
        const auto p = index / PageCount;
        return p < Pages.size() && Pages[p] ? Pages[p]->Owners[index % PageCount] : Null;
    }
    bool contains(Entity e) const { return e != Null && entity_at(Index(e)) == e; }
    std::byte *slot(Entity e, size_t stride) const {
        const auto index = Index(e), p = index / PageCount, i = index % PageCount;
        auto *page = e != Null && p < Pages.size() ? Pages[p] : nullptr;
        return page && page->Owners[i] == e ? reinterpret_cast<std::byte *>(page) + ValueOffset + i * stride : nullptr;
    }
    void *value(Entity e) const { return slot(e, Size); }
    template<typename C> C *at(Entity e) const {
        auto *p = slot(e, sizeof(C)); // NOLINT(misc-const-correctness)
        return p ? std::launder(reinterpret_cast<C *>(p)) : nullptr;
    }
    size_t size() const { return Count; }
    bool empty() const { return Count == 0; }
    // Links the slot and returns its uninitialized value storage.
    void *insert(Entity);
    // Links the slots of the mask in the page to the entities `entity` gives for each index, and returns the page's value storage.
    std::byte *insert(uint32_t page, uint32_t mask, auto &&entity) {
        auto &at = Allocate(page);
        for (auto bits = mask; bits; bits &= bits - 1u) {
            const auto i = uint32_t(std::countr_zero(bits));
            at.Owners[i] = entity(page * PageCount + i);
        }
        at.Mask |= mask;
        Count += uint32_t(std::popcount(mask));
        return reinterpret_cast<std::byte *>(&at) + ValueOffset;
    }
    // Destroys the value and unlinks the slot.
    void erase(Entity);
    void erase(uint32_t page, uint32_t mask);
    void clear();

private:
    Page &Allocate(uint32_t page);
    void Release(uint32_t page);
};
} // namespace state
