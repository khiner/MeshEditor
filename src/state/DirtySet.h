#pragma once

#include "state/Table.h"

#include <iterator>

namespace state {
struct Registry;

enum class On : uint8_t { Create = 1,
                          Update = 2,
                          Destroy = 4 };
constexpr On operator|(On a, On b) { return On(uint8_t(a) | uint8_t(b)); }

enum class Event : uint8_t { Create,
                             Update,
                             Destroy };
// Publish stored value changes after restore.
struct Change {
    TypeId Type;
    state::Entity Entity;
    state::Event Event;
};
// Managed sets clear with registry changes and omit destroyed entities.
// Explicit sets retain even destroyed entities until the owner clears them.
enum class Clearing : uint8_t { Managed,
                                Explicit };
// Return the current or last entity at this index.
Entity IdentityAt(const Registry &, uint32_t index);

// Even page bits identify document pages.
inline constexpr uint64_t DocumentPages = 0x5555555555555555ull;

// Visit indices in order using occupancy words and page masks, skipping entries removed before the iterator reaches them.
template<typename Source> struct PageIterator {
    using value_type = Entity;
    using difference_type = std::ptrdiff_t;
    using iterator_category = std::forward_iterator_tag;
    static constexpr uint32_t End = UINT32_MAX;
    Source From{};
    uint32_t Page{}, Bits{};
    static PageIterator Begin(Source from) {
        PageIterator it{from};
        it.Seek();
        return it;
    }
    void Seek() {
        while (Page < From.pages()) {
            const auto word = From.occupied(Page / 64) & (~uint64_t{0} << Page % 64);
            if (!word) {
                Page = (Page / 64 + 1) * 64;
                continue;
            }
            Page = Page / 64 * 64 + uint32_t(std::countr_zero(word));
            if ((Bits = From.mask(Page))) return;
            ++Page;
        }
        Page = End;
        Bits = 0;
    }
    Entity operator*() const { return From.entity(Page, uint32_t(std::countr_zero(Bits))); }
    PageIterator &operator++() {
        Bits = (Bits & (Bits - 1u)) & From.mask(Page);
        if (!Bits) {
            ++Page;
            Seek();
        }
        return *this;
    }
    PageIterator operator++(int) {
        auto old = *this;
        ++*this;
        return old;
    }
    bool operator==(const PageIterator &) const = default;
};

// Track changed indices in order and return the current or last entity at each index.
struct DirtySet : IndexSet {
    // Disable aggregate binding because structured bindings cannot combine members from DirtySet and its base.
    DirtySet() = default;
    ~DirtySet();
    std::vector<std::pair<TypeId, Event>> Bindings;
    Registry *Owner{};
    Clearing Clears{};

    // Marked indices grouped by page occupancy word.
    struct Marked {
        const DirtySet *Set;
        uint64_t Pages;
        uint32_t pages() const { return uint32_t(Set->Masks.size()); }
        uint64_t occupied(uint32_t word) const { return Set->Occupied[word] & Pages; }
        uint32_t mask(uint32_t page) const { return Set->Masks[page]; }
        Entity entity(uint32_t page, uint32_t slot) const { return IdentityAt(*Set->Owner, page * IndexPage + slot); }
        bool operator==(const Marked &) const = default;
        PageIterator<Marked> begin() const { return PageIterator<Marked>::Begin(*this); }
        PageIterator<Marked> end() const { return {*this, PageIterator<Marked>::End, 0}; }
    };
    PageIterator<Marked> begin() const { return Marked{this, ~uint64_t{0}}.begin(); }
    PageIterator<Marked> end() const { return Marked{this, ~uint64_t{0}}.end(); }
    Marked Documents() const { return {this, DocumentPages}; }
    bool contains(Entity e) const { return e != Null && contains_index(Index(e)) && IdentityAt(*Owner, Index(e)) == e; }
    void emplace(Entity e) { Mark(Index(e) / IndexPage, 1u << (Index(e) % IndexPage)); }
    // Clear registered sets on registry reset.
    DirtySet &bind(Registry &, Clearing = Clearing::Managed);
    void Track(TypeId, Event);
    void Untrack();
    template<typename C> DirtySet &on(On events) {
        for (const auto event : {Event::Create, Event::Update, Event::Destroy}) {
            if (uint8_t(events) & (1u << uint8_t(event))) Track(Type<C>(), event);
        }
        return *this;
    }
};

inline bool AnyChanged(const std::same_as<DirtySet> auto &...sets) { return (... || !sets.empty()); }
inline bool AnyDocumentChanged(const std::same_as<DirtySet> auto &...sets) { return (... || (sets.Documents().begin() != sets.Documents().end())); }
} // namespace state
