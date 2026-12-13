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
// A stored value's event that a restore notifies once it finishes.
struct Change {
    TypeId Type;
    state::Entity Entity;
    state::Event Event;
};
// A managed set empties whenever the registry clears its changes, and drops each destroyed entity.
// An explicit set keeps its entities, destroyed ones included, until its owner clears it.
enum class Clearing : uint8_t { Managed,
                                Explicit };
// The entity at the index, or the last entity that held it where none does.
Entity IdentityAt(const Registry &, uint32_t index);

// The bits of the document pages in a word of page bits, since document entities hold the even pages.
inline constexpr uint64_t DocumentPages = 0x5555555555555555ull;

// Walks the entities at the indices a source lists, in index order.
// The source gives its page count, each word of occupied page bits, each page's mask and the entity at each index.
// Indices removed ahead of the cursor are skipped.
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
    // Moves to the first page at or after Page with a listed index.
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

// A set of the indices of the entities whose values the tracked events changed.
// It iterates in index order, giving the entity at each index or the last one that held it.
struct DirtySet : IndexSet {
    // Declared so the set is no aggregate, since a structured binding cannot list the members of both the set and its base.
    DirtySet() = default;
    ~DirtySet();
    std::vector<std::pair<TypeId, Event>> Bindings;
    Registry *Owner{};
    Clearing Clears{};

    // The marked indices of the pages that each word of page bits `Pages` holds.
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
    // The marked document entities.
    Marked Documents() const { return {this, DocumentPages}; }
    bool contains(Entity e) const { return e != Null && contains_index(Index(e)) && IdentityAt(*Owner, Index(e)) == e; }
    void emplace(Entity e) { Mark(Index(e) / IndexPage, 1u << (Index(e) % IndexPage)); }
    // Registers the set with the registry, which clears it on reset.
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

// Whether any of the sets contains an entity.
inline bool AnyChanged(const std::same_as<DirtySet> auto &...sets) { return (... || !sets.empty()); }
// Whether any of the sets contains a document entity.
inline bool AnyDocumentChanged(const std::same_as<DirtySet> auto &...sets) { return (... || (sets.Documents().begin() != sets.Documents().end())); }
} // namespace state
