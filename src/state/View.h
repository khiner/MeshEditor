#pragma once

#include "state/DirtySet.h"
#include "state/Table.h"

#include <bit>
#include <ranges>

namespace state {
template<typename... C> struct ExcludeList {};
template<typename... C> inline constexpr ExcludeList<C...> Exclude{};
// Views may include inherited values, require stored values or restrict stored values to document entities.
enum class Listing : uint8_t { Shown,
                               Stored,
                               Documents,
                               Placements };
template<Listing L> struct ListingTag {};
inline constexpr ListingTag<Listing::Stored> Stored{};
inline constexpr ListingTag<Listing::Documents> Documents{};
inline constexpr ListingTag<Listing::Placements> Placements{};
template<typename R, typename Ex, Listing L, typename... C> struct View;

// Intersect required component masks and subtract exclusions per page.
template<typename R, typename... X, Listing L, typename... C>
struct View<R, ExcludeList<X...>, L, C...> : std::ranges::view_interface<View<R, ExcludeList<X...>, L, C...>> {
    using Driver = std::tuple_element_t<0, std::tuple<C...>>;
    using Iterator = PageIterator<View>;
    R *Owner{};
    View() = default;
    explicit View(R &r) : Owner(&r) {}
    bool operator==(const View &o) const { return Owner == o.Owner; }
    template<typename T> const Table &table() const { return std::as_const(*Owner).template storage<T>(); }
    template<typename T> static constexpr bool ListedShowing = Shown<std::remove_const_t<T>> && L == Listing::Shown;
    template<typename T, bool Shows> uint32_t Pages() const { return std::max(table<T>().pages(), Shows ? uint32_t(table<T>().Showing.Masks.size()) : 0u); }
    template<typename T, bool Shows> uint64_t Occupied(uint32_t word) const { return table<T>().occupied(word) | (Shows ? table<T>().Showing.occupied(word) : 0u); }
    template<typename T, bool Shows> uint32_t Slots(uint32_t page) const { return table<T>().mask(page) | (Shows ? table<T>().Showing.mask(page) : 0u); }
    uint32_t pages() const { return std::min({Pages<C, ListedShowing<C>>()...}); }
    uint64_t occupied(uint32_t word) const { return (Occupied<C, ListedShowing<C>>(word) & ...) & (L == Listing::Placements ? ~DocumentPages : L == Listing::Documents ? DocumentPages :
                                                                                                                                                                         ~uint64_t{0}); }
    uint32_t mask(uint32_t page) const {
        if constexpr (L == Listing::Documents || L == Listing::Placements) {
            if (IsDerivedIndex(page * Table::PageCount) != (L == Listing::Placements)) return 0u;
        }
        return (Slots<C, ListedShowing<C>>(page) & ...) & ~(0u | ... | Slots<X, Shown<std::remove_const_t<X>>>(page));
    }
    Entity entity(uint32_t page, uint32_t slot) const {
        if constexpr (ListedShowing<Driver>) {
            if (!(table<Driver>().mask(page) >> slot & 1u)) return Owner->EntityAt(page * Table::PageCount + slot);
        }
        return table<Driver>().entity(page, slot);
    }
    bool contains(Entity e) const {
        const bool held = table<Driver>().contains(e) || (ListedShowing<Driver> && Owner->BaseOf(e) != Null);
        return held && (mask(Index(e) / Table::PageCount) >> (Index(e) % Table::PageCount) & 1);
    }
    Iterator begin() const { return Iterator::Begin(*this); }
    Iterator end() const { return {*this, Iterator::End, 0}; }
    // Use the table directly for one component without exclusions except in document-only views.
    static constexpr bool Direct = sizeof...(C) == 1 && sizeof...(X) == 0 && (L == Listing::Shown || L == Listing::Stored);
    bool empty() const {
        if constexpr (Direct) return table<Driver>().empty() && (!ListedShowing<Driver> || table<Driver>().Showing.empty());
        else return begin() == end();
    }
    size_t size() const {
        if constexpr (Direct) return table<Driver>().size() + (ListedShowing<Driver> ? table<Driver>().Showing.size() : 0u);
        else {
            size_t n = 0;
            for (auto it = begin(); it != end(); it.Page++, it.Seek()) n += std::popcount(it.Bits);
            return n;
        }
    }
    template<typename T> static auto Value(R &owner, Entity e) {
        if constexpr (std::is_empty_v<T> || std::same_as<std::remove_const_t<T>, Entity>) return std::tuple<>{};
        else if constexpr (std::is_const_v<T> || std::is_const_v<R>) return std::tie(owner.template get<T>(e));
        else return std::tie(owner.template edit<T>(e));
    }
    auto each() const {
        return View{*this} | std::views::transform([owner = Owner](Entity e) { return std::tuple_cat(std::tuple{e}, Value<C>(*owner, e)...); });
    }
};

// Visit the intersection of the view and marked indices by page.
void ForEachMarked(const auto &view, const DirtySet &set, auto &&fn) {
    set.ForEachPage(~uint64_t{0}, [&](uint32_t page, uint32_t mask) {
        for (auto slots = view.mask(page) & mask; slots; slots &= slots - 1u) fn(view.entity(page, uint32_t(std::countr_zero(slots))));
    });
}
} // namespace state

namespace std::ranges {
template<typename R, typename Ex, state::Listing L, typename... C> inline constexpr bool enable_borrowed_range<state::View<R, Ex, L, C...>> = true;
} // namespace std::ranges
