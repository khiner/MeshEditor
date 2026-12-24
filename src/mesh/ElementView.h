#pragma once
#include "gpu/MeshElementBlock.h"
#include <algorithm>
#include <cassert>

// Visit live elements in handle order, or every value without live bits.
template<typename T> struct ElementView {
    std::span<const T> Values; // By handle
    std::span<const uint32_t> Live; // One bit per handle
    std::span<const uint32_t> Before; // Live elements in each block's earlier blocks
    uint32_t Count{};
    ElementView() = default;
    ElementView(std::span<const T> values) : Values(values), Count(uint32_t(values.size())) {}
    ElementView(std::span<const T> values, std::span<const uint32_t> live, std::span<const uint32_t> before, uint32_t count)
        : Values(values), Live(live), Before(before), Count(count) {}
    uint32_t size() const { return Count; }
    bool empty() const { return !Count; }
    uint32_t Handle(uint32_t ordinal) const {
        assert(ordinal < Count);
        if (Live.empty()) return ordinal;
        const auto block = uint32_t(std::ranges::upper_bound(Before, ordinal) - Before.begin()) - 1u;
        ordinal -= Before[block];
        for (auto w = block * MeshElementBlockWords; w < Live.size(); ++w) {
            auto bits = Live[w];
            const uint32_t n = std::popcount(bits);
            if (ordinal >= n) {
                ordinal -= n;
                continue;
            }
            while (ordinal--) bits &= bits - 1u;
            return w * 32u + uint32_t(std::countr_zero(bits));
        }
        throw std::logic_error("Live element counts disagree with live bits.");
    }
    const T &operator[](uint32_t ordinal) const { return Values[Handle(ordinal)]; }
    struct Iterator {
        const ElementView *View;
        uint32_t Word{}, Bits{}, Ordinal{}; // Word follows the word of Bits
        using value_type = T;
        using difference_type = std::ptrdiff_t;
        using iterator_category = std::forward_iterator_tag;
        void Seek() {
            while (!Bits && Word < View->Live.size()) Bits = View->Live[Word++];
        }
        uint32_t Handle() const { return View->Live.empty() ? Ordinal : (Word - 1u) * 32u + uint32_t(std::countr_zero(Bits)); }
        const T &operator*() const { return View->Values[Handle()]; }
        Iterator &operator++() {
            ++Ordinal;
            Bits &= Bits - 1u;
            Seek();
            return *this;
        }
        Iterator operator++(int) {
            auto before = *this;
            ++*this;
            return before;
        }
        bool operator==(const Iterator &other) const { return Ordinal == other.Ordinal; }
    };
    Iterator begin() const {
        Iterator i{this};
        i.Seek();
        return i;
    }
    Iterator end() const { return {this, 0u, 0u, Count}; }
};
