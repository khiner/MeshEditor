#pragma once

#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

// Union-find
struct Sets {
    explicit Sets(size_t count) : Parent(count), Size(count, 1u) { std::iota(Parent.begin(), Parent.end(), 0u); }
    uint32_t Of(uint32_t element) {
        while (Parent[element] != element) element = Parent[element] = Parent[Parent[element]];
        return element;
    }
    // Join b's set into a's.
    void Join(uint32_t a, uint32_t b) {
        a = Of(a), b = Of(b);
        if (a != b) Parent[b] = a, Size[a] += std::exchange(Size[b], 0u);
    }
    std::vector<uint32_t> Parent;
    std::vector<uint32_t> Size; // Zero for an element that is not a root
};
