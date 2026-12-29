#pragma once
#include "RangeAllocator.h"
#include "project/store/Pages.h"
namespace state {
inline constexpr uint32_t Alive = 1u << 31;
struct Allocation {
    // History tracks document slot generations and the free list.
    store::VersionedVector<uint32_t> Generations, Free;
    // Derived generations, alive bits and free ranges stay outside history.
    std::vector<uint8_t> DerivedGenerations;
    RangeAllocator DerivedFree;
};
} // namespace state
