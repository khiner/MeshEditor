#pragma once
#include "RangeAllocator.h"
#include "project/store/Pages.h"
namespace state {
struct Allocation {
    // The generation of each document slot and the free document slots, which history versions.
    store::VersionedVector<uint32_t> Generations, Free;
    // One byte for each Derived slot, its generation with the alive bit, and the free runs of Derived slots, which history does not version.
    std::vector<uint8_t> DerivedGenerations;
    RangeAllocator DerivedFree;
};
} // namespace state
