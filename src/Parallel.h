#pragma once

#include <algorithm>
#include <dispatch/dispatch.h>
#include <span>
#include <vector>

// Run body(i) concurrently for i in [0, count).
// Restrict access to per-index state and shared atomic operations.
void ParallelFor(uint32_t count, auto &&body) {
    if (count == 0) return;
    if (count == 1) {
        body(0u);
        return;
    }
    dispatch_apply(count, DISPATCH_APPLY_AUTO, ^(size_t i) { body(uint32_t(i)); });
}

// Run body(first, last) concurrently over `runs` consecutive ranges that split [0, count).
void ParallelRanges(size_t count, uint32_t runs, auto &&body) {
    ParallelFor(runs, [&](uint32_t run) { body(count * run / runs, count * (run + 1u) / runs); });
}

// Run body(i) concurrently for i in [0, count) in runs that are long enough for a short body.
void ParallelEach(size_t count, auto &&body) {
    ParallelRanges(count, 64u, [&](size_t first, size_t last) {
        for (size_t i = first; i < last; ++i) body(i);
    });
}

// Sort in place. `<` must be a total order for the merges to match a single sort.
template<class T> void ParallelSort(std::span<T> values) {
    constexpr uint32_t Runs = 64u;
    const auto at = [&](uint32_t run) { return ptrdiff_t(values.size() * run / Runs); };
    ParallelFor(Runs, [&](uint32_t run) { std::sort(values.begin() + at(run), values.begin() + at(run + 1u)); });
    // Merging into a second buffer takes one allocation, where std::inplace_merge takes one per merge.
    // The six passes end with the result in `values`.
    std::vector<T> buffer(values.size());
    std::span<T> from{values}, to{buffer};
    for (uint32_t width = 1u; width < Runs; width *= 2u, std::swap(from, to)) {
        ParallelFor(Runs / (2u * width), [&](uint32_t pair) {
            const auto first = at(2u * pair * width), last = at((2u * pair + 2u) * width);
            const auto middle = from.begin() + at((2u * pair + 1u) * width);
            std::merge(from.begin() + first, middle, middle, from.begin() + last, to.begin() + first);
        });
    }
}

// Run body(run, first, last) concurrently over consecutive runs of `size` elements.
void ParallelRuns(size_t count, uint32_t size, auto &&body) {
    ParallelFor(uint32_t((count + size - 1) / size), [&](uint32_t run) { body(run, size_t{run} * size, std::min(count, size_t{run + 1} * size)); });
}
