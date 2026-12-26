#pragma once

#include <algorithm>
#include <dispatch/dispatch.h>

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

// Run body(run, first, last) concurrently over consecutive runs of `size` elements.
void ParallelRuns(size_t count, uint32_t size, auto &&body) {
    ParallelFor(uint32_t((count + size - 1) / size), [&](uint32_t run) { body(run, size_t{run} * size, std::min(count, size_t{run + 1} * size)); });
}
