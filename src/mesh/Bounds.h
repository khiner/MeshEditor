#pragma once

#include "Parallel.h"
#include "gpu/AABB.h"
#include "mesh/ScratchChunks.h"
#include "numeric/VectorMath.h"

inline void Include(AABB &box, const AABB &other) {
    box.Min = numeric::Min(box.Min, other.Min);
    box.Max = numeric::Max(box.Max, other.Max);
}

// `include` adds element i to the box of its run.
AABB BoundsOf(size_t count, uint32_t per_run, auto &&include) {
    std::vector<AABB> boxes(TileCount(count, per_run));
    ParallelRuns(count, per_run, [&](uint32_t run, size_t first, size_t last) {
        AABB box;
        for (auto i = first; i < last; ++i) include(box, i);
        boxes[run] = box;
    });
    AABB box;
    for (const auto &other : boxes) Include(box, other);
    return box;
}
