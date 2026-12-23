#pragma once

#include "gpu/Types.h"
#include <cassert>
#include <vector>

struct Range {
    uint32_t Offset{0}, Count{0};
};

constexpr uint32_t OffsetOrInvalid(Range range) { return range.Count > 0 ? range.Offset : InvalidOffset; }

inline void AppendRange(std::vector<Range> &ranges, Range range) {
    if (!range.Count) return;
    if (!ranges.empty() && ranges.back().Offset + ranges.back().Count == range.Offset) ranges.back().Count += range.Count;
    else ranges.push_back(range);
}
// Append the runs of set bits, counted from `first`.
inline void AppendBitRuns(std::vector<Range> &ranges, uint64_t bits, uint32_t first) {
    while (bits) {
        const auto start = uint32_t(std::countr_zero(bits)), count = uint32_t(std::countr_one(bits >> start));
        AppendRange(ranges, {first + start, count});
        bits &= bits + (uint64_t{1} << start);
    }
}
// Merge touching and overlapping ranges in ascending order.
void CoalesceRanges(std::vector<Range> &);

// Copy surviving runs to their compacted positions after removing the sorted disjoint ranges.
inline void ForEachSurvivorRun(Range active, const std::vector<Range> &erased, auto &&copy) {
    auto read = active.Offset, write = active.Offset;
    for (const auto range : erased) {
        assert(range.Offset >= read && range.Offset + range.Count <= active.Offset + active.Count);
        copy(read, write, range.Offset - read);
        write += range.Offset - read;
        read = range.Offset + range.Count;
    }
    copy(read, write, active.Offset + active.Count - read);
}

// Visit maximal consecutive runs as (first entry, count), using entry positions to index parallel payloads.
template<typename Index = std::identity>
inline void ForEachIndexRun(const auto &indices, auto &&visit, Index index = {}) {
    for (size_t first = 0; first < indices.size();) {
        auto end = first + 1;
        while (end < indices.size() && uint64_t(std::invoke(index, indices[end])) == uint64_t(std::invoke(index, indices[first])) + end - first) ++end;
        visit(first, end - first);
        first = end;
    }
}
