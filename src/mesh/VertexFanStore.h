#pragma once

#include "metal/BufferArena.h"

// Store canonical (corner, face) pairs in runs owned by vertex roots (first, count).
struct VertexFanStore {
    explicit VertexFanStore(mtl::BufferContext &ctx) : Items{ctx} {}

    void Track(store::History &history, const std::string &name) { Items.Track(history, name + ".items", mtl::HistoryPageBytes); }
    void Release(const auto &roots) {
        std::vector<Range> ranges;
        for (const auto root : roots) AppendRange(ranges, {root.x, root.y});
        Items.Release(std::move(ranges));
    }
    void Reset() { Items.Reset(); }

    BufferArena<uvec2> Items;
};
