#pragma once
#include "Range.h"
#include <vector>

// Elements one threadgroup covers outside the scan passes, matching the shaders' ScanTileSize.
constexpr uint32_t TileElements{256};
// Elements one scan block covers, four per thread, matching the shaders' ScanBlockElements.
constexpr uint32_t BlockElements{1024};

// Use a power-of-two word budget to fit the workspace allocation.
constexpr uint32_t ScratchWordBudget{64u << 20};

constexpr uint32_t TileCount(uint64_t count, uint32_t per_tile) { return uint32_t(count / per_tile + (count % per_tile != 0)); }

// Process oversized items individually.
struct ScratchChunks {
    std::vector<Range> Chunks;
    uint32_t WidestWords{};
};

// Use `words_of(i)` to budget scratch per item.
ScratchChunks ChunkByScratch(uint32_t count, uint32_t budget_words, auto &&words_of) {
    ScratchChunks split;
    uint32_t first = 0, words = 0;
    const auto close = [&](uint32_t end) {
        split.Chunks.emplace_back(first, end - first);
        split.WidestWords = std::max(split.WidestWords, words);
        first = end;
        words = 0;
    };
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t item_words = words_of(i);
        if (words > 0 && uint64_t(words) + item_words > budget_words) close(i);
        words += item_words;
    }
    close(count);
    return split;
}
