#pragma once

#include "gpu/ElementSelectQuery.h"
#include "metal/Buffer.h"

// Start new mask storage at zero and clear all active words before reuse.
// Initialize only the count for append lists.
struct SelectionQuery {
    explicit SelectionQuery(mtl::BufferContext &ctx)
        : Masks(ctx, 0), Words(ctx, 0), Count(ctx, 0) {}
    void Reserve(uint32_t elements) {
        const auto bytes = ((uint64_t(elements) + 31u) / 32u) * sizeof(uint32_t);
        // Retry each reservation independently after a partial allocation failure.
        if (bytes > Masks.UsedSize) Masks.SetUsedSize(bytes);
        if (bytes > Words.UsedSize) Words.SetUsedSize(bytes);
        if (bytes && !Count.UsedSize) Count.Update(BytesOf(uint32_t{0}));
    }
    uint32_t WordCount() const { return Count.UsedSize ? Count.GetSpan<uint32_t>()[0] : 0u; }
    SelectionQueryRef Ref() const { return {Masks.Slot, Words.Slot, Count.Slot}; }
    mtl::Buffer Masks, Words, Count;
};
