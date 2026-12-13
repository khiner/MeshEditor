#pragma once

#include "mesh/ElementAttributeView.h"
#include "metal/BufferArena.h"

// Preserve range-relative offsets and report whether the range changed.
template<typename Block> bool CoverRange(BufferArena<Block> &arena, Range &range, uint32_t blocks) {
    if (blocks <= range.Count) return false;
    if (range.Count && arena.Extend(range, blocks - range.Count)) return true;
    // Coalescing with adjacent free ranges guarantees that an overlapping fit starts at or before the released range.
    if (range.Count) arena.Release(range);
    const auto grown = arena.Allocate(std::max(2u * range.Count, blocks));
    arena.Buffer.Move(uint64_t(range.Offset) * sizeof(Block), uint64_t(grown.Offset) * sizeof(Block), uint64_t(range.Count) * sizeof(Block));
    range = grown;
    return true;
}
template<typename Block> void FillRange(BufferArena<Block> &arena, Range range, Range blocks, const Block &value) {
    if (blocks.Count) std::ranges::fill(arena.GetMutable({range.Offset + blocks.Offset, blocks.Count}), value);
}

// Allocate a range per layer covering the domain's handle bound.
// Entry e of handle h uses block (h / MeshElementBlockSize) * entries + e and slot h % MeshElementBlockSize.
// Use Absent for missing source values.
template<typename T>
struct ElementAttribute {
    using Block = std::array<T, MeshElementBlockSize>;
    ElementAttribute(mtl::BufferContext &ctx, T absent = T{}) : Absent{absent}, Values(ctx) {}

    // Empty ranges have no binding.
    SlotOffset Ref(Range range) const { return range.Count ? SlotOffset{Values.Buffer.Slot, range.Offset * MeshElementBlockSize} : SlotOffset{}; }
    ElementAttributeView<T> View(Range range) const { return {Values.Buffer.template GetSpan<T>({range.Offset * MeshElementBlockSize, range.Count * MeshElementBlockSize})}; }
    static uint32_t Index(Range range, uint32_t handle, uint32_t entry = 0u, uint32_t entries = 1u) {
        return (range.Offset + handle / MeshElementBlockSize * entries + entry) * MeshElementBlockSize + handle % MeshElementBlockSize;
    }
    const T &Get(Range range, uint32_t handle, uint32_t entry = 0u, uint32_t entries = 1u) const { return Values.Buffer.template GetSpan<T>({Index(range, handle, entry, entries), 1u})[0]; }
    // Capture the single-entry range before writing.
    std::span<T> Edit(Range range, Range handles) { return Values.Buffer.template GetMutableSpan<T>({Index(range, handles.Offset), handles.Count}); }
    // Capture all entries before writing a nonempty range.
    void Capture(Range range, Range handles, uint32_t entries = 1u) const {
        if (!range.Count || !handles.Count) return;
        if (entries == 1u) return Values.Buffer.CaptureWrite(uint64_t(Index(range, handles.Offset)) * sizeof(T), uint64_t(handles.Count) * sizeof(T));
        const auto first = handles.Offset / MeshElementBlockSize, last = (handles.Offset + handles.Count - 1u) / MeshElementBlockSize;
        Values.CaptureWrite({range.Offset + first * entries, (last + 1u - first) * entries});
    }
    bool Cover(Range &range, uint32_t blocks, uint32_t entries = 1u) { return CoverRange(Values, range, blocks * entries); }
    void Clear(Range range, Range locals, uint32_t entries = 1u) {
        Block absent;
        absent.fill(Absent);
        FillRange(Values, range, {locals.Offset * entries, locals.Count * entries}, absent);
    }
    // Initialize dense handles starting at zero from entry-major data or the absent value.
    void Initialize(Range &range, uint32_t count, std::span<const T> source = {}, uint32_t entries = 1u) {
        const auto blocks = (count + MeshElementBlockSize - 1u) / MeshElementBlockSize;
        Cover(range, blocks, entries);
        Clear(range, {0u, blocks}, entries);
        if (source.empty()) return;
        const auto values = Values.Buffer.template GetMutableSpan<T>({range.Offset * MeshElementBlockSize, blocks * entries * MeshElementBlockSize});
        for (uint32_t e = 0u; e < entries; ++e) {
            for (uint32_t h = 0u; h < count; h += MeshElementBlockSize) std::copy_n(source.begin() + uint64_t(e) * count + h, std::min(MeshElementBlockSize, count - h), values.begin() + Index({0u, 0u}, h, e, entries));
        }
    }
    void Release(Range &range) {
        if (range.Count) Values.Release(range);
        range = {};
    }

    T Absent;
    BufferArena<Block> Values;
};
