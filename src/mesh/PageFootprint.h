#pragma once

#include "mesh/ElementArena.h"
#include "render/ElementWorkOps.h"

template<typename T> inline constexpr uint64_t BlockBytes = uint64_t(MeshElementBlockSize) * sizeof(T);

class IndexMarks {
public:
    // Returns true when the index is newly marked.
    bool Mark(uint32_t index) {
        if (index / 32u >= Words.size()) Words.resize(index / 32u + 1u);
        auto &word = Words[index / 32u];
        const bool fresh = !(word >> (index % 32u) & 1u);
        word |= 1u << (index % 32u);
        return fresh;
    }
    std::vector<uint32_t> Ascending() const { return SetBitHandles(Words); }

private:
    std::vector<uint32_t> Words;
};

// Appends the block of an index unless it repeats the last block.
inline void AddBlock(std::vector<uint32_t> &blocks, uint32_t index) {
    const auto block = index / MeshElementBlockSize;
    if (blocks.empty() || blocks.back() != block) blocks.push_back(block);
}
// List the blocks of consecutive handles.
std::vector<uint32_t> RunBlocks(uint32_t first, uint32_t count);
// List the blocks of sparse handles, or of the first `count` handles without storage.
std::vector<uint32_t> WorkBlocks(const BufferArena<uint32_t> &, ElementWork, uint32_t count);
// Visit sparse handles in ascending order or `count` consecutive handles starting at `origin` without storage.
void ForEachWorkHandle(const BufferArena<uint32_t> &arena, ElementWork work, uint32_t count, uint32_t origin, auto &&visit) {
    if (work.Storage.Slot != InvalidSlot) ForEachWorkElement(arena, work, visit);
    else {
        for (uint32_t i = 0u; i < count; ++i) visit(origin + i);
    }
}

// Sorted unique history pages of each canonical buffer an edit reads or writes.
class PageFootprint {
public:
    void Add(const mtl::Buffer &, uint64_t first_byte, std::span<const uint32_t> blocks, uint64_t block_bytes);
    // Include a mesh's listed blocks of values stored by element.
    template<typename T> void Add(const BufferArena<T> &values, const MeshElements &elements, std::span<const uint32_t> blocks) {
        Add(values.Buffer, elements.Blocks.Values.Offset * BlockBytes<T>, blocks, BlockBytes<T>);
    }
    // Include a mesh's listed blocks of values stored in `entries` entries per block when the layer exists.
    template<typename Block> void Layer(const BufferArena<Block> &values, Range range, std::span<const uint32_t> blocks, uint32_t entries = 1u) {
        if (range.Count) Add(values.Buffer, uint64_t(range.Offset) * sizeof(Block), blocks, uint64_t(entries) * sizeof(Block));
    }

    std::span<const uint32_t> Pages(const mtl::Buffer &);
    void CaptureWrites();

private:
    struct Entry {
        const mtl::Buffer *Buffer;
        IndexMarks Marks;
        std::vector<uint32_t> Pages;
    };
    std::vector<Entry> Entries;
    static std::span<const uint32_t> Collect(Entry &);
};
