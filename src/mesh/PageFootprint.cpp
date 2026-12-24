#include "mesh/PageFootprint.h"

std::vector<uint32_t> RunBlocks(uint32_t first, uint32_t count) {
    std::vector<uint32_t> blocks;
    if (!count) return blocks;
    const auto last = uint32_t((uint64_t(first) + count - 1u) / MeshElementBlockSize);
    for (auto block = first / MeshElementBlockSize; block <= last; ++block) blocks.push_back(block);
    return blocks;
}

std::vector<uint32_t> WorkBlocks(const BufferArena<uint32_t> &arena, ElementWork work, uint32_t count) {
    if (work.Storage.Slot == InvalidSlot) return RunBlocks(0u, count);
    std::vector<uint32_t> blocks;
    ForEachWorkBlock(arena, work, [&](uint32_t block, auto) { blocks.push_back(block); });
    return blocks;
}

void PageFootprint::Add(const mtl::Buffer &buffer, uint64_t first_byte, std::span<const uint32_t> blocks, uint64_t block_bytes) {
    if (blocks.empty()) return;
    const auto found = std::ranges::find(Entries, &buffer, &Entry::Buffer);
    auto &entry = found == Entries.end() ? Entries.emplace_back(&buffer) : *found;
    for (const auto block : blocks) {
        const auto first = first_byte + block * block_bytes;
        for (auto page = uint32_t(first / mtl::HistoryPageBytes); page <= (first + block_bytes - 1u) / mtl::HistoryPageBytes; ++page) entry.Marks.Mark(page);
    }
}

std::span<const uint32_t> PageFootprint::Collect(Entry &entry) {
    entry.Pages = entry.Marks.Ascending();
    return entry.Pages;
}

std::span<const uint32_t> PageFootprint::Pages(const mtl::Buffer &buffer) {
    const auto found = std::ranges::find(Entries, &buffer, &Entry::Buffer);
    return found == Entries.end() ? std::span<const uint32_t>{} : Collect(*found);
}

void PageFootprint::CaptureWrites() {
    for (auto &entry : Entries) entry.Buffer->CaptureWritePages(Collect(entry));
}
