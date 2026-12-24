#pragma once

#include "gpu/MeshElementBlock.h"
#include "metal/BufferArena.h"

// A mesh's elements of one domain, in units of element blocks.
// The blocks in use end with the last live element.
struct MeshElements {
    ArenaRange Blocks{};
    uint32_t Count{}; // Live elements
    uint32_t Revision{}; // Advances when elements are added or removed
    explicit operator bool() const { return Blocks.Capacity != 0u; }
};

// Store each mesh's elements in one range at its base plus the element's handle.
// `Live` owns the allocation in blocks, and every other array of the domain mirrors it.
template<typename T, uint32_t Size = MeshElementBlockSize>
struct ElementArena : BufferArena<T> {
    static constexpr uint32_t BlockSize = Size, WordSlots = std::min(Size, 32u), BlockWords = Size / WordSlots;
    using LiveBlock = std::array<uint32_t, BlockWords>;
    using BlockMask = std::pair<uint32_t, LiveBlock>;
    using BufferArena<T>::Get, BufferArena<T>::GetMutable, BufferArena<T>::Slotted;

    explicit ElementArena(mtl::BufferContext &ctx) : BufferArena<T>(ctx), Live(ctx), Before(ctx) {}

    static uint32_t BlockCount(uint32_t count) { return count / BlockSize + uint32_t(count % BlockSize != 0u); }
    static uint32_t Base(const MeshElements &range) { return range.Blocks.Values.Offset * BlockSize; }
    static uint32_t HandleBound(const MeshElements &range) { return range.Blocks.Values.Count * BlockSize; }
    // Each word holds the live bits of WordSlots handles from handle zero on.
    std::span<const uint32_t> LiveWords(const MeshElements &range) const {
        const auto blocks = range.Blocks.Values;
        return Live.Buffer.template GetSpan<uint32_t>({blocks.Offset * BlockWords, blocks.Count * BlockWords});
    }
    std::span<const LiveBlock> LiveBlocks(const MeshElements &range) const { return Live.Get(range.Blocks.Values); }
    // Return one past the last live handle, or zero without one.
    uint32_t LiveBound(const MeshElements &range) const {
        const auto words = LiveWords(range);
        for (auto w = uint32_t(words.size()); w-- > 0u;) {
            if (words[w]) return w * WordSlots + uint32_t(std::bit_width(words[w]));
        }
        return 0u;
    }
    bool Contains(const MeshElements &range, ElementHandle handle) const {
        return handle.Value < HandleBound(range) && (LiveWords(range)[handle.Value / WordSlots] >> (handle.Value % WordSlots) & 1u);
    }
    // Visit live handles and their addresses in ascending order.
    void ForEach(const MeshElements &range, auto &&visit) const {
        const auto words = LiveWords(range);
        const auto base = Base(range);
        for (uint32_t w = 0u; w < words.size(); ++w) {
            for (auto bits = words[w]; bits; bits &= bits - 1u) {
                const auto handle = w * WordSlots + uint32_t(std::countr_zero(bits));
                visit(ElementHandle{handle}, base + handle);
            }
        }
    }
    // Return the addresses of a mesh whose live handles are consecutive from zero.
    Range Dense(const MeshElements &range) const {
        if (LiveBound(range) != range.Count) throw std::invalid_argument("Dead elements interrupt a dense view.");
        return {Base(range), range.Count};
    }
    std::span<const T> Get(const std::same_as<MeshElements> auto &range) const { return Get(Dense(range)); }
    std::span<T> GetMutable(const std::same_as<MeshElements> auto &range) { return GetMutable(Dense(range)); }
    SlottedRange Slotted(const std::same_as<MeshElements> auto &range) const { return Slotted(Dense(range)); }

    // Return the first of `count` consecutive dead handles from `first` on, counting every handle past the blocks in use as dead.
    uint32_t FindFree(const MeshElements &range, uint32_t count, uint32_t first = 0u) const {
        const auto words = LiveWords(range);
        const auto before = Before.Get(range.Blocks.Values);
        const auto bound = HandleBound(range);
        auto start = first;
        for (auto h = first; h < bound;) {
            const auto block = h / BlockSize, slot = h % WordSlots;
            if (h % BlockSize == 0u && (block + 1u < before.size() ? before[block + 1u] : range.Count) - before[block] == BlockSize) {
                start = h += BlockSize;
                continue;
            }
            const auto bits = words[h / WordSlots] >> slot;
            const auto run = std::min(WordSlots - slot, uint32_t(bits & 1u ? std::countr_one(bits) : std::countr_zero(bits)));
            h += run;
            if (bits & 1u) start = h;
            else if (h - start >= count) return start;
        }
        return start;
    }
    // Set or clear the live bits of consecutive handles in the blocks in use.
    void SetLive(MeshElements &range, Range handles, bool live) {
        const auto first = handles.Offset / BlockSize, end = handles.Offset + handles.Count;
        const Range blocks{first, BlockCount(end) - first};
        const auto words = Live.Buffer.template GetMutableSpan<uint32_t>({(range.Blocks.Values.Offset + first) * BlockWords, blocks.Count * BlockWords});
        for (auto h = handles.Offset; h < end;) {
            const auto slot = h % WordSlots, count = std::min(WordSlots - slot, end - h);
            const auto mask = (count == 32u ? ~0u : (1u << count) - 1u) << slot;
            auto &word = words[(h - first * BlockSize) / WordSlots];
            word = live ? word | mask : word & ~mask;
            h += count;
        }
        Recount(range, blocks);
    }
    // Clear the masked live bits of ascending blocks.
    void Erase(MeshElements &range, std::span<const BlockMask> masks) {
        if (masks.empty()) return;
        const auto first = masks.front().first;
        ForEachIndexRun(masks, [&](size_t at, size_t count) {
            const auto blocks = Live.GetMutable({range.Blocks.Values.Offset + masks[at].first, uint32_t(count)});
            for (size_t i = 0u; i < count; ++i) {
                for (uint32_t w = 0u; w < BlockWords; ++w) blocks[i][w] &= ~masks[at + i].second[w];
            } }, &BlockMask::first);
        Recount(range, {first, masks.back().first + 1u - first});
    }
    // Update the live counts after live bits change in `changed`, and end the blocks in use at the last live element.
    void Recount(MeshElements &range, Range changed) {
        auto &used = range.Blocks.Values;
        const auto live = LiveBlocks(range);
        const auto before = Before.GetMutable({used.Offset + changed.Offset, used.Count - changed.Offset});
        const auto held = changed.Count < before.size() ? before[changed.Count] : range.Count;
        auto total = before[0];
        for (uint32_t b = 0u; b < changed.Count; ++b) {
            before[b] = total;
            for (const auto word : live[changed.Offset + b]) total += uint32_t(std::popcount(word));
        }
        const auto gain = total - held;
        for (auto &count : before.subspan(changed.Count)) count += gain;
        range.Count += gain;
        ++range.Revision;
        used.Count = BlockCount(LiveBound(range));
    }
    // Count the live handles below `handle`.
    uint32_t Ordinal(const MeshElements &range, ElementHandle handle) const {
        const auto words = LiveWords(range);
        const auto block = handle.Value / BlockSize, word = handle.Value / WordSlots;
        auto ordinal = Before.Get(range.Blocks.Values)[block];
        for (auto w = block * BlockWords; w < word; ++w) ordinal += uint32_t(std::popcount(words[w]));
        return ordinal + uint32_t(std::popcount(words[word] & ((1u << handle.Value % WordSlots) - 1u)));
    }

    void PlanAdditional(uint32_t count) { PlannedBlocks += BlockCount(count); }

    BufferArena<LiveBlock> Live;
    BufferArena<uint32_t> Before; // Live elements in the range's earlier blocks
    uint32_t PlannedBlocks{};
};
