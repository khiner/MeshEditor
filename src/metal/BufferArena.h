#pragma once

#include "SlottedRange.h"
#include "metal/Buffer.h"

#include <stdexcept>

// An allocation of `Capacity` values with the first Values.Count in use.
struct ArenaRange {
    Range Values{};
    uint32_t Capacity{};
};

template<typename T>
struct BufferArena {
    explicit BufferArena(mtl::BufferContext &ctx, mtl::BufferLifetime lifetime = mtl::BufferLifetime::Canonical) : Buffer(ctx, 0, lifetime) {}

    void Track(store::History &history, const std::string &name, uint64_t page_bytes) {
        Buffer.Track(history, name + ".bytes", page_bytes);
        TrackAllocator(history, name);
    }
    // Runtime binding records restore allocation identity and rebuild their small descriptor from canonical addresses.
    void TrackAllocator(store::History &history, const std::string &name) { Tracked = TrackRecords(Allocator, history, name + ".alloc"); }

    void ReserveAdditional(uint64_t count) {
        if (count == 0) return;
        Buffer.Reserve(Buffer.UsedSize + count * sizeof(T));
    }
    // Batch allocation requests for one resize in CommitPlanned.
    void PlanAdditional(uint32_t count) { Planned += count; }
    void CommitPlanned() { ReserveAdditional(std::exchange(Planned, 0u)); }

    // Cover the same range as the master arena.
    void Mirror(Range range) {
        if (range.Count == 0) return;
        Buffer.SetUsedSize(std::max(Buffer.UsedSize, uint64_t(range.Offset + range.Count) * sizeof(T)));
    }

    Range Allocate(uint32_t count, uint64_t byte_limit = UINT64_MAX) {
        auto transaction = BeginAllocation();
        const auto range = Allocator.Allocate(count);
        if (range.Count == 0) return range;

        const uint64_t required_size = (uint64_t(range.Offset) + range.Count) * sizeof(T);
        if (required_size > byte_limit) throw std::length_error("Arena byte limit exceeded");
        Buffer.SetUsedSize(std::max(Buffer.UsedSize, required_size));
        transaction.Commit();
        return range;
    }

    Range Allocate(std::span<const T> values) {
        auto transaction = BeginAllocation();
        const auto range = Allocate(values.size());
        WriteRange(range.Offset, values);
        transaction.Commit();
        return range;
    }

    void Update(Range &range, std::span<const T> values) {
        if (values.size() == range.Count) {
            WriteRange(range.Offset, values);
            return;
        }
        auto transaction = BeginAllocation();
        const auto new_range = Allocator.Allocate(values.size());
        WriteRange(new_range.Offset, values);
        Allocator.Free(range);
        range = new_range;
        transaction.Commit();
    }

    // Cancellation frees all ranges and may retain capacity.
    // The journal contains allocator metadata only.
    auto BeginAllocation() { return RangeAllocator::Transaction{Allocator}; }

    // Return true on in-place extension by count into adjacent free storage.
    bool Extend(Range &range, uint32_t count) {
        auto transaction = BeginAllocation();
        if (!Allocator.Reserve({range.Offset + range.Count, count})) return false;
        range.Count += count;
        Buffer.SetUsedSize(std::max(Buffer.UsedSize, uint64_t(range.Offset + range.Count) * sizeof(T)));
        transaction.Commit();
        return true;
    }
    // Hold at least `count` values by extending in place, or by moving the first `used` values of the range to an allocation of at least twice their size.
    // Submit GPU writes to the range first. Return whether the allocation changed.
    bool Grow(Range &range, uint32_t used, uint32_t count) {
        if (count <= range.Count) return false;
        if (range.Count && Extend(range, count - range.Count)) return true;
        // Coalescing with adjacent free ranges guarantees that an overlapping fit starts at or before the released range.
        if (range.Count) Release(range);
        const auto moved = std::min(used, range.Count);
        const auto grown = Allocate(std::max(2u * moved, count));
        Buffer.Move(uint64_t(range.Offset) * sizeof(T), uint64_t(grown.Offset) * sizeof(T), uint64_t(moved) * sizeof(T));
        range = grown;
        return true;
    }
    // Return true if the exact range was available and allocated.
    bool Reserve(Range range) {
        auto transaction = BeginAllocation();
        if (!Allocator.Reserve(range)) return false;
        Buffer.SetUsedSize(std::max(Buffer.UsedSize, uint64_t(range.Offset + range.Count) * sizeof(T)));
        transaction.Commit();
        return true;
    }
    void Release(Range range) { Allocator.Free(range); }
    // Release adjacent ranges together.
    void Release(std::vector<Range> ranges) {
        Allocator.Free(std::move(ranges));
    }
    uint32_t HighWaterMark() const { return Allocator.HighWaterMark(); }

    void Shrink(Range &range, uint32_t used) {
        if (used >= range.Count) return;
        const Range tail{range.Offset + used, range.Count - used};
        Allocator.Free(tail);
        // Keep UsedSize equal to the highest allocated byte because reporting and binding use it.
        if (const uint64_t tail_end = uint64_t(tail.Offset + tail.Count) * sizeof(T); Buffer.UsedSize == tail_end) {
            Buffer.SetUsedSize(uint64_t(range.Offset + used) * sizeof(T));
        }
        range.Count = used;
    }

    std::span<const T> Get(Range range) const { return Buffer.GetSpan<T>(range); }
    std::span<T> GetMutable(Range range) { return Buffer.GetMutableSpan<T>(range); }
    // Capture pages before GPU writes even on fresh allocations that reuse pages pinned by older edit views.
    void CaptureWrite(Range range) const {
        if (range.Count) Buffer.CaptureWrite(uint64_t(range.Offset) * sizeof(T), uint64_t(range.Count) * sizeof(T));
    }

    Range Clone(Range src) { return src.Count > 0 ? Allocate(Get(src)) : Range{}; }

    SlottedRange Slotted(Range r) const { return {r, Buffer.Slot}; }

    void Reset() {
        Buffer.SetUsedSize(0);
        Allocator.Reset();
    }

    mtl::Buffer Buffer;

private:
    void WriteRange(uint32_t offset, std::span<const T> values) { Buffer.Update(BytesOf(values), offset * sizeof(T)); }

    RangeAllocator Allocator;
    RangeAllocator::TrackedRecords Tracked{nullptr, nullptr};
    uint32_t Planned{0};
};
