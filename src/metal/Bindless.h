#pragma once

#include "RangeAllocator.h"
#include "metal/MetalContext.h"
#include "metal/MetalSchema.h"
#include "metal/Slots.h"

namespace MTL {
class Buffer;
class Texture;
class SamplerState;
} // namespace MTL

namespace mtl {
// Tier-2 argument buffer mirroring the shader BindlessSet.
// Every resource it references is resident on the queue.
struct BindlessSet {
    explicit BindlessSet(const Context &);
    ~BindlessSet();
    BindlessSet(const BindlessSet &);
    BindlessSet(BindlessSet &&) noexcept;

    // A sampler slot comes from the far end of its array, which leaves the low end to the recorded sampler slots.
    uint32_t Allocate(SlotType);
    uint32_t TryAllocate(SlotType); // InvalidSlot on capacity exhaustion, and no reservation remains.
    // A sampler slot whose number the caller records in restorable state, the lowest free one among the recorded slots.
    // Recorded numbers therefore depend on the recorded slots alone.
    uint32_t AllocateRecordedSampler();
    // Re-acquires a recorded sampler slot that restored state holds, or returns false for one already held.
    bool ReserveRecordedSampler(uint32_t slot);
    void Release(TypedSlot);

    void SetBuffer(TypedSlot, MTL::Buffer *, uint64_t offset = 0);
    void SetTexture(uint32_t slot, MTL::Texture *);
    void SetSampler(TypedSlot, MTL::Texture *, MTL::SamplerState *);
    void Clear(TypedSlot);

    MTL::Buffer *Table() const { return ArgumentBuffer.get(); }

private:
    size_t EntryOffset(SlotType, uint32_t slot) const;
    uint64_t *EntryAt(SlotType, uint32_t slot) const;

    const Context &Ctx;
    NS::SharedPtr<MTL::Buffer> ArgumentBuffer;
    std::array<RangeAllocator, SlotTypeCount> Allocators;
    // Index k is sampler slot capacity - 1 - k, and the two ends never meet.
    RangeAllocator FarSamplers;
};

// Slots allocated from one set and released together when the owner goes away.
// A move hands the slots to the destination.
struct SlotOwner {
    explicit SlotOwner(BindlessSet &slots) : Slots(&slots) {}
    SlotOwner(SlotOwner &&other) noexcept : Slots(other.Slots), Owned(std::exchange(other.Owned, {})) {}
    SlotOwner &operator=(SlotOwner &&other) noexcept {
        if (this != &other) {
            Release();
            Slots = other.Slots;
            Owned = std::exchange(other.Owned, {});
        }
        return *this;
    }
    ~SlotOwner() { Release(); }

    uint32_t Allocate(SlotType type) {
        const auto slot = Slots->Allocate(type);
        Owned.push_back({type, slot});
        return slot;
    }

    BindlessSet *Slots;
    std::vector<TypedSlot> Owned;

private:
    void Release() {
        for (const auto slot : Owned) Slots->Release(slot);
        Owned.clear();
    }
};
} // namespace mtl
