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
// The texture table maps pages as slots past its end are allocated, at an address that stays fixed.
struct BindlessSet {
    explicit BindlessSet(const Context &);
    ~BindlessSet();
    BindlessSet(const BindlessSet &);
    BindlessSet(BindlessSet &&) noexcept;

    // The lowest free slot of the type.
    uint32_t Allocate(SlotType);
    uint32_t TryAllocate(SlotType); // InvalidSlot on capacity exhaustion, and no reservation remains.
    // Re-acquires a slot that restored state holds, or returns false for one already held.
    bool Reserve(TypedSlot);
    void Release(TypedSlot);
    // Releases every slot of the type.
    void Clear(SlotType);

    void SetBuffer(uint32_t slot, MTL::Buffer *, uint64_t offset = 0);
    void SetTexture(uint32_t slot, MTL::Texture *);
    // Sets the texture slot's views without and with sRGB decoding, where a null view reads no texture.
    void SetTextureViews(uint32_t slot, MTL::Texture *linear, MTL::Texture *srgb);
    void SetSampler(TypedSlot, MTL::Texture *, MTL::SamplerState *);
    // Sets the sampler of the packed sampling state.
    void SetSamplerState(uint32_t sampling, MTL::SamplerState *);

    MTL::Buffer *Table() const { return ArgumentBuffer.get(); }

private:
    ::BindlessSet &Entries() const;
    // Maps the texture table's pages through the slot.
    void Cover(TypedSlot);

    const Context &Ctx;
    NS::SharedPtr<MTL::Buffer> ArgumentBuffer;
    std::shared_ptr<SparseBuffer> TextureTable;
    std::array<RangeAllocator, SlotTypeCount> Allocators;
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
