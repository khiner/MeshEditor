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
// Tier-2 argument buffer matching shader BindlessSet with all references resident on the queue.
// Map new texture table pages at a fixed base address as slots grow.
struct BindlessSet {
    explicit BindlessSet(const Context &);
    ~BindlessSet();
    BindlessSet(const BindlessSet &);
    BindlessSet(BindlessSet &&) noexcept;

    uint32_t Allocate(SlotType);
    uint32_t TryAllocate(SlotType); // InvalidSlot on capacity exhaustion, and no reservation remains.
    // Restore a slot or return false if already allocated.
    bool Reserve(TypedSlot);
    void Release(TypedSlot);
    void Clear(SlotType);

    void SetBuffer(uint32_t slot, MTL::Buffer *, uint64_t offset = 0);
    void SetTexture(uint32_t slot, MTL::Texture *);
    // Bind raw and sRGB views or null for a missing texture.
    void SetTextureViews(uint32_t slot, MTL::Texture *linear, MTL::Texture *srgb);
    void SetSampler(TypedSlot, MTL::Texture *, MTL::SamplerState *);
    void SetSamplerState(uint32_t sampling, MTL::SamplerState *);

    MTL::Buffer *Table() const { return ArgumentBuffer.get(); }

private:
    ::BindlessSet &Entries() const;
    void Cover(TypedSlot);

    const Context &Ctx;
    NS::SharedPtr<MTL::Buffer> ArgumentBuffer;
    std::shared_ptr<SparseBuffer> TextureTable;
    std::array<RangeAllocator, SlotTypeCount> Allocators;
};

// Release slots together on destruction and transfer ownership on move.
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
