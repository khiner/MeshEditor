#include "metal/Bindless.h"
#include "metal/AutoreleaseScope.h"

#include "metal/MetalCpp.h"

#include <format>

namespace mtl {
BindlessSet::~BindlessSet() { AutoreleaseScope::Release(ArgumentBuffer); }
BindlessSet::BindlessSet(const BindlessSet &) = default;
BindlessSet::BindlessSet(BindlessSet &&) noexcept = default;

BindlessSet::BindlessSet(const Context &ctx) : Ctx(ctx) {
    const AutoreleaseScope pool;
    ArgumentBuffer = NS::TransferPtr(ctx.Device->newBuffer(BindlessTableSize, MTL::ResourceStorageModeShared));
    if (!ArgumentBuffer) throw std::runtime_error("Failed to allocate the bindless argument buffer.");
    std::memset(ArgumentBuffer->contents(), 0, BindlessTableSize);
    ctx.AddResident(ArgumentBuffer.get());
}

namespace {
constexpr uint32_t SamplerCapacity = SlotCapacity(BindKind::Sampler);

// The allocator's lowest free index when it is below `end`, or InvalidSlot with nothing allocated.
uint32_t TryTake(RangeAllocator &allocator, uint32_t end) {
    RangeAllocator::Transaction transaction{allocator};
    const auto index = allocator.Allocate(1).Offset;
    if (index >= end) return InvalidSlot;
    transaction.Commit();
    return index;
}
} // namespace

// Lowest-free allocation keeps scene replay byte-identical regardless of release order.
uint32_t BindlessSet::Allocate(SlotType type) {
    const auto slot = TryAllocate(type);
    if (slot == InvalidSlot) {
        throw std::runtime_error(std::format("Ran out of '{}' bindless slots ({})", BindingDefs[size_t(type)].Name, SlotCapacity(BindingDefs[size_t(type)].Kind)));
    }
    return slot;
}
uint32_t BindlessSet::TryAllocate(SlotType type) {
    auto &allocator = Allocators[size_t(type)];
    if (type != SlotType::Sampler) return TryTake(allocator, SlotCapacity(BindingDefs[size_t(type)].Kind));
    const auto index = TryTake(FarSamplers, SamplerCapacity - allocator.HighWaterMark());
    return index == InvalidSlot ? InvalidSlot : SamplerCapacity - 1u - index;
}
uint32_t BindlessSet::AllocateRecordedSampler() {
    const auto slot = TryTake(Allocators[size_t(SlotType::Sampler)], SamplerCapacity - FarSamplers.HighWaterMark());
    if (slot == InvalidSlot) throw std::runtime_error(std::format("Ran out of 'Sampler' bindless slots ({})", SamplerCapacity));
    return slot;
}
bool BindlessSet::ReserveRecordedSampler(uint32_t slot) {
    return slot < SamplerCapacity - FarSamplers.HighWaterMark() && Allocators[size_t(SlotType::Sampler)].Reserve({slot, 1});
}
void BindlessSet::Release(TypedSlot slot) {
    // The recorded sampler slots end at their allocator's high-water mark, and the far-end slots begin past it.
    if (slot.Type == SlotType::Sampler && slot.Slot >= Allocators[size_t(slot.Type)].HighWaterMark()) FarSamplers.Free({SamplerCapacity - 1u - slot.Slot, 1});
    else Allocators[size_t(slot.Type)].Free({slot.Slot, 1});
}

size_t BindlessSet::EntryOffset(SlotType type, uint32_t slot) const {
    return BindlessOffset(type) + size_t(slot) * SlotStride(BindingDefs[size_t(type)].Kind);
}

uint64_t *BindlessSet::EntryAt(SlotType type, uint32_t slot) const {
    return reinterpret_cast<uint64_t *>(static_cast<std::byte *>(ArgumentBuffer->contents()) + EntryOffset(type, slot));
}

void BindlessSet::SetBuffer(TypedSlot slot, MTL::Buffer *buffer, uint64_t offset) {
    const auto kind = BindingDefs[size_t(slot.Type)].Kind;
    if (kind == BindKind::Uniform || kind == BindKind::UniformDynamic) return;
    if (!buffer) {
        *EntryAt(slot.Type, slot.Slot) = 0;
        return;
    }
    *EntryAt(slot.Type, slot.Slot) = buffer->gpuAddress() + offset;
    Ctx.AddResident(buffer);
}

void BindlessSet::SetTexture(uint32_t slot, MTL::Texture *texture) {
    *EntryAt(SlotType::Image, slot) = texture ? texture->gpuResourceID()._impl : 0;
    if (texture) Ctx.AddResident(texture);
}

void BindlessSet::SetSampler(TypedSlot slot, MTL::Texture *texture, MTL::SamplerState *sampler) {
    auto *entry = EntryAt(slot.Type, slot.Slot);
    entry[0] = texture ? texture->gpuResourceID()._impl : 0;
    entry[1] = sampler ? sampler->gpuResourceID()._impl : 0;
    if (texture) Ctx.AddResident(texture);
}

void BindlessSet::Clear(TypedSlot slot) {
    const auto stride = SlotStride(BindingDefs[size_t(slot.Type)].Kind);
    if (stride == 0) return;
    std::memset(EntryAt(slot.Type, slot.Slot), 0, stride);
}
} // namespace mtl
