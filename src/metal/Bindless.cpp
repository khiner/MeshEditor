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
    ArgumentBuffer = NS::TransferPtr(ctx.Device->newBuffer(sizeof(::BindlessSet), MTL::ResourceStorageModeShared));
    if (!ArgumentBuffer) throw std::runtime_error("Failed to allocate the bindless argument buffer.");
    std::memset(ArgumentBuffer->contents(), 0, sizeof(::BindlessSet));
    ctx.AddResident(ArgumentBuffer.get());
}

namespace {
constexpr uint32_t SamplerCapacity = SlotCapacity(SlotType::Sampler);
constexpr std::array<std::string_view, SlotTypeCount> SlotTypeNames{"Image", "Sampler", "CubeSampler", "Buffer"};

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
    if (slot == InvalidSlot) throw std::runtime_error(std::format("Ran out of '{}' bindless slots ({})", SlotTypeNames[size_t(type)], SlotCapacity(type)));
    return slot;
}
uint32_t BindlessSet::TryAllocate(SlotType type) {
    auto &allocator = Allocators[size_t(type)];
    if (type != SlotType::Sampler) return TryTake(allocator, SlotCapacity(type));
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

::BindlessSet &BindlessSet::Entries() const { return *static_cast<::BindlessSet *>(ArgumentBuffer->contents()); }

void BindlessSet::SetBuffer(uint32_t slot, MTL::Buffer *buffer, uint64_t offset) {
    Entries().Buffer[slot] = buffer ? buffer->gpuAddress() + offset : 0;
    if (buffer) Ctx.AddResident(buffer);
}

void BindlessSet::SetTexture(uint32_t slot, MTL::Texture *texture) {
    Entries().Image[slot] = texture ? texture->gpuResourceID()._impl : 0;
    if (texture) Ctx.AddResident(texture);
}

void BindlessSet::SetSampler(TypedSlot slot, MTL::Texture *texture, MTL::SamplerState *sampler) {
    const uint64_t texture_id = texture ? texture->gpuResourceID()._impl : 0, sampler_id = sampler ? sampler->gpuResourceID()._impl : 0;
    if (slot.Type == SlotType::CubeSampler) Entries().CubeSampler[slot.Slot] = {texture_id, sampler_id};
    else Entries().Sampler[slot.Slot] = {texture_id, sampler_id};
    if (texture) Ctx.AddResident(texture);
}
} // namespace mtl
