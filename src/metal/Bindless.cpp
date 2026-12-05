#include "metal/Bindless.h"
#include "metal/AutoreleaseScope.h"
#include "metal/SparseBuffer.h"

#include "metal/MetalCpp.h"

#include <bit>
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
    TextureTable = std::make_shared<SparseBuffer>(ctx, uint64_t(SlotCapacity(SlotType::Texture)) * sizeof(BindlessTexture));
    TextureTable->Reserve(PhysicalPageBytes);
    Entries().Texture = TextureTable->Gpu->gpuAddress();
}

namespace {
constexpr std::array<std::string_view, SlotTypeCount> SlotTypeNames{"Image", "Texture", "Sampler", "CubeSampler", "Buffer"};
} // namespace

// Lowest-free allocation keeps scene replay byte-identical regardless of release order.
uint32_t BindlessSet::Allocate(SlotType type) {
    const auto slot = TryAllocate(type);
    if (slot == InvalidSlot) throw std::runtime_error(std::format("Ran out of '{}' bindless slots ({})", SlotTypeNames[size_t(type)], SlotCapacity(type)));
    return slot;
}
uint32_t BindlessSet::TryAllocate(SlotType type) {
    auto &allocator = Allocators[size_t(type)];
    RangeAllocator::Transaction transaction{allocator};
    const auto index = allocator.Allocate(1).Offset;
    if (index >= SlotCapacity(type)) return InvalidSlot;
    transaction.Commit();
    Cover({type, index});
    return index;
}
bool BindlessSet::Reserve(TypedSlot slot) {
    if (slot.Slot >= SlotCapacity(slot.Type) || !Allocators[size_t(slot.Type)].Reserve({slot.Slot, 1})) return false;
    Cover(slot);
    return true;
}
void BindlessSet::Cover(TypedSlot slot) {
    const auto end = (uint64_t(slot.Slot) + 1u) * sizeof(BindlessTexture);
    if (slot.Type == SlotType::Texture && end > TextureTable->ResidentBytes) TextureTable->Reserve(std::bit_ceil(end));
}
void BindlessSet::Release(TypedSlot slot) { Allocators[size_t(slot.Type)].Free({slot.Slot, 1}); }
void BindlessSet::Clear(SlotType type) { Allocators[size_t(type)].Reset(); }

::BindlessSet &BindlessSet::Entries() const { return *static_cast<::BindlessSet *>(ArgumentBuffer->contents()); }

void BindlessSet::SetBuffer(uint32_t slot, MTL::Buffer *buffer, uint64_t offset) {
    Entries().Buffer[slot] = buffer ? buffer->gpuAddress() + offset : 0;
    if (buffer) Ctx.AddResident(buffer);
}

void BindlessSet::SetTexture(uint32_t slot, MTL::Texture *texture) {
    Entries().Image[slot] = texture ? texture->gpuResourceID()._impl : 0;
    if (texture) Ctx.AddResident(texture);
}

void BindlessSet::SetTextureViews(uint32_t slot, MTL::Texture *linear, MTL::Texture *srgb) {
    reinterpret_cast<BindlessTexture *>(TextureTable->Contents().data())[slot] = {linear ? linear->gpuResourceID()._impl : 0, srgb ? srgb->gpuResourceID()._impl : 0};
    if (linear) Ctx.AddResident(linear);
    if (srgb) Ctx.AddResident(srgb);
}

void BindlessSet::SetSamplerState(uint32_t sampling, MTL::SamplerState *sampler) { Entries().Samplers[sampling] = sampler->gpuResourceID()._impl; }

void BindlessSet::SetSampler(TypedSlot slot, MTL::Texture *texture, MTL::SamplerState *sampler) {
    const uint64_t texture_id = texture ? texture->gpuResourceID()._impl : 0, sampler_id = sampler ? sampler->gpuResourceID()._impl : 0;
    if (slot.Type == SlotType::CubeSampler) Entries().CubeSampler[slot.Slot] = {texture_id, sampler_id};
    else Entries().Sampler[slot.Slot] = {texture_id, sampler_id};
    if (texture) Ctx.AddResident(texture);
}
} // namespace mtl
