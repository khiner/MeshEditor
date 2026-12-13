#pragma once

#include "gpu/Types.h"

#ifndef __METAL_VERSION__
#include <span>
#endif

// Element blocks use 256 slots for vertices, halfedges, edges, faces and triangles.
GPU_CONSTANT uint32_t MeshElementBlockSize = 256u;
GPU_CONSTANT uint32_t MeshElementBlockWords = MeshElementBlockSize / 32u;
// Use smaller blocks for the sparser render domains of clusters, cluster groups, LOD nodes, LOD members and primitives.
GPU_CONSTANT uint32_t RenderBlockSize = 8u;

// Local indexes this block in the owner set's table.
// Compute record-relative handles as Local × block size + slot, with one live bit per slot.
struct MeshElementBlock {
    uint32_t Owner DEFAULT(InvalidOffset);
    uint32_t Local DEFAULT(InvalidOffset);
    uint32_t Count DEFAULT();
    GpuArray<uint32_t, MeshElementBlockWords> Live DEFAULT();
};
static_assert(RenderBlockSize <= 32u, "A render block's live mask is one word");

#ifdef __METAL_VERSION__
inline bool SlotLive(device const MeshElementBlock &block, uint slot) { return (block.Live[slot / 32u] >> (slot % 32u)) & 1u; }
inline bool SlotLive(thread const MeshElementBlock &block, uint slot) { return (block.Live[slot / 32u] >> (slot % 32u)) & 1u; }
// Pass the first entry of the record's table range.
template<uint BlockSize, typename Table> inline uint Resolve(Table table, uint handle) {
    return table[handle / BlockSize] * BlockSize + handle % BlockSize;
}
#else
struct ElementHandle {
    uint32_t Value{InvalidOffset};
    auto operator<=>(const ElementHandle &) const = default;
};
// An arena address identifies a slot independently of its record.
// A default address refers to no element.
class ElementAddress {
public:
    ElementAddress() = default;
    template<uint32_t BlockSize> static ElementAddress InBlock(uint32_t block, uint32_t slot) { return ElementAddress{block * BlockSize + slot}; }
    static ElementAddress Stored(uint32_t value) { return ElementAddress{value}; }
    uint32_t Value() const { return Raw; }
    ElementAddress operator+(uint32_t offset) const { return ElementAddress{Raw + offset}; }
    auto operator<=>(const ElementAddress &) const = default;

private:
    explicit ElementAddress(uint32_t value) : Raw(value) {}
    uint32_t Raw{InvalidOffset};
};
template<uint32_t BlockSize> ElementAddress Resolve(std::span<const uint32_t> table, ElementHandle handle) {
    return ElementAddress::InBlock<BlockSize>(table[handle.Value / BlockSize], handle.Value % BlockSize);
}
#endif
