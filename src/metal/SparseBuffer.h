#pragma once

#include "metal/MetalContext.h"
#include "metal/PhysicalPages.h"

namespace MTL {
class Buffer;
class Heap;
class CommandBuffer;
} // namespace MTL

namespace mtl {
// CPU and GPU virtual ranges map the same placement-heap pages.
// Reserve the device limit on the CPU and at least FirstGpuAddressBytes on the GPU.
// On overflow, remap the same pages into a GPU range as large as the CPU range.
inline constexpr uint64_t FirstGpuAddressBytes = 1ull << 30;
struct SparseBuffer {
    SparseBuffer(const Context &, uint64_t virtual_bytes);
    // Map read-only clone pages at increasing logical indices without a CPU view and leave other pages unmapped.
    SparseBuffer(const std::shared_ptr<SparseBuffer> &source, std::span<const uint32_t> indices, std::span<const PhysicalPageRef> pages);
    ~SparseBuffer();
    SparseBuffer(const SparseBuffer &) = delete;
    SparseBuffer &operator=(const SparseBuffer &) = delete;

    void Reserve(uint64_t bytes);
    PhysicalPageRef RetainPage(uint64_t index) const;
    std::span<std::byte> Contents() const { return {reinterpret_cast<std::byte *>(CpuAddress), ResidentBytes}; }

    const Context &Ctx;
    NS::SharedPtr<MTL::Buffer> Gpu;
    uint64_t VirtualBytes{}, CpuAddress{}, ResidentBytes{}, CpuVirtualBytes{};
    // Retain unmapped addresses for reuse by future clones.
    std::vector<NS::SharedPtr<MTL::Buffer>> CloneAddresses;

private:
    std::vector<PhysicalPageRef> Pages;
    std::vector<uint32_t> CloneIndices; // The logical page of each clone page
    std::weak_ptr<SparseBuffer> CloneOf;
    void ReserveAddresses(uint64_t bytes);
    void MapCpu(uint64_t first, std::span<const PhysicalPageRef>);
    void MapGpu(uint64_t first, std::span<const PhysicalPageRef>);
};
} // namespace mtl
