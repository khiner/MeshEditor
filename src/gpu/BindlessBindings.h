#pragma once

#include "gpu/Types.h"

// The arrays of the bindless set.
enum class SlotType : uint8_t {
    Image,
    Sampler,
    CubeSampler,
    Buffer,
    Count
};
GPU_CONSTANT uint32_t SlotTypeCount = uint32_t(SlotType::Count);

// Shared capacities keep CPU and GPU slot indices identical.
// A registry holds about 190 buffers whatever its scene, since arena-backed resources do not scale with scene size, and a set holds the buffers of each registry that borrows it.
constexpr uint32_t SlotCapacity(SlotType type) { return type == SlotType::Buffer ? 512 : 1024; }

GPU_CONSTANT uint32_t BufferIndex_Bindless = 0;
GPU_CONSTANT uint32_t BufferIndex_PushConstants = 1;
GPU_CONSTANT uint32_t BufferIndex_SceneView = 2;
GPU_CONSTANT uint32_t BufferIndex_ViewportTheme = 3;
GPU_CONSTANT uint32_t BufferIndex_WorkspaceLights = 4;
// A driver's program table.
GPU_CONSTANT uint32_t BufferIndex_Programs = 5;
// A pipeline's intersection function table.
GPU_CONSTANT uint32_t BufferIndex_Intersections = 15;

#ifdef __METAL_VERSION__
struct BindlessSampler2D {
    texture2d<float> Texture;
    sampler Sampler;
};
struct BindlessSamplerCube {
    texturecube<float> Texture;
    sampler Sampler;
};
using BindlessBufferRef = device const uchar *;
#else
// The CPU writes 8-byte GPU resource ids and addresses into each entry.
struct BindlessSampler2D {
    uint64_t Texture, Sampler;
};
struct BindlessSamplerCube {
    uint64_t Texture, Sampler;
};
using BindlessBufferRef = uint64_t;
#endif

// Tier-2 argument buffer.
// Members follow SlotType order.
// The table uses device address space because it exceeds constant-space limits and contains device addresses.
// Image-writing shaders instantiate the same layout with a writable image type.
template<typename ImageT> struct BindlessSetT {
    GpuArray<ImageT, SlotCapacity(SlotType::Image)> Image;
    GpuArray<BindlessSampler2D, SlotCapacity(SlotType::Sampler)> Sampler;
    GpuArray<BindlessSamplerCube, SlotCapacity(SlotType::CubeSampler)> CubeSampler;
    GpuArray<BindlessBufferRef, SlotCapacity(SlotType::Buffer)> Buffer;
};

#ifdef __METAL_VERSION__
using BindlessSet = BindlessSetT<texture2d<float, access::read>>;
using BindlessSetImageWrite = BindlessSetT<texture2d<float, access::write>>;

// A buffer slot's bytes as elements of T.
// Writable slots cast away the table's const view.
#define BindlessBuffer(T, set, slot) reinterpret_cast<device const T *>((set).Buffer[(slot)])
#define BindlessBufferMutable(T, set, slot) reinterpret_cast<device T *>(const_cast<device uchar *>((set).Buffer[(slot)]))
#else
using BindlessSet = BindlessSetT<uint64_t>;
#endif
// Each language sizes the table from its own entry types, so the two layouts agree.
static_assert(sizeof(BindlessSet) == 8u * (SlotCapacity(SlotType::Image) + SlotCapacity(SlotType::Buffer)) + 16u * (SlotCapacity(SlotType::Sampler) + SlotCapacity(SlotType::CubeSampler)), "BindlessSet size");
