#pragma once

#include "gpu/TextureInfo.h"

enum class SlotType : uint8_t {
    Image,
    Texture, // Document image views in raw, then sRGB-decoded order
    Sampler,
    CubeSampler,
    Buffer,
    Count
};
GPU_CONSTANT uint32_t SlotTypeCount = uint32_t(SlotType::Count);

// Shared capacities keep CPU and GPU slot indices identical.
// Each registry sharing a set uses about 190 buffers regardless of scene size.
// The document image table can grow to Metal's view limit minus the application's own textures.
constexpr uint32_t SlotCapacity(SlotType type) { return type == SlotType::Buffer ? 512 : type == SlotType::Texture ? 200000 :
                                                                                                                     1024; }

GPU_CONSTANT uint32_t BufferIndex_Bindless = 0;
GPU_CONSTANT uint32_t BufferIndex_PushConstants = 1;
GPU_CONSTANT uint32_t BufferIndex_SceneView = 2;
GPU_CONSTANT uint32_t BufferIndex_ViewportTheme = 3;
GPU_CONSTANT uint32_t BufferIndex_WorkspaceLights = 4;
GPU_CONSTANT uint32_t BufferIndex_Programs = 5;
GPU_CONSTANT uint32_t BufferIndex_BoundaryPrograms = 14;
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
struct BindlessTexture {
    array<texture2d<float>, 2> Views;
};
using BindlessSamplerRef = sampler;
using BindlessBufferRef = device const uchar *;
using BindlessTextureTable = device const BindlessTexture *;
#else
// The CPU writes 8-byte GPU resource ids and addresses into each entry.
struct BindlessSampler2D {
    uint64_t Texture, Sampler;
};
struct BindlessSamplerCube {
    uint64_t Texture, Sampler;
};
struct BindlessTexture {
    std::array<uint64_t, 2> Views;
};
using BindlessSamplerRef = uint64_t;
using BindlessBufferRef = uint64_t;
using BindlessTextureTable = uint64_t;
#endif

// The Tier 2 argument buffer follows SlotType order, then one sampler per sampling state.
// Use device space for the table because it contains device addresses and exceeds constant-space limits.
// Image-writing shaders instantiate the same layout with a writable image type.
template<typename ImageT> struct BindlessSetT {
    GpuArray<ImageT, SlotCapacity(SlotType::Image)> Image;
    BindlessTextureTable Texture; // Address of the variable-length document image table
    GpuArray<BindlessSampler2D, SlotCapacity(SlotType::Sampler)> Sampler;
    GpuArray<BindlessSamplerCube, SlotCapacity(SlotType::CubeSampler)> CubeSampler;
    GpuArray<BindlessBufferRef, SlotCapacity(SlotType::Buffer)> Buffer;
    GpuArray<BindlessSamplerRef, SamplerStates> Samplers;
};

#ifdef __METAL_VERSION__
using BindlessSet = BindlessSetT<texture2d<float, access::read>>;
using BindlessSetImageWrite = BindlessSetT<texture2d<float, access::write>>;

// Writable slots cast away the table's const view.
#define BindlessBuffer(T, set, slot) reinterpret_cast<device const T *>((set).Buffer[(slot)])
#define BindlessBufferMutable(T, set, slot) reinterpret_cast<device T *>(const_cast<device uchar *>((set).Buffer[(slot)]))
#else
using BindlessSet = BindlessSetT<uint64_t>;
#endif
// Match CPU and GPU table layouts using native entry sizes.
static_assert(sizeof(BindlessSet) == 8u * (SlotCapacity(SlotType::Image) + 1u + SlotCapacity(SlotType::Buffer) + SamplerStates) + 16u * (SlotCapacity(SlotType::Sampler) + SlotCapacity(SlotType::CubeSampler)), "BindlessSet size");
