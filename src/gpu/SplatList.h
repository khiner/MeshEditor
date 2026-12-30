#pragma once

#include "gpu/MeshletDrawPushConstants.h"

GPU_CONSTANT uint32_t SplatSortPasses = 4u; // Of four bits each
GPU_CONSTANT uint32_t SplatSortGroup = 256u;
GPU_CONSTANT uint32_t SplatProjectGroup = 64u;
GPU_CONSTANT uint32_t MeshletSplats = 16u; // Each visible cluster reserves this many entries of the list.
GPU_CONSTANT uint32_t CulledSplat = ~0u;

// A splat on screen, in pixels.
struct ProjectedSplat {
    vec2 Center, Major; // The longer axis, which reaches SplatExtent
    float Minor; // Length of the shorter axis
    float Distance; // From the camera to the center along the view direction
    uvec2 Color; // As half4
};

struct SplatListState {
    uint32_t FirstMeshlet, Entries;
    uint32_t Least, Most; // Of the sort values
    GpuArray<uint32_t, 3> ProjectGroups, EntryGroups, SplatGroups; // Dispatch arguments
    // Draw arguments. Splats is the instance count.
    uint32_t Corners, Splats, FirstCorner, FirstSplat;
    GpuArray<uint32_t, 16> Totals;
};

struct SplatPushConstants {
    MeshletDrawPushConstants Meshlets DEFAULT();
    uint32_t StateSlot DEFAULT(), SplatSlot DEFAULT();
    uint32_t ValueSlot DEFAULT(); // One sort value per entry, or CulledSplat
    uint32_t OrderSlot DEFAULT(), TemporarySlot DEFAULT(), HistogramSlot DEFAULT();
    uint32_t Capacity DEFAULT(); // In entries
    uint32_t Flags DEFAULT(); // The SplatFlags that all clouds in the view have
    uint32_t Pass DEFAULT();
    uint32_t PyramidSlot DEFAULT(InvalidSlot); // Depth pyramid of this view's surfaces, which drops the splats behind them
};
enum class SplatConstant : uint32_t {
    Distances,
    Split,
    Ids,
    Holdouts,
};
struct SplatResolvePushConstants {
    float Weight DEFAULT(1); // Of the current layer in the mean
    uint32_t Linear DEFAULT();
};
struct SplatBlendPushConstants {
    float Exposure DEFAULT(1);
    uint32_t ToneMap DEFAULT(), Back DEFAULT();
};
