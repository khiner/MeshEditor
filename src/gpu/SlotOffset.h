#pragma once

#include "gpu/Types.h"

struct SlotOffset {
    uint32_t Slot DEFAULT(InvalidSlot);
    uint32_t Offset DEFAULT();
};

GPU_CONSTANT uint32_t JobTileThreads = 256u;
// Prefix ascending first tile indices with the job count.
struct JobTablePushConstants {
    SlotOffset Jobs DEFAULT(), Tiles DEFAULT();
    uint32_t Parameter DEFAULT();
};
// Bind jobs after the bindless set and driver program table.
GPU_CONSTANT uint32_t BufferIndex_Jobs = 6u;

#ifdef __METAL_VERSION__
#define JOB_TABLE_ARGS(Job) uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], device const BindlessSet &b [[buffer(BufferIndex_Bindless)]], constant JobTablePushConstants &table [[buffer(BufferIndex_PushConstants)]], constant Job *jobs [[buffer(BufferIndex_Jobs)]]
// Use threadgroup x for the tile and z for the layer.
#define JOB_TABLE_LAYERED_ARGS(Job) uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], device const BindlessSet &b [[buffer(BufferIndex_Bindless)]], constant JobTablePushConstants &table [[buffer(BufferIndex_PushConstants)]], constant Job *jobs [[buffer(BufferIndex_Jobs)]]
#define JOB_TILE(job) \
    uint tile;        \
    constant auto &job = TileJobOf(jobs, b, table, group, tile)
#define JOB_TILE_THREAD(job, index, width) \
    JOB_TILE(job);                         \
    const uint index = tile * (width) + lane
#define JOB_THREAD(job, index) JOB_TILE_THREAD(job, index, JobTileThreads)
#endif
