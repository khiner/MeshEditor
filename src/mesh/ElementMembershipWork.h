#pragma once
#include "gpu/ElementWorkSeedJob.h"
#include "mesh/ElementArena.h"
#include "render/ElementWorkOps.h"

namespace mtl {
struct ComputeChain;
} // namespace mtl

// Upload only block indices and evaluate live membership and optional selection on the GPU.
template<typename T>
ElementWorkSeedJob PrepareBlockMembershipWork(BufferArena<uint32_t> &storage, const ElementArena<T> &arena, const MeshElements &range, std::span<const uint32_t> blocks, ElementWork work, uint32_t mask_slot = InvalidSlot) {
    const auto ids = storage.Allocate(blocks);
    return {work, {storage.Buffer.Slot, ids.Offset}, ids.Count, arena.Base(range), arena.Live.Buffer.Slot, mask_slot};
}

template<typename T>
ElementWorkSeedJob PrepareElementMembershipWork(BufferArena<uint32_t> &storage, const ElementArena<T> &arena, const MeshElements &range) {
    const auto blocks = range.Blocks.Values.Count;
    return {AllocateElementWork(storage, arena.HandleBound(range), blocks), {}, blocks, arena.Base(range), arena.Live.Buffer.Slot};
}

void EncodeElementMembershipWork(state::Registry &, mtl::ComputeChain &, std::span<const ElementWorkSeedJob>);
