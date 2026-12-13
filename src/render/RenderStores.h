#pragma once
#include "mesh/MeshComponents.h"
#include "state/Entity.h"
#include "state/Registry.h"
namespace mtl {
struct Context;
struct BufferContext;
} // namespace mtl
// Borrow material records, textures, environments and sampler anisotropy read-only from the shading owner.
// Allocate through the owner's buffer context to reclaim all shared bindless slots in one context.
// Its meshes store the owner's material record indices, and index 0 is the default record.
struct ShadingOwner {
    const state::Registry &R;
};
bool OwnsShading(const state::Registry &);
// Return the shading owner or the registry itself.
const state::Registry &ShadingRegistry(const state::Registry &);

void InitRenderStoreContext(state::Registry &, const mtl::Context &, state::Registry *shading_owner);
void RegisterRenderStoreHandlers(state::Registry &);
// Call fn(first, ri) per drawing node with the first placement entity and its render instance.
// Use consecutive slots in placement order from that instance's slot.
void ForEachDrawingNode(const state::Registry &r, const state::Block &block, auto &&fn) {
    for (uint32_t k = 0; k < block.Bases.size(); ++k) {
        const auto first = r.BlockEntity(block, k, 0);
        if (const auto *ri = r.try_get<const RenderInstance>(first)) fn(first, *ri);
    }
}
// Remove instances and release slots without notifications during block destruction.
void ReleaseBlockSlots(state::Registry &, const state::Block &);
mtl::BufferContext &InitRenderStores(state::Registry &);
void DeinitTextureStores(state::Registry &);
void DeinitRenderStores(state::Registry &);
