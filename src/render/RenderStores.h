#pragma once
#include "mesh/MeshComponents.h"
#include "state/Entity.h"
#include "state/Registry.h"
namespace mtl {
struct Context;
struct BufferContext;
} // namespace mtl
// The registry whose materials a registry draws in place.
// The borrower holds no materials, textures or environments of its own: its slots for the material records, textures, environments and sampler anisotropy point at the owner's, which the owner alone writes.
// It allocates its buffers and targets in the owner's bindless set through the owner's buffer context, so one context reclaims every retired slot of the set.
// Its meshes store the owner's material record indices, and index 0 is the default record.
struct ShadingOwner {
    const state::Registry &R;
};
// Whether the registry maintains the shading resources it draws with.
bool OwnsShading(const state::Registry &);
// The registry whose materials the registry draws: its shading owner, or itself.
const state::Registry &ShadingRegistry(const state::Registry &);

// Creates the registry's bindless set, textures and environments, or borrows the owner's.
void InitRenderStoreContext(state::Registry &, const mtl::Context &, state::Registry *shading_owner);
void RegisterRenderStoreHandlers(state::Registry &);
// Calls `fn(first, ri)` for each drawing node of the block, with the node's entity at the first placement and its render instance.
// The entities of a drawing node hold one run of slots from that instance's slot, in placement order.
void ForEachDrawingNode(const state::Registry &r, const state::Block &block, auto &&fn) {
    for (uint32_t k = 0; k < block.Bases.size(); ++k) {
        const auto first = r.BlockEntity(block, k, 0);
        if (const auto *ri = r.try_get<const RenderInstance>(first)) fn(first, *ri);
    }
}
// Releases the instance slots of the block's entities and removes their render instances, which notifies nothing, since the block's destroy drops them.
void ReleaseBlockSlots(state::Registry &, const state::Block &);
// Creates the GPU buffers, and the material records with their default record unless borrowed.
mtl::BufferContext &InitRenderStores(state::Registry &);
void DeinitTextureStores(state::Registry &);
void DeinitRenderStores(state::Registry &);
