#pragma once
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
// Creates the GPU buffers, and the material records with their default record unless borrowed.
mtl::BufferContext &InitRenderStores(state::Registry &);
void DeinitTextureStores(state::Registry &);
void DeinitRenderStores(state::Registry &);
void DeinitRenderStoreContext(state::Registry &);
