#include "render/RenderStores.h"
#include "animation/MorphWeights.h"
#include "armature/ArmatureComponents.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshStores.h"
#include "metal/Gpu.h"
#include "object/PendingSync.h"
#include "render/GpuBuffers.h"
#include "render/GpuSceneState.h"
#include "render/Image.h"
#include "render/MaterialComponents.h"
#include "render/Textures.h"
#include "state/Registry.h"
#include "viewport/ViewportDisplay.h"

bool OwnsShading(const state::Registry &r) { return !r.Resources.find<ShadingOwner>(); }
const state::Registry &ShadingRegistry(const state::Registry &r) {
    const auto *lent = r.Resources.find<ShadingOwner>();
    return lent ? lent->R : r;
}

void InitRenderStoreContext(state::Registry &r, const mtl::Context &ctx, state::Registry *shading_owner) {
    if (shading_owner) {
        const auto &owner = shading_owner->Resources;
        r.Resources.emplace<ShadingOwner>(*shading_owner);
        r.Resources.borrow(owner.get<mtl::BindlessSet>());
        r.Resources.borrow(owner.get<mtl::BufferContext>());
        r.Resources.borrow(owner.get<ActiveSamplerAnisotropy>());
        r.Resources.borrow(owner.get<TextureStore>());
        r.Resources.borrow(owner.get<EnvironmentStore>());
        r.Resources.borrow(owner.get<MaterialRecords>());
        return;
    }
    auto &slots = r.Resources.emplace<mtl::BindlessSet>(ctx);
    r.Resources.emplace<mtl::BufferContext>(ctx, slots);
    const auto anisotropy = r.Resources.emplace<ActiveSamplerAnisotropy>(ClampMaxAnisotropy(ToMaxAnisotropy(AnisotropicFilter{}.Value))).Value;
    BuildSamplers(ctx, slots, r.Resources.emplace<TextureStore>(), anisotropy);
    r.Resources.emplace<EnvironmentStore>();
}

void RegisterRenderStoreHandlers(state::Registry &r) {
    r.on_destroy<ModelsBuffer, [](state::Registry &r, state::Entity e) {
        r.Resources.emplace<PendingSlots>().Retired.push_back(e);
        if (!r.Restoring) r.Resources.emplace<PendingObjectRemovals>().InstanceRanges.push_back(r.get<const ModelsBuffer>(e).InstanceRange);
    }>();
    r.on_destroy<ArmaturePoseState, [](state::Registry &r, state::Entity e) {
        r.Resources.emplace<PendingObjectRemovals>().DeformRanges.append_range(r.get<const ArmaturePoseState>(e).GpuDeformRanges);
    }>();
    // History restores the tracked allocator, so a restore releases nothing.
    // A placed entity shows its source's range, which stays.
    r.on_destroy<MorphWeightRange, [](state::Registry &r, state::Entity e) {
        if (!r.Restoring) r.Resources.emplace<PendingObjectRemovals>().MorphRanges.push_back(r.get<const MorphWeightRange>(e).Weights);
    }>();
    // A destroyed mesh entity's record drops its tallies unless another entity draws the record.
    r.on_destroy<TalliedRecord, [](state::Registry &r, state::Entity e) {
        const auto store_id = r.get<const TalliedRecord>(e).StoreId;
        if (const auto owner = MeshEntityOf(r, store_id); owner == state::Null || owner == e) r.Resources.get<GpuBuffers>().Retally(store_id, {});
    }>();
    // The names of the images holding their bytes follow the images.
    r.Resources.emplace<EmbeddedImageNames>();
    r.on_construct<Image, [](state::Registry &r, state::Entity e) {
        if (const auto &image = r.get<const Image>(e); std::holds_alternative<std::vector<std::byte>>(image.Source)) ++r.Resources.get<EmbeddedImageNames>().Counts[image.Name];
    }>();
    r.on_update<Image, [](state::Registry &r, state::Entity) { r.Resources.get<EmbeddedImageNames>().Stale = true; }>();
    // An image's texture slot goes with it, and a restore reserves the slots of the images it keeps.
    r.on_destroy<Image, [](state::Registry &r, state::Entity e) {
        const auto &image = r.get<const Image>(e);
        if (!r.Restoring && image.Slot != InvalidSlot) r.Resources.get<mtl::BindlessSet>().Release({SlotType::Texture, image.Slot});
        auto &names = r.Resources.get<EmbeddedImageNames>();
        if (const auto found = names.Counts.find(image.Name); std::holds_alternative<std::vector<std::byte>>(image.Source) && found != names.Counts.end() && --found->second == 0u) names.Counts.erase(found);
    }>();
    r.on_destroy<RenderInstance, [](state::Registry &r, state::Entity e) {
        const auto &ri = r.get<const RenderInstance>(e);
        if (ri.BufferIndex == UINT32_MAX) return;
        r.Resources.emplace<PendingSlots>().Released.push_back({ri.BufferIndex, 1u});
    }>();
}
void ReleaseBlockSlots(state::Registry &r, const state::Block &block) {
    // A drawing node's run of slots stays in order as the slots move.
    ForEachDrawingNode(r, block, [&](state::Entity, const RenderInstance &ri) { r.Resources.emplace<PendingSlots>().Released.push_back({ri.BufferIndex, block.Count}); });
    auto &instances = r.storage<RenderInstance>();
    state::ForEachRunPage(block.First, block.Size(), [&](uint32_t page, uint32_t mask) {
        if (const auto held = instances.mask(page) & mask) instances.erase(page, held);
    });
}
mtl::BufferContext &InitRenderStores(state::Registry &r) {
    auto &gpu = r.Resources.get<mtl::Gpu>();
    auto &buffers = r.Resources.emplace<GpuBuffers>(r.Resources.get<mtl::BufferContext>(), gpu.emplace<EeveeLut>(gpu.get<const mtl::Context>()).Texture);
    // The default record draws a primitive without a material.
    if (OwnsShading(r)) r.Resources.emplace<MaterialRecords>(buffers.Ctx, sizeof(PBRMaterial)).Append(PBRMaterial{.MetallicFactor = 0.f, .DoubleSided = 1u});
    return buffers.Ctx;
}
void DeinitTextureStores(state::Registry &r) {
    if (OwnsShading(r)) {
        ReleaseEnvironmentSamplerSlots(r.Resources.get<mtl::BindlessSet>(), r.Resources.get<const EnvironmentStore>());
    }
    r.Resources.erase<EnvironmentStore>();
    r.Resources.erase<TextureStore>();
}
void DeinitRenderStores(state::Registry &r) {
    r.Resources.erase<MaterialRecords>();
    r.Resources.erase<GpuBuffers>();
}
