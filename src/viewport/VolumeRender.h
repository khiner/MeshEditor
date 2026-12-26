#pragma once

#include "metal/Command.h"
#include "render/RenderTargets.h"

enum class RenderPhase;
struct ModelsBuffer;
struct ObjectSelectQuery;
struct PbrVariant;
struct SceneViewUBO;
struct Viewport;
struct ViewportDisplay;
namespace mtl {
struct PassChain;
} // namespace mtl

struct VolumeUses {
    bool Grids{}; // A mesh holds grids
    bool Fills{}; // A material fills a closed mesh
    bool Moves{}; // A grid holds the velocity of the voxels
};
VolumeUses UsesOfVolumes(const state::Registry &);
// Write the bounds of a volume's instances.
void LayOutVolume(state::Registry &, state::Entity mesh_entity, const ModelsBuffer &);

struct VolumeFrame {
    store::Hash128 Shading; // Inputs of lighting other than volumes and the camera
    RenderPhase Phase;
    uint32_t Sequence; // Sample number within a motion blurred frame
    uint32_t Samples; // Equal samples that this one stands for
    bool Studio, OccludedByDepth;
    uint32_t Refractions; // Capacity of the fragment lists, if they can hold glass
};
// List the visible volumes of a view for its shaders. Return null and release the resources without any.
RenderTargets::VolumeResourcesT *ListVolumes(state::Registry &, const mtl::Context &, RenderTargets &, const SceneViewUBO &, std::span<const uint8_t> instance_states, const ViewportDisplay &, bool ray_tracing, uint32_t max_lights);
// Choose the work of a frame from the inputs that changed.
void AdvanceVolumes(state::Registry &, const Viewport &, RenderTargets::VolumeResourcesT &, SceneViewUBO &, const VolumeFrame &);
// Find the pixels of each volume for its outline and picking.
mtl::ComputeEncoder PlaceVolumes(state::Registry &, mtl::PassChain &, const Viewport &, const RenderTargets::VolumeResourcesT &, uint32_t view_offset);
// Compute the light in volumes. Rendered shading needs a lighting variant. `hit_instances` belong to the ray scene.
void RecordVolumes(state::Registry &, mtl::PassChain &, const Viewport &, const RenderTargets::VolumeResourcesT &, const SceneViewUBO &, uint32_t view_offset, const PbrVariant *lighting, uint64_t hit_instances);
// Shade the pixels of volumes and of the transparent surfaces between them. `glass_groups` is the address of the dispatch arguments of the fragment lists.
void ShadeVolumes(state::Registry &, mtl::PassChain &, const Viewport &, const RenderTargets::VolumeResourcesT &, uint32_t view_offset, uint64_t glass_groups);
// Draw the shaded volumes and surfaces over the scene color of an open pass.
void CompositeVolumes(state::Registry &, mtl::RenderEncoder, const RenderTargets::VolumeResourcesT &);
// Draw the depth and object ID of selected volumes into the open silhouette pass.
void OutlineVolumes(state::Registry &, mtl::RenderEncoder, const RenderTargets::VolumeResourcesT &);
// Draw a wire box around each brick and tile of visible volumes into the open overlay pass.
void DrawVolumeBricks(state::Registry &, mtl::RenderEncoder, std::span<const uint8_t> instance_states);
// Add the last listed volumes to a pick or box selection over a pixel rectangle.
void PickVolumes(state::Registry &, mtl::PassChain &, const Viewport &, const ObjectSelectQuery &, uvec2 origin, uvec2 extent, bool occluded_by_depth);
