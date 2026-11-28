#pragma once
#include "mesh/MeshStore.h"
#include "render/GpuBuffers.h"

#include "gpu/PBRMaterial.h"

std::span<const PBRMaterial> GetMaterials(const state::Registry &);
// Updates the posed bounds of the meshlet blocks holding the ascending meshlet addresses, at the owner's meshlet revision.
void UpdatePosedMeshletBlocks(state::Registry &, const MeshStore::Record &owner, std::span<const uint32_t> addresses);

// Instance slots in the arena and in each shown scene's states, where a slot without an instance holds a zero state.
Range AllocateInstances(state::Registry &, uint32_t count);
void FreeInstances(state::Registry &, Range);
void FreeInstances(state::Registry &, std::vector<Range>);
void CopyInstances(state::Registry &, uint32_t src_offset, uint32_t dst_offset, uint32_t count);
// Zeroes the slots' states in each shown scene.
void ClearInstanceStates(const state::Registry &, Range);

// The material records the view draws: those of its motion blur pose, or the live ones.
std::span<const PBRMaterial> MaterialsFor(const state::Registry &, const SceneViewUBO &);
// Copies the poses, materials and each shown scene's lights of the scene evaluated at the capture time.
void CaptureRenderPose(const state::Registry &, GpuBuffers::RenderPose &dst, const GpuBuffers::RenderPose *previous = nullptr);
