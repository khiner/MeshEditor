#pragma once

#include "Range.h"
#include "gpu/MeshletRoute.h"
#include "gpu/MeshletRouteMode.h"
#include "gpu/NormalDeriveEntry.h"
#include "metal/Command.h"
#include <expected>

#include "state/Entity.h"

namespace mtl {
struct BindlessSet;
struct Buffer;
struct ComputeChain;
struct PassChain;
} // namespace mtl

struct GpuBuffers;
struct MeshStore;
struct Pipelines;
struct RenderView;
struct CameraOptics;
struct SceneViewUBO;
struct Viewport;
struct ViewportDisplay;

struct MeshVertexChanges {
    state::Entity Entity;
    std::span<const Range> Ranges;
    LimitSamples Limit{};
    bool Retessellate{true};
};
// Refresh normals, triangulation and edit work for vertex ranges while preserving positions.
// Submit once for stale footprints before normal capture and retessellation on the host.
// Run the optional repair for changed triangles after the next submit.
// History restoration already restores triangle pages and their render ownership.
std::function<void()> RefreshEditedPositions(state::Registry &, mtl::ComputeChain &, std::span<const MeshVertexChanges>);
// Update selection and bounds and invalidate LODs on publication.
void PublishEditedPositions(state::Registry &, mtl::ComputeChain &, std::span<const state::Entity>);

struct PixelRect {
    uvec2 Origin{}, Extent{};
};

struct MeshletCullConfig {
    MeshletRouteMode Mode{MeshletRouteMode::Single};
    uint32_t RequiredInstanceFlags{0};
    // The edit overlay has its own cull and output buffer.
    uint32_t RouteMask{AllMeshletRoutes() & ~(1u << uint32_t(MeshletRoute::EditOverlay))};
    uint32_t UboOffset{0};
    uint32_t PyramidSamplerSlot{InvalidSlot};
    bool ExactEditGeometry{false}, PickFaces{false};
    float MinEditOverlayDiameterPixels{0.0f};
    bool EditOverlayHasSharpEdges{false};
    bool EditOutput{false};
    PixelRect Scissor{};
};

// Culls against the viewport's view uniforms at `config.UboOffset`.
void RecordMeshletCull(mtl::PassChain &, const mtl::BindlessSet &, const Pipelines &, GpuBuffers &, const Viewport &, MeshletCullConfig);
void RecordOverlayJobCull(
    mtl::PassChain &, const mtl::BindlessSet &, const Pipelines &, GpuBuffers &, const Viewport &,
    bool extras_only = false, uint32_t ubo_offset = 0
);
void DrawOverlayJobs(mtl::RenderEncoder, const GpuBuffers &, const MeshStore &);
// Rasterize the current meshlet routes into the visibility/depth pair shared by shading and selection.
// With blended enabled, draw positive-alpha surfaces last.
void RecordMeshletVisibilityPass(
    mtl::PassChain &, const mtl::BindlessSet &, const Pipelines &, const Viewport &, GpuBuffers &,
    bool transmission, bool blended, uint32_t ubo_offset, std::optional<PixelRect> scissor, bool surface_data = false
);
void RecordSilhouetteDepthPass(state::Registry &, mtl::PassChain &, const mtl::BindlessSet &, const Pipelines &, const Viewport &, GpuBuffers &, uint32_t ubo_offset = 0);
void DrawMeshlets(
    mtl::RenderEncoder, const GpuBuffers &, uint32_t route,
    uint32_t required_instance_flags = 0, uint32_t mesh_threads = 160u,
    uint32_t edit_edge_corner = 0u
);
// Draw live vertices by canonical vertex block with the bound pipeline.
// A block culls against its static or posed bounds, the depth pyramid at `pyramid_slot`, and a minimum projected diameter.
// Sound points draw only the selected vertices.
void DrawVertexBlocks(
    mtl::RenderEncoder, const state::Registry &, state::Entity mesh_entity, uint32_t instance, bool sound_points = false,
    uint32_t pyramid_slot = InvalidSlot, float min_diameter_pixels = 0.0f
);

enum class RenderPhase {
    Prepare,
    Full,
    BlurFast,
    BlurAccumulateFirst,
    BlurAccumulate,
    BlurResolve,
};

constexpr bool IsBlurAccumulate(RenderPhase p) { return p == RenderPhase::BlurAccumulateFirst || p == RenderPhase::BlurAccumulate; }

// Prefilter the studio environment on first use to complete view uniforms.
SceneViewUBO SceneViewOf(state::Registry &, state::Entity viewport, const RenderView &, uint32_t sample = 0, const CameraOptics *optics = nullptr, double seconds = 0);
// Write view uniforms to instance zero alongside workspace lights.
// Reuse the last display and feature mask during background pipeline compilation.
void StepShading(state::Registry &, state::Entity viewport, ViewportDisplay &frame);
struct SurfaceShutter;
void WriteViewUniforms(state::Registry &, state::Entity viewport, const RenderView &, SceneViewUBO *sample = nullptr, uint32_t lenses = 0, const SurfaceShutter *common = nullptr);

// Size shared scratch for the largest viewport with an image before recording to prevent growth during flight.
void ReserveFrameScratch(state::Registry &);
std::expected<void, std::string> ReadOutputRows(state::Registry &, state::Entity, uint32_t first, uint32_t rows);

// Consume MeshBoundsDirty marks while recomputing bounds in the prelude.
// Invalidate occlusion in every viewport after prelude geometry changes.
void RecordRenderCommandBuffer(state::Registry &, state::Entity viewport, mtl::Command &, RenderPhase = RenderPhase::Full, uint32_t sample = 0);

// Records every blur step and the resolve into one command using one view-UBO instance per step.
void RecordBlurStepsCommandBuffer(state::Registry &, state::Entity viewport, mtl::Command &, std::span<const uint32_t> sample_weights, bool resolve);

// Rebind and refresh changed storage and redirect restored_meshes instances to replacement records.
// Returns the meshes whose records or storage the restore changed, in order.
std::vector<state::Entity> ReconcileRestoredMeshes(state::Registry &, std::vector<state::Entity> restored_meshes);

// Resolves whether the listed mesh entities retain authored shading normals under morphing.
// Check authored normal delta targets on the CPU.
// Derive full-weight poses for position-only targets in one chain submission.
// Test whether derivation would move normals fixed by authored shading.
// Call after the base derive has run, since the pin test compares against the base normal stores.
void UpdateAuthoredMorphShading(state::Registry &, mtl::ComputeChain &, std::span<const state::Entity> mesh_entities);

// Encode authored corner normals, determine whether to preserve them under morphing and release the originals.
// Require host-readable derived base normals.
void FinalizeAuthoredShading(state::Registry &, mtl::ComputeChain &);
// Recompute display fields at the end of the update after removing edit work.
void ReleaseMeshEditWork(state::Registry &, state::Entity mesh_entity);
void ReleaseMeshEditWorkRanges(state::Registry &, state::Entity mesh_entity);

// Rebuild dirty mesh layouts and mark bounds and display fields for recomputation.
void LayOutMeshes(state::Registry &);
// Release pose ranges on BoundsRun destruction and defer range release until the next update.
void ReleaseMeshLayout(state::Registry &, state::Entity mesh_entity);
void RefreshMeshDisplays(state::Registry &);
