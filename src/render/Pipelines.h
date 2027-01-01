#pragma once

#include "gpu/Element.h"
#include "gpu/PbrFeature.h"
#include "metal/Program.h"

#include "render/RenderSchema.h"
#include "state/Entity.h"

namespace Format = mtl::Format;

struct PbrVariant {
    PbrFeatureMask Mask;
    std::optional<mtl::ComputePipeline> MeshLightLeaves, CameraMedia, RayDirect, RayDirectFiltered, PreparePrimary, GlassWeights, Special, Generate, Shade, ShadeOpaque, OpaqueLayer, Reconstruct;
    // Resume shading after the hit driver computes first-surface inputs.
    std::optional<mtl::ComputePipeline> ShadeResume, ShadeOpaqueResume;
    mtl::RenderPipeline Visibility;
    std::optional<mtl::RenderPipeline> Prepass; // Present with the transmission feature.
    // Omit fragment shading kernels when rays shade transparent surfaces.
    std::optional<mtl::ComputePipeline> TransparentShade, MaterialOutput;
    // Filter and add separate contributions from sized and area lights.
    // Resolve transparent layers with mean light over refinement frames.
    std::optional<mtl::RenderPipeline> FilteredBackground, TransparencyResolveMean;
    std::optional<mtl::ComputePipeline> ShadowFilter;
    std::optional<mtl::ComputePipeline> VolumeCells, VolumeDirect; // Present with the volumes feature.
    std::optional<mtl::ComputePipeline> VolumeHits; // Present with the volumes feature in ray tracing.
};

// Specializes PBR pipelines to the features each viewport shades with and to the output attachments.
// Retain compiled variants for frames in flight.
// Load or compile a separate archive per variant to check availability independently of Metal's compile cache.
struct PbrCompiler {
    PbrCompiler(mtl::LibraryCache &, mtl::PassFormats scene);

    // The variant for the mask, compiled on first use.
    const PbrVariant &Variant(PbrFeatureMask, mtl::Command &);
    const PbrVariant &StaticVariant(PbrFeatureMask);
    // Return whether Variant can avoid a long compile, always true without Background.
    // Compile missing masks one at a time in the background.
    bool Ready(PbrFeatureMask);
    bool Compiling() const;
    bool CanReuse(PbrFeatureMask mask) const { return !HasFeature(mask, PbrFeature::GraphCoverage) || Linked.contains(mask); }

    bool Background{false};
    std::vector<uint32_t> AddCoverage(std::span<const std::string>);

private:
    std::unique_ptr<mtl::ProgramRegistry> Coverage;
    std::unordered_map<PbrFeatureMask, std::shared_ptr<const PbrVariant>> Linked;
    mtl::LibraryCache &Libraries;
    mtl::PassFormats SceneFormats;
    std::vector<PbrVariant> Variants;
    struct Pending {
        PbrFeatureMask Mask;
        mtl::IntersectionPrograms Programs;
        std::shared_ptr<const PbrVariant> Variant;
    };
    std::future<Pending> Compile;
    void Finish(Pending);
    std::vector<PbrFeatureMask> Compiled;

    // The variant from its archive, or empty when the archive does not supply every pipeline.
    std::optional<PbrVariant> Load(PbrFeatureMask);
};

struct MainPipeline {
    MainPipeline(mtl::LibraryCache &);

    mtl::RenderPipeline Background, TransmissionComposite, MotionBlurResolve;
    mtl::RenderPipeline Grid, SilhouetteEdgeColor;
    mtl::RenderPipeline PrepassBackground;
    mtl::RenderPipeline ViewportComposite, ViewportCompositeSplats;
    mtl::RenderPipeline MotionBlurAccumulate, MotionBlurGather;
    mtl::ComputePipeline FastGiDepth, FastGiDepthReduce, FastGiSetup, FastGiReduce, FastGiScan, FastGiDenoise, FastGiResolve;
    mtl::ComputePipeline RayDeformation, RayTemporal, LightCull, LightPrepare, MeshLightReduce, MeshLightPlace, RayShadowBounds, RayBilateral, RayAccumulate, RayFilmReproject, RayFilmReprojectLayer, RayPointBounds, RayEnvironmentRows, RayEnvironmentMarginal, RayClassify, RayDispatch, RayReset;
    mtl::ComputePipeline MotionBlurTilesFlatten, MotionBlurTilesDilate, RenderVars;
    mtl::RenderPipeline WorkspaceVisibility, WorkspaceTransparent;
    mtl::RenderPipeline TransparencyInit, TransparencyResolve;
    // List transparent fragments, compute dispatch arguments and store shaded fragments in pixel layers.
    mtl::RenderPipeline TransparentList;
    mtl::ComputePipeline FragmentListArguments;
    mtl::RenderPipeline TransparentComposite;
    mtl::RenderPipeline MeshletVisibilityOpaque, MeshletVisibilitySurface, MeshletVisibilityCoverage, MeshletVisibilityLayer, MeshletVisibilityMotion;
    mtl::RenderPipeline MeshletEditEdges, MeshletEditSmoothEdges;
    mtl::RenderPipeline VertexBlockPoints;
    mtl::RenderPipeline FaceNormalMesh, VertexNormalMesh, OverlayJobLines;
    mtl::RenderPipeline BoneFillMesh, BoneWireMesh, BoneSphereFillMesh, BoneSphereWireMesh;
    mtl::RenderPipeline WireResolve;
    mtl::RenderPipeline ObjectOrigins;

    PbrCompiler Compiler;
};

struct SelectionFragmentPipeline {
    SelectionFragmentPipeline(mtl::LibraryCache &);
    const mtl::RenderPipeline &ElementRaster(Element, bool bitset_box, bool xray) const;

    using ElementVariants = std::array<mtl::RenderPipeline, 4>;
    ElementVariants MeshletFaces, VertexBlocks, MeshletEdges;
    mtl::RenderPipeline MeshletFaceXRayPointsBitsetBox, MeshletEdgeXRayPointsBitsetBox;
    mtl::RenderPipeline ObjectPick, OverlayJobLines, BoneSolid, BoneSphere;
};

namespace ThreadgroupSize {
inline const MTL::Size Linear256{256, 1, 1};
inline const MTL::Size Linear32{32, 1, 1};
inline const MTL::Size Tile16{16, 16, 1};
inline const MTL::Size Tile8{8, 8, 1};
} // namespace ThreadgroupSize

namespace ThreadgroupMemory {
// One aligned float3 per SIMD group's partial min or max.
inline constexpr uint32_t BoundsFoldVector{8 * sizeof(float) * 4};
inline constexpr uint32_t DepthPyramidTile{32 * 32 * sizeof(float)};
} // namespace ThreadgroupMemory

// Antialiased strokes from a mesh shader into the overlay pass.
mtl::RenderPipeline StrokePipeline(mtl::LibraryCache &, mtl::FunctionRef mesh, bool include_outer = false, bool scene_occluded = true);

struct Pipelines {
    Pipelines(mtl::LibraryCache &);

    MainPipeline Main;
    mtl::RenderPipeline SilhouetteSeed, Silhouette;
    SelectionFragmentPipeline SelectionFragment;
    mtl::ComputePipeline VisibilityObjectSelection, OutlineOccluderSeed, GeometryEdit, FinalizeElementWork;
    mtl::ComputePipeline PosePrepass;
    mtl::ComputeDriver *Displace{}, *SurfaceDisplacement{};
    mtl::ComputePipeline PosedMeshletBounds;
    mtl::ComputePipeline BoundsCombine;
    mtl::ComputePipeline WireRaster;
    // Descends every span tree in lockstep, one count/prefix/emit level at a time.
    mtl::ComputePipeline LodFrontierCount, LodFrontierPrefix, LodFrontierEmit;
    mtl::ComputePipeline MeshletCullBlockCount, MeshletCullPrefix, MeshletCullEmit, SilhouetteCullSize;
    mtl::ComputePipeline OverlayJobBlockCount, OverlayJobPrefix, OverlayJobEmit;
    mtl::ComputePipeline DepthPyramidReduce;
    // The environment prefilter passes run once per loaded environment and bind their textures directly.
    mtl::ComputePipeline EquirectToCubemap, DiffuseIrradiance, SpecularPrefilter;
    mtl::ComputePipeline MipDownsample;
    mtl::ComputePipeline Bc6hEncode;
    mtl::ComputePipeline VideoYuv;
};

// Returns the pipeline set, compiling every pipeline on first use.
Pipelines &GetPipelines(state::Registry &);
