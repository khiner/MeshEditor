#pragma once

#include "gpu/Element.h"
#include "gpu/PbrFeature.h"
#include "metal/Command.h"
#include "metal/Program.h"
#include "metal/Shader.h"

#include "render/RenderSchema.h"
#include "state/Entity.h"

#include <future>

namespace Format = mtl::Format;

// The PBR pipelines specialized to one viewport feature mask.
struct PbrVariant {
    PbrFeatureMask Mask;
    std::optional<mtl::ComputePipeline> RayDirect, RayDirectFiltered, PreparePrimary, GlassWeights, Special, Generate, Shade, ShadeOpaque, OpaqueLayer, Reconstruct;
    // With the patterns feature, the hit kernels that shade the samples whose first surface the hit driver evaluated.
    std::optional<mtl::ComputePipeline> ShadeResume, ShadeOpaqueResume;
    mtl::RenderPipeline Visibility;
    std::optional<mtl::RenderPipeline> Prepass; // Present with the transmission feature.
    // The kernel that shades the fragments the fragment lists hold, absent with ray traced lighting, whose rays shade the transparent surfaces.
    std::optional<mtl::ComputePipeline> TransparentShade;
    // With filtered shadows, the background of the pass whose surfaces write their sized and area lights apart, and the filter that adds that light.
    // The transparent layers resolve with their light the mean of the refinement frames' light.
    std::optional<mtl::RenderPipeline> FilteredBackground, TransparencyResolveMean;
    std::optional<mtl::ComputePipeline> ShadowFilter;
};

// Specializes PBR pipelines to the features each viewport shades with and to the output attachments.
// Variants stay compiled, so a frame in flight keeps the pipelines it bound.
// A variant loads from its own archive file, or compiles and writes it.
// The files trade disk space for knowing at once whether a variant is compiled, which Metal's compile cache cannot report.
struct PbrCompiler {
    PbrCompiler(mtl::LibraryCache &, mtl::PassFormats scene);

    // The variant for the mask, compiled on first use.
    const PbrVariant &Variant(PbrFeatureMask);
    // Whether Variant returns the mask's variant without a long compile, which is always so without Background.
    // A mask that would compile starts compiling in the background instead, one mask at a time, and is ready once that finishes.
    bool Ready(PbrFeatureMask);
    // Whether a background compile is running.
    bool Compiling() const;

    // An interactive app compiles variants in the background and draws on meanwhile.
    bool Background{false};

private:
    mtl::LibraryCache &Libraries;
    mtl::PassFormats SceneFormats;
    std::vector<PbrVariant> Variants;
    // The compile of a mask's archive on a background thread, which returns the mask.
    std::future<PbrFeatureMask> Compile;
    std::vector<PbrFeatureMask> Compiled; // The masks whose compiles ended.

    // The variant from its archive, or empty when the archive does not supply every pipeline.
    std::optional<PbrVariant> Load(PbrFeatureMask);
};

struct MainPipeline {
    MainPipeline(mtl::LibraryCache &);

    mtl::RenderPipeline Background, TransmissionComposite, MotionBlurResolve;
    mtl::RenderPipeline Grid, SilhouetteEdgeColor;
    mtl::RenderPipeline PrepassBackground;
    mtl::RenderPipeline ViewportComposite;
    mtl::RenderPipeline MotionBlurAccumulate, MotionBlurGather;
    mtl::ComputePipeline FastGiDepth, FastGiDepthReduce, FastGiSetup, FastGiReduce, FastGiScan, FastGiDenoise, FastGiResolve;
    mtl::ComputePipeline RayCameraMedia, RayDeformation, RayTemporal, LightCull, LightPrepare, RayShadowBounds, RayBilateral, RayAccumulate, RayFilmReproject, RayFilmReprojectLayer, RayEnvironmentRows, RayEnvironmentMarginal, RayClassify, RayDispatch, RayReset;
    mtl::ComputePipeline MotionBlurTilesFlatten, MotionBlurTilesDilate;
    mtl::RenderPipeline WorkspaceVisibility, WorkspaceTransparent;
    mtl::RenderPipeline TransparencyInit, TransparencyResolve;
    // The pass that lists the transparent fragments, the kernel that writes the dispatch arguments of the lists' entries, and the pass that stores the shaded fragments in their pixels' layers.
    mtl::RenderPipeline TransparentList;
    mtl::ComputePipeline FragmentListArguments;
    mtl::RenderPipeline TransparentComposite;
    mtl::RenderPipeline MeshletVisibilityOpaque, MeshletVisibilityCoverage, MeshletVisibilityLayer, MeshletVisibilityMotion;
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

struct Pipelines {
    Pipelines(mtl::LibraryCache &);

    MainPipeline Main;
    mtl::RenderPipeline SilhouetteSeed, Silhouette;
    SelectionFragmentPipeline SelectionFragment;
    mtl::ComputePipeline VisibilityObjectSelection, OutlineOccluderSeed, GeometryEdit, FinalizeElementWork;
    // Materializes current-pose positions before bounds and normal derivation.
    mtl::ComputePipeline PosePrepass;
    mtl::ComputePipeline PosedMeshletBounds;
    // Folds each entry's partial AABBs.
    mtl::ComputePipeline BoundsCombine;
    // Accumulates per-class wire coverage into the screen buffer.
    mtl::ComputePipeline WireRaster;
    // Descends every span tree in lockstep, one count/prefix/emit level at a time.
    mtl::ComputePipeline LodFrontierCount, LodFrontierPrefix, LodFrontierEmit;
    mtl::ComputePipeline MeshletCullBlockCount, MeshletCullPrefix, MeshletCullEmit, SilhouetteCullSize;
    mtl::ComputePipeline OverlayJobBlockCount, OverlayJobPrefix, OverlayJobEmit;
    mtl::ComputePipeline DepthPyramidReduce;
    // The environment prefilter passes run once per loaded environment and bind their textures directly.
    mtl::ComputePipeline EquirectToCubemap, DiffuseIrradiance, SpecularPrefilter;
    // Fills a texture's mip chain from its first level.
    mtl::ComputePipeline MipDownsample;
    // Encodes the BC6H blocks of a half-float texture level.
    mtl::ComputePipeline Bc6hEncode;
    // Converts a recording's captured region to the planes of its video frame.
    mtl::ComputePipeline VideoYuv;
};

// Returns the pipeline set, compiling every pipeline on first use.
Pipelines &GetPipelines(state::Registry &);
