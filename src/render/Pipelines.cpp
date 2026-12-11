#include "render/Pipelines.h"
#include "gpu/BackgroundConstant.h"
#include "gpu/EditOverlayConstant.h"
#include "gpu/MeshVertexConstant.h"
#include "gpu/MeshletVisibilityConstant.h"
#include "gpu/RayTemporalConstant.h"
#include "metal/Gpu.h"
#include "state/Registry.h"

#include <format>

using mtl::AdditiveBlend, mtl::Blend, mtl::NoBlend, mtl::NoWrite, mtl::PremultipliedBlend;
using mtl::BlendState, mtl::DepthState, mtl::FunctionConstant, mtl::FunctionRef, mtl::PassFormats, mtl::RenderPipeline;

namespace {
constexpr DepthState DepthTestWrite{};
constexpr DepthState DepthOff{.Test = false, .Write = false};
constexpr DepthState DepthTestGreaterEqual{.Compare = MTL::CompareFunctionGreaterEqual};
constexpr DepthState DepthTestNoWriteGreaterEqual{.Write = false, .Compare = MTL::CompareFunctionGreaterEqual};

constexpr mtl::FunctionConstant BoolConstant(auto index, bool value) {
    return {uint32_t(index), MTL::DataTypeBool, value ? 1u : 0u};
}
std::vector<mtl::FunctionConstant> MeshVertexConstants(bool non_triangle_topology = false) {
    return {
        BoolConstant(MeshVertexConstant::NonTriangleTopology, non_triangle_topology),
    };
}

FunctionRef MeshletVertex(bool non_triangle_topology = false) {
    return {
        "MeshletTransform.metal", "MeshletForwardMesh",
        MeshVertexConstants(non_triangle_topology)
    };
}
// The forward vertices of a frame with patterned materials, split between the forward pipeline and the pattern pipelines.
FunctionRef MeshletSplitVertex(const char *name, bool non_triangle_topology) {
    auto constants = MeshVertexConstants(non_triangle_topology);
    constants.push_back(BoolConstant(MeshVertexConstant::SplitPatterns, true));
    return {"MeshletTransform.metal", name, std::move(constants)};
}

FunctionRef MeshletVisibilityVertex() {
    return {"MeshletTransform.metal", "MeshletVisibilityMesh", MeshVertexConstants(false)};
}

RenderPipeline CreateMeshPipeline(
    mtl::LibraryCache &libraries, std::optional<FunctionRef> fragment, const PassFormats &formats,
    const std::vector<BlendState> &blends = {}, std::optional<DepthState> depth = {}, FunctionRef mesh = MeshletVertex()
) {
    return mtl::MakeMeshPipeline(libraries, std::move(mesh), std::move(fragment), formats, blends, depth);
}

// `traces` links the function that accepts the triangles its rays cross.
FunctionRef PbrFunction(const char *name, PbrFeatureMask mask, const char *library = "pbr.metal", bool traces = false) {
    FunctionRef function{.Path = library, .Name = name, .Intersection = traces ? "RayHitAccepted" : ""};
    for (uint32_t index = 0; index < uint32_t(PbrFeature::BoundedAreaShadows); ++index)
        function.Constants.push_back(BoolConstant(index, HasFeature(mask, PbrFeature(index))));
    return function;
}

PassFormats SceneFormats() { return {{Format::HdrColor}, Format::Depth}; }
PassFormats OverlayFormats() { return {{Format::Color}, Format::Depth}; }

RenderPipeline StrokePipeline(mtl::LibraryCache &libraries, FunctionRef mesh, bool include_outer = false, bool scene_occluded = true) {
    return CreateMeshPipeline(
        libraries, FunctionRef{"EdgeQuad.metal", "EdgeQuadFragment", {BoolConstant(EditOverlayConstant::IncludeOuter, include_outer), BoolConstant(EditOverlayConstant::SceneOccluded, scene_occluded)}}, OverlayFormats(), {PremultipliedBlend}, DepthTestNoWriteGreaterEqual,
        std::move(mesh)
    );
}

// `transmission_prepass` skips exposure, which the main pass applies after sampling.
RenderPipeline CreateBackgroundPipeline(mtl::LibraryCache &libraries, const PassFormats &formats, const std::vector<mtl::BlendState> &blends, bool transmission_prepass) {
    return mtl::MakeRenderPipeline(
        libraries, {"Background.metal", "BackgroundVertex"}, FunctionRef{"Background.metal", "BackgroundFragment", {BoolConstant(BackgroundConstant::TransmissionPrepass, transmission_prepass)}}, formats, blends, DepthOff
    );
}

RenderPipeline CreateQuadPipeline(mtl::LibraryCache &libraries, const PassFormats &formats, const char *fragment_file, const char *fragment_name, mtl::BlendState blend) {
    return mtl::MakeRenderPipeline(libraries, {"TexQuad.metal", "TexQuadVertex"}, FunctionRef{fragment_file, fragment_name}, formats, {blend}, DepthOff);
}

// The element rasters share these formats: depth only, and no color, since ids reach the fragment stage as a varying.
PassFormats SelectionFormats() { return {{}, Format::Depth}; }

RenderPipeline MeshletElementRaster(mtl::LibraryCache &libraries, FunctionRef mesh, bool bitset_box, bool xray) {
    const FunctionRef fragment = bitset_box ?
        FunctionRef{"SelectionElementBitsetBox.metal", "SelectionElementBitsetBoxFragment"} :
        FunctionRef{"SelectionElementPick.metal", "SelectionElementPickFragment"};
    return CreateMeshPipeline(libraries, fragment, SelectionFormats(), {}, xray ? DepthOff : DepthTestNoWriteGreaterEqual, std::move(mesh));
}
// The variant's pipelines other than its pattern list pass, which links programs outside any archive.
PbrVariant MakeVariant(mtl::LibraryCache &libraries, const PassFormats &formats, PbrFeatureMask mask) {
    // Raster fragments trace shadow rays in a frame without ray traced lighting, where a computed alpha is data the rays read.
    const bool raster_shadows = HasFeature(mask, PbrFeature::Shadows) && !HasFeature(mask, PbrFeature::RayTracing);
    const auto raster = mask & ~(FeatureBit(PbrFeature::TraceDiffuse) | PbrFeature::TraceReflections | (raster_shadows ? PbrFeatureMask{} : FeatureBit(PbrFeature::Shadows) | PbrFeature::TiledAlpha));
    const char *raster_library = raster_shadows && HasFeature(mask, PbrFeature::BoundedAreaShadows) ? "PbrBounded.metal" : "pbr.metal";
    const auto fragment = [&](const char *name, PbrFeatureMask features) { return PbrFunction(name, features, raster_library, raster_shadows); };
    // Filtered surfaces write their color, and their sized and area lights' shadowed and unshadowed light.
    const bool filtered = raster_shadows && HasFeature(mask, PbrFeature::FilteredShadows);
    const PassFormats filtered_formats{{formats.Color.front(), Format::HdrColor, Format::HdrColor}, formats.Depth};
    const auto visibility = [&](PbrFeatureMask features, bool filter) {
        if (filter) return mtl::MakeRenderPipeline(libraries, FunctionRef{"TexQuad.metal", "TexQuadVertex"}, fragment("PbrVisibilityFilteredFragment", features), filtered_formats, std::vector<BlendState>{Blend, NoBlend, NoBlend}, DepthOff);
        return mtl::MakeRenderPipeline(libraries, FunctionRef{"TexQuad.metal", "TexQuadVertex"}, fragment("PbrVisibilityFragment", features), formats, std::vector<BlendState>{Blend}, DepthOff);
    };
    const bool transmission = HasFeature(mask, PbrFeature::Transmission);
    const bool non_triangle = HasFeature(mask, PbrFeature::NonTriangleTopology), patterns = HasFeature(mask, PbrFeature::Patterns);
    PbrVariant variant{
        .Mask = mask,
        .Transparent = mtl::MakeMeshPipeline(libraries, patterns ? MeshletSplitVertex("MeshletForwardMesh", non_triangle) : MeshletVertex(non_triangle), fragment("PbrTransparentFragment", raster), formats, std::vector<BlendState>{NoWrite}, DepthTestNoWriteGreaterEqual),
        .Visibility = visibility(raster, filtered),
        .Prepass = transmission ? std::optional{visibility(raster | PbrFeature::TransmissionPrepass, false)} : std::nullopt,
    };
    if (patterns) {
        variant.TransparentPatterns = mtl::MakeMeshPipeline(libraries, MeshletSplitVertex("MeshletPatternMesh", non_triangle), fragment("PbrTransparentPatternFragment", raster), formats, std::vector<BlendState>{NoWrite}, DepthTestNoWriteGreaterEqual);
    }
    if (filtered) {
        variant.FilteredBackground = CreateBackgroundPipeline(libraries, filtered_formats, {Blend, NoWrite, NoWrite}, false);
        variant.TransparencyResolveMean = CreateQuadPipeline(libraries, formats, "Transparency.metal", "TransparencyResolveMeanFragment", NoBlend);
        variant.ShadowFilter.emplace(libraries, FunctionRef{"ShadowFilter.metal", "ShadowFilterKernel"});
    }
    if (HasFeature(mask, PbrFeature::RayTracing)) {
        const auto triangles = mask & ~FeatureBit(PbrFeature::NonTriangleTopology);
        const auto kernel = [&](const char *name, PbrFeatureMask features, const char *library = "RayLighting.metal") {
            return mtl::ComputePipeline{libraries, PbrFunction(name, features, library, true)};
        };
        variant.RayDirect = kernel("PbrRayDirect", mask, HasFeature(mask, PbrFeature::BoundedAreaShadows) ? "RayDirectBounded.metal" : "RayLighting.metal");
        if (HasFeature(mask, PbrFeature::AreaLights) && HasFeature(mask, PbrFeature::Shadows) && !HasFeature(mask, PbrFeature::MultipleShadowSamples) && !transmission && !HasFeature(mask, PbrFeature::AlphaBlend)) {
            variant.RayDirectFiltered = kernel("PbrRayDirect", mask, "RayDirectFiltered.metal");
        }
        if (transmission) {
            variant.PreparePrimary = kernel("PbrRayDirect", mask | PbrFeature::PreparePrimary);
            variant.GlassWeights = kernel("PbrRayGlassWeights", triangles);
            if (HasFeature(mask, PbrFeature::OpaqueReceiver)) {
                variant.ShadeOpaque = kernel("PbrRayShade", triangles);
                if (HasFeature(mask, PbrFeature::Patterns)) variant.ShadeOpaqueResume = kernel("PbrRayShade", triangles | PbrFeature::PatternResume);
                variant.OpaqueLayer = kernel("PbrOpaqueLayer", mask);
            }
        }
        if ((transmission && HasFeature(mask, PbrFeature::AlphaBlend)) || HasFeature(mask, PbrFeature::Anisotropy)) variant.Special = kernel("PbrRaySpecial", triangles);
        variant.Generate = kernel("PbrRayGenerate", triangles);
        variant.Shade = kernel("PbrRayShade", triangles & ~FeatureBit(PbrFeature::OpaqueReceiver));
        if (HasFeature(mask, PbrFeature::Patterns)) variant.ShadeResume = kernel("PbrRayShade", (triangles & ~FeatureBit(PbrFeature::OpaqueReceiver)) | PbrFeature::PatternResume);
        variant.Reconstruct = kernel("RayReconstruct", triangles);
    }
    return variant;
}

std::string VariantSet(PbrFeatureMask mask) { return std::format("Pbr{:016x}", mask); }

// Writes the variant's archive, and returns false for a failed compile, which the variant's first use reports.
bool CompileVariant(const mtl::LibraryCache &libraries, const PassFormats &formats, PbrFeatureMask mask) {
    try {
        return libraries.CompileSet(VariantSet(mask), [&](mtl::LibraryCache &cache) { MakeVariant(cache, formats, mask); });
    } catch (...) {
        return false;
    }
}
} // namespace

PbrCompiler::PbrCompiler(mtl::LibraryCache &libraries, PassFormats scene) : Libraries(libraries), SceneFormats(std::move(scene)) {}

std::optional<PbrVariant> PbrCompiler::Load(PbrFeatureMask mask) {
    std::optional<PbrVariant> variant;
    if (!Libraries.LoadSet(VariantSet(mask), [&] { variant = MakeVariant(Libraries, SceneFormats, mask); })) return {};
    return variant;
}

const PbrVariant &PbrCompiler::Variant(PbrFeatureMask mask, mtl::ProgramRegistry *programs) {
    auto it = std::ranges::find(Variants, mask, &PbrVariant::Mask);
    if (it == Variants.end()) {
        auto variant = Load(mask);
        if (!variant && !std::ranges::contains(Compiled, mask) && CompileVariant(Libraries, SceneFormats, mask)) variant = Load(mask);
        // A variant its archive does not supply compiles here, which reports the error.
        it = Variants.insert(it, variant ? std::move(*variant) : MakeVariant(Libraries, SceneFormats, mask));
    }
    if (programs && HasFeature(mask, PbrFeature::Patterns) && !it->PatternList) {
        it->PatternList = &mtl::AddDriver(*programs, [&libraries = Libraries, non_triangle = HasFeature(mask, PbrFeature::NonTriangleTopology), depth = SceneFormats.Depth](const NS::Array *functions) {
            return mtl::MakeMeshPipeline(libraries, MeshletSplitVertex("MeshletPatternMesh", non_triangle), FunctionRef{.Path = "SurfacePattern.metal", .Name = "SurfacePatternListFragment", .BinaryLinking = true}, {{}, depth}, {}, DepthTestNoWriteGreaterEqual, functions);
        });
    }
    return *it;
}

bool PbrCompiler::Ready(PbrFeatureMask mask) {
    if (!Background || std::ranges::contains(Variants, mask, &PbrVariant::Mask)) return true;
    if (Compile.valid()) {
        if (Compiling()) return false;
        Compiled.push_back(Compile.get());
    }
    if (auto variant = Load(mask)) {
        Variants.push_back(std::move(*variant));
        return true;
    }
    // A variant whose archive a compile did not supply compiles on its first use.
    if (std::ranges::contains(Compiled, mask)) return true;
    Compile = std::async(std::launch::async, [&libraries = Libraries, formats = SceneFormats, mask] {
        CompileVariant(libraries, formats, mask);
        return mask;
    });
    return false;
}

bool PbrCompiler::Compiling() const { return Compile.valid() && Compile.wait_for(std::chrono::seconds{0}) != std::future_status::ready; }

MainPipeline::MainPipeline(mtl::LibraryCache &libraries)
    : Background{CreateBackgroundPipeline(libraries, SceneFormats(), {Blend}, false)},
      TransmissionComposite{CreateQuadPipeline(libraries, SceneFormats(), "TransmissionComposite.metal", "TransmissionCompositeFragment", PremultipliedBlend)},
      MotionBlurResolve{CreateQuadPipeline(libraries, SceneFormats(), "MotionBlurResolve.metal", "MotionBlurResolveFragment", NoBlend)},
      Grid{mtl::MakeRenderPipeline(libraries, {"GridLines.metal", "GridLinesVertex"}, FunctionRef{"GridLines.metal", "GridLinesFragment"}, OverlayFormats(), {Blend}, DepthState{.Write = false})},
      SilhouetteEdgeColor{mtl::MakeRenderPipeline(libraries, {"TexQuad.metal", "TexQuadVertex"}, FunctionRef{"SilhouetteEdgeColor.metal", "SilhouetteEdgeColorFragment"}, OverlayFormats(), {NoBlend}, DepthState{.Test = false})},
      PrepassBackground{CreateBackgroundPipeline(libraries, SceneFormats(), {Blend}, true)},
      ViewportComposite{CreateQuadPipeline(libraries, {{Format::Color}, MTL::PixelFormatInvalid}, "ViewportComposite.metal", "ViewportCompositeFragment", NoBlend)},
      MotionBlurAccumulate{CreateQuadPipeline(libraries, {{MTL::PixelFormatRGBA32Float}, MTL::PixelFormatInvalid}, "MotionBlurAccumulate.metal", "MotionBlurAccumulateFragment", AdditiveBlend)},
      MotionBlurGather{CreateQuadPipeline(libraries, {{Format::HdrColor}, MTL::PixelFormatInvalid}, "MotionBlurGather.metal", "MotionBlurGatherFragment", NoBlend)},
      FastGiDepth{libraries, {"FastGI.metal", "FastGiDepth"}},
      FastGiDepthReduce{libraries, {"FastGI.metal", "FastGiDepthReduce"}},
      FastGiSetup{libraries, {"FastGI.metal", "FastGiSetup"}},
      FastGiReduce{libraries, {"FastGI.metal", "FastGiReduce"}},
      FastGiScan{libraries, {"FastGI.metal", "FastGiScan"}},
      FastGiDenoise{libraries, {"FastGI.metal", "FastGiDenoise"}},
      FastGiResolve{libraries, {"FastGI.metal", "FastGiResolve"}},
      RayCameraMedia{libraries, {"RayCameraMedia.metal", "RayCameraMedia"}},
      RayDeformation{libraries, {"RayDeformation.metal", "RayDeformation"}},
      RayTemporal{libraries, {"RayTemporal.metal", "RayTemporal"}},
      LightCull{libraries, {"LightCulling.metal", "LightCull"}},
      LightPrepare{libraries, {"LightCulling.metal", "LightPrepare"}},
      RayShadowBounds{libraries, {"RayShadowBounds.metal", "PrepareRayShadowBounds"}},
      RayBilateral{libraries, {"RayTemporal.metal", "RayBilateral"}},
      RayAccumulate{libraries, {"RayTemporal.metal", "RayAccumulate"}},
      RayFilmReproject{libraries, {"RayTemporal.metal", "RayFilmReproject", {BoolConstant(RayTemporalConstant::FilmLayer, false)}}},
      RayFilmReprojectLayer{libraries, {"RayTemporal.metal", "RayFilmReproject", {BoolConstant(RayTemporalConstant::FilmLayer, true)}}},
      RayEnvironmentRows{libraries, {"RayEnvironment.metal", "RayEnvironmentRowsKernel"}},
      RayEnvironmentMarginal{libraries, {"RayEnvironment.metal", "RayEnvironmentMarginalKernel"}},
      RayClassify{libraries, {"RayClassify.metal", "RayClassify"}},
      RayDispatch{libraries, {"RayClassify.metal", "RayDispatch"}},
      RayReset{libraries, {"RayClassify.metal", "RayReset"}},
      MotionBlurTilesFlatten{libraries, {"MotionBlurTilesFlatten.metal", "MotionBlurTilesFlattenKernel"}},
      MotionBlurTilesDilate{libraries, {"MotionBlurTilesDilate.metal", "MotionBlurTilesDilateKernel"}},
      WorkspaceVisibility{mtl::MakeRenderPipeline(libraries, {"TexQuad.metal", "TexQuadVertex"}, FunctionRef{"WorkspaceLighting.metal", "WorkspaceVisibilityFragment"}, SceneFormats(), {Blend}, DepthOff)},
      WorkspaceTransparent{CreateMeshPipeline(libraries, FunctionRef{"WorkspaceLighting.metal", "WorkspaceTransparentFragment"}, SceneFormats(), {NoWrite}, DepthOff)},
      TransparencyInit{CreateQuadPipeline(libraries, SceneFormats(), "Transparency.metal", "TransparencyInitFragment", NoWrite)},
      TransparencyResolve{CreateQuadPipeline(libraries, SceneFormats(), "Transparency.metal", "TransparencyResolveFragment", NoBlend)},
      MeshletVisibilityOpaque{CreateMeshPipeline(libraries, FunctionRef{"MeshletVisibility.metal", "MeshletVisibilityOpaqueFragment"}, {{Format::Uint}, Format::Depth}, {NoBlend}, DepthTestWrite, MeshletVisibilityVertex())},
      MeshletVisibilityCoverage{CreateMeshPipeline(libraries, FunctionRef{"MeshletVisibility.metal", "MeshletVisibilityPrimitiveFragment"}, {{Format::Uint}, Format::Depth}, {NoBlend}, DepthTestWrite, MeshletVisibilityVertex())},
      MeshletVisibilityLayer{CreateMeshPipeline(libraries, FunctionRef{"MeshletVisibility.metal", "MeshletVisibilityLayerFragment", {BoolConstant(MeshletVisibilityConstant::MotionLayer, false)}}, {{Format::Uint}, Format::Depth}, {NoBlend}, DepthTestWrite, MeshletVisibilityVertex())},
      MeshletVisibilityMotion{CreateMeshPipeline(libraries, FunctionRef{"MeshletVisibility.metal", "MeshletVisibilityLayerFragment", {BoolConstant(MeshletVisibilityConstant::MotionLayer, true)}}, {{Format::Uint}, Format::Depth}, {NoBlend}, DepthTestWrite, MeshletVisibilityVertex())},
      MeshletEditEdges{StrokePipeline(libraries, {"MeshletEditOverlay.metal", "MeshletEditEdgeMesh"}, true)},
      MeshletEditSmoothEdges{StrokePipeline(libraries, {"MeshletEditOverlay.metal", "MeshletEditEdgeMesh"})},
      VertexBlockPoints{CreateMeshPipeline(libraries, FunctionRef{"VertexPoint.metal", "VertexPointFragment"}, OverlayFormats(), {Blend}, DepthTestNoWriteGreaterEqual, {"VertexBlockOverlay.metal", "VertexBlockPointMesh"})},
      FaceNormalMesh{StrokePipeline(libraries, {"NormalIndicator.metal", "FaceNormalIndicatorMesh"})},
      VertexNormalMesh{StrokePipeline(libraries, {"NormalIndicator.metal", "VertexNormalIndicatorMesh"})},
      OverlayJobLines{StrokePipeline(libraries, {"OverlayJobLine.metal", "OverlayJobLineMesh"})},
      BoneFillMesh{CreateMeshPipeline(libraries, FunctionRef{"BoneSolid.metal", "BoneSolidFragment"}, OverlayFormats(), {Blend}, DepthTestWrite, {"BoneSolid.metal", "BoneSolidMesh"})},
      BoneWireMesh{StrokePipeline(libraries, {"BoneWire.metal", "BoneWireMesh"}, false, false)},
      BoneSphereFillMesh{CreateMeshPipeline(libraries, FunctionRef{"BoneSphere.metal", "BoneSphereFragment"}, OverlayFormats(), {Blend}, DepthTestGreaterEqual, {"BoneSphere.metal", "BoneSphereMesh"})},
      BoneSphereWireMesh{StrokePipeline(libraries, {"BoneSphereWire.metal", "BoneSphereWireMesh"}, false, false)},
      WireResolve{mtl::MakeRenderPipeline(libraries, {"TexQuad.metal", "TexQuadVertex"}, FunctionRef{"WireResolve.metal", "WireResolveFragment"}, OverlayFormats(), {PremultipliedBlend}, DepthOff)},
      ObjectOrigins{mtl::MakeRenderPipeline(libraries, {"ObjectOrigin.metal", "ObjectOriginVertex"}, FunctionRef{"ObjectOrigin.metal", "ObjectOriginFragment"}, OverlayFormats(), {PremultipliedBlend}, DepthOff)},
      Compiler{libraries, SceneFormats()} {}

SelectionFragmentPipeline::SelectionFragmentPipeline(mtl::LibraryCache &libraries)
    : MeshletFaces{
          CreateMeshPipeline(libraries, FunctionRef{"SelectionElementPick.metal", "SelectionFacePickFragment"}, SelectionFormats(), {}, DepthTestNoWriteGreaterEqual, {"MeshletEditOverlay.metal", "MeshletSelectFaceMesh"}),
          CreateMeshPipeline(libraries, FunctionRef{"SelectionElementBitsetBox.metal", "SelectionFaceBitsetBoxFragment"}, SelectionFormats(), {}, DepthTestNoWriteGreaterEqual, {"MeshletEditOverlay.metal", "MeshletSelectFaceMesh"}),
          CreateMeshPipeline(libraries, FunctionRef{"SelectionElementPick.metal", "SelectionElementPickFragment"}, SelectionFormats(), {}, DepthOff),
          CreateMeshPipeline(libraries, FunctionRef{"SelectionElementBitsetBox.metal", "SelectionElementBitsetBoxFragment"}, SelectionFormats(), {}, DepthOff),
      },
      VertexBlocks{
          MeshletElementRaster(libraries, {"VertexBlockOverlay.metal", "VertexBlockSelectMesh"}, false, false),
          MeshletElementRaster(libraries, {"VertexBlockOverlay.metal", "VertexBlockSelectMesh"}, true, false),
          MeshletElementRaster(libraries, {"VertexBlockOverlay.metal", "VertexBlockSelectMesh"}, false, true),
          MeshletElementRaster(libraries, {"VertexBlockOverlay.metal", "VertexBlockSelectMesh"}, true, true),
      },
      MeshletEdges{
          MeshletElementRaster(libraries, {"MeshletEditOverlay.metal", "MeshletSelectEdgeMesh"}, false, false),
          MeshletElementRaster(libraries, {"MeshletEditOverlay.metal", "MeshletSelectEdgeMesh"}, true, false),
          MeshletElementRaster(libraries, {"MeshletEditOverlay.metal", "MeshletSelectEdgeMesh"}, false, true),
          MeshletElementRaster(libraries, {"MeshletEditOverlay.metal", "MeshletSelectEdgeMesh"}, true, true),
      },
      MeshletFaceXRayPointsBitsetBox{MeshletElementRaster(libraries, {"MeshletEditOverlay.metal", "MeshletSelectFacePointMesh"}, true, true)}, MeshletEdgeXRayPointsBitsetBox{MeshletElementRaster(libraries, {"MeshletEditOverlay.metal", "MeshletSelectEdgePointMesh"}, true, true)}, ObjectPick{CreateMeshPipeline(libraries, FunctionRef{"VisibilitySelection.metal", "MeshletObjectPickFragment"}, SelectionFormats(), {}, DepthOff, MeshletVisibilityVertex())}, OverlayJobLines{CreateMeshPipeline(libraries, FunctionRef{"SelectionFragment.metal", "SelectionStrokeFragment"}, SelectionFormats(), {}, DepthOff, {"OverlayJobLine.metal", "OverlayJobLineMesh"})}, BoneSolid{CreateMeshPipeline(libraries, FunctionRef{"SelectionFragment.metal", "SelectionFragment"}, SelectionFormats(), {}, DepthOff, {"BoneSolid.metal", "BoneSolidMesh"})}, BoneSphere{CreateMeshPipeline(libraries, FunctionRef{"SelectionFragment.metal", "SelectionFragment"}, SelectionFormats(), {}, DepthOff, {"BoneSphere.metal", "BoneSphereMesh"})} {}

const RenderPipeline &SelectionFragmentPipeline::ElementRaster(Element element, bool bitset_box, bool xray) const {
    const auto &variants = element == Element::Face ? MeshletFaces : element == Element::Vertex ? VertexBlocks :
                                                                                                  MeshletEdges;
    return variants[uint32_t(bitset_box) + 2u * uint32_t(xray)];
}

Pipelines::Pipelines(mtl::LibraryCache &libraries)
    : Main{libraries},
      SilhouetteSeed{mtl::MakeRenderPipeline(libraries, {"TexQuad.metal", "TexQuadVertex"}, FunctionRef{"VisibilitySelection.metal", "SilhouetteSeedFragment"}, PassFormats{{Format::Float2}, Format::Depth}, {NoBlend}, DepthState{.Test = false})},
      Silhouette{CreateMeshPipeline(libraries, FunctionRef{"VisibilitySelection.metal", "MeshletSilhouetteFragment"}, PassFormats{{Format::Float2}, Format::Depth}, {NoBlend}, DepthTestWrite, MeshletVisibilityVertex())},
      SelectionFragment{libraries},
      VisibilityObjectSelection{libraries, {"VisibilitySelection.metal", "VisibilityObjectSelectionKernel"}},
      OutlineOccluderSeed{libraries, {"VisibilitySelection.metal", "OutlineOccluderSeedKernel"}},
      GeometryEdit{libraries, {"GeometryEdit.metal", "GeometryEditKernel"}},
      FinalizeElementWork{libraries, {"GeometryEdit.metal", "FinalizeElementWorkKernel"}},
      PosePrepass{libraries, {"PosePrepass.metal", "PosePrepassKernel"}},
      PosedMeshletBounds{libraries, {"PosedMeshletBounds.metal", "PosedMeshletBoundsKernel"}},
      BoundsCombine{libraries, {"BoundsCombine.metal", "BoundsCombineKernel"}},
      WireRaster{libraries, {"WireRaster.metal", "WireRasterKernel"}},
      LodFrontierCount{libraries, {"MeshletCull.metal", "LodFrontierCount"}},
      LodFrontierPrefix{libraries, {"MeshletCull.metal", "LodFrontierPrefix"}},
      LodFrontierEmit{libraries, {"MeshletCull.metal", "LodFrontierEmit"}},
      MeshletCullBlockCount{libraries, {"MeshletCull.metal", "MeshletCullBlockCount"}},
      MeshletCullPrefix{libraries, {"MeshletCull.metal", "MeshletCullPrefix"}},
      MeshletCullEmit{libraries, {"MeshletCull.metal", "MeshletCullEmit"}},
      SilhouetteCullSize{libraries, {"MeshletCull.metal", "SilhouetteCullSize"}},
      OverlayJobBlockCount{libraries, {"OverlayJobCull.metal", "OverlayJobBlockCount"}},
      OverlayJobPrefix{libraries, {"OverlayJobCull.metal", "OverlayJobPrefix"}},
      OverlayJobEmit{libraries, {"OverlayJobCull.metal", "OverlayJobEmit"}},
      DepthPyramidReduce{libraries, {"DepthPyramidReduce.metal", "DepthPyramidReduceKernel"}},
      EquirectToCubemap{libraries, {"IblPrefilter.metal", "EquirectToCubemapKernel"}},
      DiffuseIrradiance{libraries, {"IblPrefilter.metal", "DiffuseIrradianceKernel"}},
      SpecularPrefilter{libraries, {"IblPrefilter.metal", "SpecularPrefilterKernel"}},
      MipDownsample{libraries, {"MipDownsample.metal", "MipDownsampleKernel"}},
      Bc6hEncode{libraries, {"Bc6hEncode.metal", "Bc6hEncodeKernel"}},
      VideoYuv{libraries, {"VideoYuv.metal", "VideoYuvKernel"}} {}

Pipelines &GetPipelines(state::Registry &r) { return r.Resources.get<mtl::Gpu>().emplace<Pipelines>(r.Resources.get<mtl::LibraryCache>()); }
