#include "mesh/MeshPipelines.h"
#include "gpu/MeshTopologyConstant.h"
#include "metal/Gpu.h"

#include "Field.h"
#include "Profile.h"
#include "state/Registry.h"

namespace {
// Derive kernel names from the pass name and the family's prefix and suffix.
struct PassFamily {
    MeshPass First, Last;
    const char *File;
    const char *Prefix{""}, *Suffix{""};
    bool BinaryLinking{false};
};
constexpr std::array Families{
    PassFamily{MeshPass::ConnectivityFaces, MeshPass::ConnectivityEdgeTables, "MeshConnectivity.metal", "Mesh"},
    PassFamily{MeshPass::VertexFanInit, MeshPass::VertexFanEmit, "VertexFanBuild.metal"},
    PassFamily{MeshPass::WeldTableInit, MeshPass::WeldWriteBack, "VertexWeld.metal", "Vertex"},
    PassFamily{MeshPass::VertexNormalDerive, MeshPass::VertexNormalDerive, "VertexNormalDerive.metal", "", "Kernel"},
    PassFamily{MeshPass::RetessellateFaces, MeshPass::RetessellateFaces, "RetessellateFaces.metal"},
    PassFamily{MeshPass::SharpEdgesByAngle, MeshPass::SharpEdgesByAngle, "SharpEdgesByAngle.metal", "", "Kernel"},
    PassFamily{MeshPass::ElementWorkSeed, MeshPass::ElementWorkSeed, "ElementWorkSeed.metal"},
    PassFamily{MeshPass::CornerClassificationCount, MeshPass::CornerClassificationWrite, "CornerClassification.metal"},
    PassFamily{MeshPass::MeshClosureCount, MeshPass::MeshClosureTriangles, "MeshClosure.metal"},
    PassFamily{MeshPass::MarkSelectionNeighbors, MeshPass::GatherSelectedElements, "SelectionUpdate.metal"},
    PassFamily{MeshPass::ConnectivityEditWork, MeshPass::ConnectivityEditWork, "ConnectivityEdit.metal"},
    PassFamily{MeshPass::SpatialFaceQueryExpand, MeshPass::SpatialFaceQueryExpand, "SpatialFaceQuery.metal"},
    PassFamily{MeshPass::ScratchFill, MeshPass::ScratchScanOffsets, "ScratchPass.metal"},
    PassFamily{MeshPass::ColliderSortHistogram, MeshPass::ColliderTree, "BooleanCollider.metal"},
    PassFamily{MeshPass::BooleanVertices, MeshPass::BooleanFaces, "MeshBoolean.metal"},
    PassFamily{MeshPass::FlagShortEdges, MeshPass::FindJunctions, "ShortEdges.metal"},
    PassFamily{MeshPass::BoundaryLoopStarts, MeshPass::BoundaryLoopOutput, "BoundaryLoops.metal"},
    PassFamily{MeshPass::SelectedChainDegrees, MeshPass::SelectedChainPointAngles, "SelectedChains.metal"},
    PassFamily{MeshPass::NeighborhoodFaceCount, MeshPass::NeighborhoodExtent, "Neighborhood.metal"},
    PassFamily{MeshPass::EditVisibilitySource, MeshPass::EditVisibilityVertices, "EditVisibility.metal"},
    PassFamily{MeshPass::ElementRepairMark, MeshPass::ElementRepairMark, "ElementRepair.metal"},
    PassFamily{MeshPass::HullGather, MeshPass::HullAssign, "ConvexHull.metal"},
    PassFamily{MeshPass::RegionSegmentAlias, MeshPass::RegionOutput, "Region.metal"},
    PassFamily{MeshPass::TopologyIdentityInit, MeshPass::TopologyIdentityAssign, "TopologyIdentity.metal"},
    PassFamily{MeshPass::ElementWorkHistogram, MeshPass::ElementWorkFinish, "ElementWorkSort.metal"},
    PassFamily{MeshPass::TopologyCollapseKeys, MeshPass::TopologyCollapseCenters, "TopologyCollapse.metal"},
    PassFamily{MeshPass::TopologySelection, MeshPass::TopologyGatherVertices, "MeshTopology.metal"},
    PassFamily{MeshPass::PositionVerticesGather, MeshPass::PositionVerticesGather, "VertexPositionEdit.metal"},
    PassFamily{MeshPass::SpaceEvenlyGather, MeshPass::CurveBetweenSelected, "EdgeChains.metal"},
    PassFamily{MeshPass::Circularize, MeshPass::Circularize, "Circularize.metal"},
    PassFamily{MeshPass::BeautifyCorners, MeshPass::BeautifyFlip, "Beautify.metal"},
    PassFamily{MeshPass::UnsubdivideEligible, MeshPass::UnsubdivideList, "Unsubdivide.metal"},
    PassFamily{MeshPass::FlattenGroups, MeshPass::FlattenGroups, "Flatten.metal"},
    PassFamily{MeshPass::PositionStatisticsGather, MeshPass::VertexSlideReference, "VertexPositionEdit.metal"},
    PassFamily{MeshPass::RecalculateNormalNeighbors, MeshPass::RecalculateNormalFlips, "RecalculateNormals.metal"},
    PassFamily{MeshPass::UnwrapNeighbors, MeshPass::UnwrapStamp, "Unwrap.metal"},
    PassFamily{MeshPass::PlanarFacePlanes, MeshPass::ListEditedVertices, "VertexPositionEdit.metal"},
    PassFamily{MeshPass::EditFaceAttribute, MeshPass::EditFaceAttribute, "FaceAttributeEdit.metal"},
    PassFamily{MeshPass::AttributeSelectionMasks, MeshPass::AttributeSelectionMasks, "AttributeField.metal"},
    PassFamily{MeshPass::OpElements, MeshPass::OpVoxels, "OpDrivers.metal", "", "Driver", true},
    PassFamily{MeshPass::OpPositions, MeshPass::OpPositions, "VertexPositionEdit.metal", "", "Driver", true},
    PassFamily{MeshPass::BakeTriangleCounts, MeshPass::BakeViewSurface, "Bake.metal"},
    PassFamily{MeshPass::BlurRows, MeshPass::BlurColumns, "ImageFilter.metal", "Image"},
    PassFamily{MeshPass::FieldBoundary, MeshPass::FieldConvertDomain, "AttributeField.metal", "Attribute"},
    PassFamily{MeshPass::SimplifyVertexSetup, MeshPass::SimplifyTrim, "Simplify.metal"},
    PassFamily{MeshPass::MeshletBoundsRefit, MeshPass::MeshletBoundsRefit, "MeshletBoundsRefit.metal"},
    PassFamily{MeshPass::TopologyGatherCorners, MeshPass::TopologyEdgeAttributes, "MeshTopology.metal"},
    PassFamily{MeshPass::LodNodeRefit, MeshPass::LodNodeRefit, "LodNodeRefit.metal"},
    PassFamily{MeshPass::SurfaceControls, MeshPass::SurfaceMeshlets, "AdaptiveSurface.metal"},
    PassFamily{MeshPass::SurfaceIndicators, MeshPass::SurfaceIndicators, "NormalIndicator.metal"},
    PassFamily{MeshPass::MeshletOwners, MeshPass::MeshletOwners, "MeshletOwners.metal"},
    PassFamily{MeshPass::MeshletBuildElements, MeshPass::MeshletBuildPrimitives, "MeshletBuild.metal"},
    PassFamily{MeshPass::CloneCopyByteRuns, MeshPass::CloneOffsetHandles, "MeshClone.metal"},
    PassFamily{MeshPass::PointClassify, MeshPass::PointSweep, "PointEdit.metal"},
    PassFamily{MeshPass::InstanceTransforms, MeshPass::PlaceCopies, "Instances.metal"},
    PassFamily{MeshPass::TransformSplats, MeshPass::TransformSplats, "SplatTransform.metal"},
    PassFamily{MeshPass::VoxelizeNearest, MeshPass::VoxelizeValues, "Voxelize.metal"},
    PassFamily{MeshPass::SurfaceCubes, MeshPass::ScatterPoints, "VolumeSurface.metal"},
    PassFamily{MeshPass::EditVoxels, MeshPass::SampleElements, "VolumeEdit.metal"},
};
constexpr const PassFamily &FamilyOf(MeshPass pass) {
    for (const auto &family : Families) {
        if (pass >= family.First && pass <= family.Last) return family;
    }
    return Families[Families.size()];
}
template<size_t I> constexpr auto KernelName = [] {
    constexpr auto &family = FamilyOf(MeshPass(I));
    constexpr std::string_view prefix{family.Prefix}, name = field::detail::EnumeratorName<MeshPass(I)>(), suffix{family.Suffix};
    field::fixed_string<prefix.size() + name.size() + suffix.size() + 1> out{};
    size_t at = 0;
    for (const auto part : {prefix, name, suffix}) {
        for (const auto c : part) out.Chars[at++] = c;
    }
    return out;
}();
constexpr auto PassFunctions = []<size_t... Is>(std::index_sequence<Is...>) {
    return std::array<std::pair<const char *, const char *>, sizeof...(Is)>{std::pair{FamilyOf(MeshPass(Is)).File, KernelName<Is>.c_str()}...};
}(std::make_index_sequence<size_t(MeshPass::Count)>{});
} // namespace

mtl::FunctionRef PassFunction(MeshPass pass) {
    // Apply OpenSubdiv non-manifold rules only for non-manifold subdivision.
    if (pass == MeshPass::TopologyGatherCornersNonmanifold) return {.Path = "MeshTopology.metal", .Name = "TopologyGatherCorners"};
    const auto &[file, name] = PassFunctions[size_t(pass)];
    mtl::FunctionRef function{.Path = file, .Name = name, .BinaryLinking = FamilyOf(pass).BinaryLinking};
    if (pass == MeshPass::TopologyGatherCorners) function.Constants.push_back({uint32_t(MeshTopologyConstant::Manifold), MTL::DataTypeBool, 1u});
    return function;
}

MeshPipelines::MeshPipelines(mtl::LibraryCache &libraries) : Libraries(libraries) {}

void MeshPipelines::PrewarmAsync() {
    if (PrewarmWorker.joinable()) return;
    PrewarmWorker = std::jthread([this](const std::stop_token &stop) {
        try {
            auto cache = Libraries.PrewarmCache();
            for (size_t i = 0u; i < PassFunctions.size() && !stop.stop_requested(); ++i) {
                {
                    const std::scoped_lock lock{Mutex};
                    if (Pipelines[i]) continue;
                }
                try {
                    mtl::ComputePipeline pipeline{*cache, PassFunction(MeshPass(i))};
                    const std::scoped_lock lock{Mutex};
                    if (pipeline.PipelineState && !Pipelines[i]) Pipelines[i].emplace(std::move(pipeline));
                } catch (...) {
                    // Retry failed compilation on foreground use for diagnostics.
                }
            }
        } catch (...) {
            // Compile on demand without a pipeline archive.
        }
    });
}

const mtl::ComputePipeline &MeshPipelines::operator[](MeshPass pass) const {
    const auto index = size_t(pass);
    const std::scoped_lock lock{Mutex};
    auto &pipeline = Pipelines.at(index);
    if (!pipeline) {
        const profile::CpuScope scope{"MeshPipelineCreate"};
        pipeline.emplace(Libraries, PassFunction(pass));
    }
    return *pipeline;
}

MeshPipelines &GetMeshPipelines(state::Registry &r) { return r.Resources.get<mtl::Gpu>().emplace<MeshPipelines>(r.Resources.get<mtl::LibraryCache>()); }
const MeshPipelines &GetMeshPipelines(const state::Registry &r) { return r.Resources.get<mtl::Gpu>().get<const MeshPipelines>(); }
