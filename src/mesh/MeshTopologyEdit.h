#pragma once

#include "mesh/ConnectivityEditWork.h"
#include "mesh/MeshClosure.h"
#include "mesh/MeshTopology.h"
#include "mesh/TopologyOutputHandles.h"

namespace mtl {
struct ComputeChain;
} // namespace mtl
struct PrimitiveListReferences;
struct SpatialFaceWork;
struct TopologyReadView;

inline constexpr uint32_t TopologyScratchWords = 64u << 10;

// Reserve source corners and triangles until render repair completes and restore canonical storage on cancellation.
struct MeshTopologyEdit {
    // Read vertex ordinals, source handles and normals before publication.
    std::vector<ExtrusionSource> ExtrusionSources(state::Registry &) const;
    // KeepSelectedFaces and Boolean create meshes while other tasks edit in place.
    // Unchanged edits omit Output.
    static std::vector<MeshTopologyEdit> Construct(state::Registry &, mtl::ComputeChain &, std::span<const MeshTopologyTask>);
    MeshTopologyEdit(MeshTopologyEdit &&) noexcept;
    ~MeshTopologyEdit();
    // Publish all constructed edits together.
    // Until submission, avoid reading normals or sectors on the host and writing recorded inputs.
    static void PublishAll(state::Registry &, std::span<MeshTopologyEdit>);
    // Finish edits in order, retire in-place sources and batch selection updates.
    // Read refreshed selection after the next submission.
    static void FinishAll(state::Registry &, std::span<MeshTopologyEdit *const>);

    mtl::ComputeChain &Chain;
    uint32_t SourceId;
    uint32_t StoreId; // SourceId for in-place edits
    MeshTopologyOp Op;
    uint32_t OriginalClassMode{};
    std::unique_ptr<TopologyOutputHandles> Output;
    std::unique_ptr<ConnectivityEditWork> Repair;
    // Include previous triangles throughout the affected shading neighborhood.
    FaceTriangles ChangedTriangles;
    // Track sector root blocks that repair may retire before pose caches update.
    std::vector<uint32_t> OldCornerBlocks;
    ElementWork RetiredEdges{};
    uint32_t AddedTriangleCount{};
    uint32_t FirstTriangle{};
    // Triangle t inherits ownership from SourceTriangles.Offset + t - FirstTriangle in scratch.
    // Reserve these identities through completion.
    Range SourceTriangles{};

private:
    struct Closures;
    struct Group;
    struct Prepared;
    // Retain plan buffers through Complete.
    std::unique_ptr<Prepared> Plan;
    bool OwnsSource{}; // Release the combined Boolean source during completion
    std::array<std::vector<uint32_t>, 2> RepairedBlocks; // Edges, faces
    bool Published{}, Finished{};
    std::optional<GeometryMasks> SelectionOutput;
    Element StoreSelectionSource;
    TopologyOutputs NodeOutputs;
    uint32_t BoundaryHoleAttribute;
    SubdivisionStencil *Stencil;
    bool Places;
    MeshTopologyEdit(mtl::ComputeChain &, const MeshTopologyTask &);
    std::optional<Closures> RecordClosures(state::Registry &, const MeshTopologyTask &, std::optional<PrimitiveListReferences>, const SpatialFaceWork *);
    bool FinishClosures(const MeshTopologyTask &, Closures &);
    // Use `view` for in-place source reads when planning count passes.
    void PrepareCounts(state::Registry &, const MeshTopologyTask &, Closures &, const std::shared_ptr<const TopologyReadView> &view);
    void ReadCounts();
};
