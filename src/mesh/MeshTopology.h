#pragma once
#include "Range.h"

#include "gpu/MeshTopologyOp.h"
#include "gpu/NamedAttributeRef.h"
#include "gpu/SurfacePose.h"
#include "mesh/GeometrySelection.h"
#include <functional>
#include <optional>

// Create missing Boolean output attributes on the destination domain.
struct TopologyOutput {
    std::string Name;
    AttributeDomain Domain;
};
using TopologyOutputs = std::array<std::optional<TopologyOutput>, MaxTopologyOutputs>;

template<typename T> struct BufferArena;
struct SubdivisionStencil {
    BufferArena<uint32_t> *Arena{};
    Range Data{};
    uint32_t Count{}, Span{}, Headers{};
    SurfaceControl Control{};
};

struct MeshTopologyTask {
    uint32_t SourceId;
    MeshTopologyOp Op;
    // Combine with SourceId into a new mesh.
    uint32_t SecondSourceId{InvalidOffset};
    // Decimate collapses elected SimplifyJob edges.
    SlotOffset Simplify{};
    float Param0{}, Param1{};
    // Use Float attributes for per-element overrides and scalar parameters otherwise.
    NamedAttributeRef Param0Attribute{}, Param1Attribute{};
    uint32_t Flags{};
    uint32_t Steps{1};
    // Non-manifold subdivision preserves base vertex descendants below this count at every level.
    uint32_t BaseVertexCount{};
    uint32_t BoundaryHoleAttribute{InvalidOffset}; // Face mask written by the base subdivision level
    SubdivisionStencil *Stencil{};
    uint32_t TargetVertex{InvalidOffset};
    vec3 TargetPosition{};
    // Apply the transform to copies or the second Boolean operand and use the plane for cutting.
    mat3 CopyRotation{};
    vec3 CopyTranslation{};
    vec3 PlaneNormal{};
    float PlaneOffset{};
    // Use mesh-to-clip coordinates with pixel extent and segment endpoints.
    mat4 ScreenTransform{};
    vec2 Extent{}, KnifeStart{}, KnifeEnd{};
    // Order lattice vertices with grid points before body centers.
    std::array<uint32_t, 3> LatticeSize{};
    // Measured counts override operator bounds.
    std::optional<uvec3> Outputs{};
    // Store vertex count, boundary length, span, attribute source, boundary handles and primitive count before loops.
    // Each loop pairs vertices with source halfedges, with InvalidOffset for new edges and length two for wires.
    // Grid interiors derive from boundary positions on the GPU and other lists append no vertices.
    // AppendedBase + i denotes new vertex i above existing handles.
    uint32_t AppendedBase{};
    // Prefix edge and selection lists with counts and store selections as element handles.
    // Pair each edge with its cut count or junction vertex.
    // Append partition tables to cut counts and restrict FlipNormals to explicit faces when supplied.
    // ReplaceFaces lists the removal count and vertices followed by source face count and offsets.
    // Each face record stores the source face and polygon count followed by corner counts and corner-edge pairs.
    std::vector<uint32_t> List{};
    // None reads all domains and Vertex derives edges and faces while Edge and Face preserve their masks.
    // Empty masks select nothing unless TopologyFlagSelectAll selects all live elements.
    Element SelectionElement{Element::None};
    SelectionSource Selection{};
    std::optional<GeometryMasks> SelectionOutput{};
    // Recompute the other two domains from this domain over edited blocks unless None.
    Element StoreSelectionSource{Element::None};
    TopologyOutputs NodeOutputs{};
    // Keep base positions and emit placement attributes for deferred displacement.
    bool Places{};
};

struct ExtrusionSource {
    uint32_t Output, Source;
    vec3 Normal;
    bool operator==(const ExtrusionSource &) const = default;
};

// Double label rounds after each convergence check.
constexpr uint32_t LabelRounds{16};

struct MeshStore;
struct MeshTopologyPushConstants;
MeshTopologyPushConstants TopologyPushConstants(const MeshStore &);
// Return two displacement vectors per unit parameter and an affected flag per vertex.
std::array<uint32_t, 3> PlacementAttributes(const MeshStore &, uint32_t id);
std::vector<uint32_t> PlacedVertices(const MeshStore &, uint32_t id);
// Publish emitted selection to the record's store masks as in editor operations.
void PublishStoreSelection(const MeshStore &, MeshTopologyTask &);

namespace state {
struct Registry;
} // namespace state
namespace mtl {
struct ComputeChain;
} // namespace mtl
struct MeshTopologyEdit;
struct GeometryTopologyResult {
    uint32_t GeometryId{};
    bool Changed{};
};

// Run independent edits against common canonical inputs without viewport, object, history or render updates.
// Return destination records and change flags, preserving untouched handles.
// Pass each chunk's first task index to `constructed` before publication and `finish` afterward, defaulting to FinishAll.
std::vector<GeometryTopologyResult> ExecuteGeometryTopology(state::Registry &, std::span<const MeshTopologyTask>, const std::function<void(mtl::ComputeChain &, std::span<MeshTopologyEdit>, uint32_t first)> &finish = {}, const std::function<void(std::span<const MeshTopologyEdit>, uint32_t first)> &constructed = {});

// Execute sequentially and return a result per stage including no-ops.
// Later stages may retire earlier handles.
std::vector<GeometryTopologyResult> ExecuteGeometryTopologyStages(state::Registry &, std::span<const MeshTopologyTask>);

// Return new Boolean meshes after collapsing zero-length edges from coincident crossings or none for unchanged inputs.
std::vector<std::optional<uint32_t>> ExecuteGeometryBooleans(state::Registry &, std::span<const MeshTopologyTask>);
