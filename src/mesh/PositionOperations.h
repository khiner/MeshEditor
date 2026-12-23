#pragma once

#include "Range.h"
#include "gpu/VertexPositionEditPushConstants.h"
#include "mesh/GeometrySelection.h"
#include "mesh/MeshClosure.h"

struct MeshStore;
struct MeshPipelines;
namespace mtl {
struct ComputePipeline;
template<typename P> struct Driver;
using ComputeDriver = Driver<ComputePipeline>;
} // namespace mtl

struct PositionOperationTarget {
    uint32_t StoreId;
    SelectionSource Selection, Excluded;
    Affine World{};
    uint32_t Reference{InvalidOffset};
    // Ignore Selection and include all elements.
    bool Every{};
};
struct PositionWarp {
    quat Orientation{1, 0, 0, 0};
    vec3 Center{};
    float OffsetAngle{}, Min{-1.f}, Max{1.f};
    bool AutoRange{true};
};
struct PositionBend {
    quat Orientation{1, 0, 0, 0};
    vec3 Center{};
    float OffsetAngle{}, Radius{1.f};
};
// Reflect through Pivot before Delta using the unit Mirror normal or zero to disable reflection.
struct PositionTransform {
    Transform Delta{};
    vec3 Pivot{}, Mirror{};
    bool AlignHandles{};
};
struct PositionRandomize {
    float Uniform{}, Normal{};
    uint32_t Seed{};
};
struct PositionSlide {
    vec3 Direction{1, 0, 0};
    bool Even{}, Flipped{};
};
struct PositionSymmetry {
    float Threshold{.05f};
    bool Center{true};
};
struct PositionCurve {
    bool Extend{};
};
struct PositionCircle {
    float Radius{}, Angle{};
};
// Read uploaded Attributes and Images at each vertex.
struct PositionProgram {
    const mtl::ComputeDriver *Driver;
    OpCall Call;
    std::vector<OpAttributeRef> Attributes;
    std::vector<OpImageTexture> Images;
};
// Scale First by the edit factor and Second by SecondFactor.
struct PositionPlacement {
    NamedAttributeRef First, Second;
    float SecondFactor{};
};
struct PositionOperationOptions {
    uint32_t Axes{7u}, Flags{};
    vec3 Direction{}, Gradient{}, Center{};
    std::optional<PositionWarp> Warp;
    std::optional<PositionBend> Bend;
    std::optional<PositionRandomize> Randomize;
    std::optional<PositionSlide> Slide, EdgeSlide;
    std::optional<PositionSymmetry> SnapSymmetry;
    std::optional<PositionCurve> Curve;
    std::optional<PositionCircle> Circle;
    std::optional<PositionTransform> Transform;
    std::optional<PositionPlacement> Placement;
    // Use a vertex attribute or first program output for positions or for smoothing, shrink/fatten and randomization factors.
    // Default to `factor` for scalar inputs.
    std::variant<std::monostate, NamedAttributeRef, PositionProgram> Input;
    uint32_t Shape{};
    std::optional<float> SphereRadius{}; // Default to the mean distance of selected vertices
};
struct PositionOperationChange {
    std::vector<uint32_t> Vertices; // Ascending handles, empty for GPU enumeration with Every
    std::vector<Range> Ranges;
    bool Every{};
};
bool PlansFromMesh(PositionEditOp, const PositionOperationOptions &);
struct PositionPlan;
// Call `then` with the host plan after the mesh reads complete.
void RecordPositionPlan(const MeshStore &, const MeshPipelines &, mtl::ComputeChain &, const PositionOperationTarget &, PositionEditOp, const PositionOperationOptions &, std::function<void(std::shared_ptr<const PositionPlan>)> then);
// Submit and refresh derived geometry before subsequent operations.
// Supply `plan` to avoid a separate planning chain.
std::optional<PositionOperationChange> EncodePositionOperations(MeshStore &, MeshPipelines &, mtl::ComputeChain &, const PositionOperationTarget &, PositionEditOp, float factor, uint32_t repeat = 1u, const PositionOperationOptions & = {}, const PositionPlan *plan = nullptr);
struct FaceAttributeOperationChange {
    ClosureSeed Faces;
};
// Submission completes UV or color permutation and UV tangent invalidation.
// Returned face work belongs to the caller's chain and requires no further refresh.
// Colors and opacity, or the named texture coordinates, that a mesh stores on corners.
std::vector<uint32_t> CycledAttributes(const MeshStore &, uint32_t id, bool colors, std::string_view uv_map);
std::optional<FaceAttributeOperationChange> EncodeFaceAttributeOperation(MeshStore &, MeshPipelines &, mtl::ComputeChain &, const PositionOperationTarget &, bool colors, std::string_view uv_map, uint32_t operation);
