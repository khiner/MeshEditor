#pragma once
#include "gpu/PointEdit.h"
#include "graph/Graph.h"
#include "mesh/MeshCreate.h"

namespace graph {
inline PointEdit PointJob(SetRadius p) { return {.Op = PointOp::Radius, .Factor = p.Radius}; }
inline PointEdit PointJob(SetCurveTangent p) { return {.Op = PointOp::Tangent, .Tangent = p.Tangent}; }
inline PointEdit PointJob(PointsToCurves) { return {.Op = PointOp::Connect}; }
inline PointEdit PointJob(ReverseCurves) { return {.Op = PointOp::Reverse}; }
inline PointEdit PointJob(SubdivideCurve p) { return {.Op = PointOp::Split, .Factor = p.Factor}; }
inline PointEdit PointJob(CurveToPoints p) { return {.Op = PointOp::Sample, .Resolution = p.Resolution}; }
inline PointEdit PointJob(CurveToMesh p) { return {.Op = PointOp::Sweep, .Resolution = p.Resolution, .Sides = p.Sides}; }
inline PointEdit PointJob(action::mesh::Delete) { return {.Op = PointOp::Delete}; }
inline PointEdit PointJob(action::mesh::Duplicate) { return {.Op = PointOp::Duplicate}; }

struct PointTask {
    uint32_t Id;
    std::optional<GeometryMasks> Mask;
    bool Publish;
    std::optional<std::expected<uint32_t, NodeFault>> *Result;
    bool Cyclic{};
    std::string Copies{};
};
struct PointBatch {
    std::vector<PointTask> Tasks;
    std::vector<PointEdit> Jobs;
    std::vector<uint32_t> Inputs;
    bool Execute(state::Registry &, mtl::ComputeChain &);
};
} // namespace graph
