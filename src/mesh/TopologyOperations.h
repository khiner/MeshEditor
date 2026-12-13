#pragma once
#include "mesh/MeshTopology.h"
#include "mesh/Subdivision.h"

#include <functional>

struct Mesh;
enum class PlaneSideKind : uint32_t;
namespace mtl {
struct ComputeChain;
}
enum class GeometrySeparateMode : uint8_t { Selected,
                                            LooseParts,
                                            Material };
enum class GeometryMergeMode : uint8_t { Center,
                                         First,
                                         Last,
                                         Collapse,
                                         ByDistance };

// Keep the first connected component or last material group in the original object.
std::vector<MeshTopologyTask> SeparateGeometryTasks(state::Registry &, const Mesh &, const GeometrySelection &, GeometrySeparateMode);
// Bridge two open or two closed chains, or fill one even closed chain with a grid.
// Pass the task to `then` after mesh reads complete.
void RecordBridgeEdgeLoopsTask(state::Registry &, mtl::ComputeChain &, const Mesh &, const GeometrySelection &, std::function<void(std::optional<MeshTopologyTask>)> then);
void RecordGridFillTask(state::Registry &, mtl::ComputeChain &, const Mesh &, const GeometrySelection &, uint32_t span, std::function<void(std::optional<MeshTopologyTask>)> then);
// Split selected edges to a maximum `length` and return none when all are strictly shorter.
std::optional<MeshTopologyTask> SubdivideLengthTask(state::Registry &, const Mesh &, const GeometrySelection &, float length);
// Require a closed mesh and add `cuts` vertices per edge along patches interpolating derived corner normals.
std::vector<MeshTopologyTask> SmoothSurfaceTasks(const Mesh &, uint32_t cuts);
// Evaluate levels sequentially and set AddsHoles when the plan creates a hole mask for excluded boundary faces.
struct SubdivisionPlan {
    std::vector<MeshTopologyTask> Levels;
    uint32_t HoleAttribute;
    bool AddsHoles;
};
SubdivisionPlan PlanSubdivision(MeshStore &, uint32_t id, uint32_t levels, const SubdivisionRules &);
// Delete marked faces after all levels and release any plan-created mask.
// Return none without marked faces.
std::optional<MeshTopologyTask> HoleTask(MeshStore &, uint32_t id, uint32_t attribute, bool temporary);
// Require at least four nondegenerate selected vertices for hull replacement.
std::vector<MeshTopologyTask> ConvexHullTasks(state::Registry &, const Mesh &, const GeometrySelection &);
// Pass the hull tasks to `then` after submission.
void RecordConvexHullTasks(state::Registry &, mtl::ComputeChain &, const Mesh &, const GeometrySelection &, std::function<void(std::vector<MeshTopologyTask>)> then);
// Fill boundary loops up to `sides` edges (zero for unlimited) or use selected chains or points as one face.
// Call `then` with the task or none after submission.
void RecordFillTask(state::Registry &, mtl::ComputeChain &, const Mesh &, const GeometrySelection &, uint32_t sides, std::function<void(std::optional<MeshTopologyTask>)> then);
MeshTopologyTask ExtrudeStepsTask(const Mesh &, const GeometrySelection &, Element, uint32_t steps, const mat3 &, vec3 translation, vec3 center);
// Cut edges spanning opposite sides beyond tolerance and snap all vertices within tolerance to the plane.
MeshTopologyTask PlaneCutTask(const Mesh &, vec3 point, vec3 normal);
// Pass `then` a task to remove vertices on the specified side with their edges and faces or none when that side is empty.
void RecordPlaneSideDeleteTask(state::Registry &, mtl::ComputeChain &, const Mesh &, vec3 point, vec3 normal, PlaneSideKind, float tolerance, std::function<void(std::optional<MeshTopologyTask>)> then);
MeshTopologyTask KnifeTask(const Mesh &, const mat4 &mesh_to_clip, vec2 extent, vec2 start, vec2 end);
// Use a selected reference vertex to determine the survivor and position for First, Last and Center.
std::optional<MeshTopologyTask> MergeTask(state::Registry &, const Mesh &, const GeometrySelection &, GeometryMergeMode, float distance, uint32_t reference);
// Require closed inputs and an orientation-preserving transform from the second mesh into the first mesh's space.
std::optional<MeshTopologyTask> BooleanTask(const Mesh &first, const Mesh &second, BooleanOperation, const mat3 &rotation, vec3 translation);
