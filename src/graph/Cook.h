#pragma once

#include "action/ActionSchema.h"
#include "gpu/Transform.h"
#include "graph/GraphSchema.h"
#include "mesh/GeometrySelection.h"

#include <functional>
#include <map>
#include <optional>

namespace state {
struct Registry;
enum class Entity : uint32_t;
} // namespace state

namespace store {
struct Hash128;
} // namespace store

struct MeshTopologyTask;
struct SurfacePose;
enum class EventPass;
namespace MTL {
class Texture;
} // namespace MTL

// Count graph evaluations, executed nodes and cached images per pass.
struct CookCount {
    uint64_t Value{}, Nodes{}, Images{};
};
// Sorted meshes evaluated solely for timeline changes.
struct TimeCooks {
    std::vector<state::Entity> Meshes;
};

void RegisterGraphHandlers(state::Registry &);
// Consume changes since the previous call and rebuild affected plans.
// Frame and Settle passes evaluate changed graphs and timeline dependencies.
// Restore uses results from the restored frame.
void SettleGeometryGraphs(state::Registry &, EventPass);
// Return sorted meshes with direct or transitive timeline dependencies.
std::vector<state::Entity> TimeDependentMeshes(const state::Registry &);
struct ShutterSample {
    double BaseFrame;
    std::map<state::Entity, std::vector<int64_t>> Ids;
};
namespace graph {
struct CookPlan;
}
// Reuse the dependency order and any plans ending at a control cage across samples.
// Pass cages in entity order and keep the requested meshes and graphs stable across reads.
class FrameReader {
    state::Registry &R;
    std::span<const state::Entity> Meshes;
    std::vector<graph::CookPlan> Targets;
    std::vector<std::pair<state::Entity, const graph::CookPlan *>> Plans;

public:
    FrameReader(state::Registry &, std::span<const state::Entity> meshes, std::span<const state::Entity> cages = {});
    FrameReader(const FrameReader &) = delete;
    ~FrameReader();
    // Pass records in request order and restore mesh storage afterward.
    void Read(double frame, const std::function<void(std::span<const uint32_t>)> &, ShutterSample * = nullptr) const;
};
// Extract placements from the point records in a transient evaluation.
std::vector<std::vector<Transform>> ReadPlacements(state::Registry &, std::span<const uint32_t>);
// The shaded preview is separate from the editable cage in Edit mode.
state::Entity SurfaceMesh(const state::Registry &, state::Entity mesh);
bool MatchesSurface(const state::Registry &, state::Entity mesh, uint32_t record);
bool MaterializeSurface(state::Registry &, state::Entity mesh);
bool SurfacePoseOf(const state::Registry &, state::Entity mesh, SurfacePose &);
bool SampleSurfacePoints(state::Registry &, std::span<const state::Entity> meshes, double frame, double base, uint32_t slot);
std::optional<uint32_t> SurfaceLevel(const state::Registry &, state::Entity mesh);
// Resolve the control meshes of terminal surfaces, then restore in-place storage.
using SurfaceInputs = std::map<state::Entity, uint32_t>;
void ReadSurfaceInputs(state::Registry &, const std::function<void(SurfaceInputs)> &);
// Record published transforms for the next pass before clearing registry changes.
void RecordWorldTransformChanges(state::Registry &);
// Save the final store hash for single-mesh passes.
void FinishCookPass(state::Registry &);
// Capture pending Source states at the end of a history step.
void FinishSourceStates(state::Registry &);
// Return sorted state hashes referenced by Source nodes and node results.
std::vector<store::Hash128> DocumentStates(const state::Registry &);
// At step end, record listed states and states referenced by changed components in history.
// Release other newly cached states.
void RecordMeshStates(state::Registry &, std::span<const store::Hash128> states = {});
// Reopen an unedited Source to include external record writes in the step's final state.
void ReopenSourceState(state::Registry &, state::Entity mesh_entity);
// Reevaluate from this node after writing literals to the op value store.
void InvalidateNode(state::Registry &, state::Entity node);
// Reevaluate readers of the changed textures.
void NoteImageTextures(state::Registry &, std::span<const state::Entity> images);
// Report dependencies since ClearCookDependence.
bool CooksDependOnEarlierCooks(const state::Registry &);
void ClearCookDependence(state::Registry &);
// Clear preview node tracking and exact restore states at the end of a history step.
void EndCookStep(state::Registry &);

namespace graph {
// Keep Hold alive while drawing the image or its opaque view.
struct ImageTextures {
    MTL::Texture *Image, *Shown;
    uint32_t Width, Height;
    std::shared_ptr<const void> Hold;
};
// Return the occurrence image at the cook frame, if available.
// Reevaluate stale inputs without publishing.
std::optional<ImageTextures> OccurrenceImageOf(state::Registry &, state::Entity mesh, std::span<const state::Entity> path);

// An absent In selects all elements.
struct TopologyInput {
    std::optional<SelectionSource> In;
    Element Domain{Element::Vertex};
};
// A missing optional task or empty task list indicates a node fault.
MeshTopologyTask PlanTopology(state::Registry &, const action::mesh::Delete &, uint32_t id, const TopologyInput &);
MeshTopologyTask PlanTopology(state::Registry &, const action::mesh::Dissolve &, uint32_t id, const TopologyInput &);
std::optional<MeshTopologyTask> PlanTopology(state::Registry &, const action::mesh::Merge &, uint32_t id, const TopologyInput &);
MeshTopologyTask PlanTopology(state::Registry &, const action::mesh::Wireframe &, uint32_t id, const TopologyInput &);
MeshTopologyTask PlanTopology(state::Registry &, const action::mesh::Bevel &, uint32_t id, const TopologyInput &);
MeshTopologyTask PlanTopology(state::Registry &, const action::mesh::TrisToQuads &, uint32_t id, const TopologyInput &);
MeshTopologyTask PlanTopology(state::Registry &, const action::mesh::SplitFaces &, uint32_t id, const TopologyInput &);
MeshTopologyTask PlanTopology(state::Registry &, const action::mesh::FlipNormals &, uint32_t id, const TopologyInput &);
MeshTopologyTask PlanTopology(state::Registry &, const action::mesh::Split &, uint32_t id, const TopologyInput &);
MeshTopologyTask PlanTopology(state::Registry &, const action::mesh::Duplicate &, uint32_t id, const TopologyInput &);
std::optional<MeshTopologyTask> PlanTopology(state::Registry &, const Extrude &, uint32_t id, const TopologyInput &);
std::optional<MeshTopologyTask> PlanTopology(state::Registry &, const action::mesh::Subdivide &, uint32_t id, const TopologyInput &);
MeshTopologyTask PlanTopology(state::Registry &, const action::mesh::EdgeSplit &, uint32_t id, const TopologyInput &);
MeshTopologyTask PlanTopology(state::Registry &, const action::mesh::Poke &, uint32_t id, const TopologyInput &);
MeshTopologyTask PlanTopology(state::Registry &, const action::mesh::Inset &, uint32_t id, const TopologyInput &);
MeshTopologyTask PlanTopology(state::Registry &, const action::mesh::Solidify &, uint32_t id, const TopologyInput &);
MeshTopologyTask PlanTopology(state::Registry &, const action::mesh::ConnectVertices &, uint32_t id, const TopologyInput &);
} // namespace graph
