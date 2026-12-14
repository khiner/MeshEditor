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
// Evaluate time-dependent meshes and their dependencies at the specified frame without publishing.
// Pass records to `read` in request order and restore mesh storage afterward.
void ReadAtFrame(state::Registry &, std::span<const state::Entity> meshes, double frame, const std::function<void(std::span<const uint32_t>)> &read, std::span<const state::Entity> cages = {}, ShutterSample *shutter = nullptr);
// Extract placements from the point records in a transient evaluation.
std::vector<std::vector<Transform>> ReadPlacements(state::Registry &, std::span<const uint32_t>);
// Pass first-input records to `read` in request order with InvalidOffset for unavailable results.
// Use copies for cached inputs subject to later in-place edits and restore mesh storage afterward.
void ReadNodeInputs(state::Registry &, std::span<const state::Entity> nodes, const std::function<void(std::span<const uint32_t>)> &read);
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
