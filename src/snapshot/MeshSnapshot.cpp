#include "graph/GeometryCache.h"
#include "graph/Graph.h"
#include "graph/MaterialGraphs.h"
#include "graph/NodeTheme.h"
#include "mesh/MeshComponents.h"
#include "mesh/TetBuffers.h"
#include "render/MaterialComponents.h"
#include "scene/Entity.h"
#include "selection/SelectionComponents.h"
#include "snapshot/SnapshotRegistration.h"
#include "viewport/InteractionComponents.h"
#include "viewport/ViewportEvents.h"

namespace snapshot::detail {

void RegisterMesh(Tables &tables) {
    // Restore graph outputs, occurrence results, Boolean placements and owned entities directly.
    // Recompute only plans.
    Classify(
        tables,
        Concat(
            TypeList<
                MeshActiveElement, MeshHandle, EvaluatedMesh, VertexStoreId, MeshElementSelection, MeshMaterialAssignment,
                MeshMaterialSlotSelection, TetBuffers,
                graph::GraphNode, graph::NodeInputs, graph::GeometryGraph, graph::GraphNodes, graph::GraphActive, graph::NodeBypassed, graph::GraphLayout, graph::SubgraphItems, graph::SubgraphInterface, graph::Subgraph, graph::NodeError, graph::NodeErrors, graph::CacheLink, graph::SourceState, graph::NodeResult, graph::NodeResults, graph::NodeTopology, graph::NodeTopologies, graph::NodeHandle, graph::NodeHandles, graph::OperationHandle, graph::SelectionEditing, graph::BooleanPlacement, graph::BooleanPlacements, graph::GraphPlacements, graph::GraphOwnedMesh, graph::NodeTheme, graph::InlineSelection, graph::PublishSelection, graph::OpValueBlock, graph::MaterialGraph>{},
            graph::NodeKinds{}
        ),
        TypeList<>{},
        TypeList<MeshGeometryDirty, MeshPositionsChanged, AuthoredCornerNormals, graph::CookPlan, graph::TimeReads, graph::TexcoordWriters, graph::StagedNode, graph::ItemNode, graph::MaterialProgram>{}
    );
}
} // namespace snapshot::detail
