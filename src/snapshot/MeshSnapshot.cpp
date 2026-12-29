#include "graph/GeometryCache.h"
#include "graph/MaterialGraphs.h"
#include "graph/NodeTheme.h"
#include "mesh/MeshComponents.h"
#include "render/MaterialComponents.h"
#include "scene/Entity.h"
#include "selection/SelectionComponents.h"
#include "snapshot/SnapshotRegistration.h"
#include "viewport/ViewportEvents.h"

namespace snapshot::detail {

void RegisterMesh(Tables &tables) {
    // Restore graph outputs, occurrence results, Boolean placements and owned entities directly.
    // Recompute only plans.
    Classify(
        tables,
        Concat(
            TypeList<
                MeshActiveElement, MeshActiveVertex, MeshHandle, EvaluatedMesh, VertexStoreId, MeshElementSelection, ExciteSelectionBaseline, MeshMaterialAssignment,
                MeshMaterialSlotSelection, TetBuffers,
                graph::GraphNode, graph::NodeInputs, graph::GeometryGraph, graph::GraphNodes, graph::GraphActive, graph::NodeBypassed, graph::GraphLayout, graph::SubgraphItems, graph::SubgraphInterface, graph::Subgraph, graph::NodeError, graph::Inner<graph::NodeError>, graph::CacheLink, graph::SourceState, graph::NodeResult, graph::Inner<graph::NodeResult>, graph::NodeTopology, graph::Inner<graph::NodeTopology>, graph::NodeHandle, graph::Inner<graph::NodeHandle>, graph::OperationHandle, graph::SelectionEditing, graph::BooleanPlacement, graph::Inner<graph::BooleanPlacement>, graph::GraphPlacements, graph::GraphOwnedMesh, graph::NodeTheme, graph::InlineSelection, graph::PublishSelection, graph::AppendedNode, graph::OpValueBlock, graph::MaterialGraph, graph::HeldResult, graph::Inner<graph::HeldResult>, graph::AudioGraph>{},
            graph::NodeKinds{}
        ),
        TypeList<>{},
        TypeList<MeshGeometryDirty, MeshPositionsChanged, AuthoredCornerNormals, graph::CookPlan, graph::TimeReads, graph::TexcoordWriters, graph::StagedNode, graph::StartParameters, graph::ItemNode, graph::MaterialProgram, graph::MaterialVolume>{}
    );
}
} // namespace snapshot::detail
