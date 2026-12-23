#include "mesh/SharpnessOperations.h"
#include "gpu/SharpEdgesByAngleJob.h"
#include "mesh/CornerClassBatch.h"
#include "mesh/MeshStore.h"
#include "mesh/Neighborhood.h"
#include "mesh/NormalDeriveGpu.h"
#include "state/Registry.h"

namespace {
struct SharedClasses {
    CornerClassBatch Batch;
    bool Planned{};
};
struct SharpnessWork {
    uint32_t StoreId;
    Element Source;
    MeshClosure Neighborhood{};
    SharpnessOperationChange Change{};
    std::shared_ptr<SharedClasses> Classes{};
    std::function<void(std::optional<SharpnessOperationChange>)> Then;
};
struct ClassifyEntry {
    MeshStore::CornerClassRequest Request;
    SharpnessWork *Work;
};
void GatherClassification(state::Registry &r, mtl::ComputeChain &chain, SharpnessWork &work, const MeshStore::CornerClassRequest &request) {
    // Reserve up to one word per affected corner block.
    chain.Gather(&GetMeshPipelines(r)[MeshPass::CornerClassificationCount], std::vector{ClassifyEntry{request, &work}}, 2u * uint64_t(request.Incoming) + 64u, [&r, &chain](std::vector<ClassifyEntry> entries) {
        const auto requests = entries | std::views::transform(&ClassifyEntry::Request) | std::ranges::to<std::vector>();
        const auto batch = std::make_shared<SharedClasses>(r.Resources.get<MeshStore>().EncodeCornerClassification(r, chain, requests));
        for (const auto &gathered : entries) gathered.Work->Classes = batch;
    });
}
// Derive corner classification, triangles and normals after neighborhood expansion and call `Then` after bounds.
void RecordFaceNeighborhood(state::Registry &r, mtl::ComputeChain &chain, std::shared_ptr<SharpnessWork> work, ClosureSeed vertices) {
    chain.Lane(work->StoreId, [&] {
        work->Neighborhood = EncodeVertexClosure(r, chain, work->StoreId, vertices);
        work->Neighborhood.EncodeIncidence(r, chain, work->StoreId, Element::Face);
    });
    chain.AfterSubmit([&r, &chain, work] {
        const auto id = work->StoreId;
        auto &neighborhood = work->Neighborhood;
        neighborhood.Finish(chain);
        if (!neighborhood.Counts[0]) return work->Then({});
        chain.Lane(id, [&] {
            work->Change = {EncodeFaceTriangles(r, chain, id, neighborhood.Seed(Element::Face))};
            GatherClassification(r, chain, *work, {id, neighborhood.Elements[0], neighborhood.Counts[0], neighborhood.Counts[1], work->Source == Element::None});
        });
        chain.AfterSubmit([&r, &chain, work] {
            const auto id = work->StoreId;
            const auto &neighborhood = work->Neighborhood;
            // Plan classification once before any participating edit derives normals.
            if (!std::exchange(work->Classes->Planned, true)) r.Resources.get<MeshStore>().PlanCornerClassification(r, chain, work->Classes->Batch);
            chain.Lane(id, [&] {
                work->Change.Triangles.Finish(chain);
                EncodeDeriveMeshNormals(r, chain, chain.Scratch, std::array{LocalNormalWork{id, neighborhood.Elements[0], neighborhood.Counts[0], neighborhood.Elements[2], neighborhood.Counts[2]}});
            });
            chain.AfterSubmit([work] { work->Then(work->Change); });
        });
    });
}
void RecordSharpnessEdit(state::Registry &r, mtl::ComputeChain &chain, uint32_t id, EditSharpnessOperation operation, Element source, bool value, float angle, GeometrySelection selection, std::vector<uint32_t> vertex_edges, std::function<void(std::optional<SharpnessOperationChange>)> then) {
    auto work = std::make_shared<SharpnessWork>(SharpnessWork{.StoreId = id, .Source = source, .Then = std::move(then)});
    chain.AfterSubmit([&r, &chain, operation, value, angle, selection = std::move(selection), vertex_edges = std::move(vertex_edges), work] {
        auto &meshes = r.Resources.get<MeshStore>();
        const auto id = work->StoreId;
        const auto source = work->Source;
        if (operation == EditSharpnessOperation::SetSelectedFaces) meshes.SetSharp(id, SharpFaceName, selection.Faces, value);
        else if (operation == EditSharpnessOperation::SetSelectedEdges) meshes.SetSharp(id, SharpEdgeName, selection.Edges, value);
        else if (operation == EditSharpnessOperation::SetVertexEdges) meshes.SetSharp(id, SharpEdgeName, vertex_edges, value);
        else if (operation == EditSharpnessOperation::SetAllFaces) meshes.SetAllSharp(id, SharpFaceName, value);
        else {
            for (const auto name : {SharpFaceName, SharpEdgeName}) meshes.RemoveAttribute(id, name);
        }
        ClosureSeed vertices;
        chain.Lane(id, [&] {
            if (operation == EditSharpnessOperation::SmoothByAngle) {
                const auto bits = meshes.AttributeRef(meshes.AddAttribute(id, AttributeDomain::Edge, AttributeType::Bool, SharpEdgeName).value());
                const SharpEdgesByAngleJob job{
                    .Connectivity = meshes.GetConnectivityRef(id),
                    .Edges = BlocksOf(meshes, id, MeshStore::ElementDomain::Edge),
                    .SharpEdges = {bits.ValuesSlot, bits.Offset},
                    .FaceNormalsSlot = meshes.Slots().BaseFaceNormal,
                    .CosAngle = std::cos(angle),
                };
                mtl::GatherPass(chain, GetMeshPipelines(r)[MeshPass::SharpEdgesByAngle], job, job.Edges.Count * MeshElementBlockSize);
            }
            vertices = source == Element::Face ? EncodePrimitiveClosure(r, chain, id, ListSeed(r, chain, id, Element::Face, selection.Faces)).Seed(Element::Vertex) :
                source == Element::Edge        ? EncodeEdgeVertices(r, chain, id, ListSeed(r, chain, id, Element::Edge, selection.Edges)) :
                source == Element::None        ? EncodeAllSeed(r, chain, id, Element::Vertex) :
                                                 ListSeed(r, chain, id, Element::Vertex, selection.Vertices);
        });
        if (!vertices.Count) return work->Then({});
        if (operation != EditSharpnessOperation::SetVertexEdges) return RecordFaceNeighborhood(r, chain, work, vertices);
        chain.Lane(id, [&] {
            work->Neighborhood = EncodeVertexClosure(r, chain, id, vertices);
            work->Neighborhood.EncodeIncidence(r, chain, id, Element::Edge);
        });
        chain.AfterSubmit([&r, &chain, work] {
            work->Neighborhood.Finish(chain);
            ClosureSeed edge_vertices;
            chain.Lane(work->StoreId, [&] { edge_vertices = EncodeEdgeVertices(r, chain, work->StoreId, work->Neighborhood.Seed(Element::Edge)); });
            RecordFaceNeighborhood(r, chain, work, edge_vertices);
        });
    });
}

} // namespace

void RecordSharpness(state::Registry &r, mtl::ComputeChain &chain, const SharpnessOperationTarget &target, EditSharpnessOperation operation, bool value, float angle, std::function<void(std::optional<SharpnessOperationChange>)> then) {
    if (!std::isfinite(angle)) return then({});
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto source = operation == EditSharpnessOperation::SetSelectedFaces ? Element::Face :
        operation == EditSharpnessOperation::SetSelectedEdges                 ? Element::Edge :
        operation == EditSharpnessOperation::SetVertexEdges                   ? Element::Vertex :
                                                                                Element::None;
    const auto id = target.StoreId;
    const SelectedHandles selection{meshes, id, target.Selection};
    if (!Mesh{meshes, id}.FaceCount() || (source != Element::None && selection->Get(source).empty())) return then({});
    if (operation != EditSharpnessOperation::SetVertexEdges) return RecordSharpnessEdit(r, chain, id, operation, source, value, angle, *selection, {}, std::move(then));
    RecordVertexEdges(meshes, GetMeshPipelines(r), chain, id, selection->Vertices, [&r, &chain, id, operation, source, value, angle, selected = *selection, then = std::move(then)](Gathered<VertexEdge> edges) mutable {
        std::vector<uint32_t> vertex_edges;
        for (const auto &edge : edges.Items) vertex_edges.push_back(edge.Edge);
        SortUnique(vertex_edges);
        RecordSharpnessEdit(r, chain, id, operation, source, value, angle, std::move(selected), std::move(vertex_edges), std::move(then));
    });
}

std::optional<SharpnessOperationChange> ExecuteGeometrySharpness(state::Registry &r, mtl::ComputeChain &chain, const SharpnessOperationTarget &target, EditSharpnessOperation operation, bool value, float angle) {
    std::optional<SharpnessOperationChange> change;
    RecordSharpness(r, chain, target, operation, value, angle, [&change](std::optional<SharpnessOperationChange> made) { change = std::move(made); });
    chain.Drain();
    return change;
}
