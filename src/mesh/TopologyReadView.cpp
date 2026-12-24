#include "mesh/TopologyReadView.h"
#include "Profile.h"

#include "mesh/MeshClosure.h"
#include "mesh/MeshStore.h"
#include "state/Registry.h"

using Domain = MeshStore::ElementDomain;

void TopologyReadView::Add(state::Registry &r, uint32_t id, const MeshClosure &neighborhood, const BufferArena<uint32_t> &storage) {
    const profile::CpuScope scope{"TopologyReadView"};
    if (!neighborhood.Counts[0]) return;
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &a = meshes.Arenas();
    const auto &record = meshes.Get(id);
    const auto vertices = WorkBlocks(storage, neighborhood.Elements[0], neighborhood.Counts[0]);
    const auto halfedges = WorkBlocks(storage, neighborhood.Elements[1], neighborhood.Counts[1]);
    const auto faces = WorkBlocks(storage, neighborhood.Elements[2], neighborhood.Counts[2]);
    const auto edges = WorkBlocks(storage, neighborhood.Elements[3], neighborhood.Counts[3]);
    // Include wire corners explicitly because they lie outside loops and mark loop blocks to handle unordered visits.
    IndexMarks corner_marks, ring_marks, root_marks;
    for (const auto block : vertices) ring_marks.Mark(block);
    std::vector<uint32_t> fans;
    const bool whole = neighborhood.Counts[0] == record.Vertices.Count && neighborhood.Counts[1] == record.FaceCorners.Count;
    if (!whole) {
        const auto ranges = meshes.GetHandleValues(id, Domain::Face, a.FaceRanges);
        const auto corner_vertices = meshes.GetHandleValues(id, Domain::Halfedge, a.FaceCorners);
        const auto add = [&](uint32_t h) {
            corner_marks.Mark(h / MeshElementBlockSize);
            ring_marks.Mark(corner_vertices[h] / MeshElementBlockSize);
        };
        ForEachWorkHandle(storage, neighborhood.Elements[2], neighborhood.Counts[2], 0u, [&](uint32_t face) {
            const auto range = ranges[face];
            for (auto h = range.x; h < range.y; ++h) add(h);
        });
        ForEachWorkHandle(storage, neighborhood.Elements[1], neighborhood.Counts[1], 0u, add);
    }
    {
        const auto incoming = meshes.GetHandleValues(id, Domain::Vertex, a.VertexCorners);
        ForEachWorkHandle(storage, neighborhood.Elements[0], neighborhood.Counts[0], 0u, [&](uint32_t v) {
            const auto fan = incoming[v];
            for (auto item = fan.x; item < fan.x + fan.y; item = (item / MeshElementBlockSize + 1u) * MeshElementBlockSize) AddBlock(fans, item);
        });
    }
    if (const auto sectors = a.CornerSectors.View(record.CornerSectors); !sectors.empty()) {
        // A sector root can be a corner outside the neighborhood.
        ForEachWorkHandle(storage, neighborhood.Elements[1], neighborhood.Counts[1], 0u, [&](uint32_t h) {
            if (const auto root = sectors[h]; root != InvalidOffset) root_marks.Mark(root / MeshElementBlockSize);
        });
    }
    const auto corners = whole ? halfedges : corner_marks.Ascending(), ring = ring_marks.Ascending(), roots = root_marks.Ascending();
    Pages.Add(a.Vertices, record.Vertices, ring);
    Pages.Add(a.BaseVertexNormals, record.Vertices, ring);
    Pages.Add(a.OutgoingHalfedges, record.Vertices, vertices);
    Pages.Add(a.VertexCorners, record.Vertices, vertices);
    Pages.Add(a.VertexFans.Items.Buffer, 0u, fans, BlockBytes<uvec2>);
    Pages.Layer(a.VertexHidden, record.Vertices.Blocks.Values, vertices);
    Pages.Layer(a.Skin.Values, record.Skin, vertices, record.StoredSkinGroups());
    Pages.Layer(a.Morph.Values, record.Morph, vertices, record.StoredTargets());
    Pages.Add(a.FaceCorners, record.FaceCorners, corners);
    for (const auto *values : {&a.OppositeHalfedges, &a.HalfedgeEdges, &a.HalfedgeFaces}) Pages.Add(*values, record.FaceCorners, halfedges);
    Pages.Layer(a.CornerSectors.Values, record.CornerSectors, halfedges);
    Pages.Layer(a.NormalSectors.Values, record.NormalSectors, roots);
    Pages.Add(a.FaceTriangles, record.FaceData, faces);
    Pages.Add(a.FaceRanges, record.FaceData, faces);
    Pages.Add(a.BaseFaceNormals, record.FaceData, faces);
    Pages.Layer(a.FaceHidden, record.FaceData.Blocks.Values, faces);
    Pages.Add(a.EdgeHalfedges, record.EdgeData, edges);
    Pages.Layer(a.EdgeHidden, record.EdgeData.Blocks.Values, edges);
    // Bind named attributes at pre-insertion offsets.
    const std::array domain_blocks{&vertices, &edges, &faces, &halfedges}; // By AttributeDomain
    meshes.ForEachNamedAttribute(id, [&](uint32_t, const NamedAttribute &entry) {
        WithAttributeValues(a.Named, entry.Type, [&](const auto &values) { Pages.Layer(values, entry.Values, *domain_blocks[uint32_t(entry.Domain)]); });
    });
}

void TopologyReadView::Clone(state::Registry &r) {
    const profile::CpuScope scope{"TopologyReadViewClone"};
    const auto &meshes = r.Resources.get<MeshStore>();
    const auto &a = meshes.Arenas();
    std::vector<std::pair<const mtl::Buffer *, uint32_t *>> bindings{
        {&a.Vertices.Buffer, &Arenas.VertexSlot},
        {&a.FaceCorners.Buffer, &Arenas.CornerSlot},
        {&a.FaceTriangles.Buffer, &Arenas.FaceTriangleStartSlot},
        {&a.BaseVertexNormals.Buffer, &Arenas.BaseVertexNormalSlot},
        {&a.BaseFaceNormals.Buffer, &Arenas.BaseFaceNormalSlot},
        {&a.OutgoingHalfedges.Buffer, &Connectivity.OutgoingSlot},
        {&a.OppositeHalfedges.Buffer, &Connectivity.OppositesSlot},
        {&a.HalfedgeEdges.Buffer, &Connectivity.HalfedgeEdgesSlot},
        {&a.HalfedgeFaces.Buffer, &Connectivity.HalfedgeFacesSlot},
        {&a.FaceRanges.Buffer, &Connectivity.FaceRangesSlot},
        {&a.EdgeHalfedges.Buffer, &Connectivity.EdgesSlot},
        {&a.VertexCorners.Buffer, &Connectivity.VertexCornersSlot},
        {&a.VertexFans.Items.Buffer, &Connectivity.FanItemsSlot},
        {&a.VertexHidden.Buffer, &Arenas.VertexHiddenSlot},
        {&a.EdgeHidden.Buffer, &Arenas.EdgeHiddenSlot},
        {&a.FaceHidden.Buffer, &Arenas.FaceHiddenSlot},
    };
    const auto layer = [&](const auto &source, SlotOffset &ref) { bindings.push_back({&source.Values.Buffer, &ref.Slot}); };
    layer(a.Skin, Layers.Skin);
    layer(a.Morph, Layers.Morph);
    layer(a.CornerSectors, Layers.CornerSectors);
    layer(a.NormalSectors, Layers.NormalSectors);
    for (const auto type : AttributeTypes) WithAttributeValues(a.Named, type, [&](const auto &values) { bindings.push_back({&values.Buffer, &AttributeValues[uint32_t(type)]}); });
    std::vector<mtl::BufferFootprint> footprints;
    std::vector<uint32_t *> slots;
    for (const auto &[buffer, slot] : bindings) {
        *slot = InvalidSlot;
        if (const auto read = Pages.Pages(*buffer); !read.empty()) {
            footprints.push_back({buffer, read});
            slots.push_back(slot);
        }
    }
    Clones = mtl::CloneFootprints(meshes.BufferContext(), footprints);
    for (size_t i = 0u; i < slots.size(); ++i) *slots[i] = Clones[i].Slot;
    Connectivity.CornersSlot = Arenas.CornerSlot;
}

ConnectivityRef TopologyReadView::SourceConnectivity(const MeshStore &meshes, uint32_t id) const {
    auto source = Connectivity;
    source.Bases = meshes.GetElementBases(id);
    return source;
}

ElementLayers TopologyReadView::SourceLayers(const MeshStore &meshes, uint32_t id) const {
    auto layers = meshes.Layers(id);
    const auto at = [](SlotOffset &ref, SlotOffset clone) { ref.Slot = ref.Slot == InvalidSlot ? InvalidSlot : clone.Slot; };
    at(layers.Skin, Layers.Skin);
    at(layers.Morph, Layers.Morph);
    const auto named = [&](AttributeType type) { return SlotOffset{AttributeValues[uint32_t(type)], 0u}; };
    at(layers.FacePrimitives, named(AttributeType::Int));
    at(layers.VertexPrimitives, named(AttributeType::Int));
    at(layers.CustomNormals, named(AttributeType::Vec2));
    at(layers.SharpFaces, named(AttributeType::Bool));
    at(layers.SharpEdges, named(AttributeType::Bool));
    at(layers.CornerSectors, Layers.CornerSectors);
    at(layers.NormalSectors, Layers.NormalSectors);
    return layers;
}
