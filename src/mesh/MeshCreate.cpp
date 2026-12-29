
#include "mesh/MeshCreate.h"

#include "Parallel.h"
#include "Profile.h"
#include "mesh/MeshConnectivityGpu.h"
#include "mesh/Neighborhood.h"
#include "mesh/NormalDeriveGpu.h"
#include "mesh/VertexWeldGpu.h"

#include "state/Registry.h"

#include <numeric>

namespace {
// Treat authored normals within 0.05 degrees of the derived normal as equivalent.
constexpr float AuthoredMatchDot{0.99999962f};

std::optional<bool> NormalsMatch(vec3 normal, vec3 reference) {
    const auto len = Length(normal);
    if (len < 1e-6f) return {};
    return Dot(normal / len, reference) >= AuthoredMatchDot;
}

struct PreparedMesh {
    std::vector<vec3> AuthoredCornerNormals;
    std::vector<vec3> MorphTangentDeltas;
};

// Expand `n` words per corner from the channel domain, with optional wire corners last.
// Use vertex values for wire corners and zero for other domains.
template<typename T>
std::vector<T> GatherCorners(const MeshData &data, AttributeDomain domain, std::vector<T> values, uint32_t n, bool wires) {
    const auto count = size_t(wires ? data.HalfedgeCount() : data.FaceCorners.size()) * n;
    if (domain == AttributeDomain::Corner) {
        values.resize(count);
        return values;
    }
    std::vector<T> out;
    out.reserve(count);
    const auto append = [&](uint32_t element) { out.insert(out.end(), values.begin() + size_t(element) * n, values.begin() + size_t(element + 1u) * n); };
    if (domain == AttributeDomain::Face) {
        for (uint32_t face = 0u; face < data.FaceCount(); ++face) {
            for (uint32_t k = 0u; k < data.FaceSize(face); ++k) append(face);
        }
        out.resize(count);
        return out;
    }
    // Specialize single-value copies for speed.
    if (n == 1u) {
        for (const auto v : data.FaceCorners) out.push_back(values[v]);
    } else {
        for (const auto v : data.FaceCorners) append(v);
    }
    if (!wires) return out;
    for (const auto &edge : data.Edges) {
        append(edge[1]);
        append(edge[0]);
    }
    return out;
}

template<typename T>
void PermuteFaces(const MeshData &data, std::span<const uint32_t> faces, AttributeDomain domain, std::vector<T> &values, uint32_t n) {
    if (domain == AttributeDomain::Vertex) return;
    std::vector<T> sorted;
    sorted.reserve(values.size());
    for (const auto face : faces) {
        const auto first = domain == AttributeDomain::Face ? face : data.FaceStart(face), count = domain == AttributeDomain::Face ? 1u : data.FaceSize(face);
        sorted.insert(sorted.end(), values.begin() + size_t(first) * n, values.begin() + size_t(first + count) * n);
    }
    // Loose edge values follow all face corners and keep their order.
    if (domain == AttributeDomain::Edge) sorted.append_range(std::span{values}.subspan(sorted.size()));
    values = std::move(sorted);
}

void OrderFaces(MeshData &data, MeshAttributes &attrs, MeshPrimitives &primitives) {
    const uint32_t face_count = data.FaceCount();
    auto &indices = primitives.ElementPrimitiveIndices;
    if (indices.size() == face_count && !std::ranges::is_sorted(indices)) {
        std::vector<uint32_t> perm(face_count);
        std::ranges::iota(perm, 0u);
        std::ranges::stable_sort(perm, [&](uint32_t a, uint32_t b) { return indices[a] < indices[b]; });
        if (attrs.Normals) PermuteFaces(data, perm, attrs.Normals->Domain, attrs.Normals->Values, 1u);
        for (auto &custom : attrs.Custom) PermuteFaces(data, perm, custom.Domain, custom.Words, AttributeComponents(custom.Type));
        if (auto &shading = attrs.Shading) {
            PermuteFaces(data, perm, AttributeDomain::Face, shading->FlatFaces, 1u);
            PermuteFaces(data, perm, AttributeDomain::Corner, shading->SharpEdges, 1u);
            if (!shading->CornerNormals.empty()) PermuteFaces(data, perm, AttributeDomain::Corner, shading->CornerNormals, 1u);
        }
        const bool spelled_offsets = !data.FaceOffsets.empty();
        std::vector<uint32_t> sorted_offsets, sorted_corners, sorted_indices;
        if (spelled_offsets) {
            sorted_offsets.reserve(face_count + 1u);
            sorted_offsets.push_back(0u);
        }
        sorted_corners.reserve(data.FaceCorners.size());
        sorted_indices.reserve(face_count);
        for (const auto source : perm) {
            const auto face = data.Face(source);
            sorted_corners.insert(sorted_corners.end(), face.begin(), face.end());
            if (spelled_offsets) sorted_offsets.push_back(uint32_t(sorted_corners.size()));
            sorted_indices.push_back(indices[source]);
        }
        data.FaceOffsets = std::move(sorted_offsets);
        data.FaceCorners = std::move(sorted_corners);
        indices = std::move(sorted_indices);
    }
}

PreparedMesh PrepareMeshSources(MeshSource &source) {
    auto &normals = source.Attrs.Normals;
    // Corner values attach to polygon corners before welding rewrites vertex indices.
    PreparedMesh prepared;
    if (source.Data.FaceCount() > 0) {
        if (normals) prepared.AuthoredCornerNormals = GatherCorners(source.Data, normals->Domain, std::move(normals->Values), 1u, false);
        normals.reset();
    }
    PlaceOnCorners(source);
    return prepared;
}

// Store corner attributes on vertices when all values at each vertex agree, unless marked OnCorners.
// Return whether a corner value changed.
bool CreateCustomAttributes(MeshStore &meshes, uint32_t id, std::span<const CustomAttribute> attributes) {
    if (attributes.empty()) return false;
    bool changed = false;
    const auto &a = meshes.Arenas();
    const auto &record = meshes.Get(id);
    const auto vertices = a.Vertices.Dense(record.Vertices), corners = a.FaceCorners.Dense(record.FaceCorners), faces = a.FaceTriangles.Dense(record.FaceData);
    const Mesh mesh{meshes, id};
    const auto &c = mesh.GetConnectivity();
    const auto face_corners = faces.Count ? c.FaceRange(faces.Count - 1).y : 0u;
    std::vector<uint32_t> first;
    for (const auto &custom : attributes) {
        const auto n = AttributeComponents(custom.Type);
        const auto &words = custom.Words;
        auto domain = custom.Domain;
        if (domain == AttributeDomain::Corner && custom.Interpolation == SurfaceInterpolation::Automatic && !custom.OnCorners) {
            const auto indices = a.FaceCorners.Get(corners);
            if (first.empty()) {
                // Retain the first wire value only for vertices with no incident face.
                first.assign(vertices.Count, InvalidOffset);
                for (auto k = corners.Count; k--;) first[indices[k]] = k;
            }
            domain = AttributeDomain::Vertex;
            for (uint32_t k = 0; k < face_corners; ++k) {
                const auto other = first[indices[k]];
                if (other != k && std::memcmp(&words[size_t(k) * n], &words[size_t(other) * n], n * sizeof(uint32_t))) {
                    domain = AttributeDomain::Corner;
                    break;
                }
            }
        }
        const auto count = domain == AttributeDomain::Vertex ? vertices.Count : domain == AttributeDomain::Face ? faces.Count :
            domain == AttributeDomain::Edge                                                                     ? mesh.EdgeCount() :
                                                                                                                  corners.Count;
        const auto name = NameView(custom.Name);
        auto attribute = meshes.FindAttribute(id, name);
        if (attribute != InvalidOffset && (meshes.GetAttribute(attribute).Domain != domain || meshes.GetAttribute(attribute).Type != custom.Type || meshes.GetAttribute(attribute).Interpolation != custom.Interpolation)) {
            meshes.ReleaseAttribute(attribute);
            attribute = InvalidOffset;
        }
        const bool fresh = attribute == InvalidOffset, edge = domain == AttributeDomain::Edge;
        const bool dense = fresh && !edge && domain == custom.Domain && custom.Type != AttributeType::Bool && words.size() / n >= count;
        if (fresh) attribute = meshes.AddAttribute(id, domain, custom.Type, name, MissingValue(name), custom.Interpolation, dense ? std::span{words}.first(size_t(count) * n) : std::span<const uint32_t>{}).value();
        if (dense) {
            changed |= domain == AttributeDomain::Corner;
            continue;
        }
        WithAttributeScalar(custom.Type, [&]<AttributeScalar T>() {
            const auto values = std::make_unique<T[]>(count);
            // Incoming corners address edges, followed by one value per loose edge.
            const auto end = edge ? face_corners + (corners.Count - face_corners) / 2 : count;
            for (uint32_t i = 0; i < end; ++i) {
                const auto src = domain == custom.Domain ? i : first[i];
                if (src >= words.size() / n) continue;
                const auto h = i < face_corners ? i : face_corners + 2 * (i - face_corners);
                const auto dst = edge ? *c.Edge(he::HH{h}) : i;
                if constexpr (std::same_as<T, bool>) values[dst] = words[src] != 0u;
                else std::memcpy(&values[dst], &words[size_t(src) * n], sizeof(T));
            }
            if (!fresh) {
                const auto previous = meshes.AttributeView<T>(attribute);
                uint32_t i = 0;
                while (i < count && previous[i] == values[i]) ++i;
                if (i == count) return;
            }
            changed |= domain == AttributeDomain::Corner;
            meshes.SetAttribute<T>(attribute, 0u, std::span<const T>{values.get(), count});
        });
    }
    return changed;
}

void InitializeSharpness(MeshStore &meshes, const Mesh &mesh, const MeshPrimitives &primitives, bool flat_shaded) {
    if (mesh.FaceCount() == 0) return;
    const auto id = mesh.GetStoreId();
    const auto &flags = primitives.AttributeFlags;
    const auto flat = [&](uint32_t primitive) { return !(flags[primitive] & MeshAttributeBit_Normal); };
    if (flat_shaded || (primitives.ElementPrimitiveIndices.empty() && !flags.empty() && flat(0u))) return meshes.SetAllSharp(id, SharpFaceName, true);
    std::vector<uint32_t> flat_faces;
    for (uint32_t fi = 0; fi < primitives.ElementPrimitiveIndices.size(); ++fi) {
        if (const auto pi = primitives.ElementPrimitiveIndices[fi]; pi < flags.size() && flat(pi)) flat_faces.push_back(fi);
    }
    meshes.SetSharp(id, SharpFaceName, flat_faces, true);
}

// Mark faces flat when all authored normals match the face normal and mark edges sharp at normal discontinuities.
void SharpenAuthored(MeshStore &meshes, const Mesh &mesh, const MeshData &data, std::span<const vec3> authored, const FaceLoops &loops) {
    const auto id = mesh.GetStoreId();
    std::vector<uint32_t> flat_faces, sharp_edges;
    const auto &[faces, corners, positions] = loops;
    const auto authored_at = [&](uint32_t fi, uint32_t k) { return authored[data.FaceStart(fi) + k]; };
    for (uint32_t fi = 0; fi < faces.size(); ++fi) {
        const auto face = corners.Of(fi);
        const auto corner_count = uint32_t(face.size());
        const auto p0 = positions[face[0].Vertex];
        vec3 cross{};
        for (uint32_t k = 1u; k + 1u < face.size(); ++k) {
            cross += Cross(positions[face[k].Vertex] - p0, positions[face[k + 1u].Vertex] - p0);
        }
        const auto cross_len = Length(cross);
        bool flat = cross_len > 0.f;
        if (flat) {
            const auto face_normal = cross / cross_len;
            for (uint32_t k = 0; k < corner_count; ++k) {
                if (!NormalsMatch(authored_at(fi, k), face_normal).value_or(false)) {
                    flat = false;
                    break;
                }
            }
        }
        if (flat) flat_faces.push_back(fi);
    }
    meshes.SetSharp(id, SharpFaceName, flat_faces, true);

    const auto vertex_position = [&](uint32_t fi, uint32_t vh) -> std::optional<uint32_t> {
        const auto face = corners.Of(fi);
        for (uint32_t k = 0; k < face.size(); ++k) {
            if (face[k].Vertex == vh) return k;
        }
        return {};
    };
    const auto discontinuous = [&](uint32_t fa, uint32_t fb, uint32_t vh) {
        const auto ka = vertex_position(fa, vh), kb = vertex_position(fb, vh);
        if (!ka || !kb) return false;
        const auto nb = authored_at(fb, *kb);
        const auto lb = Length(nb);
        if (lb < 1e-6f) return false;
        return NormalsMatch(authored_at(fa, *ka), nb / lb) == false;
    };
    for (uint32_t fi = 0; fi < faces.size(); ++fi) {
        const auto face = corners.Of(fi);
        for (uint32_t k = 0; k < face.size(); ++k) {
            const auto &corner = face[k];
            if (corner.Opposite == InvalidOffset || corner.OppositeFace == InvalidOffset || corner.Opposite < corner.Halfedge) continue;
            const auto opposite_face = corner.OppositeFace, from = face[(k + face.size() - 1u) % face.size()].Vertex;
            if (discontinuous(fi, opposite_face, from) || discontinuous(fi, opposite_face, corner.Vertex)) sharp_edges.push_back(corner.Edge);
        }
    }
    meshes.SetSharp(id, SharpEdgeName, sharp_edges, true);
}
void ApplyHeldSharpness(MeshStore &meshes, const Mesh &mesh, const HeldShading &held) {
    const auto id = mesh.GetStoreId();
    const auto &c = mesh.GetConnectivity();
    std::vector<uint32_t> flat_faces, sharp_edges;
    for (uint32_t f = 0; f < held.FlatFaces.size(); ++f) {
        if (held.FlatFaces[f]) flat_faces.push_back(f);
    }
    for (uint32_t h = 0; h < held.SharpEdges.size(); ++h) {
        if (held.SharpEdges[h]) sharp_edges.push_back(*c.Edge(he::HH{h}));
    }
    meshes.SetSharp(id, SharpFaceName, flat_faces, true);
    meshes.SetSharp(id, SharpEdgeName, sharp_edges, true);
}

MeshStore::LayerChanges ApplySourceLayers(MeshStore &store, const Mesh &mesh, const MeshSource &source, const PreparedMesh &prepared) {
    const auto id = mesh.GetStoreId();
    const auto &held = source.Attrs.Shading;
    const bool authored = !prepared.AuthoredCornerNormals.empty() || (held && held->AuthoredNormals);
    auto changes = store.SetMeshLayers(id, source.Data, source.Attrs, source.Primitives, authored);
    changes.Render |= CreateCustomAttributes(store, id, source.Attrs.Custom);
    if (held) ApplyHeldSharpness(store, mesh, *held);
    else if (changes.Shade) InitializeSharpness(store, mesh, source.Primitives, source.FlatShaded);
    return changes;
}
} // namespace

void PlaceOnCorners(MeshSource &source) {
    if (source.Data.FaceCount() == 0u) return;
    // Only welding changes vertex indices. Otherwise keep other vertex and varying fields on vertices.
    for (auto &custom : source.Attrs.Custom) {
        const bool on_vertices = custom.Domain == AttributeDomain::Vertex, on_faces = custom.Domain == AttributeDomain::Face;
        if (!(on_vertices && (source.Weld || custom.OnCorners)) && !(on_faces && custom.OnCorners)) continue;
        custom.Words = GatherCorners(source.Data, custom.Domain, std::move(custom.Words), AttributeComponents(custom.Type), true);
        custom.Domain = AttributeDomain::Corner;
    }
}

std::optional<SourceRefresh> RefreshMeshSource(state::Registry &r, uint32_t id, MeshSource &source) {
    auto &store = r.Resources.get<MeshStore>();
    const Mesh mesh{store, id};
    const auto &record = store.Get(id);
    const auto &a = store.Arenas();
    auto &data = source.Data;
    if (!record.Grids.empty() && !source.Grids.empty()) {
        if (record.PrimitiveMaterials.Count != std::max<size_t>(1, source.Primitives.MaterialIndices.size())) return {};
        const bool changed = record.Grids != source.Grids;
        if (changed) store.WriteRecord(id).Grids = std::move(source.Grids);
        return SourceRefresh{.Moved = false, .RenderChanged = changed};
    }
    const auto refresh_positions = [&] {
        if (std::ranges::equal(a.Vertices.Get(record.Vertices), data.Positions, {}, &Vertex::Position)) return false;
        const auto dst = a.Vertices.Buffer.GetMutableSpan<Vertex>(a.Vertices.Dense(record.Vertices));
        for (size_t i = 0; i < dst.size(); ++i) dst[i].Position = data.Positions[i];
        return true;
    };
    if (record.PointData.Count && record.PrimitiveMaterials.Count <= 1 && source.Primitives.MaterialIndices.size() <= 1 && source.Attrs.PointData.size() == record.PointData.Count && data.Positions.size() == mesh.VertexCount() &&
        source.Attrs.Custom.empty()) {
        const bool changed = !std::ranges::equal(a.PointData.Get(record.PointData), source.Attrs.PointData);
        if (changed) std::ranges::copy(source.Attrs.PointData, a.PointData.Buffer.GetMutableSpan<uint32_t>(record.PointData).begin());
        return SourceRefresh{refresh_positions() || changed, false};
    }
    if (!data.FaceCount() || !record.Grids.empty() || source.Weld || !data.Edges.empty() ||
        data.FaceCount() != mesh.FaceCount() || data.Positions.size() != mesh.VertexCount() ||
        data.FaceCorners.size() != mesh.HalfEdgeCount() || a.FaceCorners.LiveBound(record.FaceCorners) != record.FaceCorners.Count ||
        a.FaceTriangles.LiveBound(record.FaceData) != record.FaceData.Count || record.PrimitiveMaterials.Count != std::max<size_t>(1, source.Primitives.MaterialIndices.size())) return {};

    OrderFaces(data, source.Attrs, source.Primitives);
    if (!std::ranges::equal(data.FaceCorners, a.FaceCorners.Get(record.FaceCorners))) return {};
    const auto &connectivity = mesh.GetConnectivity();
    for (uint32_t f = 0; f < data.FaceCount(); ++f)
        if (connectivity.FaceRange(f).x != data.FaceStart(f)) return {};

    const bool moved = refresh_positions();
    auto prepared = PrepareMeshSources(source);
    std::vector<uint32_t> removed;
    bool corner_removed = false;
    store.ForEachNamedAttribute(id, [&](uint32_t i, const NamedAttribute &attr) {
        // SetMeshLayers keeps or releases the hidden attributes.
        if (attr.Name[0] == '.' || std::ranges::contains(source.Attrs.Custom, attr.Name, &CustomAttribute::Name)) return;
        removed.push_back(i);
        corner_removed |= attr.Domain == AttributeDomain::Corner;
    });
    for (auto i : removed) store.ReleaseAttribute(i);
    const auto changes = ApplySourceLayers(store, mesh, source, prepared);
    if (changes.Shade) {
        if (!prepared.AuthoredCornerNormals.empty()) VisitFaceLoops(store, GetMeshPipelines(r), std::span{&id, 1u}, [&](uint32_t, FaceLoops &&loops) {
            SharpenAuthored(store, mesh, data, prepared.AuthoredCornerNormals, loops);
        });
        ShadeNewMeshes(r);
        const auto &held = source.Attrs.Shading;
        ApplyCornerNormals(store, mesh, prepared.AuthoredCornerNormals, held ? std::span{held->CornerNormals} : std::span<vec2>{});
    }
    return SourceRefresh{moved, changes.Render || corner_removed};
}

std::vector<CreatedMesh> CreateMeshes(state::Registry &r, std::span<MeshSource> sources) {
    auto &meshes = r.Resources.get<MeshStore>();
    for (const auto &source : sources) {
        meshes.PlanCreate(source.Data, source.Primitives, source.Deform ? HeldGroups(*source.Deform) : 0u, source.Morph ? source.Morph->TargetCount : 0u, source.Attrs);
    }
    meshes.CommitReserves();

    std::vector<PreparedMesh> prepared(sources.size());
    {
        const profile::CpuScope scope{"PrepareMeshes"};
        ParallelFor(uint32_t(sources.size()), [&](uint32_t i) {
            OrderFaces(sources[i].Data, sources[i].Attrs, sources[i].Primitives);
            prepared[i] = PrepareMeshSources(sources[i]);
        });
    }
    // Release host copies before the in-place GPU weld.
    std::vector<uint32_t> ids(sources.size());
    {
        const profile::CpuScope scope{"CreateMeshSource"};
        for (uint32_t i = 0; i < sources.size(); ++i) {
            auto &source = sources[i];
            ids[i] = meshes.CreateMeshSource(source.Data);
            meshes.CreateDeformSource(ids[i], source.Deform, source.Morph);
            if (!source.Grids.empty()) meshes.WriteRecord(ids[i]).Grids = std::move(source.Grids);
            if (source.Morph) prepared[i].MorphTangentDeltas = std::move(source.Morph->TangentDeltas);
            source.Data.Positions = std::vector<vec3>{};
            if (source.Data.FaceCount() > 0) source.Data.FaceCorners = std::vector<uint32_t>{};
            source.Data.Edges = std::vector<std::array<uint32_t, 2>>{};
            source.Deform.reset();
            source.Morph.reset();
        }
    }
    {
        // Complete all welds before reading connectivity.
        std::vector<WeldTarget> weld_targets;
        weld_targets.reserve(sources.size());
        for (uint32_t i = 0; i < sources.size(); ++i) {
            if (sources[i].Weld) weld_targets.emplace_back(ids[i], &sources[i].Data, &prepared[i].MorphTangentDeltas, sources[i].KeepLooseVertices);
        }
        WeldMeshesNow(r, weld_targets);
    }
    BuildConnectivityNow(r, ids);

    std::vector<uint32_t> authored_ids, authored_sources;
    for (uint32_t i = 0; i < sources.size(); ++i) {
        const Mesh mesh{meshes, ids[i]};
        ApplySourceLayers(meshes, mesh, sources[i], prepared[i]);
        if (!prepared[i].AuthoredCornerNormals.empty() && mesh.FaceCount() > 0) {
            authored_ids.push_back(ids[i]);
            authored_sources.push_back(i);
        }
    }
    // Read face loops from the records after welding rewrites corners and positions.
    VisitFaceLoops(meshes, GetMeshPipelines(r), authored_ids, [&](uint32_t k, FaceLoops &&loops) {
        const auto i = authored_sources[k];
        SharpenAuthored(meshes, Mesh{meshes, ids[i]}, sources[i].Data, prepared[i].AuthoredCornerNormals, loops);
    });

    std::vector<CreatedMesh> created;
    created.reserve(sources.size());
    for (uint32_t i = 0; i < sources.size(); ++i) {
        auto &made = created.emplace_back(ids[i], std::move(prepared[i].MorphTangentDeltas), std::move(prepared[i].AuthoredCornerNormals));
        // Defer both authored and custom corner normals until base normals are available.
        if (const auto &held = sources[i].Attrs.Shading; held && !held->CornerNormals.empty()) {
            made.HeldCornerNormals.resize(Mesh{meshes, ids[i]}.HalfEdgeCount(), DerivedNormalOffset);
            std::ranges::copy(held->CornerNormals, made.HeldCornerNormals.begin());
        }
    }
    return created;
}

CreatedMesh CreateMesh(state::Registry &r, MeshSource source) { return std::move(CreateMeshes(r, {&source, 1}).front()); }

std::optional<NewMeshShading> EncodeNewMeshShading(state::Registry &r, mtl::ComputeChain &chain) {
    auto &meshes = r.Resources.get<MeshStore>();
    auto ids = meshes.TakeUnshaded();
    std::erase_if(ids, [&](uint32_t id) { return !meshes.TryGet(id); });
    if (ids.empty()) return {};
    SortUnique(ids);
    std::vector<MeshStore::CornerClassRequest> requests;
    requests.reserve(ids.size());
    for (const auto id : ids) requests.push_back({.StoreId = id});
    auto classes = meshes.EncodeCornerClassification(r, chain, requests);
    return NewMeshShading{std::move(ids), std::move(classes)};
}

void DeriveNewMeshShading(state::Registry &r, mtl::ComputeChain &chain, NewMeshShading &shading) {
    auto &meshes = r.Resources.get<MeshStore>();
    meshes.PlanCornerClassification(r, chain, shading.Classes);
    EncodeDeriveRecordNormals(r, chain, shading.Ids);
    meshes.EnsureSelectionState(r, chain, shading.Ids);
}

void ShadeNewMeshes(state::Registry &r) {
    mtl::ComputeChain chain{r.Resources.get<MeshStore>().BufferContext()};
    auto shading = EncodeNewMeshShading(r, chain);
    if (!shading) return;
    chain.Submit();
    DeriveNewMeshShading(r, chain, *shading);
    chain.Submit();
}

uint32_t CreateShadedMesh(state::Registry &r, MeshSource source) {
    const auto id = CreateMesh(r, std::move(source)).StoreId;
    ShadeNewMeshes(r);
    return id;
}

void ApplyCornerNormals(MeshStore &meshes, const Mesh &mesh, std::span<const vec3> authored, std::span<const vec2> held) {
    const auto id = mesh.GetStoreId();
    if (!held.empty()) return meshes.SetCustomCornerNormals(id, held);
    const auto &record = meshes.Get(id);
    if (authored.empty() || record.TriangleData.Count == 0) return;
    const auto derived = meshes.GetCornerNormalView(id);
    std::vector<vec2> offsets(mesh.HalfEdgeCount(), DerivedNormalOffset);
    bool any = false;
    for (const auto face : mesh.faces()) {
        const auto range = derived.Connectivity.FaceRange(*face);
        for (uint32_t h = range.x; h < range.y; ++h) {
            const auto authored_normal = authored[h], normal = derived[h];
            if (NormalsMatch(authored_normal, normal).value_or(true)) continue;
            offsets[h] = EncodeNormalOffset(authored_normal / Length(authored_normal), derived.Frame(h, normal));
            any = true;
        }
    }
    if (any) meshes.SetCustomCornerNormals(id, offsets);
}

void UpdateMorphShadingAuthored(MeshStore &meshes, const Mesh &mesh, std::span<const CornerNormalSources> poses) {
    const auto id = mesh.GetStoreId();
    const auto &record = meshes.Get(id);
    const auto &arenas = meshes.Arenas();
    meshes.SetMorphShadingAuthored(id, false);
    if (!record.HasAuthoredNormals || record.TriangleData.Count == 0 || record.StoredTargets() == 0) return;
    bool has_authored_delta = false;
    arenas.Vertices.ForEach(record.Vertices, [&](ElementHandle handle, uint32_t) {
        for (uint32_t target = 0; target < record.MorphTargetCount && !has_authored_delta; ++target) {
            has_authored_delta = arenas.Morph.Get(record.Morph, handle.Value, target, record.MorphTargetCount).NormalDelta != vec3{0};
        }
    });
    if (has_authored_delta) {
        meshes.SetMorphShadingAuthored(id, true);
        return;
    }
    if (poses.empty()) return;
    const auto vertices = mesh.TriangleVertices();
    const CornerAttributeView<uint32_t> classes{arenas.CornerSectors.View(record.CornerSectors), meshes.GetTriangleCorners(id)};
    const TriangleFaceView face_ids{meshes.GetTriangleCorners(id), meshes.GetHandleValues(id, MeshStore::ElementDomain::Halfedge, arenas.HalfedgeFaces)};
    const auto compose = [&](const CornerNormalSources &normals, uint32_t ci) {
        return ComposeCornerNormal(classes, arenas.NormalSectors.View(record.NormalSectors), meshes.SharpFaces(id), record.Classification, ci, vertices, face_ids, normals);
    };
    const CornerNormalSources rest{.VertexNormals = meshes.GetHandleValues(id, MeshStore::ElementDomain::Vertex, arenas.BaseVertexNormals), .FaceNormals = meshes.GetHandleValues(id, MeshStore::ElementDomain::Face, arenas.BaseFaceNormals)};
    for (uint32_t ci = 0; ci < vertices.size(); ++ci) {
        const auto rest_normal = compose(rest, ci);
        if (rest_normal == vec3{0}) continue;
        for (const auto &pose : poses) {
            const auto posed = compose(pose, ci);
            if (posed != vec3{0} && Dot(rest_normal, posed) < AuthoredMatchDot) {
                meshes.SetMorphShadingAuthored(id, true);
                return;
            }
        }
    }
}
