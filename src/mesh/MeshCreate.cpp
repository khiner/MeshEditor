
#include "mesh/MeshCreate.h"

#include "Parallel.h"
#include "Profile.h"
#include "SortUnique.h"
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
    CornerLayers Layers;
    std::vector<vec3> AuthoredCornerNormals;
    std::vector<vec3> MorphTangentDeltas;
};

// Expand `n` words per corner from the channel domain, with optional wire corners last.
// Use vertex values for wire corners and zero for other domains.
template<typename T>
std::vector<T> GatherCorners(const MeshData &data, SourceDomain domain, std::vector<T> values, uint32_t n, bool wires) {
    const auto count = size_t(wires ? data.HalfedgeCount() : data.FaceCorners.size()) * n;
    if (domain == SourceDomain::Corner) {
        values.resize(count);
        return values;
    }
    std::vector<T> out;
    out.reserve(count);
    const auto append = [&](uint32_t element) { out.insert(out.end(), values.begin() + size_t(element) * n, values.begin() + size_t(element + 1u) * n); };
    if (domain == SourceDomain::Face) {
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
void PermuteFaces(const MeshData &data, std::span<const uint32_t> faces, SourceDomain domain, std::vector<T> &values, uint32_t n) {
    if (domain == SourceDomain::Vertex) return;
    std::vector<T> sorted;
    sorted.reserve(values.size());
    for (const auto face : faces) {
        const auto first = domain == SourceDomain::Face ? face : data.FaceStart(face), count = domain == SourceDomain::Face ? 1u : data.FaceSize(face);
        sorted.insert(sorted.end(), values.begin() + size_t(first) * n, values.begin() + size_t(first + count) * n);
    }
    values = std::move(sorted);
}

void OrderFaces(MeshData &data, MeshAttributes &attrs, MeshPrimitives &primitives) {
    const uint32_t face_count = data.FaceCount();
    const auto for_each_channel = [&](auto &&fn) {
        if (attrs.Normals) fn(*attrs.Normals);
        if (attrs.Tangents) fn(*attrs.Tangents);
        if (attrs.Colors0) fn(*attrs.Colors0);
        for (auto *uvs : {&attrs.TexCoords0, &attrs.TexCoords1, &attrs.TexCoords2, &attrs.TexCoords3}) {
            if (*uvs) fn(**uvs);
        }
    };

    auto &indices = primitives.ElementPrimitiveIndices;
    if (indices.size() == face_count && !std::ranges::is_sorted(indices)) {
        std::vector<uint32_t> perm(face_count);
        std::ranges::iota(perm, 0u);
        std::ranges::stable_sort(perm, [&](uint32_t a, uint32_t b) { return indices[a] < indices[b]; });
        for_each_channel([&](auto &channel) { PermuteFaces(data, perm, channel.Domain, channel.Values, 1u); });
        for (auto &custom : attrs.Custom) PermuteFaces(data, perm, custom.Domain, custom.Words, AttributeComponents(custom.Type));
        if (auto &shading = attrs.Shading) {
            PermuteFaces(data, perm, SourceDomain::Face, shading->FlatFaces, 1u);
            PermuteFaces(data, perm, SourceDomain::Corner, shading->SharpEdges, 1u);
            if (!shading->CornerNormals.empty()) PermuteFaces(data, perm, SourceDomain::Corner, shading->CornerNormals, 1u);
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

PreparedMesh PrepareMeshSources(MeshData &data, MeshAttributes &attrs) {
    const auto face_count = data.FaceCount();
    // Tangents, colors and UVs attach to polygon corners before welding rewrites vertex indices.
    PreparedMesh prepared;
    if (face_count > 0) {
        const auto gather_corners = [&]<typename T>(std::optional<SourceValues<T>> &src, std::vector<T> &out, bool wires = true) {
            if (!src) return;
            out = GatherCorners(data, src->Domain, std::move(src->Values), 1u, wires);
            src.reset();
        };
        gather_corners(attrs.Tangents, prepared.Layers.Tangents);
        gather_corners(attrs.Colors0, prepared.Layers.Colors);
        gather_corners(attrs.TexCoords0, prepared.Layers.Uvs[0]);
        gather_corners(attrs.TexCoords1, prepared.Layers.Uvs[1]);
        gather_corners(attrs.TexCoords2, prepared.Layers.Uvs[2]);
        gather_corners(attrs.TexCoords3, prepared.Layers.Uvs[3]);
        gather_corners(attrs.Normals, prepared.AuthoredCornerNormals, false);
        // Preserve face and edge domains and map other attributes to corners.
        for (auto &custom : attrs.Custom) {
            if (custom.Domain == SourceDomain::Face || custom.Domain == SourceDomain::Edge) continue;
            custom.Words = GatherCorners(data, custom.Domain, std::move(custom.Words), AttributeComponents(custom.Type), true);
            custom.Domain = SourceDomain::Corner;
        }
    }
    return prepared;
}

// Promote corner attributes to vertex attributes when all values at each vertex agree.
void CreateCustomAttributes(MeshStore &meshes, uint32_t id, std::span<const CustomAttribute> attributes) {
    if (attributes.empty()) return;
    const auto &a = meshes.Arenas();
    const auto &record = meshes.Get(id);
    const auto vertices = a.Vertices.Dense(record.Vertices), corners = a.FaceCorners.Dense(record.FaceCorners), faces = a.FaceTriangles.Dense(record.FaceData);
    const Mesh mesh{meshes, id};
    const auto &c = mesh.GetConnectivity();
    uint32_t face_corners = 0u;
    for (const auto f : mesh.faces()) face_corners += c.FaceRange(*f).y - c.FaceRange(*f).x;
    for (const auto &custom : attributes) {
        const auto n = AttributeComponents(custom.Type);
        std::vector<uint32_t> element_words;
        bool uniform = custom.Domain == SourceDomain::Corner;
        if (uniform) {
            element_words.assign(size_t(vertices.Count) * n, 0u);
            std::vector<uint8_t> seen(vertices.Count, 0u);
            const auto corner_vertices = a.FaceCorners.Get(corners);
            for (uint32_t k = 0u; k < face_corners && uniform; ++k) {
                const auto v = corner_vertices[k];
                const auto value = std::span{custom.Words}.subspan(size_t(k) * n, n);
                const auto stored = std::span{element_words}.subspan(size_t(v) * n, n);
                if (!seen[v]) std::ranges::copy(value, stored.begin());
                else uniform = std::ranges::equal(value, stored);
                seen[v] = 1u;
            }
            // Use the first wire corner value for wire-only vertices.
            for (uint32_t k = face_corners; uniform && k < corners.Count && size_t(k + 1u) * n <= custom.Words.size(); ++k) {
                const auto v = corner_vertices[k];
                if (std::exchange(seen[v], uint8_t{1u})) continue;
                std::ranges::copy(std::span{custom.Words}.subspan(size_t(k) * n, n), element_words.begin() + size_t(v) * n);
            }
        }
        // Use the last incoming face corner for each edge and append wire values in wire order.
        if (custom.Domain == SourceDomain::Edge) {
            element_words.assign(size_t(mesh.EdgeCount()) * n, 0u);
            const auto copy = [&](uint32_t value, uint32_t h) { std::ranges::copy(std::span{custom.Words}.subspan(size_t(value) * n, n), element_words.begin() + size_t(*c.Edge(he::HH{h})) * n); };
            for (uint32_t h = 0u; h < face_corners; ++h) copy(h, h);
            for (uint32_t k = 0u; size_t(face_corners + k + 1u) * n <= custom.Words.size() && face_corners + 2u * k < corners.Count; ++k) copy(face_corners + k, face_corners + 2u * k);
        }
        const auto domain = uniform || custom.Domain == SourceDomain::Vertex ? AttributeDomain::Vertex :
            custom.Domain == SourceDomain::Face                              ? AttributeDomain::Face :
            custom.Domain == SourceDomain::Edge                              ? AttributeDomain::Edge :
                                                                               AttributeDomain::Corner;
        const auto &words = uniform || domain == AttributeDomain::Edge ? element_words : custom.Words;
        const auto count = domain == AttributeDomain::Vertex ? vertices.Count : domain == AttributeDomain::Face ? faces.Count :
            domain == AttributeDomain::Edge                                                                     ? uint32_t(element_words.size() / n) :
                                                                                                                  corners.Count;
        const std::string_view name{custom.Name.data(), strnlen(custom.Name.data(), custom.Name.size())};
        auto attribute = meshes.FindAttribute(id, name);
        if (attribute != InvalidOffset && (meshes.GetAttribute(attribute).Domain != domain || meshes.GetAttribute(attribute).Type != custom.Type)) {
            meshes.ReleaseAttribute(attribute);
            attribute = InvalidOffset;
        }
        const bool fresh = attribute == InvalidOffset;
        if (fresh) attribute = meshes.AddAttribute(id, domain, custom.Type, name).value();
        WithAttributeScalar(custom.Type, [&]<AttributeScalar T>() {
            const auto values = std::make_unique<T[]>(count);
            for (uint32_t i = 0u; i < std::min(count, uint32_t(words.size() / n)); ++i) {
                if constexpr (std::same_as<T, bool>) values[i] = words[i] != 0u;
                else std::memcpy(&values[i], &words[size_t(i) * n], sizeof(T));
            }
            if (!fresh) {
                const auto previous = meshes.AttributeView<T>(attribute);
                uint32_t i = 0;
                while (i < count && previous[i] == values[i]) ++i;
                if (i == count) return;
            }
            meshes.SetAttribute<T>(attribute, 0u, std::span<const T>{values.get(), count});
        });
    }
}

void InitializeSharpness(MeshStore &meshes, const Mesh &mesh, const MeshPrimitives &primitives, bool flat_shaded) {
    if (mesh.FaceCount() == 0) return;
    const auto sharp_faces = meshes.EditFaceSharpness(mesh.GetStoreId());
    if (flat_shaded) {
        std::ranges::fill(sharp_faces, uint8_t{1});
    } else if (!primitives.AttributeFlags.empty()) {
        for (uint32_t fi = 0; fi < sharp_faces.size(); ++fi) {
            const auto pi = fi < primitives.ElementPrimitiveIndices.size() ? primitives.ElementPrimitiveIndices[fi] : 0u;
            if (pi < primitives.AttributeFlags.size() && !(primitives.AttributeFlags[pi] & MeshAttributeBit_Normal)) sharp_faces[fi] = 1;
        }
    }
}

// Mark faces flat when all authored normals match the face normal and mark edges sharp at normal discontinuities.
void SharpenAuthored(MeshStore &meshes, const Mesh &mesh, const MeshData &data, std::span<const vec3> authored, const FaceLoops &loops) {
    const auto id = mesh.GetStoreId();
    const auto sharp_faces = meshes.EditFaceSharpness(id);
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
        if (flat) sharp_faces[fi] = 1;
    }

    if (mesh.EdgeCount() == 0) return;
    const auto sharp_edges = meshes.EditEdgeSharpness(id);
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
            if (discontinuous(fi, opposite_face, from) || discontinuous(fi, opposite_face, corner.Vertex)) sharp_edges[corner.Edge] = 1;
        }
    }
}
void ApplyHeldSharpness(MeshStore &meshes, const Mesh &mesh, const HeldShading &held) {
    const auto id = mesh.GetStoreId();
    std::ranges::copy(held.FlatFaces, meshes.EditFaceSharpness(id).begin());
    const auto &c = mesh.GetConnectivity();
    const auto sharp_edges = meshes.EditEdgeSharpness(id);
    for (uint32_t h = 0; h < held.SharpEdges.size(); ++h) {
        if (held.SharpEdges[h]) sharp_edges[*c.Edge(he::HH{h})] = 1;
    }
}

MeshStore::LayerChanges ApplySourceLayers(MeshStore &store, const Mesh &mesh, const MeshSource &source, const PreparedMesh &prepared) {
    const auto id = mesh.GetStoreId();
    const auto &held = source.Attrs.Shading;
    const bool authored = !prepared.AuthoredCornerNormals.empty() || (held && held->AuthoredNormals);
    const auto changes = store.SetMeshLayers(id, source.Data, source.Attrs, source.Primitives, prepared.Layers, authored);
    CreateCustomAttributes(store, id, source.Attrs.Custom);
    if (held) ApplyHeldSharpness(store, mesh, *held);
    else if (changes.Shade) InitializeSharpness(store, mesh, source.Primitives, source.FlatShaded);
    return changes;
}
} // namespace

std::optional<SourceRefresh> RefreshMeshSource(state::Registry &r, uint32_t id, MeshSource &source) {
    auto &store = r.Resources.get<MeshStore>();
    const Mesh mesh{store, id};
    const auto &record = store.Get(id);
    const auto &a = store.Arenas();
    auto &data = source.Data;
    const auto refresh_positions = [&] {
        if (std::ranges::equal(a.Vertices.Get(record.Vertices), data.Positions, {}, &Vertex::Position)) return false;
        const auto dst = a.Vertices.Buffer.GetMutableSpan<Vertex>(a.Vertices.Dense(record.Vertices));
        for (size_t i = 0; i < dst.size(); ++i) dst[i].Position = data.Positions[i];
        return true;
    };
    if (record.PointData.Count && record.PrimitiveMaterials.Count <= 1 && source.Primitives.MaterialIndices.size() <= 1 && source.Attrs.PointData.size() == record.PointData.Count && data.Positions.size() == mesh.VertexCount() &&
        source.Attrs.Custom.empty() && !source.Attrs.Colors0 && !record.VertexColors.Count) {
        const bool changed = !std::ranges::equal(a.PointData.Get(record.PointData), source.Attrs.PointData);
        if (changed) std::ranges::copy(source.Attrs.PointData, a.PointData.Buffer.GetMutableSpan<uint32_t>(record.PointData).begin());
        return SourceRefresh{refresh_positions() || changed, false};
    }
    if (!data.FaceCount() || source.Weld || !data.Edges.empty() || !record.FacePrimitivesReady ||
        data.FaceCount() != mesh.FaceCount() || data.Positions.size() != mesh.VertexCount() ||
        data.FaceCorners.size() != mesh.HalfEdgeCount() || !(a.FaceCorners.Set(record.FaceCorners).Flags & 1u) ||
        !(a.FaceTriangles.Set(record.FaceData).Flags & 1u) || record.PrimitiveMaterials.Count != std::max<size_t>(1, source.Primitives.MaterialIndices.size())) return {};

    OrderFaces(data, source.Attrs, source.Primitives);
    if (!std::ranges::equal(data.FaceCorners, a.FaceCorners.Get(record.FaceCorners))) return {};
    const auto &connectivity = mesh.GetConnectivity();
    for (uint32_t f = 0; f < data.FaceCount(); ++f)
        if (connectivity.FaceRange(f).x != data.FaceStart(f)) return {};

    const bool moved = refresh_positions();
    auto prepared = PrepareMeshSources(data, source.Attrs);
    std::vector<uint32_t> removed;
    store.ForEachNamedAttribute(id, [&](uint32_t i, const NamedAttribute &attr) {
        if (!std::ranges::contains(source.Attrs.Custom, attr.Name, &CustomAttribute::Name)) removed.push_back(i);
    });
    for (auto i : removed) store.ReleaseAttribute(i);
    const auto changes = ApplySourceLayers(store, mesh, source, prepared);
    if (changes.Shade) {
        if (!prepared.AuthoredCornerNormals.empty()) VisitFaceLoops(store, GetMeshPipelines(r), std::span{&id, 1u}, [&](uint32_t, FaceLoops &&loops) {
            SharpenAuthored(store, mesh, data, prepared.AuthoredCornerNormals, loops);
        });
        ShadeNewMeshes(r);
        const auto &held = source.Attrs.Shading;
        ApplyCornerNormals(store, mesh, prepared.AuthoredCornerNormals, held ? std::span{held->CornerNormals} : std::span<CustomNormal>{});
    }
    return SourceRefresh{moved, changes.Render};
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
            prepared[i] = PrepareMeshSources(sources[i].Data, sources[i].Attrs);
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
            made.HeldCornerNormals.resize(Mesh{meshes, ids[i]}.HalfEdgeCount());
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

void ApplyCornerNormals(MeshStore &meshes, const Mesh &mesh, std::span<const vec3> authored, std::span<const CustomNormal> held) {
    const auto id = mesh.GetStoreId();
    if (!held.empty()) return meshes.SetCustomCornerNormals(id, held);
    const auto &record = meshes.Get(id);
    if (authored.empty() || record.TriangleCount == 0) return;
    const auto derived = meshes.GetCornerNormalView(id);
    std::vector<CustomNormal> offsets(mesh.HalfEdgeCount());
    bool any = false;
    for (const auto face : mesh.faces()) {
        const auto range = derived.Connectivity.FaceRange(*face);
        for (uint32_t h = range.x; h < range.y; ++h) {
            const auto authored_normal = authored[h], normal = derived[h];
            if (NormalsMatch(authored_normal, normal).value_or(true)) continue;
            offsets[h].Offset = EncodeNormalOffset(authored_normal / Length(authored_normal), derived.Frame(h, normal));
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
    if (!record.HasAuthoredNormals || record.TriangleCount == 0 || record.MorphTargetCount == 0) return;
    bool has_authored_delta = false;
    arenas.Vertices.ForEach(record.Vertices, [&](ElementHandle handle, ElementAddress) {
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
    const TriangleFaceView face_ids{meshes.GetTriangleCorners(id), arenas.HalfedgeFaces.Buffer.GetSpan<uint32_t>()};
    const auto compose = [&](const CornerNormalSources &normals, uint32_t ci) {
        return ComposeCornerNormal(meshes, id, classes, arenas.NormalSectors.View(record.NormalSectors), arenas.FaceSharpness.Buffer.GetSpan<uint8_t>(), record.Classification, ci, vertices, face_ids, normals);
    };
    const CornerNormalSources rest{.VertexNormals = arenas.BaseVertexNormals.Buffer.GetSpan<vec3>(), .FaceNormals = arenas.BaseFaceNormals.Buffer.GetSpan<vec3>()};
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
