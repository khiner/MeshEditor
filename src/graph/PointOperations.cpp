#include "graph/PointOperations.h"
#include "mesh/MeshConnectivityGpu.h"
#include "mesh/ScratchPasses.h"
#include "state/Registry.h"

namespace graph {
namespace {
bool Sorted(const PointEdit &j) { return j.Group.ValuesSlot != InvalidSlot || j.Weight.ValuesSlot != InvalidSlot; }
bool Remap(const PointEdit &j) { return j.Op == PointOp::Delete || j.Op == PointOp::Duplicate || j.Op == PointOp::Split; }
bool Field(const PointEdit &j) { return j.Op == PointOp::Radius || j.Op == PointOp::Tangent; }

std::optional<NodeFault> Prepare(const MeshStore &store, const PointTask &task, PointEdit &j) {
    const auto &r = store.Get(task.Id);
    const auto &g = *store.Points(task.Id);
    const bool points = g.Basis == PointBasis::Points;
    j.Count = g.Controls;
    j.Curves = g.Curves;
    j.Src = store.PointBinding(r);
    j.First = store.Arenas().Vertices.Dense(r.Vertices).Offset;
    if (task.Mask) {
        auto m = task.Mask->Vertices;
        j.Mask = {m.Arena->Buffer.Slot, m.First * MeshElementBlockWords + j.First / 32};
    }
    if (j.Op == PointOp::Radius) {
        if (!std::isfinite(j.Factor) || j.Factor < 0) return NodeFault::Parameter;
    } else if (j.Op == PointOp::Tangent) {
        if (!g.Tangents) return NodeFault::Unavailable;
    } else if (r.Skin.Count || r.Morph.Count) return NodeFault::Unavailable;
    else if (j.Op == PointOp::Connect) {
        if (!points) return NodeFault::Unavailable;
        if (g.Controls == 1) return NodeFault::Parameter;
    } else if (points && j.Op != PointOp::Delete && j.Op != PointOp::Duplicate) return NodeFault::Unavailable;
    else if (j.Op == PointOp::Split && g.Basis != PointBasis::Linear && g.Basis != PointBasis::Bezier) return NodeFault::Parameter;
    else if (j.Op == PointOp::Sample || j.Op == PointOp::Sweep) {
        if (j.Op == PointOp::Sweep) {
            if (j.Sides < 3) return NodeFault::Parameter;
            if (g.Orientation.Offset) j.Sides = 2;
        }
        const auto ends = g.Wrap == CurveWrap::Periodic ? 0u : g.Curves;
        const uint64_t samples = uint64_t(PointFieldSize(PointDomain::Varying, g) - ends) * j.Resolution + ends;
        if (!j.Resolution || samples > InvalidOffset / std::max(1u, j.Sides) / 4u) return NodeFault::Parameter;
        j.ResultCount = uint32_t(samples);
    }
    if (Remap(j) && g.Controls > InvalidOffset / 2) return NodeFault::Parameter;
    return {};
}

// Classify every ready record before observing any output size. Only variable layouts need a host observation.
void Classify(mtl::ComputeChain &chain, const MeshPipelines &pipes, const MeshStore &store, std::span<PointTask> tasks, std::span<PointEdit> jobs) {
    std::vector<Range> scans, totals;
    bool sort = false, read = false;
    const auto allocate = [&](uint64_t n) { return TakeScratch(chain, n).Offset; };
    const auto scan = [&](auto &list, uint32_t n) { return list.emplace_back(TakeScratch(chain, uint64_t(n) + 1)).Offset; };
    for (uint32_t i = 0; i < tasks.size(); ++i) {
        const auto &g = *store.Points(tasks[i].Id);
        auto &j = jobs[i];
        j.Scratch = {chain.Scratch.Buffer.Slot, 0};
        if (!j.Count) continue;
        if (Remap(j)) {
            j.Prefix = scan(scans, j.Count);
            if (j.Curves) {
                j.Starts = scan(totals, j.Curves);
                j.Strands = scan(totals, j.Curves);
            } else if (j.Op == PointOp::Duplicate && g.Ids) {
                const auto words = TileCount(2ull * j.Count, 32);
                j.IdBits = allocate(words);
                j.IdRanks = scan(totals, words);
            }
        } else if (Sorted(j)) {
            sort = true;
            j.Keys = allocate(2ull * j.Count);
            j.Order = allocate(j.Count);
            j.Sort = allocate(j.Count + 16ull * (TileCount(j.Count, TileElements) + 1));
            if (j.Group.ValuesSlot != InvalidSlot) j.Prefix = scan(scans, j.Count);
        } else if (j.Op == PointOp::Reverse && tasks[i].Mask) j.Prefix = allocate(j.Curves);
        else if (!(j.Op == PointOp::Radius && tasks[i].Mask && j.Curves && (g.Radius.Domain == PointDomain::Constant || g.Radius.Domain == PointDomain::Uniform))) continue;
        j.Flags = allocate(1);
        read |= Remap(j) || j.Group.ValuesSlot != InvalidSlot || j.Op == PointOp::Radius;
    }
    const auto pass = [&](MeshPass p, auto size) {
        if (std::ranges::any_of(jobs, size)) mtl::GatherPass(chain, pipes[p], jobs, size);
    };
    pass(MeshPass::PointClassify, [](auto &j) { return j.Flags ? j.Count : 0u; });
    if (sort) {
        SortPoints(chain, pipes, jobs);
        pass(MeshPass::PointGroups, [](auto &j) { return j.Group.ValuesSlot != InvalidSlot ? j.Count : 0u; });
    }
    if (!scans.empty()) ScanScratch(chain, pipes, scans);
    if (!totals.empty()) {
        pass(MeshPass::PointCounts, [](auto &j) {
            if (j.IdBits) return TileCount(2ull * j.Count, 32);
            return Remap(j) ? j.Curves : 0u;
        });
        ScanScratch(chain, pipes, totals);
    }
    if (read) chain.Submit();
}

MeshStore::GeneratedMesh Plan(const MeshStore &store, const PointTask &task, PointEdit &j, std::span<const uint32_t> x) {
    const auto &r = store.Get(task.Id);
    const auto &g = *store.Points(task.Id);
    MeshStore::GeneratedMesh out;
    auto &layout = out.Points;
    auto &shape = layout.Geometry;
    if (j.Op == PointOp::Tangent) return out;
    if (j.Op == PointOp::Radius) {
        auto domain = task.Mask ? g.Radius.Domain : PointDomain::Constant;
        if (task.Mask && (domain == PointDomain::Uniform || domain == PointDomain::Constant)) domain = j.Curves && !x[j.Flags] ? PointDomain::Uniform : PointDomain::Vertex;
        if (g.Radius.Offset && g.Radius.Domain == domain && !g.Radius.Indices) return out;
        j.PrefixWords = g.Radius.Indices ? g.Radius.Indices : (g.Radius.Offset ? g.Radius.Offset : r.PointData.Count);
        shape = g;
        layout.Words = j.PrefixWords;
        shape.Radius = layout.Field<float>(domain);
        return out;
    }
    if (j.Op == PointOp::Sweep) {
        const auto ends = g.Wrap == CurveWrap::Periodic ? 0u : g.Curves;
        return {j.ResultCount * j.Sides, (j.ResultCount - ends) * (j.Sides == 2 ? 1u : j.Sides), std::max(1u, r.PrimitiveMaterials.Count)};
    }
    layout = {.Geometry = g};
    if (j.Op == PointOp::Connect) {
        shape.Basis = PointBasis::Linear;
        shape.Wrap = task.Cyclic ? CurveWrap::Periodic : CurveWrap::Open;
        shape.Curves = j.Group.ValuesSlot != InvalidSlot && j.Count ? x[j.Prefix + j.Count] : uint32_t(j.Count != 0);
    } else if (j.Op == PointOp::Sample) shape = PointGeometry{.Controls = j.ResultCount};
    else if (Remap(j) && j.Count) {
        if (g.Curves) {
            shape.Controls = x[j.Starts + j.Curves];
            shape.Curves = x[j.Strands + j.Curves];
        } else {
            auto selected = x[j.Prefix + j.Count];
            shape.Controls = j.Op == PointOp::Delete ? g.Controls - selected : g.Controls + selected;
        }
    }
    j.ResultCount = shape.Controls;
    layout.Pack(g.Ids && j.Op != PointOp::Connect, [&](auto member) -> std::optional<PointDomain> {
        const auto f = g.*member;
        if (!f.Offset) return {};
        return j.Op == PointOp::Sample || (j.Op == PointOp::Connect && f.Domain == PointDomain::Varying) ? PointDomain::Vertex : f.Domain;
    });
    out.Vertices = j.ResultCount;
    out.Materials = r.PrimitiveMaterials.Count;
    return out;
}

// Preserve the mask for Metal and gather only block ranges for dispatch and history.
void CaptureField(mtl::ComputeChain &chain, const MeshStore &store, const PointTask &task, PointEdit &j, std::vector<uint32_t> &blocks, std::vector<Range> &ranges) {
    auto view = store.Points(task.Id);
    const bool radius = j.Op == PointOp::Radius;
    const uint32_t stride = radius ? 1 : 3, base = j.Src.Offset + (radius ? view->Radius.Offset : view->Tangents);
    const auto add = [&](uint32_t first, uint32_t end) { ranges.push_back({base + stride * first, stride * (end - first)}); };
    j.ResultCount = j.Count;
    if (!task.Mask) {
        if (radius) j.ResultCount = 1;
        return add(0, j.ResultCount);
    }
    const bool varying = radius && j.Curves && view->Radius.Domain == PointDomain::Varying;
    const auto masks = task.Mask->Vertices.Arena->Get({j.Mask.Offset / MeshElementBlockWords, TileCount(j.Count, MeshElementBlockSize)});
    SelectedPointBlocks(blocks, view, masks, varying && view->Basis != PointBasis::Linear && view->Basis != PointBasis::Hermite);
    if (blocks.size() != masks.size()) {
        j.ResultCount = uint32_t(blocks.size() * MeshElementBlockSize);
        if (!blocks.empty()) j.Blocks = chain.Upload(BytesOf(blocks)).Offset;
    }
    ForEachIndexRun(blocks, [&](size_t i, size_t n) {
        const auto first = blocks[i] * MeshElementBlockSize;
        const auto last = std::min(j.Count, (blocks[i + n - 1] + 1) * MeshElementBlockSize) - 1;
        if (radius && j.Curves && view->Radius.Domain == PointDomain::Uniform) add(view.Owner(first), view.Owner(last) + 1);
        else if (varying) {
            add(RadiusWriter(*view, view.Curve(first), first), RadiusWriter(*view, view.Curve(last), last) + 1);
        } else add(first, last + 1);
    });
}

void BuildBatch(state::Registry &r, mtl::ComputeChain &chain, std::span<PointTask> tasks, std::span<PointEdit> jobs, bool &created) {
    auto &store = r.Resources.get<MeshStore>();
    const auto &pipes = GetMeshPipelines(r);
    const auto &a = store.Arenas();
    Classify(chain, pipes, store, tasks, jobs);
    std::vector<MeshStore::GeneratedMesh> outputs(tasks.size());
    std::vector<AttributeType> added;
    bool reserve = false;
    const auto x = chain.Scratch.Buffer.GetSpan<uint32_t>();
    for (size_t i = 0; i < jobs.size(); ++i) {
        auto &j = jobs[i];
        if (j.Src.Slot == InvalidSlot) continue;
        if ((Remap(j) || j.Group.ValuesSlot != InvalidSlot) && j.Flags && x[j.Flags]) {
            *tasks[i].Result = std::unexpected(NodeFault::Parameter);
            j = {};
            continue;
        }
        auto &d = outputs[i];
        d = Plan(store, tasks[i], j, x);
        if (!Field(j) || j.PrefixWords) {
            added.clear();
            if (!tasks[i].Copies.empty()) added.push_back(AttributeType::Bool);
            const auto &g = *store.Points(tasks[i].Id);
            if (d.Faces && g.Color.Offset) added.push_back(AttributeType::Vec3);
            if (d.Faces && g.Opacity.Offset) added.push_back(AttributeType::Float);
            store.PlanGenerated(tasks[i].Id, d, added);
            reserve = true;
        }
    }
    if (reserve) store.CommitReserves();
    std::vector<Range> retired, writes;
    std::vector<uint32_t> polygons, blocks;
    std::vector<TopologyAttribute> attrs;
    for (size_t i = 0; i < jobs.size(); ++i) {
        auto &j = jobs[i];
        if (j.Src.Slot == InvalidSlot) continue;
        auto &task = tasks[i];
        auto &d = outputs[i];
        auto id = task.Id;
        if (j.PrefixWords) {
            retired.push_back(store.AllocatePointData(id, d.Points));
            j.ResultCount = task.Mask ? j.Count : 1u;
        } else if (Field(j)) CaptureField(chain, store, task, j, blocks, writes);
        else {
            attrs.clear();
            id = store.CreateGenerated(id, d, attrs);
            created = true;
        }
        *task.Result = id;
        auto &to = store.Get(id);
        j.Dst = store.PointBinding(to);
        if (Field(j)) continue;
        const auto &src = store.Get(task.Id);
        const auto target = a.Vertices.Dense(to.Vertices);
        j.Target = target.Offset;
        j.VertexSlot = a.Vertices.Buffer.Slot;
        j.Outgoing = a.OutgoingHalfedges.Buffer.Slot;
        j.Roots = a.VertexCorners.Buffer.Slot;
        j.Normals = a.BaseVertexNormals.Buffer.Slot;
        j.Materials = store.Layers(task.Id).VertexPrimitives;
        if (d.Faces) {
            polygons.push_back(id);
            j.Centers = TakeScratch(chain, 3ull * j.ResultCount).Offset;
            if (j.Sides > 2) j.Frames = TakeScratch(chain, 3ull * j.ResultCount).Offset;
            j.Faces = {a.FaceRanges.Buffer.Slot, a.FaceTriangles.Dense(to.FaceData).Offset};
            j.Corners = {a.FaceCorners.Buffer.Slot, a.FaceCorners.Dense(to.FaceCorners).Offset};
            const auto &g = *store.Points(task.Id);
            const auto field = [&](PointField f, std::string_view name, AttributeType type) {
                // A curve's named attribute takes the place of its field.
                if (!f.Offset || store.FindAttribute(id, name) != InvalidOffset) return NamedAttributeRef{};
                return store.AttributeRef(store.AddAttribute(id, AttributeDomain::Vertex, type, name, MissingValue(name)).value());
            };
            j.OutColor = field(g.Color, ColorName, AttributeType::Vec3);
            j.OutOpacity = field(g.Opacity, OpacityName, AttributeType::Float);
            j.OutMaterials = store.Layers(id).FacePrimitives;
        } else {
            j.OutMaterials = store.Layers(id).VertexPrimitives;
            const Range blocks{j.Target / MeshElementBlockSize, TileCount(target.Count, MeshElementBlockSize)};
            if (task.Publish && (task.Mask || !task.Copies.empty()) && j.Op != PointOp::Delete) {
                j.Selection = a.VertexSelection.Buffer.Slot;
                a.VertexSelection.CaptureWrite(blocks);
            }
            if (src.SelectionSummary.Count && store.GetHiddenElements(task.Id, Element::Vertex).Count()) {
                j.Hidden = a.VertexHidden.Buffer.Slot;
                a.VertexHidden.CaptureWrite(blocks);
            }
        }
        if (!attrs.empty()) {
            j.Attributes = chain.Upload(std::as_bytes(std::span{attrs})).Offset;
            j.AttributeCount = attrs.size();
        }
        if (!task.Copies.empty()) j.Copies = store.AttributeRef(store.AddAttribute(id, AttributeDomain::Vertex, AttributeType::Bool, task.Copies).value());
    }
    a.PointData.Buffer.CaptureWriteRanges(writes, sizeof(uint32_t));
    const auto pass = [&](MeshPass p, auto size) {
        if (std::ranges::any_of(jobs, size)) mtl::GatherPass(chain, pipes[p], jobs, size);
    };
    pass(MeshPass::PointFields, [](const auto &j) { return Field(j) ? std::max(j.ResultCount, j.PrefixWords) : 0u; });
    pass(MeshPass::PointEmit, [](const auto &j) {
        if (Field(j)) return 0u;
        // Empty geometry can still carry a constant field.
        return j.Resolution ? j.ResultCount : std::max(j.Count, 1u);
    });
    pass(MeshPass::PointDuplicateIds, [](const auto &j) { return j.IdBits ? 2 * j.Count : 0u; });
    if (!polygons.empty()) {
        pass(MeshPass::PointFrames, [](const auto &j) { return j.Frames ? j.Curves : 0u; });
        pass(MeshPass::PointSweep, [](const auto &j) { return j.Sides * j.ResultCount; });
    }
    chain.Submit();
    store.ReleasePointData(std::move(retired));
    if (!polygons.empty()) {
        BuildConnectivityNow(r, polygons);
    }
}
} // namespace
bool PointBatch::Execute(state::Registry &r, mtl::ComputeChain &chain) {
    auto &store = r.Resources.get<MeshStore>();
    for (size_t i = 0; i < Jobs.size(); ++i) {
        if (auto fault = Prepare(store, Tasks[i], Jobs[i])) {
            *Tasks[i].Result = std::unexpected(*fault);
            Jobs[i] = {};
        }
    }
    const auto split = ChunkByScratch(Jobs.size(), ScratchWordBudget, [&](uint32_t i) {
        const auto &j = Jobs[i];
        return uint32_t(std::min<uint64_t>(InvalidOffset, 512ull + (Remap(j) ? 2ull * j.Curves + 2ull * j.Count : Sorted(j) ? 6ull * j.Count :
                                                                        Field(j)                                            ? TileCount(j.Count, MeshElementBlockSize) :
                                                                                                                              j.Curves) +
                                               (j.Sides ? 6ull * j.ResultCount : 0ull)));
    });
    bool created = false;
    for (auto chunk : split.Chunks) {
        chain.ReleaseScratch();
        chain.Scratch.ReserveAdditional(split.WidestWords);
        BuildBatch(r, chain, std::span{Tasks}.subspan(chunk.Offset, chunk.Count), std::span{Jobs}.subspan(chunk.Offset, chunk.Count), created);
    }
    for (auto field : Inputs) store.ReleaseAttribute(field);
    Inputs.clear();
    Jobs.clear();
    Tasks.clear();
    return created;
}
} // namespace graph
