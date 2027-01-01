#include "viewport/SurfaceFrame.h"

#include "Profile.h"
#include "SortUnique.h"
#include "TransformMath.h"
#include "gpu/CornerClassMode.h"
#include "gpu/InstanceRecord.h"
#include "gpu/MeshletInstanceFlag.h"
#include "gpu/MotionBlurTilesFlattenPushConstants.h"
#include "gpu/PBRMaterial.h"
#include "gpu/VertexBlockPushConstants.h"
#include "gpu/WideTree.h"
#include "graph/Cook.h"
#include "graph/GeometryCache.h"
#include "graph/Graph.h"
#include "graph/MaterialGraphs.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshPipelines.h"
#include "mesh/MeshStore.h"
#include "mesh/NormalDeriveGpu.h"
#include "mesh/TopologyOperations.h"
#include "metal/Dispatch.h"
#include "metal/MetalCpp.h"
#include "metal/PhysicalPages.h"
#include "render/Encoding.h"
#include "render/GpuBufferOps.h"
#include "render/GpuSceneState.h"
#include "render/MaterialComponents.h"
#include "render/MaterialPatterns.h"
#include "render/MeshletBuildGpu.h"
#include "render/RenderStores.h"
#include "render/Textures.h"
#include "render/ViewportSubmission.h"
#include "scene/Entity.h"
#include "state/Registry.h"
#include "timeline/Timeline.h"
#include "viewport/FrameState.h"
#include "viewport/InteractionComponents.h"
#include "viewport/Viewport.h"

#include <set>

uint32_t SurfaceFrame::DrawId(uint32_t slot, uint32_t mesh) const {
    const auto *instance = Instances.Find<InstanceRecord>(slot);
    return instance ? instance->Mesh : mesh;
}

const SurfaceFrame::Draw *SurfaceFrame::Sampled(uint32_t record, state::Entity mesh) const {
    const auto offset = Records.Offset(record);
    if (!offset || Published.empty()) return nullptr;
    const auto &[key, draw] = *Published.at(offset - Records.Row<MeshRecord>(sizeof(uint32_t) * Records.Count));
    return mesh == state::Null || mesh == key.Mesh ? &Geometry(draw) : nullptr;
}

std::string SurfaceDisplayStatus(const state::Registry &r, state::Entity mesh) {
    bool fixed = false, adaptive = false, unavailable = false;
    std::string detail;
    uint32_t methods = 0;
    for (const auto [entity, viewport] : r.view<const Viewport>().each()) {
        if (!viewport.Surfaces) {
            fixed = true;
            continue;
        }
        const auto &frame = *viewport.Surfaces;
        const auto poses = frame.Poses(mesh);
        fixed |= poses.empty();
        for (const auto &[_, pose] : poses) {
            const auto &draw = frame.Geometry(pose);
            if (draw.Reduction && detail.empty()) {
                detail = std::format(" ({})", draw.Reduction);
                if (draw.ReducedFace != InvalidOffset) detail += std::format(" · face {}", draw.ReducedFace);
                if (draw.Bias) detail += std::format(" · up to {} fewer level{}", draw.Bias, draw.Bias == 1 ? "" : "s");
            }
            if (!draw.Meshlets.Count || frame.Fixed) {
                fixed = true;
                unavailable |= !draw.Meshlets.Count;
                continue;
            }
            adaptive = true;
            methods |= draw.Methods;
        }
    }
    if (unavailable) return "Cage visible (surface unavailable)" + detail;
    if (adaptive && !detail.empty()) return (fixed ? "Mixed previews" : "Adaptive preview") + detail;
    if (adaptive && fixed) return "Adaptive and fixed previews";
    if ((methods & SurfaceMethod::Mixed) == SurfaceMethod::Mixed) return "Adaptive preview (mixed displacement)";
    if (methods & SurfaceMethod::Continuous) return "Adaptive preview (continuous displacement)";
    if (methods & SurfaceMethod::Failed) return "Adaptive preview (sampled displacement, displacement bound failed)";
    if (methods & SurfaceMethod::Sampled) return "Adaptive preview (sampled displacement)";
    if (adaptive) return "Adaptive preview";
    const auto target = SurfaceMesh(r, mesh);
    if (r.all_of<MeshDisplacement>(target)) return "Fixed preview (displacement)";
    if (r.all_of<PosedLayout>(target)) return "Fixed preview (deformation)";
    const auto *live = r.try_get<const EvaluatedMesh>(mesh);
    if (!live) return "No evaluated mesh";
    if (live->Deferred.Levels) return fixed ? "Fixed preview (viewport settings)" : "Adaptive preview pending";
    if (TryRecordOf(r, target) && !AdaptiveGeometry(GetMesh(r, target))) return "Fixed preview (mesh attributes or deformation)";
    return "Fixed preview";
}

namespace {
constexpr auto update = [](auto &&current, const auto &value) {
    if (current == value) return false;
    current = value;
    return true;
};

// Curvature error drops by a factor of four per refinement. Reuse the cut
// up to a spread of two refinement levels before paying for another mesh.
constexpr int MaxScaleGap = 4;

bool OutsideView(const mat4 &m, const AABB &box) {
    if (!(box.Min.x <= box.Max.x)) return false;
    const vec3 center = (box.Min + box.Max) * .5f, extent = (box.Max - box.Min) * .5f;
    const auto row = [&](unsigned i) { return vec4{m[0][i], m[1][i], m[2][i], m[3][i]}; };
    const auto outside = [&](vec4 plane) {
        const vec3 n{plane};
        const float margin = 16.f * std::numeric_limits<float>::epsilon() * (Dot(Abs(n), Abs(center) + extent) + std::abs(plane.w));
        return Dot(n, center) + plane.w + Dot(Abs(n), extent) < -margin;
    };
    const vec4 w = row(3);
    return outside(w + row(0)) || outside(w - row(0)) || outside(w + row(1)) || outside(w - row(1)) || outside(row(2)) || outside(w - row(2));
}

void BindSurface(SurfaceFrame &frame, const SurfaceFrame::Draw &draw, MeshRecord &mesh, bool scratch) {
    const auto &out = frame.Output;
    const auto &geometry = frame.Geometry(draw);
    const auto instances = draw.Slots.size();
    auto &display = mesh.Display;
    display.Bases.SurfaceSlot = out.Streams.Slot;
    display.Flags &= ~uint32_t(MeshletInstanceFlag::FaceNormal);
    display.Bases.Meshlets = geometry.Meshlets.Offset;
    display.Payloads = {};
    display.MeshletCount = geometry.Meshlets.Count;
    display.LodNodes = geometry.FirstNode;
    const auto nodes = scratch ? 0u : TreeNodeCount(geometry.Meshlets.Count);
    display.LodFirstMeshlet = TreeFirstItem(nodes);
    mesh.VertexSlot = out.Positions.Slot;
    mesh.IndexSlotOffset = {out.Corners.Slot, 0};
    mesh.TriangleSlot = out.Triangles.Slot;
    mesh.Connectivity = {.Bases = {.Faces = mesh.Connectivity.Bases.Faces, .Triangles = geometry.Triangles.Offset}, .CornersSlot = out.Corners.Slot, .HalfedgeFacesSlot = out.CornerFaces.Slot};
    mesh.CornerClassMode = uint32_t(CornerClassMode::Sampled);
    mesh.Layers = {.FacePrimitives = mesh.Layers.FacePrimitives, .NormalSectors = {out.Normals.Slot, 0}};
    if (scratch) return;
    const auto meshlets = uint64_t(instances) * display.MeshletCount;
    frame.ExtraMeshlets += meshlets;
    if (display.Flags & uint32_t(MeshletInstanceFlag::Wire)) frame.ExtraWireMeshlets += meshlets;
    frame.ExtraNodes += uint64_t(instances) * nodes;
    frame.Depth = std::max(frame.Depth, TreeDepth(nodes));
}

bool JoinedHeightField(const Mesh &mesh, uint32_t source, const SurfaceChannel &channel, const SurfaceHeight &height, FaceVaryingInterpolation mode) {
    using Rule = SurfaceChannel::Rule;
    if (channel.Interpolation != Rule::LinearCorner && channel.Interpolation != Rule::FaceVarying) return true;
    const auto &store = mesh.GetStore();
    // Linear boundary interpolation keeps both sides of an authored split linear.
    if (channel.Interpolation == Rule::FaceVarying && mode != FaceVaryingInterpolation::Boundaries) return !channel.Split;
    const auto &conn = mesh.GetConnectivity();
    const auto &a = store.GetAttribute(source);
    return WithAttributeScalar(a.Type, [&]<typename T> {
        const auto values = store.AttributeView<T>(source);
        for (auto edge : mesh.edges()) {
            const auto h = conn.EdgeHalfedge(*edge), t = conn.Opposite(h);
            if (!t || !conn.FaceOf(h) || !conn.FaceOf(t)) continue;
            const auto p = values.GetOr(*h), q = values.GetOr(*conn.Previous(t));
            const auto u = values.GetOr(*conn.Previous(h)), v = values.GetOr(*t);
            if (p == q && u == v) continue;
            if constexpr (std::same_as<T, vec2>) {
                // Repeat and mirrored repeat are invariant under translations by a whole period.
                if (height.Images != InvalidSlot && p - q == u - v) {
                    const auto mode = UnpackSampling(uint16_t(height.Sampling));
                    const auto matches = [](float d, TextureWrap w) {
                        return !d || (w == TextureWrap::Repeat && d == std::round(d)) ||
                            (w == TextureWrap::MirroredRepeat && d == 2.f * std::round(.5f * d));
                    };
                    if (matches(p.x - q.x, mode.WrapS) && matches(p.y - q.y, mode.WrapT)) continue;
                }
            }
            return false;
        }
        return true;
    });
}

// Resolve the material after pose grouping. All placements sharing these controls have the
// same effective displacement inputs, including world transforms for world-space programs.
bool DirectHeight(const state::Registry &r, const Mesh &cage, SurfaceFrame::Draw &draw, mtl::Buffer &heights, const std::vector<SurfaceChannel> &channels, FaceVaryingInterpolation mode) {
    draw.Height = draw.HeightField = InvalidOffset;
    const auto &input = *draw.Input;
    if (!input.Displaced || input.Mixed || input.NormalChannel != InvalidOffset) return false;
    const auto &store = cage.GetStore();
    const auto &gpu = r.Resources.get<const GpuBuffers>();
    const auto overrides = gpu.Instances.RecordBuffer.GetSpan<InstanceRecord>()[draw.Slots.front()].MaterialOffset;
    uint32_t material = InvalidOffset;
    bool single = true;
    ForEachTriangleMaterial(store, gpu, store.Get(input.StoreId), overrides, [&](uint32_t i) {
        single &= material == InvalidOffset || material == i;
        material = i;
    });
    const auto materials = GetMaterials(r);
    if (!single || material >= materials.size()) return false;
    draw.HeightMaterial = material;
    const auto &patterns = r.Resources.get<const MaterialPatterns>();
    const auto programs = DisplacementRecords(patterns);
    if (material >= programs.size() || programs[material].Program.Index == InvalidOffset)
        return materials[material].DisplacementUV == vec2{};
    const auto &pattern = programs[material];
    const auto &program = pattern.Program;
    if (pattern.Words != 1u) return false;
    if (!(program.Needs & ~OpNeedsTime) && program.Attributes.Slot == InvalidSlot) return true;
    const auto &shading = ShadingRegistry(r);
    const auto entity = MaterialAt(shading, material);
    const auto *code = shading.try_get<const graph::MaterialProgram>(entity);
    if (!code || !code->Height) return false;
    const auto &recipe = *code->Height;
    const auto values = shading.Resources.get<const GpuBuffers>().OpValues.Buffer.GetSpan<uint32_t>().subspan(program.Values.Offset);
    SurfaceHeight h{};
    h.Component = recipe.Component;
    h.Inner = h.Outer = {1.f, 0.f};
    using Op = graph::HeightRecipe::Operation;
    for (const auto &step : recipe.Steps) {
        if (step.Op == Op::Sine || step.Op == Op::Cosine) {
            h.Inner = h.Outer;
            h.Outer = {1.f, 0.f};
            h.Wave = step.Op == Op::Sine ? 1u : 2u;
            continue;
        }
        const float v = std::bit_cast<float>(values[step.Word]);
        if (step.Op == Op::Multiply) h.Outer *= v;
        else h.Outer.y += step.Op == Op::Add ? v : -v;
    }
    h.Outer *= materials[material].DisplacementScale;
    if (!std::isfinite(h.Inner.x) || !std::isfinite(h.Inner.y) || !std::isfinite(h.Outer.x) || !std::isfinite(h.Outer.y)) return false;
    if (code->Displacement->Attributes.empty()) {
        const auto model = program.Needs & OpNeedsWorld ? ToMatrix(gpu.Instances.TransformBuffer.GetSpan<Affine>()[draw.Slots.front()]) : mat4{1.f};
        for (uint32_t i = 0; i < 4; ++i) h.Axis[i] = model[i][h.Component];
        draw.Height = heights.Append(h);
        return true;
    }
    const auto columns = PatternColumns(patterns, pattern);
    if (columns.size() != 1) return false;
    const auto field = std::ranges::find(input.Fields, columns.front(), &SurfaceFrame::Field::Column);
    if (field == input.Fields.end() || !field->Active || field->Finite) return false;
    const auto components = AttributeComponents(store.GetAttribute(field->Source).Type);
    if (components != mx::Words(code->Displacement->Attributes[0].Type)) return false;
    if (recipe.Image != InvalidOffset) {
        if (components != 2) return false;
        h.Images = program.Images.Slot;
        h.ImageWord = program.Images.Offset + recipe.Image * (sizeof(OpImageTexture) / sizeof(uint32_t));
        h.Sampling = recipe.Sampling;
        h.Cubic = recipe.Cubic;
        const auto &source = code->Displacement->Images.at(recipe.Image);
        if (source.Frame.Owner != state::Null) return false;
        const auto image = graph::ImageOf(shading, entity, source);
        if (!image.Texture.Texture || !image.Width || !image.Height) return false;
        h.Size = {image.Width, image.Height};
        draw.Image = {image.Texture.Texture, h.Sampling & 15u, h.Component, source.Path.empty() && source.Read.ImageEntity != state::Null};
    } else if (h.Component >= components) return false;
    if (!JoinedHeightField(cage, field->Source, channels.at(field->Channel), h, mode)) return false;
    draw.HeightField = field->Column;
    draw.Height = heights.Append(h);
    return true;
}

// Keep material column order. Only vertex and corner reads need sampled addresses.
bool RequestFields(const state::Registry &r, SurfaceFrame::MeshInput &input, const ModelsBuffer &models, bool lit, bool output, bool exact, bool &refresh) {
    const auto &patterns = r.Resources.get<const MaterialPatterns>();
    const auto &store = r.Resources.get<const MeshStore>();
    const auto &gpu = r.Resources.get<const GpuBuffers>();
    const auto &reads = r.Resources.get<const GpuSceneState>().MaterialReads;
    const auto assigned = store.Get(input.StoreId).PrimitiveMaterials;
    const auto used = [&](std::string_view name) {
        if (output && std::ranges::contains(patterns.OutputColumns, name, &AttributeColumn::Name)) return true;
        if (!lit && (name == ColorName || name == OpacityName)) return true;
        if (!lit && !input.Displaced) return false;
        const auto uses = [&](uint32_t material) {
            return material >= reads.size() || std::ranges::binary_search(reads[material], name);
        };
        if (!assigned.Count) return uses(0);
        if (std::ranges::any_of(store.Arenas().PrimitiveMaterials.Get(assigned), uses)) return true;
        if (!gpu.InstanceMaterials.Buffer.UsedSize) return false;
        for (const auto &instance : gpu.Instances.RecordBuffer.GetSpan<InstanceRecord>({models.InstanceRange.Offset, models.InstanceCount})) {
            if (instance.MaterialOffset == InvalidOffset) continue;
            if (std::ranges::any_of(gpu.InstanceMaterials.Get({instance.MaterialOffset, assigned.Count}), uses)) return true;
        }
        return false;
    };
    bool finite = false;
    size_t n = 0;
    const auto width = uint32_t(patterns.Columns.size());
    const auto row = patterns.Rows->GetSpan<OpAttributeRef>({input.StoreId * width, width});
    for (uint32_t column = 0; column < width; ++column) {
        const auto &ref = row[column];
        if (ref.Values.ValuesSlot == InvalidSlot || (ref.Element != OpElement::Vertices && ref.Element != OpElement::Corners)) continue;
        const auto id = store.FindAttribute(input.StoreId, patterns.Columns[column].Name);
        if (id == InvalidOffset) continue;
        const auto &a = store.GetAttribute(id);
        // Corner tangents are derived from sampled UVs.
        const bool active = !exact && !(column == TangentColumn && a.Domain == AttributeDomain::Corner) && used(a.NameView());
        const bool grid = active && (a.Type == AttributeType::Int || a.Type == AttributeType::Bool || IsSubdivisionAttribute(a));
        finite |= grid;
        if (n == input.Fields.size()) input.Fields.push_back({InvalidOffset, InvalidOffset});
        auto &field = input.Fields[n++];
        refresh |= update(std::tie(field.Column, field.Source, field.Active, field.Finite), std::tuple{column, id, active, grid});
    }
    refresh |= n != input.Fields.size();
    input.Fields.resize(n);
    return finite;
}

// Share patch tables between channels with the same interpolation and seam topology.
std::vector<SurfaceChannel> ChannelsOf(SurfaceFrame::Draw &draw, const Mesh &cage, const SubdivisionRules &rules) {
    std::vector<SurfaceChannel> channels;
    const auto add = [&](SurfaceChannel channel) {
        const auto index = uint32_t(std::ranges::find(channels, channel) - channels.begin());
        if (index == channels.size()) channels.push_back(std::move(channel));
        return index;
    };
    const auto &record = cage.GetStore().Get(cage.GetStoreId());
    const bool authored = cage.GetStore().HasCustomNormals(record.StoreId) ||
        (draw.FirstPosition != InvalidOffset && (record.MorphShadingAuthored || (record.SkinGroups && record.HasAuthoredNormals)));
    draw.Input->NormalChannel = authored ? add({SurfaceChannel::Rule::LinearCorner}) : InvalidOffset;
    for (auto &field : draw.Input->Fields)
        if (field.Active && !field.Finite) field.Channel = add(SurfaceChannelOf(cage, rules, field.Source));
    return channels;
}

struct SurfaceSource {
    state::Entity Target;
    DeferredSurface Deferred;
    uint32_t Poses{};
    store::Hash128 Topology{};
    std::shared_ptr<const SurfaceStorage> Table;
    std::span<const uint32_t> Extend;
    float Precision{INFINITY};
    bool Deforms{}, OverBudget{}, Classify{}, Changed{}, PrecisionChanged{};
    SlotOffset Demand{};
};
using SurfaceSources = std::map<state::Entity, SurfaceSource>;

// The same order assigns control ranges on refresh and output ranges after each cut.
// Value addresses are in elements of the field's type, relative to the absolute corner handle.
float FieldTolerance(std::string_view name) { return name == ColorName || name == OpacityName ? .5f / 255.f : 1.f / 1024.f; }

std::vector<SurfaceBuffers::Field> FieldJobs(SurfaceFrame &frame, const MeshStore &store, const SurfaceSources *lattice = nullptr, bool reuse = false) {
    std::vector<SurfaceBuffers::Field> jobs;
    uint64_t words = 0;
    auto &out = frame.Output;
    if (lattice) out.FiniteValues.SetUsedSize(0);
    for (auto &[mesh, draw] : frame.Draws) {
        if (!draw.Patches.Count) continue;
        const auto corners = lattice ? draw.Sites : draw.Corners;
        if (draw.Input->NormalChannel != InvalidOffset)
            jobs.push_back({draw.Table->Fields.at(draw.Input->NormalChannel), draw, {frame.NormalInputs.Slot, draw.NormalBase}, draw.NormalControl, 4u, 0u, 1.f / 1024.f, true, nullptr, SlotOffset{}, reuse});
        const auto reserve = [&](uint32_t components) {
            const auto base = (words + components - 1u) / components;
            words = (base + corners.Count) * components;
            if (words >= InvalidOffset) throw std::length_error("Too many sampled subdivision values");
            return uint32_t(base) - corners.Offset;
        };
        // All finite attributes on a draw use the same parameter coordinates.
        std::optional<uint32_t> coordinates;
        for (auto [field, address] : draw.Fields()) {
            if (!field.Active) continue;
            if (field.Finite) {
                if (lattice) {
                    const auto first = out.FiniteValues.Count<uint32_t>();
                    const auto end = first + 4ull + draw.Sites.Count;
                    if (end >= InvalidOffset) throw std::length_error("Too many finite subdivision values");
                    auto data = out.FiniteValues.SetCount<uint32_t>(uint32_t(end)).subspan(first);
                    data[0] = InvalidSlot;
                    data[1] = out.Diagonals.Slot;
                    data[2] = draw.Sites.Offset;
                    draw.Table->GridValues(Mesh{store, draw.Input->StoreId}, draw.Input->FieldLevels, lattice->at(mesh.Mesh).Deferred.Rules, field.Source, out.Grids.GetSpan<SurfaceGrid>(draw.Patches), draw.Sites.Offset, data.subspan(4));
                    address.Sample = {{out.FiniteValues.Slot, first}, OpElement::SurfaceGrid};
                } else if (draw.Tiles.Count) {
                    auto header = out.FiniteValues.GetMutableSpan<uint32_t>({address.Sample.Values.Offset, 4});
                    if (!coordinates) {
                        auto &job = jobs.emplace_back(draw.Table->Position, draw, NamedAttributeRef{}, address.Control, 0u, reserve(4), 0.f);
                        job.Reuse = reuse && header[0] == out.Values.Slot && header[3] == job.FirstValue;
                        coordinates = job.FirstValue;
                    }
                    header[0] = out.Values.Slot;
                    header[3] = *coordinates;
                }
                continue;
            }
            const auto &a = store.GetAttribute(field.Source);
            const auto components = AttributeComponents(a.Type);
            const float tolerance = FieldTolerance(a.NameView());
            auto &job = jobs.emplace_back(draw.Table->Fields.at(field.Channel), draw, store.AttributeRef(field.Source), address.Control, components, 0u, tolerance);
            if (lattice) job.Demand = lattice->at(mesh.Mesh).Demand;
            if (draw.HeightField == field.Column) job.Height = &out.Heights.GetMutableSpan<SurfaceHeight>()[draw.Height];
            if (!corners.Count || (!lattice && !draw.Tiles.Count)) continue;
            job.FirstValue = reserve(components);
            job.Reuse = reuse && address.Sample.Values.ValuesSlot == out.Values.Slot && address.Sample.Values.Offset == job.FirstValue;
            address.Sample = {{out.Values.Slot, job.FirstValue}, OpElement::Corners};
        }
    }
    if (!lattice || out.Sites.UsedSize) out.Values.SetUsedSize(words * sizeof(float));
    return jobs;
}

// Copy only requested values before the transient polygon reader releases its record.
// Use the same corner order as AppendFixed so derivatives, seams and categorical reads use the operator's own samples.
void ReadFields(SurfaceBuffers &geometry, SurfaceFrame::Draw &draw, const Mesh &mesh) {
    if (draw.Addresses.empty()) return;
    const auto &store = mesh.GetStore();
    const auto id = mesh.GetStoreId();
    const auto vertices = mesh.CornerVertices();
    const auto [first, count] = draw.Corners;
    auto &out = geometry.Values;
    for (auto [field, address] : draw.Fields()) {
        address.Sample = {};
        const auto &source = store.GetAttribute(field.Source);
        const auto index = store.FindAttribute(id, source.NameView());
        if (index == InvalidOffset || store.GetAttribute(index).Type != source.Type) continue;
        const bool vertex = store.GetAttribute(index).Domain == AttributeDomain::Vertex;
        WithAttributeScalar(source.Type, [&]<typename T> {
            const auto values = store.AttributeView<T>(index);
            constexpr bool bits = std::same_as<T, bool>;
            using Word = std::conditional_t<bits, uint32_t, T>;
            const auto base = uint32_t((out.UsedSize + sizeof(Word) - 1u) / sizeof(Word));
            auto dst = out.SetCount<Word>(base + (bits ? (count + 31u) / 32u : count)).subspan(base);
            if constexpr (bits) std::ranges::fill(dst, 0u);
            uint32_t i = 0;
            ForEachSurfaceCorner(mesh, [&](uint32_t h) {
                const auto value = values.GetOr(vertex ? vertices[h] : h);
                if constexpr (bits) dst[i / 32u] |= uint32_t(value) << (i % 32u);
                else dst[i] = value;
                ++i;
            });
            // AttributeIndex adds the absolute corner handle in unsigned arithmetic.
            address.Sample = {{out.Slot, (bits ? 32u * base : base) - first}, OpElement::Corners};
        });
    }
}

// Ranges and bindings are already known. Keep the workspace and validation word
// through the viewport fence while the CPU encodes the consumers.
void SubmitSurface(state::Registry &r, SurfaceFrame &frame, std::shared_ptr<mtl::ComputeChain> work) {
    auto &pending = r.Resources.get<ViewportRenderResources>().SurfaceWork;
    work->Commit();
    frame.Pending = work;
    pending.push_back(std::move(work));
}

void ReadFixed(state::Registry &r, SurfaceFrame &frame, bool refresh, auto &&finish, bool endpoint = false) {
    if (!refresh) return;
    const auto &pipelines = GetMeshPipelines(r);
    auto &store = r.Resources.get<MeshStore>();
    auto &out = frame.Output;
    out.Reserve({}, false);
    out.Values.SetUsedSize(0);
    frame.Indicators.SetUsedSize(0);
    std::vector<SurfacePartition *> ranges;
    SurfaceLoose loose;
    const auto append = [&](SurfaceFrame::Draw &draw, uint32_t id) {
        draw.Meshlets = {};
        if (id == InvalidOffset || !store.Get(id).FaceData.Count) return;
        const Mesh polygons{store, id};
        out.AppendFixed(draw, polygons, draw.Input->StoreId, frame.Trace);
        draw.GeometryVersion = frame.Version + 1;
        draw.Layout = ++frame.LayoutVersion;
        draw.FixedDomain = graph::CacheDomainHash(store, id, Element::Face);
        draw.Loose = {};
        ReadFields(out, draw, polygons);
        finish(draw, polygons);
        if (draw.Input->Mixed) {
            draw.Loose.Offset = uint32_t(loose.Positions.size());
            draw.Meshlets.Count += loose.Append(polygons, 0, out.Meshlets.Count<MeshletRecord>(), nullptr, draw.Input->StoreId);
            out.Meshlets.SetUsedSize(uint64_t(draw.Meshlets.Offset + draw.Meshlets.Count) * sizeof(MeshletRecord));
            draw.Loose.Count = uint32_t(loose.Positions.size()) - draw.Loose.Offset;
        }
        ranges.push_back(&draw);
    };
    // Shutter and RenderVar evaluations update the sampled frame while the playhead stays put.
    const auto time = r.get<const PlaybackFrame>(state::Document).Value;
    std::vector<state::Entity> owners;
    for (auto &[key, draw] : frame.Draws) {
        if (draw.FirstPosition != InvalidOffset) continue;
        if (!draw.Input->Displaced && r.get<const EvaluatedMesh>(key.Mesh).Deferred.Shared()) append(draw, RecordOf(r, key.Mesh).StoreId);
        else owners.push_back(key.Mesh);
    }
    if (!owners.empty()) FrameReader{r, owners}.Read(time, [&](std::span<const uint32_t> ids) {
        for (const auto &[owner, id] : std::views::zip(owners, ids)) append(frame.Draws.at(owner), id);
    });
    // Refine a private copy of each deformed cage for an exact inspection.
    for (auto &[key, draw] : frame.Draws) {
        if (draw.FirstPosition == InvalidOffset) continue;
        const std::array meshes{key.Mesh};
        FrameReader{r, meshes, meshes}.Read(time, [&](std::span<const uint32_t> ids) {
            const auto id = ids.front();
            if (id == InvalidOffset || id == draw.Input->StoreId) throw std::logic_error("Missing transient pose cage");
            const auto pose = r.Resources.get<const GpuBuffers>().PosedPositions.Buffer.GetSpan<vec3>().subspan(draw.FirstPosition);
            const Mesh cage{store, id};
            const auto base = store.GetElementBases(id).Vertices;
            auto vertices = store.Arenas().Vertices.Buffer.GetMutableSpan<Vertex>({base, uint32_t(cage.VertexValues().size())});
            for (auto v : cage.vertices()) vertices[*v].Position = pose[*v];
            (void)store.AddAttribute(id, AttributeDomain::Face, AttributeType::Int, CageFaceName, {InvalidOffset});
            const auto &deferred = r.get<const EvaluatedMesh>(key.Mesh).Deferred;
            const auto plan = PlanSubdivision(store, id, deferred.Levels, deferred.Rules, true);
            const auto run = [&](const auto &task) { ExecuteGeometryTopology(r, std::span{&task, 1u}); };
            for (const auto &task : plan.Levels) run(task);
            if (plan.HoleAttribute != InvalidOffset) run(HoleTask(store, id, plan.HoleAttribute));
            append(draw, id);
        });
    }
    for (auto &[key, draw] : frame.Draws)
        if (draw.Loose.Count) draw.Loose.Offset += out.Positions.Count<vec3>();
    out.WriteLoose(loose);
    if (endpoint) return;
    auto work = std::make_shared<mtl::ComputeChain>(store.BufferContext());
    out.Refit(*work, pipelines, ranges);
    SubmitSurface(r, frame, std::move(work));
    ++frame.Version;
    for (auto &[key, draw] : frame.Draws)
        if (!key.Pose) draw.Input->Normal = store.GetDerived(draw.Input->StoreId).NormalRevision;
}

// Stabilize the layout of moving surfaces by sharing the maximum requested
// depth among their rings of equal valence. Stationary cages stay fully local.
void AdjustSteps(const SurfaceStorage &base, const SurfaceSource &source, const SurfaceFrame::MeshInput &input, std::span<uint32_t> steps) {
    const uint32_t minimum = input.NeedsGrid() ? input.FieldLevels : 0u;
    if (source.Deforms) {
        std::vector<uint32_t> max(std::ranges::max(base.Fans, {}, &SurfaceFan::Count).Count + 1);
        for (auto [step, fan] : std::views::zip(steps, base.Fans)) max[fan.Count] = std::max(step, max[fan.Count]);
        for (auto [step, fan] : std::views::zip(steps, base.Fans)) step = max[fan.Count];
    }
    for (auto [i, fan] : std::views::enumerate(base.Fans)) {
        auto &n = steps[i];
        if (minimum > fan.Depth) n = std::max(n, minimum - fan.Depth);
        if (source.Extend.size() == steps.size()) n = std::max(n, source.Extend[i]);
        n = std::min(n, SurfaceDomain::Isolation - fan.Depth);
    }
}

NamedAttributeRef CagePositions(const SurfaceFrame::Draw &draw, const MeshStore &store, const GpuBuffers &gpu) {
    if (draw.FirstPosition != InvalidOffset) return {gpu.PosedPositions.Buffer.Slot, draw.FirstPosition};
    return {store.Arenas().Vertices.Buffer.Slot, store.GetElementBases(draw.Input->StoreId).Vertices};
}

// Only the cage owns stencils. A view chooses how many steps to evaluate at
// each isolated vertex. Identical requests can share the same live partition.
// Compile each cage once. A resident layout can validate its depth in the
// control pass, provided that pass will evaluate all contributing poses.
void PrepareTable(SurfaceFrame &frame, state::Entity mesh, SurfaceSource &source, const MeshStore &store, GpuBuffers &gpu, const std::shared_ptr<SurfaceArena> &arena, std::span<const SurfaceChannel> channels, SurfaceMeasurements &batch, bool fresh) {
    const auto &draw = frame.Draws.at(mesh);
    const auto &input = *draw.Input;
    const auto limit = frame.Capacity / 2;
    auto base = arena->Get(input.Cage, limit, [&] {
        return std::make_shared<SurfaceStorage>(arena, CompileSurface({store, input.StoreId}, source.Deferred.Rules, channels, limit, arena->Remaining()));
    });
    if (!base->Patches.Count) return;
    source.Topology = input.Cage;
    source.Table = base;
    if (base->Fans.empty()) return;
    const auto &resident = draw.Table;
    if (!fresh && source.Extend.empty() && resident && input.Topology != store::Hash128{} && resident->Patches.Count <= limit) {
        const bool reuse = !source.Changed && !source.PrecisionChanged;
        if (reuse && resident == base) return;
        if (resident->Base == base && (reuse || (source.Changed && draw.Pose.Mesh == state::Null))) {
            source.Table = resident;
            source.Topology = input.Topology;
            if (reuse) return;
        }
    }
    const uint64_t first = batch.Count;
    if (first + base->Fans.size() >= InvalidOffset || std::bit_ceil((first + base->Fans.size()) * sizeof(uint32_t)) > arena->Remaining() / frame.Views) throw std::length_error("Subdivision fan storage limit exceeded");
    source.Demand = {batch.Demand.Slot, batch.Count};
    batch.Count += uint32_t(base->Fans.size());
    if (source.Table->Base) return;
    for (const auto &[key, d] : frame.Poses(mesh)) {
        if (key.Pose && d.FirstPosition == InvalidOffset) continue;
        batch.Sources.push_back({*base, base->Position, source.Demand.Offset, CagePositions(d, store, gpu), 3, source.Precision});
    }
    for (const auto &field : input.Fields) {
        if (!field.Active || field.Finite) continue;
        const auto &basis = base->Fields.at(field.Channel);
        if (basis.LinearRoots != InvalidOffset) continue;
        const auto &a = store.GetAttribute(field.Source);
        batch.Sources.push_back({*base, basis, source.Demand.Offset, store.AttributeRef(field.Source), AttributeComponents(a.Type), FieldTolerance(a.NameView())});
    }
}

// Intern the measured suffix after all independent cages have finished.
void ResolveTable(SurfaceSource &source, const SurfaceFrame::MeshInput &input, mtl::Buffer &demand, uint32_t limit) {
    const auto &base = source.Table;
    auto steps = demand.GetMutableSpan<uint32_t>({source.Demand.Offset, uint32_t(base->Fans.size())});
    source.Demand = {};
    if (steps.front() == InvalidOffset) throw std::length_error("Subdivision fan workspace limit exceeded");
    AdjustSteps(*base, source, input, steps);
    if (std::ranges::all_of(steps, [](uint32_t n) { return !n; })) return;
    const auto extra = store::HashBytes(std::as_bytes(std::span{steps}));
    const store::Hash128 key{input.Cage.A ^ extra.A, input.Cage.B ^ extra.B};
    source.Table = base->Arena->Get(key, limit, [&] { return std::make_shared<SurfaceStorage>(base, steps, limit); });
    source.Topology = key;
}

// Equal poses share position controls. A shared cut also needs compatible
// material routes, screen scale and fields, and independent shutter samples
// must keep their identities.
bool ShareDraws(SurfaceFrame &frame, const SurfaceSources &active, const MeshStore &store, const GpuBuffers &gpu, bool share_cuts) {
    bool rebuild = false;
    struct Band {
        SurfaceFrame::Key Owner;
        int Min, Max;
    };
    struct Group {
        SurfaceFrame::Key Pose;
        std::vector<Band> Bands;
    };
    std::map<std::array<uint64_t, 4>, Group> groups;
    for (auto &[key, draw] : frame.Draws) {
        SurfaceFrame::Key owner{state::Null}, pose{state::Null};
        draw.ReuseGeometry = false;
        const auto &source = active.at(key.Mesh);
        const auto &input = *draw.Input;
        if (frame.Draws.size() == 1 || !source.Table) draw.Positions = {};
        else {
            // The pose prepass writes only live vertices. Padding in the
            // last block can still contain an unrelated earlier pose.
            auto h = draw.Positions;
            if (source.Changed || h == store::Hash128{}) {
                const auto count = store.Arenas().Vertices.LiveBound(store.Get(input.StoreId).Vertices);
                h = store::HashBytes(draw.FirstPosition == InvalidOffset ? BytesOf(Mesh{store, input.StoreId}.VertexValues().first(count)) :
                    BytesOf(gpu.PosedPositions.Buffer.GetSpan<vec3>({draw.FirstPosition, count})));
            }
            const auto t = input.Topology;
            // A borrowed cage has no previous control buffer to compare on the GPU.
            // The pose key already covers every position used by this draw.
            const bool plain = !input.Mixed && !input.Displaced && input.NormalChannel == InvalidOffset;
            draw.ReuseGeometry = !update(draw.Positions, h) && plain;
            auto [it, first] = groups.try_emplace(std::array{t.A, t.B, h.A, h.B}, key);
            if (!first) pose = it->second.Pose;
            if (share_cuts && plain && draw.FirstPosition == InvalidOffset &&
                !input.SamplesFields()) {
                auto &bands = it->second.Bands;
                const auto band = std::ranges::find_if(bands, [&](const Band &b) {
                    return input.Materials == frame.Draws.at(b.Owner).Input->Materials && std::max(b.Max, draw.Scale) - std::min(b.Min, draw.Scale) <= MaxScaleGap;
                });
                if (band == bands.end()) bands.push_back({key, draw.Scale, draw.Scale});
                else {
                    owner = band->Owner;
                    band->Min = std::min(band->Min, draw.Scale);
                    band->Max = std::max(band->Max, draw.Scale);
                }
            }
        }
        rebuild |= update(draw.Owner, owner);
        rebuild |= update(draw.Pose, pose);
    }
    return rebuild;
}

bool UpdateClips(SurfaceFrame &frame, const MeshStore &store, std::span<const Affine> worlds, uint64_t placements, uint32_t lenses, auto camera) {
    auto &clips = frame.Output.Clips;
    const auto count = placements * (1ull + lenses);
    if (count > UINT32_MAX) throw std::length_error("Too many adaptive surface views");
    bool project = clips.Count<mat4>() != count;
    clips.SetUsedSize(count * sizeof(mat4));
    uint32_t first_clip = 0;
    for (auto &[key, draw] : frame.Draws) {
        draw.ClipCount = 0;
        frame.Geometry(draw).ClipCount += uint32_t(draw.Slots.size()) * (lenses + 1);
    }
    auto matrices = clips.GetMutableSpan<mat4>();
    for (auto &[key, draw] : frame.Draws) {
        auto &owner = frame.Geometry(draw);
        // ShareDraws picks the first placement as owner, before any of its copies.
        if (&owner == &draw) {
            draw.Project = project || draw.Clips.Offset != first_clip;
            draw.Clips.Offset = first_clip;
            first_clip += std::exchange(draw.ClipCount, draw.Clips.Count);
            draw.Clips.Count = 0;
        }
        auto &range = owner.Clips;
        for (auto slot : draw.Slots) {
            const auto model = ToMatrix(worlds[slot]);
            for (uint32_t eye = 0; eye <= lenses; ++eye) {
                const auto transform = camera(eye).ViewProj * model;
                // Cull whole rigid copies once, before projecting their individual
                // patches. Keep a representative even for fully offscreen groups.
                if (range.Count && !draw.Input->Displaced && draw.FirstPosition == InvalidOffset &&
                    OutsideView(transform, store.GetSelectionRoot(draw.Input->StoreId, Element::Vertex).Bounds)) continue;
                auto &clip = matrices[range.Offset + range.Count++];
                if (!owner.Project) owner.Project = range.Count > owner.ClipCount || clip != transform;
                clip = transform;
            }
        }
    }
    for (auto &[key, draw] : frame.Draws) {
        if (draw.Owner.Mesh != state::Null) continue;
        draw.Project |= draw.ClipCount != draw.Clips.Count;
        project |= draw.Project;
    }
    return project;
}

uint64_t EvaluationBytes(const SurfaceFrame::Draw &draw, const SurfaceStorage &table, bool posed, bool capture, bool grids) {
    const uint64_t patches = table.Patches.Count;
    const auto &input = *draw.Input;
    uint64_t bytes = patches * (sizeof(SurfacePlacement) + sizeof(uint32_t) + (grids ? sizeof(SurfaceGrid) : 0)) +
        uint64_t(table.Intervals.Count) * sizeof(SurfaceEdge) + sizeof(SurfaceCutJob) + 4 * sizeof(uint32_t) +
        ((patches + SurfaceBlockSize - 1) / SurfaceBlockSize) * sizeof(SurfaceBlock);
    if (!posed && (capture || !table.Position.Direct())) bytes += uint64_t(table.Position.Count) * (sizeof(vec3) + 1);
    if (!posed || input.Displaced) bytes += (patches + table.Rings.Count) * sizeof(SurfaceEnvelope);
    uint64_t values = 0;
    for (const auto &basis : table.Fields)
        if (!basis.Direct() || draw.Height != InvalidOffset) bytes += uint64_t(basis.Count) * (sizeof(vec4) + 1);
    if (!table.Fields.empty()) bytes += patches * sizeof(uvec2);
    if (input.NeedsGrid()) {
        for (const auto &field : input.Fields)
            if (field.Active) values += field.Finite ? sizeof(uint32_t) : sizeof(vec4);
        uint64_t sites = 0;
        for (const auto &root : table.Roots)
            sites += 4ull << (2 * (input.FieldLevels - root.Subface));
        bytes += sites * (2 * sizeof(uint32_t) + sizeof(vec3) + 2 * sizeof(uint32_t) + 2 * sizeof(vec3) + values) + sites / 4;
    }
    return bytes;
}

void CompileDraws(SurfaceFrame &frame, const SurfaceSources &active, const MeshStore &store, bool capture) {
    frame.CutValid = false;
    frame.Output.Values.SetUsedSize(0);
    frame.Indicators.SetUsedSize(0);
    auto &out = frame.Output;
    out.Begin();
    std::set<SurfaceFrame::HeightMap> images;
    const bool grids = std::ranges::any_of(frame.Draws, [](auto &entry) { return entry.second.Input->NeedsGrid(); });
    uint64_t bytes = out.Clips.UsedSize + out.Heights.UsedSize;
    for (auto &[key, draw] : frame.Draws) {
        draw.Reset();
        const auto &input = *draw.Input;
        draw.ReducedFace = InvalidOffset;
        draw.Bias = 0;
        draw.Reduction = active.at(key.Mesh).OverBudget ? "the minimum subdivision layout exceeds the available capacity" : nullptr;
        draw.Loose = {};
        const auto &table = active.at(key.Mesh).Table;
        // A shared draw still uses its table to validate the next frame's depth.
        if (draw.Owner.Mesh != state::Null) draw.Table = table;
        if (!table || draw.Owner.Mesh != state::Null) continue;
        const auto *pose = draw.Pose.Mesh == state::Null ? nullptr : &frame.Draws.at(draw.Pose);
        auto required = EvaluationBytes(draw, *table, pose != nullptr, capture, grids);
        if (input.NormalChannel != InvalidOffset) required += uint64_t(table->Fields[input.NormalChannel].Inputs.Count) * sizeof(vec4);
        const auto *height = draw.Height == InvalidOffset ? nullptr : &out.Heights.GetSpan<SurfaceHeight>()[draw.Height];
        const bool image = height && height->Images != InvalidSlot;
        if (image && !images.contains(draw.Image))
            SurfaceBuffers::EachHeightLevel(height->Size, [&](uvec2, uint64_t count) { required += count * sizeof(HeightTile); });
        if ((pose && !pose->Patches.Count) || bytes + required > table->Arena->Remaining() / frame.Views) {
            draw.Reduction = "the subdivision inputs exceed the available memory";
            continue;
        }
        bytes += required;
        if (image) images.insert(draw.Image);
        out.Append(draw, table, pose, !input.Displaced && pose && !pose->Input->Displaced, !capture);
        draw.VertexSites.clear();
        if (input.NeedsGrid()) {
            if (draw.DirectHeight && input.Finite) draw.Reserved.assign(draw.Patches.Count, 1u);
            const auto owners = draw.DirectHeight ? table->OffsetOwners(input.Forced) : std::vector<uint32_t>{};
            const Mesh mesh{store, input.StoreId};
            if (input.Displaced && input.Mixed) draw.VertexSites.assign(mesh.VertexValues().size(), InvalidOffset);
            out.AppendLattice(draw, input.FieldLevels, owners, draw.Reserved, mesh.CornerVertices(), draw.VertexSites);
            if (!input.Displaced)
                for (auto &grid : out.Grids.GetMutableSpan<SurfaceGrid>(draw.Patches)) grid.Source = InvalidOffset;
        }
    }
}

// The hierarchy depends only on the resident image channel and border extension.
// Reuse it across placements, poses, filter changes and edits to the scalar expression.
// A computed image can change pixels in place, so refresh those on every evaluation.
std::vector<SurfaceDisplace> PrepareOffsets(const state::Registry &r, SurfaceFrame &frame, mtl::ComputeChain &chain, const MeshPipelines &pipelines) {
    auto &out = frame.Output;
    const auto revision = ShadingRegistry(r).Resources.get<const TextureStore>().UploadRevision;
    if (std::exchange(frame.UploadRevision, revision) != revision) frame.ImageTiles.clear();
    decltype(frame.ImageTiles) tiles;
    out.HeightTiles.SetUsedSize(0);
    const auto grids = out.Grids.GetMutableSpan<SurfaceGrid>();
    for (auto &[key, draw] : frame.Draws) {
        if (!draw.Input->Displaced || !draw.Patches.Count) continue;
        grids[draw.Patches.Offset].Function = draw.Height;
        if (draw.Height == InvalidOffset) continue;
        auto &height = out.Heights.GetMutableSpan<SurfaceHeight>()[draw.Height];
        if (height.Images == InvalidSlot) continue;
        const auto [it, added] = tiles.try_emplace(draw.Image, out.HeightTiles.Count<HeightTile>());
        height.Tiles = out.HeightTiles.Slot;
        height.FirstTile = it->second;
        if (added) {
            const auto old = frame.ImageTiles.find(draw.Image);
            const bool reuse = draw.Image.Static && old != frame.ImageTiles.end() && old->second == height.FirstTile;
            chain.Lane([&] { out.BuildHeightTiles(chain, pipelines, draw.Height, height.Size, reuse); });
        }
    }
    frame.ImageTiles = std::move(tiles);
    chain.RecordLanes();
    std::vector<SurfaceDisplace> jobs;
    for (const auto &[key, draw] : frame.Draws) {
        if (!draw.Input->Displaced || !draw.Patches.Count) continue;
        const bool direct = out.CheckOffsets(chain, pipelines, draw);
        SurfaceDisplace job{out.Links.Slot, out.Offsets.Slot, draw.Sites.Offset, draw.Slots.front(), 1u};
        job.Grids = out.Grids.Slot;
        if (direct) {
            job.FirstPatch = draw.Patches.Offset;
            job.Material = draw.HeightMaterial;
            if (draw.Height == InvalidOffset) jobs.push_back(job);
        }
        if (draw.Sites.Count) {
            job.Count = draw.Sites.Count;
            job.Sites = out.Sites.Slot;
            jobs.push_back(job);
        }
    }
    return jobs;
}

auto AppendLoose(const MeshStore &store, const GpuBuffers &gpu, SurfaceFrame &frame, SurfaceFrame::Draw &draw, SurfaceLoose &loose) {
    const auto pose = draw.FirstPosition == InvalidOffset ? std::span<const vec3>{} : gpu.PosedPositions.Buffer.GetSpan<vec3>().subspan(draw.FirstPosition);
    draw.Loose.Offset = uint32_t(loose.Positions.size());
    const auto &input = *draw.Input;
    const auto extra = loose.Append(Mesh{store, input.StoreId}, input.Levels, draw.Meshlets.Offset + draw.Meshlets.Count, draw.Table.get(), input.StoreId, pose, draw.VertexSites, frame.Output.Offsets.GetSpan<vec3>());
    draw.Loose.Count = uint32_t(loose.Positions.size()) - draw.Loose.Offset;
    return extra;
}

const SurfaceShutter::Demand *CommonCut(const SurfaceShutter *shutter, state::Entity mesh, const SurfaceFrame::Draw &draw) {
    if (!shutter) return nullptr;
    const auto it = shutter->Meshes.find(mesh);
    if (it == shutter->Meshes.end() || it->second.Topology != draw.Input->Topology || it->second.Depths.size() != draw.Patches.Count) return nullptr;
    return &it->second;
}

void SelectTiles(bool reuse, const MeshStore &store, const GpuBuffers &gpu, SurfaceFrame &frame, const SurfaceShutter *common, mtl::ComputeChain &chain, const MeshPipelines &pipelines, uint64_t inputs) {
    auto &out = frame.Output;
    SurfaceSize total{};
    std::vector<SurfacePartition *> owners;
    std::vector<Range> changes;
    bool rebuild_tree = false;
    SurfaceLoose loose;
    // Count balanced geometry first. Small draws release their unused share to larger
    // ones. Poses that merge during a shutter still budget for the split layout.
    const auto capacity = frame.Capacity;
    inputs += out.InputBytes() + frame.NormalInputs.Contents().size();
    const auto room = gpu.SurfaceTables.lock();
    const auto share = (room ? room->Remaining() : frame.Allowance) / frame.Views;
    const auto available = share - std::min(share, inputs);
    const auto bytes = [&](const SurfaceFrame::Draw &draw, SurfaceSize size) {
        const auto &input = *draw.Input;
        auto n = out.OutputBytes(size, frame.Trace) + (input.Finite ? sizeof(vec4) * (1ull + size.Corners) : 0) + uint64_t(TreeNodeCount(size.Meshlets)) * sizeof(LodNode);
        if (input.Mixed) {
            // At worst every wire has distinct endpoints and every element has a different material.
            const auto &table = *draw.Table;
            const uint64_t segments = table.Wires.size() << input.Levels;
            const auto elements = segments + table.Isolated.size();
            n += (elements + table.Wires.size()) * (sizeof(vec3) + sizeof(SurfaceLooseShading));
            n += (2 * elements + segments) * sizeof(uint32_t) + elements * sizeof(MeshletRecord);
            n += TreeNodeCount(uint32_t(elements)) * sizeof(LodNode);
        }
        for (const auto &field : input.Fields)
            if (field.Active && !field.Finite)
                n += (1ull + size.Corners) * AttributeComponents(store.GetAttribute(field.Source).Type) * sizeof(float);
        return n;
    };
    struct Demand {
        SurfaceFrame::Draw &Draw;
        SurfaceSize Size;
        uint32_t Copies;
        uint64_t Triangles{}, Bytes{};
        uint32_t Cap{};
    };
    std::vector<Demand> demands;
    uint64_t live = 0, required = 0, triangles = 0;
    bool failed = false;
    for (auto &[key, draw] : frame.Draws) {
        if (!draw.Patches.Count) continue;
        const auto size = draw.Cut.Size;
        const auto *d = CommonCut(common, key.Mesh, draw);
        const auto copies = d && key.Pose < d->Poses && !frame.Draws.contains({key.Mesh, key.Pose + 1}) ? d->Poses - key.Pose : 1u;
        demands.emplace_back(draw, size, copies, capacity / copies, available / copies);
        required += copies * bytes(draw, size);
        triangles += uint64_t(copies) * size.Triangles;
        failed |= !size.Tiles;
    }
    // Only an overloaded frame pays for a second count. Measure the real
    // coarsest balanced cuts including transition edges, then share the surplus.
    const bool pressure = failed || required > available || triangles > capacity;
    std::vector<SurfaceCutJob> jobs;
    const auto recount = [&] {
        out.Schedule(chain, pipelines, jobs);
        chain.Submit();
        chain.ReleaseScratch();
        jobs.clear();
    };
    if (pressure && demands.size() > 1) {
        std::vector<Demand *> order;
        for (auto &d : demands) {
            jobs.push_back(out.Job(d.Draw, {}, MaxSurfaceDepth));
            order.push_back(&d);
        }
        recount();
        for (auto &d : demands) {
            const auto min = out.Measure(d.Draw, capacity).Size;
            d.Triangles = min.Tiles ? min.Triangles : UINT64_MAX;
            d.Bytes = min.Tiles ? bytes(d.Draw, min) : UINT64_MAX;
        }
        std::ranges::stable_sort(order, {}, &Demand::Bytes);
        uint64_t room = available, left = capacity;
        std::vector<uint64_t> extra, memory;
        for (auto *d : order) {
            const auto copies = d->Copies;
            if (d->Triangles > left / copies || d->Bytes > room / copies) {
                d->Triangles = d->Bytes = 0;
                continue;
            }
            left -= d->Triangles * copies;
            room -= d->Bytes * copies;
            const auto need = d->Size.Tiles ? bytes(d->Draw, d->Size) : available;
            memory.insert(memory.end(), copies, need - std::min(need, d->Bytes));
            const auto count = d->Size.Tiles ? d->Size.Triangles : capacity;
            extra.insert(extra.end(), copies, count - std::min<uint64_t>(count, d->Triangles));
        }
        const auto more = SurfaceShare(extra, left), space = SurfaceShare(memory, room);
        for (auto &d : demands)
            if (d.Triangles) {
                d.Triangles += more;
                d.Bytes += space;
            }
        // Restore the requested counts for the admitted draws. A subsequent
        // cap can then leave cheap patches and their neighbors untouched.
        for (auto &d : demands)
            if (d.Triangles) jobs.push_back(out.Job(d.Draw));
        recount();
        for (auto &d : demands) d.Size = d.Triangles ? out.Measure(d.Draw, capacity).Size : SurfaceSize{};
        reuse = false;
    }
    const bool spacing = !pressure && required <= available / 2;
    const auto fits = [&](const Demand &d) { return d.Size.Tiles && d.Size.Triangles <= d.Triangles && bytes(d.Draw, d.Size) <= d.Bytes; };
    std::vector<Demand *> pending;
    for (auto &d : demands) {
        auto &draw = d.Draw;
        draw.Reduction = nullptr;
        draw.ReducedFace = InvalidOffset;
        draw.Bias = 0;
        if (const auto p = draw.Cut.Reduced; p != InvalidOffset) {
            draw.ReducedFace = draw.Table->Patches[p].Face;
            if (draw.Table->Charts[p].EndCap) draw.Reduction = "an irregular patch or field exceeds the sampling tolerance";
            else draw.Reduction = out.Requests.GetSpan<uint32_t>(draw.Patches)[p] == InvalidOffset ?
                "the projected error is not finite" : "the required depth exceeds 10";
        }
        if (fits(d)) continue;
        const auto requests = out.Requests.GetSpan<uint32_t>(draw.Patches);
        const auto first = std::ranges::max_element(requests, {}, SurfaceDepth);
        d.Cap = SurfaceDepth(*first);
        draw.Reduction = d.Size.Tiles && d.Size.Triangles <= d.Triangles ? "the balanced cut exceeds the surface memory allowance" : "the balanced cut exceeds the triangle or patch limit";
        draw.ReducedFace = draw.Table->Patches[first - requests.begin()].Face;
        d.Size = {};
        if (d.Cap && 2ull * draw.Patches.Count <= d.Triangles && d.Bytes) pending.push_back(&d);
    }
    // Test the next legal cap for every remaining draw in the same round.
    while (!pending.empty()) {
        for (auto *d : pending) jobs.push_back(out.Job(d->Draw, {}, MaxSurfaceDepth - --d->Cap));
        recount();
        std::erase_if(pending, [&](auto *d) {
            ++d->Draw.Bias;
            d->Size = out.Measure(d->Draw, uint32_t(d->Triangles)).Size;
            if (fits(*d)) return true;
            d->Size = {};
            return !d->Cap;
        });
    }
    for (auto &d : demands) {
        auto &draw = d.Draw;
        const auto &size = d.Size;
        const auto previous = draw.Meshlets.Count;
        const bool retain = reuse && draw.Tiles.Count && size.Tiles && !draw.Bias;
        // An unrelated draw can relocate the packed arrays without changing this
        // draw's triangles. Keep its BLAS through moves and refit only changed poses.
        const bool topology = !retain || (draw.Cut.Dirty & SurfaceChange::Topology);
        if (topology) draw.Layout = ++frame.LayoutVersion;
        if (topology || (draw.Cut.Dirty & SurfaceChange::Geometry)) draw.GeometryVersion = frame.Version + 1;
        live += size.Triangles;
        out.Pack(draw, total, size, retain ? &changes : nullptr, frame.Dense, spacing);
        if (reuse && !retain) AppendRange(changes, draw.Meshlets);
        draw.Loose = {};
        if (!size.Tiles) {
            rebuild_tree |= previous != 0;
            draw.Reduction = "even the coarsest balanced surface exceeds the available capacity";
            continue;
        }
        if (draw.Input->Mixed) {
            const auto extra = AppendLoose(store, gpu, frame, draw, loose);
            if (reuse) AppendRange(changes, {total.Meshlets, extra});
            draw.Meshlets.Count += extra;
            total.Meshlets += extra;
        }
        rebuild_tree |= previous != draw.Meshlets.Count;
        owners.push_back(&draw);
    }
    profile::RecordCounter("SurfaceMeshlets", total.Meshlets);
    profile::RecordCounter("SurfaceTriangles", live);
    profile::RecordCounter("SurfaceInputBytes", inputs);
    profile::RecordCounter("SurfaceTriangleSlots", total.Triangles);
    out.Reserve(total, frame.Trace);
    out.WriteLoose(loose);
    if (!loose.Positions.empty())
        for (auto &[key, draw] : frame.Draws)
            if (draw.Loose.Count) draw.Loose.Offset += total.Vertices;
    out.Resample(chain, pipelines, owners, true);
    out.Refit(chain, pipelines, owners, changes, rebuild_tree);
}

} // namespace

static void MergeSteps(const SurfaceFrame &frame, const SurfaceFrame::Draw &draw, std::vector<uint32_t> &steps) {
    const auto &table = *draw.Table;
    const auto placements = frame.Output.Placements.GetSpan<SurfacePlacement>(draw.Patches);
    steps.resize(table.Fans.size());
    for (auto [i, fan] : std::views::enumerate(table.Fans)) {
        auto n = table.Runs.empty() ? 0u : table.Runs[i].Steps;
        for (auto q : table.Sectors.subspan(fan.First, fan.Count))
            if (q.Patch != InvalidOffset && (placements[q.Patch].Dirty & SurfaceChange::Refine)) n = SurfaceDomain::Isolation - fan.Depth;
        steps[i] = std::max(steps[i], n);
    }
}

void SurfaceShutter::Collect(const SurfaceFrame &frame) {
    ++Samples;
    const auto grids = frame.Output.Grids.GetSpan<SurfaceGrid>();
    for (const auto &[key, draw] : frame.Draws) {
        if (!draw.Patches.Count) continue;
        auto &d = Meshes[key.Mesh];
        const auto &input = *draw.Input;
        d.Poses = std::max(d.Poses, key.Pose + 1u);
        if (d.Cage == store::Hash128{}) d.Cage = input.Cage;
        if (d.Cage == input.Cage) {
            MergeSteps(frame, draw, d.Required);
            d.Revisit |= (draw.Cut.Dirty & SurfaceChange::Refine) || (d.Topology != store::Hash128{} && d.Topology != input.Topology);
        }
        if (d.Topology == store::Hash128{}) {
            d.Topology = input.Topology;
            d.Depths.resize(draw.Patches.Count);
        }
        // A changing topology keeps its independent sampled cuts. Never infer
        // parameter correspondence from matching patch counts.
        if (d.Topology != input.Topology || d.Depths.size() != draw.Patches.Count) {
            d.Depths.clear();
            continue;
        }
        const auto levels = frame.Output.Requests.GetSpan<uint32_t>(draw.Patches);
        for (auto [depth, level] : std::views::zip(d.Depths, levels)) depth = std::max(depth, level);
        if (draw.Methods && d.Forced.empty()) {
            d.Methods.resize(draw.Patches.Count);
            const auto methods = draw.Methods & SurfaceMethod::Mixed;
            for (uint32_t i = 0; i < draw.Patches.Count; ++i)
                d.Methods[i] |= methods == SurfaceMethod::Mixed ? OffsetMethod(grids, draw.Patches.Offset + i) & SurfaceMethod::Mixed : methods;
        }
    }
}

bool SurfaceShutter::Resolve() {
    bool repeat = false;
    for (auto &[mesh, d] : Meshes) {
        if (d.Revisit) {
            if (d.Steps == d.Required) throw std::logic_error("Unresolved surface shutter");
            d = {.Cage = d.Cage, .Steps = std::move(d.Required)};
            repeat = true;
            continue;
        }
        if (d.Depths.empty() || !std::ranges::contains(d.Methods, SurfaceMethod::Mixed)) continue;
        // Recompute requests only when a singular pose or a material change
        // requires using the finite field throughout the shutter.
        repeat = true;
        d.Forced = std::exchange(d.Methods, {});
        for (auto &method : d.Forced) method = method == SurfaceMethod::Mixed;
        std::ranges::fill(d.Depths, 0u);
    }
    return repeat;
}

bool SurfaceShutter::Apply(state::Entity mesh, const SurfaceFrame::Draw &draw, std::span<uint32_t> depths, bool &valid) const {
    const auto *cut = CommonCut(this, mesh, draw);
    if (!cut) return false;
    auto dst = depths.subspan(draw.Patches.Offset, draw.Patches.Count);
    if (!valid || !std::ranges::equal(cut->Depths, dst)) {
        valid = false;
        std::ranges::copy(cut->Depths, dst.begin());
    }
    return true;
}

using SurfaceExtensions = std::map<state::Entity, std::vector<uint32_t>>;
static void PrepareSurfaces(state::Registry &r, Viewport &viewport, const RenderView &view, SceneViewUBO &scene, SurfaceView request, SurfaceExtensions &extend, bool &retry) {
    const auto [endpoint, moving, lenses, collect, common] = request;
    const bool restart = std::exchange(retry, false);
    const auto camera = [&](uint32_t eye) -> SceneViewUBO & {
        if (!eye) return scene;
        return *reinterpret_cast<SceneViewUBO *>(viewport.SceneViewUBO.Contents().data() + GpuBuffers::SceneViewUboOffset(eye));
    };
    const auto &display = view.Display;
    SurfaceSources active;
    uint64_t placements = 0;
    const auto mode = r.get<const Interaction>(state::Document).Mode;
    const auto features = viewport.Shading.Features;
    const bool lit = !WorkbenchShading(display.ViewportShading);
    const bool trace = lit && (HasFeature(features, PbrFeature::RayTracing) || HasFeature(features, PbrFeature::Shadows) || HasFeature(features, PbrFeature::Interiors));
    const auto &state = r.Resources.get<const FrameState>();
    const bool capture = state.Capturing || state.RenderingStill;
    const bool final = capture || view.Output.Valid;
    const bool fixed = display.ViewportShading == ViewportShadingMode::Wireframe || !(display.LodErrorPixels > 0.f) ||
        display.Selection.VertexNormals || display.Selection.FaceNormals;
    if (collect && fixed) return;
    if (mode == InteractionMode::Object || mode == InteractionMode::Edit) {
        for (const auto [node, settings] : r.view<const graph::SubdivisionSurface>().each()) {
            const auto mesh = settings.AdaptiveOwner(r, node, capture);
            if (mesh == state::Null || (endpoint && !std::ranges::binary_search(moving, mesh))) continue;
            const auto target = SurfaceMesh(r, mesh);
            const auto *live = r.try_get<const EvaluatedMesh>(mesh);
            if (!live || !live->Deferred || (fixed && !live->Deferred.Levels)) continue;
            const auto *models = r.try_get<const ModelsBuffer>(target);
            const auto *record = TryRecordOf(r, target);
            if (!models || !models->InstanceCount || !record || !(record->RenderTopologies & 1u) || !AdaptiveGeometry(GetMesh(r, target))) continue;
            active.try_emplace(mesh, target, live->Deferred);
            placements += models->InstanceCount;
        }
    }
    if (active.empty()) {
        if (endpoint) {
            endpoint->Draws.clear();
            return;
        }
        if (viewport.Surfaces) viewport.Targets.MeshLightInputs.reset();
        viewport.Surfaces.reset();
        return;
    }
    const profile::CpuScope scope{"PrepareSurfaceFrame"};
    auto &store = r.Resources.get<MeshStore>();
    auto &ctx = store.BufferContext();
    // An inspection draw has no patch tables or live cut. Retire the entire
    // previous view together so it cannot retain the other representation.
    if (!endpoint && (!viewport.Surfaces || viewport.Surfaces->Fixed != fixed)) {
        viewport.Targets.MeshLightInputs.reset();
        viewport.Surfaces = std::make_shared<SurfaceFrame>(ctx);
    }
    auto &frame = endpoint ? *endpoint : *viewport.Surfaces;
    frame.Published.clear();
    frame.ExtraMeshlets = frame.ExtraWireMeshlets = frame.ExtraNodes = frame.Depth = 0;
    const auto &pipelines = GetMeshPipelines(r);
    const auto cook = r.Resources.get<const CookCount>().Value;
    auto &gpu = r.Resources.get<GpuBuffers>();
    const auto &instances = gpu.Instances;
    const auto canonical = instances.RecordBuffer.GetSpan<InstanceRecord>();
    if (endpoint) endpoint->EndpointOwners = instances.Owners;
    // Use the same instance groups as the pose prelude, including noncontiguous placements.
    // Keep interaction bounded. Final images can spend up to a sixth of the device
    // working set on tiles, sampled corners, meshlets and triangle indices.
    const uint64_t available = gpu.Ctx.Ctx.Device->recommendedMaxWorkingSetSize() / 6;
    const uint32_t capacity = final ? 1u << 25 : 1u << 22;
    const auto views = std::max<size_t>(1, r.view<const Viewport>().size()) + (endpoint || !moving.empty());
    const bool resized = update(std::tie(frame.Capacity, frame.Allowance, frame.Views), std::tuple{capacity, available, views});
    const bool recooked = update(frame.Cook, cook), invalidate = update(frame.Epoch, r.Epoch);
    if (resized) frame.CutValid = false;
    const bool dense = trace || scene.MeshLightCount || (lit && HasFeature(features, PbrFeature::MeshLights)) || final;
    bool rebuild = update(std::tie(frame.Trace, frame.Dense), std::tuple{trace, dense}) || restart || resized;
    bool refresh = restart || endpoint || resized || invalidate;
    std::vector<state::Entity> inputs;
    bool posed = false;
    const float error = std::min(final ? .25f : .5f, display.LodErrorPixels);
    const auto &patterns = r.Resources.get<const MaterialPatterns>();
    const bool leaving = std::exchange(frame.ShutterSamples, common ? common->Samples : 0u) && !common;
    refresh |= leaving || collect || common;
    refresh |= update(std::tie(frame.FaceNormals, frame.VertexNormals), std::tuple{display.Selection.FaceNormals, display.Selection.VertexNormals});
    float near = std::numeric_limits<float>::max();
    for (uint32_t eye = 0; eye <= lenses; ++eye) {
        const auto &sample = camera(eye);
        near = std::min(near, sample.ScreenPixelScale > 0.f ? sample.CameraNear : 1.f);
    }
    const bool view_changed = update(std::tie(frame.Extent, frame.Error, frame.Near), std::tuple{view.Extent, error, near}) || collect || common || leaving;
    const auto &records = store.Render().MeshRecords.Buffer;
    // Transient polygon reads may grow this buffer after the pose rows have been assigned.
    const auto mesh_count = records.Count<MeshRecord>();
    const auto width = uint32_t(patterns.Columns.size());
    auto next = std::max(mesh_count, width ? patterns.Rows->Count<OpAttributeRef>() / width : 0u);
    const auto worlds = instances.TransformBuffer.GetSpan<Affine>();
    const auto *shutter = collect ? collect : common;

    for (auto &[mesh, source] : active) {
        const auto &models = r.get<const ModelsBuffer>(source.Target);
        const auto &record = *TryRecordOf(r, source.Target);
        if (auto it = extend.find(mesh); it != extend.end()) source.Extend = it->second;
        const auto &derived = store.GetDerived(record.StoreId);
        auto [entry, inserted] = frame.Draws.try_emplace(mesh);
        rebuild |= inserted;
        auto &input = *entry->second.Input;
        const bool moved = update(input.PointRevision, derived.PointRevision);
        const bool shading = update(std::tie(input.Revision, input.Normal), std::tuple{record.MeshletRevision, derived.NormalRevision});
        const bool levels = update(input.Levels, source.Deferred.Levels);
        const bool grid = update(input.FieldLevels, input.Levels ? input.Levels : graph::SubdivisionSurface::AutoLevel(capture));
        const bool displacement = update(input.Displaced, r.all_of<MeshDisplacement>(source.Target));
        const bool store_changed = update(input.StoreId, record.StoreId);
        bool fields_changed = false;
        rebuild |= update(input.Finite, RequestFields(r, input, models, lit, view.Output.Valid, fixed, fields_changed));
        rebuild |= grid || displacement || (input.Displaced && levels);
        source.Classify = update(std::tie(input.SurfaceRevision, input.Mixed), std::tuple{derived.SurfaceRevision, record.RenderTopologies != 1u}) ||
            invalidate || fields_changed || store_changed || (recooked && source.Deferred.Shared()) || (shading && !moved) || (!fixed && input.Cage == store::Hash128{});
        source.Changed = moved || shading || store_changed || grid || levels || displacement;
        const BoundsEntry single{models.InstanceRange.Offset, models.InstanceCount};
        std::span<const BoundsEntry> entries{&single, 1};
        if (r.all_of<PosedLayout>(source.Target)) {
            posed = true;
            inputs.push_back(source.Target);
            entries = gpu.BoundsReduceEntries.Get(r.get<const BoundsRun>(source.Target).Entries);
        } else if (trace && !fixed) inputs.push_back(source.Target);
        const auto add = [&](auto slots, int scale) {
            auto [it, added] = frame.Draws.try_emplace({mesh, source.Poses++}, entry->second.Input);
            rebuild |= added;
            auto &draw = it->second;
            if (!std::ranges::equal(draw.Slots, slots)) {
                draw.Slots.assign_range(slots);
                refresh = true;
            }
            refresh |= update(draw.Scale, scale);
            source.Changed |= update(draw.FirstPosition, canonical[draw.Slots.front()].FirstPosition);
            draw.RecordId = it->first.Pose ? next++ : input.StoreId;
            if (fields_changed || added) draw.Addresses.assign(input.Fields.size(), {});
        };
        for (const auto &entry : entries) {
            if (entry.Instances.Slot != InvalidSlot) {
                add(gpu.PreludeTiles.Get({entry.Instances.Offset, entry.InstanceCount}), 0);
                continue;
            }
            const auto slots = std::views::iota(entry.FirstInstance, entry.FirstInstance + entry.InstanceCount);
            if (endpoint || fixed || common || collect || trace || placements == 1 || r.any_of<PosedLayout, MeshDisplacement>(source.Target)) {
                add(slots, 0);
                continue;
            }
            // Group by approximate screen scale only. The patch shader still checks
            // every matrix in the group, including every lens position.
            std::map<int, std::vector<uint32_t>> bands;
            for (auto slot : slots) {
                const auto clip = scene.ViewProj * ToMatrix(worlds[slot]);
                const vec3 x{clip[0].x, clip[1].x, clip[2].x}, y{clip[0].y, clip[1].y, clip[2].y};
                const float size = std::max(Length(x) * view.Extent.x, Length(y) * view.Extent.y) / std::max(near, clip[3].w);
                const int scale = size > 0.f && std::isfinite(size) ? std::ilogb(size) : 0;
                bands[scale].push_back(slot);
            }
            while (!bands.empty()) {
                auto first = bands.extract(bands.begin());
                while (!bands.empty() && bands.begin()->first <= first.key() + MaxScaleGap) {
                    first.mapped().append_range(bands.begin()->second);
                    bands.erase(bands.begin());
                }
                std::ranges::sort(first.mapped());
                add(std::span{first.mapped()}, first.key());
            }
        }
        refresh |= source.Changed || source.Classify;
    }
    rebuild |= std::erase_if(frame.Draws, [&](const auto &entry) {
        auto it = active.find(entry.first.Mesh);
        if (it == active.end()) return true;
        if (entry.first.Pose < it->second.Poses) return false;
        it->second.Changed = true;
        return true;
    }) != 0;
    PrepareSurfacePoses(r, viewport, scene, inputs);
    if (posed && update(frame.PoseRevision, PositionRevision(*gpu.RayGeometry))) {
        refresh = true;
        for (auto &[mesh, source] : active) source.Changed |= r.all_of<PosedLayout>(source.Target);
    }
    // The cage already has bounds before the first instance reduction.
    const auto bounds = [&](const SurfaceFrame::Draw &draw, uint32_t slot) -> const AABB & {
        const auto &box = instances.GetBounds(slot);
        return box.Min.x > box.Max.x ? store.GetSelectionRoot(draw.Input->StoreId, Element::Vertex).Bounds : box;
    };
    if (!fixed) {
        for (const auto &[key, draw] : frame.Draws) {
            auto &source = active.at(key.Mesh);
            for (const auto slot : draw.Slots) {
                const auto &box = bounds(draw, slot);
                const auto &world = worlds[slot];
                // Estimate depth from the longest scaled axis so an orbit about
                // the center cannot change the layout as the nearest corner turns.
                const auto center = TransformPoint(world, (box.Min + box.Max) * .5f);
                const auto axes = Abs(AxisScale(world));
                const float stretch = std::max({axes.x, axes.y, axes.z});
                const auto extent = (box.Max - box.Min) * axes;
                const float radius = .5f * std::max({extent.x, extent.y, extent.z});
                const float diameter = Length(box.Max - box.Min);
                float scale = trace && diameter > 0 ? 2048.f / diameter : 0.f;
                for (uint32_t eye = 0; eye <= lenses; ++eye) {
                    const auto &sample = camera(eye);
                    const float w = sample.ScreenPixelScale > 0.f ? std::max(near, (sample.ViewProj * vec4{center, 1.f}).w - radius) : 1.f;
                    scale = std::max(scale, stretch / (w * std::abs(sample.ScreenPixelScale) * error));
                }
                // A dyadic estimate keeps the cut stable over small camera
                // changes. SurfaceProject checks the actual displaced hull.
                if (scale > 0.f) source.Precision = std::min(source.Precision, std::exp2(-std::ceil(std::log2(scale))));
            }
        }
        for (auto &[mesh, source] : active) {
            auto &draw = frame.Draws.at(mesh);
            source.PrecisionChanged = update(draw.Input->Precision, source.Precision) && (!draw.Table || !draw.Table->Fans.empty());
            refresh |= source.PrecisionChanged;
        }
    }
    rebuild |= update(frame.Fixed, fixed);
    refresh |= rebuild;
    std::optional<SurfaceMeasurements> batch;
    if (refresh && !fixed) {
        frame.Output.Heights.SetUsedSize(0);
        for (auto mesh : TimeDependentMeshes(r))
            if (active.contains(mesh)) active.at(mesh).Deforms = true;
        auto arena = gpu.SurfaceTables.lock();
        if (!arena) gpu.SurfaceTables = arena = std::make_shared<SurfaceArena>(gpu.Ctx);
        std::erase_if(arena->Tables, [](const auto &entry) { return entry.second.expired(); });
        std::set<const SurfaceStorage *> admitted;
        uint64_t reserved = 0;
        batch.emplace(mtl::Buffer{ctx, 0, mtl::BufferLifetime::Workspace});
        const auto guarded = [&](SurfaceSource &source, SurfaceFrame::Draw &draw, auto fn) {
            try {
                fn();
                return;
            } catch (const std::length_error &) {
                // Retire stale tables once before publishing a capacity failure.
                if (!restart && !endpoint && draw.Table) retry = true;
                source.OverBudget = true;
            } catch (const std::logic_error &) {}
            source.Table.reset();
            source.Demand = {};
            source.Topology = {};
            rebuild = true;
        };
        const auto retire = [&] {
            viewport.Targets.MeshLightInputs.reset();
            viewport.Surfaces.reset();
        };
        const auto demandOf = [&](state::Entity mesh) {
            return shutter && shutter->Meshes.contains(mesh) ? &shutter->Meshes.at(mesh) : nullptr;
        };
        for (auto &[mesh, source] : active) {
            auto &draw = frame.Draws.at(mesh);
            source.Deforms |= r.all_of<PosedLayout>(source.Target);
            auto &input = *draw.Input;
            source.Changed |= update(input.Deforms, source.Deforms) || source.Classify;
            const auto &rules = source.Deferred.Rules;
            const Mesh cage{store, input.StoreId};
            std::vector<SurfaceChannel> channels;
            arena->Allowance = frame.Allowance - std::min(frame.Allowance, reserved + frame.Views * frame.Output.Heights.UsedSize);
            guarded(source, draw, [&] {
                if (source.Classify || input.Displaced || !draw.Table) {
                    const auto &record = store.Get(input.StoreId);
                    const auto primitives = store.FacePrimitives(input.StoreId);
                    const auto &routes = store.Render().PrimitiveRoutes;
                    const auto assigned = store::HashBytes(std::as_bytes(primitives.Values));
                    const auto handles = store::HashBytes(std::as_bytes(routes.Get(record.PrimitiveRoutes)));
                    rebuild |= update(input.Materials, store::Hash128{assigned.A ^ handles.A, assigned.B ^ handles.B});
                    const auto require = [&](uint32_t source) {
                        if (store.PrimitiveRoute(record, source, 0) == InvalidOffset)
                            throw std::invalid_argument("Surface has no triangle material route");
                    };
                    if (primitives.empty()) require(0);
                    else
                        for (auto f : cage.faces()) require(primitives.GetOr(*f));
                    channels = ChannelsOf(draw, cage, rules);
                    if (update(input.Cage, SurfaceTopology(cage, rules, channels))) {
                        for (auto &[_, pose] : frame.Poses(mesh)) pose.Reset();
                        source.Changed = true;
                        rebuild = true;
                    }
                }
                const auto *demand = demandOf(mesh);
                if (source.Extend.empty() && demand && demand->Cage == input.Cage) source.Extend = demand->Steps;
                PrepareTable(frame, mesh, source, store, gpu, arena, channels, *batch, shutter || endpoint || leaving || frame.Extended);
            });
            arena->Allowance = frame.Allowance;
            if (retry) return retire();
            if (!source.Table) continue;
            for (auto &[_, pose] : frame.Poses(mesh)) {
                if (!update(pose.DirectHeight, DirectHeight(r, cage, pose, frame.Output.Heights, channels, rules.FaceVarying))) continue;
                pose.Reserved.clear();
                rebuild = true;
            }
            // A later base must leave space to evaluate at least one cut of
            // each table already admitted. CompileDraws accounts for actual sharing.
            if (admitted.insert(source.Table.get()).second)
                reserved += frame.Views * EvaluationBytes(draw, *source.Table, false, endpoint != nullptr, input.NeedsGrid());
        }
        batch->Measure(pipelines, arena->Remaining() / frame.Views);
        for (auto &[mesh, source] : active) {
            auto &draw = frame.Draws.at(mesh);
            if (source.Demand.Slot != InvalidSlot && !source.Table->Base) {
                guarded(source, draw, [&] { ResolveTable(source, *draw.Input, batch->Demand, frame.Capacity / 2); });
                if (retry) return retire();
            }
            auto &input = *draw.Input;
            const bool topology = update(input.Topology, source.Topology);
            for (auto &[_, pose] : frame.Poses(mesh)) {
                if (!topology && (pose.Patches.Count || pose.Owner.Mesh != state::Null)) continue;
                pose.Reserved.clear();
                rebuild = true;
            }
            const auto *demand = demandOf(mesh);
            const std::vector<uint8_t> empty;
            rebuild |= update(input.Forced, demand && demand->Topology == input.Topology ? demand->Forced : empty);
        }
        rebuild |= ShareDraws(frame, active, store, gpu, !endpoint && !shutter);
    }
    const bool project = (!fixed && !endpoint && UpdateClips(frame, store, worlds, placements, lenses, camera)) || view_changed;
    // A promoted layout depends on a particular projection. Start at the same
    // estimate on a camera change so replay never depends on a previous view.
    if (frame.Extended && project && !refresh) {
        retry = true;
        return;
    }
    if (refresh) frame.Extended = !extend.empty();
    const auto prior_version = frame.Version;
    const auto count = frame.Draws.size() > active.size() ? next : mesh_count;
    const auto instance_count = instances.RecordBuffer.Count<InstanceRecord>();
    const auto rows = width ? std::max(patterns.Rows->Count<OpAttributeRef>() / width, count) : 0u;
    const auto publish = [&](SceneViewUBO &scene, bool lattice, const SurfaceFrame::Draw *single = nullptr) {
        // A transient polygon read invalidates pose work during restoration. Finish it against the
        // canonical scene before replacing the draw records and clearing pose addresses.
        if (!lattice && !single) PrepareSurfacePoses(r, viewport, scene, inputs);
        if (prior_version != frame.Version) viewport.Targets.MeshLightInputs.reset();
        frame.Records.Reset(count);
        frame.Instances.Reset(instance_count);
        frame.Rows.Reset(rows);
        for (const auto &entry : frame.Draws) {
            const auto &[mesh, draw] = entry;
            if (single && single != &draw) continue;
            if (!(lattice ? draw.Sites.Count : frame.Geometry(draw).Meshlets.Count)) continue;
            if (!lattice && !single && !frame.Records.Offset(draw.RecordId)) frame.Published.push_back(&entry);
            auto &record = frame.Records.Override(draw.RecordId, records.GetSpan<MeshRecord>({draw.Input->StoreId, 1})).front();
            if (draw.OverrideInstances()) {
                for (auto slot : draw.Slots) {
                    auto &instance = frame.Instances.Override(slot, instances.RecordBuffer.GetSpan<InstanceRecord>({slot, 1})).front();
                    instance.Mesh = draw.RecordId;
                    instance.FirstPosition = instance.FirstNormal = instance.FirstMorphNormal = instance.FirstBounds = InvalidOffset;
                    instance.ArmatureDeformOffset = instance.MorphWeightsOffset = InvalidOffset;
                }
            }
            if (active.at(mesh.Mesh).Deferred.Shared()) record.Display.Flags |= uint32_t(MeshletInstanceFlag::SharedSurface);
            BindSurface(frame, draw, record, lattice || single);
            if (!width || !draw.OverrideAttributes()) continue;
            const auto set = [&](uint32_t row, uint32_t source) {
                auto dest = frame.Rows.Override(row, patterns.Rows->GetSpan<OpAttributeRef>({source * width, width}));
                for (const auto [field, address] : draw.Fields())
                    dest[field.Column] = frame.Fixed || field.Active ? address.Sample : OpAttributeRef{};
            };
            set(draw.RecordId, draw.Input->StoreId);
            if (!patterns.HasBindings || draw.Addresses.empty()) continue;
            const auto *bindings = reinterpret_cast<const PatternBinding *>(patterns.Records->GetSpan<uint32_t>().data() + patterns.BindingStart);
            for (auto slot : draw.Slots) {
                const auto row = bindings[slot].Row;
                if (row != InvalidOffset) set(row, row);
            }
        }
        scene.SurfaceMeshes = frame.Records.Slot();
        scene.SurfaceInstances = frame.Instances.Slot();
        scene.SurfaceAttributes = frame.Rows.Slot();
    };
    const auto bind = [&] {
        // Remember the first failed pose until capture consumes the entire shutter.
        // Do not unwind through a temporary timeline evaluation.
        if (capture && viewport.SurfaceError.empty()) {
            for (const auto &[key, draw] : frame.Draws) {
                if (draw.Owner.Mesh != state::Null) continue;
                const auto *reason = fixed ? nullptr : draw.Reduction;
                if (!draw.Meshlets.Count && !reason) reason = fixed ? "the polygon evaluation failed" : "the patch topology could not be compiled";
                if (!reason) continue;
                const auto *name = r.try_get<const Name>(key.Mesh);
                viewport.SurfaceError = std::format("Cannot render {} because {}. Set an explicit Render Levels value or reduce the output resolution.", name ? name->Value : std::format("mesh {}", uint32_t(key.Mesh)), reason);
                if (draw.ReducedFace != InvalidOffset) viewport.SurfaceError += std::format(" First affected face {}.", draw.ReducedFace);
                break;
            }
        }
        publish(scene, false);
        for (uint32_t eye = 0; eye < lenses; ++eye) {
            auto &sample = camera(eye + 1);
            // A moving ordinary mesh can already have its own shutter sample.
            if (sample.SurfaceMeshes == InvalidSlot) sample.SurfaceMeshes = scene.SurfaceMeshes;
            sample.SurfaceInstances = scene.SurfaceInstances;
            sample.SurfaceAttributes = scene.SurfaceAttributes;
        }
    };
    const auto displace = [&](const SurfaceFrame::Draw &draw, const Mesh &polygons) {
        auto &out = frame.Output;
        // The scratch record still owns the actual polygon sectors. Reuse its normal derivation
        // before the transient reader releases it, including sharp faces and custom offsets.
        const auto id = polygons.GetStoreId();
        const auto [base, count] = draw.Vertices;
        std::vector<uint32_t> first(count, InvalidOffset);
        const auto indices = out.Corners.GetSpan<uint32_t>(draw.Corners);
        mtl::Buffer links{ctx, 0}, offsets{ctx, 0};
        const auto end = draw.Corners.Offset + draw.Corners.Count;
        const auto next = links.SetCount<uint32_t>(end);
        offsets.SetUsedSize(uint64_t(end) * sizeof(vec3));
        for (uint32_t i = 0; i < indices.size(); ++i) {
            const auto h = i + draw.Corners.Offset;
            auto &head = first[indices[i] - base];
            if (head == InvalidOffset) head = next[h] = h;
            else next[h] = std::exchange(next[head], h);
        }
        auto view = scene;
        publish(view, false, &draw);
        const std::array jobs{SurfaceDisplace{links.Slot, offsets.Slot, draw.Corners.Offset, draw.Slots.front(), draw.Corners.Count}};
        mtl::ComputeChain chain{ctx};
        SampleSurfaceDisplacement(r, viewport, view, chain, jobs);
        chain.Submit();
        const auto delta = offsets.GetSpan<vec3>();
        auto points = out.Positions.GetMutableSpan<vec3>(draw.Vertices);
        auto vertices = store.Arenas().Vertices.Buffer.GetMutableSpan<Vertex>({store.GetElementBases(id).Vertices, count});
        for (auto v : polygons.vertices())
            if (first[*v] != InvalidOffset) vertices[*v].Position = points[*v] += delta[first[*v]];
        EncodeDeriveRecordNormals(r, chain, std::span{&id, 1u});
        chain.Submit();
        const auto view_normals = store.GetCornerNormalView(id);
        auto dst = out.Normals.GetMutableSpan<vec3>(draw.Corners);
        uint32_t at = 0;
        ForEachSurfaceCorner(polygons, [&](uint32_t h) { dst[at++] = view_normals[h]; });
    };
    const auto bind_scene = [&](mtl::ComputeEncoder encoder) {
        encode::BindScene(encoder, gpu.Ctx.Slots, gpu, viewport);
        encoder.Cmd->SetBytes(scene, BufferIndex_SceneView);
    };
    const auto finish = [&](SurfaceFrame::Draw &draw, const Mesh &mesh) {
        if (draw.Input->Displaced) displace(draw, mesh);
        const auto first = frame.Indicators.Count<vec3>() / 2;
        draw.FaceNormals = {first, frame.FaceNormals ? mesh.FaceCount() : 0u};
        draw.VertexNormals = {first + draw.FaceNormals.Count, frame.VertexNormals ? mesh.VertexCount() : 0u};
        const auto count = draw.FaceNormals.Count + draw.VertexNormals.Count;
        if (!count || endpoint) return;
        auto dst = frame.NormalInputs.SetCount<uint32_t>(count).begin();
        if (frame.FaceNormals)
            for (auto f : mesh.faces()) *dst++ = *f;
        if (frame.VertexNormals)
            for (auto v : mesh.vertices()) *dst++ = *v;
        frame.Indicators.SetUsedSize(2ull * (first + count) * sizeof(vec3));
        mtl::ComputeChain chain{ctx};
        chain.Encode(bind_scene);
        const SurfaceIndicatorJob job{BuildMeshRecord(store, mesh.GetStoreId()), frame.NormalInputs.Slot, draw.FaceNormals.Count, frame.Indicators.Slot, first};
        chain.Threads(pipelines[MeshPass::SurfaceIndicators], job, count);
        chain.Submit();
    };
    const bool reduced = std::ranges::any_of(frame.Draws, [](const auto &entry) { return entry.second.Reduction; });
    const auto incremental = [&] { return frame.CutValid && !rebuild && !shutter && !endpoint && !leaving && !reduced; };
    const auto stable = [&](const SurfaceFrame::Key &key, const SurfaceFrame::Draw &draw) {
        return incremental() &&
            (!refresh || (draw.ReuseGeometry && !active.at(key.Mesh).Changed && !draw.Input->SamplesFields()));
    };
    const auto schedule = [&](mtl::ComputeChain &chain) {
        if (endpoint) return;
        auto &out = frame.Output;
        std::vector<SurfaceCutJob> jobs;
        jobs.reserve(frame.Draws.size());
        for (auto &[key, draw] : frame.Draws) {
            if (!draw.Patches.Count) continue;
            if (!view_changed && !draw.Project && stable(key, draw)) {
                // Placement can still move if another draw grows.
                for (auto &block : out.Blocks.GetMutableSpan<SurfaceBlock>(draw.Blocks)) block.Dirty = 0;
                continue;
            }
            const auto &record = store.Get(draw.Input->StoreId);
            draw.FacePrimitives = store.AttributeValues(draw.Input->StoreId, FacePrimitiveName);
            draw.Routes = draw.FacePrimitives.Slot == InvalidSlot ? SlotOffset{InvalidSlot, store.PrimitiveRoute(record, 0, 0)} :
                                                                    SlotOffset{store.Render().PrimitiveRoutes.Buffer.Slot, record.PrimitiveRoutes.Offset};
            const bool preset = common && common->Apply(key.Mesh, draw, out.Requests.GetMutableSpan<uint32_t>(), frame.CutValid);
            // Secondary rays can reach a patch outside every eye. Keep an object-space
            // error target of 1/2048 of the posed cage diagonal, independent of navigation.
            float secondary = 0.f;
            if (trace && !preset) {
                const auto &box = bounds(draw, draw.Slots.front());
                const float diagonal = Length(box.Max - box.Min);
                if (diagonal > 0.f && std::isfinite(diagonal)) secondary = (SurfaceProjectionMargin * error * 2048.f) / diagonal;
            }
            const bool geometry = refresh && (rebuild || !draw.ReuseGeometry);
            jobs.push_back(out.Job(draw, {preset ? Range{} : draw.Clips, view.Extent * .5f, error, near, secondary, geometry}));
        }
        out.Schedule(chain, pipelines, jobs);
    };
    if (fixed) {
        ReadFixed(r, frame, refresh, finish, endpoint != nullptr);
        if (!endpoint) bind();
        return;
    }
    if (refresh) {
        const auto evaluate = [&] {
            if (rebuild) CompileDraws(frame, active, store, endpoint != nullptr);
            mtl::ComputeChain chain{ctx};
            auto &out = frame.Output;
            const bool sparse = incremental();
            // A finite grid normally borrows the output for its temporary samples.
            // Preserve a live cut on incremental edits with operation-local storage.
            const std::array buffers{&out.Positions, &out.Normals, &out.Corners, &out.CornerFaces, &out.Values};
            std::vector<mtl::Buffer> saved;
            if (sparse && out.Sites.UsedSize)
                for (auto *buffer : buffers) saved.push_back(std::exchange(*buffer, mtl::Buffer(ctx, 0, mtl::BufferLifetime::Workspace)));
            frame.NormalInputs.SetUsedSize(0);
            for (auto &[key, draw] : frame.Draws) {
                if (!draw.Patches.Count) continue;
                if (draw.Borrow) draw.Controls = CagePositions(draw, store, gpu);
                if (stable(key, draw)) continue;
                if (!draw.Borrow && draw.Pose.Mesh == state::Null) {
                    const auto &source = active.at(key.Mesh);
                    chain.Lane(draw.Input->StoreId, [&] { out.UpdateControls(chain, pipelines, draw.Table->Position, CagePositions(draw, store, gpu), draw.Controls, sparse, source.Demand, source.Precision); });
                }
                if (draw.Input->NormalChannel == InvalidOffset) continue;
                if (!frame.NormalInputs.UsedSize) chain.Encode(bind_scene);
                draw.NormalBase = frame.NormalInputs.Count<vec4>();
                const auto count = uint32_t(store.GetHandleValues(draw.Input->StoreId, MeshStore::ElementDomain::Halfedge, store.Arenas().FaceCorners).size());
                frame.NormalInputs.SetUsedSize(uint64_t(draw.NormalBase + count) * sizeof(vec4));
                const SurfaceNormalSource source{store.Arenas().FaceCorners.Live.Buffer.Slot, draw.Slots.front(), frame.NormalInputs.Slot, draw.NormalBase, count};
                chain.Lane([&] { mtl::GatherPass(chain, pipelines[MeshPass::SurfaceNormals], source, count); });
            }
            chain.RecordLanes();
            const auto fields = FieldJobs(frame, store, &active);
            frame.Output.Fields(chain, pipelines, SurfaceBuffers::FieldPass::Controls, fields);
            if (frame.Output.Grids.UsedSize) {
                auto jobs = PrepareOffsets(r, frame, chain, pipelines);
                chain.RecordLanes();
                auto controls = scene;
                if (frame.Output.Sites.UsedSize) {
                    for (const auto &[key, draw] : frame.Draws) out.SampleSites(chain, pipelines, draw);
                    chain.RecordLanes();
                    out.Fields(chain, pipelines, SurfaceBuffers::FieldPass::Sites, fields);
                    publish(controls, true);
                }
                if (!jobs.empty()) SampleSurfaceDisplacement(r, viewport, controls, chain, jobs);
            }
            if (!endpoint) {
                chain.RecordLanes();
                for (const auto &[key, draw] : frame.Draws)
                    if (!stable(key, draw)) out.UpdateBounds(chain, pipelines, draw);
                chain.RecordLanes();
            }
            schedule(chain);
            chain.Submit();
            for (auto [buffer, old] : std::views::zip(buffers, saved)) *buffer = std::move(old);
        };
        evaluate();
        for (auto &[mesh, source] : active) {
            if (source.Demand.Slot == InvalidSlot) continue;
            auto steps = batch->Demand.GetMutableSpan<uint32_t>({source.Demand.Offset, uint32_t(source.Table->Fans.size())});
            AdjustSteps(*source.Table->Base, source, *frame.Draws.at(mesh).Input, steps);
            bool mismatch = !std::ranges::equal(steps, source.Table->Runs, {}, {}, &SurfaceFanRun::Steps);
            for (const auto &[_, pose] : frame.Poses(mesh)) mismatch |= pose.Pose.Mesh != state::Null || !pose.Patches.Count;
            // Only unresolved sources need an exact measurement on the next pass.
            if (mismatch) {
                frame.Draws.at(mesh).Input->Topology = {};
                retry = true;
            }
            source.Demand = {};
        }
        batch.reset();
        if (retry) {
            frame.CutValid = false;
            return;
        }
        // Keep the finite grid out of regular draws until a pose actually needs it.
        // Retry before projection while the cage is live. Subsequent poses can switch
        // either way on the GPU without recompiling the same topology.
        bool reserve = false;
        for (auto &[key, draw] : frame.Draws) {
            draw.Methods = draw.Input->Displaced && !draw.DirectHeight ? SurfaceMethod::Sampled : 0;
            if (!draw.DirectHeight || !draw.Patches.Count) continue;
            const auto grids = frame.Output.Grids.GetSpan<SurfaceGrid>();
            for (uint32_t i = 0; i < draw.Patches.Count; ++i) {
                const auto p = draw.Patches.Offset + i;
                const auto &grid = grids[p];
                if (grid.Owner != InvalidOffset && grid.Owner != p) continue;
                const auto method = OffsetMethod(grids, p);
                draw.Methods |= method;
                if (grid.Size || !(method & SurfaceMethod::Failed)) continue;
                draw.Reserved.resize(draw.Patches.Count);
                draw.Reserved[i] = 1;
                reserve = true;
            }
        }
        if (reserve) {
            rebuild = true;
            evaluate();
        }
    }
    if (endpoint) {
        // The sharp image chooses the cut. Only keep the other pose's controls and finite vertices.
        SurfaceLoose loose;
        for (auto &[key, draw] : frame.Draws) {
            draw.Loose = {};
            if (draw.Input->Mixed && draw.Patches.Count) AppendLoose(store, gpu, frame, draw, loose);
        }
        frame.Output.Positions.SetUsedSize(0);
        if (!loose.Positions.empty()) frame.Output.Positions.Update(BytesOf(loose.Positions));
        return;
    }
    if (!refresh && !project) return bind();
    if (!refresh) {
        mtl::ComputeChain chain{ctx};
        schedule(chain);
        chain.Submit();
    }
    // Reduce each draw once for continuation, placement and ray refit.
    // A changed request can still balance to exactly the same cut.
    bool changed = !frame.CutValid;
    for (auto &[key, draw] : frame.Draws) {
        if (!draw.Patches.Count) continue;
        draw.Cut = frame.Output.Measure(draw, capacity);
        changed |= (draw.Cut.Dirty & SurfaceChange::Topology) ||
            ((draw.Cut.Dirty & SurfaceChange::Request) && (reduced || draw.Cut.Reduced != InvalidOffset));
    }
    if (collect) {
        collect->Collect(frame);
        // No render stream is published during planning. Force the first real
        // sample to populate the buffers, including any overwritten by the grid.
        frame.CutValid = false;
        return;
    }
    // SurfacePack already reduces failures for every block. Only inspect
    // individual patches in rejected draws, before publishing any output.
    // A topology change during the shutter can leave a pose without a common cut.
    for (const auto &[key, draw] : frame.Draws) {
        if (!draw.Patches.Count || !(draw.Cut.Dirty & SurfaceChange::Refine) || CommonCut(common, key.Mesh, draw)) continue;
        MergeSteps(frame, draw, extend[key.Mesh]);
        retry = true;
    }
    if (retry) return;
    if (refresh || changed) {
        auto work = std::make_shared<mtl::ComputeChain>(ctx);
        auto &chain = *work;
        const bool partial = std::ranges::any_of(frame.Draws, [](const auto &entry) { return entry.second.Input->Mixed; });
        if (rebuild || leaving || changed || partial || frame.Output.Sites.UsedSize) {
            const bool reuse = frame.CutValid && !rebuild && !leaving && !common && (!refresh || !frame.Output.Grids.UsedSize || !reduced);
            // Charge the overrides before publishing them. Looking at the previous
            // frame's rows makes the same cut alternate between fitting and failing.
            uint64_t overrides = 0, slots = 0, attributes = 0;
            for (const auto &[key, draw] : frame.Draws) {
                if (draw.OverrideInstances()) slots += draw.Slots.size();
                if (draw.OverrideAttributes())
                    attributes += 1 + (patterns.HasBindings ? draw.Slots.size() : 0);
            }
            const auto charge = [&](uint64_t lookup, uint64_t entries, uint64_t stride) {
                if (entries && stride) overrides += (lookup * sizeof(uint32_t) + (entries + 1) * stride + PhysicalPageBytes - 1) & ~(PhysicalPageBytes - 1);
            };
            charge(count, frame.Draws.size(), sizeof(MeshRecord));
            charge(instance_count, slots, sizeof(InstanceRecord));
            charge(rows, attributes, width * sizeof(OpAttributeRef));
            SelectTiles(reuse, store, gpu, frame, common, chain, pipelines, overrides);
            frame.CutValid = true;
        } else {
            std::vector<SurfacePartition *> ranges, samples;
            std::vector<Range> changes;
            const bool sparse = frame.Output.Dirty.UsedSize;
            for (auto &[owner, draw] : frame.Draws) {
                if (!draw.Tiles.Count) continue;
                ranges.push_back(&draw);
                if (draw.ReuseGeometry || (sparse && !(draw.Cut.Dirty & SurfaceChange::Geometry))) continue;
                if (sparse)
                    for (const auto &block : frame.Output.Blocks.GetSpan<SurfaceBlock>(draw.Blocks)) {
                        if (!(block.Dirty & SurfaceChange::Geometry)) continue;
                        AppendRange(changes, {block.First.Meshlets, block.Size.Meshlets});
                    }
                draw.GeometryVersion = frame.Version + 1;
                samples.push_back(&draw);
            }
            frame.Output.Resample(chain, pipelines, samples, false, sparse);
            if (!sparse || !changes.empty()) frame.Output.Refit(chain, pipelines, ranges, changes);
        }
        auto fields = FieldJobs(frame, store, nullptr, !refresh || (incremental() && frame.Output.Dirty.UsedSize));
        frame.Output.Fields(chain, pipelines, SurfaceBuffers::FieldPass::Corners, fields, refresh);
        SubmitSurface(r, frame, std::move(work));
        ++frame.Version;
    }
    bind();
}

void PrepareSurfaceFrame(state::Registry &r, Viewport &viewport, const RenderView &view, SceneViewUBO &scene, SurfaceView request) {
    const auto *prior = request.Endpoint ? request.Endpoint : viewport.Surfaces.get();
    if (prior && !prior->Pending.expired()) WaitForRender(r);
    SurfaceExtensions extend;
    bool retry = false;
    do {
        PrepareSurfaces(r, viewport, view, scene, request, extend, retry);
    } while (retry);
}

namespace {
// Both cache reads and captured poses sample the sharp image's tiles. Evaluate
// stencils once per cage and layout when the endpoint has no matching controls.
struct MotionBatch {
    const SurfaceBuffers &Layout;
    SurfaceBuffers &Out;
    const MeshPipelines &Pipelines;
    std::shared_ptr<mtl::ComputeChain> Work = std::make_shared<mtl::ComputeChain>(Out.Points.Ctx);
    mtl::ComputeChain &Chain = *Work;
    mtl::Buffer Controls{Out.Points.Ctx, 0, mtl::BufferLifetime::Workspace};
    mtl::Buffer Roots{Out.Points.Ctx, 0, mtl::BufferLifetime::Workspace};
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> Poses;
    uint32_t First{}, Scratch{};

    uint32_t Sample(const SurfaceFrame::Draw &sharp, NamedAttributeRef source, const SurfaceFrame::Draw *pose = nullptr) {
        if (sharp.Vertices.Count > InvalidOffset - First) throw std::length_error("Too many motion samples");
        const auto shift = First - sharp.Vertices.Offset;
        First += sharp.Vertices.Count;
        if (pose && pose->Input->Topology == sharp.Input->Topology) {
            Chain.Lane([&] { Out.SampleMotion(Chain, Pipelines, Layout, sharp, *pose, shift); });
            return shift;
        }
        // A sampled offset belongs to a root, independent of either cut.
        SlotOffset lattice{};
        if (pose && pose->Input->Displaced) {
            const auto &table = *pose->Table;
            const auto first = Roots.Count<uint32_t>();
            if (table.Roots.size() > InvalidOffset - first) throw std::length_error("Too many motion roots");
            auto map = Roots.SetCount<uint32_t>(first + uint32_t(table.Roots.size())).subspan(first);
            const auto &base = table.Base ? *table.Base : table;
            for (uint32_t p = 0; p < base.Patches.Count; ++p) map[base.Domains[p].Root] = pose->Patches.Offset + p;
            lattice = {Roots.Slot, first};
        }
        const auto [it, fresh] = Poses.try_emplace(std::pair{sharp.Table->Allocation.Offset, source.Offset}, Scratch);
        const NamedAttributeRef controls{Controls.Slot, it->second};
        Chain.Lane(controls.Offset, [&] {
            if (fresh) {
                auto basis = sharp.Table->Position;
                // Captured control rows already start with the gathered cage.
                if (pose) basis.Inputs.Offset = InvalidOffset;
                if (basis.Count > InvalidOffset - Scratch) throw std::length_error("Too many motion controls");
                Scratch += basis.Count;
                Out.UpdateControls(Chain, Pipelines, basis, source, controls);
            }
            Out.SampleMotion(Chain, Pipelines, Layout, sharp, sharp, shift, controls, lattice);
        });
        return shift;
    }

    void Submit(state::Registry &r, SurfaceFrame &endpoint) {
        Controls.SetUsedSize(uint64_t(Scratch) * sizeof(vec3));
        Out.Positions.SetUsedSize(uint64_t(First) * sizeof(vec3));
        Chain.Retain(std::move(Controls));
        Chain.Retain(std::move(Roots));
        SubmitSurface(r, endpoint, std::move(Work));
    }
};

auto MotionRefs(SurfaceFrame &endpoint, uint32_t count) {
    if (!endpoint.MotionRefs) endpoint.MotionRefs.emplace(endpoint.Output.Points.Ctx, 0);
    auto refs = endpoint.MotionRefs->SetCount<SurfaceMotionRef>(count);
    std::ranges::fill(refs, SurfaceMotionRef{});
    return refs;
}
} // namespace

// A points-only cache has the same controls at both shutter endpoints. Read
// straight into scratch, then evaluate the sharp image's stencils and tile coordinates.
bool SampleCachedMotion(state::Registry &r, const SurfaceFrame &current, SurfaceFrame &endpoint, const SurfaceCaches &caches, double frame, double base) {
    if (!endpoint.Pending.expired()) WaitForRender(r);
    if (current.Fixed) return false;
    auto &gpu = r.Resources.get<GpuBuffers>();
    const auto &store = r.Resources.get<const MeshStore>();
    graph::CacheReadBatch reads{r.Resources.get<graph::CacheReaders>()};
    BufferArena<Vertex> cages{gpu.Ctx, mtl::BufferLifetime::Workspace};
    std::unordered_map<store::Hash128, uint32_t, store::Hash128Hasher> inputs;
    std::vector<std::pair<const SurfaceFrame::Draw &, uint32_t>> jobs;
    for (const auto &[mesh, node] : caches) {
        const auto poses = current.Poses(mesh);
        if (poses.empty()) continue;
        const auto set = store.Get(poses.front().second.Input->StoreId).Vertices;
        if (!set.Count || store.Arenas().Vertices.LiveBound(set) != set.Count) return false;
        const auto input = cages.Allocate(set.Count);
        const auto sample = graph::ReadCache(r, node, frame, base, InvalidOffset, cages.GetMutable(input));
        if (!sample || !sample->Refreshed) return false;
        const auto [pose, fresh] = inputs.try_emplace(store::HashBytes(BytesOf(cages.Get(input))), input.Offset);
        if (!fresh) cages.Release(input);
        for (const auto &[_, draw] : poses) {
            if (draw.FirstPosition != InvalidOffset || draw.Input->Displaced || draw.Input->Mixed || !current.Geometry(draw).Tiles.Count) return false;
            jobs.emplace_back(draw, pose->second);
        }
    }
    endpoint.Draws.clear();
    const auto refs = MotionRefs(endpoint, gpu.Instances.RecordBuffer.Count<InstanceRecord>());
    MotionBatch batch{current.Output, endpoint.Output, GetMeshPipelines(r)};
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> sampled;
    for (const auto &[draw, cage] : jobs) {
        const auto &layout = current.Geometry(draw);
        const auto [it, added] = sampled.try_emplace(std::pair{layout.Tiles.Offset, cage});
        if (added) it->second = batch.Sample(layout, {cages.Buffer.Slot, cage});
        for (auto slot : draw.Slots) refs[slot] = {batch.Out.Positions.Slot, it->second};
    }
    batch.Chain.Retain(std::move(cages.Buffer));
    batch.Submit(r, endpoint);
    return true;
}

// A pose can split or merge between frames. Match by the placement slot and share one resampling
// of the visible locations for each distinct pair of poses. Never index a different face layout.
bool SampleSurfaceMotion(state::Registry &r, const SurfaceFrame &current, SurfaceFrame &endpoint, std::span<const state::Entity> moving) {
    const auto &instances = r.Resources.get<const GpuBuffers>().Instances;
    const bool empty = endpoint.Draws.empty() && moving.empty();
    const auto refs = MotionRefs(endpoint, empty ? 0u : instances.RecordBuffer.Count<InstanceRecord>());
    if (empty) return true;
    const auto count = refs.size();
    if (!endpoint.Pending.expired()) WaitForRender(r);
    using Draw = SurfaceFrame::Draw;
    const auto records = instances.RecordBuffer.GetSpan<InstanceRecord>();
    MotionBatch batch{current.Output, endpoint.Output, GetMeshPipelines(r)};
    if (endpoint.Fixed) batch.First = batch.Out.Positions.Count<vec3>();
    else
        for (const auto &[key, draw] : endpoint.Draws)
            if (draw.Loose.Count) batch.First = std::max(batch.First, draw.Loose.Offset + draw.Loose.Count);
    for (const auto &[key, other] : endpoint.Draws) {
        std::map<const Draw *, SurfaceMotionRef> shared;
        for (const auto slot : other.Slots) {
            if (slot >= count || endpoint.EndpointOwners[slot] != instances.Owners[slot]) continue;
            const auto *draw = current.Sampled(current.DrawId(slot, records[slot].Mesh), key.Mesh);
            if (!draw || draw->Loose.Count != other.Loose.Count || current.Fixed != endpoint.Fixed) continue;
            if (endpoint.Fixed) {
                if (draw->FixedDomain != other.FixedDomain || draw->Vertices.Count != other.Vertices.Count) continue;
                refs[slot] = {batch.Out.Positions.Slot, other.Vertices.Offset - draw->Vertices.Offset, other.Loose.Offset - draw->Loose.Offset};
                continue;
            }
            if (draw->Input->Cage != other.Input->Cage || !other.Patches.Count) continue;
            const auto [it, added] = shared.try_emplace(draw, batch.Out.Positions.Slot, 0u, other.Loose.Offset - draw->Loose.Offset);
            if (added) it->second.Vertices = batch.Sample(*draw, other.Controls, &other);
            refs[slot] = it->second;
        }
    }
    batch.Submit(r, endpoint);
    // Velocity blur needs correspondence at both endpoints. RenderVars can omit
    // the motion of individual instances whose face layout changed.
    for (const auto &[key, draw] : current.Draws)
        if (std::ranges::binary_search(moving, key.Mesh))
            for (auto slot : draw.Slots)
                if (slot >= count || refs[slot].Slot == InvalidSlot) return false;
    return true;
}
