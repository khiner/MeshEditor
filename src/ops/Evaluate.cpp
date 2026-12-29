#include "ops/Evaluate.h"
#include "TransformMath.h"
#include "Variant.h"
#include "gpu/ImageFilterPushConstants.h"
#include "mesh/MeshStore.h"
#include "mesh/PositionOperations.h"
#include "mesh/ScratchPasses.h"
#include "metal/Gpu.h"
#include "state/Registry.h"

namespace ops {
namespace {
OpGeometry GeometryOf(const MeshStore &meshes, uint32_t id, Domain domain) {
    const auto &a = meshes.Arenas();
    const auto layers = meshes.Layers(id);
    const bool vertex = domain == Domain::Vertex, corner = domain == Domain::Corner;
    const auto tangents = corner ? meshes.FindTangents(id) : InvalidOffset;
    return {
        .Positions = vertex || corner ? meshes.Slots().Vertices : InvalidSlot,
        .Normals = vertex || corner ? a.BaseVertexNormals.Buffer.Slot : domain == Domain::Face ? a.BaseFaceNormals.Buffer.Slot :
                                                                                                 InvalidSlot,
        .FaceNormals = corner ? a.BaseFaceNormals.Buffer.Slot : InvalidSlot,
        .ClassMode = corner ? meshes.Get(id).Classification : InvalidOffset,
        .SharpFaces = corner ? layers.SharpFaces : SlotOffset{},
        .CornerSectors = corner ? layers.CornerSectors : SlotOffset{},
        .NormalSectors = corner ? layers.NormalSectors : SlotOffset{},
        .CustomNormals = corner ? layers.CustomNormals : SlotOffset{},
        .Tangents = tangents == InvalidOffset ? NamedAttributeRef{} : meshes.AttributeRef(tangents),
        .Connectivity = corner ? meshes.GetConnectivityRef(id) : ConnectivityRef{},
    };
}

// Omit attribute and image tables but include corner geometry for texels.
OpCall CallOf(const MeshStore &meshes, uint32_t id, Domain domain, const Compiled &compiled, SlotOffset values, float frame, float time) {
    const auto stored = StoringDomain(domain);
    return {
        .Program = {.Index = *compiled.Index, .Needs = compiled.Program->Needs, .Values = values},
        .Frame = frame,
        .Time = time,
        .Blocks = BlocksOf(meshes, id, ElementDomainOf(AttributeDomainOf(stored))),
        .Geometry = GeometryOf(meshes, id, stored),
    };
}
template<typename T> SlotOffset UploadTable(mtl::ComputeChain &chain, std::span<const T> table) { return table.empty() ? SlotOffset{} : chain.Upload(std::as_bytes(table), alignof(T)); }
// Use the mesh pipeline until a program is registered.
mtl::ComputeDriver &AddDriver(mtl::ProgramRegistry &programs, const MeshPipelines &pipelines, MeshPass pass) {
    return mtl::AddDriver(programs, [&pipelines, pass](const NS::Array *functions) {
        return functions ? mtl::ComputePipeline{pipelines.Libraries, PassFunction(pass), functions} : pipelines[pass];
    });
}
mtl::ComputeDriver &Registered(Drivers &drivers, mtl::ComputeDriver *&driver, MeshPass pass) {
    if (!driver) driver = &AddDriver(drivers.Registry, drivers.Pipelines, pass);
    return *driver;
}
// Batch matching driver steps across pending lanes.
void GatherDriver(mtl::ComputeChain &chain, const mtl::ComputeDriver &driver, auto job, std::span<const OpAttributeRef> attributes, std::span<const OpImageTexture> images, uint32_t threads) {
    job.Call.Program.Attributes = UploadTable(chain, attributes);
    job.Call.Program.Images = UploadTable(chain, images);
    mtl::GatherPass(chain, driver, job, threads);
}
void Write(BakeJob &job, SlotOffset output, uint32_t components) { job.Output = output, job.Components = components, job.Stride = TexelStride(components); }
} // namespace

BakeJob RecordCover(mtl::ComputeChain &chain, const MeshPipelines &pipelines, const MeshStore &meshes, uint32_t id, const TexelGrid &grid) {
    const auto scratch = chain.Scratch.Buffer.Slot;
    const bool view = grid.Texcoords == InvalidOffset;
    const auto triangles = BlocksOf(meshes, id, MeshStore::ElementDomain::Triangle);
    const auto slots = grid.Triangles.empty() ? triangles.Count * MeshElementBlockSize : uint32_t(grid.Triangles.size()), texels = grid.Width * grid.Height;
    BakeJob job{
        .Call = {.Geometry = GeometryOf(meshes, id, Domain::Corner)},
        .Triangles = triangles,
        .TrianglesSlot = meshes.Arenas().Triangles.Buffer.Slot,
        .Texcoords = view ? NamedAttributeRef{} : meshes.AttributeRef(grid.Texcoords),
        .Camera = grid.Camera,
        .Counts = {scratch, TakeScratch(chain, slots + 1u).Offset},
        .Texels = {scratch, TakeScratch(chain, texels).Offset},
        .Jumped = {scratch, TakeScratch(chain, grid.Margin ? texels : 0u).Offset},
        .Nearest = view ? SlotOffset{scratch, TakeScratch(chain, texels).Offset} : SlotOffset{},
        .StoresDepths = view,
        .Width = grid.Width,
        .Height = grid.Height,
        .Addresses = UploadTable(chain, grid.Triangles),
        .Slots = slots,
        .Tile = grid.Tile,
        .Margin = grid.Margin,
    };
    std::vector<ScratchFillRun> fills{{job.Texels.Offset, texels, 0u}};
    if (view) fills.push_back({job.Nearest.Offset, texels, BakeFar});
    FillScratch(chain, pipelines, fills);
    mtl::GatherPass(chain, pipelines[MeshPass::BakeTriangleCounts], job, slots + 1u);
    ScanScratch(chain, pipelines, std::array{Range{job.Counts.Offset, slots + 1u}});
    const auto cover = [&] { mtl::GatherPass(chain, pipelines[MeshPass::BakeCoverTexels], job, std::max(texels, slots)); };
    cover();
    if (view) {
        job.StoresDepths = 0u;
        cover();
    }
    // Use the covering triangle or the nearest one within reach of the margin passes.
    if (grid.Margin) {
        for (auto step = std::bit_ceil(grid.Margin);; step /= 2u) {
            job.Step = std::max(step, 1u);
            mtl::GatherPass(chain, pipelines[MeshPass::BakeMarginJump], job, texels);
            std::swap(job.Texels, job.Jumped);
            if (step == 0u) break;
        }
    }
    return job;
}

store::Hash128 ShapeOf(const Graph &graph, Domain domain) {
    std::vector<std::byte> shape;
    const auto put = [&](const auto &value) { shape.append_range(std::as_bytes(std::span{&value, 1})); };
    const auto put_text = [&](std::string_view text) {
        put(text.size());
        shape.append_range(std::as_bytes(std::span{text}));
    };
    put(domain);
    put(graph.ThreadOutput);
    for (const auto &node : graph.Nodes) {
        put(node.Op.index());
        if (const auto *name = std::get_if<std::string>(&node.Op)) put_text(*name);
        else put(std::get<uint32_t>(node.Op));
        put(node.Output.value_or(mx::Type::MultiOutput));
        put(node.Inputs.size());
        for (const auto &[name, source] : node.Inputs) {
            put_text(name);
            put(source.index());
            std::visit(
                overloaded{
                    [&](const Literal &literal) {
                        put(literal.Type);
                        put(literal.Binding);
                        if (const auto *text = std::get_if<std::string>(&literal.Value)) put_text(*text);
                        else shape.append_range(std::as_bytes(std::span{std::get<std::vector<uint32_t>>(literal.Value)}));
                    },
                    [&](Word word) {
                        put(word.Type);
                        put(word.Offset);
                    },
                    [&](auto other) { put(other); },
                },
                source
            );
        }
    }
    if (graph.Surface) {
        put(graph.Surface->FirstLocal);
        put(graph.Surface->Needs);
        put_text(graph.Surface->Body);
        for (const auto &[type, value] : graph.Surface->Results) {
            put(type);
            put_text(value);
        }
    }
    for (const auto &output : graph.Outputs) put(output);
    return store::HashBytes(shape);
}

Compiled &CompileShared(Drivers &drivers, const Graph &graph, Domain domain) {
    const auto hash = ShapeOf(graph, domain);
    if (const auto found = drivers.Programs.find(hash); found != drivers.Programs.end()) return found->second;
    auto &entry = *drivers.Programs.emplace(hash, Compiled{Compile(mx::Libraries(), graph, domain)}).first;
    if (entry.second.Program) drivers.Unlinked.push_back(&entry);
    return entry.second;
}

void LinkCompiled(Drivers &drivers) {
    auto &pending = drivers.Unlinked;
    if (pending.empty()) return;
    // Only the input and output layout is needed after Metal consumes the source.
    std::vector<std::string> sources;
    sources.reserve(pending.size());
    for (auto *entry : pending) sources.push_back(std::move(entry->second.Program->Source));
    try {
        const auto indices = mtl::AddPrograms(drivers.Registry, sources);
        for (size_t i = 0; i < pending.size(); ++i) pending[i]->second.Index = indices[i];
    } catch (...) {
        for (auto *entry : pending) drivers.Programs.erase(entry->first);
        pending.clear();
        throw;
    }
    pending.clear();
}

AttributeDomain AttributeDomainOf(Domain domain) {
    switch (domain) {
        case Domain::Vertex: return AttributeDomain::Vertex;
        case Domain::Edge: return AttributeDomain::Edge;
        case Domain::Face: return AttributeDomain::Face;
        case Domain::Corner: return AttributeDomain::Corner;
        case Domain::Voxel: return AttributeDomain::Voxel;
        case Domain::Point:
        case Domain::Texel:
        case Domain::Uv:
        case Domain::Surface: break;
    }
    std::unreachable(); // No attribute storage on point, image or surface domains
}
Domain DomainOf(AttributeDomain domain) {
    switch (domain) {
        case AttributeDomain::Vertex: return Domain::Vertex;
        case AttributeDomain::Edge: return Domain::Edge;
        case AttributeDomain::Face: return Domain::Face;
        case AttributeDomain::Corner: return Domain::Corner;
        case AttributeDomain::Voxel: return Domain::Voxel;
    }
    std::unreachable();
}

Drivers &GetDrivers(state::Registry &r) {
    if (auto *drivers = r.Resources.get<mtl::Gpu>().find<Drivers>()) return *drivers;
    auto &programs = r.Resources.get<mtl::Gpu>().emplace<mtl::ProgramRegistry>(r.Resources.get<mtl::LibraryCache>().Ctx);
    const auto &pipelines = GetMeshPipelines(r);
    const auto add = [&](MeshPass pass) -> mtl::ComputeDriver & { return AddDriver(programs, pipelines, pass); };
    return r.Resources.get<mtl::Gpu>().emplace<Drivers>(add(MeshPass::OpElements), add(MeshPass::OpMasks), add(MeshPass::OpPositions), add(MeshPass::OpPoint), programs, pipelines);
}

OpAttributeRef AttributeRef(const MeshStore &meshes, Domain domain, uint32_t attribute) {
    if (attribute == InvalidOffset) return {};
    const auto held = DomainOf(meshes.GetAttribute(attribute).Domain);
    if (held == StoringDomain(domain)) return {meshes.AttributeRef(attribute), Weighted(domain) ? OpElement::Corners : OpElement::Own};
    if (!Through(held, domain)) return {};
    const auto element = held == Domain::Vertex ? (Weighted(domain) ? OpElement::Vertices : OpElement::Vertex) : OpElement::Face;
    return {meshes.AttributeRef(attribute), element};
}

std::vector<OpAttributeRef> AttributeTable(const MeshStore &meshes, Domain domain, std::span<const uint32_t> attributes) {
    return attributes | std::views::transform([&](uint32_t a) { return AttributeRef(meshes, domain, a); }) | std::ranges::to<std::vector>();
}

void RecordElements(mtl::ComputeChain &chain, const Drivers &drivers, const MeshStore &meshes, uint32_t id, Domain domain, const Compiled &compiled, SlotOffset values, std::span<const OpAttributeRef> attributes, std::span<const OpImageTexture> images, std::span<const NamedAttributeRef> outputs, float frame, float time) {
    OpElementsJob job{.Call = CallOf(meshes, id, domain, compiled, values, frame, time), .OutputCount = uint32_t(outputs.size())};
    for (size_t o = 0; o < outputs.size(); ++o) job.Outputs[o] = {outputs[o], *StorageOf(compiled.Program->Outputs[o])};
    GatherDriver(chain, drivers.Elements, job, attributes, images, job.Call.Blocks.Count * MeshElementBlockSize);
}

void RecordMasks(mtl::ComputeChain &chain, const Drivers &drivers, const MeshStore &meshes, uint32_t id, Domain domain, const Compiled &compiled, SlotOffset values, std::span<const OpAttributeRef> attributes, std::span<const OpImageTexture> images, SlotOffset masks, float frame, float time) {
    const OpMasksJob job{.Call = CallOf(meshes, id, domain, compiled, values, frame, time), .Masks = masks};
    GatherDriver(chain, drivers.Masks, job, attributes, images, job.Call.Blocks.Count * MeshElementBlockSize);
}

PositionProgram PositionInput(const Drivers &drivers, const MeshStore &meshes, uint32_t id, const Compiled &compiled, SlotOffset values, std::vector<OpAttributeRef> attributes, std::vector<OpImageTexture> images, float frame, float time) {
    return {&drivers.Positions, CallOf(meshes, id, Domain::Vertex, compiled, values, frame, time), std::move(attributes), std::move(images)};
}

Range RecordPoint(mtl::ComputeChain &chain, const Drivers &drivers, const Compiled &compiled, SlotOffset values, std::span<const OpImageTexture> images, float frame, float time) {
    uint32_t words = 0;
    for (const auto type : compiled.Program->Outputs) words += mx::Words(type);
    return RecordPoints(chain, drivers, {.Index = *compiled.Index, .Needs = compiled.Program->Needs, .Values = values}, images, 0u, words, 1u, frame, time);
}
Range RecordPoints(mtl::ComputeChain &chain, const Drivers &drivers, OpProgramRef program, std::span<const OpImageTexture> images, uint32_t attributes, uint32_t words, uint32_t points, float frame, float time) {
    const auto result = chain.Scratch.Allocate(points * words);
    program.Images = UploadTable(chain, images);
    const OpPointPushConstants pc{
        .Program = program,
        .Result = {chain.Scratch.Buffer.Slot, result.Offset},
        .Frame = frame,
        .Time = time,
        .Attributes = attributes,
        .Words = words,
    };
    chain.Threads(drivers.Point, pc, points);
    return result;
}

void RecordTexels(mtl::ComputeChain &chain, Drivers &drivers, const MeshStore &meshes, uint32_t id, const Compiled &compiled, SlotOffset values, std::span<const OpAttributeRef> attributes, std::span<const OpImageTexture> images, BakeJob cover, SlotOffset output, float frame, float time) {
    cover.Call = CallOf(meshes, id, Domain::Texel, compiled, values, frame, time);
    Write(cover, output, mx::Words(compiled.Program->Outputs.front()));
    GatherDriver(chain, Registered(drivers, drivers.Texels, MeshPass::OpTexels), cover, attributes, images, cover.Width * cover.Height);
}
void RecordViewSurface(mtl::ComputeChain &chain, const MeshPipelines &pipelines, BakeJob cover, bool normals, SlotOffset output) {
    cover.Call.Program.Needs = OpNeedsNormal;
    cover.StoresDepths = !normals;
    Write(cover, output, normals ? 4u : 1u);
    mtl::GatherPass(chain, pipelines[MeshPass::BakeViewSurface], cover, cover.Width * cover.Height);
}

bool ReadsOneLayout(const Program &program) {
    const auto &attributes = program.Attributes;
    return std::ranges::all_of(attributes, [&](const Attribute &a) { return a.Type == mx::Type::Vector2 && !a.Source && a.Name == attributes.front().Name; });
}

void RecordGrid(mtl::ComputeChain &chain, Drivers &drivers, const Compiled &compiled, SlotOffset values, std::span<const OpImageTexture> images, UvGrid grid, SlotOffset output, float frame, float time) {
    const auto components = mx::Words(compiled.Program->Outputs.front());
    // The grid holds the coordinates every attribute names.
    const std::vector<OpAttributeRef> coordinates(compiled.Program->Attributes.size(), {GridCoordinates});
    const OpGridPushConstants pc{
        .Program = {.Index = *compiled.Index, .Needs = compiled.Program->Needs, .Values = values, .Attributes = UploadTable(chain, std::span{coordinates}), .Images = UploadTable(chain, images)},
        .Output = output,
        .Frame = frame,
        .Time = time,
        .Width = grid.Width,
        .Height = grid.Height,
        .Apron = grid.Apron,
        .Components = components,
        .Stride = TexelStride(components),
        .Tile = grid.Tile,
    };
    chain.Threads(Registered(drivers, drivers.Grid, MeshPass::OpGrid), pc, GridTexels(grid));
}

void RecordVoxels(mtl::ComputeChain &chain, Drivers &drivers, const VolumeStore &store, std::span<const std::optional<GridSource>> reads, std::span<const OpImageTexture> images, const numeric::Matrix4 &object_from_voxel, OpVoxelsPushConstants pc) {
    std::vector<VolumeRead> grids;
    for (const auto &read : reads) {
        if (!read) pc.Missing |= 1u << grids.size();
        grids.push_back(ReadOf(read.value_or(GridSource{}), object_from_voxel));
    }
    pc.Program.Images = UploadTable(chain, images);
    pc.Reads = UploadTable(chain, std::span<const VolumeRead>{grids});
    pc.Store = BuffersOf(store);
    pc.ObjectFromVoxel = ToAffine(object_from_voxel);
    pc.Attributes = uint32_t(reads.size());
    chain.Threads(Registered(drivers, drivers.Voxels, MeshPass::OpVoxels), pc, (pc.BrickCount << 3u * VolumeBrickLog2) + pc.TileCount);
}

void RecordBlur(mtl::ComputeChain &chain, const MeshPipelines &pipelines, UvGrid grid, SlotOffset texels, uint32_t stride, float size, bool gaussian, SlotOffset output) {
    const auto rows_height = grid.Height + 2u * grid.Apron;
    // Retain the vertical margin through the row pass for the subsequent column pass.
    const SlotOffset rows{chain.Scratch.Buffer.Slot, TakeScratch(chain, uint64_t(grid.Width) * rows_height * stride).Offset};
    const ImageFilterPushConstants along_rows{
        .Input = texels,
        .Output = rows,
        .InWidth = grid.Width + 2u * grid.Apron,
        .InHeight = rows_height,
        .OutWidth = grid.Width,
        .OutHeight = rows_height,
        .Offset = grid.Apron,
        .Stride = stride,
        .Gaussian = gaussian,
        .Width = size * float(grid.Width),
    };
    chain.Threads(pipelines[MeshPass::BlurRows], along_rows, grid.Width * rows_height);
    const ImageFilterPushConstants along_columns{
        .Input = rows,
        .Output = output,
        .InWidth = grid.Width,
        .InHeight = rows_height,
        .OutWidth = grid.Width,
        .OutHeight = grid.Height,
        .Offset = grid.Apron,
        .Stride = stride,
        .Gaussian = gaussian,
        .Width = size * float(grid.Height),
    };
    chain.Threads(pipelines[MeshPass::BlurColumns], along_columns, grid.Width * grid.Height);
}
} // namespace ops
