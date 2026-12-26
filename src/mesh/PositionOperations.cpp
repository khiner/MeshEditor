#include "mesh/PositionOperations.h"
#include "Profile.h"
#include "TransformMath.h"
#include "gpu/FaceAttributeEditPushConstants.h"
#include "gpu/SplatTransform.h"
#include "mesh/EdgeChains.h"
#include "mesh/EdgeSlide.h"
#include "mesh/Flatten.h"
#include "mesh/MeshPipelines.h"
#include "mesh/MeshStore.h"
#include "mesh/Neighborhood.h"
#include "mesh/SnapSymmetry.h"
#include "metal/Dispatch.h"
#include "render/ElementWorkOps.h"

namespace {
bool ValidPlane(quat orientation, vec3 center, float roll) {
    const float norm = orientation.x * orientation.x + orientation.y * orientation.y + orientation.z * orientation.z + orientation.w * orientation.w;
    return norm > 0.f && std::isfinite(norm) && Finite(center) && std::isfinite(roll);
}

// Turn and stretch the splats in `runs` with their positions.
void TransformSplats(MeshStore &meshes, const MeshPipelines &pipelines, mtl::ComputeChain &chain, uint32_t id, const PositionTransform &transform, const mat3 &frame, SlotOffset mask, std::span<const Range> runs) {
    const auto n = transform.Mirror;
    const mat3 mirror{vec3{1, 0, 0} - 2.f * n.x * n, vec3{0, 1, 0} - 2.f * n.y * n, vec3{0, 0, 1} - 2.f * n.z * n};
    const auto rotation = ToMat3(Normalize(transform.Delta.R));
    const auto map = [&](vec3 s) { return Inverse(frame) * mat3{rotation[0] * s.x, rotation[1] * s.y, rotation[2] * s.z} * mirror * frame; };
    const auto s = transform.Delta.S;
    const bool rigid = transform.Delta.R == quat{1, 0, 0, 0} && n == vec3{};
    if (rigid && s == vec3{1.f}) return;
    SplatTransformJob job{.Splats = meshes.Splats(id), .Mask = mask, .Linear = map(s)};
    // An even scale keeps every direction.
    if (rigid && s.x == s.y && s.y == s.z && s.x > 0.f) job.Splats.HarmonicCount = 0u;
    else job.Turn = OrthogonalPart(map({std::copysign(1.f, s.x), std::copysign(1.f, s.y), std::copysign(1.f, s.z)}));
    std::vector<std::string> names{std::string{RotationName}, std::string{ScaleName}};
    for (uint32_t k = 1u; k < job.Splats.HarmonicCount; ++k) names.push_back(HarmonicName(k));
    for (const auto &name : names) {
        const auto attribute = meshes.FindAttribute(id, name);
        for (const auto run : runs) meshes.CaptureAttributeWrite(attribute, run);
    }
    const auto jobs = runs | std::views::transform([&](Range run) {
                          auto part = job;
                          part.First = run.Offset, part.Count = run.Count;
                          return part;
                      }) |
        std::ranges::to<std::vector>();
    mtl::GatherPass(chain, pipelines[MeshPass::TransformSplats], std::span{jobs}, &SplatTransformJob::Count);
}
} // namespace

std::vector<uint32_t> CycledAttributes(const MeshStore &meshes, uint32_t id, bool colors, std::string_view uv_map) {
    std::vector<uint32_t> attributes{colors ? meshes.FindCornerAttribute(id, ColorName, AttributeType::Vec3) : meshes.FindTexcoords(id, uv_map)};
    if (colors) attributes.push_back(meshes.FindCornerAttribute(id, OpacityName, AttributeType::Float));
    std::erase(attributes, InvalidOffset);
    return attributes;
}

std::optional<FaceAttributeOperationChange> EncodeFaceAttributeOperation(MeshStore &meshes, MeshPipelines &pipelines, mtl::ComputeChain &chain, const PositionOperationTarget &target, bool colors, std::string_view uv_map, uint32_t operation) {
    if (operation > 2u) return {};
    const auto id = target.StoreId;
    const SelectedHandles selection{meshes, id, target.Selection, Element::Face};
    const auto &a = meshes.Arenas();
    const auto &record = meshes.Get(id);
    const auto attributes = CycledAttributes(meshes, id, colors, uv_map);
    if (attributes.empty()) return {};
    const auto tangents = colors ? InvalidOffset : meshes.FindTangents(id);
    const auto &faces = selection->Faces;
    uint32_t incidence = 0u;
    for (const auto f : faces) {
        const auto range = a.FaceRanges.Get({a.FaceTriangles.Base(record.FaceData) + f, 1u})[0];
        const Range corners{range.x, range.y - range.x};
        for (const auto attribute : attributes) meshes.CaptureAttributeWrite(attribute, corners);
        if (tangents != InvalidOffset) meshes.CaptureAttributeWrite(tangents, corners);
        incidence += corners.Count;
    }
    if (faces.empty()) return {};
    const FaceAttributeOperationChange change{{.Work = SeedElementWorkHandles(chain.Scratch, a.FaceTriangles.HandleBound(record.FaceData), faces), .Count = uint32_t(faces.size()), .Incidence = incidence}};
    for (const auto attribute : attributes) {
        const FaceAttributeEditPushConstants pc{
            .Connectivity = meshes.GetConnectivityRef(id),
            .Faces = change.Faces.Work,
            .Attribute = meshes.AttributeRef(attribute),
            .Tangents = tangents == InvalidOffset ? NamedAttributeRef{} : meshes.AttributeRef(tangents),
            .Components = AttributeComponents(meshes.GetAttribute(attribute).Type),
            .Count = change.Faces.Count,
            .Operation = operation,
        };
        chain.Threads(pipelines[MeshPass::EditFaceAttribute], pc, pc.Count);
    }
    profile::RecordCounter("AttributeEditFaces", change.Faces.Count);
    profile::RecordCounter("AttributeEditCorners", incidence);
    return change;
}

bool PlansFromMesh(PositionEditOp operation, const PositionOperationOptions &options) {
    return options.EdgeSlide || options.SnapSymmetry || operation == PositionEditOp::Planar || operation == PositionEditOp::RelaxEdgeLoops || operation == PositionEditOp::SpaceEvenly || operation == PositionEditOp::Copy;
}

struct PlanarFaces {
    std::vector<uint32_t> Faces, Vertices;
};
struct PositionPlan {
    std::variant<FlattenPlan, PlanarFaces, EdgeChainPlan, std::vector<SymmetrySnapVertex>, std::vector<EdgeSlideDirections>> Plan;
};

void RecordPositionPlan(const MeshStore &meshes, const MeshPipelines &pipelines, mtl::ComputeChain &chain, const PositionOperationTarget &target, PositionEditOp operation, const PositionOperationOptions &options, std::function<void(std::shared_ptr<const PositionPlan>)> then) {
    const auto id = target.StoreId;
    const Mesh mesh{meshes, id};
    const SelectionSource every{target.Every ? AllHandles(mesh) : GeometrySelection{}};
    const SelectedHandles selected{meshes, id, target.Every ? every : target.Selection}, excluded{meshes, id, target.Excluded};
    const auto &selection = *selected;
    if (operation == PositionEditOp::Planar) {
        return RecordFaceCorners(meshes, pipelines, chain, id, selection.Faces, [faces = selection.Faces, then = std::move(then)](Gathered<FaceCorner> corners) {
            PlanarFaces planar;
            for (uint32_t i = 0u; i < faces.size(); ++i) {
                if (corners.Of(i).size() <= 3u) continue;
                planar.Faces.push_back(faces[i]);
                for (const auto &corner : corners.Of(i)) planar.Vertices.push_back(corner.Vertex);
            }
            SortUnique(planar.Vertices);
            then(std::make_shared<const PositionPlan>(PositionPlan{std::move(planar)}));
        });
    }
    if (operation == PositionEditOp::RelaxEdgeLoops || operation == PositionEditOp::SpaceEvenly) {
        return RecordPlanSelectedEdgeChains(meshes, pipelines, chain, id, selection, operation == PositionEditOp::RelaxEdgeLoops, [then = std::move(then)](EdgeChainPlan plan) { then(std::make_shared<const PositionPlan>(PositionPlan{std::move(plan)})); });
    }
    if (options.Circle) return RecordPlanCircularize(meshes, pipelines, chain, id, selection, *excluded, [then = std::move(then)](EdgeChainPlan plan) { then(std::make_shared<const PositionPlan>(PositionPlan{std::move(plan)})); });
    if (options.Curve) {
        return RecordLocalMesh(meshes, pipelines, chain, id, HandleList(mesh.vertices()), [selection, excluded = *excluded, extend = options.Curve->Extend, then = std::move(then)](LocalMesh local) {
            then(std::make_shared<const PositionPlan>(PositionPlan{PlanCurveBetweenSelected(local, selection, excluded, extend)}));
        });
    }
    if (options.SnapSymmetry) return RecordPlanSymmetrySnap(meshes, pipelines, chain, id, selection, std::countr_zero(options.Axes), options.SnapSymmetry->Threshold, options.SnapSymmetry->Center, [then = std::move(then)](std::vector<SymmetrySnapVertex> pairs) { then(std::make_shared<const PositionPlan>(PositionPlan{std::move(pairs)})); });
    if (options.EdgeSlide) {
        const auto &vertices = selection.Vertices;
        const auto reference = std::ranges::binary_search(vertices, target.Reference) ? target.Reference : vertices.empty() ? InvalidOffset :
                                                                                                                              vertices.front();
        return RecordLocalMesh(meshes, pipelines, chain, id, vertices, [&meshes, id, selection, direction = Conjugate(RotationOf(target.World)) * Normalize(options.EdgeSlide->Direction), scale = AxisScale(target.World), reference, then = std::move(then)](LocalMesh local) {
            then(std::make_shared<const PositionPlan>(PositionPlan{PlanEdgeSlide(Mesh{meshes, id}, local, selection, direction, scale, reference)}));
        });
    }
    RecordPlanFlatten(meshes, pipelines, chain, id, selection, [then = std::move(then)](FlattenPlan plan) { then(std::make_shared<const PositionPlan>(PositionPlan{std::move(plan)})); });
}

namespace {
std::shared_ptr<const PositionPlan> PlanPositions(const MeshStore &meshes, const MeshPipelines &pipelines, const PositionOperationTarget &target, PositionEditOp operation, const PositionOperationOptions &options) {
    return mtl::Drained<std::shared_ptr<const PositionPlan>>(meshes.BufferContext(), [&](mtl::ComputeChain &chain, auto then) { RecordPositionPlan(meshes, pipelines, chain, target, operation, options, std::move(then)); });
}
} // namespace

std::optional<PositionOperationChange> EncodePositionOperations(MeshStore &meshes, MeshPipelines &pipelines, mtl::ComputeChain &chain, const PositionOperationTarget &target, PositionEditOp operation, float factor, uint32_t repeat, const PositionOperationOptions &options, const PositionPlan *plan) {
    const auto &[axes, requested_flags, direction, gradient, center, warp, bend, randomize, slide, edge_slide, symmetry, curve, circle, transform, placement, input, destination, sphere_radius] = options;
    uint32_t flags = requested_flags;
    const auto *program = std::get_if<PositionProgram>(&input);
    if (!repeat || axes > 7u || uint32_t(operation) > uint32_t(PositionEditOp::Place)) return {};
    if (bool(warp) != (operation == PositionEditOp::Warp) || bool(bend) != (operation == PositionEditOp::Bend) ||
        bool(randomize) != (operation == PositionEditOp::Randomize) || bool(slide) != (operation == PositionEditOp::VertexSlide) ||
        bool(edge_slide) != (operation == PositionEditOp::EdgeSlide) || bool(symmetry) != (operation == PositionEditOp::SnapSymmetry) ||
        bool(transform) != (operation == PositionEditOp::Transform) || bool(placement) != (operation == PositionEditOp::Place) || (operation == PositionEditOp::Attribute && std::holds_alternative<std::monostate>(input)) || ((curve || circle) && operation != PositionEditOp::Copy) || (curve && circle)) return {};
    if (!Finite(center) || !Finite(direction) || !Finite(gradient)) return {};
    if (warp && (!ValidPlane(warp->Orientation, warp->Center, warp->OffsetAngle) || (!warp->AutoRange && (!std::isfinite(warp->Min) || !std::isfinite(warp->Max) || warp->Min == warp->Max)))) return {};
    if (bend && (!ValidPlane(bend->Orientation, bend->Center, bend->OffsetAngle) || !std::isfinite(bend->Radius) || bend->Radius == 0.f)) return {};
    if (randomize && (!std::isfinite(randomize->Uniform) || !std::isfinite(randomize->Normal))) return {};
    for (const auto &parameters : {slide, edge_slide}) {
        if (!parameters) continue;
        if (!(Length(parameters->Direction) > 0.f) || !std::isfinite(Length(parameters->Direction))) return {};
        flags = (flags & ~(PositionEditSlideEven | PositionEditSlideFlipped)) |
            (parameters->Even ? PositionEditSlideEven : 0u) | (parameters->Flipped ? PositionEditSlideFlipped : 0u);
    }
    if (circle && (!std::isfinite(circle->Radius) || !std::isfinite(circle->Angle))) return {};
    if (symmetry && (!std::has_single_bit(axes) || !std::isfinite(symmetry->Threshold) || symmetry->Threshold <= 0.f)) return {};
    if (transform && (!Finite(transform->Delta.P) || !Finite(transform->Delta.S) || !Finite(transform->Pivot) || !ValidPlane(transform->Delta.R, {}, 0.f))) return {};
    const auto id = target.StoreId;
    const auto own = !plan && PlansFromMesh(operation, options) ? PlanPositions(meshes, pipelines, target, operation, options) : nullptr;
    if (own) plan = own.get();
    if (warp) flags = (flags & ~PositionEditWarpAutoRange) | (warp->AutoRange ? PositionEditWarpAutoRange : 0u);
    // The second scalar can move vertices even with zero factor.
    const bool zero_moves = symmetry || warp || (placement && placement->SecondFactor != 0.f) || (slide && slide->Even && slide->Flipped) || (edge_slide && edge_slide->Even);
    if (!axes || (!zero_moves && factor == 0.f) || !std::isfinite(factor)) return {};
    const bool planar = operation == PositionEditOp::Planar;
    const bool ordered_chains = curve || circle;
    const bool flatten = operation == PositionEditOp::Copy && !ordered_chains;
    const bool flatten_direction = flatten && (flags & PositionEditFlattenDirection);
    const bool relax = operation == PositionEditOp::RelaxEdgeLoops;
    const bool edge_chains = relax || operation == PositionEditOp::SpaceEvenly;
    const bool sphere = operation == PositionEditOp::ToSphere;
    const auto gather = edge_chains ? (relax ? MeshPass::RelaxEdgeLoopsGather : MeshPass::SpaceEvenlyGather) : MeshPass::PositionVerticesGather;
    const bool centered = sphere || operation == PositionEditOp::PushPull || operation == PositionEditOp::Shear;
    const bool transformed = centered || warp || bend || slide || edge_slide || flatten_direction || transform;
    // Use a GPU handle list for all-vertex edits without host planning.
    const bool listed = !target.Every || slide || edge_slide || symmetry || planar || edge_chains || operation == PositionEditOp::Copy;
    const SelectionSource every{target.Every && listed ? AllHandles(Mesh{meshes, id}) : GeometrySelection{}};
    const auto shape = meshes.Points(id);
    const bool point_transform = transform && listed && shape;
    const SelectedHandles selection{meshes, id, target.Every || point_transform ? every : target.Selection, operation == PositionEditOp::ShrinkFatten ? Element::None : Element::Vertex};
    const auto &vertex_arena = meshes.Arenas().Vertices;
    const auto vertex_set = meshes.Get(id).Vertices;
    if (slide && !(flags & PositionEditSlideUnclamped)) factor = std::clamp(factor, 0.f, 1.f);
    else if (edge_slide && !(flags & PositionEditSlideUnclamped)) factor = std::clamp(factor, -1.f, 1.f);
    else if (transform || operation == PositionEditOp::Attribute || sphere || symmetry || flatten || ordered_chains || operation == PositionEditOp::SpaceEvenly) factor = std::clamp(factor, 0.f, 1.f);
    else if (planar || operation == PositionEditOp::Smooth) factor = std::clamp(factor, -10.f, 10.f);
    if (!zero_moves && factor == 0.f) return {};
    vec3 plane_x{}, plane_y{}, plane_center{};
    float bend_pivot = 0.f;
    if (transformed && (!Finite(target.World.P) || !Invertible(target.World))) return {};
    if (warp || bend) {
        const auto rotation = Normalize(warp ? warp->Orientation : bend->Orientation);
        const auto right = rotation * vec3{1, 0, 0}, up = rotation * vec3{0, 1, 0};
        const float roll = warp ? warp->OffsetAngle : bend->OffsetAngle;
        const float c = std::cos(roll), s = std::sin(roll);
        plane_x = c * right - s * up;
        plane_y = s * right + c * up;
        plane_center = warp ? warp->Center : bend->Center;
        if (bend) {
            // Equivalent to Blender's shell_angle_to_dist, with a stable small-angle denominator and saturation past a quarter turn.
            const float angle = std::abs(factor);
            const float shell = angle >= std::numbers::pi_v<float> * .5f ? 1.f : 1.f / std::sin(angle);
            bend_pivot = -std::copysign(1.f, factor) * bend->Radius * shell;
            if (!std::isfinite(bend_pivot)) return {};
        }
    }
    const bool statistics = (sphere && !sphere_radius) || (warp && warp->AutoRange);

    // Work on selected blocks and the two-control halo needed by Bezier partners.
    // The gather pass resolves exact handle ownership from the original mask.
    std::vector<uint32_t> blocks;
    SlotOffset point_mask;
    uint64_t selected_count = listed ? selection->Vertices.size() : vertex_set.Count;
    if (point_transform) {
        std::span<const SelectionBlock> masks;
        if (auto geometry = std::get_if<GeometryMasks>(&target.Selection)) {
            const auto m = geometry->Vertices;
            const auto start = m.First;
            masks = m.Arena->Get({start, TileCount(shape->Controls, MeshElementBlockSize)});
            point_mask = {m.Arena->Buffer.Slot, start * MeshElementBlockWords};
        } else {
            auto run = chain.Scratch.Allocate(TileCount(shape->Controls, MeshElementBlockSize) * MeshElementBlockWords);
            auto bits = chain.Scratch.GetMutable(run);
            for (auto v : std::get<GeometrySelection>(target.Selection).Vertices) bits[v / 32] |= 1u << (v % 32);
            masks = {reinterpret_cast<const SelectionBlock *>(bits.data()), run.Count / MeshElementBlockWords};
            point_mask = {chain.Scratch.Buffer.Slot, run.Offset};
        }
        SelectedPointBlocks(blocks, shape, masks, shape->Basis == PointBasis::Bezier);
        if (blocks.empty()) return {};
        selected_count = (blocks.size() - 1) * MeshElementBlockSize + std::min(MeshElementBlockSize, shape->Controls - blocks.back() * MeshElementBlockSize);
    }
    const uint32_t reduction_blocks = statistics ? TileCount(selected_count, TileElements) : 0u;
    if (!planar) {
        // Symmetry can also move an unselected partner for each selected vertex.
        const uint32_t vertex_words = edge_slide || symmetry ? 10u : 4u;
        const uint32_t parameter_words = transform ? sizeof(TransformPositionParameters) / sizeof(uint32_t) : warp || bend ? 18u :
            randomize                                                                                                      ? 3u :
            slide                                                                                                          ? 8u :
            edge_slide                                                                                                     ? 1u :
                                                                                                                             0u;
        const uint64_t table_words = program ? (program->Attributes.size() * sizeof(OpAttributeRef) + program->Images.size() * sizeof(OpImageTexture)) / sizeof(uint32_t) + alignof(OpImageTexture) / sizeof(uint32_t) : 0u;
        chain.Scratch.ReserveAdditional(vertex_words * selected_count + blocks.size() + 4ull * reduction_blocks + 1u + parameter_words + table_words);
    }
    const auto partials = chain.Scratch.Allocate(2u * reduction_blocks);
    const Mesh mesh{meshes, id};
    const auto face_bound = meshes.Arenas().FaceTriangles.HandleBound(meshes.Get(id).FaceData);
    VertexPositionEditPushConstants pc{
        .Connectivity = meshes.GetConnectivityRef(id),
        .VertexSlot = meshes.Slots().Vertices,
        .Axes = axes,
        .Factor = factor,
        .FaceNormalSlot = meshes.Arenas().BaseFaceNormals.Buffer.Slot,
        .VertexNormalSlot = meshes.Arenas().BaseVertexNormals.Buffer.Slot,
        .Flags = flags,
        .Operation = operation,
    };
    if (destination) {
        const auto &record = meshes.Get(id);
        const auto *layer = FindLayer(record.Shapes, destination);
        if (!layer) return {};
        pc.Shape = {meshes.Arenas().Morph.Ref(record.Morph), layer->Layer, record.MorphTargetCount};
    }
    if (const auto *attribute = std::get_if<NamedAttributeRef>(&input)) pc.Input = *attribute;
    if (placement) {
        pc.Input = placement->First;
        pc.SecondInput = placement->Second;
        pc.SecondFactor = placement->SecondFactor;
    }
    if (!planar && operation == PositionEditOp::ShrinkFatten) pc.Faces = listed ? SeedElementWorkHandles(chain.Scratch, face_bound, selection->Faces) : ElementWork{.Count = face_bound};
    std::vector<Range> batches;
    const auto world = transformed ? target.World : Affine{};
    const auto inverse = Inverse(world.Linear);
    const auto local_direction = [&](vec3 direction) { return inverse * direction; };
    if (flatten_direction) {
        pc.Direction = local_direction(direction);
        const float length = Length(pc.Direction);
        if (!(length > 0.f) || !std::isfinite(length)) return {};
        pc.Direction /= length;
    }
    if (centered) {
        pc.Center = local_direction(center - world.P);
        pc.Direction = local_direction(direction);
        pc.Gradient = Transpose(world.Linear) * gradient;
    }
    if (warp || bend) {
        const PositionPlane plane{Transpose(world.Linear) * plane_x, Transpose(world.Linear) * plane_y, local_direction(plane_x), local_direction(plane_y), {Dot(world.P - plane_center, plane_x), Dot(world.P - plane_center, plane_y)}};
        if (warp) pc.Parameters = chain.Upload(BytesOf(WarpParameters{plane, std::min(warp->Min, warp->Max), std::max(warp->Min, warp->Max)}));
        else pc.Parameters = chain.Upload(BytesOf(BendParameters{plane, bend->Radius, bend_pivot}));
    }
    if (randomize) pc.Parameters = chain.Upload(BytesOf(RandomizeParameters{std::clamp(randomize->Uniform, 0.f, 1.f), std::clamp(randomize->Normal, 0.f, 1.f), randomize->Seed}));
    if (slide || edge_slide) {
        const auto &selected = selection->Vertices;
        uint32_t reference = selected.empty() ? InvalidOffset : selected.front();
        if (std::ranges::binary_search(selected, target.Reference)) reference = target.Reference;
        if (edge_slide) {
            const auto &directions = std::get<std::vector<EdgeSlideDirections>>(plan->Plan);
            if (directions.empty()) return {};
            pc.Parameters = chain.Upload(BytesOf(directions));
            if (edge_slide->Even) {
                const auto &ref = directions[std::ranges::lower_bound(selected, reference) - selected.begin()];
                pc.ReductionResult = chain.Upload(BytesOf(Length(ref.Positive - ref.Negative)));
            }
        } else {
            const VertexSlideParameters parameters{Conjugate(RotationOf(world)) * Normalize(slide->Direction), AxisScale(world), reference};
            pc.Parameters = chain.Upload(BytesOf(parameters));
            if (slide->Even) pc.ReductionResult = {chain.Scratch.Buffer.Slot, chain.Scratch.Allocate(1u).Offset};
        }
    }
    std::vector<uint32_t> vertices;
    if (flatten) {
        auto flattened = std::get<FlattenPlan>(plan->Plan);
        if (flattened.Vertices.empty()) return {};
        chain.Scratch.ReserveAdditional(flattened.Words.size() + flattened.Groups.size() + 4ull * flattened.Vertices.size());
        // Index packed Flatten groups in Parameters by offsets in Planes.
        pc.Parameters = chain.Upload(BytesOf(flattened.Words));
        pc.Planes = chain.Upload(BytesOf(flattened.Groups));
        pc.PlaneCount = uint32_t(flattened.Groups.size());
        batches = std::move(flattened.Batches);
        vertices = std::move(flattened.Vertices);
    } else if (planar) {
        const auto &[faces, face_vertices] = std::get<PlanarFaces>(plan->Plan);
        if (faces.empty()) return {};
        pc.Faces = SeedElementWorkHandles(chain.Scratch, face_bound, faces);
        pc.PlaneCount = uint32_t(faces.size());
        pc.Planes = {chain.Scratch.Buffer.Slot, chain.Scratch.Allocate(4u * pc.PlaneCount).Offset};
        vertices = face_vertices;
    } else if (edge_chains || ordered_chains) {
        auto chains = std::get<EdgeChainPlan>(plan->Plan);
        if (chains.Outputs.empty()) return {};
        const uint32_t stride = circle ? 0u : curve ? 7u :
            relax                                   ? 10u :
                                                      6u;
        const uint32_t extra = circle ? 0u : curve ? 2u :
                                                     1u;
        chain.Scratch.ReserveAdditional(uint64_t(stride + 1u) * chains.Inputs.size() + (sizeof(EdgeChain) / sizeof(uint32_t) + extra) * chains.Chains.size() + 4ull * chains.Outputs.size() + chains.Phases.size());
        const auto inputs = chain.Scratch.Allocate(chains.Inputs);
        const auto phases = chain.Scratch.Allocate(chains.Phases);
        const auto work = chain.Scratch.Allocate(stride * uint32_t(chains.Inputs.size()) + extra * uint32_t(chains.Chains.size()));
        uint32_t work_offset = work.Offset;
        for (auto &descriptor : chains.Chains) {
            descriptor.WorkOffset = work_offset;
            work_offset += stride * descriptor.Count + extra;
            descriptor.InputOffset += inputs.Offset;
            if (relax || curve) descriptor.PhaseOffset += phases.Offset;
        }
        pc.Parameters = chain.Upload(BytesOf(chains.Chains));
        pc.ChainCount = uint32_t(chains.Chains.size());
        if (ordered_chains) batches = std::move(chains.Batches);
        if (circle) pc.Direction = {circle->Radius, circle->Angle, 0.f};
        vertices = std::move(chains.Outputs);
    } else if (symmetry) {
        const auto &pairs = std::get<std::vector<SymmetrySnapVertex>>(plan->Plan);
        if (pairs.empty()) return {};
        std::vector<uint32_t> partners;
        for (const auto [v, partner] : pairs) {
            vertices.push_back(v);
            partners.push_back(partner);
        }
        pc.Parameters = {chain.Scratch.Buffer.Slot, chain.Scratch.Allocate(partners).Offset};
    } else if (listed) {
        vertices = selection->Vertices;
    }
    if (transform) {
        auto frame = target.World;
        auto delta = transform->Delta;
        delta.R = Normalize(delta.R);
        TransformPositionParameters parameters{frame, delta, transform->Pivot, transform->Mirror};
        if (point_transform) {
            parameters.PointData = meshes.PointBinding(meshes.Get(id));
            parameters.Mask = point_mask;
            parameters.Blocks = chain.Upload(BytesOf(blocks));
            parameters.Align = transform->AlignHandles;
        }
        pc.Parameters = chain.Upload(BytesOf(parameters));
    }
    pc.Count = uint32_t(listed && !point_transform ? vertices.size() : selected_count);
    if (!pc.Count) return {};
    std::vector<Range> runs;
    if (point_transform) {
        pc.Handles = {chain.Scratch.Buffer.Slot, chain.Scratch.Allocate(pc.Count).Offset};
        ForEachIndexRun(blocks, [&](size_t i, size_t n) {
            auto first = blocks[i] * MeshElementBlockSize;
            runs.push_back({first, uint32_t(std::min<size_t>(n * MeshElementBlockSize, shape->Controls - first))});
        });
    } else if (listed) {
        pc.Handles = chain.Upload(BytesOf(vertices));
        // Sort handles only for history capture to preserve fitting order.
        if (edge_chains || ordered_chains) std::ranges::sort(vertices);
        ForEachIndexRun(vertices, [&](size_t first, size_t count) { runs.push_back({vertices[first], uint32_t(count)}); });
    } else {
        const auto blocks = BlocksOf(meshes, id, MeshStore::ElementDomain::Vertex);
        pc.Handles = {chain.Scratch.Buffer.Slot, chain.Scratch.Allocate(pc.Count).Offset};
        mtl::GatherPass(chain, pipelines[MeshPass::ListEditedVertices], EditedVerticesJob{.Blocks = blocks, .Handles = pc.Handles}, blocks.Count * MeshElementBlockSize, MeshElementBlockSize);
        runs = meshes.LiveVertexRanges(id, std::array{Range{0u, vertex_arena.HandleBound(vertex_set)}});
    }
    if (statistics) pc.ReductionBlocks = {chain.Scratch.Buffer.Slot, partials.Offset};
    pc.Positions = {chain.Scratch.Buffer.Slot, chain.Scratch.Allocate(3u * pc.Count).Offset};
    if (pc.Shape.Count) {
        for (const auto run : runs) meshes.Arenas().Morph.Capture(meshes.Get(id).Morph, run, pc.Shape.Count);
    } else
        for (const auto run : runs) vertex_arena.Buffer.CaptureWrite(uint64_t(vertex_arena.Base(vertex_set) + run.Offset) * sizeof(Vertex), uint64_t(run.Count) * sizeof(Vertex));
    if (transform && !destination && meshes.HasSplats(id)) TransformSplats(meshes, pipelines, chain, id, *transform, target.World.Linear, point_mask, runs);
    PositionOperationChange change{std::move(vertices), std::move(runs), !listed || point_transform};
    profile::RecordCounter("PositionEditVertices", pc.Count);
    profile::RecordCounter("PositionEditPlanes", pc.PlaneCount);
    profile::RecordCounter("CurveEditChains", ordered_chains && !batches.empty() ? pc.ChainCount : 0u);
    profile::RecordCounter("CurveEditBatches", ordered_chains ? batches.size() : 0u);
    if (statistics) {
        // Batch statistics reductions by level across edits.
        mtl::GatherPass(chain, pipelines[MeshPass::PositionStatisticsGather], pc, pc.Count);
        const auto reduce = [&](SlotOffset input, uint32_t count) {
            // Normalize even a single partial for Sphere and use final bounds directly for other single-group jobs.
            if (sphere || count > 1u) {
                do {
                    const uint32_t next = TileCount(count, TileElements);
                    const SlotOffset output{chain.Scratch.Buffer.Slot, chain.Scratch.Allocate(2u * next).Offset};
                    mtl::GatherPass(chain, pipelines[MeshPass::PositionStatisticsReduce], PositionReducePushConstants{.Input = input, .Output = output, .Count = count, .Scale = sphere && next == 1u ? 1.f / float(selected_count) : 1.f, .Bounds = !sphere}, count);
                    input = output;
                    count = next;
                } while (count > 1u);
            }
            return input;
        };
        pc.ReductionResult = reduce(pc.ReductionBlocks, reduction_blocks);
        profile::RecordCounter(sphere ? "PositionRadiusBlocks" : "PositionWarpBoundsBlocks", reduction_blocks);
    }
    if (sphere && sphere_radius) pc.ReductionResult = chain.Upload(BytesOf(*sphere_radius));
    if (planar) mtl::GatherPass(chain, pipelines[MeshPass::PlanarFacePlanes], pc, pc.PlaneCount);
    if (slide && slide->Even) chain.Threads(pipelines[MeshPass::VertexSlideReference], pc, 1u);
    const auto called = [&] {
        OpPositionsJob called{pc, program ? program->Call : OpCall{}};
        if (program && !program->Attributes.empty()) called.Call.Program.Attributes = chain.Upload(std::as_bytes(std::span{program->Attributes}));
        if (program && !program->Images.empty()) called.Call.Program.Images = chain.Upload(std::as_bytes(std::span{program->Images}), alignof(OpImageTexture));
        return called;
    }();
    const EditedVerticesJob written{.Handles = pc.Handles, .Positions = pc.Positions, .FirstVertex = pc.Connectivity.Bases.Vertices, .Count = pc.Count, .VertexSlot = pc.VertexSlot, .Shape = pc.Shape};
    for (uint32_t step = 0u; step < repeat; ++step) {
        if (program) mtl::GatherPass(chain, *program->Driver, called, pc.Count);
        else if (edge_chains) chain.Threads(pipelines[gather], pc, pc.ChainCount);
        else mtl::GatherPass(chain, pipelines[gather], pc, pc.Count);
        for (const auto batch : batches) {
            auto batch_pc = pc;
            if (flatten) {
                batch_pc.Planes.Offset += batch.Offset;
                mtl::GatherPass(chain, pipelines[MeshPass::FlattenGroups], std::span{&batch_pc, 1u}, std::array{batch.Count}, JobTileThreads);
            } else {
                batch_pc.Parameters.Offset += batch.Offset * uint32_t(sizeof(EdgeChain) / sizeof(uint32_t));
                batch_pc.ChainCount = batch.Count;
                chain.Threads(pipelines[circle ? MeshPass::Circularize : MeshPass::CurveBetweenSelected], batch_pc, batch_pc.ChainCount);
            }
        }
        mtl::GatherPass(chain, pipelines[MeshPass::WriteEditedPositions], written, pc.Count, EditedVerticesTile);
    }
    return change;
}
