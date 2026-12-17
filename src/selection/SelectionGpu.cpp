#include "SortUnique.h"
#include "graph/Graph.h"

#include "selection/SelectionGpu.h"
#include "selection/SelectionState.h"
#include "state/Registry.h"

#include "Profile.h"
#include "armature/ArmatureComponents.h"
#include "audio/SoundVertices.h"
#include "gpu/ObjectSelectionPushConstants.h"
#include "gpu/OverlayDispatch.h"
#include "gpu/PointEdit.h"
#include "gpu/SelectionElementPushConstants.h"
#include "gpu/VisibilitySelectionPushConstants.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshPipelines.h"
#include "mesh/MeshStore.h"
#include "metal/Dispatch.h"
#include "metal/PassChain.h"
#include "metal/RenderTarget.h"
#include "render/Encoding.h"
#include "render/GpuSceneState.h"
#include "render/ObjectGeometry.h"
#include "render/PickConstants.h"
#include "render/Pipelines.h"
#include "scene/Entity.h"
#include "selection/SelectionComponents.h"
#include "viewport/FrameState.h"
#include "viewport/InteractionComponents.h"

namespace {
bool ElementQuery(const state::Registry &r) {
    return r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit && !IsBoneEditMode(r);
}
} // namespace

bool SelectionThrough(const state::Registry &r, state::Entity viewport) {
    const auto &display = FrameDisplay(r, viewport);
    return ElementQuery(r) ? XRayFlag(display) : XRayActive(display);
}

uvec2 SelectionPixel(vec2 extent, vec2 fraction) {
    return Min(uvec2{std::lround(fraction.x * extent.x), std::lround(fraction.y * extent.y)}, Max(uvec2{extent.x, extent.y}, uvec2{1}) - uvec2{1});
}

std::optional<SelectionHit> PickObject(state::Registry &r, state::Entity viewport, uvec2 mouse_px, bool cycle) {
    const auto scale = r.Resources.get<const FrameState>().DisplayFramebufferScale;
    const auto radius = std::max(1u, uint32_t(std::lround(float(ObjectSelectRadiusPx) * std::max(scale.x, scale.y))));
    const bool bone_mode = r.get<const Interaction>(state::Document).Mode == InteractionMode::Pose || IsBoneEditMode(r);
    const auto active = bone_mode ? FindActiveBone(r) : FindActiveEntity(r);
    const auto hits = ResolveHits(r, RunObjectPick(r, viewport, mouse_px, radius), bone_mode);
    if (hits.empty()) return {};
    if (!cycle) return hits.front();
    const auto *bs = r.try_get<const BoneSelection>(active);
    const auto is_active = [&](const SelectionHit &h) {
        if (const auto *placement = std::get_if<PlacementHit>(&h)) {
            const auto *selection = r.try_get<const PlacementSelection>(placement->Entity.Value);
            return selection && selection->Active == placement->Placement;
        }
        return HitEntity(h) == active && (!HitPart(h) || (bs && bs->Has(*HitPart(h))));
    };
    auto it = std::ranges::find_if(hits, is_active);
    return it != hits.end() && ++it != hits.end() ? *it : hits.front();
}

namespace {
struct SelectionRequest {
    state::Entity MeshEntity;
    EditSelectionOperation Operation;
    std::span<const uint32_t> List{};
};

// `picked` is an arena address, and `query` merges the pending box query.
void ApplySelection(state::Registry &, std::span<const SelectionRequest>, Element, std::optional<ElementAddress> picked = {}, bool query = false);
std::vector<SelectionRequest> SelectionRequests(std::span<const ElementRange> ranges, EditSelectionOperation operation) {
    std::vector<SelectionRequest> requests;
    requests.reserve(ranges.size());
    for (const auto &range : ranges) requests.push_back({range.MeshEntity, operation});
    return requests;
}

mtl::Completion SubmitAndWait(const mtl::Context &ctx, mtl::Command &&command) {
    const profile::CpuScope scope{"SelectionSubmit"};
    const auto serial = ctx.Commit(std::move(command));
    const profile::CpuScope wait_scope{"SelectionWait"};
    auto completion = ctx.Wait(serial);
    if (!completion.Error.empty()) throw std::runtime_error("GPU selection command failed: " + completion.Error);
    return completion;
}

void SubmitSelectionPasses(state::Registry &r, auto &&record) {
    const mtl::AutoreleaseScope native_scope;
    const auto &ctx = r.Resources.get<const mtl::Context>();
    auto command = ctx.Begin();
    { // The final pass ends before submission.
        const struct RecordingScope {
            RecordingScope() { profile::BeginRecording(); }
            ~RecordingScope() { profile::EndRecording(); }
        } recording;
        mtl::PassChain chain{command, profile::RecordingTimer()};
        record(chain);
    }
    profile::Resolve(SubmitAndWait(ctx, std::move(command)));
}

struct ElementPickTarget {
    uvec2 Px;
    uint32_t RadiusSq;
};

std::optional<PixelRect> ClampedRect(uvec2 lo, uvec2 hi, mtl::Extent2D target) {
    const auto limit = std::bit_cast<uvec2>(target);
    lo = Min(lo, limit);
    hi = Min(hi, limit);
    if (hi.x <= lo.x || hi.y <= lo.y) return {};
    return PixelRect{lo, hi - lo};
}

std::optional<PixelRect> BoxRect(uvec4 box, mtl::Extent2D target) {
    return ClampedRect({box.x, box.y}, {uint32_t(std::min<uint64_t>(uint64_t{box.z} + 1u, target.Width)), uint32_t(std::min<uint64_t>(uint64_t{box.w} + 1u, target.Height))}, target);
}

std::optional<PixelRect> RadiusRect(uvec2 px, uint32_t radius_sq, mtl::Extent2D target) {
    const auto radius = uint32_t(std::ceil(std::sqrt(float(radius_sq))));
    return ClampedRect(
        {px.x > radius ? px.x - radius : 0u, px.y > radius ? px.y - radius : 0u},
        {uint32_t(std::min<uint64_t>(uint64_t{px.x} + radius + 1u, target.Width)), uint32_t(std::min<uint64_t>(uint64_t{px.y} + radius + 1u, target.Height))}, target
    );
}

uint32_t ElementPickRadiusSq(Element element) {
    const uint32_t radius = element == Element::Face ? 0u : ElementSelectRadiusPx;
    return radius * radius;
}

ElementSelectQuery MakeElementQuery(
    const SelectionSlots &sel_slots, uvec4 box, SelectionQueryRef results, const std::optional<ElementPickTarget> &pick, bool resolve_id
) {
    return {
        box,
        results,
        pick ? pick->Px : uvec2{},
        pick ? pick->RadiusSq : 0u,
        pick ? sel_slots.ElementPickKey : InvalidSlot,
        pick && resolve_id ? sel_slots.ElementPickId : InvalidSlot,
    };
}

// No fragment writes an all-ones key or id, so both double as the empty state.
constexpr uint32_t EmptyElementPick{~uint32_t{0}};

void ResetElementPick(GpuBuffers &buffers) {
    buffers.ElementPickKey.SetCount<uint32_t>(1u)[0] = EmptyElementPick;
    buffers.ElementPickId.SetCount<uint32_t>(1u)[0] = EmptyElementPick;
}

std::optional<uint32_t> ReadNearestPickedElement(const GpuBuffers &buffers, uint32_t max_element_id) {
    const uint32_t id = buffers.ElementPickId.GetSpan<uint32_t>()[0];
    if (id == EmptyElementPick || id == 0 || id > max_element_id) return {};
    return id - 1;
}

// Only surfaces occlude elements in visibility mode.
void RecordSelectionVisibility(
    state::Registry &r, const Viewport &viewport, mtl::PassChain &chain, const PixelRect &rect, MeshletRouteMode mode,
    Element element = Element::None
) {
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto &slots = r.Resources.get<const mtl::BindlessSet>();
    const auto &pipelines = GetPipelines(r);
    const bool exact_edit_geometry = element != Element::None;
    const uint32_t flags = exact_edit_geometry && r.all_of<graph::SelectionEditing>(state::Document) ? uint32_t(MeshletInstanceFlag::ElementSelection) : 0u;
    RecordMeshletCull(chain, slots, pipelines, buffers, viewport, {.Mode = mode, .RequiredInstanceFlags = flags, .ExactEditGeometry = exact_edit_geometry, .PickFaces = element == Element::Face});
    RecordMeshletVisibilityPass(chain, slots, pipelines, viewport, buffers, false, false, 0u, rect);
}

void RunSelectionPass(
    state::Registry &r, const Viewport &viewport, mtl::PassChain &chain, std::optional<PixelRect> depth_rect, Element element,
    std::optional<MeshletCullConfig> meshlet_cull, bool pick, auto &&record_draws
) {
    const auto &slots = r.Resources.get<const mtl::BindlessSet>();
    const auto &pipelines = GetPipelines(r);
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto &screen = *viewport.Targets.Screen;

    if (depth_rect) RecordSelectionVisibility(r, viewport, chain, *depth_rect, MeshletRouteMode::Visibility, element);
    if (meshlet_cull && buffers.MeshletInstanceCount > 0) {
        RecordMeshletCull(chain, slots, pipelines, buffers, viewport, *meshlet_cull);
    }

    const auto extent = screen.ScratchDepth.Extent;
    const uint32_t raster_passes = pick ? 2u : 1u;
    for (uint32_t index = 0; index < raster_passes; ++index) {
        const auto depth = depth_rect ? mtl::LoadDepth(*screen.VisibilityDepth) :
                                        mtl::DepthAttachment{*screen.ScratchDepth, MTL::LoadActionDontCare, MTL::StoreActionDontCare};
        const auto pass = mtl::MakePassDescriptor({}, depth);
        pass->setRenderTargetWidth(extent.Width);
        pass->setRenderTargetHeight(extent.Height);
        // Synchronize the raster key before resolving picks because bindless hazards are untracked.
        const auto encoder = encode::BeginScenePass(chain, pass.get(), "SelectionPass", {{MTL::StageDispatch, MTL::StageVertex | MTL::StageMesh}, {MTL::StageBlit | MTL::StageFragment, MTL::StageFragment}}, extent, slots, buffers, viewport);
        record_draws(encoder, extent, index == 1u);
    }
}

void RenderElementSelectionPass(
    state::Registry &r, const Viewport &viewport, mtl::PassChain &chain,
    std::span<const ElementRange> ranges, Element element, bool write_bitset,
    uvec2 box_min, uvec2 box_max, std::optional<ElementPickTarget> pick
) {
    if (ranges.empty() || element == Element::None) return;
    const auto &pipelines = GetPipelines(r);
    const auto &sel_slots = r.Resources.get<const SelectionSlots>();
    auto &meshes = r.Resources.get<MeshStore>();
    auto &buffers = r.Resources.get<GpuBuffers>();

    const bool xray_selection = XRayFlag(viewport.FrameView.Display);
    const auto &selection = pipelines.SelectionFragment;
    const bool degenerate_point_pass = write_bitset && xray_selection && element != Element::Vertex;
    for (const auto &range : ranges) {
        [[maybe_unused]] const auto &mesh_buffers = RecordOf(r, range.MeshEntity);
        assert(meshes.MeshletCount(mesh_buffers) > 0u && "selectable mesh geometry must have persistent meshlets");
    }

    const auto target = viewport.Targets.Screen->ScratchDepth.Extent;
    const auto query_rect = write_bitset ? BoxRect({box_min.x, box_min.y, box_max.x, box_max.y}, target) : RadiusRect(pick->Px, pick->RadiusSq, target);
    if (!query_rect) return;
    const auto &primaries = r.get<const EditPrimaries>(state::Document).All;
    RunSelectionPass(
        r, viewport, chain, xray_selection ? std::nullopt : query_rect, element,
        element == Element::Vertex ? std::nullopt : std::optional{MeshletCullConfig{
                                                        .RequiredInstanceFlags = uint32_t(MeshletInstanceFlag::ElementSelection),
                                                        .RouteMask = 1u << uint32_t(MeshletRoute::OpaqueCullBack),
                                                        .ExactEditGeometry = true,
                                                        .PickFaces = element == Element::Face,
                                                    }},
        pick.has_value(),
        [&](mtl::RenderEncoder encoder, mtl::Extent2D, bool resolve_id) {
            const SelectionElementPushConstants element_pc{MakeElementQuery(sel_slots, {box_min.x, box_min.y, box_max.x, box_max.y}, write_bitset ? meshes.Arenas().Query.Ref() : SelectionQueryRef{}, pick, resolve_id)};
            if (write_bitset) encoder->setScissorRect({query_rect->Origin.x, query_rect->Origin.y, query_rect->Extent.x, query_rect->Extent.y});
            const auto draw_edges = [&] {
                for (uint32_t corner = 0u; corner < 3u; ++corner) {
                    DrawMeshlets(encoder, buffers, 0u, uint32_t(MeshletInstanceFlag::ElementSelection), 160u, corner);
                }
            };
            const auto &pipeline = selection.ElementRaster(element, write_bitset, xray_selection);
            pipeline.Bind(encoder);
            encode::SetFragmentPushConstants(encoder, element_pc);
            if (element == Element::Edge) draw_edges();
            else if (element == Element::Face) DrawMeshlets(encoder, buffers, 0u, uint32_t(MeshletInstanceFlag::ElementSelection), 160u);
            else {
                for (const auto &range : ranges) {
                    const auto primary = primaries.find(range.MeshEntity);
                    if (primary != primaries.end()) DrawVertexBlocks(encoder, r, range.MeshEntity, r.get<const RenderInstance>(primary->second).BufferIndex);
                }
            }
            if (degenerate_point_pass) {
                const auto &point_pipeline = element == Element::Face ?
                    selection.MeshletFaceXRayPointsBitsetBox :
                    selection.MeshletEdgeXRayPointsBitsetBox;
                point_pipeline.Bind(encoder);
                encode::SetFragmentPushConstants(encoder, element_pc);
                if (element == Element::Face) DrawMeshlets(encoder, buffers, 0u, uint32_t(MeshletInstanceFlag::ElementSelection), 64u);
                else draw_edges();
            }
        }
    );
}

} // namespace

std::optional<ElementHit> RunEditElementPick(
    state::Registry &r, state::Entity viewport_entity,
    Element element, uvec2 mouse_px
) {
    const auto ranges = GetElementRangesForSelected(r, element);
    if (ranges.empty() || element == Element::None) return {};
    const auto &viewport = r.get<const Viewport>(viewport_entity);

    const profile::CpuScope scope{"RunElementPick"};
    auto &buffers = r.Resources.get<GpuBuffers>();
    ResetElementPick(buffers);
    SubmitSelectionPasses(r, [&](mtl::PassChain &chain) {
        RenderElementSelectionPass(r, viewport, chain, ranges, element, false, {}, {}, ElementPickTarget{mouse_px, ElementPickRadiusSq(element)});
    });
    const auto id = ReadNearestPickedElement(buffers, UINT32_MAX);
    const auto picked = id.transform(ElementAddress::Stored);
    if (!picked) return {};
    const auto &meshes = r.Resources.get<const MeshStore>();
    for (const auto &range : ranges) {
        if (const auto handle = meshes.LiveHandleAt(*DrawnStoreId(r, range.MeshEntity), element, *picked)) return ElementHit{range.MeshEntity, handle->Value};
    }
    return {};
}

namespace {
std::optional<PixelRect> ObjectQueryRect(const ObjectSelectQuery &query, mtl::Extent2D target) {
    if (query.BoxResultSlot != InvalidSlot) return BoxRect(query.Box, target);
    if (query.BestKeySlot != InvalidSlot) return RadiusRect(query.TargetPx, query.RadiusSq, target);
    return {};
}

void RecordVisibilityObjectSelection(
    state::Registry &r, const Viewport &viewport, mtl::PassChain &chain, const ObjectSelectQuery &query
) {
    const auto &slots = r.Resources.get<const mtl::BindlessSet>();
    const auto &pipelines = GetPipelines(r);
    const auto &buffers = r.Resources.get<GpuBuffers>();
    const auto &screen = *viewport.Targets.Screen;

    const auto rect = ObjectQueryRect(query, screen.VisibilityImage.Extent);
    if (!rect) return;
    RecordSelectionVisibility(r, viewport, chain, *rect, MeshletRouteMode::Selection);

    const auto encoder = chain.BeginCompute("VisibilityObjectSelection", MTL::StageFragment);
    encode::BindCompute(encoder, pipelines.VisibilityObjectSelection, slots, buffers, viewport);
    encoder.Cmd->SetTexture(*screen.VisibilityImage, 0u);
    encoder.Cmd->SetTexture(*screen.VisibilityDepth, 1u);
    encode::SetPushConstants(encoder, VisibilitySelectionPushConstants{encode::VisibilityDecodePc(buffers), query, rect->Origin, rect->Extent});
    encoder->dispatchThreadgroups(
        MTL::Size((rect->Extent.x + 15u) / 16u, (rect->Extent.y + 15u) / 16u, 1u),
        ThreadgroupSize::Tile16
    );
}

// Include every covered surface in through mode.
void RenderSelectionPickPass(state::Registry &r, const Viewport &viewport, mtl::PassChain &chain, std::optional<ObjectSelectQuery> object, bool through, state::Entity sound_object = state::Null, std::optional<ElementPickTarget> pick = {}) {
    const auto &sel_slots = r.Resources.get<const SelectionSlots>();
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto &pipelines = GetPipelines(r);
    const auto &selection = pipelines.SelectionFragment;
    const bool raster_all = object && (object->BestKeySlot != InvalidSlot || through);
    if (object) {
        if (raster_all) {
            RecordMeshletCull(chain, r.Resources.get<const mtl::BindlessSet>(), pipelines, buffers, viewport, {.Mode = MeshletRouteMode::Selection});
        } else {
            RecordVisibilityObjectSelection(r, viewport, chain, *object);
        }
        RecordOverlayJobCull(chain, r.Resources.get<const mtl::BindlessSet>(), pipelines, buffers, viewport, true);
    }
    const bool sound = sound_object != state::Null;
    const auto sound_rect = sound && pick ? RadiusRect(pick->Px, pick->RadiusSq, viewport.Targets.Screen->ScratchDepth.Extent) : std::nullopt;
    if (sound && !sound_rect) return;
    RunSelectionPass(r, viewport, chain, sound_rect, Element::None, std::nullopt, pick.has_value(), [&](mtl::RenderEncoder encoder, mtl::Extent2D, bool resolve_id) {
        if (sound) {
            const SelectionElementPushConstants point_pc{MakeElementQuery(sel_slots, {}, {}, pick, resolve_id)};
            selection.ElementRaster(Element::Vertex, false, false).Bind(encoder);
            encode::SetFragmentPushConstants(encoder, point_pc);
            DrawVertexBlocks(encoder, r, r.get<const ObjectGeometry>(sound_object).Entity, r.get<const RenderInstance>(sound_object).BufferIndex, true);
        }
        if (object) {
            const auto rect = ObjectQueryRect(*object, viewport.Targets.Screen->ScratchDepth.Extent);
            if (!rect) return;
            encoder->setScissorRect({rect->Origin.x, rect->Origin.y, rect->Extent.x, rect->Extent.y});
            if (raster_all) {
                selection.ObjectPick.Bind(encoder);
                SetCullMode(encoder, MTL::CullModeNone); // Shared coverage handles sidedness and mirrored transforms.
                const VisibilitySelectionPushConstants pc{encode::MeshletDecodePc(buffers), *object};
                encode::SetFragmentPushConstants(encoder, pc);
                for (const auto route : {MeshletRoute::OpaqueCullBack, MeshletRoute::OpaqueCullFront, MeshletRoute::OpaqueDoubleSided, MeshletRoute::Coverage, MeshletRoute::Blend}) {
                    DrawMeshlets(encoder, buffers, uint32_t(route));
                }
            }
            const ObjectSelectionPushConstants sel_pc{*object};
            if (buffers.FlagWork(uint32_t(MeshletInstanceFlag::Bone)).Meshlets > 0u) {
                selection.BoneSolid.Bind(encoder);
                encode::SetFragmentPushConstants(encoder, sel_pc);
                DrawMeshlets(encoder, buffers, uint32_t(MeshletRoute::Overlay), uint32_t(MeshletInstanceFlag::Bone), 24u);
            }
            if (buffers.FlagWork(uint32_t(MeshletInstanceFlag::BoneJoint)).Meshlets > 0u) {
                selection.BoneSphere.Bind(encoder);
                encode::SetFragmentPushConstants(encoder, sel_pc);
                DrawMeshlets(
                    encoder, buffers, uint32_t(MeshletRoute::Overlay),
                    uint32_t(MeshletInstanceFlag::BoneJoint), uint32_t(OverlayDispatch::BoneSphereVertices)
                );
            }
            selection.OverlayJobLines.Bind(encoder);
            encode::SetFragmentPushConstants(encoder, sel_pc);
            DrawOverlayJobs(encoder, buffers, r.Resources.get<const MeshStore>());
        }
    });
}
} // namespace

void RunBoxSelectElements(state::Registry &r, state::Entity viewport_entity, std::span<const ElementRange> ranges, Element element, std::pair<uvec2, uvec2> box_px, bool is_additive) {
    if (ranges.empty()) return;
    const auto &viewport = r.get<const Viewport>(viewport_entity);

    const auto [box_min, box_max] = box_px;
    if (box_min.x > box_max.x || box_min.y > box_max.y) return;

    const profile::CpuScope scope{"RunBoxSelectElements"};

    // A rejected transaction can leave stale query words.
    const auto &query = r.Resources.get<const MeshStore>().Arenas().Query;
    if (const auto count = query.WordCount()) {
        const auto masks = query.Masks.GetMutableSpan<uint32_t>();
        for (const auto word : query.Words.GetSpan<uint32_t>({0, count})) masks[word] = 0u;
        query.Count.GetMutableSpan<uint32_t>()[0] = 0u;
    }

    auto *baseline = is_additive ? r.try_edit<AdditiveBoxSelectBaseline>(state::Document) : nullptr;
    const auto operation = !is_additive                 ? EditSelectionOperation::Clear :
        baseline && !baseline->ElementSelectionCaptured ? EditSelectionOperation::CaptureBaseline :
                                                          EditSelectionOperation::RestoreBaseline;
    SubmitSelectionPasses(r, [&](mtl::PassChain &chain) {
        RenderElementSelectionPass(r, viewport, chain, ranges, element, true, box_min, box_max, {});
    });
    ApplySelection(r, SelectionRequests(ranges, operation), element, {}, true);
    if (baseline) baseline->ElementSelectionCaptured = true;
}

std::optional<uint32_t> RunSoundVerticesVertexPick(state::Registry &r, state::Entity viewport, state::Entity object_entity, uvec2 mouse_px) {
    if (!r.all_of<SoundVertices>(object_entity)) return {};
    const auto *geometry = r.try_get<ObjectGeometry>(object_entity);
    if (!geometry) return {};
    auto &buffers = r.Resources.get<GpuBuffers>();

    const profile::CpuScope scope{"RunSoundVerticesVertexPick"};
    const auto &mesh = GetMesh(r, geometry->Entity);
    if (mesh.VertexCount() == 0) return {};

    ResetElementPick(buffers);
    SubmitSelectionPasses(r, [&](mtl::PassChain &chain) {
        RenderSelectionPickPass(r, r.get<const Viewport>(viewport), chain, std::nullopt, false, object_entity, ElementPickTarget{mouse_px, ElementPickRadiusSq(Element::Vertex)});
    });
    // Sparse sound vertex IDs are mesh handles and can exceed the vertex count.
    const auto &meshes = r.Resources.get<const MeshStore>();
    return ReadNearestPickedElement(buffers, meshes.Arenas().Vertices.HandleBound(meshes.Get(mesh.GetStoreId()).Vertices));
}

namespace {
void ReserveObjectPicking(state::Registry &r, uint32_t count) {
    auto &buffers = r.Resources.get<GpuBuffers>();
    if (count <= buffers.ObjectPickKeys.Count<uint32_t>()) return;
    buffers.ObjectPickKeys.SetCount<uint32_t>(count);
    buffers.ObjectPickSeenBitset.SetCount<uint32_t>((count + 31) / 32);
    buffers.ObjectBoxBitset.SetCount<uint32_t>((count + 31) / 32);
    buffers.ObjectPickEpochTag = 0;
    auto &slots = r.Resources.get<mtl::BindlessSet>();
    const auto &selection = r.Resources.get<const SelectionSlots>();
    slots.SetBuffer(selection.ObjectPickKey, *buffers.ObjectPickKeys);
    slots.SetBuffer(selection.ObjectPickSeenBits, *buffers.ObjectPickSeenBitset);
    slots.SetBuffer(selection.ObjectBoxBitset, *buffers.ObjectBoxBitset);
}

// Pick IDs start at one and equal the instance slot plus one.
uint32_t PrepareObjectQuery(state::Registry &r) {
    const auto slot_count = uint32_t(r.Resources.get<const GpuBuffers>().Instances.Owners.size());
    if (slot_count == 0) return 0;
    const uint32_t max_slots = std::min(slot_count, GpuBuffers::MaxSelectableObjects);
    ReserveObjectPicking(r, max_slots);
    return max_slots;
}

void ForEachHitSlot(const state::Registry &r, std::span<const uint32_t> bits, uint32_t max_slots, auto &&fn) {
    const auto &owners = r.Resources.get<const GpuBuffers>().Instances.Owners;
    for (uint32_t word = 0; word < (max_slots + 31) / 32; ++word) {
        for (auto set = bits[word]; set; set &= set - 1u) {
            const uint32_t slot = word * 32 + std::countr_zero(set);
            if (slot >= max_slots) break;
            if (const auto owner = owners[slot]; owner != state::Null) fn(slot, owner);
        }
    }
}
} // namespace

std::optional<float> PickFocus(state::Registry &r, state::Entity viewport, uvec2 pixel) {
    const auto &v = r.get<const Viewport>(viewport);
    if (!v.Targets.Screen) return {};
    const auto &slots = r.Resources.get<const SelectionSlots>();
    auto &scratch = r.Resources.get<GpuBuffers>().ElementPickId;
    scratch.SetCount<float>(1)[0] = -1;
    SubmitSelectionPasses(r, [&](mtl::PassChain &chain) {
        RecordVisibilityObjectSelection(r, v, chain, {.TargetPx = pixel, .BestKeySlot = slots.ElementPickId});
    });
    const float z = scratch.GetSpan<float>()[0];
    if (z < 0) return {};
    const auto &view = v.FrameView;
    const auto p = view.Camera.Projection(view.Extent.x / view.Extent.y);
    const auto depth = (p[3].z - z * p[3].w) / (p[2].z - z * p[2].w);
    return depth > 0 && std::isfinite(depth) ? std::optional{depth} : std::nullopt;
}

std::vector<state::Entity> RunObjectPick(state::Registry &r, state::Entity viewport, uvec2 mouse_px, uint32_t radius_px) {
    const uint32_t max_slots = PrepareObjectQuery(r);
    if (max_slots == 0) return {};
    const auto &sel_slots = r.Resources.get<const SelectionSlots>();
    auto &buffers = r.Resources.get<GpuBuffers>();
    const profile::CpuScope scope{"RunObjectPick"};
    // Reject stale keys by the high byte and clear them on first use and 8-bit epoch wrap.
    if (buffers.ObjectPickEpochTag == 0) {
        std::ranges::fill(buffers.ObjectPickKeys.GetMutableSpan<uint32_t>(), std::numeric_limits<uint32_t>::max());
        buffers.ObjectPickEpochTag = 255;
    }
    const uint32_t epoch_inv = buffers.ObjectPickEpochTag--;

    std::ranges::fill(buffers.ObjectPickSeenBitset.GetMutableSpan<uint32_t>({0, (max_slots + 31) / 32}), 0u);
    SubmitSelectionPasses(r, [&](mtl::PassChain &chain) {
        RenderSelectionPickPass(
            r, r.get<const Viewport>(viewport), chain,
            ObjectSelectQuery{
                .MaxId = max_slots,
                .TargetPx = mouse_px,
                .RadiusSq = radius_px * radius_px,
                .EpochInv = epoch_inv,
                .BestKeySlot = sel_slots.ObjectPickKey,
                .SeenBitsSlot = sel_slots.ObjectPickSeenBits,
                .BoxResultSlot = InvalidSlot,
            },
            false
        );
    });
    struct SortedHit {
        uint32_t DistSq;
        uint32_t Layer;
        uint32_t Depth;
        uint32_t Slot;
        auto operator<=>(const SortedHit &) const = default;
    };

    const auto keys = buffers.ObjectPickKeys.GetSpan<uint32_t>();
    std::vector<SortedHit> hits;
    ForEachHitSlot(r, buffers.ObjectPickSeenBitset.GetSpan<uint32_t>(), max_slots, [&](uint32_t slot, state::Entity owner) {
        const uint32_t packed_key = keys[slot];
        if ((packed_key >> 24) != epoch_inv) return;
        const uint32_t layer = r.any_of<BoneIndex, BoneSubPartOf>(owner) ? 0u : 1u;
        hits.emplace_back(SortedHit{(packed_key >> 16) & 0xffu, layer, packed_key & 0xffffu, slot});
    });
    std::ranges::sort(hits);

    return hits | std::views::transform([&](const SortedHit &hit) { return buffers.Instances.Owners[hit.Slot]; }) | std::ranges::to<std::vector>();
}

std::vector<state::Entity> RunBoxSelect(state::Registry &r, state::Entity viewport_entity, std::pair<uvec2, uvec2> box_px) {
    const auto [box_min, box_max] = box_px;
    if (box_min.x > box_max.x || box_min.y > box_max.y) return {};
    const uint32_t max_slots = PrepareObjectQuery(r);
    if (max_slots == 0) return {};
    const auto &buffers = r.Resources.get<GpuBuffers>();
    const profile::CpuScope scope{"RunBoxSelect"};
    const auto &sel_slots = r.Resources.get<const SelectionSlots>();
    std::ranges::fill(buffers.ObjectBoxBitset.GetMutableSpan<uint32_t>({0, (max_slots + 31) / 32}), 0u);
    const auto &viewport = r.get<const Viewport>(viewport_entity);
    SubmitSelectionPasses(r, [&](mtl::PassChain &chain) {
        RenderSelectionPickPass(
            r, viewport, chain,
            ObjectSelectQuery{
                .MaxId = max_slots,
                .BestKeySlot = InvalidSlot,
                .Box = {box_min.x, box_min.y, box_max.x, box_max.y},
                .BoxResultSlot = sel_slots.ObjectBoxBitset,
            },
            XRayActive(viewport.FrameView.Display)
        );
    });
    std::vector<state::Entity> owners;
    ForEachHitSlot(r, buffers.ObjectBoxBitset.GetSpan<uint32_t>(), max_slots, [&](uint32_t, state::Entity owner) { owners.emplace_back(owner); });
    return owners;
}

namespace {
void ApplySelection(state::Registry &r, std::span<const SelectionRequest> requests, Element element, std::optional<ElementAddress> picked, bool query) {
    if (requests.empty() || element == Element::None) return;
    const profile::CpuScope scope{"ApplySelection"};
    auto &meshes = r.Resources.get<MeshStore>();
    const auto &arenas = meshes.Arenas();
    const auto source = SelectionIndexOf(element);
    const std::array memberships{arenas.Vertices.Blocks.Buffer.GetSpan<MeshElementBlock>(), arenas.EdgeHalfedges.Blocks.Buffer.GetSpan<MeshElementBlock>(), arenas.FaceTriangles.Blocks.Buffer.GetSpan<MeshElementBlock>()};
    std::vector<std::pair<uint32_t, uint32_t>> query_words;
    if (query) {
        const auto &pending = arenas.Query;
        const auto count = pending.WordCount();
        const auto masks = pending.Masks.GetMutableSpan<uint32_t>();
        for (const auto word : pending.Words.GetSpan<uint32_t>({0, count})) {
            if (masks[word]) query_words.emplace_back(word, masks[word]);
            masks[word] = 0u;
        }
        if (count) pending.Count.GetMutableSpan<uint32_t>()[0] = 0u;
    }
    std::vector<MeshStore::SelectionUpdate> updates;
    std::vector<uint32_t> ids;
    for (const auto &request : requests) ids.push_back(*DrawnStoreId(r, request.MeshEntity));
    mtl::ComputeChain chain{meshes.BufferContext()};
    for (uint32_t i = 0u; i < requests.size(); ++i) {
        const auto &request = requests[i];
        const auto id = ids[i];
        const auto operation = request.Operation;
        const auto &record = meshes.Get(id);
        const std::array owners{record.Vertices, record.EdgeData, record.FaceData};
        const auto summary = meshes.GetSelectionSummary(id);
        const bool rederive = operation == EditSelectionOperation::Derive || operation == EditSelectionOperation::ClearActive || summary.Mode != element;
        const bool replace = operation == EditSelectionOperation::Clear || operation == EditSelectionOperation::FillList ||
            operation == EditSelectionOperation::PickReplace || operation == EditSelectionOperation::RestoreBaseline;
        const auto picked_handle = picked ? meshes.LiveHandleAt(id, element, *picked) : std::nullopt;
        const auto picked_local = picked_handle ? picked_handle->Value : InvalidOffset;
        const auto bits = meshes.GetSelectedElements(id, element).Bits;
        const auto hidden = meshes.GetHiddenElements(id, element).Bits;
        auto &update = updates.emplace_back(MeshStore::SelectionUpdate{.StoreId = id, .Source = element});
        std::array<std::vector<uint32_t>, 3> selected;
        if (replace || rederive || operation == EditSelectionOperation::CaptureBaseline) {
            for (uint32_t d = 0u; d < 3u; ++d) {
                const auto view = meshes.GetSelectedElements(id, SelectionElements[d]);
                if (view.Count()) {
                    view.Tree.Visit(view.Kind, [&](uint32_t block) { selected[d].push_back(block); });
                }
            }
        }
        if (operation == EditSelectionOperation::CaptureBaseline) {
            std::vector<std::pair<uint32_t, SelectionBlock>> baseline;
            for (const auto block : selected[source]) {
                auto &entry = baseline.emplace_back(block, SelectionBlock{});
                std::ranges::copy(bits.subspan(block * MeshElementBlockWords, MeshElementBlockWords), entry.second.begin());
            }
            meshes.SetSelectionBaseline(id, element, std::move(baseline), summary.ActiveHandle);
        }
        if (replace || rederive) update.Blocks = selected;
        // Add these bits after replacement clears old source blocks.
        std::vector<std::pair<uint32_t, uint32_t>> additions;
        const auto add = [&](ElementAddress address) { additions.emplace_back(address.Value() / 32u, 1u << (address.Value() % 32u)); };
        WithDomain(meshes.Arenas(), SelectionDomains[source], [&](const auto &arena) {
            const auto entries = arena.Entries(owners[source]);
            for (const auto handle : request.List) {
                if (const ElementHandle element{handle}; arena.Contains(entries, element)) add(Resolve<MeshElementBlockSize>(entries, element));
            }
        });
        if (operation == EditSelectionOperation::PickReplace && picked_handle) add(*picked);
        if (operation == EditSelectionOperation::RestoreBaseline) {
            for (const auto &[block, words] : meshes.GetDerived(id).SelectionBaseline) {
                for (uint32_t w = 0u; w < MeshElementBlockWords; ++w) {
                    if (words[w]) additions.emplace_back(block * MeshElementBlockWords + w, words[w]);
                }
            }
        }
        for (const auto &[word, value] : query_words) {
            if (owners[source] && memberships[source][word / MeshElementBlockWords].Owner == owners[source].Index) additions.emplace_back(word, value);
        }
        const bool toggle = operation == EditSelectionOperation::PickToggle && picked_handle;
        if (toggle) additions.emplace_back(picked->Value() / 32u, 0u);
        std::ranges::sort(additions);
        std::vector<uint32_t> blocks = replace ? selected[source] : std::vector<uint32_t>{};
        for (const auto &[word, value] : additions) blocks.push_back(word / MeshElementBlockWords);
        SortUnique(blocks);
        if (operation == EditSelectionOperation::Fill) {
            for (uint32_t d = 0u; d < 3u; ++d) {
                const auto all = meshes.GetBlockList(id, SelectionDomains[d]).Blocks;
                update.Blocks[d].assign(all.begin(), all.end());
            }
            blocks = update.Blocks[source];
            meshes.EditSelectionBlocks(element, blocks, [&](uint32_t block, auto &words) {
                for (uint32_t w = 0u; w < MeshElementBlockWords; ++w) words[w] = memberships[source][block].Live[w] & ~hidden[block * MeshElementBlockWords + w];
            });
        } else {
            auto next = additions.begin();
            meshes.EditSelectionBlocks(element, blocks, [&](uint32_t block, auto &words) {
                for (uint32_t w = 0u; w < MeshElementBlockWords; ++w) {
                    const auto word = block * MeshElementBlockWords + w, before = words[w];
                    auto after = replace ? 0u : before;
                    for (; next != additions.end() && next->first == word; ++next) after |= next->second;
                    if (toggle && word == picked->Value() / 32u) {
                        const auto bit = 1u << (picked->Value() % 32u);
                        after = summary.ActiveHandle == picked_local ? after & ~bit : after | bit;
                    }
                    after &= ~hidden[word];
                    words[w] = after;
                    if (const auto seed = replace ? after & ~before : after ^ before) update.Seeds.push_back({source, word, seed});
                }
            });
        }
        if (rederive && operation != EditSelectionOperation::Fill) {
            for (const auto block : selected[source]) {
                for (uint32_t w = 0u; w < MeshElementBlockWords; ++w) {
                    if (const auto word = bits[block * MeshElementBlockWords + w]) update.Seeds.push_back({source, block * MeshElementBlockWords + w, word});
                }
            }
        }
        auto &written = meshes.WriteSelectionSummary(id);
        written.Mode = element;
        if (operation == EditSelectionOperation::Clear || operation == EditSelectionOperation::FillList ||
            operation == EditSelectionOperation::ClearActive || operation == EditSelectionOperation::PickReplace) written.ActiveHandle = picked_local;
        else if (operation == EditSelectionOperation::RestoreBaseline) written.ActiveHandle = meshes.GetDerived(id).SelectionBaselineActive;
        else if (toggle) written.ActiveHandle = summary.ActiveHandle == picked_local ? InvalidOffset : picked_local;
        if (std::ranges::all_of(update.Blocks, [](const auto &domain) { return domain.empty(); }) && update.Seeds.empty()) updates.pop_back();
    }
    meshes.UpdateSelection(r, chain, updates);
    chain.Submit();
    for (const auto id : ids) meshes.PublishSelectionSummary(id);
    r.Resources.get<GpuSceneState>().EditSelectionDirty = true;
}
} // namespace

std::optional<ElementHit> ApplyEditElementPick(state::Registry &r, std::span<const ElementRange> ranges, Element element, std::optional<ElementHit> hit, bool toggle) {
    if (element == Element::None) return {};
    const auto &meshes = r.Resources.get<const MeshStore>();
    std::optional<ElementAddress> picked;
    if (hit && std::ranges::contains(ranges, hit->MeshEntity, &ElementRange::MeshEntity)) {
        const auto id = DrawnStoreId(r, hit->MeshEntity);
        if (id && meshes.IsLiveElement(*id, element, ElementHandle{hit->Handle})) {
            const auto domain = SelectionDomains[SelectionIndexOf(element)];
            picked = meshes.HandleAddress(*id, domain, ElementHandle{hit->Handle});
        }
    }
    ApplySelection(r, SelectionRequests(ranges, toggle ? EditSelectionOperation::PickToggle : EditSelectionOperation::PickReplace), element, picked);
    return picked ? hit : std::nullopt;
}

void SelectWholeStrands(state::Registry &r, std::span<const state::Entity> entities) {
    auto &store = r.Resources.get<MeshStore>();
    const auto &a = store.Arenas();
    mtl::ComputeChain chain{store.BufferContext()};
    std::vector<PointEdit> jobs;
    std::vector<MeshStore::SelectionUpdate> updates;
    for (auto e : entities) {
        const auto id = *DrawnStoreId(r, e);
        const auto view = store.Points(id);
        if (!view || !view->Curves) continue;
        const auto &record = store.Get(id);
        const auto v = a.Vertices.Dense(record.Vertices);
        auto &job = jobs.emplace_back();
        job.Op = PointOp::SelectStrands;
        job.Src = store.PointBinding(record);
        job.Mask = {a.VertexSelection.Buffer.Slot, v.Offset / 32};
        job.First = v.Offset;
        job.Hidden = a.VertexHidden.Buffer.Slot;
        job.Count = v.Count;
        job.Prefix = chain.Scratch.Allocate(view->Curves).Offset;
        job.Scratch = {chain.Scratch.Buffer.Slot, 0};
        const auto blocks = store.GetBlockList(id, SelectionDomains[0]).Blocks;
        a.VertexSelection.Buffer.CaptureWriteElements(blocks, sizeof(SelectionBlock));
        auto &update = updates.emplace_back(MeshStore::SelectionUpdate{.StoreId = id, .Source = Element::Vertex});
        update.Blocks[0].assign(blocks.begin(), blocks.end());
        store.WriteSelectionSummary(id).ActiveHandle = InvalidOffset;
    }
    if (jobs.empty()) return;
    const auto &pipelines = GetMeshPipelines(r);
    mtl::GatherPass(chain, pipelines[MeshPass::PointClassify], std::span{jobs}, &PointEdit::Count);
    mtl::GatherPass(chain, pipelines[MeshPass::PointSelectStrands], std::span{jobs}, &PointEdit::Count);
    store.UpdateSelection(r, chain, updates);
    chain.Submit();
    for (auto &update : updates) store.PublishSelectionSummary(update.StoreId);
    r.Resources.get<GpuSceneState>().EditSelectionDirty = true;
}

void ApplyEditSelectionCommand(
    state::Registry &r, std::span<const ElementRange> ranges,
    Element element, EditSelectionOperation operation
) {
    ApplySelection(r, SelectionRequests(ranges, operation), element);
}

void ApplyEditSelectionLists(
    state::Registry &r,
    std::span<const std::pair<state::Entity, std::span<const uint32_t>>> lists, Element element
) {
    std::vector<SelectionRequest> requests;
    requests.reserve(lists.size());
    for (const auto &[mesh_entity, list] : lists) {
        if (HasMesh(r, mesh_entity)) requests.push_back({mesh_entity, EditSelectionOperation::FillList, list});
    }
    ApplySelection(r, requests, element);
}

void RefreshElementSelectionSummaries(state::Registry &r, std::span<const state::Entity> entities, std::optional<Element> mode) {
    auto &meshes = r.Resources.get<MeshStore>();
    for (const auto entity : entities) {
        const auto id = *DrawnStoreId(r, entity);
        if (!meshes.Get(id).SelectionSummary.Count) continue;
        if (mode) {
            auto &summary = meshes.WriteSelectionSummary(id);
            summary.Mode = *mode;
            summary.ActiveHandle = InvalidOffset;
        }
        meshes.PublishSelectionSummary(id);
    }
}

void ConvertElementSelections(state::Registry &r, std::span<const state::Entity> mesh_entities, Element mode) {
    if (mesh_entities.empty()) return;
    auto &meshes = r.Resources.get<MeshStore>();
    std::vector<uint32_t> ids;
    ids.reserve(mesh_entities.size());
    for (const auto mesh_entity : mesh_entities) ids.push_back(*DrawnStoreId(r, mesh_entity));
    std::vector<ElementRange> ranges;
    std::vector<state::Entity> all_selected;
    for (uint32_t i = 0u; i < mesh_entities.size(); ++i) {
        const auto mesh_entity = mesh_entities[i];
        const auto id = ids[i];
        r.remove<MeshActiveElement>(mesh_entity);
        if (mode == Element::None) continue;
        const Mesh mesh{meshes, id};
        if (std::ranges::all_of(SelectionElements, [&](Element element) { return meshes.GetSelectedElements(id, element).Count() == mesh.ElementCount(element); })) all_selected.push_back(mesh_entity);
        else if (const auto count = mesh.ElementCount(mode); count > 0) ranges.emplace_back(mesh_entity, count);
    }
    if (!ranges.empty()) ApplyEditSelectionCommand(r, ranges, mode, EditSelectionOperation::ClearActive);
    if (!all_selected.empty()) RefreshElementSelectionSummaries(r, all_selected, mode);
}

GeometrySelection EditorGeometrySelection(const MeshStore &meshes, uint32_t id) {
    GeometrySelection selection;
    const auto gather = [&](Element domain, auto &handles) {
        const auto selected = meshes.GetSelectedElements(id, domain);
        handles.reserve(selected.Count());
        selected.ForEach([&](uint32_t handle) { handles.push_back(handle); });
    };
    gather(Element::Vertex, selection.Vertices);
    gather(Element::Edge, selection.Edges);
    gather(Element::Face, selection.Faces);
    return selection;
}

const EditSelectionSummary *GetElementSelectionSummary(const state::Registry &r, state::Entity mesh_entity, Element element) {
    if (element == Element::None || !r.all_of<MeshElementSelection, EvaluatedMesh>(mesh_entity)) return nullptr;
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &summary = meshes.GetSelectionSummary(*DrawnStoreId(r, mesh_entity));
    return summary.Mode == element ? &summary : nullptr;
}
