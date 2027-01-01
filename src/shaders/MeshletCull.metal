#include "Frustum.metal"
#include "MeshletShared.metal"
#include "PyramidOcclusion.metal"
#include "SceneUBO.metal"
#include "TransformUtils.metal"
#include "gpu/ClusterGroup.h"
#include "gpu/LodFrontierBlockState.h"
#include "gpu/LodFrontierEntry.h"
#include "gpu/LodFrontierState.h"
#include "gpu/LodNode.h"
#include "gpu/MeshDispatchArgs.h"
#include "MeshLightBinding.h"
#include "gpu/MeshletClassification.h"
#include "gpu/MeshletCullBlockState.h"
#include "gpu/MeshletCullPushConstants.h"
#include "gpu/MeshletRouteMode.h"
#include "gpu/MeshletRouteState.h"
#include "gpu/MeshletWorkRange.h"
#include "gpu/MeshletWorkState.h"
#include "gpu/WideTree.h"

constant uint CullBlockSize = 1024u;
constant uint CullRouteCount = uint(MeshletRoute::Count);
constant uint CullSimdGroups = 32u;
constant uint PrefixStride = CullSimdGroups + 1u;
constant uint ConeCullMinTriangles = 16u;
// The phase-2 cull kernels run one 32-lane simdgroup per threadgroup.

struct RoutedMeshlet {
    uint Routes;
    bool Coarse;
};

inline uint RouteBit(MeshletRoute route) { return 1u << uint(route); }

inline MeshletRoute OpaqueVisibilityRoute(bool cull_backfaces, Affine world) {
    if (!cull_backfaces) return MeshletRoute::OpaqueDoubleSided;
    return determinant(world.Linear.Unpack()) < 0.0f ? MeshletRoute::OpaqueCullFront : MeshletRoute::OpaqueCullBack;
}

struct CullInstance {
    uint Mesh, Flags, MeshletCount;
    uint BoundsOffset; // Add a meshlet address to index the pose's bounds.
    uint MaterialOffset;
    bool Deformed, MaterialLodPinned, PointSurface;
    uint Meshlets;
    bool Generated;
};

inline CullInstance ResolveCullInstance(const thread Scene &scene, MeshletCullPushConstants pc, uint instance_slot) {
    const InstanceRecord record = scene.Instance(instance_slot);
    const uint state = uint(scene.InstanceStates(scene.View.InstanceStateSlot)[instance_slot]);
    if (record.Mesh == InvalidOffset || (state & InstancePrimaryHidden) != 0u) return {InvalidOffset, 0u, 0u, InvalidOffset, InvalidOffset, false, false};
    device const MeshDisplay &display = scene.Mesh(record.Mesh).Display;
    return {
        record.Mesh,
        InstanceFlags(display.Flags, display.PrimaryEditInstanceIndex, instance_slot, state),
        display.MeshletCount,
        record.FirstBounds - display.Bases.Meshlets,
        record.MaterialOffset,
        record.FirstPosition != InvalidOffset,
        record.MaterialLodPinned != 0u,
        scene.Mesh(record.Mesh).PointData.Slot != InvalidSlot,
        MeshletBuffer(scene.B, display.Bases, pc.MeshletSlot),
        display.Bases.SurfaceSlot != InvalidSlot,
    };
}

// Use original geometry for edits, deformation and material inputs missing from the shared hierarchy.
inline bool InstancePinsFinest(const thread Scene &scene, CullInstance instance) {
    return (instance.Flags & scene.View.LodPinFlags) != 0u || instance.Deformed || instance.MaterialLodPinned;
}

inline bool InstanceFinestOnly(const thread Scene &scene, MeshletCullPushConstants pc, CullInstance instance) {
    const uint edit_flags = uint(MeshletInstanceFlag::ElementSelection) | uint(MeshletInstanceFlag::EditOverlay);
    return scene.View.LodErrorPixels <= 0.0f || InstancePinsFinest(scene, instance) ||
        (pc.ExactEditGeometry != 0u && (instance.Flags & edit_flags) != 0u);
}

inline float LodGroupErrorPixels(const thread Scene &scene, ClusterGroup group, Affine world) {
    const float max_scale = MaxStretch(world);
    const float error = group.Error * max_scale;
    if (scene.View.ScreenPixelScale <= 0.0f) return error / -scene.View.ScreenPixelScale;
    const float3 center = TransformPoint(world, float3(group.Center));
    const float distance = max(
        length(center - float3(scene.View.CameraPosition)) - group.Radius * max_scale, scene.View.CameraNear
    );
    return error / (distance * scene.View.ScreenPixelScale);
}

inline bool LodClusterVisible(
    const thread Scene &scene, MeshletCullPushConstants pc, MeshletRecord meshlet, Affine world, bool finest_only, uint first_group
) {
    if (meshlet.GroupIndex == InvalidOffset) return true;
    if (finest_only) return meshlet.RefinedGroup == InvalidOffset;
    device const ClusterGroup *groups = BindlessBuffer(ClusterGroup, scene.B, pc.ClusterGroupSlot) + first_group;
    if (LodGroupErrorPixels(scene, groups[meshlet.GroupIndex], world) <= scene.View.LodErrorPixels) return false;
    return meshlet.RefinedGroup == InvalidOffset ||
        LodGroupErrorPixels(scene, groups[meshlet.RefinedGroup], world) <= scene.View.LodErrorPixels;
}

inline bool MeshletConeVisible(
    const thread Scene &scene, MeshletRecord meshlet, Affine world, bool deformed
) {
    const auto matrix = world.Linear.Unpack();
    const float3 scale = AxisScale(world);
    if (meshlet.TriangleCount < ConeCullMinTriangles || deformed || any(scale <= 0.0f) || any(abs(GramOffDiagonal(matrix)) > 1e-6f * dot(scale, scale))) return true;
    const float max_scale = MaxStretch(world);
    const float min_scale = min(scale.x, min(scale.y, scale.z));
    if (max_scale - min_scale > 1e-5f * max_scale) return true;

    const int4 cone = int4(
        int(char(meshlet.ConeAxisCutoff & 0xffu)),
        int(char((meshlet.ConeAxisCutoff >> 8u) & 0xffu)),
        int(char((meshlet.ConeAxisCutoff >> 16u) & 0xffu)),
        int(char(meshlet.ConeAxisCutoff >> 24u))
    );
    if (cone.w >= 127) return true;
    const float3 axis = matrix * float3(cone.xyz) / (127.0f * max_scale);
    const float cutoff = float(cone.w) / 127.0f;
    const float3 center = TransformPoint(world, float3(meshlet.Center));
    const float3 camera_to_center = -TowardViewer(scene.View, center);
    // Orthographic projections share one direction across the meshlet.
    return dot(camera_to_center, axis) < cutoff * length(camera_to_center) + (scene.View.ScreenPixelScale < 0.0f ? 0.0f : meshlet.Radius * max_scale);
}

inline OrientedBounds InstanceBounds(const thread Scene &scene, MeshletCullPushConstants pc, uint instance_slot) {
    const AABB bounds = BindlessBuffer(AABB, scene.B, pc.BoundsSlot)[instance_slot];
    return TransformBounds(bounds, scene.Model(instance_slot));
}

inline OrientedBounds DeformedMeshletBounds(
    const thread Scene &scene, MeshletCullPushConstants pc, VisibleMeshlet candidate,
    CullInstance instance, Affine world
) {
    const AABB bounds = BindlessBuffer(AABB, scene.B, scene.View.PosedBoundsSlot)[instance.BoundsOffset + candidate.MeshletAddress];
    return TransformBounds(bounds, world);
}

// Returns a posed OBB for deformed instances and a scaled sphere for static instances.
// Invalid bounds require visible, unoccludable treatment.
struct MeshletBounds {
    float3 Center;
    float3 Ax, Ay, Az;
    float Radius;
    bool Sphere;
    bool Valid;
};

inline MeshletBounds ResolveMeshletBounds(
    const thread Scene &scene, MeshletCullPushConstants pc, VisibleMeshlet candidate,
    uint instance_slot, CullInstance instance, MeshletRecord meshlet, Affine world
) {
    if (instance.Deformed) {
        OrientedBounds bounds = DeformedMeshletBounds(scene, pc, candidate, instance, world);
        if (!bounds.Valid) bounds = InstanceBounds(scene, pc, instance_slot);
        if (!bounds.Valid) return {};
        return {bounds.Center, bounds.Ax, bounds.Ay, bounds.Az, 0.0f, false, true};
    }
    const float radius = meshlet.Radius * MaxStretch(world);
    return {
        TransformPoint(world, float3(meshlet.Center)),
        float3(radius, 0, 0),
        float3(0, radius, 0),
        float3(0, 0, radius),
        radius,
        true,
        true,
    };
}

inline bool MeshletBoundsInFrustum(const thread Scene &scene, MeshletBounds bounds, float4 scissor) {
    if (scene.View.ClipPlaneCount && CameraClipped(scene, bounds.Center, bounds.Sphere ? bounds.Radius : length(bounds.Ax) + length(bounds.Ay) + length(bounds.Az))) return false;
    float4x4 clip = scene.ViewProj();
    if (scissor.x > 0.f) {
        for (uint i = 0; i < 4; ++i) clip[i].xy = clip[i].xy * scissor.xy + clip[i].w * scissor.zw;
    }
    return bounds.Sphere ?
        sphere_in_frustum(clip, bounds.Center, bounds.Radius) :
        in_frustum(clip, bounds.Center, bounds.Ax, bounds.Ay, bounds.Az);
}

inline float EditEdgeMarginPixels(const thread Scene &scene, MeshletCullPushConstants pc) {
    if (pc.MinEditOverlayDiameterPixels <= 0.0f) return 0.0f;
    // StrokeQuadCorner extends both along and across an endpoint.
    // The diagonal plus half a pixel covers its raster footprint outside the meshlet bounds.
    const float width = scene.Theme.EdgeWidth;
    const float half_width = width + (pc.EditOverlayHasSharpEdges != 0u ? max(width, 1.0f) : 0.0f) + 0.5f;
    return 1.41421356f * half_width + 0.5f;
}

// Below one projected pixel, the original edges have no stable display footprint.
// Preserve exact selection by limiting this filter to visual edit overlays.
inline float MeshletDiameterPixels(const thread Scene &scene, MeshletBounds bounds) {
    if (!bounds.Valid) return INFINITY;
    return ProjectedDiameterPixels(scene, bounds.Center, bounds.Sphere ? bounds.Radius : length(bounds.Ax) + length(bounds.Ay) + length(bounds.Az));
}

inline uint ClassifyInstanceRange(
    const thread Scene &scene, MeshletCullPushConstants pc, uint instance_slot, CullInstance instance
) {
    if (instance.MeshletCount == 0u || (instance.Flags & pc.RequiredInstanceFlags) != pc.RequiredInstanceFlags) return 0u;
    // Face hits resolve through the shaded surface. Edge and vertex edits use cage depth.
    if (pc.ExactEditGeometry) {
        if (!pc.PickFaces && (instance.Flags & uint(MeshletInstanceFlag::SurfacePreview))) return 0u;
        if (pc.PickFaces && (instance.Flags & uint(MeshletInstanceFlag::Surface)) && (instance.Flags & uint(MeshletInstanceFlag::OverlayOnly))) return 0u;
    }
    // Posed meshlet bounds supersede the instance AABB, which may represent another motion-blur step.
    // The aggregate vertex box omits physical radii. Use the span bounds on each meshlet.
    if (instance.PointSurface || instance.Deformed || instance.Generated) return 1u;
    const OrientedBounds bounds = InstanceBounds(scene, pc, instance_slot);
    if (!bounds.Valid) return 1u;
    if (!in_frustum(scene.ViewProj(), bounds.Center, bounds.Ax, bounds.Ay, bounds.Az)) return 0u;
    if ((instance.Flags & uint(MeshletInstanceFlag::OverlayOnly)) != 0u) return 1u;
    if (pc.PyramidSamplerSlot == InvalidSlot ||
        !BoxPastPyramid(scene, pc.PyramidSamplerSlot, bounds.Center, bounds.Ax, bounds.Ay, bounds.Az, EditEdgeMarginPixels(scene, pc))) return 1u;
    return 0u;
}

inline RoutedMeshlet ClassifyMeshlet(
    const thread Scene &scene, MeshletCullPushConstants pc, VisibleMeshlet candidate, uint group_table,
    uint instance_slot, CullInstance instance
) {
    RoutedMeshlet result{0u, false};
    const MeshletRecord meshlet = BindlessBuffer(MeshletRecord, scene.B, instance.Meshlets)[candidate.MeshletAddress];
    const Affine world = scene.Model(instance_slot);
    if (!LodClusterVisible(scene, pc, meshlet, world, InstanceFinestOnly(scene, pc, instance), group_table)) return result;
    result.Coarse = meshlet.RefinedGroup != InvalidOffset;
    const MeshletBounds bounds = ResolveMeshletBounds(scene, pc, candidate, instance_slot, instance, meshlet, world);
    const bool triangle_topology = MeshletPrimitiveTopology(meshlet) == uint(MeshPrimitiveTopology::Triangle);
    // Lines, points and overlays can expand beyond their meshlet during rasterization.
    const bool surface = triangle_topology && !(instance.Flags & uint(MeshletInstanceFlag::OverlayOnly));
    if (bounds.Valid && !MeshletBoundsInFrustum(scene, bounds, surface ? float4(pc.Scissor) : float4(0))) return result;
    const float3 world_center = bounds.Valid ? bounds.Center : float3(world.P);

    const PrimitiveRecord primitive = BindlessBuffer(PrimitiveRecord, scene.B, pc.PrimitiveSlot)[candidate.PrimitiveAddress];
    // A one-meshlet instance already passed the conservative instance query.
    const bool can_occlude = bounds.Valid && instance.MeshletCount != 1u;
    PBRMaterial material{};
    const MeshletRouteMode mode = MeshletRouteMode(pc.RouteMode);
    if (mode != MeshletRouteMode::Single) material = scene.Materials(scene.View.MaterialSlot)[MeshletPrimitiveMaterialIndex(scene, primitive, instance.MaterialOffset)];
    const bool edit_overlay = (instance.Flags & uint(MeshletInstanceFlag::EditOverlay)) != 0u;
    const bool overlay_only = (instance.Flags & uint(MeshletInstanceFlag::OverlayOnly)) != 0u;
    const bool cull_backfaces = CullBackfaces(scene.View, VisibilityDoubleSided(scene.View, material));
    const bool cone_visible = mode == MeshletRouteMode::Single || !cull_backfaces ||
        MeshletConeVisible(scene, meshlet, world, instance.Deformed);
    const bool splats = (instance.Flags & uint(MeshletInstanceFlag::Splats)) != 0u;
    // Splats test their own footprints once projected.
    const bool occluded = !overlay_only && !splats && can_occlude && pc.PyramidSamplerSlot != InvalidSlot &&
        BoxPastPyramid(scene, pc.PyramidSamplerSlot, world_center, bounds.Ax, bounds.Ay, bounds.Az, EditEdgeMarginPixels(scene, pc));

    if (overlay_only && !(pc.ExactEditGeometry && (instance.Flags & uint(MeshletInstanceFlag::Surface))) && (pc.RequiredInstanceFlags & uint(MeshletInstanceFlag::ElementSelection)) == 0u) {
        result.Routes = 0u;
    } else if (splats && mode != MeshletRouteMode::Selection && mode != MeshletRouteMode::Single) {
        result.Routes = RouteBit(MeshletRoute::Splat);
    } else if (mode == MeshletRouteMode::Visibility && !triangle_topology && !instance.PointSurface) {
        result.Routes = 0u;
    } else if (mode == MeshletRouteMode::Single) {
        result.Routes = RouteBit(MeshletRoute::OpaqueCullBack);
    } else {
        const bool alpha_mask = material.AlphaMode == MaterialAlphaMode::Mask;
        const MeshletRoute opaque_route = triangle_topology ? OpaqueVisibilityRoute(cull_backfaces, world) : MeshletRoute::Coverage;
        if (scene.View.MeshLightCount && triangle_topology && LightOnly(scene, instance_slot, MeshletPrimitiveMaterialIndex(scene, primitive, instance.MaterialOffset))) {
            result.Routes = RouteBit(opaque_route);
        } else if (mode == MeshletRouteMode::Visibility || mode == MeshletRouteMode::Selection) {
            result.Routes = RouteBit(alpha_mask ? MeshletRoute::Coverage : opaque_route);
        } else if (!HasSurface(material)) {
            // Only the outline of a selected instance draws it.
            result.Routes = (instance.Flags & uint(MeshletInstanceFlag::Silhouette)) != 0u ? RouteBit(MeshletRoute::Overlay) : 0u;
        } else if (LayeredCoverage(material) && (!scene.View.RayActive || ((triangle_topology || instance.PointSurface) && !DeferredGlass(material)))) {
            result.Routes = RouteBit(MeshletRoute::Blend);
        } else if (mode == MeshletRouteMode::Material) {
            result.Routes = RouteBit(alpha_mask ? MeshletRoute::Coverage : opaque_route);
        } else {
            const bool transmissive = Transmissive(material);
            if (!transmissive) {
                result.Routes = RouteBit(alpha_mask ? MeshletRoute::Coverage : opaque_route);
            } else {
                if (material.Transmission.Texture.Texture.Slot != InvalidSlot) result.Routes |= RouteBit(MeshletRoute::Coverage);
                result.Routes |= RouteBit(MeshletRoute::Transmission);
            }
        }
    }
    if (!cone_visible) result.Routes = 0u;
    if (edit_overlay && MeshletDiameterPixels(scene, bounds) >= pc.MinEditOverlayDiameterPixels) result.Routes |= RouteBit(MeshletRoute::EditOverlay);
    if ((instance.Flags & uint(MeshletInstanceFlag::Wire)) != 0u) result.Routes |= RouteBit(MeshletRoute::Wire);
    if ((instance.Flags & (uint(MeshletInstanceFlag::Bone) | uint(MeshletInstanceFlag::BoneJoint) | uint(MeshletInstanceFlag::FaceNormal) | uint(MeshletInstanceFlag::EdgeOverlay))) != 0u) {
        result.Routes |= RouteBit(MeshletRoute::Overlay);
    }
    result.Routes &= pc.RouteMask;
    if (result.Routes == 0u) return result;
    if (occluded) result.Routes = 0u;
    return result;
}

struct CullCandidate {
    VisibleMeshlet Entry;
    uint GroupTable;
};

// Return the position of the n-th set bit.
inline uint NthSetBit(uint2 mask, uint n) {
    const uint low = popcount(mask.x);
    uint bits = n < low ? mask.x : mask.y, position = n < low ? 0u : 32u;
    n -= n < low ? 0u : low;
    for (uint width = 16u; width != 0u; width >>= 1u) {
        const uint count = popcount(bits & ((1u << width) - 1u));
        if (n < count) continue;
        n -= count;
        bits >>= width;
        position += width;
    }
    return position;
}

inline CullCandidate ResolveMeshlet(
    device const BindlessSet &bindless, MeshletCullPushConstants pc, uint block_id, uint work_index
) {
    device const MeshletWorkState *state = BindlessBuffer(MeshletWorkState, bindless, pc.WorkStateSlot);
    if (work_index >= state->MeshletCount) return {{InvalidOffset, InvalidOffset, InvalidOffset, InvalidOffset}, InvalidOffset};
    device const uint *work_blocks = BindlessBuffer(uint, bindless, pc.WorkBlockSlot);
    device const MeshletWorkRange *ranges = BindlessBuffer(MeshletWorkRange, bindless, pc.WorkRangeSlot);
    uint lo = work_blocks[block_id];
    uint hi = block_id + 1u < state->CullBlockCount ? min(work_blocks[block_id + 1u] + 1u, state->RangeCount) : state->RangeCount;
    while (lo + 1u < hi) {
        const uint mid = (lo + hi) / 2u;
        if (ranges[mid].WorkOffset <= work_index) lo = mid;
        else hi = mid;
    }
    const MeshletWorkRange range = ranges[lo];
    const uint handle = range.First + NthSetBit(range.Live, work_index - range.WorkOffset);
    const uint meshlet = range.Bases.Meshlets + handle;
    const uint primitive = range.Bases.Primitives + BindlessBuffer(MeshletRecord, bindless, MeshletBuffer(bindless, range.Bases, pc.MeshletSlot))[meshlet].Primitive;
    return {{range.Instance, meshlet, InvalidOffset, primitive}, range.Bases.Groups};
}

// The overlay route holds meshlets without a surface beside other overlays.
constant MeshletRoute SurfaceRoutes[]{
    MeshletRoute::OpaqueCullBack,
    MeshletRoute::Blend,
    MeshletRoute::Transmission,
    MeshletRoute::OpaqueCullFront,
    MeshletRoute::OpaqueDoubleSided,
    MeshletRoute::Coverage,
    MeshletRoute::Overlay,
};

// Return the source-cull surface route containing entry `i`, or CullRouteCount.
inline uint SourceSurfaceRoute(device const BindlessSet &bindless, MeshletCullPushConstants pc, uint i) {
    const MeshletRouteState source = BindlessBuffer(MeshletRouteState, bindless, pc.SourceRouteStateSlot)[0];
    for (const MeshletRoute route : SurfaceRoutes) {
        if (i - source.Offsets[uint(route)] < source.Counts[uint(route)]) return uint(route);
    }
    return CullRouteCount;
}

// A cull filtering a source cull reads the source's surface entries in place of traversal work.
inline CullCandidate ResolveCullEntry(device const BindlessSet &bindless, MeshletCullPushConstants pc, uint block_id, uint i) {
    if (pc.SourceVisibleSlot == InvalidSlot) return ResolveMeshlet(bindless, pc, block_id, i);
    if (SourceSurfaceRoute(bindless, pc, i) == CullRouteCount) return {{InvalidOffset, InvalidOffset, InvalidOffset, InvalidOffset}, InvalidOffset};
    return {BindlessBuffer(VisibleMeshlet, bindless, pc.SourceVisibleSlot)[i], InvalidOffset};
}
inline bool CullEntryValid(device const BindlessSet &bindless, MeshletCullPushConstants pc, uint i) {
    if (pc.SourceVisibleSlot == InvalidSlot) return i < BindlessBuffer(MeshletWorkState, bindless, pc.WorkStateSlot)->MeshletCount;
    return SourceSurfaceRoute(bindless, pc, i) != CullRouteCount;
}

// The silhouette seed resolves every opaque outline except where an unoutlined surface may lie in front.
inline uint SilhouetteRoutes(
    const thread Scene &scene, MeshletCullPushConstants pc, VisibleMeshlet entry, uint instance_slot, CullInstance instance, uint i
) {
    if ((instance.Flags & uint(MeshletInstanceFlag::Silhouette)) == 0u) return 0u;
    const uint route = SourceSurfaceRoute(scene.B, pc, i);
    if (route == uint(MeshletRoute::Blend) || route == uint(MeshletRoute::Transmission)) return 1u << route;
    if (route == uint(MeshletRoute::Overlay)) {
        const PrimitiveRecord primitive = BindlessBuffer(PrimitiveRecord, scene.B, pc.PrimitiveSlot)[entry.PrimitiveAddress];
        return HasSurface(scene.Materials(scene.View.MaterialSlot)[MeshletPrimitiveMaterialIndex(scene, primitive, instance.MaterialOffset)]) ? 0u : 1u << route;
    }
    const MeshletRecord meshlet = BindlessBuffer(MeshletRecord, scene.B, instance.Meshlets)[entry.MeshletAddress];
    const MeshletBounds bounds = ResolveMeshletBounds(scene, pc, entry, instance_slot, instance, meshlet, scene.Model(instance_slot));
    const bool hidden = !bounds.Valid ||
        !BoxPastPyramid(scene, pc.PyramidSamplerSlot, bounds.Center, bounds.Ax, bounds.Ay, bounds.Az, 0.0f, true);
    return hidden ? 1u << route : 0u;
}

kernel void SilhouetteCullSize(
    device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]],
    constant MeshletCullPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const MeshletRouteState source = BindlessBuffer(MeshletRouteState, bindless, pc.SourceRouteStateSlot)[0];
    uint end = 0u;
    for (const MeshletRoute route : SurfaceRoutes) {
        if (source.Counts[uint(route)] > 0u) end = max(end, source.Offsets[uint(route)] + source.Counts[uint(route)]);
    }
    const uint blocks = (end + CullBlockSize - 1u) / CullBlockSize;
    BindlessBufferMutable(MeshletWorkState, bindless, pc.WorkStateSlot)[0].CullBlockCount = blocks;
    BindlessBufferMutable(MeshDispatchArgs, bindless, pc.WorkDispatchArgsSlot)[0] = {blocks, 1u, 1u};
}

// Skip a node only when classification would reject every meshlet below it.
inline bool LodNodeVisible(const thread Scene &scene, LodNode node, LodCut cut, Affine world) {
    if (cut == LodCut::Error ? LodGroupErrorPixels(scene, {node.Center, node.Radius, node.Error}, world) <= scene.View.LodErrorPixels : node.Finest == 0u) return false;
    return cut == LodCut::FinestPosed ||
        sphere_in_frustum(scene.ViewProj(), TransformPoint(world, float3(node.Center)), node.Radius * MaxStretch(world));
}

struct LodWork {
    LodFrontierEntry Entry;
    uint ChildCount;
    uint MeshletCount;
};

inline LodWork ResolveLodSeed(const thread Scene &scene, MeshletCullPushConstants pc, uint id) {
    if (id >= pc.InstanceCount) return {};
    const uint instance_slot = BindlessBuffer(uint, scene.B, pc.InstanceMapSlot)[id];
    if (instance_slot == InvalidOffset) return {};
    const CullInstance instance = ResolveCullInstance(scene, pc, instance_slot);
    const uint visibility = ClassifyInstanceRange(scene, pc, instance_slot, instance);
    if (visibility == 0u) return {};
    return {{id}, 1u, 0u};
}

inline bool AboveMeshlets(LodFrontierEntry entry) { return TreeFirstChild(entry.Node) >= entry.FirstMeshlet; }

inline LodWork ResolveLodNode(const thread Scene &scene, MeshletCullPushConstants pc, uint index) {
    device const LodFrontierState *states = BindlessBuffer(LodFrontierState, scene.B, pc.LodFrontierStateSlot);
    if (index >= states[pc.LodFrontierIndex].NodeCount) return {};
    const LodFrontierEntry entry = BindlessBuffer(LodFrontierEntry, scene.B, pc.LodFrontierSlot)[index];
    const uint instance_slot = BindlessBuffer(uint, scene.B, pc.InstanceMapSlot)[entry.Instance];
    if (instance_slot == InvalidOffset) return {};
    const LodNode node = BindlessBuffer(LodNode, scene.B, SpatialBuffer(scene.B, entry.Bases, pc.LodNodeSlot))[entry.Nodes + entry.Node];
    if (!LodNodeVisible(scene, node, entry.Cut, scene.Model(instance_slot))) return {};
    const uint children = popcount(node.Live.x) + popcount(node.Live.y);
    if (pc.LodFinalLevel != 0u) return {entry, 1u, children};
    // Repeat nodes above meshlets through later levels to preserve frontier order.
    return {entry, AboveMeshlets(entry) ? 1u : children, 0u};
}

inline LodWork ResolveLodWork(const thread Scene &scene, MeshletCullPushConstants pc, uint index) {
    return pc.LodSeedLevel != 0u ? ResolveLodSeed(scene, pc, index) : ResolveLodNode(scene, pc, index);
}

inline void WriteLodSimdGroupSums(
    threadgroup uint *group_prefixes, LodWork work, uint simd_lane, uint simd_group
) {
    const uint node_sum = simd_sum(work.ChildCount);
    const uint meshlet_sum = simd_sum(work.MeshletCount);
    if (simd_lane == 0u) {
        group_prefixes[simd_group] = node_sum;
        group_prefixes[PrefixStride + simd_group] = meshlet_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void LodFrontierCount(
    uint lane [[thread_index_in_threadgroup]], uint block_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]],
    SCENE_ARGS,
    constant MeshletCullPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    threadgroup uint *group_prefixes [[threadgroup(0)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const LodWork work = ResolveLodWork(scene, pc, block_id * CullBlockSize + lane);
    WriteLodSimdGroupSums(group_prefixes, work, simd_lane, simd_group);
    if (simd_group == 0u && simd_lane == 0u) {
        uint nodes = 0u, meshlets = 0u;
        for (uint group = 0u; group < CullSimdGroups; ++group) {
            nodes += group_prefixes[group];
            meshlets += group_prefixes[PrefixStride + group];
        }
        BindlessBufferMutable(LodFrontierBlockState, bindless, pc.LodFrontierBlockStateSlot)[block_id] = {
            nodes, meshlets
        };
    }
}

kernel void LodFrontierPrefix(
    uint lane [[thread_index_in_threadgroup]], device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]],
    constant MeshletCullPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    if (lane != 0u) return;
    device LodFrontierState *states = BindlessBufferMutable(LodFrontierState, bindless, pc.LodFrontierStateSlot);
    const uint block_count = pc.LodSeedLevel != 0u ? pc.WorkBlockCount : states[pc.LodFrontierIndex].BlockCount;
    device LodFrontierBlockState *blocks = BindlessBufferMutable(LodFrontierBlockState, bindless, pc.LodFrontierBlockStateSlot);
    uint node_count = 0u, meshlet_count = 0u;
    for (uint block = 0u; block < block_count; ++block) {
        const LodFrontierBlockState count = blocks[block];
        blocks[block] = {node_count, meshlet_count};
        node_count += count.NodeCount;
        meshlet_count += count.MeshletCount;
    }
    const uint next_block_count = (node_count + CullBlockSize - 1u) / CullBlockSize;
    states[pc.LodFrontierIndex ^ 1u] = {node_count, next_block_count};
    BindlessBufferMutable(MeshDispatchArgs, bindless, pc.LodExpandArgsSlot)[pc.LodFrontierIndex ^ 1u] = {
        next_block_count, 1u, 1u
    };
    device MeshletWorkState *state = BindlessBufferMutable(MeshletWorkState, bindless, pc.WorkStateSlot);
    if (pc.LodSeedLevel != 0u) {
        state[0] = {0u, 0u, 0u};
        if (pc.CoarseCountSlot != InvalidSlot) BindlessBufferMutable(uint, bindless, pc.CoarseCountSlot)[0] = 0u;
    }
    if (pc.LodFinalLevel != 0u) {
        const uint cull_block_count = (meshlet_count + CullBlockSize - 1u) / CullBlockSize;
        state[0].RangeCount = node_count;
        state[0].MeshletCount = meshlet_count;
        state[0].CullBlockCount = cull_block_count;
        BindlessBufferMutable(MeshDispatchArgs, bindless, pc.WorkDispatchArgsSlot)[0] = {cull_block_count, 1u, 1u};
    }
}

kernel void LodFrontierEmit(
    uint lane [[thread_index_in_threadgroup]], uint block_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]],
    SCENE_ARGS,
    constant MeshletCullPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    threadgroup uint *group_prefixes [[threadgroup(0)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const LodWork work = ResolveLodWork(scene, pc, block_id * CullBlockSize + lane);
    uint node_rank = simd_prefix_exclusive_sum(work.ChildCount);
    uint meshlet_rank = simd_prefix_exclusive_sum(work.MeshletCount);
    WriteLodSimdGroupSums(group_prefixes, work, simd_lane, simd_group);
    if (simd_group == 0u) {
        const uint nodes = simd_lane < CullSimdGroups ? group_prefixes[simd_lane] : 0u;
        const uint meshlets = simd_lane < CullSimdGroups ? group_prefixes[PrefixStride + simd_lane] : 0u;
        if (simd_lane < CullSimdGroups) {
            group_prefixes[simd_lane] = simd_prefix_exclusive_sum(nodes);
            group_prefixes[PrefixStride + simd_lane] = simd_prefix_exclusive_sum(meshlets);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const LodFrontierBlockState block = BindlessBuffer(LodFrontierBlockState, bindless, pc.LodFrontierBlockStateSlot)[block_id];
    if (work.ChildCount == 0u) return;
    node_rank += group_prefixes[simd_group];
    uint output = block.NodeCount + node_rank;

    if (pc.LodFinalLevel != 0u) {
        meshlet_rank += group_prefixes[PrefixStride + simd_group];
        const uint work_offset = block.MeshletCount + meshlet_rank;
        BindlessBufferMutable(MeshletWorkRange, bindless, pc.WorkRangeSlot)[output] = {
            BindlessBuffer(LodNode, bindless, SpatialBuffer(bindless, work.Entry.Bases, pc.LodNodeSlot))[work.Entry.Nodes + work.Entry.Node].Live,
            work.Entry.Instance, TreeFirstChild(work.Entry.Node) - work.Entry.FirstMeshlet, work_offset, work.Entry.Bases
        };
        device uint *work_blocks = BindlessBufferMutable(uint, bindless, pc.WorkBlockSlot);
        const uint first_block = (work_offset + CullBlockSize - 1u) / CullBlockSize;
        const uint last_block = (work_offset + work.MeshletCount - 1u) / CullBlockSize;
        for (uint b = first_block; b <= last_block; ++b) work_blocks[b] = output;
        return;
    }

    device LodFrontierEntry *next = BindlessBufferMutable(LodFrontierEntry, bindless, pc.LodFrontierAltSlot);
    if (pc.LodSeedLevel != 0u) {
        const uint instance_slot = BindlessBuffer(uint, bindless, pc.InstanceMapSlot)[work.Entry.Instance];
        const CullInstance instance = ResolveCullInstance(scene, pc, instance_slot);
        device const MeshDisplay &display = scene.Mesh(instance.Mesh).Display;
        next[output] = {
            work.Entry.Instance,
            0u,
            display.LodNodes,
            display.LodFirstMeshlet,
            !InstanceFinestOnly(scene, pc, instance) ? LodCut::Error : instance.Deformed ? LodCut::FinestPosed :
                                                                                           LodCut::Finest,
            display.Bases,
        };
        return;
    }
    LodFrontierEntry child = work.Entry;
    if (AboveMeshlets(child)) {
        next[output] = child;
        return;
    }
    const uint2 live = BindlessBuffer(LodNode, bindless, SpatialBuffer(bindless, child.Bases, pc.LodNodeSlot))[child.Nodes + child.Node].Live;
    const uint first_child = TreeFirstChild(child.Node);
    for (uint w = 0u; w < 2u; ++w) {
        for (uint bits = live[w]; bits != 0u; bits &= bits - 1u) {
            child.Node = first_child + w * 32u + ctz(bits);
            next[output++] = child;
        }
    }
}

kernel void MeshletCullBlockCount(
    uint lane [[thread_index_in_threadgroup]], uint block_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]],
    SCENE_ARGS,
    constant MeshletCullPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    threadgroup uint *group_prefixes [[threadgroup(0)]]
) {
    device MeshletCullBlockState *blocks = BindlessBufferMutable(MeshletCullBlockState, bindless, pc.BlockStateSlot);
    const uint i = block_id * CullBlockSize + lane;
    const CullCandidate candidate = ResolveCullEntry(bindless, pc, block_id, i);
    const VisibleMeshlet work = candidate.Entry;
    uint routes = 0u, coarse = 0u, mesh = InvalidOffset;
    if (work.Instance != InvalidOffset) {
        const uint instance_slot = BindlessBuffer(uint, bindless, pc.InstanceMapSlot)[work.Instance];
        if (instance_slot != InvalidOffset) {
            const Scene scene{bindless, view, theme, workspace};
            const CullInstance instance = ResolveCullInstance(scene, pc, instance_slot);
            mesh = instance.Mesh;
            const RoutedMeshlet routed = pc.SourceVisibleSlot == InvalidSlot ? ClassifyMeshlet(scene, pc, work, candidate.GroupTable, instance_slot, instance) :
                                                                               RoutedMeshlet{SilhouetteRoutes(scene, pc, work, instance_slot, instance, i), false};
            routes = routed.Routes;
            coarse = routed.Routes != 0u && routed.Coarse ? 1u : 0u;
        }
    }
    // Accumulate one value per simdgroup because profiling records only the total.
    if (pc.CoarseCountSlot != InvalidSlot) {
        const uint coarse_count = simd_sum(coarse);
        if (simd_lane == 0u && coarse_count != 0u) {
            atomic_fetch_add_explicit(
                &BindlessBufferMutable(atomic_uint, bindless, pc.CoarseCountSlot)[0], coarse_count, memory_order_relaxed
            );
        }
    }
    for (uint route = 0u; route < CullRouteCount; ++route) {
        const uint present = (routes >> route) & 1u;
        const uint count = simd_sum(present);
        if (simd_lane == 0u) group_prefixes[route * PrefixStride + simd_group] = count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0u && simd_lane == 0u) {
        for (uint route = 0u; route < CullRouteCount; ++route) {
            uint total = 0u;
            for (uint group = 0u; group < CullSimdGroups; ++group) total += group_prefixes[route * PrefixStride + group];
            blocks[block_id].Routes[route] = total;
        }
    }

    if (work.Instance != InvalidOffset) {
        BindlessBufferMutable(MeshletClassification, bindless, pc.ClassificationSlot)[i] = {routes, {work.Instance, work.MeshletAddress, mesh, work.PrimitiveAddress}};
    }
}

kernel void MeshletCullPrefix(
    uint lane [[thread_index_in_threadgroup]], device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]],
    constant MeshletCullPushConstants &pc [[buffer(BufferIndex_PushConstants)]], threadgroup uint *route_totals [[threadgroup(0)]]
) {
    const uint block_count = BindlessBuffer(MeshletWorkState, bindless, pc.WorkStateSlot)[0].CullBlockCount;
    device MeshletCullBlockState *blocks = BindlessBufferMutable(MeshletCullBlockState, bindless, pc.BlockStateSlot);
    device MeshletRouteState *state = BindlessBufferMutable(MeshletRouteState, bindless, pc.RouteStateSlot);
    device MeshDispatchArgs *args = BindlessBufferMutable(MeshDispatchArgs, bindless, pc.DispatchArgsSlot);
    if (lane < CullRouteCount) {
        uint total = 0u;
        for (uint block = 0u; block < block_count; ++block) {
            const uint count = blocks[block].Routes[lane];
            blocks[block].Routes[lane] = total;
            total += count;
        }
        route_totals[lane] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (lane == 0u) {
        uint route_offset = 0u;
        for (uint route = 0u; route < CullRouteCount; ++route) {
            state->Counts[route] = route_totals[route];
            state->Offsets[route] = route_offset;
            route_offset += route_totals[route];
            for (uint chunk = 0u; chunk < pc.DispatchChunkCount; ++chunk) {
                const uint begin = chunk * pc.DispatchChunkSize;
                const uint count = route_totals[route] > begin ? min(route_totals[route] - begin, pc.DispatchChunkSize) : 0u;
                args[route * pc.DispatchChunkCount + chunk] = {count, 1u, 1u};
            }
        }
    }
}

kernel void MeshletCullEmit(
    uint lane [[thread_index_in_threadgroup]], uint block_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]],
    device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]],
    constant MeshletCullPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    threadgroup uint *group_prefixes [[threadgroup(0)]]
) {
    const uint i = block_id * CullBlockSize + lane;
    const bool valid = CullEntryValid(bindless, pc, i);
    const MeshletClassification classification = valid ? BindlessBuffer(MeshletClassification, bindless, pc.ClassificationSlot)[i] : MeshletClassification{0u, {}};
    const uint routes = classification.Routes & ((1u << CullRouteCount) - 1u);

    uint present[CullRouteCount], rank[CullRouteCount];
    for (uint route = 0u; route < CullRouteCount; ++route) {
        present[route] = (routes >> route) & 1u;
        rank[route] = simd_prefix_exclusive_sum(present[route]);
        const uint count = simd_sum(present[route]);
        if (simd_lane == 0u) group_prefixes[route * PrefixStride + simd_group] = count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0u) {
        for (uint route = 0u; route < CullRouteCount; ++route) {
            const uint count = simd_lane < CullSimdGroups ? group_prefixes[route * PrefixStride + simd_lane] : 0u;
            const uint total = simd_sum(count);
            if (simd_lane < CullSimdGroups) group_prefixes[route * PrefixStride + simd_lane] = simd_prefix_exclusive_sum(count);
            if (simd_lane == 0u) group_prefixes[route * PrefixStride + CullSimdGroups] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!valid) return;

    device const MeshletCullBlockState *blocks = BindlessBuffer(MeshletCullBlockState, bindless, pc.BlockStateSlot);
    device const MeshletRouteState *state = BindlessBuffer(MeshletRouteState, bindless, pc.RouteStateSlot);
    device VisibleMeshlet *visible = BindlessBufferMutable(VisibleMeshlet, bindless, pc.VisibleSlot);
    for (uint route = 0u; route < CullRouteCount; ++route) {
        if (present[route] == 0u) continue;
        rank[route] += group_prefixes[route * PrefixStride + simd_group];
        uint output = state->Offsets[route] + blocks[block_id].Routes[route] + rank[route];
        visible[output] = classification.Entry;
    }
}
