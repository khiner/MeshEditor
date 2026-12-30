#include "MeshletResolve.metal"
#include "OrderedFloat.metal"
#include "PointSurface.metal"
#include "PyramidOcclusion.metal"
#include "RadixSort.metal"
#include "VisibilityDecode.metal"
#include "gpu/SplatList.h"
#include "gpu/VisibilityId.h"
#include "tonemapping.metal"

#define SPLAT_ARGS SCENE_ARGS, constant SplatPushConstants &pc [[buffer(BufferIndex_PushConstants)]]

// Box filter of a pixel, as the variance that training adds to each splat.
constant float PixelVariance = .3f;
constant float LeastOpacity = 1.f / 255.f;
constant half FullOpacity = .996h;

inline float DepthAt(const thread Scene &scene, float distance) {
    const float3 forward = -(float3(0, 0, 1) * scene.View.ViewRotation.Unpack());
    const float4 clip = scene.ViewProj() * float4(float3(scene.View.CameraPosition) + forward * distance, 1.f);
    return clip.z / clip.w;
}

kernel void SplatPrepare(SPLAT_ARGS) {
    const MeshletRouteState routes = BindlessBuffer(MeshletRouteState, bindless, pc.Meshlets.RouteStateSlot)[0];
    const uint entries = min(routes.Counts[pc.Meshlets.Route] * MeshletSplats, pc.Capacity);
    BindlessBufferMutable(SplatListState, bindless, pc.StateSlot)[0] = {
        .FirstMeshlet = routes.Offsets[pc.Meshlets.Route],
        .Entries = entries,
        .Least = ~0u,
        .Most = 0u,
        .ProjectGroups = {{(entries + SplatProjectGroup - 1u) / SplatProjectGroup, 1u, 1u}},
        .EntryGroups = {{(entries + SplatSortGroup - 1u) / SplatSortGroup, 1u, 1u}},
        .SplatGroups = {{0u, 1u, 1u}},
        .Corners = 4u,
    };
}

// Space the steps of a sort key by the pixel footprint in perspective and around the target in a parallel view.
inline float SortValue(constant SceneViewUBO &view, float distance) {
    if (view.ScreenPixelScale > 0.f) return log2(distance);
    const float target = view.CameraFar - view.TargetDepth * (view.CameraFar - view.CameraNear);
    return asinh((distance - target) / -view.ScreenPixelScale);
}

struct SplatEntry {
    ProjectedSplat Splat;
    uint Value;
    bool Hidden;
};
inline SplatEntry ProjectSplat(const thread Scene &scene, constant SplatPushConstants &pc, uint entry) {
    const SplatEntry culled{{}, CulledSplat, false};
    constant SceneViewUBO &view = scene.View;
    const MeshletWork work = ResolveMeshletWork(scene, pc.Meshlets, entry / MeshletSplats);
    const uint element = entry % MeshletSplats;
    if (!work.Valid || element >= work.Meshlet.TriangleCount || MeshletElementHidden(scene, work, pc.Meshlets, element)) return culled;
    const uint handle = MeshletSourceVertex(work.Payloads, work.Meshlet, element);
    device const SplatLayers &layers = scene.SplatsOf(work.Draw);
    const Affine world = MeshletWorld(scene, work.Draw);
    const float3 position = TransformPoint(world, scene.GetLocalPosition(work.Draw, handle));
    const float4x4 to_clip = scene.ViewProj();
    const float4 clip = to_clip * float4(position, 1.f);
    if (clip.w <= 0.f || clip.z <= 0.f || clip.z > clip.w || CameraClipped(scene, position)) return culled;

    // Project the axes by the slope of the projection at the center.
    const float2 size = float2(view.ViewportSize), ndc = clip.xy / clip.w, bounded = clamp(ndc, -1.3f, 1.3f);
    const float3 row_w = float3(to_clip[0].w, to_clip[1].w, to_clip[2].w);
    const float3 to_x = (float3(to_clip[0].x, to_clip[1].x, to_clip[2].x) - bounded.x * row_w) * (size.x * .5f / clip.w);
    const float3 to_y = (float3(to_clip[0].y, to_clip[1].y, to_clip[2].y) - bounded.y * row_w) * (size.y * -.5f / clip.w);
    const SplatAxes axes = ReadSplatAxes(scene.B, layers.Shape, handle);
    const float3x3 linear = world.Linear.Unpack();
    float3x3 sides = linear * axes.Rotation;
    // Coarse clusters hold the scale of each splat over its original.
    const float scale = MeshletCoarse(work.Meshlet) ? as_type<float>(work.Payloads.TriangleIds[work.Meshlet.TriangleOffset + element]) : 1.f;
    for (uint k = 0; k < 3u; ++k) sides[k] *= scale * axes.Scale[k];
    const float3 x = to_x * sides, y = to_y * sides;
    const float covered_xx = dot(x, x), covered_yy = dot(y, y), xy = dot(x, y);
    const float xx = covered_xx + PixelVariance, yy = covered_yy + PixelVariance;

    // The wider splat keeps its total opacity.
    const float share = sqrt(max(covered_xx * covered_yy - xy * xy, 0.f) / (xx * yy - xy * xy));
    const float opacity = SplatOpacity(scene.B, layers.Opacities, handle) * share;
    const float2 center = ndc_to_uv(ndc) * size, reach = SplatExtent * sqrt(float2(xx, yy));
    if (!(opacity >= LeastOpacity) || any(center + reach < 0.f) || any(center - reach > size)) return culled;

    const float3 from_camera = position - float3(view.CameraPosition);
    const float distance = -(view.ViewRotation.Unpack() * from_camera).z;
    const float ordered = pc.Flags & SplatByDistance ? length(from_camera) : distance;
    const uint value = OrderedBits(SortValue(view, ordered));
    if (pc.PyramidSlot != InvalidSlot && RectPastPyramid(scene, pc.PyramidSlot, center - reach, center + reach, DepthAt(scene, distance))) return {{}, value, true};

    const float middle = (xx + yy) * .5f, spread = sqrt((xx - yy) * (xx - yy) * .25f + xy * xy);
    const float major = middle + spread;
    const float2 direction = abs(xy) > 1e-6f ? normalize(float2(xy, major - xx)) : xx >= yy ? float2(1, 0) :
                                                                                              float2(0, 1);
    const bool matte = (scene.InstanceStates(view.InstanceStateSlot)[work.Draw.FirstInstance] & InstanceMatte) != 0u;
    float3 color = matte ? float3(0) : SplatColor(scene, layers, linear, handle, -TowardViewer(view, position));
    if (PointShape(scene, work.Draw).SplatFlags & ~pc.Flags & SplatLinear) color = EncodeSrgb(color);

    return {
        {
            .Center = center,
            .Major = direction * sqrt(major) * SplatExtent,
            .Minor = sqrt(max(middle - spread, .05f)) * SplatExtent,
            .Distance = distance,
            .Color = as_type<uint2>(half4(half3(color), half(matte ? -opacity : opacity))),
        },
        value,
        false,
    };
}

kernel void SplatProject(SPLAT_ARGS, uint entry [[thread_position_in_grid]], uint sl [[thread_index_in_simdgroup]]) {
    device SplatListState &state = BindlessBufferMutable(SplatListState, bindless, pc.StateSlot)[0];
    uint value = CulledSplat;
    if (entry < state.Entries) {
        const auto projected = ProjectSplat(Scene{bindless, view, theme, workspace}, pc, entry);
        value = projected.Value;
        const bool listed = value != CulledSplat && !projected.Hidden;
        BindlessBufferMutable(uint, bindless, pc.ValueSlot)[entry] = listed ? value : CulledSplat;
        if (listed) BindlessBufferMutable(ProjectedSplat, bindless, pc.SplatSlot)[entry] = projected.Splat;
    }
    // Hidden splats count toward the range so that the order of the others is the same without a pyramid.
    const uint least = simd_min(value), most = simd_max(value == CulledSplat ? 0u : value);
    if (sl == 0u && least != CulledSplat) {
        atomic_fetch_min_explicit(AtomicWord(&state.Least), least, memory_order_relaxed);
        atomic_fetch_max_explicit(AtomicWord(&state.Most), most, memory_order_relaxed);
    }
}

// The first pass reads the entries themselves and drops culled ones.
struct SplatSort {
    device const uint *Values;
    device uint *Order, *Temporary, *Histogram, *Totals;
    uint Count, Blocks, Shift;
    float Least, Scale;
    bool Odd, First;
    bool Present(uint i) const { return i < Count && (!First || Values[i] != CulledSplat); }
    uint Source(uint i) const { return First ? i : (Odd ? Temporary : Order)[i]; }
    uint Key(uint source) const { return min(uint((OrderedFloat(Values[source]) - Least) * Scale), 65535u); }
};
inline SplatSort SortOf(device const BindlessSet &bindless, constant SplatPushConstants &pc) {
    device SplatListState &state = BindlessBufferMutable(SplatListState, bindless, pc.StateSlot)[0];
    const uint count = pc.Pass ? state.Splats : state.Entries;
    const float least = OrderedFloat(state.Least), span = OrderedFloat(state.Most) - least;
    return {
        BindlessBuffer(uint, bindless, pc.ValueSlot),
        BindlessBufferMutable(uint, bindless, pc.OrderSlot),
        BindlessBufferMutable(uint, bindless, pc.TemporarySlot),
        BindlessBufferMutable(uint, bindless, pc.HistogramSlot),
        &state.Totals[0],
        count,
        (count + SplatSortGroup - 1u) / SplatSortGroup,
        pc.Pass * 4u,
        least,
        span > 0.f ? 65535.f / span : 0.f,
        (pc.Pass & 1u) != 0u,
        pc.Pass == 0u,
    };
}

kernel void SplatSortHistogram(
    device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]], constant SplatPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    uint lane [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]], threadgroup atomic_uint *counts [[threadgroup(0)]]
) {
    RadixHistogram(SortOf(bindless, pc), lane, group, counts);
}

kernel void SplatSortPrefix(
    device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]], constant SplatPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    uint lane [[thread_index_in_threadgroup]], uint sl [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint digit [[threadgroup_position_in_grid]], threadgroup uint *sums [[threadgroup(0)]]
) {
    RadixPrefix(SortOf(bindless, pc), lane, digit, sl, sg, sums);
}

kernel void SplatSortScatter(
    device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]], constant SplatPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    uint lane [[thread_index_in_threadgroup]], uint sl [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]], threadgroup uint *groups [[threadgroup(0)]]
) {
    RadixScatter(SortOf(bindless, pc), lane, group, sl, sg, groups);
}

// Size the work after the first pass.
kernel void SplatCount(device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]], constant SplatPushConstants &pc [[buffer(BufferIndex_PushConstants)]]) {
    device SplatListState &state = BindlessBufferMutable(SplatListState, bindless, pc.StateSlot)[0];
    uint count = 0;
    for (uint digit = 0; digit < 16u; ++digit) count += state.Totals[digit];
    state.Splats = count;
    state.SplatGroups[0] = (count + SplatSortGroup - 1u) / SplatSortGroup;
}

struct SplatVaryings {
    float4 Position [[position]];
    float2 Offset [[center_no_perspective]]; // In standard deviations
    half4 Color [[flat]];
    float Distance [[flat]];
    uint Entry [[flat]];
};
inline SplatVaryings SplatCorner(const thread Scene &scene, constant SplatPushConstants &pc, uint corner, uint instance, float extent) {
    const uint entry = BindlessBuffer(uint, scene.B, pc.OrderSlot)[instance];
    device const ProjectedSplat &splat = BindlessBuffer(ProjectedSplat, scene.B, pc.SplatSlot)[entry];
    const float2 offset = float2(corner & 1u ? 1.f : -1.f, corner & 2u ? 1.f : -1.f) * extent;
    const float2 major = float2(splat.Major) / SplatExtent, minor = float2(-major.y, major.x) * (splat.Minor / SplatExtent / length(major));
    const float2 pixel = float2(splat.Center) + offset.x * major + offset.y * minor;
    const float2 ndc = pixel / float2(scene.View.ViewportSize) * float2(2, -2) + float2(-1, 1);
    return {float4(ndc, DepthAt(scene, splat.Distance), 1.f), offset, as_type<half4>(uint2(splat.Color)), splat.Distance, entry};
}
inline uint SplatId(device const BindlessSet &bindless, constant SplatPushConstants &pc, uint entry) {
    const uint first = BindlessBuffer(SplatListState, bindless, pc.StateSlot)->FirstMeshlet;
    return ((first + entry / MeshletSplats) << uint(VisibilityId::TriangleBits)) | (entry % MeshletSplats * 2u);
}

constant bool Holdouts [[function_constant(uint(SplatConstant::Holdouts))]];
constant bool Distances [[function_constant(uint(SplatConstant::Distances))]];
constant bool Split [[function_constant(uint(SplatConstant::Split))]];
constant bool Ids [[function_constant(uint(SplatConstant::Ids))]];

// Colors are display values premultiplied by opacity.
struct SplatTarget {
    half2 Holdout [[color(5), raster_order_group(0), function_constant(Holdouts)]];
    half4 Front [[color(0), raster_order_group(0)]];
    float2 Distance [[color(1), raster_order_group(0), function_constant(Distances)]]; // Of the front and back layers, times their opacity
    uint Id [[color(2), raster_order_group(0), function_constant(Ids)]]; // The splat that takes the front layer past half opacity
    half4 Back [[color(3), raster_order_group(0), function_constant(Split)]];
    float Glass [[color(4), raster_order_group(0), function_constant(Split)]]; // Depth of the nearest transparent surface, which splits the layers
};

vertex SplatVaryings SplatVertex(SPLAT_ARGS, uint corner [[vertex_id]], uint instance [[instance_id]]) {
    return SplatCorner(Scene{bindless, view, theme, workspace}, pc, corner, instance, SplatExtent);
}

[[early_fragment_tests]] fragment SplatTarget SplatFragment(
    SplatVaryings in [[stage_in]], SplatTarget target,
    device const BindlessSet &bindless [[buffer(BufferIndex_Bindless)]], constant SplatPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const float r = dot(in.Offset, in.Offset);
    if (target.Front.a > FullOpacity || r > SplatExtent * SplatExtent) return target;
    const bool back = Split && in.Position.z < target.Glass;
    const half covered = back ? target.Back.a : target.Front.a;
    if (covered > FullOpacity) return target;
    const half alpha = abs(in.Color.a) * half(exp(-.5f * r)) * (1.h - covered);
    const half4 added = half4(in.Color.rgb * alpha, alpha);
    if (back) target.Back += added;
    else target.Front += added;
    if (Holdouts && in.Color.a < 0.h) target.Holdout[back ? 1 : 0] += alpha;
    if (Distances) target.Distance[back ? 1 : 0] += float(alpha) * in.Distance;
    if (Ids && !back && covered < .5h && covered + alpha >= .5h) target.Id = SplatId(bindless, pc, in.Entry);
    return target;
}

struct SplatGlass {
    float Depth [[color(4), raster_order_group(0)]];
};
fragment SplatGlass SplatGlassFragment(
    float4 position [[position]], uint key [[primitive_id]], SplatGlass nearest,
    SCENE_ARGS, constant VisibilityShadingPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    float depth = position.z;
    // A point proxy is projected onto the near plane.
    if (depth == 1.f) {
        const auto resolved = ResolveVisibilityPrimitive(key, bindless, view, pc);
        if (resolved.Draw.PointData.Slot != InvalidSlot) {
            const auto hit = TracePoint(Scene{bindless, view, theme, workspace}, resolved.Draw, MeshletSourceVertex(resolved.Payloads, resolved.Meshlet, resolved.LocalTriangle / 2u), position.xy);
            depth = hit.Valid ? hit.Depth : 0.f;
        }
    }
    return {max(nearest.Depth, depth)};
}

// Average the layers of jittered frames and shutter samples, with sRGB colors in place of linear ones.
kernel void SplatResolve(
    texture2d<float, access::read_write> layer [[texture(0)]], texture2d<float, access::read_write> mean [[texture(1)]],
    constant SplatResolvePushConstants &pc [[buffer(BufferIndex_PushConstants)]], uint2 pixel [[thread_position_in_grid]]
) {
    float4 color = layer.read(pixel);
    if (pc.Linear && color.a > 0.f) color.rgb = EncodeSrgb(color.rgb / color.a) * color.a;
    if (pc.Weight < 1.f) color = mix(mean.read(pixel), color, pc.Weight);
    mean.write(color, pixel);
}

// Weigh a frame's scene by the part that splats leave visible, before frames are averaged.
// The alpha holds this weight, so the background joins the scene first.
kernel void SplatWeigh(
    SCENE_ARGS, texture2d<float, access::read_write> scene [[texture(0)]], texture2d<float, access::read> layer [[texture(1)]],
    constant SplatBlendPushConstants &pc [[buffer(BufferIndex_PushConstants)]], uint2 pixel [[thread_position_in_grid]]
) {
    const float4 color = scene.read(pixel);
    float3 whole = color.rgb;
    if (color.a < 1.f) {
        const float association = color.a > 0.f ? color.a : 1.f;
        const float3 shown = SceneToDisplay(color.rgb / association, pc.ToneMap != 0u) * association + (1.f - color.a) * float3(theme.Colors.Background);
        whole = DisplayToScene(shown, pc.ToneMap != 0u);
    }
    const float seen = 1.f - layer.read(pixel).a;
    scene.write(float4(whole * seen, seen), pixel);
}
kernel void SplatUnweigh(texture2d<float, access::read_write> scene [[texture(0)]], uint2 pixel [[thread_position_in_grid]]) {
    const float4 color = scene.read(pixel);
    scene.write(float4(color.rgb / max(color.a, 1e-4f), 1.f), pixel);
}

// Blend a layer over a scene color, which has the exposure except in the background that glass refracts.
fragment float4 SplatBlendFragment(
    float4 position [[position]], float4 scene [[color(0)]],
    texture2d<float, access::read> holdout [[texture(1), function_constant(Holdouts)]],
    texture2d<float, access::read> layer [[texture(0)]], constant SplatBlendPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const float4 blended = BlendDisplay(layer.read(uint2(position.xy)), float4(scene.rgb * pc.Exposure, scene.a), pc.ToneMap != 0u, Holdouts ? holdout.read(uint2(position.xy))[pc.Back] : 0.f);
    return float4(blended.rgb / pc.Exposure, blended.a);
}

// Write the mean depth of opaque enough splats for overlays and motion vectors.
struct SplatSurface {
    uint Id [[color(0), function_constant(Ids)]];
    float Depth [[depth(any)]];
};
fragment SplatSurface SplatSurfaceFragment(
    float4 position [[position]], SCENE_ARGS,
    texture2d<float, access::read> front [[texture(0)]], texture2d<float, access::read> distance [[texture(1)]],
    texture2d<uint, access::read> ids [[texture(2), function_constant(Ids)]]
) {
    const uint2 pixel = uint2(position.xy);
    const float alpha = front.read(pixel).a;
    if (alpha < .5f) discard_fragment();
    SplatSurface out;
    if (Ids) out.Id = ids.read(pixel).r;
    // Half floats round the distance, so stay behind the points and outlines of the splats.
    out.Depth = DepthAt(Scene{bindless, view, theme, workspace}, distance.read(pixel).r / alpha * 1.001f);
    return out;
}

struct SplatOutlineVaryings {
    float4 Position [[position]];
    float2 Offset [[center_no_perspective]];
    uint ObjectId [[flat]];
};
// Outlines treat each splat of a selected cloud as solid within one standard deviation.
vertex SplatOutlineVaryings SplatOutlineVertex(SPLAT_ARGS, uint corner [[vertex_id]], uint instance [[instance_id]]) {
    const Scene scene{bindless, view, theme, workspace};
    const auto splat = SplatCorner(scene, pc, corner, instance, 1.f);
    const auto work = ResolveMeshletWork(scene, pc.Meshlets, splat.Entry / MeshletSplats);
    // The instances of other clouds have no area.
    return {work.Valid ? splat.Position : float4(0, 0, 0, 1), splat.Offset, work.Instance.ObjectId};
}
fragment float2 SplatOutlineFragment(SplatOutlineVaryings in [[stage_in]]) {
    if (dot(in.Offset, in.Offset) > 1.f) discard_fragment();
    return float2(in.Position.z, float(in.ObjectId));
}
