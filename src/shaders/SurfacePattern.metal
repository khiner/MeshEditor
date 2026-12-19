// Match lit-pass relaxed math for surface decoding while preserving Inf and NaN behavior.
#pragma METAL fp math_mode(relaxed)
#include "OpCall.metal"
#include "RayPatternHits.h"
#include "gpu/FragmentList.h"

// Reserve once per nonempty SIMD group for pixels with computed material inputs.
kernel void SurfacePatternClassify(
    uint2 pixel [[thread_position_in_grid]],
    texture2d<uint, access::read> visibility [[texture(0)]],
    SCENE_ARGS,
    constant VisibilityShadingPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    device uint *work [[buffer(BufferIndex_PatternWork)]]
) {
    const uint2 extent = uint2(visibility.get_width(), visibility.get_height());
    bool listed = false;
    if (all(pixel < extent)) {
        const ResolvedVisibility resolved = ResolveVisibilityId(visibility.read(pixel).r, bindless, view, theme, workspace, pc);
        const Scene scene{bindless, view, theme, workspace};
        listed = resolved.Valid && (resolved.Draw.PointData.Slot != InvalidSlot || MeshletPrimitiveTopology(resolved.Meshlet) == uint(MeshPrimitiveTopology::Triangle)) &&
            BindlessBuffer(MaterialPattern, bindless, view.PatternSlot)[SurfaceMaterialIndex(scene, resolved)].Program.Index != InvalidOffset;
    }
    const uint rank = simd_prefix_exclusive_sum(uint(listed));
    const uint count = simd_sum(uint(listed));
    uint first = 0u;
    if (simd_is_first() && count != 0u) first = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint *>(work), count, memory_order_relaxed);
    first = simd_broadcast_first(first);
    if (listed) work[SurfacePatternPixels + first + rank] = pixel.y * extent.x + pixel.x;
}

// Writes the dispatch arguments of the listed pixels, in threadgroups of 64.
kernel void SurfacePatternArguments(device uint *work [[buffer(BufferIndex_PatternWork)]]) {
    work[1] = (work[0] + 63u) / 64u;
    work[2] = work[3] = 1u;
}

// Reserve one contiguous block per active SIMD group. Rays reuse the tail after each resume.
inline device uint *PatternOutput(device const BindlessSet &b, constant SceneViewUBO &view, uint entry, uint count, bool ray) {
    auto words = BindlessBufferMutable(uint, b, view.PatternWordSlot);
    if (!view.PatternBase) return words + entry;
    const uint rank = simd_prefix_exclusive_sum(count);
    const uint total = simd_sum(count);
    auto counters = reinterpret_cast<device atomic_uint *>(words);
    uint start = 0;
    if (simd_is_first()) start = atomic_fetch_add_explicit(counters + uint(ray), total, memory_order_relaxed);
    start = simd_broadcast_first(start);
    if (start > view.PatternCapacity || total > view.PatternCapacity - start) {
        if (simd_is_first()) atomic_store_explicit(counters + 2, 1u, memory_order_relaxed);
        words[entry] = 0;
        return nullptr;
    }
    const auto address = view.PatternBase + start + rank;
    words[entry] = address;
    return words + address;
}

template<bool Ray, typename Hit>
inline void CallPattern(OpPrograms programs, const thread Scene &scene, MaterialPattern pattern, const thread Hit &hit, float2 coordinate, device uint *words, float footprint = 1.f, float3 outgoing = 0.f) {
    if (!words) return;
    SurfaceSample sample;
    PrepareSurface<Ray>(sample, scene, pattern, hit, coordinate, footprint);
    thread auto &p = sample.Point;
    if (pattern.Program.Needs & OpNeedsView) p.ViewDirection = Ray ? outgoing : normalize(TowardViewer(scene.View, TransformPoint(*p.World, p.Position)));
    p.SurfaceOutput = words;
    OpRun(programs, scene.B, pattern.Program, p, nullptr);
}

inline void CallSurfacePattern(uint id, uint2 pixel, uint word, OpPrograms programs, device const BindlessSet &bindless, constant SceneViewUBO &view, constant ViewportThemeUbo &theme, constant WorkspaceLights &workspace, VisibilityShadingPushConstants pc, uint needs = InvalidOffset) {
    const ResolvedVisibility resolved = ResolveVisibilityId(id, bindless, view, theme, workspace, pc);
    if (!resolved.Valid || (resolved.Draw.PointData.Slot == InvalidSlot && MeshletPrimitiveTopology(resolved.Meshlet) != uint(MeshPrimitiveTopology::Triangle))) return;
    const Scene scene{bindless, view, theme, workspace};
    MaterialPattern pattern = BindlessBuffer(MaterialPattern, bindless, view.PatternSlot)[SurfaceMaterialIndex(scene, resolved)];
    if (pattern.Program.Index == InvalidOffset) return;
    auto out = PatternOutput(bindless, view, word, pattern.Words, false);
    if (needs != InvalidOffset) pattern.Program.Needs = needs;
    CallPattern<false>(programs, scene, pattern, resolved, float2(pixel) + 0.5f, out);
}

constant uint PrimaryNeeds [[function_constant(PrimaryNeedsConstant)]];
kernel void SurfacePatternDriver(
    uint thread_id [[thread_position_in_grid]],
    texture2d<uint, access::read> visibility [[texture(0)]],
    SCENE_ARGS,
    constant VisibilityShadingPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    OpPrograms programs [[buffer(BufferIndex_Programs)]],
    device const uint *work [[buffer(BufferIndex_PatternWork)]]
) {
    if (thread_id >= work[0]) return;
    const uint width = visibility.get_width(), at = work[SurfacePatternPixels + thread_id];
    const uint2 pixel(at % width, at / width);
    CallSurfacePattern(visibility.read(pixel).r, pixel, PatternPixelWord(view, pixel), programs, bindless, view, theme, workspace, pc, PrimaryNeeds);
}

// Write each fragment's material outputs in order at its entry using the triangle surface under its pixel.
kernel void SurfacePatternFragmentDriver(
    uint entry [[thread_position_in_grid]],
    SCENE_ARGS,
    constant VisibilityShadingPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    OpPrograms programs [[buffer(BufferIndex_Programs)]]
) {
    device const uint *words = BindlessBuffer(uint, bindless, view.FragmentListSlot);
    if (entry >= min(words[0], view.FragmentCapacity)) return;
    device const uint *listed = words + FragmentEntryWord(view, entry);
    CallSurfacePattern(listed[0], FragmentPixel(view, listed[2]), PatternFragmentWord(view, entry), programs, bindless, view, theme, workspace, pc);
}

// List patterned surfaces behind blended pixels for fragment driver evaluation.
kernel void SurfacePatternUnderList(
    uint2 pixel [[thread_position_in_grid]],
    texture2d<uint, access::read> visibility [[texture(0)]],
    texture2d<uint, access::read> behind [[texture(1)]],
    SCENE_ARGS,
    constant VisibilityShadingPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    if (any(pixel >= uint2(visibility.get_width(), visibility.get_height()))) return;
    const uint id = behind.read(pixel).r;
    if (id == visibility.read(pixel).r) return;
    const ResolvedVisibility resolved = ResolveVisibilityId(id, bindless, view, theme, workspace, pc);
    if (!resolved.Valid || (resolved.Draw.PointData.Slot == InvalidSlot && MeshletPrimitiveTopology(resolved.Meshlet) != uint(MeshPrimitiveTopology::Triangle))) return;
    const Scene scene{bindless, view, theme, workspace};
    if (BindlessBuffer(MaterialPattern, bindless, view.PatternSlot)[SurfaceMaterialIndex(scene, resolved)].Program.Index == InvalidOffset) return;
    ListFragment(BindlessBufferMutable(uint, bindless, view.FragmentListSlot), view, pixel, id);
}

// Writes the dispatch arguments of the ray samples a hit kernel listed, and clears the list for the next hit kernel.
kernel void SurfacePatternHitArguments(SCENE_ARGS, device uint *hits [[buffer(BufferIndex_PatternHits)]]) {
    if (view.PatternBase) {
        auto words = BindlessBufferMutable(uint, bindless, view.PatternWordSlot);
        words[1] = words[0];
    }
    const uint count = hits[0];
    hits[PatternHitsListed] = count;
    hits[1] = (count + 63u) / 64u;
    hits[2] = hits[3] = 1u;
    hits[0] = 0u;
}

// Write first-hit material outputs in order to each sample's ring storage.
kernel void SurfacePatternHitDriver(
    uint listed [[thread_position_in_grid]],
    SCENE_ARGS,
    instance_acceleration_structure acceleration [[buffer(5)]],
    device const RayTracingInstance *instances [[buffer(6)]],
    device const RayLightingSample *queue [[buffer(11)]],
    device const uint *hits [[buffer(BufferIndex_PatternHits)]],
    OpPrograms programs [[buffer(BufferIndex_PatternPrograms)]]
) {
    if (listed >= hits[PatternHitsListed]) return;
    const uint2 entry = PatternHitEntry(hits, listed);
    const RayLightingSample sample = queue[entry.x];
    const Scene scene{bindless, view, theme, workspace};
    const RayGeometry geometry{acceleration, instances};
    const uint4 hit = PatternHitIdentity(sample, entry.y);
    const auto triangle = ResolveRayTriangle(scene, geometry, hit.x, hit.y);
    const MaterialPattern pattern = BindlessBuffer(MaterialPattern, bindless, view.PatternSlot)[triangle.Material(scene)];
    auto out = PatternOutput(bindless, view, PatternRingWord(view, listed), pattern.Words, true);
    CallPattern<true>(programs, scene, pattern, triangle, as_type<float2>(hit.zw), out, sample.OriginFootprint.w, -sample.DirectionPdf.xyz);
}
