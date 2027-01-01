#pragma METAL fp math_mode(relaxed)
// Draw volumes by marching each covered pixel through their grids.
#include "ScreenSpace.metal"
#include "SelectionObjectQuery.metal"
#include "VolumeMarch.h"
#include "gpu/FragmentList.h"
#include "tonemapping.metal"

// The layers of splats in the view: none, a front one, or one on each side of the nearest transparent surface.
constant uint SplatLayers [[function_constant(VolumeSplatsConstant)]];
constant bool HasSplats = SplatLayers > 0u;
constant bool HasBackSplats = (SplatLayers & 2u) != 0;
constant bool HasHoldouts = (SplatLayers & 4u) != 0;
#define SPLAT_LAYER_ARGS texture2d<float, access::read> splat_holdout [[texture(6), function_constant(HasHoldouts)]], texture2d<float, access::read> front_splats [[texture(3), function_constant(HasSplats)]], texture2d<float, access::read> back_splats [[texture(4), function_constant(HasBackSplats)]], texture2d<float, access::read> splat_distance [[texture(5), function_constant(HasSplats)]]

// The distance along a ray to a layer's mean distance along the view direction, which `weighted` holds times the opacity.
inline float LayerDistance(const thread Scene &scene, VolumeRay ray, float weighted, float alpha) {
    return weighted / (alpha * -(scene.View.ViewRotation.Unpack() * ray.Direction).z);
}

constant uint GatherTracks = 8u;

// The mean coefficients of a cube, from up to `taps` voxels per side.
// They treat light that scatters forward as unscattered. No tap is past `limit`.
inline VolumeSample MeanCoefficients(const thread Scene &scene, device const VolumeDraw &draw, uint terms, float4 cube, uint taps, float3 limit) {
    const uint n = clamp(uint(ceil(cube.w)), 1u, taps);
    VolumeSample sum{};
    for (uint i = 0; i < n * n * n; ++i) {
        const auto sample = ReadVolume(scene, draw, terms, min(cube.xyz + (float3(BoxPlace(i, uint3(n))) + .5f) * (cube.w / float(n)), limit), float3(1), float3(.5f));
        const float g = MeanCosine(sample);
        const float3 scattering = (1.f - ForwardShare(g)) * sample.Scattering;
        sum.Extinction += ReducedExtinction(sample);
        sum.Scattering += scattering;
        sum.Emission += sample.Emission;
        sum.Phase += ReducedCosine(g) * scattering;
    }
    const float weight = 1.f / float(n * n * n);
    return {sum.Extinction * weight, sum.Scattering * weight, sum.Emission * weight, sum.Phase * weight, 0.f, 0.f};
}

// The last cells of a row can extend past the bounds of a mesh, whose fog doesn't fade there.
inline float3 CellLimit(device const VolumeDraw &draw) { return Interiors && draw.Interior != VolumeInterior::None ? float3(draw.Bounds.Max) - .5f : float3(VolumeFar); }

// Return the light that arrives along a ray from gather cells, read once per cell of distance, and what passes from beyond them.
__attribute__((always_inline)) inline VolumeLightSum GatherLight(const thread Scene &scene, float3 position, float3 direction, float end, float jitter, thread uint &rng) {
    constant VolumeSlots &slots = scene.View.Volumes;
    device const VolumeSource *sources = BindlessBuffer(VolumeSource, scene.B, slots.Sources);
    const float3 inverse = InverseDirection(direction);
    float3 light(0), through(1);
    for (float t = 0.f; t < end; FinishStackWrites()) {
        VolumeTrack tracks[GatherTracks];
        uint count = 0;
        float stop = end;
        for (uint i = 0; i < slots.Count; ++i, FinishStackWrites()) {
            if (MissesVolume(scene, i, position, inverse, t, end)) continue;
            device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, scene.B, slots.Draws)[i];
            device const VolumeView &view = BindlessBuffer(VolumeView, scene.B, slots.Views)[i];
            const float3 origin = TransformPoint(view.VoxelFromWorld, position), d = view.VoxelFromWorld.Linear.Unpack() * direction;
            const float2 crossed = CrossBox(origin, d, float3(draw.Bounds.Min), float3(draw.Bounds.Max)), range(max(crossed.x, t), min(crossed.y, end));
            if (range.y <= range.x) continue;
            // Go up to the first volume left out.
            const VolumeTrack track{origin, d, range.x, range.y, 0.f, draw.GatherSide / length(d), 0.f, i};
            InsertTrack(tracks, GatherTracks, count, stop, track);
        }
        if (count == 0u) break;
        // More volumes than tracks overlap here, so the farthest of them are missing.
        if (stop <= t) stop = end;
        while (t < stop) {
            float dt = VolumeFar, next = stop;
            for (uint k = 0; k < count; ++k, FinishStackWrites()) {
                if (tracks[k].Exit <= t) continue;
                if (tracks[k].Enter > t) next = min(next, tracks[k].Enter);
                else dt = min(dt, min(tracks[k].Step, tracks[k].Exit - t));
            }
            if (dt == VolumeFar) {
                t = next;
                continue;
            }
            dt = max(min(dt, next - t), 1e-4f * tracks[0].Step);
            const float s = t + jitter * dt;
            float3 extinction(0), sent(0);
            for (uint k = 0; k < count; ++k, FinishStackWrites()) {
                if (tracks[k].Enter > s || tracks[k].Exit <= s) continue;
                device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, scene.B, slots.Draws)[tracks[k].Draw];
                device const VolumeSource &source = sources[VolumeGatherCell(draw, tracks[k].Origin + tracks[k].Direction * s, RayRandom3(rng))];
                extinction += UnpackSharedExponent(source.Extinction);
                float3 gradient(0);
                for (uint a = 0; a < 3u; ++a) gradient += direction[a] * (float3(uint3(source.Gradient[a], source.Gradient[a] >> 10u, source.Gradient[a] >> 20u) & 1023u) - 511.f);
                sent += float3(source.Mean) + source.Scale / 511.f * gradient;
            }
            const float3 optical = extinction * dt, passed = exp(-optical);
            light += through * sent * select(dt * (1.f - .5f * optical), (1.f - passed) / extinction, optical > 1e-4f);
            through *= passed;
            if (max3(through.x, through.y, through.z) < VolumeOpaque) return {light, float3(0)};
            t += dt;
            FinishStackWrites();
        }
    }
    return {light, through};
}

// Add a multiple of one light field to another.
template<typename Field>
inline void AddScaled(device VolumeLightField &to, float3 scale, const Field from) {
    to.Mean = float3(to.Mean) + scale * float3(from.Mean);
    for (uint a = 0; a < 3u; ++a) to.Gradient[a] = float3(to.Gradient[a]) + scale * float3(from.Gradient[a]);
}
inline float3 Dot(device const VolumeLightField &a, device const VolumeLightField &b) {
    return float3(a.Mean) * float3(b.Mean) + float3(a.Gradient[0]) * float3(b.Gradient[0]) + float3(a.Gradient[1]) * float3(b.Gradient[1]) + float3(a.Gradient[2]) * float3(b.Gradient[2]);
}

// The tiles of a view per axis.
inline uint2 TileCount(constant SceneViewUBO &view) { return (uint2(view.ViewportSize) + VolumeTileSize - 1u) / VolumeTileSize; }
// The offset of a tile's bits.
inline uint TileMask(constant SceneViewUBO &view, uint tile) {
    const uint2 count = TileCount(view);
    return VolumeTileHeader + count.x * count.y + tile * ((view.Volumes.Count + 31u) / 32u);
}

kernel void VolumePrepare(SCENE_ARGS, device uint *tiles [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    const Scene scene{bindless, view, theme, workspace};
    if (i == 0u) {
        const uint header[VolumeTileHeader] = {0, 1, 1, 4, 0, 0, 0};
        for (uint w = 0; w < VolumeTileHeader; ++w) tiles[w] = header[w];
    }
    const VolumeDraw draw = BindlessBuffer(VolumeDraw, bindless, view.Volumes.Draws)[i];
    VolumeView out;
    bool valid = true;
    out.ObjectFromVoxel = draw.ObjectFromVoxel;
    if (Interiors && draw.Interior != VolumeInterior::None) {
        const AABB box = BindlessBuffer(AABB, bindless, view.Volumes.Boxes)[draw.Instance];
        const float3 lo = float3(box.Min), size = float3(box.Max) - lo;
        valid = all(size > 0.f) && !is_null_primitive_acceleration_structure(ShapeOf(scene, i));
        const float3 side = size / float3(draw.Bounds.Max);
        out.ObjectFromVoxel = MakeAffine(float3x3(float3(side.x, 0.f, 0.f), float3(0.f, side.y, 0.f), float3(0.f, 0.f, side.z)), lo);
    }
    const float3x3 moved = draw.VoxelFromVelocity.Unpack();
    const float3 reach = (abs(moved[0]) + abs(moved[1]) + abs(moved[2])) * draw.Speed * max(abs(view.VolumeShutter.x), abs(view.VolumeShutter.y));
    out.Swept.Min = float3(draw.Bounds.Min) - reach;
    out.Swept.Max = float3(draw.Bounds.Max) + reach;
    const bool moves = PlacementsMove(scene);
    Affine poses[3]; // From voxels to the world, at the time of the view and when the shutter opens and closes
    for (uint k = 0; k < 3u; ++k) {
        const Affine model = k && moves ? Affine(BindlessBuffer(Affine, bindless, k == 1u ? view.Volumes.OpenModels : view.Volumes.CloseModels)[draw.Instance]) : scene.Model(draw.Instance);
        poses[k] = Compose(model, out.ObjectFromVoxel);
        bool placed;
        const Affine to_voxel = InverseAffine(poses[k], placed);
        (k ? out.VoxelFromWorldAt[k - 1u] : out.VoxelFromWorld) = to_voxel;
        valid = valid && placed;
    }
    out.WorldFromVoxel = poses[0];
    out.Valid = valid;
    out.Pixels = uint4(0);
    // Rays miss a point.
    AABB world;
    world.Min = world.Max = float3(VolumeFar);
    if (valid) {
        world.Max = float3(-VolumeFar);
        const float2 size = float2(view.ViewportSize);
        const float4x4 to_clip = scene.ViewProj();
        float2 lo(VolumeFar), hi(-VolumeFar);
        const uint corners = moves ? 24u : 8u;
        uint behind = 0;
        for (uint corner = 0; corner < corners; ++corner, FinishStackWrites()) {
            const float3 voxel = select(float3(out.Swept.Min), float3(out.Swept.Max), bool3(corner & 1u, corner & 2u, corner & 4u));
            const float3 p = TransformPoint(poses[corner / 8u], voxel);
            world.Min = min(float3(world.Min), p);
            world.Max = max(float3(world.Max), p);
            const float4 clip = to_clip * float4(p, 1.f);
            if (clip.w <= 0.f || clip.z > clip.w) {
                ++behind;
                continue;
            }
            const float2 pixel = ndc_to_uv(clip.xy / clip.w) * size;
            lo = min(lo, pixel);
            hi = max(hi, pixel);
        }
        if (behind && behind < corners) lo = float2(0), hi = size;
        if (all(hi > 0.f) && all(lo < size) && !(scene.InstanceStates(view.InstanceStateSlot)[draw.Instance] & InstanceCameraHidden)) out.Pixels = uint4(uint2(max(floor(lo), 0.f)), uint2(min(ceil(hi), size)));
    }
    BindlessBufferMutable(VolumeView, bindless, view.Volumes.Views)[i] = out;
    BindlessBufferMutable(AABB, bindless, view.Volumes.Worlds)[i] = world;
}

// List the tiles that a volume or a transparent surface covers, or all of them with splats, and the volumes of each tile.
kernel void VolumeTiles(SCENE_ARGS, device uint *tiles [[buffer(6)]], uint2 at [[thread_position_in_grid]], uint2 count [[threads_per_grid]]) {
    const uint2 lo = at * VolumeTileSize, hi = lo + VolumeTileSize;
    const uint tile = at.x + at.y * count.x;
    device uint *mask = tiles + TileMask(view, tile);
    bool covered = HasSplats;
    for (uint w = 0; w * 32u < view.Volumes.Count; ++w) {
        uint bits = 0;
        for (uint i = w * 32u; i < min(view.Volumes.Count, w * 32u + 32u); ++i) {
            const uint4 pixels = uint4(BindlessBuffer(VolumeView, bindless, view.Volumes.Views)[i].Pixels);
            if (all(pixels.xy < hi) && all(pixels.zw > lo)) bits |= 1u << (i & 31u);
        }
        mask[w] = bits;
        covered |= bits != 0u;
    }
    if (!view.RayActive && view.FragmentListSlot != InvalidSlot) {
        device const uint *heads = BindlessBuffer(uint, bindless, view.FragmentListSlot);
        const uint2 end = min(hi, uint2(view.ViewportSize));
        for (uint y = lo.y; y < end.y && !covered; ++y)
            for (uint x = lo.x; x < end.x && !covered; ++x) covered = heads[FragmentHead(view, uint2(x, y))] != FragmentListEnd;
    }
    if (!covered) return;
    const uint listed = atomic_fetch_add_explicit(AtomicWord(tiles + VolumeTileDraw + 1u), 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(AtomicWord(tiles), VolumeTileGroups, memory_order_relaxed);
    tiles[VolumeTileHeader + listed] = tile;
}

// Write each light cell's mean extinction.
kernel void VolumeMeans(SCENE_ARGS, constant VolumePushConstants &pc [[buffer(BufferIndex_PushConstants)]], uint cell [[thread_position_in_grid]]) {
    const Scene scene{bindless, view, theme, workspace};
    device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, bindless, view.Volumes.Draws)[pc.Draw];
    const float4 cube = VolumeCellCube(scene, draw, cell);
    const VolumeSample sum = MeanCoefficients(scene, draw, draw.DepthTerms, cube, 4u, CellLimit(draw));
    BindlessBufferMutable(uint, bindless, view.Volumes.Cells)[draw.FirstCell + cell] = PackSharedExponent(sum.Extinction);
}

// Write each light cell's optical depth toward the workspace light that casts shadows.
kernel void VolumeKeyCells(SCENE_ARGS, constant VolumePushConstants &pc [[buffer(BufferIndex_PushConstants)]], uint cell [[thread_position_in_grid]]) {
    const Scene scene{bindless, view, theme, workspace};
    device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, bindless, view.Volumes.Draws)[pc.Draw];
    device const VolumeView &placed = BindlessBuffer(VolumeView, bindless, view.Volumes.Views)[pc.Draw];
    if (!placed.Valid) return;
    const float4 cube = VolumeCellCube(scene, draw, cell);
    const float3 position = TransformPoint(placed.WorldFromVoxel, cube.xyz + .5f * cube.w);
    BindlessBufferMutable(uint, bindless, view.Volumes.Cells)[draw.FirstCell + draw.CellCount + cell] = PackSharedExponent(VolumeDepth(scene, position, VolumeKeyDirection(scene, pc.KeyLight), VolumeFar, 0u));
}

// Write the part of each gather cell that is inside a mesh, from rays along a column of cells.
kernel void VolumeCoverage(SCENE_ARGS, constant VolumePushConstants &pc [[buffer(BufferIndex_PushConstants)]], uint2 column [[thread_position_in_grid]]) {
    const Scene scene{bindless, view, theme, workspace};
    device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, bindless, view.Volumes.Draws)[pc.Draw];
    device const VolumeView &placed = BindlessBuffer(VolumeView, bindless, view.Volumes.Views)[pc.Draw];
    const uint3 count = uint3(draw.GatherCells);
    device VolumeGather *cells = BindlessBufferMutable(VolumeGather, bindless, view.Volumes.Gather) + draw.FirstGather + column.x + count.x * column.y;
    const uint layer = count.x * count.y, n = 4u;
    for (uint z = 0; z < count.z; ++z) cells[z * layer].Extinction = as_type<uint>(0.f);
    if (!placed.Valid) return;
    const float side = draw.GatherSide;
    for (uint i = 0; i < n * n; ++i) {
        // Start one voxel outside of the bounds.
        const float3 voxel((float2(column) + (float2(i % n, i / n) + .5f) / float(n)) * side, -1.f);
        for (auto spans = SpansOf(scene, pc.Draw, voxel, float3(0.f, 0.f, 1.f), float2(0.f, VolumeFar), 0.f, VolumeFar); spans.Next(scene, pc.Draw);) {
            const float2 z(spans.Enter - 1.f, spans.Exit - 1.f);
            for (uint c = uint(max(z.x / side, 0.f)); c < count.z && float(c) * side < z.y; ++c) {
                const float inside = min(z.y, float(c + 1u) * side) - max(z.x, float(c) * side);
                cells[c * layer].Extinction = as_type<uint>(as_type<float>(uint(cells[c * layer].Extinction)) + max(inside, 0.f) / (side * float(n * n)));
            }
        }
    }
}

// Write each gather cell's mean coefficients.
kernel void VolumeGatherCoefficients(SCENE_ARGS, constant VolumePushConstants &pc [[buffer(BufferIndex_PushConstants)]], uint cell [[thread_position_in_grid]]) {
    const Scene scene{bindless, view, theme, workspace};
    device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, bindless, view.Volumes.Draws)[pc.Draw];
    const uint3 c = BoxPlace(cell, uint3(draw.GatherCells));
    const VolumeSample sum = MeanCoefficients(scene, draw, draw.TermCount, float4(float3(draw.Bounds.Min) + float3(c) * draw.GatherSide, draw.GatherSide), draw.Interior == VolumeInterior::Even ? 1u : 8u, CellLimit(draw));
    device VolumeGather &out = BindlessBufferMutable(VolumeGather, bindless, view.Volumes.Gather)[draw.FirstGather + cell];
    const float inside = Interiors && draw.Interior != VolumeInterior::None ? as_type<float>(uint(out.Extinction)) : 1.f;
    out.Draw = pc.Draw;
    out.Extinction = PackSharedExponent(inside * sum.Extinction);
    out.Scattering = PackSharedExponent(inside * sum.Scattering);
    out.Emission = PackSharedExponent(inside * sum.Emission);
    out.Phase = MeanCosine(sum);
}

// The light between gather cells solves Field = Scattered(Field) + Start, where Start is the light that scattered at most once.
// These kernels run the conjugate residual method on it, which never increases the residual beyond rounding.
// Reads use the same random values in every iteration, so that each one applies the same linear map.

// Write each cell's Image, which is the residual minus its scattered light, and the products of a group of cells. The first pass writes Start to the residual.
kernel void VolumeScatter(
    SCENE_ARGS, constant VolumePushConstants &pc [[buffer(BufferIndex_PushConstants)]], uint cell [[thread_position_in_grid]],
    uint group [[threadgroup_position_in_grid]], uint local [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]], threadgroup VolumeDots *dots [[threadgroup(0)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    device VolumeGather &gather = BindlessBufferMutable(VolumeGather, bindless, view.Volumes.Gather)[cell];
    dots[local] = {};
    if (gather.Lit) {
        device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, bindless, view.Volumes.Draws)[gather.Draw];
        const auto at = GatherPointOf(scene, draw, gather.Draw, cell);
        uint rng = RayHash(cell);
        float3 mean(0), gradient[3] = {float3(0), float3(0), float3(0)};
        for (uint ray = 0; ray < VolumeGatherRays; ++ray, FinishStackWrites()) {
            const float3 direction = GatherDirection(ray, at.Set);
            VolumeGatherHit hit{VolumeFar, 0u};
            if (view.Volumes.Hits != InvalidSlot) hit = BindlessBuffer(VolumeGatherHit, bindless, view.Volumes.Hits)[cell * VolumeGatherRays + ray];
            const auto sum = GatherLight(scene, at.Position, direction, hit.Distance, fract((float(ray) + .125f * float(at.Set)) * .618033989f), rng);
            float3 light = -sum.Light;
            if (pc.Start) light = sum.Light + sum.Transmittance * (hit.Distance < VolumeFar ? UnpackSharedExponent(hit.Light) : VolumeSky(scene, direction, draw.Instance));
            light /= float(VolumeGatherRays);
            mean += light;
            for (uint a = 0; a < 3u; ++a) gradient[a] += 3.f * direction[a] * light;
        }
        device VolumeLightField &out = pc.Start ? gather.Residual : gather.Image;
        out.Mean = mean;
        for (uint a = 0; a < 3u; ++a) out.Gradient[a] = gradient[a];
        if (!pc.Start) {
            AddScaled(out, float3(1), gather.Residual);
            dots[local].Products[0] = Dot(gather.Image, gather.StepImage);
            dots[local].Products[1] = Dot(gather.StepImage, gather.StepImage);
            dots[local].Products[2] = Dot(gather.Image, gather.Image);
            dots[local].Products[3] = Dot(gather.Residual, gather.Image);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local != 0u) return;
    device VolumeDots &out = BindlessBufferMutable(VolumeDots, bindless, view.Volumes.Dots)[1u + group];
    for (uint k = 0; k < 4u; ++k) {
        float3 sum(0);
        for (uint i = 0; i < threads; ++i) sum += float3(dots[i].Products[k]);
        out.Products[k] = sum;
    }
}

// Write the parts of the steps from the products of all groups. The residual has no product with the last StepImage.
kernel void VolumeQuotient(SCENE_ARGS, constant VolumePushConstants &pc [[buffer(BufferIndex_PushConstants)]]) {
    device VolumeDots *dots = BindlessBufferMutable(VolumeDots, bindless, view.Volumes.Dots);
    float3 sums[4] = {float3(0), float3(0), float3(0), float3(0)};
    for (uint group = 1; group <= pc.DotGroups; ++group)
        for (uint k = 0; k < 4u; ++k) sums[k] += float3(dots[group].Products[k]);
    const float3 last = select(float3(0), -sums[0] / sums[1], sums[1] > 0.f), square = sums[2] + last * sums[0];
    dots[0].Products[0] = last;
    // Only rounding is left of an Image parallel to the last StepImage.
    dots[0].Products[1] = select(float3(0), sums[3] / square, square > 1e-5f * sums[2]);
}

// Take the residual as the step, made conjugate to the last one, by the length that leaves the smallest residual.
// Then write the light that the cells send for the next iteration.
kernel void VolumeAdvance(SCENE_ARGS, constant VolumePushConstants &pc [[buffer(BufferIndex_PushConstants)]], uint cell [[thread_position_in_grid]]) {
    device VolumeGather &gather = BindlessBufferMutable(VolumeGather, bindless, view.Volumes.Gather)[cell];
    if (!pc.Start && gather.Lit) {
        device const VolumeDots &parts = BindlessBuffer(VolumeDots, bindless, view.Volumes.Dots)[0];
        const float3 last = float3(parts.Products[0]), length = float3(parts.Products[1]);
        const VolumeLightField step = gather.Step, image = gather.StepImage;
        gather.Step = gather.Residual;
        gather.StepImage = gather.Image;
        AddScaled(gather.Step, last, step);
        AddScaled(gather.StepImage, last, image);
        AddScaled(gather.Field, length, gather.Step);
        AddScaled(gather.Residual, -length, gather.StepImage);
    }
    WriteSource(BindlessBufferMutable(VolumeSource, bindless, view.Volumes.Sources)[cell], gather, gather.Residual, float3(0));
}

// Sort a pixel's surfaces from near to far, and by color at equal distances. Return the first.
inline uint SortSurfaces(device uint *words, constant SceneViewUBO &view, uint head) {
    const auto before = [&](uint a, uint b) {
        device const uint *first = words + FragmentEntryWord(view, a), *second = words + FragmentEntryWord(view, b);
        const float to_first = as_type<float>(first[0]), to_second = as_type<float>(second[0]);
        return to_first != to_second ? to_first < to_second : first[2] != second[2] ? first[2] < second[2] :
                                                                                      first[3] < second[3];
    };
    uint entry = words[head];
    words[head] = FragmentListEnd;
    while (entry != FragmentListEnd) {
        uint link = head;
        while (words[link] != FragmentListEnd && before(words[link], entry)) link = FragmentEntryWord(view, words[link]) + 1u;
        const uint own = FragmentEntryWord(view, entry) + 1u, next = words[own];
        words[own] = words[link];
        words[link] = entry;
        entry = next;
    }
    return words[head];
}

// Replace the background in the color of each glass fragment by what gets through the volumes behind it, and their light.
// Each ray refracts through one microfacet, which averages to the blur of the background.
kernel void VolumeRefract(
    SCENE_ARGS, constant VolumePushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    SPLAT_LAYER_ARGS, texture2d_array<float> lut [[texture(15)]], uint entry [[thread_position_in_grid]]
) {
    device uint *words = BindlessBufferMutable(uint, bindless, view.FragmentListSlot);
    if (entry >= min(words[0], view.FragmentCapacity)) return;
    device const VolumeRefraction &glass = BindlessBuffer(VolumeRefraction, bindless, view.Volumes.Refractions)[entry];
    const half4 weight = as_type<half4>(glass.WeightSlope);
    if (all(weight.rgb == 0.h)) return;
    const Scene scene{bindless, view, theme, workspace};
    device uint *listed = words + FragmentEntryWord(view, entry);
    const uint2 pixel = FragmentPixel(view, glass.Pixel);
    const auto seen = VolumeViewRay(scene, pixel, 0.f);
    const float3 position = seen.Origin + seen.Direction * as_type<float>(listed[0]);
    const float2 noise = lut.read(NoisePixel(view, pixel), 0u).xy, size = float2(view.ViewportSize);
    uint rng = VolumeSeed(seen, pc.Frame);
    const float3 normal = DecodeRayNormal(unpack_snorm2x16_to_float(glass.Normal));
    const half4 behind = as_type<half4>(glass.BackgroundIor);
    const float3 background = float3(behind.rgb);
    VolumeMarchInput in{};
    float3 light(0);
    for (uint k = 0; k < pc.Rays; ++k, FinishStackWrites()) {
        const float2 offset = fract(noise + RaySampleOffset(pc.Frame + k));
        in.Jitter = offset.x;
        in.Moment = (float(k) + offset.y) / float(pc.Rays);
        const float u = RayRandom(rng), slope = float(weight.a) * sqrt(u / (1.f - u)), angle = 2.f * M_PI_F * RayRandom(rng);
        const float3 facet = normalize(RayFrame(normal) * float3(slope * cos(angle), slope * sin(angle), 1.f));
        const float3 refracted = refract(seen.Direction, facet, 1.f / float(behind.a));
        if (all(refracted == 0.f)) {
            light += background;
            continue;
        }
        const float4 clip = scene.ViewProj() * float4(position + refracted * glass.Thickness, 1.f);
        const float2 shown = clamp(ndc_to_uv(clip.xy / clip.w) * size, float2(0), size - 1.f);
        const float depth = scene.FetchTex(view.SceneDepthSamplerSlot, int2(shown), 0u).r;
        auto ray = VolumeViewRay(scene, uint2(shown), depth);
        bool stops = depth > 0.f;
        if (HasBackSplats) {
            const float alpha = back_splats.read(uint2(shown)).a;
            if (alpha > .5f) {
                ray.End = min(ray.End, LayerDistance(scene, ray, splat_distance.read(uint2(shown)).y, alpha));
                stops = true;
            }
        }
        const float3 surface = ray.Origin + ray.Direction * ray.End;
        VolumeLightSum sum;
        // March through the glass, and then straight to the surface behind it that the background shows.
        const float reach = stops ? max(dot(surface - position, refracted), 0.f) : VolumeFar;
        const float inside = Interiors ? InteriorExit(scene, glass.Instance, position, refracted, glass.Thickness) : glass.Thickness;
        const float3 exit = position + refracted * inside, along = stops ? surface - exit : refracted;
        for (uint part = 0; part < (reach > inside ? 2u : 1u); ++part, FinishStackWrites()) {
            const float3 from = part ? exit : position;
            const float end = !part ? min(inside, reach) : stops ? length(along) :
                                                                   VolumeFar;
            in.Ray = {from, part ? normalize(along) : refracted, 0.f, end, ray.Pixel + ray.PixelSlope * distance(ray.Origin, from), ray.PixelSlope};
            MarchVolumes(scene, in, sum, rng);
        }
        ScatterBackground(scene, in.Ray.Direction, stops, sum);
        light += sum.Light + sum.Transmittance * background;
    }
    half4 color = as_type<half4>(uint2(listed[2], listed[3]));
    color.rgb = half3(clamp(float3(color.rgb) + float3(weight.rgb) * (light / float(pc.Rays) - background), 0.f, 65504.f));
    const uint2 stored = as_type<uint2>(color);
    listed[2] = stored.x;
    listed[3] = stored.y;
}

// March each covered pixel through the volumes and the transparent surfaces between them.
kernel void VolumeShade(
    SCENE_ARGS, constant VolumePushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    device const uint *tiles [[buffer(6)]],
    depth2d<float, access::read> depth [[texture(0)]],
    texture2d<float, access::read_write> light [[texture(1)]],
    texture2d<float, access::read_write> transmittance [[texture(2)]],
    SPLAT_LAYER_ARGS, texture2d_array<float> lut [[texture(15)]],
    uint3 group [[threadgroup_position_in_grid]], uint3 local [[thread_position_in_threadgroup]]
) {
    const uint tile = tiles[VolumeTileHeader + group.x / VolumeTileGroups], quadrant = group.x % VolumeTileGroups;
    const uint columns = TileCount(view).x;
    const uint2 pixel = uint2(tile % columns, tile / columns) * VolumeTileSize + uint2(quadrant & 1u, quadrant >> 1u) * 8u + local.xy;
    const uint2 size(light.get_width(), light.get_height());
    if (any(pixel >= size)) return;

    const Scene scene{bindless, view, theme, workspace};
    VolumeMarchInput in;
    in.Primary = true;
    const float surface = pc.OccludedByDepth ? depth.read(pixel) : 0.f;
    const auto ray = VolumeViewRay(scene, pixel, surface);
    in.Mask = tiles + TileMask(view, tile);
    in.KeyLight = pc.KeyLight;
    const float2 noise = lut.read(NoisePixel(view, pixel), 0u).xy;
    const uint nearest = !view.RayActive && view.FragmentListSlot != InvalidSlot ? SortSurfaces(BindlessBufferMutable(uint, bindless, view.FragmentListSlot), view, FragmentHead(view, pixel)) : FragmentListEnd;
    uint rng = VolumeSeed(ray, pc.Frame);
    const bool studio = pc.KeyLight != InvalidOffset;
    float4 front(0), back(0);
    float2 layer_distance(0), splat_matte(0);
    if (HasSplats) {
        front = front_splats.read(pixel);
        if (HasHoldouts) splat_matte = splat_holdout.read(pixel).xy;
        if (HasBackSplats) back = back_splats.read(pixel);
        const float2 weighted = splat_distance.read(pixel).xy;
        layer_distance = {front.a > 0.f ? LayerDistance(scene, ray, weighted.x, front.a) : 0.f, back.a > 0.f ? LayerDistance(scene, ray, weighted.y, back.a) : 0.f};
        front.rgb = LayerLight(float4(front.rgb, front.a - splat_matte.x), !studio);
        back.rgb = LayerLight(float4(back.rgb, back.a - splat_matte.y), !studio);
    }
    VolumeLightSum sum;
    float3 light_sum(0), transmittance_sum(0);
    float held_out = 0.f;
    for (uint k = 0; k < pc.Rays; ++k, FinishStackWrites()) {
        const float2 offset = fract(noise + RaySampleOffset(pc.Frame + k));
        in.Ray = ray;
        in.Jitter = offset.x;
        in.Moment = (float(k) + offset.y) / float(pc.Rays);
        sum = {};
        bool front_left = front.a > 0.f, back_left = back.a > 0.f;
        for (uint entry = nearest;; FinishStackWrites()) {
            // March to the next surface, or to the end of the ray behind the last one.
            float4 color(0);
            float holdout = 0.f;
            in.Ray.End = ray.End;
            bool last = entry == FragmentListEnd && !front_left && !back_left;
            const float listed_at = entry == FragmentListEnd ? VolumeFar : as_type<float>(BindlessBuffer(uint, bindless, view.FragmentListSlot)[FragmentEntryWord(view, entry)]);
            if (front_left || (back_left && layer_distance.y < listed_at)) {
                in.Ray.End = min(front_left ? layer_distance.x : layer_distance.y, ray.End);
                color = front_left ? front : back;
                holdout = front_left ? splat_matte.x : splat_matte.y;
                (front_left ? front_left : back_left) = false;
            } else if (!last) {
                device const uint *listed = BindlessBuffer(uint, bindless, view.FragmentListSlot) + FragmentEntryWord(view, entry);
                entry = listed[1];
                color = float4(as_type<half4>(uint2(listed[2], listed[3]))); // With the exposure
                if (color.a == -1.f) continue;
                const float at = as_type<float>(listed[0]);
                // A point's surface can be behind the opaque one. Others passed the depth test.
                last = at > ray.End * 1.001f;
                if (!last) in.Ray.End = min(at, ray.End);
            }
            if (in.Ray.End > in.Ray.Start) MarchVolumes(scene, in, sum, rng);
            if (last) break;
            in.Ray.Start = max(in.Ray.Start, in.Ray.End);
            // The matte absorbs light from behind without adding its own opacity.
            if (color.a <= -2.f) {
                color.a = -2.f - color.a;
                holdout = color.a;
            }
            held_out += holdout * dot(sum.Transmittance, float3(1.f / 3.f));
            light_sum += sum.Through * color.rgb;
            sum.Transmittance *= 1.f - color.a;
            sum.Through *= 1.f - color.a;
            if (all(sum.Through <= 0.f)) break;
        }
        if (!studio) ScatterBackground(scene, in.Ray.Direction, surface > 0.f, sum);
        light_sum += (studio ? 1.f : view.Exposure) * sum.Light;
        held_out += sum.Holdout;
        transmittance_sum += sum.Transmittance;
    }
    sum.Light = min(light_sum / float(pc.Rays), 65504.f);
    float4 transmission = float4(transmittance_sum, held_out) / float(pc.Rays);
    if (view.SampleWeight < 1.f) {
        sum.Light = mix(light.read(pixel).rgb, sum.Light, view.SampleWeight);
        transmission = mix(transmittance.read(pixel), transmission, view.SampleWeight);
    }
    light.write(float4(sum.Light, 0.f), pixel);
    transmittance.write(transmission, pixel);
}

vertex float4 VolumeTileVertex(
    constant SceneViewUBO &view [[buffer(BufferIndex_SceneView)]],
    device const uint *tiles [[buffer(6)]], uint corner [[vertex_id]], uint i [[instance_id]]
) {
    const uint tile = tiles[VolumeTileHeader + i], columns = TileCount(view).x;
    const uint2 pixel = (uint2(tile % columns, tile / columns) + uint2(corner & 1u, corner >> 1u)) * VolumeTileSize;
    return float4(float2(pixel) / float2(view.ViewportSize) * float2(2, -2) + float2(-1, 1), 0.f, 1.f);
}
fragment float4 VolumeCompositeFragment(
    float4 position [[position]], float4 behind [[color(0)]],
    texture2d<float, access::read> light [[texture(0)]], texture2d<float, access::read> transmittance [[texture(1)]]
) {
    const uint2 pixel = uint2(position.xy);
    const float4 through = transmittance.read(pixel);
    const float alpha = 1.f - (1.f - behind.a) * dot(through.rgb, float3(1.f / 3.f)) - through.a;
    return float4(light.read(pixel).rgb + through.rgb * behind.rgb, max(0.f, alpha));
}

struct VolumeOutlineTarget {
    float2 DepthObject [[color(0)]];
    float Depth [[depth(any)]];
};
// Write the nearest visible depth of a selected volume.
fragment VolumeOutlineTarget VolumeOutlineFragment(
    float4 position [[position]], SCENE_ARGS, device const uint *tiles [[buffer(6)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const uint2 pixel = uint2(position.xy), tile = pixel / VolumeTileSize;
    const auto ray = VolumeViewRay(scene, pixel, 0.f);
    device const uint *mask = tiles + TileMask(view, tile.x + tile.y * TileCount(view).x);
    float nearest = VolumeFar;
    uint object_id = 0;
    for (uint word = 0; word * 32u < view.Volumes.Count; ++word) {
        for (uint bits = mask[word]; bits; bits &= bits - 1u) {
            const uint i = word * 32u + ctz(bits), instance = BindlessBuffer(VolumeDraw, bindless, view.Volumes.Draws)[i].Instance;
            if (!(uint(BindlessBuffer(uchar, bindless, view.InstanceStateSlot)[instance]) & STATE_SELECTED)) continue;
            const float t = VolumeCover(scene, ray, i);
            if (t < 0.f || t >= nearest) continue;
            nearest = t;
            object_id = SceneRow<InstanceRecord>(bindless, view.InstanceRecordSlot, view.SurfaceInstances, instance)->ObjectId;
        }
    }
    if (object_id == 0u) discard_fragment();
    const float4 clip = scene.ViewProj() * float4(ray.Origin + ray.Direction * nearest, 1.f);
    const float z = clip.z / clip.w;
    return {{z, float(object_id)}, z};
}

// Report the volumes visible in each pixel of a pick or box rectangle.
kernel void VolumePick(
    SCENE_ARGS, constant VolumePickPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    depth2d<float, access::read> depth [[texture(0)]], uint2 at [[thread_position_in_grid]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const uint2 pixel = pc.Origin + at;
    const auto ray = VolumeViewRay(scene, pixel, pc.OccludedByDepth ? depth.read(pixel) : 0.f);
    for (uint i = 0; i < view.Volumes.Count; ++i) {
        const uint4 pixels = uint4(BindlessBuffer(VolumeView, bindless, view.Volumes.Views)[i].Pixels);
        if (any(pixel < pixels.xy) || any(pixel >= pixels.zw)) continue;
        const float t = VolumeCover(scene, ray, i);
        if (t < 0.f) continue;
        const float4 clip = scene.ViewProj() * float4(ray.Origin + ray.Direction * t, 1.f);
        const float z = clip.z / clip.w;
        if (pc.Object.MaxId == 0u) {
            // Only one pixel is read for focus.
            device float &nearest = BindlessBufferMutable(float, bindless, pc.Object.BestKeySlot)[0];
            nearest = max(nearest, z);
        } else WriteObjectSelect(bindless, pc.Object, pixel, DepthRank(view, z), BindlessBuffer(VolumeDraw, bindless, view.Volumes.Draws)[i].Instance + 1u);
    }
}
