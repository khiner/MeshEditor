#pragma once
// The functions here that march are inlined, and each kernel calls them from one place, so that more of its rays and sums stay in registers.
#include "DirectEmitter.h"
#include "RayGuide.h"
#include "SceneUBO.metal"
#include "VoxelGrid.h"
#include "gpu/PbrFeature.h"
using namespace raytracing;

// Larger ratios of light to its remainder leave the march early.
constant float VolumeOpaque = 1.f / 1024.f;
// Optical depth at which a volume takes clicks and an outline.
constant float VolumeVisible = .05f;
// Scattering that one point of a ray stands in for.
constant float VolumeStretchWeight = 1.f / 16.f;
// Largest optical depth of a step, in steps down to an eighth of their usual length.
constant float VolumeStepDepth = .25f;
// Steps between checks of that scattering.
constant uint VolumeLightSteps = 4u;
// Volumes that one march tracks at once, and lights that each sample evaluates.
constant uint VolumeTracks = 16u, VolumeLightSamples = 4u;
// Volumes inside meshes need ray queries.
constant bool Interiors = is_function_constant_defined(EnableInteriors) && EnableInteriors;
constant bool EnableVolumeMotion [[function_constant(VolumeMotionConstant)]];
constant bool Motion = !is_function_constant_defined(EnableVolumeMotion) || EnableVolumeMotion;
constant uint InteriorCrossings = 64u;

// Metal's compiler can omit the wait between a write to private memory in a loop and a later read of it, which then returns an older value.
// Registers that a kernel spills are in private memory too, so the fault draws different pixels each run or hangs the GPU.
// Loops that march call this as their last step. The read makes the writes before it finish, and the fence makes the compiler wait for them.
__attribute__((always_inline)) inline void FinishStackWrites() {
    volatile uint zero = 0;
    while (zero != 0u) {}
    atomic_thread_fence(mem_flags::mem_texture, memory_order_seq_cst, thread_scope_device);
}

inline Affine InverseAffine(Affine a, thread bool &valid) {
    const float3x3 m = a.Linear.Unpack();
    const float d = determinant(m);
    valid = d != 0.f && isfinite(d);
    const float3x3 inverse = transpose(NormalTransform(m)) * (valid ? 1.f / d : 0.f);
    return MakeAffine(inverse, -(inverse * float3(a.P)));
}
inline Affine Compose(Affine a, Affine b) { return MakeAffine(a.Linear.Unpack() * b.Linear.Unpack(), TransformPoint(a, float3(b.P))); }

inline float3 VolumeKeyDirection(const thread Scene &scene, uint light) { return transpose(scene.View.ViewRotation.Unpack()) * float3(scene.Workspace.Lights[light].Direction); }

// Return the incident light at a point, which is zero for skies and lights that exclude the volume.
__attribute__((always_inline)) inline EmitterLight VolumeLight(const thread Scene &scene, uint light, uint instance, float3 position, thread uint &rng) {
    const auto record = LightAt(scene.B, scene.View, light);
    device const LightSource &s = record.Source;
    if (s.Intensity <= 0 || s.Type == LightType::Dome || !scene.Includes(record.Instance.Receivers, instance)) return {};
    const auto world = scene.Model(record.Instance.Transform);
    if (!s.Sampled && !IsAreaLight(s.Type)) return PunctualEmitter(scene, s, world, position, true);
    const float2 u(RayRandom(rng), RayRandom(rng));
    return SampleDirectEmitter(scene, s, BindlessBuffer(PreparedAreaLight, scene.B, scene.View.RayAreaLightSlot)[light], world, position, u, RayRandom(rng));
}

// Return the light from the world and the domes along a direction, blurred over about 1/32 of the sphere.
inline float3 VolumeSky(const thread Scene &scene, float3 direction, uint instance, bool domes = true) {
    constant SceneViewUBO &view = scene.View;
    float3 sky = domes ? DomeBackground(scene, direction, 1.f, instance) : float3(0);
    if (any(float3(view.EnvIntensity) != 0.f) && view.Ibl.SpecularEnvSamplerSlot != InvalidSlot) {
        const float lod = .5f * float(scene.B.CubeSampler[view.Ibl.SpecularEnvSamplerSlot].Texture.get_num_mip_levels() - 1u);
        sky += scene.SampleCubeLod(view.Ibl.SpecularEnvSamplerSlot, view.EnvRotation.Unpack() * direction, lod).rgb * float3(view.EnvIntensity);
    }
    return sky;
}

// `Leave` is the distance through a region where every term is zero, or zero, and `Peak` the largest extinction that reads of grids nearby can reach.
struct VolumeSample {
    float3 Extinction, Scattering, Emission, Phase;
    float Leave, Peak;
};
// Sum the first `count` terms of a volume at a voxel position. A read uses one voxel of each grid, chosen by `random`.
__attribute__((always_inline)) inline VolumeSample ReadVolume(const thread Scene &scene, device const VolumeDraw &draw, uint count, float3 p, float3 direction, float3 random) {
    constant VolumeSlots &slots = scene.View.Volumes;
    device const VolumeTerm *terms = BindlessBuffer(VolumeTerm, scene.B, slots.Terms) + draw.FirstTerm;
    VolumeSample sum{};
    sum.Leave = VolumeFar;
    for (uint i = 0; i < count; ++i, FinishStackWrites()) {
        device const VolumeTerm &term = terms[i];
        VoxelRead read{float3(1), 0.f, 0.f};
        if (term.Grid != InvalidOffset) {
            const float3x3 to_grid = term.GridFromVoxel.Linear.Unpack();
            read = VoxelGrid::Make(scene.B, slots.Store, term.Grid).Read(to_grid * p + float3(term.GridFromVoxel.P), to_grid * direction, random);
        }
        const float3 extinction = float3(term.Extinction), size = abs(extinction);
        sum.Leave = min(sum.Leave, read.Leave);
        sum.Peak += read.Peak * max3(size.x, size.y, size.z);
        sum.Extinction += read.Value * extinction;
        sum.Scattering += read.Value * float3(term.Scattering);
        sum.Emission += read.Value * float3(term.Emission);
        sum.Phase += read.Value * float3(term.Phase);
    }
    sum.Extinction = max(sum.Extinction, 0.f);
    sum.Scattering = clamp(sum.Scattering, 0.f, sum.Extinction);
    sum.Emission = max(sum.Emission, 0.f);
    return sum;
}

// Return where the voxel was at the time of the grids that is at `p` some seconds later.
// `still` is the distance along `direction` through a region without motion, or zero.
__attribute__((always_inline)) inline float3 MovedFrom(const thread Scene &scene, device const VolumeDraw &draw, float3 p, float3 direction, float seconds, thread float &still) {
    const auto grid = VoxelGrid::Make(scene.B, scene.View.Volumes.Store, draw.Velocity);
    const float3x3 to_grid = draw.VelocityFromVoxel.Linear.Unpack(), to_voxel = draw.VoxelFromVelocity.Unpack();
    float3 at = p;
    // The first step finds the velocity that the voxel had.
    for (uint step = 0; step < 2u; ++step) {
        const float3 q = to_grid * at + float3(draw.VelocityFromVoxel.P);
        if (step == 0u) {
            uint entry;
            still = grid.Clear(q, to_grid * direction, entry);
            if (still > 0.f) return p;
        }
        at = p - seconds * (to_voxel * grid.Filtered(q));
    }
    return at;
}

inline float MeanCosine(VolumeSample sample) {
    const float scattering = dot(sample.Scattering, float3(1));
    return scattering > 0.f ? clamp(dot(sample.Phase, float3(1)) / scattering, -.999f, .999f) : 0.f;
}
// Scattered light except for direct light treats a share g² of forward scattering as unscattered light.
// The rest of the scattering has the mean cosine g / (1 + g).
inline float ForwardShare(float g) { return g > 0.f ? g * g : 0.f; }
inline float ReducedCosine(float g) { return g > 0.f ? g / (1.f + g) : g; }
inline float3 ReducedExtinction(VolumeSample sample) { return sample.Extinction - ForwardShare(MeanCosine(sample)) * sample.Scattering; }

// Henyey-Greenstein scattering per steradian, for the cosine between the directions before and after it.
inline float VolumePhase(float g, float cosine) {
    const float k = max(1.f + g * g - 2.f * g * cosine, 1e-4f);
    return (1.f - g * g) / (4.f * M_PI_F * k * sqrt(k));
}

// Nine bits per channel with a shared exponent, for values up to 65408.
inline uint PackSharedExponent(float3 v) {
    v = clamp(v, 0.f, 65408.f);
    const float largest = max3(v.x, v.y, v.z);
    if (largest < 0x1p-24f) return 0u;
    int e;
    frexp(largest, e);
    e = max(e, -15);
    // Rounding can carry the largest channel into the next exponent.
    if (round(ldexp(largest, 9 - e)) == 512.f) ++e;
    const uint3 m = uint3(round(ldexp(v, int3(9 - e))));
    return m.x | m.y << 9u | m.z << 18u | uint(e + 15) << 27u;
}
inline float3 UnpackSharedExponent(uint v) { return ldexp(float3(uint3(v, v >> 9u, v >> 18u) & 511u), int3(int(v >> 27u) - 24)); }

// The number of light cells per axis of a volume whose cells cover its bounds.
inline uint3 VolumeCellCounts(device const VolumeDraw &draw) {
    return uint3(max(ceil((float3(draw.Bounds.Max) - float3(draw.Bounds.Min)) / float(1u << draw.CellLog2)), 1.f));
}
// The minimum position and side of a light cell, in voxels.
__attribute__((always_inline)) inline float4 VolumeCellCube(const thread Scene &scene, device const VolumeDraw &draw, uint cell) {
    if (draw.CellGrid != InvalidOffset) return float4(VoxelGrid::Make(scene.B, scene.View.Volumes.Store, draw.CellGrid).CellCube(cell, draw.CellLog2)) - float4(.5f, .5f, .5f, 0.f);
    const float side = float(1u << draw.CellLog2);
    return float4(float3(draw.Bounds.Min) + float3(BoxPlace(cell, VolumeCellCounts(draw))) * side, side);
}

// Return the index of the cube around a position in a box of cubes, and its minimum position and side.
inline uint CubeOf(float3 lo, float side, uint3 count, float3 p, thread float4 &cube) {
    const uint3 c = uint3(clamp(floor((p - lo) / side), 0.f, float3(count - 1u)));
    cube = float4(lo + float3(c) * side, side);
    return BoxIndex(c, count);
}

struct VolumeShape {
    primitive_acceleration_structure Geometry;
};
inline primitive_acceleration_structure ShapeOf(const thread Scene &scene, uint i) { return BindlessBuffer(VolumeShape, scene.B, scene.View.Volumes.Shapes)[scene.View.Volumes.FirstShape + i].Geometry; }
// Placements move during a frame that shows the whole shutter.
inline Affine PoseAt(device const GpuArray<Affine, 2> &poses, float moment) {
    return MakeAffine(poses[0].Linear.Unpack() * (1.f - moment) + poses[1].Linear.Unpack() * moment, mix(float3(poses[0].P), float3(poses[1].P), moment));
}
inline bool PlacementsMove(const thread Scene &scene) { return scene.View.Volumes.OpenModels != InvalidSlot; }

// Steps through the spans of a ray that a draw fills, in order. They are inside its bounds, or inside its mesh.
// A front face enters a closed part of the mesh and a back face leaves one. Parts can overlap.
struct VolumeSpans {
    ray Ray; // Through the mesh
    float Enter, Exit; // Of the span
    float Last; // Where the ray entered or left the last part
    float End;
    uint Parts; // Around the ray
    uint Crossings; // Left to find
    bool Meshed;
    bool Unsure; // The ray can start inside the mesh.

    __attribute__((always_inline)) bool Next(const thread Scene &scene, uint i) {
        if (!Meshed) return Crossings-- > 0u;
        intersector<triangle_data> query;
        query.assume_geometry_type(geometry_type::triangle);
        query.force_opacity(forced_opacity::opaque);
        query.set_triangle_front_facing_winding(winding::clockwise);
        while (Crossings > 0u) {
            --Crossings;
            const auto hit = query.intersect(Ray, ShapeOf(scene, i));
            if (hit.type == intersection_type::none) return false;
            const float t = hit.distance;
            if (hit.triangle_front_facing) {
                if (Parts == 0u && Unsure) {
                    // The ray started in the parts that it leaves without entering them.
                    Unsure = false;
                    int depth = 1, lowest = 0;
                    ray ahead = Ray;
                    ahead.min_distance = nextafter(t, INFINITY);
                    for (uint c = 1; c < InteriorCrossings; ++c) {
                        const auto next = query.intersect(ahead, ShapeOf(scene, i));
                        if (next.type == intersection_type::none) break;
                        depth += next.triangle_front_facing ? 1 : -1;
                        lowest = min(lowest, depth);
                        ahead.min_distance = nextafter(next.distance, INFINITY);
                    }
                    Parts = uint(-lowest);
                }
                if (Parts++ == 0u) Last = t;
            } else if (Parts > 0u) --Parts;
            Enter = Last;
            Exit = min(t, End);
            if (t >= End) {
                Crossings = 0u;
                return Enter < End;
            }
            Ray.min_distance = nextafter(t, INFINITY);
            if (!hit.triangle_front_facing && Parts == 0u) {
                Last = t;
                return true;
            }
            FinishStackWrites();
        }
        return false;
    }
};
// Return the spans of a ray through voxels between two distances. `crossed` holds the distances of the draw's bounds.
__attribute__((always_inline)) inline VolumeSpans SpansOf(const thread Scene &scene, uint i, float3 origin, float3 direction, float2 crossed, float start, float end) {
    device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, scene.B, scene.View.Volumes.Draws)[i];
    VolumeSpans spans{};
    spans.Enter = max(crossed.x, start);
    spans.Exit = min(crossed.y, end);
    spans.Crossings = 1u;
    spans.Meshed = Interiors && draw.Interior != VolumeInterior::None;
    if (!spans.Meshed) return spans;
    const Affine to_object = BindlessBuffer(VolumeView, scene.B, scene.View.Volumes.Views)[i].ObjectFromVoxel;
    spans.Ray = ray{TransformPoint(to_object, origin), to_object.Linear.Unpack() * direction, start, VolumeFar};
    // A ray that starts outside of the bounds starts in no part.
    const float3 first = origin + start * direction, lo = float3(draw.Bounds.Min), hi = float3(draw.Bounds.Max), margin = 1e-3f * (hi - lo);
    spans.Unsure = all(first >= lo - margin) && all(first <= hi + margin);
    spans.Last = start;
    spans.End = end;
    spans.Crossings = InteriorCrossings;
    return spans;
}
// Return the distance along a ray from the surface of an instance to where it leaves the mesh, or `otherwise` without a volume inside.
inline float InteriorExit(const thread Scene &scene, uint instance, float3 origin, float3 direction, float otherwise) {
    constant VolumeSlots &slots = scene.View.Volumes;
    device const VolumeDraw *draws = BindlessBuffer(VolumeDraw, scene.B, slots.Draws);
    uint i = 0;
    while (i < slots.Count && draws[i].Instance != instance) ++i;
    if (i == slots.Count || draws[i].Interior == VolumeInterior::None) return otherwise;
    device const VolumeView &view = BindlessBuffer(VolumeView, scene.B, slots.Views)[i];
    if (!view.Valid) return otherwise;
    auto spans = SpansOf(scene, i, TransformPoint(view.VoxelFromWorld, origin), view.VoxelFromWorld.Linear.Unpack() * direction, float2(0.f, VolumeFar), 0.f, VolumeFar);
    return spans.Next(scene, i) ? spans.Exit : otherwise;
}
// A ray misses the bounds of a draw between two distances, as every ray does for one that can't be drawn. `inverse` is the inverse of its direction.
inline bool MissesVolume(const thread Scene &scene, uint i, float3 origin, float3 inverse, float start, float end) {
    device const AABB &world = BindlessBuffer(AABB, scene.B, scene.View.Volumes.Worlds)[i];
    const float2 crossed = CrossSlabs(origin, inverse, float3(world.Min), float3(world.Max));
    return max(crossed.x, start) >= min(crossed.y, end);
}

// Sum a value of each cell between two distances along a ray, times the distance through the cell.
// `cell_at` returns the value around a position and the minimum position and side of its cube.
// The sum stops once every channel reaches `enough`.
template<typename CellAt>
__attribute__((always_inline)) inline float3 SumCells(float3 origin, float3 direction, float2 range, float3 enough, CellAt cell_at) {
    const float length = range.y - range.x, inside = 1e-3f / metal::length(direction);
    const float3 first = origin + direction * range.x;
    float3 sum(0);
    for (float t = 0.f; t < length && any(sum < enough); FinishStackWrites()) {
        float4 cube;
        const float3 p = first + direction * (t + inside), value = cell_at(p, cube);
        const float next = min(t + 2.f * inside + LeaveCube(p, direction, cube.xyz, cube.w), length);
        sum += value * (next - t);
        t = next;
    }
    return sum;
}

constant float OpaqueDepth = 16.f; // Passes a ten millionth of the light
// Optical depth from a point toward a light through the volumes that cast its shadows, from the mean extinction of light cells.
// It stops growing once no light passes.
// The voxels are where they moved to some seconds after the time of the grids.
// With `Gather`, it is the whole depth from the mean extinction of gather cells, which does not depend on the camera.
template<bool Gather = false>
inline float3 VolumeDepth(const thread Scene &scene, float3 position, float3 direction, float limit, uint casters, float seconds = 0.f) {
    constant VolumeSlots &slots = scene.View.Volumes;
    float3 depth(0);
    if (casters == InvalidOffset) return depth;
    const float3 enough(Gather ? VolumeFar : OpaqueDepth), inverse = InverseDirection(direction);
    for (uint i = 0; i < slots.Count && any(depth < enough); ++i, FinishStackWrites()) {
        if (MissesVolume(scene, i, position, inverse, 0.f, limit)) continue;
        device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, scene.B, slots.Draws)[i];
        device const VolumeView &view = BindlessBuffer(VolumeView, scene.B, slots.Views)[i];
        if (draw.CellCount == 0u || !scene.Includes(casters, draw.Instance)) continue;
        const float3 origin = TransformPoint(view.VoxelFromWorld, position), d = view.VoxelFromWorld.Linear.Unpack() * direction, lo = float3(draw.Bounds.Min), hi = float3(draw.Bounds.Max);
        const bool moves = seconds != 0.f && draw.Velocity != InvalidOffset;
        const float2 crossed = moves ? CrossBox(origin, d, float3(view.Swept.Min), float3(view.Swept.Max)) : CrossBox(origin, d, lo, hi), range(max(crossed.x, 0.f), min(crossed.y, limit));
        if (range.x >= range.y) continue;
        if (Gather) {
            device const VolumeGather *cells = BindlessBuffer(VolumeGather, scene.B, slots.Gather) + draw.FirstGather;
            depth += SumCells(origin, d, range, enough, [&](float3 p, thread float4 &cube) __attribute__((always_inline)) {
                return UnpackSharedExponent(cells[CubeOf(lo, draw.GatherSide, uint3(draw.GatherCells), p, cube)].Extinction);
            });
            continue;
        }
        device const uint *means = BindlessBuffer(uint, scene.B, slots.Cells) + draw.FirstCell;
        const float side = float(1u << draw.CellLog2);
        const uint3 count = VolumeCellCounts(draw);
        const auto grid = draw.CellGrid == InvalidOffset ? VoxelGrid{} : VoxelGrid::Make(scene.B, slots.Store, draw.CellGrid);
        for (auto spans = SpansOf(scene, i, origin, d, crossed, 0.f, limit); spans.Next(scene, i); FinishStackWrites()) {
            const float2 span(spans.Enter, spans.Exit);
            if (Interiors && draw.Interior == VolumeInterior::Even) {
                depth += (span.y - span.x) * ReducedExtinction(ReadVolume(scene, draw, draw.DepthTerms, float3(0), float3(1), float3(0)));
                continue;
            }
            depth += SumCells(origin, d, span, enough - depth, [&](float3 p, thread float4 &cube) __attribute__((always_inline)) {
                float still;
                const float3 from = moves ? MovedFrom(scene, draw, p, d, seconds, still) : p;
                uint cell;
                if (draw.CellGrid == InvalidOffset) cell = CubeOf(lo, side, count, from, cube);
                else {
                    int4 voxels;
                    cell = grid.Cell(int3(floor(from + .5f)), draw.CellLog2, voxels);
                    cube = float4(voxels) - float4(.5f, .5f, .5f, 0.f);
                }
                if (moves) {
                    cube = float4(lo + floor((p - lo) / side) * side, side);
                    if (any(from < lo) || any(from > hi)) return float3(0);
                }
                return cell == InvalidOffset ? float3(0) : UnpackSharedExponent(means[cell]);
            });
        }
    }
    return depth;
}

struct VolumeTrack {
    float3 Origin, Direction; // In voxels
    float Enter, Exit;
    float Clear; // The grids have no values before this distance.
    float Step; // Distance between samples
    float Peak; // The largest extinction near the last sample
    uint Draw;
};
// Keep up to `most` tracks that start nearest, in order. Lower `end` to where the first one left out starts, and return false for a track that is left out.
__attribute__((always_inline)) inline bool InsertTrack(thread VolumeTrack *tracks, uint most, thread uint &count, thread float &end, const thread VolumeTrack &track) {
    uint at = count;
    while (at > 0u && tracks[at - 1u].Enter > track.Enter) --at;
    if (count == most) end = min(end, at < count ? tracks[count - 1u].Enter : track.Enter);
    else ++count;
    if (at == most) return false;
    for (uint j = count - 1u; j > at; --j) tracks[j] = tracks[j - 1u];
    tracks[at] = track;
    return true;
}
// Light that reaches the start of a ray, and the part of the background that does.
// Through is the transmittance for scattered light, which includes light that scatters forward.
struct VolumeLightSum {
    float3 Light = float3(0), Transmittance = float3(1), Through = float3(1);
    float Holdout = 0.f;
};
struct VolumeRay {
    float3 Origin, Direction;
    float Start, End;
    float Pixel, PixelSlope; // Pixel width at the origin and its growth with distance
};
// Return the voxel position and distance where a ray crosses a volume's slice, with a negative distance for a miss. `size` is the volume's extent across it.
inline float4 VolumeSlice(const thread Scene &scene, VolumeRay ray, uint i, thread float &size) {
    constant VolumeSlots &slots = scene.View.Volumes;
    device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, scene.B, slots.Draws)[i];
    device const VolumeView &view = BindlessBuffer(VolumeView, scene.B, slots.Views)[i];
    device const AABB &box = BindlessBuffer(AABB, scene.B, slots.Boxes)[draw.Instance];
    const uint axis = slots.SliceAxis;
    const float3 origin = TransformPoint(view.VoxelFromWorld, ray.Origin), direction = view.VoxelFromWorld.Linear.Unpack() * ray.Direction;
    const float slope = (draw.ObjectFromVoxel.Linear.Unpack() * direction)[axis];
    size = (box.Max[axis] - box.Min[axis]) * length(scene.Model(draw.Instance).Linear.Unpack()[axis]);
    if (!view.Valid || slope == 0.f) return float4(-1);
    const float t = (mix(box.Min[axis], box.Max[axis], slots.SlicePosition) - TransformPoint(draw.ObjectFromVoxel, origin)[axis]) / slope;
    const float3 p = origin + direction * t;
    return any(p < float3(draw.Bounds.Min)) || any(p > float3(draw.Bounds.Max)) ? float4(-1) : float4(p, t);
}
struct VolumeMarchInput {
    VolumeRay Ray;
    float Jitter;
    float Moment; // Of the ray in the shutter, from zero to one
    device const uint *Mask; // One bit for each draw, or null for every draw
    bool Primary = false;
    uint KeyLight = InvalidOffset; // Of the workspace lights, if they stand in for the scene's
};

inline uint VolumeMaskWord(const thread Scene &scene, const thread VolumeMarchInput &in, uint word) {
    if (in.Mask) return in.Mask[word];
    constant VolumeSlots &slots = scene.View.Volumes;
    const uint left = slots.Count - word * 32u;
    uint mask = left < 32u ? (1u << left) - 1u : ~0u;
    // A camera ray continued through a blended surface has no screen tile mask.
    if (in.Primary) {
        for (uint bits = mask; bits; bits &= bits - 1u) {
            const uint bit = ctz(bits);
            const uint instance = BindlessBuffer(VolumeDraw, scene.B, slots.Draws)[word * 32u + bit].Instance;
            if (scene.InstanceStates(scene.View.InstanceStateSlot)[instance] & InstanceCameraHidden) mask &= ~(1u << bit);
        }
    }
    return mask;
}

// Choose the light cell around a position with its trilinear weight, or the cell of the read voxel where that cell has no values.
__attribute__((always_inline)) inline uint VolumeCell(const thread Scene &scene, device const VolumeDraw &draw, float3 p, int3 voxel, thread uint &rng) {
    const uint log2 = draw.CellLog2;
    const float size = float(1u << log2);
    const float3 random = RayRandom3(rng);
    if (draw.CellGrid == InvalidOffset) {
        const uint3 count = VolumeCellCounts(draw), c = uint3(clamp(floor((p - float3(draw.Bounds.Min)) / size - .5f + random), 0.f, float3(count - 1u)));
        return BoxIndex(c, count);
    }
    const auto grid = VoxelGrid::Make(scene.B, scene.View.Volumes.Store, draw.CellGrid);
    int4 cube;
    const uint cell = grid.Cell((int3(floor((p + .5f) / size - .5f + random)) << log2) + (1 << log2) / 2, log2, cube);
    return cell == InvalidOffset ? grid.Cell(voxel, log2, cube) : cell;
}
inline float3 VolumeCellDepth(const thread Scene &scene, device const VolumeDraw &draw, uint cell, uint light) {
    return UnpackSharedExponent(BindlessBuffer(uint, scene.B, scene.View.Volumes.Cells)[draw.FirstCell + (1u + light) * draw.CellCount + cell]);
}
// Choose a gather cell with its share of a box two cells wide around a position.
// The box holds equal shares of the eight sets of directions that cells gather from.
inline uint VolumeGatherCell(device const VolumeDraw &draw, float3 p, float3 random) {
    const uint3 count = uint3(draw.GatherCells), c = uint3(clamp(floor((p - float3(draw.Bounds.Min)) / draw.GatherSide + 2.f * random - 1.f), 0.f, float3(count - 1u)));
    return draw.FirstGather + BoxIndex(c, count);
}
// One of 16 even directions in one of eight orientations.
inline float3 GatherDirection(uint ray, uint set) {
    const float z = 1.f - (2.f * float(ray) + 1.f) / float(VolumeGatherRays), angle = 2.f * M_PI_F * fract(float(ray) * .618033989f + float(set) * .381966011f);
    const float3 axis = normalize(float3(set & 1u ? 1.f : -1.f, set & 2u ? 1.f : -1.f, set & 4u ? .5f : -.5f));
    return RayFrame(axis) * float3(sqrt(1.f - z * z) * float2(cos(angle), sin(angle)), z);
}

// Write the light that a cell sends when a light field and its own emission reach it.
inline void WriteSource(device VolumeSource &out, device const VolumeGather &gather, device const VolumeLightField &field, float3 emission) {
    const float3 scattering = UnpackSharedExponent(gather.Scattering);
    float3 gradient[3];
    float scale = 0.f;
    for (uint a = 0; a < 3u; ++a) {
        gradient[a] = gather.Phase * scattering * float3(field.Gradient[a]);
        scale = max(scale, max3(abs(gradient[a].x), abs(gradient[a].y), abs(gradient[a].z)));
    }
    out.Extinction = gather.Extinction;
    out.Mean = scattering * float3(field.Mean) + emission;
    out.Scale = scale;
    for (uint a = 0; a < 3u; ++a) {
        const uint3 part = uint3(round(gradient[a] * (scale > 0.f ? 511.f / scale : 0.f)) + 511.f);
        out.Gradient[a] = part.x | part.y << 10u | part.z << 20u;
    }
}

struct GatherPoint {
    float3 Position; // The world position of a gather cell's center
    uint Set; // Eight sets of directions alternate between neighbors.
};
inline GatherPoint GatherPointOf(const thread Scene &scene, device const VolumeDraw &draw, uint i, uint cell) {
    const uint3 c = BoxPlace(cell - draw.FirstGather, uint3(draw.GatherCells));
    device const VolumeView &placed = BindlessBuffer(VolumeView, scene.B, scene.View.Volumes.Views)[i];
    return {TransformPoint(placed.WorldFromVoxel, float3(draw.Bounds.Min) + (float3(c) + .5f) * draw.GatherSide), (c.x & 1u) | (c.y & 1u) << 1u | (c.z & 1u) << 2u};
}
// The mean over all directions of a light field times a phase function with the mean cosine g, for light that leaves toward the start of a ray.
inline float3 ScatterField(device const VolumeLightField &field, float g, float3 direction) {
    return float3(field.Mean) + g * (float3(field.Gradient[0]) * direction.x + float3(field.Gradient[1]) * direction.y + float3(field.Gradient[2]) * direction.z);
}

// Solid shading lights volumes evenly from every workspace light and shadows the key light.
inline float3 VolumeStudioLight(const thread Scene &scene, uint key, float3 depth) {
    constant WorkspaceLights &studio = scene.Workspace;
    float3 light = float3(studio.AmbientColor);
    for (uint l = 0; l < 4u; ++l) light += float3(studio.Lights[l].DiffuseColor) * (l == key ? exp(-depth) : float3(.25f));
    return light;
}

// Add one plane of each volume, read as if its values continued across the volume.
__attribute__((always_inline)) inline void SliceVolumes(const thread Scene &scene, const thread VolumeMarchInput &in, thread VolumeLightSum &out, thread uint &rng) {
    constant VolumeSlots &slots = scene.View.Volumes;
    float past = in.Ray.Start;
    for (uint last = 0;; FinishStackWrites()) {
        float nearest = in.Ray.End;
        uint next = InvalidOffset;
        float3 at;
        float depth;
        for (uint word = 0; word * 32u < slots.Count; ++word, FinishStackWrites()) {
            for (uint bits = VolumeMaskWord(scene, in, word); bits; bits &= bits - 1u, FinishStackWrites()) {
                const uint i = word * 32u + ctz(bits);
                float size;
                const auto hit = VolumeSlice(scene, in.Ray, i, size);
                if (hit.w < past || (hit.w == past && i < last) || hit.w >= nearest) continue;
                nearest = hit.w;
                next = i;
                at = hit.xyz;
                depth = size;
            }
        }
        if (next == InvalidOffset) return;
        past = nearest;
        last = next + 1u;
        device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, scene.B, slots.Draws)[next];
        const float3 random = RayRandom3(rng);
        const auto sample = ReadVolume(scene, draw, draw.DepthTerms, at, float3(1), random);
        const float3 through = exp(-sample.Extinction * depth);
        if (in.Primary && (scene.InstanceStates(scene.View.InstanceStateSlot)[draw.Instance] & InstanceMatte)) {
            out.Holdout += dot(out.Transmittance * (1.f - through), float3(1.f / 3.f));
            out.Transmittance *= through;
            out.Through = out.Transmittance;
            continue;
        }
        if (all(sample.Scattering <= 0.f)) continue;
        const uint cell = VolumeCell(scene, draw, at, int3(floor(at + random)), rng);
        out.Light += out.Transmittance * (1.f - through) * sample.Scattering / sample.Extinction * VolumeStudioLight(scene, in.KeyLight, VolumeCellDepth(scene, draw, cell, 0u));
        out.Transmittance *= through;
        out.Through = out.Transmittance;
    }
}

// Scattering along a stretch of a ray that adds up to little light, and one of its points, chosen by its share.
struct VolumeStretch {
    float3 Weight; // The part of the light at the point that reaches the start of the ray
    float3 Voxel;
    int3 Read; // The voxel that was read there
    float Distance, Phase;
    uint Draw;
};
// Return the light that scatters at a point toward the start of a ray.
__attribute__((always_inline)) inline float3 LightStretch(const thread Scene &scene, const thread VolumeMarchInput &in, const thread VolumeStretch &at, thread uint &rng) {
    constant SceneViewUBO &view = scene.View;
    device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, scene.B, view.Volumes.Draws)[at.Draw];
    const uint cell = VolumeCell(scene, draw, at.Voxel, at.Read, rng);
    if (in.KeyLight != InvalidOffset) return VolumeStudioLight(scene, in.KeyLight, VolumeCellDepth(scene, draw, cell, 0u));
    const uint lights = view.DomeStart;
    float3 incident(0);
    if (lights) {
        const float3 position = in.Ray.Origin + in.Ray.Direction * at.Distance;
        const uint chosen = min(lights, VolumeLightSamples), first = lights > chosen ? min(uint(RayRandom(rng) * float(lights)), lights - 1u) : 0u;
        for (uint n = 0; n < chosen; ++n, FinishStackWrites()) {
            const uint light = (first + n * lights / chosen) % lights;
            const float3 passed = exp(-VolumeCellDepth(scene, draw, cell, light));
            if (all(passed <= 0.f)) continue;
            const auto emitted = VolumeLight(scene, light, draw.Instance, position, rng);
            if (any(emitted.Radiance > 0.f)) incident += emitted.Radiance * passed * VolumePhase(at.Phase, dot(emitted.L, in.Ray.Direction));
        }
        incident *= float(lights) / float(chosen);
    }
    // A mesh sample's direction and visibility belong to the same endpoint.
    if (view.MeshLightCount) {
        device const auto *cells = BindlessBuffer(uint, scene.B, view.Volumes.Cells) + draw.FirstCell + (1u + lights) * draw.CellCount + cell;
        for (uint i = 0; i < VolumeEmitterSamples; ++i) {
            const float3 direction = DecodeRayNormal(float2(as_type<half2>(cells[draw.CellCount])));
            incident += UnpackSharedExponent(cells[0]) * VolumePhase(at.Phase, dot(direction, in.Ray.Direction));
            cells += 2u * draw.CellCount;
        }
    }
    device const VolumeGather &gather = BindlessBuffer(VolumeGather, scene.B, view.Volumes.Gather)[VolumeGatherCell(draw, at.Voxel, RayRandom3(rng))];
    return incident + (1.f - ForwardShare(at.Phase)) * max(ScatterField(gather.Field, ReducedCosine(at.Phase), in.Ray.Direction), 0.f);
}

// March the tracked volumes from `start` to `end`. A copy of a single track stays in registers.
template<uint N>
__attribute__((always_inline)) inline void MarchVolumeTracks(const thread Scene &scene, const thread VolumeMarchInput &in, thread VolumeTrack *all_tracks, uint count, float start, float end, thread uint &rng, thread VolumeLightSum &out) {
    constant SceneViewUBO &view = scene.View;
    VolumeTrack single = all_tracks[0];
    thread VolumeTrack *tracks = N == 1u ? &single : all_tracks;
    const uint tracked = N == 1u ? 1u : count;
    thread float3 &through = out.Through;
    VolumeStretch stretch{};
    const float seconds = mix(view.VolumeShutter.x, view.VolumeShutter.y, in.Moment);
    float t = start;
    for (uint steps = 0;; FinishStackWrites()) {
        // Threads of a SIMD group run a branch together, so light their stretches at the same steps.
        // Every way out of the loop passes this branch, so the code that lights a stretch exists once.
        const bool done = !(t < end), full = max3(stretch.Weight.x, stretch.Weight.y, stretch.Weight.z) > VolumeStretchWeight;
        if ((done || (full && steps % VolumeLightSteps == 0u)) && any(stretch.Weight > 0.f)) {
            out.Light += stretch.Weight * LightStretch(scene, in, stretch, rng);
            stretch.Weight = float3(0);
        }
        if (done) break;
        float dt = VolumeFar, next = VolumeFar;
        for (uint k = 0; k < tracked; ++k, N > 1u ? FinishStackWrites() : void()) {
            const thread auto &track = tracks[k];
            if (track.Exit <= t) continue;
            if (track.Enter > t) next = min(next, track.Enter);
            else {
                const float usual = max(track.Step, in.Ray.Pixel + in.Ray.PixelSlope * t);
                dt = min(dt, clamp(VolumeStepDepth / max(track.Peak, 1e-20f), .125f * usual, usual));
                if (Interiors) next = min(next, track.Exit);
            }
        }
        if (dt == VolumeFar) {
            t = min(next, end);
            continue;
        }
        // The coefficients can jump at the boundary of a mesh.
        if (Interiors) dt = min(dt, next - t);
        const float s = t + in.Jitter * dt;
        float clear = VolumeFar;
        float3 extinction(0), reduced(0), emission(0), scattering(0), matte(0);
        for (uint k = 0; k < tracked; ++k, N > 1u ? FinishStackWrites() : void()) {
            thread auto &track = tracks[k];
            if (track.Exit <= s) continue;
            const float idle = max(track.Enter, track.Clear);
            if (idle > s) {
                clear = min(clear, idle);
                continue;
            }
            device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, scene.B, view.Volumes.Draws)[track.Draw];
            float3 p = track.Origin + track.Direction * s;
            const float3 random = RayRandom3(rng);
            float still = VolumeFar;
            if (Motion && seconds != 0.f && draw.Velocity != InvalidOffset) p = MovedFrom(scene, draw, p, track.Direction, seconds, still);
            const auto sample = ReadVolume(scene, draw, draw.TermCount, p, track.Direction, random);
            track.Peak = sample.Peak;
            track.Clear = s + min(sample.Leave, still);
            clear = min(clear, track.Clear);
            extinction += sample.Extinction;
            if (in.Primary && (scene.InstanceStates(view.InstanceStateSlot)[draw.Instance] & InstanceMatte)) {
                matte += sample.Extinction;
                reduced += sample.Extinction;
                continue;
            }
            reduced += ReducedExtinction(sample);
            emission += sample.Emission;
            if (any(sample.Scattering > 0.f)) {
                scattering += sample.Scattering;
                const float share = dot(through * sample.Scattering, float3(dt));
                if (RayRandom(rng) * (dot(stretch.Weight, float3(1)) + dot(through * scattering, float3(dt))) < share) {
                    stretch.Voxel = p;
                    stretch.Read = int3(floor(p + random));
                    stretch.Distance = s;
                    stretch.Phase = MeanCosine(sample);
                    stretch.Draw = track.Draw;
                }
            }
        }
        const float3 optical = reduced * dt, passed = exp(-optical);
        const float3 reached = through * select(dt * (1.f - .5f * optical), (1.f - passed) / reduced, optical > 1e-4f);
        out.Light += reached * emission;
        stretch.Weight += reached * scattering;
        ++steps;
        through *= passed;
        const float3 transmission = exp(-extinction * dt);
        // Overlapping media absorb in proportion to their extinction at this sample.
        if (in.Primary && any(matte > 0.f))
            out.Holdout += dot(out.Transmittance * (1.f - transmission) * matte / max(extinction, 1.e-20f), float3(1.f / 3.f));
        out.Transmittance *= transmission;
        const bool opaque = max3(through.x, through.y, through.z) < VolumeOpaque;
        if (opaque) out.Transmittance = float3(0);
        // The rest of an empty cube holds nothing, but a step can end beyond it.
        t = opaque ? end : max(t + dt, clear);
    }
}

// Add the volumes along a ray behind those of `out`.
__attribute__((always_inline)) inline void MarchVolumes(const thread Scene &scene, const thread VolumeMarchInput &in, thread VolumeLightSum &out, thread uint &rng) {
    constant VolumeSlots &slots = scene.View.Volumes;
    if (slots.SliceAxis != InvalidOffset) return SliceVolumes(scene, in, out, rng);
    const bool moves = Motion && PlacementsMove(scene);
    const float3 inverse = InverseDirection(in.Ray.Direction);
    for (float start = in.Ray.Start; start < in.Ray.End; FinishStackWrites()) {
        VolumeTrack tracks[VolumeTracks];
        uint count = 0;
        float end = in.Ray.End;
        for (uint word = 0; word * 32u < slots.Count; ++word, FinishStackWrites()) {
            for (uint bits = VolumeMaskWord(scene, in, word); bits; bits &= bits - 1u, FinishStackWrites()) {
                const uint i = word * 32u + ctz(bits);
                if (MissesVolume(scene, i, in.Ray.Origin, inverse, start, in.Ray.End)) continue;
                device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, scene.B, slots.Draws)[i];
                device const VolumeView &view = BindlessBuffer(VolumeView, scene.B, slots.Views)[i];
                const Affine to_voxel = moves ? PoseAt(view.VoxelFromWorldAt, in.Moment) : view.VoxelFromWorld;
                VolumeTrack track{TransformPoint(to_voxel, in.Ray.Origin), to_voxel.Linear.Unpack() * in.Ray.Direction};
                const float2 range = CrossBox(track.Origin, track.Direction, float3(view.Swept.Min), float3(view.Swept.Max));
                if (range.x >= min(range.y, in.Ray.End) || range.y <= start) continue;
                track.Step = draw.Step / length(track.Direction);
                track.Draw = i;
                for (auto spans = SpansOf(scene, i, track.Origin, track.Direction, range, start, in.Ray.End); spans.Next(scene, i); FinishStackWrites()) {
                    track.Enter = spans.Enter;
                    track.Exit = spans.Exit;
                    // March up to the first stretch left out.
                    if (!InsertTrack(tracks, VolumeTracks, count, end, track)) break;
                }
            }
        }
        if (count == 0u) break;
        // More volumes than tracks overlap here, so the farthest of them are missing.
        if (end <= start) end = in.Ray.End;
        const float first = max(start, tracks[0].Enter);
        if (count == 1u) MarchVolumeTracks<1>(scene, in, tracks, count, first, end, rng, out);
        else MarchVolumeTracks<VolumeTracks>(scene, in, tracks, count, first, end, rng, out);
        if (max3(out.Through.x, out.Through.y, out.Through.z) < VolumeOpaque) return;
        start = end;
    }
}
// Add the background light that scatters forward. It comes from a wide cone, which the sky stands in for.
// Ray tracing takes it from a surface behind the volumes, because surfaces hide the sky.
// Rays from a surface leave out the domes, because their direct light already includes what scatters forward.
inline void ScatterBackground(const thread Scene &scene, float3 direction, bool surface, thread VolumeLightSum &sum, bool domes = true) {
    const float3 forward = max(sum.Through - sum.Transmittance, 0.f);
    if (surface && scene.View.RayActive) sum.Transmittance = sum.Through;
    else if (any(forward > 0.f)) sum.Light += forward * VolumeSky(scene, direction, InvalidOffset, domes);
}

// Return the distance along a ray to a device depth.
inline float DepthDistance(const thread Scene &scene, float3 origin, float3 direction, float depth) {
    const float4x4 to_clip = scene.ViewProj();
    const float4 start = to_clip * float4(origin, 1.f), slope = to_clip * float4(direction, 0.f);
    return (depth * start.w - start.z) / (slope.z - depth * slope.w);
}
// Return the ray through a pixel's center, limited by the camera's planes and the device depth of a surface.
inline VolumeRay VolumeViewRay(const thread Scene &scene, uint2 pixel, float surface) {
    constant SceneViewUBO &view = scene.View;
    const float2 ndc = (float2(pixel) + .5f) / float2(view.ViewportSize) * float2(2, -2) + float2(-1, 1);
    const bool perspective = view.ScreenPixelScale > 0.f;
    // Perspective directions advance one unit of view depth.
    const float3 forward = WorldBackgroundDirection(scene, ndc);
    const float stretch = length(forward);
    VolumeRay ray;
    ray.Direction = forward / stretch;
    ray.Origin = CameraRayOrigin(scene, ndc);
    ray.Start = perspective ? view.CameraNear * stretch : DepthDistance(scene, ray.Origin, ray.Direction, 1.f);
    ray.End = min(perspective ? view.CameraFar * stretch : DepthDistance(scene, ray.Origin, ray.Direction, 0.f), VolumeFar);
    ray.Pixel = perspective ? 0.f : -view.ScreenPixelScale;
    ray.PixelSlope = perspective ? view.ScreenPixelScale / stretch : 0.f;
    if (surface > 0.f) ray.End = min(ray.End, DepthDistance(scene, ray.Origin, ray.Direction, surface));
    if (view.ClipPlaneCount) {
        const float3x3 rotation = view.ViewRotation.Unpack();
        const float3 origin = rotation * (ray.Origin - float3(view.ClipOrigin)), direction = rotation * ray.Direction;
        for (uint i = 0; i < view.ClipPlaneCount; ++i, FinishStackWrites()) {
            const float4 plane = float4(BindlessBuffer(packed_float4, scene.B, view.ClipPlaneSlot)[view.ClipPlaneOffset + i]);
            const float side = dot(plane.xyz, origin) + plane.w, slope = dot(plane.xyz, direction);
            if (slope > 0.f) ray.Start = max(ray.Start, -side / slope);
            else if (slope < 0.f) ray.End = min(ray.End, -side / slope);
            else if (side < 0.f) ray.End = ray.Start;
        }
    }
    return ray;
}

inline uint VolumeSeed(VolumeRay ray, uint frame) {
    const uint3 at = as_type<uint3>(ray.Origin + ray.Direction);
    return RayHash(at.x ^ RayHash(at.y ^ RayHash(at.z))) ^ RayHash(frame);
}

// Return the distance along a ray where a volume becomes visible, or a negative value.
inline float VolumeCover(const thread Scene &scene, VolumeRay ray, uint i) {
    constant VolumeSlots &slots = scene.View.Volumes;
    device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, scene.B, slots.Draws)[i];
    device const VolumeView &view = BindlessBuffer(VolumeView, scene.B, slots.Views)[i];
    // The mesh around an interior has its own outline and takes its clicks.
    if (!view.Valid || draw.Interior != VolumeInterior::None) return -1.f;
    if (slots.SliceAxis != InvalidOffset) {
        float size;
        const auto hit = VolumeSlice(scene, ray, i, size);
        if (hit.w < ray.Start || hit.w > ray.End) return -1.f;
        const float3 extinction = ReadVolume(scene, draw, draw.DepthTerms, hit.xyz, float3(1), float3(.5f)).Extinction;
        return max3(extinction.x, extinction.y, extinction.z) * size > VolumeVisible ? hit.w : -1.f;
    }
    const float3 origin = TransformPoint(view.VoxelFromWorld, ray.Origin), direction = view.VoxelFromWorld.Linear.Unpack() * ray.Direction;
    const float2 range = CrossBox(origin, direction, float3(draw.Bounds.Min), float3(draw.Bounds.Max));
    const float end = min(range.y, ray.End), voxel = 1.f / length(direction);
    float depth = 0.f;
    for (float t = max(range.x, ray.Start); t < end; FinishStackWrites()) {
        const float dt = max(voxel, ray.Pixel + ray.PixelSlope * t), s = t + .5f * dt;
        const auto sample = ReadVolume(scene, draw, draw.TermCount, origin + direction * s, direction, float3(.5f));
        const float3 seen = sample.Extinction + sample.Emission;
        depth += max3(seen.x, seen.y, seen.z) * dt;
        if (depth > VolumeVisible) return s;
        t = max(t + dt, s + sample.Leave);
    }
    return -1.f;
}
