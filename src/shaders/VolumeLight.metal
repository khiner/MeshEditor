#pragma METAL fp math_mode(relaxed)
// Light the cells of volumes from the scene's lights, with the shadows of surfaces and volumes.
#include "PbrLighting.h"
#include "VolumeMarch.h"

#define VOLUME_LIGHT_ARGS SCENE_ARGS, constant VolumePushConstants &pc [[buffer(BufferIndex_PushConstants)]], instance_acceleration_structure acceleration [[buffer(5), function_constant(EnableShadows)]], device const RayTracingInstance *instances [[buffer(6), function_constant(EnableShadows)]], BOUNDARY_PROGRAMS, RayIntersections intersections [[buffer(BufferIndex_Intersections), function_constant(EnableShadows)]]

// The part of a light that surfaces pass toward a point.
// Trace inline. Registers that a call here saves in private memory can read as zero after it.
inline float3 SurfaceVisibility(const thread Scene &scene, RayGeometry rays, LightRecord light, float3 position, float3 direction, float limit) {
    if (!EnableShadows || light.Instance.Casters == InvalidOffset || !scene.View.RayInstanceCount) return float3(1);
    rays.Casters = light.Instance.Casters;
    const ShadowStyle style = light.Source.Shadow;
    const bool styled = (style.Falloff > 0 && style.Distance > 0) || any(float3(style.Color) != 0);
    if (EnableTransmission || EnableAlphaBlend || styled) [[clang::always_inline]]
        return RayTransmittance(scene, rays, position, direction, limit, scene.View.RayTransmissionShadows, {}, styled ? &style : nullptr);
    return float3(!RayOccluded(scene, rays, position, direction, limit, OpaqueShadows, CullShadowBackfaces));
}

// Sum the light that a point receives from one light, with its direction and its shadows.
// `depth_at` returns the optical depth of volumes along a direction up to a distance.
template<typename DepthAt, typename Add>
inline void LightPoint(const thread Scene &scene, const thread RayGeometry &rays, uint index, uint instance, float3 position, thread uint &rng, DepthAt depth_at, Add add) {
    const bool mesh = EnableMeshLights && index == scene.View.DomeStart;
    const bool extended = mesh || LightAt(scene.B, scene.View, index).Source.Sampled || IsAreaLight(LightAt(scene.B, scene.View, index).Source.Type);
    const uint samples = extended ? VolumeEmitterSamples : 1u;
    for (uint i = 0; i < samples; ++i, FinishStackWrites()) {
        uint selected = index;
        const auto emitted = mesh ? SampleMeshLight(scene, rays.Programs, instance, position, float4(RayRandom(rng), RayRandom(rng), RayRandom(rng), RayRandom(rng)), selected) :
                                    VolumeLight(scene, index, instance, position, rng);
        if (all(emitted.Radiance <= 0.f)) {
            if (mesh) add(float3(0), float3(0, 0, 1), float3(1));
            continue;
        }
        const auto light = mesh ? MeshLightAt(scene, selected) : LightAt(scene.B, scene.View, selected);
        float3 passed(1);
        if (light.Source.Shadows && light.Source.Shadow.Distance != 0.f) {
            float limit = light.Source.Type == LightType::Directional ? VolumeFar : length(emitted.Target);
            if (light.Source.Shadow.Distance > 0.f) limit = min(limit, light.Source.Shadow.Distance);
            // The mesh endpoint is offset from its triangle, so trace the segment to that same endpoint.
            const float3 direction = mesh ? normalize(emitted.Target) : emitted.L;
            passed = mix(float3(light.Source.Shadow.Color), float3(1), exp(-depth_at(direction, limit, light.Instance.Casters)));
            if (any(passed > 0.f)) passed *= SurfaceVisibility(scene, rays, light, position, direction, limit);
        }
        add(emitted.Radiance / float(samples), emitted.L, passed);
    }
}

// Write each light cell's optical depth toward one light, where surfaces add to the depth.
kernel void VolumeCells(VOLUME_LIGHT_ARGS, uint2 at [[thread_position_in_grid]]) {
    const Scene scene{bindless, view, theme, workspace};
    device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, bindless, view.Volumes.Draws)[pc.Draw];
    device const VolumeView &placed = BindlessBuffer(VolumeView, bindless, view.Volumes.Views)[pc.Draw];
    device uint *cells = BindlessBufferMutable(uint, bindless, view.Volumes.Cells) + draw.FirstCell;
    if (!placed.Valid) return;
    const float4 cube = VolumeCellCube(scene, draw, at.x);
    uint rng = RayHash(at.x);
    float3 lit(0), full(0);
    uint offset = (1u + at.y) * draw.CellCount + at.x;
    const bool mesh = EnableMeshLights && at.y == view.DomeStart;
    LightPoint(
        scene, {acceleration, instances, intersections, programs}, at.y, draw.Instance, TransformPoint(placed.WorldFromVoxel, cube.xyz + .5f * cube.w), rng,
        [&](float3 direction, float limit, uint casters) { return VolumeDepth(scene, TransformPoint(placed.WorldFromVoxel, cube.xyz + .5f * cube.w), direction, limit, casters); },
        [&](float3 radiance, float3 direction, float3 passed) {
            if (mesh) {
                cells[offset] = PackSharedExponent(radiance * passed);
                cells[offset + draw.CellCount] = as_type<uint>(half2(EncodeRayNormal(direction)));
                offset += 2u * draw.CellCount;
                return;
            }
            lit += radiance * passed;
            full += radiance;
        }
    );
    if (!mesh) cells[offset] = PackSharedExponent(select(float3(0), -log(max(lit / full, 1e-37f)), full > 0.f));
}

// Write the light that each gather cell sends directly from the scene's lights and its emission, and clear the solver's other vectors.
kernel void VolumeDirect(VOLUME_LIGHT_ARGS, uint cell [[thread_position_in_grid]]) {
    const Scene scene{bindless, view, theme, workspace};
    device VolumeGather *cells = BindlessBufferMutable(VolumeGather, bindless, view.Volumes.Gather);
    device VolumeGather &out = cells[cell];
    out.Field = out.Residual = out.Step = out.StepImage = out.Image = {};
    device const VolumeDraw &draw = BindlessBuffer(VolumeDraw, bindless, view.Volumes.Draws)[out.Draw];
    device const VolumeView &placed = BindlessBuffer(VolumeView, bindless, view.Volumes.Views)[out.Draw];
    const uint3 count = uint3(draw.GatherCells);
    const int3 c = int3(BoxPlace(cell - draw.FirstGather, count));
    // Reads in a cell that scatters light also use its neighbors.
    bool lit = false;
    for (uint i = 0; i < 27u && placed.Valid && !lit; ++i, FinishStackWrites()) {
        const int3 n = clamp(c + int3(BoxPlace(i, uint3(3))) - 1, 0, int3(count) - 1);
        lit = cells[draw.FirstGather + BoxIndex(uint3(n), count)].Scattering != 0u;
    }
    out.Lit = lit;
    const float3 position = GatherPointOf(scene, draw, out.Draw, cell).Position, own = UnpackSharedExponent(out.Extinction);
    uint rng = RayHash(cell);
    for (uint l = 0; l < (lit && out.Scattering != 0u ? view.DomeStart + uint(EnableMeshLights && view.MeshLightCount) : 0u); ++l, FinishStackWrites()) {
        LightPoint(
            scene, {acceleration, instances, intersections, programs}, l, draw.Instance, position, rng,
            [&](float3 direction, float limit, uint casters) {
                // Light fades across the cell itself, so add the depth that gives its mean over the cell.
                const float3 d = abs(placed.VoxelFromWorld.Linear.Unpack() * direction);
                const float3 half_way = own * min(.5f * draw.GatherSide / max3(d.x, d.y, d.z), limit), across = 2.f * half_way;
                const float3 cell_mean = select(1.f - half_way, (1.f - exp(-across)) / across, across > 1e-3f);
                return VolumeDepth<true>(scene, position, direction, limit, casters) - half_way - log(cell_mean);
            },
            [&](float3 radiance, float3 direction, float3 passed) {
                const float3 light = radiance * passed * (.25f * M_1_PI_F);
                out.Residual.Mean += light;
                for (uint a = 0; a < 3u; ++a) out.Residual.Gradient[a] += 3.f * direction[a] * light;
            }
        );
    }
    WriteSource(BindlessBufferMutable(VolumeSource, bindless, view.Volumes.Sources)[cell], out, out.Residual, UnpackSharedExponent(out.Emission));
}

// Write the distance and light of the surfaces that each gather cell's rays reach.
kernel void VolumeHits(
    SCENE_ARGS, instance_acceleration_structure acceleration [[buffer(5)]], device const RayTracingInstance *instances [[buffer(6)]], BOUNDARY_PROGRAMS, RayIntersections intersections [[buffer(BufferIndex_Intersections)]],
    device const float *environment [[buffer(8)]], texture2d_array<float> lut [[texture(15)]], uint2 at [[thread_position_in_grid]]
) {
    const Scene scene{bindless, view, theme, workspace};
    device const VolumeGather &gather = BindlessBuffer(VolumeGather, bindless, view.Volumes.Gather)[at.y];
    if (!gather.Lit) return;
    const RayScene rays{acceleration, instances, intersections, programs, environment, lut};
    const auto point = GatherPointOf(scene, BindlessBuffer(VolumeDraw, bindless, view.Volumes.Draws)[gather.Draw], gather.Draw, at.y);
    const float3 direction = GatherDirection(at.x, point.Set);
    VolumeGatherHit out{VolumeFar, 0u};
    const auto surface = TraceRayHit(scene, rays, point.Position, direction, true).Surface;
    if (surface.Valid) {
        float3 light = surface.V.VertexColor.rgb;
        if (surface.Topology != RadiantTopology) {
            PbrContext ctx{scene, surface.V};
            ctx.SetSurface(surface, 0u);
            ctx.Secondary = ctx.Opaque = true;
            ctx.Outgoing = -direction;
            ctx.Footprint = 1.f;
            if (EnableMeshLights && MeshLightIndex(scene, surface.InstanceSlot) != InvalidOffset) ctx.EmissionWeight = 0;
            light = ShadeSecondary(scene, ctx, NonTriangleTopology ? surface.Topology : uint(MeshPrimitiveTopology::Triangle), surface.PointCoord, rays).rgb;
        }
        out = {distance(point.Position, surface.V.WorldPosition), PackSharedExponent(light)};
    }
    BindlessBufferMutable(VolumeGatherHit, bindless, view.Volumes.Hits)[at.y * VolumeGatherRays + at.x] = out;
}
