#pragma METAL fp math_mode(relaxed)
#include "gpu/PbrFeature.h"
#define SPECIALIZE_PBR_SCENE
#include "MeshLight.h"

// One leaf covers four consecutive live or vacant triangle handles, or four patches of a textured triangle.
kernel void MeshLightLeaves(SCENE_ARGS, constant MeshLightBuild &job [[buffer(1)]], BOUNDARY_PROGRAMS, uint i [[thread_position_in_grid]]) {
    const Scene scene{bindless, view, theme, workspace};
    device auto *raw = BindlessBufferMutable(float4, bindless, view.MeshLightSlot);
    const auto record = MeshLightAt(scene, job.Binding);
    const uint depth = reinterpret_cast<device const MeshLightTree *>(raw)[job.Binding + 1].Subdivision;
    const uint slot = record.Instance.Transform;
    const auto draw = scene.InstanceDraw(slot);
    MeshLightNode children[4]{};
    float4 weights(-1); // A vacant or hidden handle is distinct from a black pilot.
    const uint n = min(4u, job.Count - 4 * i);
    for (uint k = 0; k < n; ++k) {
        const uint code = i * 4 + k;
        const uint t = code >> (2 * depth);
        if (!LightTriangleLive(scene, draw, job.Live, t)) continue;
        const auto tri = LightTriangleOf(scene, draw, t);
        const float patch = TriangleArea(tri.E, tri.F) / float(1u << (2 * depth));
        if (!(patch > 0)) continue;
        float3 p = tri.P, e = tri.E, f = tri.F;
        float gain = 1;
        if (MaterialSync(record.Source.Pole) == MaterialSync::TintByMaterialGlow) {
            const float3 origin = MeshLightBary(code, depth, float2(0));
            p += origin.x * e + origin.y * f;
            e *= origin.z;
            f *= origin.z;
            const auto hit = MeshLightHit(scene, draw, t);
            const uint material = hit.Material(scene);
            device const auto &surface = scene.Materials(scene.View.MaterialSlot)[material];
            if (MeshLightMode(record.Source, material, surface) == MaterialSync::TintByMaterialGlow) {
                // Include the boundary of the patch, where filtering can reach bright neighbors.
                const float2 a = origin.xy, b = a + float2(origin.z, 0), c = a + float2(0, origin.z);
                const float2 samples[] = {(a + b + c) / 3.f, a, b, c};
                const float3x3 m = scene.Model(slot).Linear.Unpack();
                const float3 n = RayGeometricNormal(scene, draw, m * tri.E, m * tri.F);
                gain = 0;
                const uint probes = depth ? 4u : 1u;
                for (uint j = 0; j < probes; ++j) {
                    const float3 tint = MeshTint(scene, programs, hit, samples[j], n, material, surface);
                    gain += (depth ? (j ? 1.f / 12.f : .75f) : 1.f) * max(0.f, max3(tint.x, tint.y, tint.z));
                }
            }
        }
        // The mean squared distance from a triangle's centroid is the sum of squared edge lengths divided by 36.
        const float radius = sqrt((dot(e, e) + dot(f, f) + dot(e - f, e - f)) / 36.f);
        weights[k] = gain * patch;
        children[k] = {p + (e + f) / 3.f, radius, weights[k], patch, 0, 1};
    }
    raw[job.Children + i] = weights;
    reinterpret_cast<device MeshLightNode *>(raw + job.First)[i] = MeshLightCluster(children, n);
}
