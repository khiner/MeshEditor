#pragma METAL fp math_mode(relaxed)
#include "gpu/PbrFeature.h"
#define SPECIALIZE_PBR_SCENE
#include "RayTracing.h"

// Walk only volume boundaries in increasing distance. The first crossing of each object
// is an exit if the camera starts inside it. Put the nearest exit on top of the stack.
kernel void RayCameraMedia(
    device const BindlessSet &bindless [[buffer(0)]], device uint *seen [[buffer(1)]], constant SceneViewUBO &view [[buffer(2)]],
    constant ViewportThemeUbo &theme [[buffer(3)]], constant WorkspaceLights &workspace [[buffer(4)]],
    instance_acceleration_structure acceleration [[buffer(5)]], device const RayTracingInstance *instances [[buffer(6)]],
    BOUNDARY_PROGRAMS, device float *environment [[buffer(8)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    const RayGeometry rt{acceleration, instances, {}, programs};
    RayMediumState media{};
    const float3 direction = normalize(float3(0.75487766f, 0.312349f, 0.57821f));
    ray r{float3(view.CameraPosition), direction, 0.0f, INFINITY};
    intersector<triangle_data, instancing> query;
    query.assume_geometry_type(geometry_type::triangle);
    while (media.Count < RayMediumCapacity && r.min_distance < r.max_distance) {
        const auto hit = query.intersect(r, acceleration, 2u);
        if (hit.type == intersection_type::none) break;
        r.min_distance = nextafter(hit.distance, INFINITY);
        const uint volume = instances[hit.instance_id].VolumeIndex;
        const uint bit = 1u << (volume & 31u);
        device uint &word = seen[volume >> 5u];
        if (word & bit) continue;
        const auto triangle = ResolveRayTriangle(scene, rt, hit.instance_id, hit.primitive_id);
        if (RayElementHidden(scene, triangle)) continue;
        const uint material = triangle.Material(scene);
        device const auto &m = scene.Materials(view.MaterialSlot)[material];
        if (!SolidMedium(m) || (EnableMeshLights && LightOnly(scene, triangle.Draw.FirstInstance, material))) continue;
        if (m.AlphaMode != MaterialAlphaMode::Opaque) {
            const auto uv = hit.triangle_barycentric_coord;
            const float alpha = RayCoverage(programs, scene, triangle, uv, material, m);
            if (m.AlphaMode == MaterialAlphaMode::Mask ? alpha < m.AlphaCutoff : alpha <= 0.f) continue;
        }
        const auto surface = BoundarySurface(scene, rt, triangle, hit.instance_id, hit.primitive_id, hit.triangle_barycentric_coord, m);
        const auto boundary = BoundaryAt(scene, programs, surface, triangle, hit.triangle_barycentric_coord, direction, material, m);
        if (!boundary.Solid) continue;
        word |= bit;
        if (dot(surface.GeometricNormal, direction) <= 0.0f) continue;
        for (uint i = media.Count++; i; --i) {
            media.Extinction[i] = media.Extinction[i - 1u];
            media.Objects[i] = media.Objects[i - 1u];
        }
        media.Extinction[0] = boundary.Extinction;
        media.Objects[0] = surface.ObjectId;
    }
    *reinterpret_cast<device RayMediumState *>(environment) = media;
}
