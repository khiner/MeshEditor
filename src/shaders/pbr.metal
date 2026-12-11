// Fast math that keeps Inf and NaN semantics.
#pragma METAL fp math_mode(relaxed)
#include "PbrLighting.h"
#include "Transparency.metal"

// The light of a raster surface's sized and area lights with and without their shadows, scaled as its color scales its light.
struct PbrSampledLight {
    float3 Shadowed, Unshadowed;
};

// Scene lights with their shadows, and image-based lighting of a rasterized surface.
// A filtered surface under filtered shadows leaves its sized and area lights out of its color, and sets `sampled` to their light.
template<bool Filtered>
inline float4 ShadeRaster(const thread Scene &scene, constant SceneViewUBO &view, const thread PbrContext &ctx, const thread RayScene &rays, uint topology, float2 point_coord, thread PbrSampledLight &sampled) {
    sampled = {};
    float4 base_color, unlit;
    if (ShadeUnlit<true>(scene, view, ctx, topology, point_coord, base_color, unlit)) return unlit;
    const PbrClosure cl = EvaluatePbrMaterial<true>(scene, view, ctx, base_color, ctx.LightLut);
    const PbrAreaTerms area = AreaTerms(view, cl, ctx.LightLut);
    const bool filter = Filtered && FilterShadows;
    // A frame binds an acceleration structure only for a scene with an instance to hit.
    // A helper thread's light feeds no derivative, so it traces no shadow ray.
    const bool shadows = EnableShadows && view.RayInstanceCount != 0u && !simd_is_helper_thread();
    // Once the mean holds every refinement frame's shadowed light, a filtered surface traces no sized or area light.
    const bool sample = !filter || view.ShadowSampleWeight > 0.0f;
    float2 shadow_noise{};
    if (shadows && !MultipleShadowSamples && !EnableTransmission && !EnableAlphaBlend && EnableAreaLights && SceneLightCount(view)) shadow_noise = ctx.LightLut.read(uint2(ctx.In.Position.xy) % 64u, 0u).xy;
    uint rng = 0u;
    float3 direct(0), shadowed(0), unshadowed(0);
    ForEachLight(scene, view, ctx, [&](LightRecord record, thread PbrLight &light) __attribute__((always_inline)) {
        float3 visibility(1);
        bool sampled_light = false;
        if (shadows && !LightVisibility(scene, ctx, rays, cl, record, light, rng, true, shadow_noise, sample, visibility, sampled_light)) return;
        const PbrLightColor l = ReflectLight(cl, light, area, ctx.LightLut, true);
        const float3 reflected = l.Diffuse + l.Glossy;
        if (filter && sampled_light) {
            unshadowed += reflected;
            shadowed += reflected * visibility;
        } else direct += reflected * visibility;
    });
    const PbrImageLight image = ImageLight(scene, view, ctx, cl);
    const float4 color = PbrSurfaceColor<true>(scene, view, ctx, cl, direct + image.Diffuse + image.Glossy, image.Occlusion);
    if (filter) {
        const float scale = PbrSurfaceScale(scene, view, ctx);
        sampled = {shadowed * scale, unshadowed * scale};
    }
    return color;
}

// The arguments shadow rays trace a raster fragment's scene with, which a frame binds when its scene lights cast shadows.
#define RASTER_RAY_ARGS instance_acceleration_structure acceleration [[buffer(5), function_constant(EnableShadows)]], device const RayTracingInstance *instances [[buffer(6), function_constant(EnableShadows)]], RayIntersections intersections [[buffer(BufferIndex_Intersections), function_constant(EnableShadows)]], texture2d_array<float> light_lut [[texture(15)]]
#define RASTER_RAYS \
    RayScene { acceleration, instances, intersections, nullptr, light_lut }

// Shades a transparent fragment and stores it in its pixel's transparency layers.
template<typename Varyings>
inline TransparencyStore ShadeTransparent(Varyings meshlet_in, TransparencyValues values, uint topology, uint pattern_word, device const BindlessSet &bindless, constant SceneViewUBO &view, constant ViewportThemeUbo &theme, constant WorkspaceLights &workspace, const thread RayScene &rays) {
    const MeshVaryings in = FromMeshletVaryings(meshlet_in);
    const Scene scene{bindless, view, theme, workspace};
    PbrContext ctx{scene, in};
    ctx.LightLut = rays.Lut;
    ctx.PatternWord = pattern_word;
    ctx.InstanceSlot = meshlet_in.InstanceSlot;
    if (EnableShadows) ctx.GeometricNormal = topology == uint(MeshPrimitiveTopology::Triangle) ? normalize(cross(dfdy(in.WorldPosition), dfdx(in.WorldPosition))) : ShadingWorldNormal(in);
    PbrSampledLight sampled;
    return StoreTransparency(values, ShadeRaster<false>(scene, view, ctx, rays, topology, meshlet_in.PointCoord, sampled), in.Position.z);
}
// The arguments of a transparent fragment.
#define TRANSPARENT_FRAGMENT_ARGS TransparencyValues values [[imageblock_data]], SCENE_ARGS, RASTER_RAY_ARGS

fragment TransparencyStore PbrTransparentFragment(MeshletVertexVaryings meshlet_in [[stage_in]], TRANSPARENT_FRAGMENT_ARGS) {
    const uint topology = NonTriangleTopology ? meshlet_in.Topology : uint(MeshPrimitiveTopology::Triangle);
    return ShadeTransparent(meshlet_in, values, topology, 0u, bindless, view, theme, workspace, RASTER_RAYS);
}

// The transparent fragments of the materials that compute inputs, each reading the words the pattern list pass computed at it.
fragment TransparencyStore PbrTransparentPatternFragment(MeshletPatternVaryings meshlet_in [[stage_in]], TRANSPARENT_FRAGMENT_ARGS) {
    const uint pattern_word = FragmentPatternWord(bindless, view, uint2(meshlet_in.Position.xy), meshlet_in.Key);
    return ShadeTransparent(meshlet_in, values, uint(MeshPrimitiveTopology::Triangle), pattern_word, bindless, view, theme, workspace, RASTER_RAYS);
}

// The arguments of a fragment that shades the surface the visibility image holds at its pixel.
#define VISIBILITY_FRAGMENT_ARGS QuadVaryings quad [[stage_in]], texture2d<uint, access::read> visibility [[texture(0)]], SCENE_ARGS, constant VisibilityShadingPushConstants &pc [[buffer(BufferIndex_PushConstants)]], RASTER_RAY_ARGS

// Shades the surface the visibility image holds at the pixel, and sets `normal` to its geometric normal.
template<bool Filtered>
inline float4 ShadeVisibility(float2 pixel, texture2d<uint, access::read> visibility, const thread Scene &scene, constant VisibilityShadingPushConstants &pc, const thread RayScene &rays, thread PbrSampledLight &sampled, thread float3 &normal) {
    constant SceneViewUBO &view = scene.View;
    DecodedSurface decoded = DecodeVisibility(pixel, visibility, scene.B, view, scene.Theme, scene.Workspace, pc, ShadedUvSets);
    if (!decoded.Valid) discard_fragment();
    PbrContext ctx{scene, decoded.V};
    ctx.LightLut = rays.Lut;
    ctx.SetSurface(decoded, PixelPatternWord(view, decoded.Topology, uint2(pixel)));
    const uint topology = NonTriangleTopology ? decoded.Topology : uint(MeshPrimitiveTopology::Triangle);
    if ((EnableShadows || Filtered) && topology != uint(MeshPrimitiveTopology::Triangle)) ctx.GeometricNormal = ShadingWorldNormal(decoded.V);
    normal = ctx.GeometricNormal;
    return ShadeRaster<Filtered>(scene, view, ctx, rays, topology, decoded.PointCoord, sampled);
}

fragment float4 PbrVisibilityFragment(VISIBILITY_FRAGMENT_ARGS) {
    PbrSampledLight sampled;
    float3 normal;
    return ShadeVisibility<false>(quad.Position.xy, visibility, Scene{bindless, view, theme, workspace}, pc, RASTER_RAYS, sampled, normal);
}

// A surface whose sized and area lights the shadow filter combines: its color without them, the mean of their shadowed light over the refinement frames, and their unshadowed light.
// The two lights' alphas hold the octahedral coordinates of the surface's geometric normal.
struct FilteredSurface {
    float4 Color [[color(0)]];
    float4 Shadowed [[color(1)]];
    float4 Unshadowed [[color(2)]];
};

fragment FilteredSurface PbrVisibilityFilteredFragment(VISIBILITY_FRAGMENT_ARGS, float4 shadowed [[color(1)]]) {
    PbrSampledLight sampled;
    float3 normal;
    const float4 color = ShadeVisibility<true>(quad.Position.xy, visibility, Scene{bindless, view, theme, workspace}, pc, RASTER_RAYS, sampled, normal);
    const float2 encoded = EncodeRayNormal(normal);
    const float weight = view.ShadowSampleWeight;
    const float3 mean = weight > 0.0f ? shadowed.rgb + (sampled.Shadowed - shadowed.rgb) * weight : shadowed.rgb;
    return {color, float4(mean, encoded.x), float4(sampled.Unshadowed, encoded.y)};
}
