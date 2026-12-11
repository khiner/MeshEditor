// Fast math that keeps Inf and NaN semantics.
#pragma METAL fp math_mode(relaxed)
#include "PbrLighting.h"
#include "gpu/FragmentList.h"

// The light of a raster surface's sized and area lights with and without their shadows, scaled as its color scales its light.
struct PbrSampledLight {
    float3 Shadowed, Unshadowed;
};

// Scene lights with their shadows, and image-based lighting of a rasterized surface, in a fragment or at a listed fragment.
// A filtered surface under filtered shadows leaves its sized and area lights out of its color, and sets `sampled` to their light.
template<bool Filtered, bool Fragment>
inline float4 ShadeRaster(const thread Scene &scene, constant SceneViewUBO &view, const thread PbrContext &ctx, const thread RayScene &rays, uint topology, float2 point_coord, thread PbrSampledLight &sampled) {
    sampled = {};
    float4 base_color, unlit;
    if (ShadeUnlit<Fragment, true>(scene, view, ctx, topology, point_coord, base_color, unlit)) return unlit;
    // A listed fragment without coverage adds nothing to its pixel's layers, so it shades no light.
    if constexpr (!Fragment)
        if (base_color.a <= 0.0f && scene.Materials(view.MaterialSlot)[ctx.In.MaterialIndex].AlphaMode != MaterialAlphaMode::Mask) return float4(0.0f);
    const PbrClosure cl = EvaluatePbrMaterial<Fragment>(scene, view, ctx, base_color, ctx.LightLut);
    const PbrAreaTerms area = AreaTerms(view, cl, ctx.LightLut);
    const bool filter = Filtered && FilterShadows;
    // A frame binds an acceleration structure only for a scene with an instance to hit.
    // A helper thread's light feeds no derivative, so it traces no shadow ray.
    bool helper = false;
    if constexpr (Fragment) helper = simd_is_helper_thread();
    const bool shadows = EnableShadows && view.RayInstanceCount != 0u && !helper;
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
    const float4 color = PbrSurfaceColor<Fragment, true>(scene, view, ctx, cl, direct + image.Diffuse + image.Glossy, image.Occlusion);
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

// The arguments of a fragment that shades the surface the visibility image holds at its pixel.
#define VISIBILITY_FRAGMENT_ARGS QuadVaryings quad [[stage_in]], texture2d<uint, access::read> visibility [[texture(0)]], SCENE_ARGS, constant VisibilityShadingPushConstants &pc [[buffer(BufferIndex_PushConstants)]], RASTER_RAY_ARGS

// Shades a decoded surface whose pattern's words start at `pattern_word`, and sets `normal` to its geometric normal.
template<bool Filtered, bool Fragment>
inline float4 ShadeDecoded(const thread Scene &scene, const thread DecodedSurface &decoded, uint pattern_word, const thread RayScene &rays, thread PbrSampledLight &sampled, thread float3 &normal) {
    PbrContext ctx{scene, decoded.V};
    ctx.LightLut = rays.Lut;
    ctx.SetSurface(decoded, pattern_word);
    const uint topology = NonTriangleTopology ? decoded.Topology : uint(MeshPrimitiveTopology::Triangle);
    if ((EnableShadows || Filtered) && topology != uint(MeshPrimitiveTopology::Triangle)) ctx.GeometricNormal = ShadingWorldNormal(decoded.V);
    normal = ctx.GeometricNormal;
    return ShadeRaster<Filtered, Fragment>(scene, scene.View, ctx, rays, topology, decoded.PointCoord, sampled);
}

// Shades the surface the visibility image holds at the pixel, and sets `normal` to its geometric normal.
template<bool Filtered>
inline float4 ShadeVisibility(float2 pixel, texture2d<uint, access::read> visibility, const thread Scene &scene, constant VisibilityShadingPushConstants &pc, const thread RayScene &rays, thread PbrSampledLight &sampled, thread float3 &normal) {
    constant SceneViewUBO &view = scene.View;
    const DecodedSurface decoded = DecodeVisibility(pixel, visibility, scene.B, view, scene.Theme, scene.Workspace, pc, ShadedUvSets);
    if (!decoded.Valid) discard_fragment();
    return ShadeDecoded<Filtered, true>(scene, decoded, PixelPatternWord(view, decoded.Topology, uint2(pixel)), rays, sampled, normal);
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

// Shades each fragment the lists hold at its triangle's surface under its pixel, and replaces its entry's pixel with its color premultiplied by its alpha.
// A fragment without coverage stores a negative alpha.
kernel void PbrTransparentShade(uint entry [[thread_position_in_grid]], SCENE_ARGS, constant VisibilityShadingPushConstants &pc [[buffer(BufferIndex_PushConstants)]], RASTER_RAY_ARGS) {
    device uint *words = BindlessBufferMutable(uint, bindless, view.FragmentListSlot);
    if (entry >= min(words[0], view.FragmentCapacity)) return;
    device uint *listed = words + FragmentEntryWord(view, entry);
    const float2 pixel = float2(FragmentPixel(view, listed[2])) + 0.5f;
    const DecodedSurface decoded = DecodeVisibilityId(listed[0], pixel, bindless, view, theme, workspace, pc, true, ShadedUvSets);
    float4 color(0.0f);
    if (decoded.Valid) {
        PbrSampledLight sampled;
        float3 normal;
        const uint pattern_word = EnablePatterns && decoded.Topology == uint(MeshPrimitiveTopology::Triangle) ? PatternFragmentWord(view, entry) : 0u;
        color = ShadeDecoded<false, false>(Scene{bindless, view, theme, workspace}, decoded, pattern_word, RASTER_RAYS, sampled, normal);
    }
    const uint2 stored = as_type<uint2>(color.a > 0.0f ? half4(float4(color.rgb * color.a, color.a)) : half4(-1.0h));
    listed[2] = stored.x;
    listed[3] = stored.y;
}
