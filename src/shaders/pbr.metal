#pragma METAL fp math_mode(relaxed)
#include "PbrLighting.h"
#include "gpu/FragmentList.h"

// The light of a raster surface's sized and area lights with and without their shadows, scaled as its color scales its light.
struct PbrSampledLight {
    float3 Shadowed, Unshadowed;
};
// The light behind a glass surface, the part of it in the surface's color, and how the surface refracts.
struct PbrRefraction {
    float3 Weight = float3(0), Background, Normal;
    float Slope, Ior, Thickness;
};

template<bool Filtered, bool Fragment, typename Add>
inline void DirectLights(const thread Scene &scene, constant SceneViewUBO &view, const thread PbrContext &ctx, const thread RayScene &rays, const thread PbrClosure &cl, Add add) {
    const PbrAreaTerms area = AreaTerms(view, cl, ctx.LightLut);
    const bool filter = Filtered && FilterShadows;
    // A frame binds an acceleration structure only for a scene with an instance to hit.
    // Skip helper shadow rays because derivatives exclude their lighting.
    bool helper = false;
    if constexpr (Fragment) helper = simd_is_helper_thread();
    const bool shadows = EnableShadows && view.RayInstanceCount != 0u && !helper;
    // Stop tracing sized and area lights after the final refinement sample.
    const bool sample = !filter || view.SampleWeight > 0.0f;
    float2 shadow_noise{};
    if (shadows && !MultipleShadowSamples && !EnableTransmission && !EnableAlphaBlend && EnableAreaLights && SceneLightCount(view)) shadow_noise = ctx.LightLut.read(NoisePixel(view, uint2(ctx.In.Position.xy)), 0u).xy;
    uint rng = 0u;
    ForEachLight(scene, view, ctx, cl, ctx.LightLut, rays.Programs, [&](LightRecord record, thread PbrLight &light) __attribute__((always_inline)) {
        float3 visibility(1);
        bool sampled_light = record.Source.Sampled != 0;
        if (shadows && !LightVisibility(scene, ctx, rays, cl, record, light, rng, true, shadow_noise, sample, visibility, sampled_light)) return;
        visibility *= VolumeVisibility(scene, record, light, ctx.In.WorldPosition);
        const PbrLightColor l = ReflectLight(cl, light, area, ctx.LightLut, true, record.Source.Diffuse, record.Source.Specular);
        add(l, visibility, sampled_light); }, sample);
}

// Scene lights with their shadows, and image-based lighting of a rasterized surface, in a fragment or at a listed fragment.
// Write sized and area light separately to sampled for shadow filtering.
template<bool Filtered, bool Fragment>
inline float4 ShadeRaster(const thread Scene &scene, constant SceneViewUBO &view, const thread PbrContext &ctx, const thread RayScene &rays, uint topology, float2 point_coord, thread PbrSampledLight &sampled, thread PbrRefraction &refraction) {
    sampled = {};
    float4 base_color, unlit;
    if (ShadeUnlit<Fragment, true>(scene, view, ctx, topology, point_coord, base_color, unlit)) return unlit;
    // Skip lighting for fragments with zero coverage.
    if constexpr (!Fragment)
        if (base_color.a <= 0.0f && !TransparentSurface(scene.Materials(view.MaterialSlot)[ctx.In.MaterialIndex])) return float4(0.0f);
    const PbrClosure cl = EvaluatePbrMaterial<Fragment>(scene, view, ctx, base_color, ctx.LightLut);
    const bool filter = Filtered && FilterShadows;
    float3 direct(0), shadowed(0), unshadowed(0);
    DirectLights<Filtered, Fragment>(scene, view, ctx, rays, cl, [&](PbrLightColor l, float3 visibility, bool sampled_light) __attribute__((always_inline)) {
        const float3 reflected = l.Diffuse + l.Glossy;
        if (filter && sampled_light) {
            unshadowed += reflected;
            shadowed += reflected * visibility;
        } else direct += reflected * visibility;
    });
    const PbrImageLight image = ImageLight(scene, view, ctx, cl);
    if constexpr (!Fragment) {
        if (EnableVolumes && EnableTransmission) refraction = {image.Refracted * PbrSurfaceScale(scene, view, ctx), image.Background, cl.N, GgxAlpha(applyIorToRoughness(cl.Roughness, cl.Ior)), cl.Ior, cl.Thickness};
    }
    const float4 color = PbrSurfaceColor(scene, view, ctx, cl, direct + image.Diffuse + image.Glossy, image.Occlusion);
    if (filter) {
        const float scale = PbrSurfaceScale(scene, view, ctx);
        sampled = {shadowed * scale, unshadowed * scale};
    }
    return color;
}

// Bind raster shadow-ray arguments for frames with shadow-casting scene lights.
#define RASTER_RAY_ARGS instance_acceleration_structure acceleration [[buffer(5), function_constant(EnableShadows)]], device const RayTracingInstance *instances [[buffer(6), function_constant(EnableShadows)]], BOUNDARY_PROGRAMS, RayIntersections intersections [[buffer(BufferIndex_Intersections), function_constant(EnableShadows)]], texture2d_array<float> light_lut [[texture(15)]]
#define RASTER_RAYS \
    RayScene { acceleration, instances, intersections, programs, nullptr, light_lut }

#define VISIBILITY_FRAGMENT_ARGS QuadVaryings quad [[stage_in]], texture2d<uint, access::read> visibility [[texture(0)]], SCENE_ARGS, constant VisibilityShadingPushConstants &pc [[buffer(BufferIndex_PushConstants)]], RASTER_RAY_ARGS

// Shade the surface at pattern_word and return its geometric normal through normal.
template<bool Filtered, bool Fragment>
inline float4 ShadeDecoded(const thread Scene &scene, const thread DecodedSurface &decoded, uint pattern_word, const thread RayScene &rays, thread PbrSampledLight &sampled, thread PbrRefraction &refraction, thread float3 &normal) {
    PbrContext ctx{scene, decoded.V};
    ctx.LightLut = rays.Lut;
    ctx.SetSurface(decoded, pattern_word);
    const uint topology = NonTriangleTopology ? decoded.Topology : uint(MeshPrimitiveTopology::Triangle);
    if ((EnableShadows || Filtered) && topology != uint(MeshPrimitiveTopology::Triangle)) ctx.GeometricNormal = ShadingWorldNormal(decoded.V);
    normal = ctx.GeometricNormal;
    return ShadeRaster<Filtered, Fragment>(scene, scene.View, ctx, rays, topology, decoded.PointCoord, sampled, refraction);
}

// Set normal to the geometric normal.
template<bool Filtered>
inline float4 ShadeVisibility(float2 pixel, texture2d<uint, access::read> visibility, const thread Scene &scene, constant VisibilityShadingPushConstants &pc, const thread RayScene &rays, thread PbrSampledLight &sampled, thread float3 &normal) {
    constant SceneViewUBO &view = scene.View;
    const DecodedSurface decoded = DecodeVisibility(pixel, visibility, scene.B, view, scene.Theme, scene.Workspace, pc, ReadsTextures);
    if (!decoded.Valid) discard_fragment();
    if (EnableMatte && (scene.InstanceStates(view.InstanceStateSlot)[decoded.InstanceSlot] & InstanceMatte) != 0u) {
        sampled = {};
        normal = float3(0, 0, 1);
        return float4(0);
    }
    PbrRefraction refraction;
    return ShadeDecoded<Filtered, true>(scene, decoded, PixelPatternWord(view, decoded.Topology, uint2(pixel)), rays, sampled, refraction, normal);
}

fragment float4 PbrVisibilityFragment(VISIBILITY_FRAGMENT_ARGS) {
    PbrSampledLight sampled;
    float3 normal;
    return ShadeVisibility<false>(quad.Position.xy, visibility, Scene{bindless, view, theme, workspace}, pc, RASTER_RAYS, sampled, normal);
}

// Separate surface color from sized and area light and store mean shadowed and current unshadowed contributions.
// Pack octahedral geometric normals into the two light alpha channels.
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
    const float weight = view.SampleWeight;
    // Round the mean as its target does, so that frames after the last sample repeat its image.
    const float3 mean = float3(half3(weight > 0.0f ? shadowed.rgb + (sampled.Shadowed - shadowed.rgb) * weight : shadowed.rgb));
    if (view.SampleLighting) return {color + float4(mean, 0), float4(mean, 0), float4(0)};
    return {color, float4(mean, encoded.x), float4(sampled.Unshadowed, encoded.y)};
}

// Replace listed fragment pixel indices with premultiplied colors at the triangle surface under the pixel.
// A fragment without coverage stores a negative alpha.
kernel void PbrTransparentShade(uint entry [[thread_position_in_grid]], SCENE_ARGS, constant VisibilityShadingPushConstants &pc [[buffer(BufferIndex_PushConstants)]], RASTER_RAY_ARGS) {
    device uint *words = BindlessBufferMutable(uint, bindless, view.FragmentListSlot);
    if (entry >= min(words[0], view.FragmentCapacity)) return;
    device uint *listed = words + FragmentEntryWord(view, entry);
    const uint at = listed[2];
    const float2 pixel = float2(FragmentPixel(view, at)) + 0.5f;
    const Scene scene{bindless, view, theme, workspace};
    PbrRefraction refraction;
    const DecodedSurface decoded = DecodeVisibilityId(listed[0], pixel, bindless, view, theme, workspace, pc, ReadsTextures);
    float4 color(0.0f);
    if (decoded.Valid && !CameraClipped(scene, decoded.V.WorldPosition)) {
        PbrSampledLight sampled;
        float3 normal;
        const uint pattern_word = EnablePatterns && decoded.Topology == uint(MeshPrimitiveTopology::Triangle) ? PatternFragmentWord(view, entry) : 0u;
        color = ShadeDecoded<false, false>(scene, decoded, pattern_word, RASTER_RAYS, sampled, refraction, normal);
        device const PBRMaterial &material = BindlessBuffer(PBRMaterial, bindless, view.MaterialSlot)[decoded.V.MaterialIndex];
        const float foreground = ForegroundWeight(material, color.a);
        color.rgb *= foreground;
        refraction.Weight *= foreground;
        if (EnableMatte && (scene.InstanceStates(view.InstanceStateSlot)[decoded.InstanceSlot] & InstanceMatte) && color.a > 0.f) {
            // A negative value below -1 distinguishes a holdout from a discarded fragment.
            color = float4(0, 0, 0, -2.f - saturate(color.a));
            refraction.Weight = float3(0);
        }
        // Volumes are drawn between the surfaces of a pixel in the order of their distances.
        if (EnableVolumes && view.Volumes.Count) {
            const auto ray = VolumeViewRay(scene, uint2(pixel), 0.f);
            listed[0] = as_type<uint>(dot(decoded.V.WorldPosition - ray.Origin, ray.Direction));
        }
    }
    if (EnableVolumes && EnableTransmission && view.Volumes.Refractions != InvalidSlot) {
        device VolumeRefraction &out = BindlessBufferMutable(VolumeRefraction, bindless, view.Volumes.Refractions)[entry];
        out.WeightSlope = as_type<uint2>(half4(float4(refraction.Weight, refraction.Slope)));
        if (any(refraction.Weight != 0.f)) {
            out.Pixel = at;
            out.Instance = decoded.InstanceSlot;
            out.Normal = pack_float_to_snorm2x16(EncodeRayNormal(refraction.Normal));
            out.Thickness = refraction.Thickness;
            out.BackgroundIor = as_type<uint2>(half4(float4(refraction.Background, refraction.Ior)));
        }
    }
    const uint2 stored = as_type<uint2>(any(color != 0.f) ? half4(color) : half4(-1.0h));
    listed[2] = stored.x;
    listed[3] = stored.y;
}

#define MATERIAL_OUTPUT
#include "RenderVars.h"
