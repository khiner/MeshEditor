#pragma once
// Blender's solid viewport lighting, ported from workbench_world_light.bsl.hh.
#include "Transparency.metal"
#include "gpu/RenderVarPushConstants.h"
#include "tonemapping.metal"

inline float3 brdf_approx(float3 spec_color, float roughness, float NV) {
    const float fresnel = exp2(-8.35f * NV) * (1.0f - roughness);
    return mix(spec_color, float3(1.0f), fresnel);
}

inline float4 blinn_specular(float4 shininess, float4 spec_angle, float4 NL) {
    const float4 normalization_factor = shininess * 0.125f + 1.0f; // (shininess + 8) / (8 * pi)
    return pow(spec_angle, shininess) * NL * normalization_factor;
}

inline float4 wrapped_lighting(float4 NL, float4 w) {
    const float4 w_1 = w + 1.0f;
    return clamp((NL + w) / (w_1 * w_1), 0.0f, 1.0f);
}

inline float3 get_world_lighting(const thread Scene &scene, float3 base_color, float roughness, float metallic, float3 N, float3 I) {
    constant WorkspaceLights &lights = scene.Workspace;
    float3 specular_color, diffuse_color;
    if (lights.UseSpecular != 0u) {
        diffuse_color = mix(base_color, float3(0.0f), metallic);
        specular_color = mix(float3(0.05f), base_color, metallic);
    } else {
        diffuse_color = base_color;
        specular_color = float3(0.0f);
    }

    float3 specular_light = float3(lights.AmbientColor);
    float3 diffuse_light = float3(lights.AmbientColor);
    const float4 wrap = float4(
        lights.Lights[0].Wrap, lights.Lights[1].Wrap, lights.Lights[2].Wrap, lights.Lights[3].Wrap
    );

    if (lights.UseSpecular != 0u) {
        const float3 R = -reflect(I, N);
        float4 spec_angle, spec_NL, wrapped_NL;
        for (int i = 0; i < 4; i++) {
            const float3 L = float3(lights.Lights[i].Direction);
            const float3 half_dir = normalize(L + I);
            wrapped_NL[i] = dot(L, R);
            spec_angle[i] = clamp(dot(half_dir, N), 0.0f, 1.0f);
            spec_NL[i] = clamp(dot(L, N), 0.0f, 1.0f);
        }

        float4 gloss = float4(1.0f - roughness);
        gloss *= 1.0f - wrap;
        const float4 shininess = exp2(10.0f * gloss + 1.0f);
        float4 spec_light = blinn_specular(shininess, spec_angle, spec_NL);

        const float4 spec_env = wrapped_lighting(wrapped_NL, mix(wrap, float4(1.0f), roughness));
        spec_light = mix(spec_light, spec_env, wrap * wrap);

        for (int i = 0; i < 4; i++) {
            specular_light += spec_light[i] * float3(lights.Lights[i].SpecularColor);
        }

        specular_color = brdf_approx(specular_color, roughness, clamp(dot(N, I), 0.0f, 1.0f));
    }
    specular_light *= specular_color;

    float4 diff_NL;
    for (int i = 0; i < 4; i++) diff_NL[i] = dot(float3(lights.Lights[i].Direction), N);

    const float4 diff_light = wrapped_lighting(diff_NL, wrap);
    for (int i = 0; i < 4; i++) diffuse_light += diff_light[i] * float3(lights.Lights[i].DiffuseColor);

    const float spec_energy = dot(specular_color, float3(0.33333f));
    diffuse_light *= diffuse_color * (1.0f - spec_energy);

    return diffuse_light + specular_light;
}

struct WorkspaceSample {
    float4 Color;
    float Depth;
};

inline WorkspaceSample ShadeWorkspace(const thread Scene &scene, uint id, float4 position, VisibilityShadingPushConstants pc) {
    const auto resolved = ResolveVisibilityId(id, scene.B, scene.View, scene.Theme, scene.Workspace, pc);
    const auto decoded = DecodeVisibilityResolved(scene, resolved, position.xy, false);
    if (!decoded.Valid) discard_fragment();
    const thread auto &in = decoded.V;
    const auto normal = ShadingWorldNormal(in);
    const bool point = resolved.Draw.PointData.Slot != InvalidSlot;
    const bool triangle = !point && decoded.Topology == uint(MeshPrimitiveTopology::Triangle);
    // Smooth normals can turn away inside a visible triangle near its silhouette.
    // Orient the triangle normal to the shading normal to account for mirrored winding.
    const float3 face = decoded.GeometricNormal;
    const float3 facing = triangle ? faceforward(face, -normal, face) : normal;
    constant auto &view = scene.View;
    const float3 view_dir = TowardViewer(view, in.WorldPosition);
    const float3x3 view_rotation = view.ViewRotation.Unpack();
    const float3 N = faceforward(normalize(view_rotation * normal), -view_dir, facing);
    const float3 I = normalize(view_rotation * view_dir);
    const float4 base = point ? float4(0.8f, 0.8f, 0.8f, 1.f) : in.Color;

    // pack_data() applies the Disney square-root roughness remap to Blender's 0.4 default.
    float3 color = get_world_lighting(scene, base.rgb, sqrt(0.4f), 0.0f, N, I);
    const uint overlay_flags = in.FaceOverlayFlags & 3u;
    if (overlay_flags != 0u) {
        constant ViewportThemeColors &colors = scene.Theme.Colors;
        const bool is_edit_face = view.InteractionMode == InteractionMode::Edit && view.EditElement == Element::Face;
        const float4 selected = is_edit_face ? float4(colors.FaceSelected) : float4(colors.FaceSelectedIncidental);
        const float3 overlay = (overlay_flags & 2u) != 0u ?
            mix(sRGBToLinear(selected.rgb), sRGBToLinear(float4(colors.ElementActive).rgb), 0.5f) :
            sRGBToLinear(selected.rgb);
        color = mix(color, overlay, selected.a);
    }
    return {float4(color, base.a), triangle ? position.z : in.Position.z};
}

fragment float4 WorkspaceVisibilityFragment(
    QuadVaryings quad [[stage_in]],
    texture2d<uint, access::read> visibility [[texture(0)]],
    SCENE_ARGS,
    constant VisibilityShadingPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const uint id = visibility.read(uint2(quad.Position.xy)).r;
    if (id == VisibilityBackground) discard_fragment();
    const Scene scene{bindless, view, theme, workspace};
    return ShadeWorkspace(scene, id, quad.Position, pc).Color;
}

fragment TransparencyStore WorkspaceTransparentFragment(
    float4 position [[position]],
    uint id [[primitive_id]],
    TransparencyValues values [[imageblock_data]],
    SCENE_ARGS,
    constant VisibilityShadingPushConstants &pc [[buffer(BufferIndex_PushConstants)]]
) {
    const Scene scene{bindless, view, theme, workspace};
    auto sample = ShadeWorkspace(scene, id, position, pc);
    sample.Color.a *= view.XRayAlpha;
    return StoreTransparency(values, sample.Color, sample.Depth);
}

#include "RenderVars.h"
