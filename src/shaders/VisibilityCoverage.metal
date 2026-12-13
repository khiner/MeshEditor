#pragma once
#include "TiledAlpha.h"
#include "VisibilityDecode.metal"

inline float4 VisibilitySampleTexture(
    const thread Scene &scene, const thread ResolvedVisibility &resolved,
    const thread VisibilityCoverageValues &coverage, TextureInfo texture
) {
    const VisibilityTextureCoordinates coordinates = DecodeVisibilityTextureCoordinates(scene, resolved, coverage, texture.TexCoord);
    const float2 scale = float2(texture.UvScale);
    return scene.SampleImageGrad(
        texture, ApplyUvTransform(coordinates.Value, float2(texture.UvOffset), scale, texture.UvRotation),
        TransformUvGradient(coordinates.Dx, scale, texture.UvRotation), TransformUvGradient(coordinates.Dy, scale, texture.UvRotation)
    );
}

// The instance slot of a covered pixel, which discards an uncovered one.
// With `blend_coverage`, a blended surface covers only where its alpha is positive.
inline uint CoveredMeshletSlot(
    const thread Scene &scene, VisibilityShadingPushConstants pc, uint primitive_id,
    float2 pixel, bool front_facing, bool transmission, bool opaque_layer = false, bool motion_layer = false, bool blend_coverage = false
) {
    device const BindlessSet &bindless = scene.B;
    constant SceneViewUBO &view = scene.View;
    ResolvedVisibility resolved = ResolveVisibilityPrimitive(primitive_id, bindless, view, pc);
    const uint topology = MeshletPrimitiveTopology(resolved.Meshlet);
    const uint material_index = MeshletPrimitiveMaterialIndex(scene, resolved.Primitive, resolved.Draw.InstanceMaterialOffset);
    device const PBRMaterial &material = scene.Materials(view.MaterialSlot)[material_index];
    if (opaque_layer && ((material.AlphaMode != MaterialAlphaMode::Opaque && !(motion_layer && material.AlphaMode == MaterialAlphaMode::Mask)) || (!material.Unlit && material.Transmission.Factor > 0.0f))) discard_fragment();
    const bool cull_backfaces = CullBackfaces(view, VisibilityDoubleSided(view, material));
    if (topology == uint(MeshPrimitiveTopology::Triangle)) {
        const float3 scale = float3(MeshletWorld(scene, resolved.Draw).S);
        const bool authored_front_facing = scale.x * scale.y * scale.z < 0.0f ? !front_facing : front_facing;
        if (cull_backfaces && !authored_front_facing) discard_fragment();
    }
    const bool alpha_mask = material.AlphaMode == MaterialAlphaMode::Mask || (blend_coverage && material.AlphaMode == MaterialAlphaMode::Blend);
    const bool transmission_mask = transmission && material.Unlit == 0u &&
        material.Transmission.Factor > 0.0f;
    const bool point_coverage = topology == uint(MeshPrimitiveTopology::Point);
    if (!alpha_mask && !transmission_mask && !point_coverage) return resolved.Draw.FirstInstance;
    // A blended triangle without an opacity texture or corner colors has its material's alpha everywhere.
    if (material.AlphaMode == MaterialAlphaMode::Blend && alpha_mask && !transmission_mask && topology == uint(MeshPrimitiveTopology::Triangle) &&
        material.OpacityTexture.Texture.Slot == InvalidSlot && resolved.Draw.CornerColor.Slot == InvalidSlot) {
        if (material.BaseColorFactor.a <= 0.0f) discard_fragment();
        return resolved.Draw.FirstInstance;
    }

    if (!MeshletCoarse(resolved.Meshlet)) {
        const uint logical_element = topology == uint(MeshPrimitiveTopology::Triangle) ?
            resolved.LocalTriangle :
            resolved.LocalTriangle / 2u;
        resolved.Triangle = resolved.Payloads.TriangleIds[resolved.Meshlet.TriangleOffset + logical_element];
    }
    const VisibilityCoverageValues coverage = DecodeVisibilityCoverage(scene, resolved, pixel, view);
    if (topology != uint(MeshPrimitiveTopology::Triangle) && cull_backfaces &&
        !IsFrontFacing(scene, coverage.WorldNormal, coverage.WorldPosition)) discard_fragment();
    if (topology == uint(MeshPrimitiveTopology::Point) &&
        length(coverage.PointCoord - float2(0.5f)) > 0.5f) discard_fragment();
    if (alpha_mask) {
        // A masked material whose pattern computes its alpha as a read of UDIM tiles covers by that read.
        const uint tiled = material.AlphaMode == MaterialAlphaMode::Mask ? TiledAlphaWord(scene, material_index) : 0u;
        float alpha = material.BaseColorFactor.a * coverage.VertexColor.a;
        if (tiled) {
            const TiledAlphaRead read = TiledAlphaOf(scene, material_index, tiled);
            const VisibilityTextureCoordinates coordinates = DecodeVisibilityTextureCoordinates(scene, resolved, coverage, TiledAlphaSet(read));
            alpha = coverage.VertexColor.a * TiledAlpha(read, coordinates.Value, [&](TextureInfo texture, float2 uv) { return scene.SampleImageGrad(texture, uv, coordinates.Dx, coordinates.Dy); });
        } else if (material.OpacityTexture.Texture.Slot != InvalidSlot) {
            alpha *= VisibilitySampleTexture(scene, resolved, coverage, material.OpacityTexture.Texture)[uint(material.OpacityTexture.Channel)];
        }
        if (material.AlphaMode == MaterialAlphaMode::Mask ? alpha < material.AlphaCutoff : alpha <= 0.0f) discard_fragment();
    }
    if (transmission_mask) {
        float transmission = material.Transmission.Factor;
        if (material.Transmission.Texture.Texture.Slot != InvalidSlot) {
            transmission *= VisibilitySampleTexture(scene, resolved, coverage, material.Transmission.Texture.Texture)[uint(material.Transmission.Texture.Channel)];
        }
        if (transmission > 0.0f) discard_fragment();
    }
    return resolved.Draw.FirstInstance;
}
