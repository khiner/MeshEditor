#pragma once
#include "TiledAlpha.h"
#include "VisibilityDecode.metal"
#include "gpu/FragmentList.h"
#include "gpu/MaterialPattern.h"

inline float4 VisibilitySampleTexture(
    const thread Scene &scene, const thread ResolvedVisibility &resolved,
    const thread VisibilityCoverageValues &coverage, TextureInfo texture
) {
    const ImageCoordinates coordinates = DecodeVisibilityTextureCoordinates(scene, resolved, coverage, FirstUvColumn + texture.TexCoord);
    const float2 scale = float2(texture.UvScale);
    return scene.SampleImageGrad(
        texture, ApplyUvTransform(coordinates.Value, float2(texture.UvOffset), scale, texture.UvRotation),
        TransformUvGradient(coordinates.Dx, scale, texture.UvRotation), TransformUvGradient(coordinates.Dy, scale, texture.UvRotation)
    );
}

// Return the instance slot for covered pixels and discard uncovered pixels.
// With `blend_coverage`, require positive alpha on blended surfaces.
inline uint CoveredMeshletSlot(
    const thread Scene &scene, VisibilityShadingPushConstants pc, uint primitive_id,
    thread float4 &position, bool front_facing, bool transmission, bool opaque_layer = false, bool motion_layer = false, bool blend_coverage = false, bool surface_data = false
) {
    const float2 pixel = position.xy;
    device const BindlessSet &bindless = scene.B;
    constant SceneViewUBO &view = scene.View;
    const auto resolved = ResolveVisibilityId(primitive_id, bindless, view, scene.Theme, scene.Workspace, pc);
    const uint topology = MeshletPrimitiveTopology(resolved.Meshlet);
    const uint material_index = MeshletPrimitiveMaterialIndex(scene, resolved.Primitive, resolved.Draw.InstanceMaterialOffset);
    device const PBRMaterial &material = scene.Materials(view.MaterialSlot)[material_index];
    if (opaque_layer && ((material.AlphaMode != MaterialAlphaMode::Opaque && !(motion_layer && material.AlphaMode == MaterialAlphaMode::Mask)) || (Transmissive(material)))) discard_fragment();
    const bool cull_backfaces = CullBackfaces(view, VisibilityDoubleSided(view, material));
    if (topology == uint(MeshPrimitiveTopology::Triangle)) {
        const float3 scale = AxisScale(MeshletWorld(scene, resolved.Draw));
        const bool authored_front_facing = scale.x * scale.y * scale.z < 0.0f ? !front_facing : front_facing;
        if (cull_backfaces && !authored_front_facing) discard_fragment();
    }
    const bool alpha_mask = (material.AlphaMode == MaterialAlphaMode::Mask && !DeferredMask(material)) ||
        (blend_coverage && material.AlphaMode == MaterialAlphaMode::Blend && !(material.GraphInputs & GraphOpacity) && !TransparentSurface(material));
    const bool graph_mask = surface_data && (material.GraphInputs & (GraphOpacity | GraphDirectMask)) == GraphOpacity &&
        view.PatternWordSlot != InvalidSlot && view.FragmentCapacity && material.AlphaMode != MaterialAlphaMode::Opaque;
    const bool transmission_mask = transmission && Transmissive(material);
    const bool point_coverage = topology == uint(MeshPrimitiveTopology::Point);
    if (!view.ClipPlaneCount && !alpha_mask && !graph_mask && !transmission_mask && !point_coverage) return resolved.Draw.FirstInstance;
    // A blended triangle without an opacity texture or attribute has its material's alpha everywhere.
    if (!view.ClipPlaneCount && material.AlphaMode == MaterialAlphaMode::Blend && alpha_mask && !transmission_mask && topology == uint(MeshPrimitiveTopology::Triangle) &&
        material.OpacityTexture.Texture.Slot == InvalidSlot && (!material.MeshOpacity || !Held(scene.ColorAttribute(resolved.Draw, OpacityColumn)))) {
        if (surface_data ? material.BaseColorFactor.a < .5f : material.BaseColorFactor.a <= 0.0f) discard_fragment();
        return resolved.Draw.FirstInstance;
    }

    const VisibilityCoverageValues coverage = DecodeVisibilityCoverage(scene, resolved, pixel, view);
    if (CameraClipped(scene, coverage.WorldPosition)) discard_fragment();
    if (resolved.Draw.PointData.Slot != InvalidSlot) {
        if (coverage.Depth < 0.f) discard_fragment();
        position.z = coverage.Depth;
    } else if (topology != uint(MeshPrimitiveTopology::Triangle) && cull_backfaces && !IsFrontFacing(scene, coverage.WorldNormal, coverage.WorldPosition)) discard_fragment();
    if (topology == uint(MeshPrimitiveTopology::Point) &&
        length(coverage.PointCoord - float2(0.5f)) > 0.5f) discard_fragment();
    if (graph_mask) {
        // Pattern evaluation uses the same per-pixel fragment list as transparent shading.
        const auto inputs = BindlessBuffer(MaterialPattern, bindless, view.PatternSlot)[material_index].Inputs;
        if (inputs & PbrInputBit(PbrInput::Alpha)) {
            device const uint *words = BindlessBuffer(uint, bindless, view.FragmentListSlot);
            device const uint *pattern = BindlessBuffer(uint, bindless, view.PatternWordSlot);
            for (uint entry = words[FragmentHead(view, uint2(pixel))]; entry != FragmentListEnd; entry = words[FragmentEntryWord(view, entry) + 1u]) {
                if (words[FragmentEntryWord(view, entry)] != primitive_id) continue;
                uint at = PatternFragmentWord(view, entry);
                if (view.PatternBase) at = pattern[at];
                if (!at) discard_fragment();
                float alpha = as_type<float>(pattern[at + PbrInputWord(inputs, PbrInput::Alpha)]);
                alpha *= MeshFactor(material, coverage.VertexColor).a;
                if (alpha < (DeferredMask(material) ? material.AlphaCutoff : .5f)) discard_fragment();
                break;
            }
        }
    }
    if (alpha_mask) {
        // Use the sampled UDIM alpha for masked coverage.
        const uint tiled = material.AlphaMode == MaterialAlphaMode::Mask ? TiledAlphaWord(scene, material_index) : 0u;
        const float mesh_alpha = MeshFactor(material, coverage.VertexColor).a;
        float alpha = material.BaseColorFactor.a * mesh_alpha;
        if (tiled) {
            const TiledAlphaRead read = TiledAlphaOf(scene, material_index, tiled);
            const ImageCoordinates coordinates = DecodeVisibilityTextureCoordinates(scene, resolved, coverage, read.Column);
            alpha = mesh_alpha * TiledAlpha(read, coordinates.Value, [&](texture2d<float> image, float2 uv, uint slot) { return image.sample(scene.B.Samplers[slot], uv, gradient2d(coordinates.Dx, coordinates.Dy)); });
        } else if (material.OpacityTexture.Texture.Slot != InvalidSlot) {
            alpha *= VisibilitySampleTexture(scene, resolved, coverage, material.OpacityTexture.Texture)[uint(material.OpacityTexture.Channel)];
        }
        if (material.AlphaMode == MaterialAlphaMode::Mask ? alpha < material.AlphaCutoff : surface_data ? alpha < .5f :
                                                                                                          alpha <= 0.0f) discard_fragment();
    }
    if (transmission_mask) {
        float transmission = (material.GraphInputs & GraphTransmission) ? 1.f : material.Transmission.Factor;
        if (material.Transmission.Texture.Texture.Slot != InvalidSlot) {
            transmission *= VisibilitySampleTexture(scene, resolved, coverage, material.Transmission.Texture.Texture)[uint(material.Transmission.Texture.Channel)];
        }
        if (transmission > 0.0f) discard_fragment();
    }
    return resolved.Draw.FirstInstance;
}
