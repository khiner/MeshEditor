#pragma once
#include "VisibilityDecode.metal"
#include "gpu/PbrFeature.h"

// Unspecialized pipelines read textures at any texture coordinates.
constant bool ReadsTextures = !is_function_constant_defined(TexturesConstant) || TexturesConstant;
constant bool ReadsUvSets = !is_function_constant_defined(UvSetsConstant) || UvSetsConstant;

inline ImageCoordinates CoordinatesOf(const thread Scene &scene, const thread SurfaceUvs &uvs, uint uv) {
    if (!ReadsUvSets || uv == scene.View.TextureUv) return uvs.Texture;
    return DecodeImageCoordinates(scene, scene.InstanceDraw(uvs.Instance), FirstUvColumn + uv, uvs.Corners, uvs.Weights);
}
