#pragma once
#include "Bindless.metal"
#ifndef OP_IMAGE
#define OP_IMAGE
#include "OpImage.metal"
#endif
#include "gpu/MaterialPattern.h"

// Return zero for materials without direct computed alpha.
inline uint TiledAlphaWord(const thread Scene &scene, uint material) {
    const uint word = scene.View.PatternSlot != InvalidSlot ? BindlessBuffer(MaterialPattern, scene.B, scene.View.PatternSlot)[material].Alpha : 0u;
    return word & ProceduralAlpha ? 0u : word;
}
// A material's computed alpha read of UDIM tiles, with its tiles and the values of the material's pattern.
struct TiledAlphaRead {
    PatternAlpha Read;
    uint Column; // The mesh row's column with the coordinates
    device const OpImageTexture *Images;
    device const uint *Values;
};
inline TiledAlphaRead TiledAlphaOf(const thread Scene &scene, uint material, uint word) {
    device const uint *records = BindlessBuffer(uint, scene.B, scene.View.PatternSlot);
    const MaterialPattern pattern = BindlessBuffer(MaterialPattern, scene.B, scene.View.PatternSlot)[material];
    const PatternAlpha read = *reinterpret_cast<device const PatternAlpha *>(records + word);
    return {
        read,
        read.Image == InvalidSlot ? 0u : records[pattern.Program.Attributes.Offset + read.Attribute],
        reinterpret_cast<device const OpImageTexture *>(records + pattern.Program.Images.Offset),
        BindlessBuffer(uint, scene.B, pattern.Program.Values.Slot) + pattern.Program.Values.Offset,
    };
}
// The alpha at image coordinates of the read's column, sampled within their tile with unchanged derivatives.
template<typename Sample>
inline float TiledAlpha(const thread TiledAlphaRead &tiled, float2 coordinates, Sample sample) {
    const PatternAlpha read = tiled.Read;
    device const uint *values = tiled.Values;
    if (read.Image == InvalidSlot) return as_type<float>(values[read.Fallback]);
    const auto tile = UdimTile(tiled.Images + read.Image, coordinates);
    float alpha = tile ? sample(tile->Texture, coordinates, read.Sampling & 0xffu)[read.Channel] : as_type<float>(values[read.Fallback + read.Channel]);
    if (read.Scale != InvalidOffset) alpha *= as_type<float>(values[read.Scale + read.Channel]);
    if (read.Bias != InvalidOffset) alpha += as_type<float>(values[read.Bias + read.Channel]);
    return alpha;
}
