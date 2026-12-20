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
    device const OpImageTexture *Images;
    device const uint *Values;
};
inline TiledAlphaRead TiledAlphaOf(const thread Scene &scene, uint material, uint word) {
    device const uint *records = BindlessBuffer(uint, scene.B, scene.View.PatternSlot);
    const MaterialPattern pattern = BindlessBuffer(MaterialPattern, scene.B, scene.View.PatternSlot)[material];
    return {
        *reinterpret_cast<device const PatternAlpha *>(records + word),
        reinterpret_cast<device const OpImageTexture *>(records + pattern.Program.Images.Offset),
        BindlessBuffer(uint, scene.B, pattern.Program.Values.Slot) + pattern.Program.Values.Offset,
    };
}
// The texture coordinate set the read takes its coordinates from.
inline uint TiledAlphaSet(const thread TiledAlphaRead &tiled) { return tiled.Read.Image != InvalidSlot ? min(tiled.Values[tiled.Read.Set], 3u) : 0u; }
// The alpha at texture coordinates of the read's set as stored, with V up as the pattern reads them.
// Sample in stored tile coordinates with unchanged derivatives.
template<typename Sample>
inline float TiledAlpha(const thread TiledAlphaRead &tiled, float2 stored, Sample sample) {
    const PatternAlpha read = tiled.Read;
    device const uint *values = tiled.Values;
    if (read.Image == InvalidSlot) return as_type<float>(values[read.Fallback]);
    const auto tile = UdimTile(tiled.Images + read.Image, stored);
    float alpha = tile ? sample(tile->Texture, stored, read.Sampling & 0xffu)[read.Channel] : as_type<float>(values[read.Fallback + read.Channel]);
    if (read.Scale != InvalidOffset) alpha *= as_type<float>(values[read.Scale + read.Channel]);
    if (read.Bias != InvalidOffset) alpha += as_type<float>(values[read.Bias + read.Channel]);
    return alpha;
}
