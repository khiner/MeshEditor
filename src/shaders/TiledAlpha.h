#pragma once
#include "Bindless.metal"
#include "gpu/MaterialPattern.h"

// The word of the pattern records that holds the material's computed alpha read as data, and zero for none.
inline uint TiledAlphaWord(const thread Scene &scene, uint material) {
    return scene.View.PatternSlot != InvalidSlot ? BindlessBuffer(MaterialPattern, scene.B, scene.View.PatternSlot)[material].Alpha : 0u;
}
// A material's computed alpha read of UDIM tiles, with its tiles and the values of the material's pattern.
struct TiledAlphaRead {
    PatternAlpha Read;
    device const PatternAlphaTile *Tiles;
    device const uint *Values;
};
inline TiledAlphaRead TiledAlphaOf(const thread Scene &scene, uint material, uint word) {
    device const uint *records = BindlessBuffer(uint, scene.B, scene.View.PatternSlot);
    const MaterialPattern pattern = BindlessBuffer(MaterialPattern, scene.B, scene.View.PatternSlot)[material];
    return {
        *reinterpret_cast<device const PatternAlpha *>(records + word),
        reinterpret_cast<device const PatternAlphaTile *>(records + word + sizeof(PatternAlpha) / 4u),
        BindlessBuffer(uint, scene.B, pattern.Program.Values.Slot) + pattern.Program.Values.Offset,
    };
}
// The texture coordinate set the read takes its coordinates from.
inline uint TiledAlphaSet(const thread TiledAlphaRead &tiled) { return min(tiled.Values[tiled.Read.Set], 3u); }
// The alpha at texture coordinates of the read's set as stored, with V up as the pattern reads them.
// `sample` reads a tile's image at coordinates as stored within the tile, which change with the stored coordinates at the same rate.
template<typename Sample>
inline float TiledAlpha(const thread TiledAlphaRead &tiled, float2 stored, Sample sample) {
    const PatternAlpha read = tiled.Read;
    device const uint *values = tiled.Values;
    const float2 uv = float2(stored.x, 1.0f - stored.y);
    const float2 whole = floor(float2(uv[min(values[read.U], 1u)], uv[min(values[read.V], 1u)]));
    const float number = whole.x + whole.y * as_type<float>(values[read.Columns]) + as_type<float>(values[read.First]);
    const float2 local = uv - whole;
    float alpha = as_type<float>(values[read.Fallback]);
    for (uint i = 0u; i < read.Tiles; ++i) {
        const PatternAlphaTile tile = tiled.Tiles[i];
        if (number != as_type<float>(values[tile.Number])) continue;
        TextureInfo texture{};
        texture.Slot = tile.Slot;
        texture.Sampling = ushort(tile.Sampling);
        alpha = tile.Slot == InvalidSlot ? as_type<float>(values[tile.Default]) : sample(texture, float2(local.x, 1.0f - local.y))[read.Channel];
        break;
    }
    if (read.Scale != InvalidOffset) alpha *= as_type<float>(values[read.Scale]);
    if (read.Bias != InvalidOffset) alpha += as_type<float>(values[read.Bias]);
    return alpha;
}
