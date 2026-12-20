#include <metal_stdlib>
using namespace metal;

struct OpImageTexture {
    texture2d<float> Texture;
};
inline bool OpImagePresent(device const OpImageTexture *images, uint slot) { return reinterpret_cast<device const ulong *>(images)[slot] != 0ul; }

// Tile rows count upward from the bottom, while stored image coordinates count down.
// Keep derivatives in the original continuous coordinates across tile boundaries.
inline device const OpImageTexture *UdimTile(device const OpImageTexture *image, thread float2 &uv) {
    const float2 tile = floor(float2(uv.x, 1.f - uv.y));
    if (any(tile < 0.f) || any(tile >= 10.f)) return nullptr;
    const auto tiles = *reinterpret_cast<device const OpImageTexture *device const *>(image);
    const uint index = uint(tile.x) + 10u * uint(tile.y);
    uv -= float2(tile.x, -tile.y);
    return tiles && OpImagePresent(tiles, index) ? tiles + index : nullptr;
}

struct OpImageSampler {
    device const OpImageTexture *Image;
    sampler Sampler;
    bool Present;
    bool Tiled;
    float4 Fallback;
};
inline float4 texture(OpImageSampler image, float2 uv) {
    const auto source = image.Tiled ? UdimTile(image.Image, uv) : image.Image;
    return source ? source->Texture.sample(image.Sampler, uv) : image.Fallback;
}
inline float4 textureGrad(OpImageSampler image, float2 uv, float2 dx, float2 dy) {
    const auto source = image.Tiled ? UdimTile(image.Image, uv) : image.Image;
    return source ? source->Texture.sample(image.Sampler, uv, gradient2d(dx, dy)) : image.Fallback;
}
