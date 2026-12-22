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
    uint Flags;
};
struct FrameBinding {
    OpImageTexture Source;
    sampler Sampler;
    uint Flags;
};
inline OpImageSampler FrameSampler(OpImageSampler base) {
    base.Flags = 32u;
    return base;
}
template<typename... Gradients>
inline float4 SampleImage(OpImageSampler image, float2 uv, Gradients... gradients) {
    const auto source = image.Tiled ? UdimTile(image.Image, uv) : image.Image;
    if (!source) return image.Fallback;
    if (((image.Flags & 1u) && (uv.x < 0 || uv.x > 1)) || ((image.Flags & 2u) && (uv.y < 0 || uv.y > 1))) return (image.Flags & 16u) ? float4(0) : image.Fallback;
    const auto tex = source->Texture;
    if (!(image.Flags & 4u)) return tex.sample(image.Sampler, uv, gradients...);
    // Combine the four cubic B-spline weights on each axis into two linear reads.
    const float2 size = float2(tex.get_width(), tex.get_height());
    const float2 p = uv * size - 0.5f, f = fract(p), g = 1 - f;
    const float2 w0 = g * g * g / 6.f, w3 = f * f * f / 6.f, w1 = (4.f - 6.f * f * f + 3.f * f * f * f) / 6.f, w2 = 1.f - w0 - w1 - w3;
    const float2 a = w0 + w1, b = w2 + w3;
    const float2 lo = (floor(p) - 0.5f + w1 / a) / size, hi = (floor(p) + 1.5f + w3 / b) / size;
    return mix(mix(tex.sample(image.Sampler, lo, gradients...), tex.sample(image.Sampler, float2(hi.x, lo.y), gradients...), b.x), mix(tex.sample(image.Sampler, float2(lo.x, hi.y), gradients...), tex.sample(image.Sampler, hi, gradients...), b.x), b.y);
}
template<typename... Gradients>
inline float4 ReadImage(OpImageSampler image, float2 uv, Gradients... gradients) {
    if (image.Flags & 32u) {
        if (!image.Present) return image.Fallback;
        const auto frame = *reinterpret_cast<device const FrameBinding * device const *>(image.Image);
        return SampleImage(OpImageSampler{&frame->Source, frame->Sampler, true, bool(frame->Flags & 8u), image.Fallback, frame->Flags}, uv, gradients...);
    }
    return SampleImage(image, uv, gradients...);
}
inline float4 texture(OpImageSampler image, float2 uv) { return ReadImage(image, uv); }
inline float4 textureGrad(OpImageSampler image, float2 uv, float2 dx, float2 dy) { return ReadImage(image, uv, gradient2d(dx, dy)); }
