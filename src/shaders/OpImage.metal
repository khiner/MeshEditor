#include <metal_stdlib>
using namespace metal;

struct OpImageTexture {
    texture2d<float> Texture;
};
inline bool OpImagePresent(device const OpImageTexture *images, uint slot) { return reinterpret_cast<device const ulong *>(images)[slot] != 0ul; }

// Keep textures in the image table to reduce compile time.
struct OpImageSampler {
    device const OpImageTexture *Image;
    sampler Sampler;
    bool Present;
};
inline float4 texture(OpImageSampler image, float2 uv) { return image.Image->Texture.sample(image.Sampler, uv); }
inline float4 textureGrad(OpImageSampler image, float2 uv, float2 dx, float2 dy) { return image.Image->Texture.sample(image.Sampler, uv, gradient2d(dx, dy)); }
