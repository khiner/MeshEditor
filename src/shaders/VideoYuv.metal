#include "gpu/VideoYuvPushConstants.h"
using namespace metal;

// Writes the capture region's 10-bit BT.709 limited-range 4:2:2 planes, each value in the high bits of 16.
// Each thread writes two horizontally adjacent luma texels and the chroma of their mean.
kernel void VideoYuvKernel(
    uint2 id [[thread_position_in_grid]],
    texture2d<float, access::read> source [[texture(0)]],
    texture2d<uint, access::write> luma [[texture(1)]],
    texture2d<uint, access::write> chroma [[texture(2)]],
    constant VideoYuvPushConstants &pc [[buffer(0)]]
) {
    if (id.x >= pc.Width / 2u || id.y >= pc.Height) return;
    const float3 weights{0.2126f, 0.7152f, 0.0722f};
    float2 difference = 0.0f;
    for (uint i = 0u; i < 2u; ++i) {
        const uint2 texel{2u * id.x + i, id.y};
        const float3 rgb = rint(source.read(texel + uint2(pc.OriginX, pc.OriginY)).rgb * 255.0f) / 255.0f;
        const float y = dot(rgb, weights);
        luma.write(uint4(uint(rint(64.0f + 876.0f * y)) << 6u), texel);
        difference += float2((rgb.b - y) / 1.8556f, (rgb.r - y) / 1.5748f);
    }
    chroma.write(uint4(uint2(rint(512.0f + 448.0f * difference)) << 6u, 0u, 0u), id);
}
