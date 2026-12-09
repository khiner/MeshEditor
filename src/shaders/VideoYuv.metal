#include "gpu/VideoYuvPushConstants.h"
using namespace metal;

// The plane value of an 8-bit RGB color with 15-bit fixed-point coefficients and an offset that includes the rounding.
uchar Plane(int3 rgb, int3 coefficients, int offset) { return uchar((rgb.r * coefficients.r + rgb.g * coefficients.g + rgb.b * coefficients.b + offset) >> 15); }

// Writes the capture region's Y, U and V planes in turn, one byte per texel, as FFmpeg's swscale converts BGRA to yuv444p.
// The conversion is BT.601 limited range in swscale's 15-bit fixed point, so each byte equals swscale's.
kernel void VideoYuvKernel(
    uint2 id [[thread_position_in_grid]],
    texture2d<float, access::read> source [[texture(0)]],
    device uchar *planes [[buffer(0)]],
    constant VideoYuvPushConstants &pc [[buffer(1)]]
) {
    if (id.x >= pc.Width || id.y >= pc.Height) return;
    const int3 rgb = int3(rint(source.read(id + uint2(pc.OriginX, pc.OriginY)).rgb * 255.0f));
    const uint texel = id.y * pc.Width + id.x, plane = pc.Width * pc.Height;
    planes[texel] = Plane(rgb, int3(8414, 16519, 3208), 540928);
    planes[plane + texel] = Plane(rgb, int3(-4865, -9528, 14392), 4210944);
    planes[2u * plane + texel] = Plane(rgb, int3(14392, -12061, -2332), 4210944);
}
