#include "gpu/Bc6hEncodePushConstants.h"
using namespace metal;

// Encodes BC6H blocks with the real-time fit of Krzysztof Narkowicz's GPURealTimeBC6H, which he placed in the public domain.
// Each block takes the single-partition mode with the widest endpoints, and one interpolation index per texel.
// The endpoints span the block's color bounds, inset in log space, then refit by least squares in the space of half-float bits.

constant float HalfMax = 65504.0f;
// The bits of the largest finite half.
constant float HalfMaxBits = 31743.0f;

// The bits of the value's half-float magnitude with the value's sign, which order like the values.
float HalfBits(float x) { return copysign(float(as_type<ushort>(half(min(abs(x), HalfMax)))), x); }
float3 HalfBits(float3 x) { return float3(HalfBits(x.x), HalfBits(x.y), HalfBits(x.z)); }
float FromHalfBits(float bits) { return copysign(float(as_type<half>(ushort(min(abs(bits), HalfMaxBits)))), bits); }
float3 FromHalfBits(float3 bits) { return float3(FromHalfBits(bits.x), FromHalfBits(bits.y), FromHalfBits(bits.z)); }
// A log scale of the value's magnitude with the value's sign.
float3 LogScale(float3 x) { return sign(x) * log2(abs(x) + 1.0f); }
float3 FromLogScale(float3 l) { return sign(l) * (exp2(abs(l)) - 1.0f); }

// The direction from one endpoint to the other, scaled so its components sum to one, or zero between equal endpoints.
float3 Axis(float3 low, float3 high) {
    const float3 d = high - low;
    const float sum = d.x + d.y + d.z;
    return sum != 0.0f ? d / sum : float3(0.0f);
}
// The index of the palette entry nearest a position between the endpoints' positions.
uint Index(float position, float first, float last) {
    if (first == last) return 0u;
    const float r = (position - first) / (last - first);
    return uint(clamp(r * 14.93333f + 0.03333f + 0.5f, 0.0f, 15.0f));
}
// The endpoint's code, whose unquantized value is the center of the half-float bits the code covers.
// A signed code holds the sign in its top bit and the magnitude in the rest.
int3 Quantize(float3 x, bool is_signed) {
    const float3 bits = HalfBits(x);
    return is_signed ? int3(sign(bits) * min(floor(abs(bits) / 62.0f), 511.0f)) : int3(min(floor(bits / 31.0f), 1023.0f));
}

// Writes the BC6H block of each four by four texels of the source level, in rows of blocks.
// The blocks of a level's edge repeat its last row and column.
kernel void Bc6hEncodeKernel(
    uint2 id [[thread_position_in_grid]],
    texture2d_array<float, access::read> source [[texture(0)]],
    device uint4 *blocks [[buffer(0)]],
    constant Bc6hEncodePushConstants &pc [[buffer(1)]]
) {
    const uint2 extent(source.get_width(), source.get_height());
    const uint blocks_wide = (extent.x + 3u) / 4u;
    if (id.x >= blocks_wide || id.y >= (extent.y + 3u) / 4u) return;

    const bool is_signed = pc.Signed != 0u;
    float3 texels[16];
    for (uint i = 0; i < 16u; ++i) {
        const float3 c = source.read(min(id * 4u + uint2(i % 4u, i / 4u), extent - 1u), 0u).rgb;
        texels[i] = select(clamp(c, is_signed ? -HalfMax : 0.0f, HalfMax), float3(0.0f), isnan(c));
    }

    float3 low = texels[0], high = texels[0];
    for (uint i = 1; i < 16u; ++i) {
        low = min(low, texels[i]);
        high = max(high, texels[i]);
    }
    const float3 bound_low = low, bound_high = high;

    // Each bound moves inward toward the nearest other texel value, by up to a thirty-second of the bounds' log extent.
    float3 inner_low = high, inner_high = low;
    for (uint i = 0; i < 16u; ++i) {
        inner_low = min(inner_low, select(texels[i], inner_low, texels[i] == low));
        inner_high = max(inner_high, select(texels[i], inner_high, texels[i] == high));
    }
    float3 log_low = LogScale(low), log_high = LogScale(high);
    const float3 inset = (log_high - log_low) / 32.0f;
    log_low += min(LogScale(inner_low) - log_low, inset);
    log_high -= min(log_high - LogScale(inner_high), inset);
    low = FromLogScale(log_low);
    high = FromLogScale(log_high);

    // The endpoints that best fit the texels at their indices by least squares, within the color bounds.
    float3 axis = Axis(low, high);
    float first = HalfBits(dot(low, axis)), last = HalfBits(dot(high, axis));
    float3 sum_a(0.0f), sum_b(0.0f);
    float sum_ab = 0.0f, sum_aa = 0.0f, sum_bb = 0.0f;
    for (uint i = 0; i < 16u; ++i) {
        const float beta = float(Index(HalfBits(dot(texels[i], axis)), first, last)) / 15.0f, alpha = 1.0f - beta;
        const float3 bits = HalfBits(texels[i]);
        sum_a += alpha * bits;
        sum_b += beta * bits;
        sum_ab += alpha * beta;
        sum_aa += alpha * alpha;
        sum_bb += beta * beta;
    }
    const float det = sum_aa * sum_bb - sum_ab * sum_ab;
    if (abs(det) > 0.00001f) {
        low = clamp(FromHalfBits((sum_a * sum_bb - sum_b * sum_ab) / det), bound_low, bound_high);
        high = clamp(FromHalfBits((sum_b * sum_aa - sum_a * sum_ab) / det), bound_low, bound_high);
    }

    axis = Axis(low, high);
    first = HalfBits(dot(low, axis));
    last = HalfBits(dot(high, axis));
    int3 code_first = Quantize(low, is_signed), code_last = Quantize(high, is_signed);
    // The first texel's index has no top bit, so the endpoints swap where it falls nearer the last.
    if (Index(HalfBits(dot(texels[0], axis)), first, last) > 7u) {
        const float position = first;
        first = last;
        last = position;
        const int3 code = code_first;
        code_first = code_last;
        code_last = code;
    }
    uint indices[16];
    for (uint i = 0; i < 16u; ++i) indices[i] = Index(HalfBits(dot(texels[i], axis)), first, last);
    indices[0] = min(indices[0], 7u);

    const uint3 a = uint3(code_first) & 0x3FFu, b = uint3(code_last) & 0x3FFu;
    uint4 block(0x03u | a.x << 5u | a.y << 15u | a.z << 25u, a.z >> 7u | b.x << 3u | b.y << 13u | b.z << 23u, b.z >> 9u | indices[0] << 1u, 0u);
    for (uint i = 1; i < 8u; ++i) block.z |= indices[i] << (i * 4u);
    for (uint i = 8; i < 16u; ++i) block.w |= indices[i] << ((i - 8u) * 4u);
    blocks[id.y * blocks_wide + id.x] = block;
}
