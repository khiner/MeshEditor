#pragma once
#include "OpImage.metal"

// All geometric reads use the original level. Integer addressing is shared by the
// height bounds and the two reconstruction filters, including reflected borders.
inline int HeightAddress(int i, int size, uint mode) {
    if (mode < 2u) return clamp(i, 0, size - 1);
    const int period = mode == 2u ? 2 * size : size;
    i %= period;
    if (i < 0) i += period;
    return i < size ? i : period - i - 1;
}
inline float HeightTexel(texture2d<float> tex, device const SurfaceHeight &h, int2 p) {
    const uint2 pixel(HeightAddress(p.x, h.Size.x, h.Sampling & 3u), HeightAddress(p.y, h.Size.y, (h.Sampling >> 2u) & 3u));
    return tex.read(pixel)[h.Component];
}

inline HeightTile EmptyHeightTile() {
    return {packed_float2(INFINITY, -INFINITY), packed_float2(0.f), packed_float2(0.f), 0.f};
}
inline void IncludeTile(thread HeightTile &t, HeightTile a) {
    t.Range.x = min(t.Range.x, a.Range.x);
    t.Range.y = max(t.Range.y, a.Range.y);
    t.Slope = max(float2(t.Slope), float2(a.Slope));
    t.Second = max(float2(t.Second), float2(a.Second));
    t.Mixed = max(t.Mixed, a.Mixed);
}

// Reduce one block per SIMD group. The halo includes differences through the wrap seam.
// The coarser levels are reductions of extrema, never downsampled heights.
kernel void SurfaceHeightTiles(JOB_TABLE_ARGS(HeightTilePass)) {
    JOB_TILE(pc);
    device const auto &h = BindlessBuffer(SurfaceHeight, b, pc.Heights)[pc.Index];
    const auto tiles = BindlessBufferMutable(HeightTile, b, h.Tiles);
    const uint width = (pc.Extent.x + HeightTileSize - 1u) / HeightTileSize;
    const uint2 start = uint2(tile % width, tile / width) * HeightTileSize;
    auto t = EmptyHeightTile();
    for (uint i = lane; i < HeightTileSize * HeightTileSize; i += 32) {
        const uint2 p = start + uint2(i % HeightTileSize, i / HeightTileSize);
        if (any(p >= uint2(pc.Extent))) continue;
        if (pc.Input != InvalidOffset) {
            IncludeTile(t, tiles[pc.Input + p.y * pc.Extent.x + p.x]);
            continue;
        }
        const auto image = reinterpret_cast<device const OpImageTexture *>(BindlessBuffer(uint, b, h.Images) + h.ImageWord)->Texture;
        const auto value = [&](int x, int y) { return HeightTexel(image, h, int2(p) + int2(x, y)); };
        const float a = value(0, 0), right = value(1, 0), top = value(0, 1);
        if (!isfinite(a)) {
            t.Range.y = INFINITY;
            continue;
        }
        const float2 forward = float2(right, top) - a;
        const float2 backward = a - float2(value(-1, 0), value(0, -1));
        const float mixed = abs((value(1, 1) - top) - forward.x);
        IncludeTile(t, {packed_float2(a), packed_float2(max(abs(forward), abs(backward))), packed_float2(abs(forward - backward)), mixed});
    }
    const float2 bounds(simd_min(t.Range.x), simd_max(t.Range.y));
    const float2 slope = simd_max(float2(t.Slope)), second = simd_max(float2(t.Second));
    const float mixed = simd_max(t.Mixed);
    if (!lane) tiles[pc.Output + tile] = {packed_float2(bounds), packed_float2(slope), packed_float2(second), mixed};
}

// Return an inclusive range in the original image, with the complete filter footprint.
// Crossing a period includes the full axis so a wrap cannot hide an interior extremum.
inline uint2 HeightInterval(float lo, float hi, int size, uint wrap, int halo) {
    const int a = int(floor(lo)) - halo, c = int(floor(hi)) + halo + 1;
    const auto block = [&](int x) { return x < 0 ? -1 - ((-1 - x) / size) : x / size; };
    if (wrap >= 2u && (c - a >= size || block(a) != block(c))) return uint2(0u, size - 1);
    const int x = HeightAddress(a, size, wrap), y = HeightAddress(c, size, wrap);
    return uint2(min(x, y), max(x, y));
}

inline HeightTile TextureBounds(device const BindlessSet &b, device const SurfaceHeight &h, float2 lo, float2 hi) {
    const uint2 u = HeightInterval(lo.x, hi.x, h.Size.x, h.Sampling & 3u, int(h.Cubic));
    const uint2 v = HeightInterval(lo.y, hi.y, h.Size.y, (h.Sampling >> 2u) & 3u, int(h.Cubic));
    uint2 first(u.x, v.x), last(u.y, v.y), size = h.Size;
    uint start = h.FirstTile;
    for (;;) {
        size = (size + HeightTileSize - 1u) / HeightTileSize;
        first /= HeightTileSize;
        last /= HeightTileSize;
        if (all(last - first < HeightTileSize)) break;
        start += size.x * size.y;
    }
    const auto tiles = BindlessBuffer(HeightTile, b, h.Tiles) + start;
    auto t = EmptyHeightTile();
    for (uint j = first.y; j <= last.y; ++j)
        for (uint i = first.x; i <= last.x; ++i) IncludeTile(t, tiles[j * size.x + i]);
    return t;
}

// Each coordinate is either a scalar field (x) or an image coordinate in texels.
// Express bilinear charts in the same bicubic basis by degree elevation.
inline float2 HeightInput(device const SurfaceHeight &h, float4 v) {
    if (h.Images == InvalidSlot) return float2(v[h.Component], 0.f);
    return float2(v.x, 1.f - v.y) * float2(h.Size) - .5f;
}
// A bilinear image changes slope at integer texel centers. With an axis-aligned,
// dyadic mapping each such line becomes a cell edge after a known number of splits.
inline uint TexelDepth(float a, float c, float d, float e) {
    if (!((a == c && d == e) || (a == e && c == d))) return InvalidOffset;
    if (a == d) return 0u;
    // Check both endpoints before subtracting. A rounded difference can conceal
    // an endpoint a few ulps away from the half-texel grid.
    const float2 ends = 2.f * float2(a, d);
    if (any(abs(ends) > 2097152.f) || any(ends != floor(ends))) return InvalidOffset;
    const float twice = abs(ends.y - ends.x);
    const uint span = uint(twice);
    if (popcount(span) != 1u) return InvalidOffset;
    return ctz(a == floor(a) && span > 1u ? span / 2u : span);
}
inline bool HeightNet(device const BindlessSet &b, device const SurfaceHeight &h, uint index, thread float2 *q, thread const float3 *p, float3 origin, thread uint &aligned) {
    if (h.Field.Patches == InvalidSlot) {
        for (uint i = 0; i < 16; ++i) q[i] = float2(dot(float3(h.Axis.xyz), origin + p[i]) + h.Axis.w, 0.f);
        return true;
    }
    if (h.Field.LinearRoots != InvalidOffset) {
        const auto at = [&](float x, float y) { return HeightInput(h, FieldJet(b, h.Field, index, float2(x, y)).P); };
        const float2 a = at(0, 0), c = at(1, 0), d = at(1, 1), e = at(0, 1);
        if (h.Images != InvalidSlot && !h.Cubic)
            aligned = max(TexelDepth(a.x, c.x, d.x, e.x), TexelDepth(a.y, c.y, d.y, e.y));
        for (uint i = 0; i < 16; ++i) q[i] = BilinearJet(a, c, d, e, float2(i % 4, i / 4) / 3.f).P;
    } else {
        device const auto &patch = BindlessBuffer(SurfacePatch, b, h.Field.Patches)[SurfaceIndex(h.Field.PatchShift, index)];
        if (patch.LimitCorners) return false;
        for (uint i = 0; i < 16; ++i) q[i] = HeightInput(h, FieldControl(b, h.Field, patch.Controls[i]));
        ExtendNet(q, patch.Boundary);
        BezierNet(q);
    }
    return true;
}

// Bound hN by the product rule. First and second are sums of derivative bounds in both
// parameter directions. Bilinear filtering is Lipschitz even across a derivative jump.
inline bool HeightBounds(device const BindlessSet &b, device const SurfaceHeight &h, uint index, thread const float3 *p, float3 origin, float normalSlope, thread float &error, thread float &peak, thread float &linear, thread uint &aligned) {
    float2 q[16];
    if (!HeightNet(b, h, index, q, p, origin, aligned)) return false;
    float2 lo = INFINITY, hi = -INFINITY, u = 0.f, v = 0.f;
    for (uint i = 0; i < 16; ++i) {
        if (!all(isfinite(q[i]))) return false;
        lo = min(lo, q[i]);
        hi = max(hi, q[i]);
        if (i % 4 < 3) u = max(u, abs(q[i + 1] - q[i]));
        if (i < 12) v = max(v, abs(q[i + 4] - q[i]));
    }
    const float2 slope = 3.f * (u + v), curve = BezierSecond(q).Sum();
    float2 range(lo.x, hi.x);
    float first = slope.x, second = curve.x;
    if (h.Images != InvalidSlot) {
        // Retain subtexel precision in the local coordinates and keep signed addressing in range.
        if (any(max(abs(lo), abs(hi)) > 1048576.f)) return false;
        // Constant borders use edge filtering inside the unit square and a
        // separate fallback outside it. Never interpolate across that jump.
        const bool2 border = (uint2(h.Sampling, h.Sampling >> 2u) & 3u) == 1u;
        if (any(border & ((lo < -.5f) | (hi > float2(h.Size) - .5f)))) return false;
        const auto t = TextureBounds(b, h, lo, hi);
        range = t.Range;
        if (!all(isfinite(range))) return false;
        first = dot(float2(t.Slope), slope);
        second = dot(float2(t.Slope), curve) + 2.f * t.Mixed * slope.x * slope.y;
        if (h.Cubic) second += dot(float2(t.Second), slope * slope);
    }
    range = h.Inner.x * range + h.Inner.y;
    first *= abs(h.Inner.x);
    second *= abs(h.Inner.x);
    if (!all(isfinite(range))) return false;
    if (h.Wave) {
        range = float2(-1.f, 1.f);
        second += first * first;
    }
    const float2 magnitude = abs(h.Outer.x * range + h.Outer.y);
    peak = max(magnitude.x, magnitude.y);
    first *= abs(h.Outer.x);
    second *= abs(h.Outer.x);
    error *= peak;
    if (h.Images != InvalidSlot && !h.Cubic) {
        // Use h at the hit as a constant multiplying the normal interpolation error.
        // The mean absolute deviation along either axis is at most half a cell.
        linear = .5f * first;
    }
    // Once aligned, the mixed derivative is the only nonzero image second partial.
    if (!linear || aligned != InvalidOffset) error += (second + 2.f * first * normalSlope) * .125f;
    return isfinite(error) && isfinite(peak) && isfinite(linear);
}

// The texture and surface use the same bilinear and cubic bases.
inline SurfaceJet<float> FilterHeight(device const BindlessSet &b, device const SurfaceHeight &h, float2 uv) {
    const auto image = reinterpret_cast<device const OpImageTexture *>(BindlessBuffer(uint, b, h.Images) + h.ImageWord)->Texture;
    const int2 base = int2(floor(uv)) - int(h.Cubic);
    const auto at = [&](uint i) { return HeightTexel(image, h, base + int2(i % 4, i / 4)); };
    if (h.Cubic) return CubicJet<float>(0, fract(uv), at);
    return BilinearJet(at(0), at(1), at(5), at(4), fract(uv));
}

// Return height, dh/du and dh/dv.
inline float3 EvaluateHeight(device const BindlessSet &b, device const SurfaceHeight &h, uint index, float2 uv, float3 p, float3 du, float3 dv) {
    float3 q;
    if (h.Field.Patches == InvalidSlot) {
        const float3 axis = h.Axis.xyz;
        q = float3(dot(axis, p) + h.Axis.w, dot(axis, du), dot(axis, dv));
    } else {
        const auto s = FieldJet(b, h.Field, index, uv);
        if (h.Images == InvalidSlot) q = float3(s.P[h.Component], s.Du[h.Component], s.Dv[h.Component]);
        else {
            const auto tex = FilterHeight(b, h, HeightInput(h, s.P));
            const float2 gradient = float2(tex.Du, -tex.Dv) * float2(h.Size);
            q = float3(tex.P, dot(gradient, s.Du.xy), dot(gradient, s.Dv.xy));
        }
    }
    q = h.Inner.x * q + float3(h.Inner.y, 0.f, 0.f);
    if (h.Wave == 1u) q = float3(sin(q.x), cos(q.x) * q.yz);
    if (h.Wave == 2u) q = float3(cos(q.x), -sin(q.x) * q.yz);
    return h.Outer.x * q + float3(h.Outer.y, 0.f, 0.f);
}
