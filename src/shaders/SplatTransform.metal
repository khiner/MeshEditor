#include "Bindless.metal"
#include "Quaternion.metal"
#include "gpu/SphericalHarmonics.h"
#include "gpu/SplatTransform.h"

struct SplatAxes {
    float4 Rotation;
    float3 Scale;
};

// The orthogonal axes of the ellipsoid that a linear map makes from the unit sphere.
inline SplatAxes OrthogonalAxes(float3x3 m) {
    float3 a = m[0], b = m[1], c = m[2];
    const float size = sqrt(max(length_squared(a), max(length_squared(b), length_squared(c))));
    if (!(size > 0.f)) return {float4(0.f, 0.f, 0.f, 1.f), float3(0.f)};
    a /= size, b /= size, c /= size;
    // Jacobi rotations make each pair of columns orthogonal.
    const auto turn = [](thread float3 &p, thread float3 &q) {
        const float cross = dot(p, q), pp = length_squared(p), qq = length_squared(q);
        if (abs(cross) <= 1e-7f * sqrt(pp * qq)) return;
        const float tau = (qq - pp) / (2.f * cross);
        const float t = copysign(1.f, tau) / (abs(tau) + sqrt(1.f + tau * tau));
        const float cosine = rsqrt(1.f + t * t), sine = t * cosine;
        const float3 x = p;
        p = cosine * x - sine * q;
        q = sine * x + cosine * q;
    };
    for (uint sweep = 0u; sweep < 6u; ++sweep) {
        turn(a, b);
        turn(b, c);
        turn(c, a);
    }
    const float3 lengths = float3(length(a), length(b), length(c));
    // Build the rotation from the longest axis, since a flat splat has axes without a direction.
    const uint first = lengths.x >= max(lengths.y, lengths.z) ? 0u : lengths.y >= lengths.z ? 1u :
                                                                                              2u;
    const float3 u = normalize(first == 0u ? a : first == 1u ? b :
                                                               c);
    float3 v = first == 0u ? b : first == 1u ? c :
                                               a;
    float3 w = first == 0u ? c : first == 1u ? a :
                                               b;
    const bool swapped = length_squared(w) > length_squared(v);
    float3 side = swapped ? w : v;
    side -= u * dot(u, side);
    if (!(length_squared(side) > 1e-20f)) side = cross(u, abs(u.y) < .9f ? float3(0.f, 1.f, 0.f) : float3(1.f, 0.f, 0.f));
    side = normalize(side);
    v = swapped ? cross(side, u) : side;
    w = cross(u, v);
    return {first == 0u ? QuaternionFromColumns(u, v, w) : first == 1u ? QuaternionFromColumns(w, u, v) :
                                                                         QuaternionFromColumns(v, w, u),
            lengths * size};
}

kernel void TransformSplats(JOB_TABLE_ARGS(SplatTransformJob)) {
    JOB_THREAD(job, i);
    if (i >= job.Count) return;
    const uint splat = job.First + i;
    if (job.Mask.Slot != InvalidSlot && !MaskBit(BindlessBuffer(uint, b, job.Mask.Slot) + job.Mask.Offset, splat)) return;
    float3x3 linear = job.Linear.Unpack(), turn = job.Turn.Unpack();
    if (job.Transforms.Slot != InvalidSlot) {
        const Transform placed = reinterpret_cast<device const Transform *>(BindlessBuffer(uint, b, job.Transforms.Slot) + job.Transforms.Offset)[i / job.Bound];
        const float3x3 rotation = QuaternionMatrix(float4(placed.R));
        const float3 scale = float3(placed.S), flip = select(float3(1.f), float3(-1.f), scale < 0.f);
        linear = float3x3(rotation[0] * scale.x, rotation[1] * scale.y, rotation[2] * scale.z);
        turn = float3x3(rotation[0] * flip.x, rotation[1] * flip.y, rotation[2] * flip.z);
    }
    device packed_float4 &rotation = BindlessBufferMutable(packed_float4, b, job.Splats.Shape.Rotations.Slot)[job.Splats.Shape.Rotations.Offset + splat];
    device packed_float3 &scale = BindlessBufferMutable(packed_float3, b, job.Splats.Shape.Scales.Slot)[job.Splats.Shape.Scales.Offset + splat];
    const float3x3 held = QuaternionMatrix(float4(rotation));
    const auto axes = OrthogonalAxes(linear * float3x3(held[0] * scale.x, held[1] * scale.y, held[2] * scale.z));
    rotation = packed_float4(axes.Rotation);
    scale = packed_float3(axes.Scale);
    if (job.Splats.HarmonicCount < 2u) return;
    device packed_float3 *values = BindlessBufferMutable(packed_float3, b, job.Splats.HarmonicSlot);
    GpuArray<float3, MaxHarmonics> harmonics{};
    for (uint k = 0u; k < job.Splats.HarmonicCount; ++k) harmonics[k] = float3(values[job.Splats.Harmonics[k] + splat]);
    const auto turned = RotateHarmonics(harmonics, job.Splats.HarmonicCount, [&](float x, float y, float z) { return float3(x, y, z) * turn; });
    for (uint k = 1u; k < job.Splats.HarmonicCount; ++k) values[job.Splats.Harmonics[k] + splat] = packed_float3(turned[k]);
}
