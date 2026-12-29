#include "Bindless.metal"
#include "Quaternion.metal"
#include "gpu/SphericalHarmonics.h"
#include "gpu/SplatAxes.h"
#include "gpu/SplatTransform.h"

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
    const auto axes = OrthogonalAxes(linear * (held[0] * scale.x), linear * (held[1] * scale.y), linear * (held[2] * scale.z));
    rotation = packed_float4(QuaternionFromColumns(axes.Columns[0], axes.Columns[1], axes.Columns[2]));
    scale = packed_float3(axes.Lengths);
    if (job.Splats.HarmonicCount < 2u) return;
    device packed_float3 *values = BindlessBufferMutable(packed_float3, b, job.Splats.HarmonicSlot);
    GpuArray<float3, MaxHarmonics> harmonics{};
    for (uint k = 0u; k < job.Splats.HarmonicCount; ++k) harmonics[k] = float3(values[job.Splats.Harmonics[k] + splat]);
    const auto turned = RotateHarmonics(harmonics, job.Splats.HarmonicCount, [&](float x, float y, float z) { return float3(x, y, z) * turn; });
    for (uint k = 1u; k < job.Splats.HarmonicCount; ++k) values[job.Splats.Harmonics[k] + splat] = packed_float3(turned[k]);
}
