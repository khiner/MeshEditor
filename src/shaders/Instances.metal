#include "Bindless.metal"
#include "TRSUtils.metal"
#include "gpu/InstanceJob.h"
#include "gpu/MeshElementBlock.h"
#include "gpu/PointGeometry.h"
#include "gpu/Vertex.h"

kernel void InstanceTransforms(JOB_TABLE_ARGS(InstanceTransformsJob)) {
    JOB_TILE(pc);
    device const uint *list = BindlessBuffer(uint, b, pc.Blocks.Slot) + pc.Blocks.Offset;
    const uint block = list[tile];
    const MeshElementBlock members = BindlessBuffer(MeshElementBlock, b, pc.MembershipSlot)[block];
    if (!SlotLive(members, lane)) return;
    uint rank = tile ? list[pc.BlockCount + tile - 1u] : 0u;
    for (uint w = 0u; w < lane / 32u; ++w) rank += popcount(members.Live[w]);
    rank += popcount(members.Live[lane / 32u] & ((1u << (lane % 32u)) - 1u));
    const uint handle = members.Local * MeshElementBlockSize + lane;
    if (pc.Handles.Slot != InvalidSlot) BindlessBufferMutable(uint, b, pc.Handles.Slot)[pc.Handles.Offset + rank] = handle;
    const float4 q = BindlessBuffer(packed_float4, b, pc.Rotations.ValuesSlot)[pc.Rotations.Offset + handle];
    const float length = precise::sqrt(fma(q.x, q.x, q.y * q.y) + fma(q.z, q.z, q.w * q.w));
    const float4 rotation = length <= 0.f ? float4(0.f, 0.f, 0.f, 1.f) : float4(precise::divide(q.x, length), precise::divide(q.y, length), precise::divide(q.z, length), precise::divide(q.w, length));
    reinterpret_cast<device Transform *>(BindlessBufferMutable(uint, b, pc.Transforms.Slot) + pc.Transforms.Offset)[rank] = {
        BindlessBuffer(Vertex, b, pc.VertexSlot)[block * MeshElementBlockSize + lane].Position,
        packed_float4(rotation),
        BindlessBuffer(packed_float3, b, pc.Scales.ValuesSlot)[pc.Scales.Offset + handle],
    };
}

// Broadcast each point's value across the vertices of its realized copy.
kernel void InstanceAttribute(JOB_TABLE_ARGS(InstanceAttributeJob)) {
    JOB_THREAD(pc, i);
    if (i >= pc.Count) return;
    const uint rank = i / pc.Bound;
    const uint point = pc.Handles.Slot == InvalidSlot ? rank : BindlessBuffer(uint, b, pc.Handles.Slot)[pc.Handles.Offset + rank];
    const uint4 value = ReadNamedAttribute(b, pc.Source, pc.Type, point);
    if (pc.Type == AttributeType::Bool) {
        const uint bits = uint((simd_vote::vote_t)simd_ballot(value.x != 0u));
        if (i % 32u == 0u) BindlessBufferMutable(uint, b, pc.Destination.ValuesSlot)[(pc.Destination.Offset + i) / 32u] = bits;
    } else WriteNamedAttribute(b, pc.Destination, pc.Type, i, value);
}

kernel void PlaceCopies(JOB_TABLE_ARGS(PlaceCopiesJob)) {
    JOB_THREAD(pc, i);
    if (i >= pc.Count) return;
    const uint address = pc.First + i;
    if (!SlotLive(BindlessBuffer(MeshElementBlock, b, pc.MembershipSlot)[address / MeshElementBlockSize], address % MeshElementBlockSize)) return;
    const Transform transform = reinterpret_cast<device const Transform *>(BindlessBuffer(uint, b, pc.Transforms.Slot) + pc.Transforms.Offset)[i / pc.Bound];
    device Vertex &placed = BindlessBufferMutable(Vertex, b, pc.VertexSlot)[address];
    placed.Position = packed_float3(TransformPoint(transform, float3(placed.Position)));
    if (pc.PointData.Slot == InvalidSlot) return;
    device uint *words = BindlessBufferMutable(uint, b, pc.PointData.Slot) + pc.PointData.Offset;
    const PointGeometry g = *reinterpret_cast<device PointGeometry *>(words);
    const uint copies = pc.Count / pc.Bound;
    const auto index = [&](PointField f) { return i / pc.Bound * (f.Count / copies) + i % pc.Bound; };
    if (g.Tangents) {
        device packed_float3 &t = reinterpret_cast<device packed_float3 *>(words + g.Tangents)[i];
        t = quat_rotate(float4(transform.R), float3(transform.S) * float3(t));
    }
    if (g.Orientation.Offset && i % pc.Bound < g.Orientation.Count / copies) {
        device packed_float3 &n = reinterpret_cast<device packed_float3 *>(words + g.Orientation.Offset)[index(g.Orientation)];
        n = TransformNormal(transform, float3(n));
    }
    if (g.Radius.Offset && i % pc.Bound < g.Radius.Count / copies) {
        const float3 scale = abs(float3(transform.S));
        reinterpret_cast<device float *>(words + g.Radius.Offset)[index(g.Radius)] *= (scale.x + scale.y + scale.z) / 3.f;
    }
}
