#include "ConnectivityRead.metal"
#include "ElementWorkShared.metal"
#include "gpu/FaceAttributeEditPushConstants.h"

// Disjoint face corners permit in-place permutation.
kernel void EditFaceAttribute(uint i [[thread_position_in_grid]],
    device const BindlessSet &b [[buffer(BufferIndex_Bindless)]],
    constant FaceAttributeEditPushConstants &pc [[buffer(BufferIndex_PushConstants)]]) {
    if (i >= pc.Count) return;
    const uint face = ElementWorkDomain{b, pc.Faces}.Handle(i);
    const ConnectivityView conn{b, pc.Connectivity};
    const uint2 range = conn.FaceHalfedges(face);
    device uint *words = BindlessBufferMutable(uint, b, pc.Attribute.ValuesSlot) + pc.Attribute.Offset * pc.Components;
    for (uint c = 0u; c < pc.Components; ++c) {
        const auto value = [&](uint h) -> device uint & { return words[h * pc.Components + c]; };
        if (pc.Operation == 2u) {
            for (uint a = range.x, z = range.y - 1u; a < z; ++a, --z) {
                const uint saved = value(a);
                value(a) = value(z);
                value(z) = saved;
            }
        } else if (pc.Operation == 1u) {
            const uint saved = value(range.x);
            for (uint h = range.x; h + 1u < range.y; ++h) value(h) = value(h + 1u);
            value(range.y - 1u) = saved;
        } else {
            const uint saved = value(range.y - 1u);
            for (uint h = range.y - 1u; h > range.x; --h) value(h) = value(h - 1u);
            value(range.x) = saved;
        }
    }
    // Zero tangents select the frame derived from the material's texture coordinates.
    if (pc.Tangents.ValuesSlot != InvalidSlot) {
        for (uint h = range.x; h < range.y; ++h) WriteNamedAttribute(b, pc.Tangents, AttributeType::Vec4, h, uint4(0u));
    }
}
