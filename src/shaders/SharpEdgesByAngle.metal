#pragma once
#include "ConnectivityRead.metal"
#include "gpu/SharpEdgesByAngleJob.h"

// Mark edges whose two face normals differ by more than the angle.
kernel void SharpEdgesByAngleKernel(JOB_TABLE_ARGS(SharpEdgesByAngleJob)) {
    JOB_THREAD(pc, i);
    const uint edge = BlockHandle(i, b, pc.Edges);
    if (edge == InvalidOffset) return;
    const ConnectivityView conn{b, pc.Connectivity};
    const uint2 faces = conn.EdgeFaces(edge);
    if (faces.x == InvalidOffset || faces.y == InvalidOffset) return;
    device const packed_float3 *normals = BindlessBuffer(packed_float3, b, pc.FaceNormalsSlot);
    if (dot(float3(normals[conn.FaceAddress(faces.x)]), float3(normals[conn.FaceAddress(faces.y)])) < pc.CosAngle) WriteMaskBit(BindlessBufferMutable(uint, b, pc.SharpEdges.Slot), pc.SharpEdges.Offset + edge, true);
}
