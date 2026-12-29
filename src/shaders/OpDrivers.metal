#include "BakeTexels.metal"
#include "OpCall.metal"
#include "VoxelGrid.h"

kernel void OpElementsDriver(JOB_TABLE_ARGS(OpElementsJob), OpPrograms programs [[buffer(BufferIndex_Programs)]]) {
    JOB_THREAD(job, i);
    const DomainElement e = ElementAt(b, job.Call.Blocks, i);
    if (!e.Live) return;
    const OpPoint p = OpPointAt(b, job.Call, e);
    uint out[OpMaxOutputWords];
    OpRun(programs, b, job.Call.Program, p, out);
    for (uint o = 0u, word = 0u; o < job.OutputCount; ++o) {
        const OpOutput output = job.Outputs[o];
        const uint n = AttributeComponents(output.Type);
        uint4 value = uint4(0u);
        for (uint c = 0u; c < n; ++c) value[c] = out[word + c];
        WriteNamedAttribute(b, output.Attribute, output.Type, e.Handle, value);
        word += n;
    }
}

kernel void OpMasksDriver(JOB_TABLE_ARGS(OpMasksJob), OpPrograms programs [[buffer(BufferIndex_Programs)]]) {
    JOB_THREAD(job, i);
    const DomainElement e = ElementAt(b, job.Call.Blocks, i);
    if (!e.Live) return;
    const OpPoint p = OpPointAt(b, job.Call, e);
    uint out[OpMaxOutputWords];
    OpRun(programs, b, job.Call.Program, p, out);
    if (out[0] != 0u) WriteMaskBit(BindlessBufferMutable(uint, b, job.Masks.Slot) + job.Masks.Offset, e.Handle, true);
}

kernel void OpPointDriver(
    uint i [[thread_position_in_grid]],
    device const BindlessSet &b [[buffer(BufferIndex_Bindless)]],
    constant OpPointPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    OpPrograms programs [[buffer(BufferIndex_Programs)]]
) {
    uint4 grids[OpMaxGrids];
    for (uint a = 0u; a < pc.Attributes; ++a) grids[a] = uint4(as_type<uint3>(float3(a + 1u == i)), a + 1u == i);
    OpPoint p;
    OpStart(p, b, pc.Program, pc.Frame, pc.Time);
    p.Position = float3(.37f, .71f, .13f); // Away from the zeros of noise at integers
    p.Grids = grids;
    p.GridMask = i == 2u * pc.Attributes + 1u ? 0u : i > pc.Attributes ? ~(1u << (i - pc.Attributes - 1u)) :
                                                                         ~0u;
    uint out[OpMaxOutputWords];
    OpRun(programs, b, pc.Program, p, out);
    device uint *result = BindlessBufferMutable(uint, b, pc.Result.Slot) + pc.Result.Offset + i * pc.Words;
    for (uint w = 0u; w < pc.Words; ++w) result[w] = out[w];
}

// Use the texel center or nearest triangle point within the margin and offset weights by one texel along each axis for neighbors.
// Inside the triangle, the baked layout's coordinate is the texel's center.
kernel void OpTexelsDriver(JOB_TABLE_ARGS(BakeJob), OpPrograms programs [[buffer(BufferIndex_Programs)]]) {
    JOB_THREAD(tiled, i);
    const BakeJob job = tiled;
    if (i >= job.Width * job.Height) return;
    const float2 center = float2(i % job.Width, i / job.Width) + 0.5f;
    uint out[OpMaxOutputWords], components = 0u;
    if (const uint held = OpWords(b, job.Texels)[i]) {
        const uint3 corners = BakeCorners(b, job, held - 1u);
        const BakeTriangle t = BakeTriangleOf(b, job, corners);
        const bool inside = job.Margin == 0u || BakeDepth(t, center) > 0.0f;
        const float3 weights = BakeWeights(t, center), w = inside ? weights : BakeNearest(t, center);
        if (inside || BakeDistance(t, w, center) <= float(job.Margin)) {
            const auto point = [&](float2 at) {
                OpPoint p = OpTrianglePoint(b, tiled.Call, ConnectivityView{b, job.Call.Geometry.Connectivity}, corners, w + (BakeWeights(t, at) - weights));
                if (inside) {
                    p.Baked = job.Texcoords;
                    p.Texcoord = BakeOrigin(job.Tile) + float2(at.x, float(job.Height) - at.y) / float2(job.Width, job.Height);
                }
                return p;
            };
            OpPoint p = point(center), neighbors[2];
            if (job.Call.Program.Needs & OpNeedsNeighbors) {
                neighbors[0] = point(center + float2(1.0f, 0.0f));
                neighbors[1] = point(center + float2(0.0f, 1.0f));
                p.Neighbors = neighbors;
            }
            OpRun(programs, b, job.Call.Program, p, out);
            components = job.Components;
        }
    }
    OpWriteTexel(b, job.Output, i, job.Stride, out, components);
}

// The texture coordinates of a position on the grid, in texels from its top left.
inline float2 OpGridCoordinates(constant OpGridPushConstants &pc, float2 at) { return BakeOrigin(pc.Tile) + float2(at.x / float(pc.Width), 1.0f - at.y / float(pc.Height)); }
// Use center coordinates and sample neighboring texels along each axis.
kernel void OpGridDriver(
    uint i [[thread_position_in_grid]],
    device const BindlessSet &b [[buffer(BufferIndex_Bindless)]],
    constant OpGridPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    OpPrograms programs [[buffer(BufferIndex_Programs)]]
) {
    const uint columns = pc.Width + 2u * pc.Apron;
    if (i >= columns * (pc.Height + 2u * pc.Apron)) return;
    const float2 at = float2(i % columns, i / columns) + 0.5f - float(pc.Apron);
    OpPoint p;
    p.Texcoord = OpGridCoordinates(pc, at);
    p.Baked = GridCoordinates;
    p.Attributes = reinterpret_cast<device const OpAttributeRef *>(OpWords(b, pc.Program.Attributes));
    OpStart(p, b, pc.Program, pc.Frame, pc.Time);
    OpPoint neighbors[2];
    if (pc.Program.Needs & OpNeedsNeighbors) {
        for (uint axis = 0u; axis < 2u; ++axis) {
            neighbors[axis] = p;
            neighbors[axis].Texcoord = OpGridCoordinates(pc, at + float2(axis == 0u, axis == 1u));
        }
        p.Neighbors = neighbors;
    }
    uint out[OpMaxOutputWords];
    OpRun(programs, b, pc.Program, p, out);
    OpWriteTexel(b, pc.Output, i, pc.Stride, out, pc.Components);
}

kernel void OpVoxelsDriver(
    uint i [[thread_position_in_grid]],
    device const BindlessSet &b [[buffer(BufferIndex_Bindless)]],
    constant OpVoxelsPushConstants &pc [[buffer(BufferIndex_PushConstants)]],
    OpPrograms programs [[buffer(BufferIndex_Programs)]]
) {
    const uint voxels = pc.BrickCount << 3u * VolumeBrickLog2, tile = i - voxels;
    if (i >= voxels + pc.TileCount) return;
    float3 at;
    if (i < voxels) {
        at = float3(CoordAt(OpWords(b, pc.Corners), i >> 3u * VolumeBrickLog2) + BrickVoxel(i));
    } else {
        const VolumeTile cube = reinterpret_cast<device const VolumeTile *>(OpWords(b, pc.Cubes))[tile];
        at = float3(int3(cube.Origin)) + .5f * float(cube.Side - 1u);
    }
    uint4 grids[OpMaxGrids];
    device const VolumeRead *reads = reinterpret_cast<device const VolumeRead *>(OpWords(b, pc.Reads));
    for (uint a = 0u; a < pc.Attributes; ++a) {
        const VolumeRead read = reads[a];
        grids[a] = uint4(0u);
        if (read.Grid == InvalidOffset) continue;
        const VoxelGrid grid = VoxelGrid::Make(b, pc.Store, read.Grid);
        const float3 p = TransformPoint(read.GridFromPoint, at), nearest = rint(p);
        const float3 value = TransformVector(read.Vectors, all(p == nearest) ? grid.Centered(int3(nearest)) : grid.Filtered(p));
        grids[a] = uint4(as_type<uint3>(value), grid.Integral() ? grid.Integer(int3(nearest)) : uint(int(value.x)));
    }
    OpPoint p;
    OpStart(p, b, pc.Program, pc.Frame, pc.Time);
    p.Position = TransformPoint(pc.ObjectFromVoxel, at);
    p.Grids = grids;
    p.GridMask = ~pc.Missing;
    uint out[OpMaxOutputWords];
    OpRun(programs, b, pc.Program, p, out);
    device uint *output = BindlessBufferMutable(uint, b, pc.Output);
    for (uint k = 0u; k < VolumePartCount; ++k) {
        if (pc.Bricks[k] == InvalidOffset) continue;
        const uint3 value(out[3u * k], out[3u * k + 1u], out[3u * k + 2u]);
        if (i < voxels) StoreVoxel(output + pc.Bricks[k], pc.Type, pc.Half, i, value);
        else reinterpret_cast<device packed_uint3 *>(output + pc.Tiles[k])[tile] = packed_uint3(value);
    }
}
