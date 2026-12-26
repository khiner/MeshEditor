#include "BlockScan.metal"
#include "RayRandom.h"
#include "TRSUtils.metal"
#include "VoxelGrid.h"
#include "gpu/VolumeConvert.h"

template<typename Constants> inline bool Inside(constant Constants &pc, float value) { return pc.Below ? value < pc.Threshold : value > pc.Threshold; }

// A threadgroup of 512 threads covers a block.
constant uint BlockSimdGroups = 16u;
inline uint BlockScan(uint value, uint lane, threadgroup uint *sums) { return ThreadgroupExclusiveScan<BlockSimdGroups>(value, lane, lane & 31u, lane >> 5u, sums); }
inline int3 BlockVoxel(device const uint *words, uint blocks, uint i) { return CoordAt(words + blocks, i >> 9u) + BrickVoxel(i); }

// One threadgroup per block.
kernel void SurfaceCubes(uint i [[thread_position_in_grid]], device const BindlessSet &b [[buffer(BufferIndex_Bindless)]], constant SurfacePushConstants &pc [[buffer(BufferIndex_PushConstants)]]) {
    device uint *words = BindlessBufferMutable(uint, b, pc.Scratch);
    const VoxelGrid grid = VoxelGrid::Make(b, pc.Store, pc.Grid);
    const uint block = i >> 9u, lane = i & 511u;
    const int3 first = CoordAt(words + pc.Blocks, block), cube = BrickVoxel(i);
    // The cubes of a block have 9³ corners.
    threadgroup bool inside[729];
    const auto load = [&](int3 v) { inside[81 * v.x + 9 * v.y + v.z] = Inside(pc, grid.Stored(first + v).x); };
    load(cube);
    if (lane < 81u) load({8, int(lane / 9u), int(lane % 9u)});
    else if (lane < 153u) load({int((lane - 81u) / 9u), 8, int((lane - 81u) % 9u)});
    else if (lane < 217u) load({int((lane - 153u) >> 3u), int((lane - 153u) & 7u), 8});
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sides = 0u;
    for (uint c = 0u; c < 8u; ++c) {
        const int3 v = cube + CubeCorner(c);
        sides |= uint(inside[81 * v.x + 9 * v.y + v.z]) << c;
    }
    // Two adjacent cubes whose shared face has four edges of one vertex in both would join four quads at one edge.
    // Take the other way to connect that face in both, which has two vertices.
    device const uint *cases = words + pc.Cases;
    uint shape = sides;
    if (const uint face = cases[sides] >> SurfaceFaceShift; face != SurfaceNoFace) {
        int3 beside = first + cube;
        beside[face >> 1u] += face & 1u ? 1 : -1;
        uint other = 0u;
        for (uint c = 0u; c < 8u; ++c) other |= uint(Inside(pc, grid.Stored(beside + CubeCorner(c)).x)) << c;
        if (cases[other] >> SurfaceFaceShift != SurfaceNoFace) shape ^= 255u;
    }
    const bool corner = sides & 1u;
    const uint vertices = cases[shape] >> SurfaceVertexCountShift & 7u;
    const uint quads = uint(corner != bool(sides & 2u)) + uint(corner != bool(sides & 4u)) + uint(corner != bool(sides & 16u));
    threadgroup uint vertex_sums[BlockSimdGroups + 1u], quad_sums[BlockSimdGroups + 1u];
    const uint first_vertex = BlockScan(vertices, lane, vertex_sums), first_quad = BlockScan(quads, lane, quad_sums);
    words[pc.Cubes + i] = first_vertex | shape << 12u | uint(corner) << 20u | first_quad << 21u;
    if (lane == 0u) {
        words[pc.VertexCounts + block] = vertex_sums[BlockSimdGroups];
        words[pc.QuadCounts + block] = quad_sums[BlockSimdGroups];
    }
}

kernel void SurfaceEmit(uint i [[thread_position_in_grid]], device const BindlessSet &b [[buffer(BufferIndex_Bindless)]], constant SurfacePushConstants &pc [[buffer(BufferIndex_PushConstants)]]) {
    device uint *words = BindlessBufferMutable(uint, b, pc.Scratch);
    device const uint *cases = words + pc.Cases;
    const uint word = words[pc.Cubes + i], shape = word >> 12u & 255u;
    const uint edges = cases[shape], vertices = edges >> SurfaceVertexCountShift & 7u;
    if (vertices == 0u) return;
    const VoxelGrid grid = VoxelGrid::Make(b, pc.Store, pc.Grid);
    const uint block = i >> 9u;
    const int3 cube = BlockVoxel(words, pc.Blocks, i);
    const auto crossed = [&](uint corner, uint axis) { return ((shape >> corner ^ shape >> (corner | 1u << axis)) & 1u) != 0u; };
    const auto corner_of = [](uint axis, uint k) { return (k & 1u) << (axis + 1u) % 3u | (k >> 1u) << (axis + 2u) % 3u; };

    // Put each vertex at the mean of the points where its edges cross the threshold.
    float values[8];
    for (uint c = 0u; c < 8u; ++c) values[c] = grid.Stored(cube + CubeCorner(c)).x;
    float4 sums[4] = {float4(0), float4(0), float4(0), float4(0)};
    for (uint axis = 0u; axis < 3u; ++axis) {
        for (uint k = 0u; k < 4u; ++k) {
            const uint corner = corner_of(axis, k);
            if (!crossed(corner, axis)) continue;
            const float from = values[corner], to = values[corner | 1u << axis];
            float3 at = float3(CubeCorner(corner));
            // Fast division gives zero for divisors above 2^126, and the background can be the lowest float.
            at[axis] = saturate(precise::divide(pc.Threshold - from, to - from));
            sums[edges >> 2u * (4u * axis + k) & 3u] += float4(at, 1.f);
        }
    }
    device packed_float3 *positions = reinterpret_cast<device packed_float3 *>(words + pc.Positions) + words[pc.VertexCounts + block] + (word & 4095u);
    for (uint v = 0u; v < vertices; ++v) positions[v] = packed_float3(TransformPoint(pc.ObjectFromVoxel, float3(cube) + sums[v].xyz / sums[v].w));

    // Join the vertices of the four cubes around each crossed edge at the first corner.
    device uint *corners = words + pc.Corners + 4u * (words[pc.QuadCounts + block] + (word >> 21u));
    for (uint axis = 0u; axis < 3u; ++axis) {
        if (!crossed(0u, axis)) continue;
        uint quad[4];
        for (uint q = 0u; q < 4u; ++q) {
            const uint k = q ^ q >> 1u; // Around the edge
            const int3 at = cube - CubeCorner(corner_of(axis, k)), brick = at >> VolumeBrickLog2;
            const uint3 v = uint3(at) & 7u;
            const uint block_of = words[pc.Children + (words[pc.Nodes + grid.Node(brick >> VolumeNodeLog2Bricks)] << 12u) + BoxIndex(uint3(brick) & 15u, uint3(16u))];
            const uint cube_word = words[pc.Cubes + (block_of << 9u | v.x << 6u | v.y << 3u | v.z)];
            quad[q] = words[pc.VertexCounts + block_of] + (cube_word & 4095u) + (cases[cube_word >> 12u & 255u] >> 2u * (4u * axis + k) & 3u);
        }
        // A quad faces away from the inside.
        const bool forward = ((word >> 20u & 1u) != 0u) != (pc.Flip != 0u);
        for (uint q = 0u; q < 4u; ++q) corners[q] = quad[forward ? q : 3u - q];
        corners += 4;
    }
}

struct Scatter {
    VoxelGrid Grid;
    device uint *Words;
    constant ScatterPushConstants &Pc;

    int3 Voxel(uint i) const { return BlockVoxel(Words, Pc.Blocks, i); }
    float3 LatticePoint(uint i) const {
        return float3(Pc.LatticeFirst) + Pc.Spacing * float3(BoxPlace(i, uint3(Pc.LatticeCount)));
    }
    uint Start(uint i) const {
        const int3 v = Voxel(i);
        return RayHash(uint(v.x) ^ RayHash(uint(v.y) ^ RayHash(uint(v.z) ^ RayHash(Pc.Seed))));
    }
    uint Count(uint i, thread uint &state) const {
        if (Pc.LatticeCount.x) {
            if (i >= Pc.LatticeCount.x * Pc.LatticeCount.y * Pc.LatticeCount.z) return 0u;
            return uint(Inside(Pc, Grid.Filtered(TransformPoint(Pc.VoxelFromObject, LatticePoint(i))).x));
        }
        const float value = Grid.Stored(Voxel(i)).x, density = Pc.Below ? float(value < 0.f) : max(value, 0.f);
        return uint(min(floor(density * Pc.PointsPerVoxel + RayRandom(state)), 1048576.f)); // Block sums fit in 32 bits
    }
};
inline Scatter MakeScatter(device const BindlessSet &b, constant ScatterPushConstants &pc) { return {VoxelGrid::Make(b, pc.Store, pc.Grid), BindlessBufferMutable(uint, b, pc.Scratch), pc}; }

// Count the points of each block, and then write them at the block's offset. One threadgroup per block.
kernel void ScatterPoints(uint i [[thread_position_in_grid]], device const BindlessSet &b [[buffer(BufferIndex_Bindless)]], constant ScatterPushConstants &pc [[buffer(BufferIndex_PushConstants)]]) {
    const Scatter scatter = MakeScatter(b, pc);
    uint state = pc.LatticeCount.x ? 0u : scatter.Start(i);
    const uint count = scatter.Count(i, state);
    threadgroup uint sums[BlockSimdGroups + 1u];
    const uint rank = BlockScan(count, i & 511u, sums);
    device uint &block = scatter.Words[pc.Counts + (i >> 9u)];
    if (!pc.Positions) {
        if ((i & 511u) == 0u) block = sums[BlockSimdGroups];
        return;
    }
    device packed_float3 *positions = reinterpret_cast<device packed_float3 *>(scatter.Words + pc.Positions) + block + rank;
    if (pc.LatticeCount.x) {
        if (count) positions[0] = packed_float3(scatter.LatticePoint(i));
        return;
    }
    for (uint k = 0u; k < count; ++k) {
        const float x = RayRandom(state), y = RayRandom(state), z = RayRandom(state);
        positions[k] = packed_float3(TransformPoint(pc.ObjectFromVoxel, float3(scatter.Voxel(i)) + float3(x, y, z) - .5f));
    }
}
