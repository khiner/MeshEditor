// While other programs used the GPU, EditVoxels' call of EditAt left some voxels unwritten, or the command did not end (macOS 27.2, M5 Ultra).
// Inline every function of this library.
#pragma clang attribute push(__attribute__((always_inline)), apply_to = function)
#include "OpCall.metal"
#include "TRSUtils.metal"
#include "VoxelGrid.h"
#include "gpu/VolumeEdit.h"

// The words of a grid's value at a point. Integers and booleans come from the nearest voxel.
inline uint3 SampleWords(VoxelGrid grid, constant VolumeRead &read, float3 p) {
    p = TransformPoint(read.GridFromPoint, p);
    if (grid.Integral()) return uint3(grid.Integer(int3(rint(p))));
    return as_type<uint3>(TransformVector(read.Vectors, grid.Filtered(p)));
}

inline float3 VelocityAt(VoxelGrid grid, constant VoxelEditPushConstants &pc, float3 p) {
    return TransformVector(pc.Other.Vectors, grid.Filtered(TransformPoint(pc.Other.GridFromPoint, p)));
}
// Follow the velocity from a point with the fourth-order Runge-Kutta method.
inline float3 Follow(VoxelGrid grid, constant VoxelEditPushConstants &pc, float3 p) {
    const float h = pc.Step;
    for (uint s = 0u; s < pc.Steps; ++s) {
        const float3 a = VelocityAt(grid, pc, p), b = VelocityAt(grid, pc, p + .5f * h * a), c = VelocityAt(grid, pc, p + .5f * h * b), d = VelocityAt(grid, pc, p + h * c);
        p += h / 6.f * (a + 2.f * b + 2.f * c + d);
    }
    return p;
}

inline int3 AxisOf(uint axis) { return int3(axis == 0u, axis == 1u, axis == 2u); }
inline float3 AverageAround(VoxelGrid grid, constant VoxelEditPushConstants &pc, int3 voxel) {
    const uint3 count = uint3(pc.Samples);
    float3 sum(0);
    for (uint x = 0u; x < count.x; ++x)
        for (uint y = 0u; y < count.y; ++y)
            for (uint z = 0u; z < count.z; ++z) sum += grid.Filtered(TransformPoint(pc.Read.GridFromPoint, float3(voxel) + (float3(x, y, z) + .5f) / float3(count) - .5f));
    return sum / float(count.x * count.y * count.z);
}
inline float3 SmoothAlong(VoxelGrid grid, constant VoxelEditPushConstants &pc, int3 voxel) {
    const int3 axis = AxisOf(pc.Axis);
    float3 sum = grid.Stored(voxel);
    float total = 1.f;
    for (int k = 1; float(k) <= pc.Radius; ++k) {
        const float x = float(k) / pc.Radius, weight = exp(-4.5f * x * x);
        sum += weight * (grid.Stored(voxel - k * axis) + grid.Stored(voxel + k * axis));
        total += 2.f * weight;
    }
    return sum / total;
}
inline float3 Differentiate(VoxelGrid grid, constant VoxelEditPushConstants &pc, int3 voxel) {
    const float3x3 voxel_from_object = pc.VoxelFromObject.Linear.Unpack();
    // Differences of unit vectors follow from the vectors in object space. Others transform like the vectors.
    const auto stored = [&](int3 at) { return pc.Read.Vectors.Change == VectorChange::Normalize ? TransformVector(pc.Read.Vectors, grid.Centered(at)) : grid.Centered(at); };
    const float3x3 object_from_difference = pc.Read.Vectors.Change == VectorChange::Transform ? pc.Read.Vectors.Matrix.Linear.Unpack() : float3x3(1.f);
    if (pc.Derivative == VolumeDerivative::Laplacian) {
        const float3x3 weights = voxel_from_object * transpose(voxel_from_object);
        const float3 center = stored(voxel);
        float3 sum(0);
        for (uint i = 0u; i < 3u; ++i) {
            const int3 a = AxisOf(i);
            sum += weights[i][i] * (stored(voxel + a) - 2.f * center + stored(voxel - a));
            for (uint j = 0u; j < i; ++j) {
                const int3 c = AxisOf(j);
                if (weights[i][j] != 0.f) sum += .5f * weights[i][j] * (stored(voxel + a + c) - stored(voxel + a - c) - stored(voxel - a + c) + stored(voxel - a - c));
            }
        }
        return object_from_difference * sum;
    }
    // The derivatives along the axes of the voxels, and then of object space.
    float3x3 along;
    for (uint i = 0u; i < 3u; ++i) {
        const float3 above = stored(voxel + AxisOf(i));
        along[i] = .5f * (above - stored(voxel - AxisOf(i)));
        if (grid.Grid->Staggered) along[i][i] = grid.Stored(voxel + AxisOf(i))[i] - grid.Stored(voxel)[i];
    }
    if (pc.Derivative == VolumeDerivative::Gradient) return float3(along[0].x, along[1].x, along[2].x) * voxel_from_object;
    const float3x3 d = object_from_difference * along * voxel_from_object;
    return pc.Derivative == VolumeDerivative::Divergence ? float3(d[0].x + d[1].y + d[2].z) : float3(d[1].z - d[2].y, d[2].x - d[0].z, d[0].y - d[1].x);
}

// Three words of scratch, with those of a number in every component.
inline uint3 WordsAt(device const uint *words, constant VoxelEditPushConstants &pc, uint offset) {
    const uint3 value = uint3(words[offset], words[offset + 1u], words[offset + 2u]);
    return AttributeComponents(pc.Type) == 1u ? value.xxx : value;
}

// The words of the edit's value at a voxel, which is number `i` among the voxels and then the tiles.
inline uint3 EditAt(device const BindlessSet &b, constant VoxelEditPushConstants &pc, int3 voxel, uint i) {
    device const uint *words = BindlessBuffer(uint, b, pc.Scratch);
    if (pc.Edit == VoxelEdit::Field) return LoadVoxel(words + pc.Bricks, pc.Type, pc.Half, i);
    if (pc.Edit == VoxelEdit::Constant) return WordsAt(words, pc, pc.Positions);
    const VoxelGrid grid = VoxelGrid::Make(b, pc.Store, pc.Read.Grid);
    const uint3 background = WordsAt(words, pc, pc.Background);
    const auto stored = [&] { return grid.Integral() ? uint3(grid.Integer(voxel)) : as_type<uint3>(grid.Stored(voxel)); };
    switch (pc.Edit) {
        case VoxelEdit::Sample: {
            if (pc.Positions != InvalidOffset) return SampleWords(grid, pc.Read, float3(reinterpret_cast<device const packed_float3 *>(words + pc.Positions)[i]));
            return grid.Integral() ? SampleWords(grid, pc.Read, float3(voxel)) : as_type<uint3>(TransformVector(pc.Read.Vectors, AverageAround(grid, pc, voxel)));
        }
        case VoxelEdit::Smooth: return as_type<uint3>(SmoothAlong(grid, pc, voxel));
        case VoxelEdit::Clip: {
            const float3 p = TransformPoint(pc.ObjectFromVoxel, float3(voxel)), outside = max(float3(pc.Min) - p, p - float3(pc.Max));
            const float furthest = max3(outside.x, outside.y, outside.z);
            if (pc.LevelSet) {
                const float d = pc.DistanceScale * (length(max(outside, 0.f)) + min(furthest, 0.f));
                return as_type<uint3>(min(max(grid.Stored(voxel), pc.Invert ? -d : d), as_type<float3>(background)));
            }
            return furthest <= 0.f != bool(pc.Invert) ? stored() : background;
        }
        case VoxelEdit::Deactivate: {
            const float3 middle = grid.Integral() ? float3(int3(background)) : as_type<float3>(background);
            return all(abs(grid.Stored(voxel) - middle) <= pc.Tolerance) ? background : stored();
        }
        case VoxelEdit::Combine: {
            const VoxelGrid other = VoxelGrid::Make(b, pc.Store, pc.Other.Grid);
            const float3 a = TransformVector(pc.Read.Vectors, pc.Faces ? grid.Stored(voxel) : grid.Centered(voxel));
            const float3 c = TransformVector(pc.Other.Vectors, pc.Faces ? other.Stored(voxel) : other.Filtered(TransformPoint(pc.Other.GridFromPoint, float3(voxel))));
            return as_type<uint3>(float3(CombineValues(pc.Operation, a.x, c.x), CombineValues(pc.Operation, a.y, c.y), CombineValues(pc.Operation, a.z, c.z)));
        }
        case VoxelEdit::Differentiate: return as_type<uint3>(Differentiate(grid, pc, voxel));
        default: return as_type<uint3>(grid.Filtered(TransformPoint(pc.Read.GridFromPoint, Follow(VoxelGrid::Make(b, pc.Store, pc.Other.Grid), pc, TransformPoint(pc.ObjectFromVoxel, float3(voxel))))));
    }
    return uint3(0u);
}

#define EDIT_ARGS uint i [[thread_position_in_grid]], device const BindlessSet &b [[buffer(BufferIndex_Bindless)]], constant VoxelEditPushConstants &pc [[buffer(BufferIndex_PushConstants)]]

// One threadgroup per brick, and then the tiles.
kernel void EditVoxels(EDIT_ARGS) {
    device uint *words = BindlessBufferMutable(uint, b, pc.Scratch);
    const uint voxels = pc.BrickCount << 9u;
    const bool tile = i >= voxels;
    const auto kept = [&](uint3 v) { return pc.Half ? as_type<uint3>(float3(half3(ClampHalf(as_type<float3>(v))))) : v; };
    const uint3 background = kept(WordsAt(words, pc, pc.Background));
    const float3 band = as_type<float3>(background);
    const bool held = tile || pc.Every || words[pc.Active + (i >> 5u)] >> (i & 31u) & 1u;
    const int3 voxel = tile ? CoordAt(words + pc.Corners, pc.BrickCount + i - voxels) : CoordAt(words + pc.Corners, i >> 9u) + BrickVoxel(i);
    uint3 value = held ? EditAt(b, pc, voxel, i) : background;
    if (tile) {
        reinterpret_cast<device packed_uint3 *>(words + pc.Tiles)[i - voxels] = packed_uint3(value);
        return;
    }
    value = kept(value);
    if (pc.LevelSet) value = as_type<uint3>(clamp(as_type<float3>(value), -band, band));
    StoreVoxel(words + pc.Bricks, pc.Type, pc.Half, i, value);
    if (!pc.ByValue) return;
    const bool integral = pc.Type == AttributeType::Bool || pc.Type == AttributeType::Int;
    StoreBit(words + pc.Active, i, pc.LevelSet ? abs(as_type<float>(value.x)) < band.x : integral ? value.x != background.x :
                                                                                                    any(as_type<float3>(value) != band));
}

kernel void MovePoints(EDIT_ARGS) {
    device packed_float3 *points = reinterpret_cast<device packed_float3 *>(BindlessBufferMutable(uint, b, pc.Scratch) + pc.Positions);
    points[i] = packed_float3(Follow(VoxelGrid::Make(b, pc.Store, pc.Other.Grid), pc, float3(points[i])));
}

kernel void SampleElements(JOB_TABLE_ARGS(SampleElementsJob)) {
    JOB_THREAD(job, i);
    const DomainElement e = ElementAt(b, job.Blocks, i);
    if (!e.Live) return;
    const float3 p = as_type<float3>(ReadNamedAttribute(b, job.Positions, AttributeType::Vec3, e.Handle).xyz);
    WriteNamedAttribute(b, job.Output, job.Type, e.Handle, uint4(SampleWords(VoxelGrid::Make(b, job.Store, job.Read.Grid), job.Read, p), 0u));
}
#pragma clang attribute pop
