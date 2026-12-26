#pragma once
#include "Bindless.metal"
#include "gpu/VolumeDraw.h"
#include "gpu/VolumeGrid.h"

// The coordinate in the words that `i` others precede.
__attribute__((always_inline)) inline int3 CoordAt(device const uint *words, uint i) { return int3(reinterpret_cast<device const packed_int3 *>(words)[i]); }
// The voxel with this index in a brick, and the offsets of a cube's corner.
__attribute__((always_inline)) inline int3 BrickVoxel(uint i) { return int3(uint3(i >> 6u, i >> 3u, i) & 7u); }
__attribute__((always_inline)) inline int3 CubeCorner(uint corner) { return int3(uint3(corner, corner >> 1u, corner >> 2u) & 1u); }
// The place of an item in a box that stores them by x, then y, then z, and the item at a place.
inline uint3 BoxPlace(uint i, uint3 count) { return {i % count.x, i / count.x % count.y, i / (count.x * count.y)}; }
inline uint BoxIndex(uint3 at, uint3 count) { return at.x + count.x * (at.y + count.y * at.z); }

// Store a bit per voxel. The threads of a SIMD group have 32 consecutive voxels.
inline void StoreBit(device uint *bits, uint i, bool bit) {
    const uint word = uint((simd_vote::vote_t)simd_ballot(bit));
    if (simd_is_first()) bits[i >> 5u] = word;
}
// The words of voxel `i` of some bricks, with those of a number in every component.
__attribute__((always_inline)) inline uint3 LoadVoxel(device const uint *bricks, AttributeType type, bool is_half, uint i) {
    if (type == AttributeType::Bool) return uint3(bricks[i >> 5u] >> (i & 31u) & 1u);
    const uint3 at = type == AttributeType::Vec3 ? 3u * i + uint3(0, 1, 2) : uint3(i);
    if (!is_half) return uint3(bricks[at.x], bricks[at.y], bricks[at.z]);
    device const half *halves = reinterpret_cast<device const half *>(bricks);
    return as_type<uint3>(float3(halves[at.x], halves[at.y], halves[at.z]));
}
inline float3 ClampHalf(float3 v) { return clamp(v, float(-HALF_MAX), float(HALF_MAX)); }
inline void StoreVoxel(device uint *bricks, AttributeType type, bool is_half, uint i, uint3 value) {
    if (type == AttributeType::Bool) return StoreBit(bricks, i, value.x != 0u);
    const uint n = AttributeComponents(type);
    const half3 halves = half3(ClampHalf(as_type<float3>(value)));
    for (uint c = 0u; c < n; ++c) {
        if (is_half) reinterpret_cast<device half *>(bricks)[n * i + c] = halves[c];
        else bricks[n * i + c] = value[c];
    }
}

// A finite stand-in for infinity, which fast math drops.
constant float VolumeFar = 1e30f;
constant uint VolumeNodeLog2Bricks = VolumeNodeLog2 - VolumeBrickLog2;

// The distance along `direction` from a point in a cube to the cube's boundary.
inline float LeaveCube(float3 p, float3 direction, float3 corner, float side) {
    const float3 edge = corner + select(float3(0), float3(side), direction > 0.f);
    const float3 t = select((edge - p) / direction, float3(VolumeFar), direction == 0.f);
    return max(min3(t.x, t.y, t.z), 0.f);
}

inline float3 InverseDirection(float3 direction) { return 1.f / select(direction, float3(1e-20f), abs(direction) < 1e-20f); }
inline float2 CrossSlabs(float3 origin, float3 inverse, float3 lo, float3 hi) {
    const float3 a = (lo - origin) * inverse, b = (hi - origin) * inverse;
    const float3 near = min(a, b), far = max(a, b);
    return {max3(near.x, near.y, near.z), min3(far.x, far.y, far.z)};
}
inline float2 CrossBox(float3 origin, float3 direction, float3 lo, float3 hi) { return CrossSlabs(origin, InverseDirection(direction), lo, hi); }

inline float3 TransformVector(VectorTransform t, float3 v) {
    if (t.Change == VectorChange::None) return v;
    const float3 out = t.Matrix.Linear.Unpack() * v + float3(t.Matrix.P);
    return t.Change == VectorChange::Normalize && any(out != 0.f) ? normalize(out) : out;
}

// `Leave` is the distance through a cube without values, or zero, and `Peak` the largest magnitude that reads nearby can reach.
struct VoxelRead {
    float3 Value;
    float Leave, Peak;
};

struct VoxelGrid {
    device const uint *Index, *Values;
    device const VolumeLattice *Lattice;
    device const VolumeGrid *Grid;

    __attribute__((always_inline)) static VoxelGrid Make(device const BindlessSet &b, VolumeBuffers store, uint grid) {
        device const VolumeGrid *record = &BindlessBuffer(VolumeGrid, b, store.Grids)[grid];
        return {BindlessBuffer(uint, b, store.Index), BindlessBuffer(uint, b, store.Values), &BindlessBuffer(VolumeLattice, b, store.Lattices)[record->Lattice], record};
    }

    __attribute__((always_inline)) uint Node(int3 node) const {
        const uint3 n = uint3(node - int3(Lattice->FirstNode)), count = uint3(Lattice->NodeCount);
        return any(n >= count) ? InvalidOffset : BoxIndex(n, count);
    }
    // The entry of a brick or of its whole node, and the side in voxels of the cube it covers.
    __attribute__((always_inline)) uint Entry(int3 brick, thread uint &side) const {
        side = 1u << VolumeNodeLog2;
        const uint node = Node(brick >> VolumeNodeLog2Bricks);
        if (node == InvalidOffset) return VolumeEmpty;
        const uint entry = Index[Lattice->Nodes + node];
        if (entry & VolumeTileBit) return entry;
        side = 1u << VolumeBrickLog2;
        return Index[entry + BoxIndex(uint3(brick) & 15u, uint3(16u))];
    }
    // The value's element in Words.
    __attribute__((always_inline)) uint Element(uint entry, int3 voxel) const {
        const uint3 v = uint3(voxel) & 7u;
        return entry & VolumeTileBit ? entry & ~VolumeTileBit : entry << 9u | v.x << 6u | v.y << 3u | v.z;
    }
    __attribute__((always_inline)) device const uint *Words(uint entry) const { return Values + (entry & VolumeTileBit ? Grid->Tiles : Grid->Bricks); }
    __attribute__((always_inline)) bool Integral() const { return Grid->Type == AttributeType::Bool || Grid->Type == AttributeType::Int; }
    // The words of a voxel with storage. Tiles store a word per component.
    __attribute__((always_inline)) uint3 Load(uint entry, int3 voxel) const {
        const bool tile = (entry & VolumeTileBit) != 0u;
        return LoadVoxel(Words(entry), tile && Grid->Type == AttributeType::Bool ? AttributeType::Int : Grid->Type, Grid->Half && !tile, Element(entry, voxel));
    }
    // Voxels without storage read as zero.
    __attribute__((always_inline)) float3 Value(uint entry, int3 voxel) const {
        if (entry >= VolumeBorder) return float3(0);
        const uint3 words = Load(entry, voxel);
        return Integral() ? float3(as_type<int3>(words)) : as_type<float3>(words);
    }
    // The distance along `direction` from `p` through a cube without values, or zero, and the entry of the brick at `p`.
    __attribute__((always_inline)) float Clear(float3 p, float3 direction, thread uint &entry) const {
        const int3 brick = int3(floor(p)) >> VolumeBrickLog2;
        uint side;
        entry = Entry(brick, side);
        const bool empty = entry == VolumeEmpty || (!(entry & VolumeTileBit) && reinterpret_cast<device const float *>(Values + Grid->Maxima)[entry] == 0.f);
        return empty ? LeaveCube(p, direction, float3((brick << VolumeBrickLog2) & ~int3(int(side) - 1)), float(side)) : 0.f;
    }
    // Read one of the eight voxels around `p`, chosen by `random` with its trilinear weight.
    __attribute__((always_inline)) VoxelRead Read(float3 p, float3 direction, float3 random) const {
        const int3 brick = int3(floor(p)) >> VolumeBrickLog2;
        uint entry;
        const float leave = Clear(p, direction, entry);
        if (leave > 0.f || entry == VolumeEmpty) return {float3(0), leave, 0.f};
        const int3 voxel = int3(floor(p + random));
        uint side;
        const uint read = any(voxel >> VolumeBrickLog2 != brick) ? Entry(voxel >> VolumeBrickLog2, side) : entry;
        const float3 value = Value(read, voxel), size = abs(value);
        return {value, 0.f, entry & VolumeTileBit ? max3(size.x, size.y, size.z) : reinterpret_cast<device const float *>(Values + Grid->Maxima)[entry]};
    }

    // Voxels without storage have the grid's background value.
    __attribute__((always_inline)) float3 Stored(int3 voxel) const {
        uint side;
        const uint entry = Entry(voxel >> VolumeBrickLog2, side);
        return entry >= VolumeBorder ? float3(Grid->Background) : Value(entry, voxel);
    }
    __attribute__((always_inline)) uint Integer(int3 voxel) const {
        uint side;
        const uint entry = Entry(voxel >> VolumeBrickLog2, side);
        return entry >= VolumeBorder ? uint(int(Grid->Background.x)) : Load(entry, voxel).x;
    }
    // Filter the stored values of the eight voxels around `p`.
    __attribute__((always_inline)) float3 Filter(float3 p) const {
        const int3 first = int3(floor(p));
        const float3 above = p - float3(first);
        float3 sum(0);
        for (uint c = 0; c < 8u; ++c) {
            const int3 corner = CubeCorner(c);
            const float3 w = select(1.f - above, above, corner != 0);
            const float weight = w.x * w.y * w.z;
            if (weight == 0.f) continue;
            sum += weight * Stored(first + corner);
        }
        return sum;
    }
    // The value at `p`, where the components of a staggered vector are read from different places.
    __attribute__((always_inline)) float3 Filtered(float3 p) const {
        const bool staggered = Grid->Staggered;
        float3 out(0);
        for (uint a = 0; a < (staggered ? 3u : 1u); ++a) {
            const float3 value = Filter(p + select(float3(0), float3(.5f), staggered && uint3(0, 1, 2) == a));
            if (staggered) out[a] = value[a];
            else out = value;
        }
        return out;
    }
    __attribute__((always_inline)) float3 Centered(int3 voxel) const { return Grid->Staggered ? Filtered(float3(voxel)) : Stored(voxel); }

    __attribute__((always_inline)) device const VolumeTile *Tiles() const { return reinterpret_cast<device const VolumeTile *>(Index + Lattice->Tiles); }
    // The light cell that holds a voxel, or InvalidOffset where the grid has no values.
    // `cube` is the minimum voxel and side of the cell, or of a cube without values.
    __attribute__((always_inline)) uint Cell(int3 voxel, uint log2, thread int4 &cube) const {
        cube = int4(voxel >> log2 << log2, 1 << log2);
        if (log2 > VolumeBrickLog2) {
            const uint node = Node(voxel >> VolumeNodeLog2), k = VolumeNodeLog2 - log2;
            if (node == InvalidOffset || Index[Lattice->Nodes + node] == VolumeEmpty) {
                cube = int4(voxel >> VolumeNodeLog2 << VolumeNodeLog2, 1 << VolumeNodeLog2);
                return InvalidOffset;
            }
            const uint3 c = (uint3(voxel) & 127u) >> log2;
            return node << 3u * k | c.x | c.y << k | c.z << 2u * k;
        }
        uint side;
        const uint entry = Entry(voxel >> VolumeBrickLog2, side);
        if (entry >= VolumeBorder) {
            cube = int4(voxel & ~int3(int(side) - 1), side);
            return InvalidOffset;
        }
        const uint k = VolumeBrickLog2 - log2;
        uint block = entry;
        if (entry & VolumeTileBit) {
            const uint tile = entry & ~VolumeTileBit;
            block = Lattice->BrickCount + tile;
            if (tile >= Lattice->BrickTiles) {
                const VolumeTile large = Tiles()[tile];
                const uint cell_log2 = ctz(large.Side) - VolumeTileCellsLog2;
                const uint3 c = uint3(voxel - int3(large.Origin)) >> cell_log2;
                cube = int4(int3(large.Origin) + int3(c << cell_log2), 1 << cell_log2);
                return ((Lattice->BrickCount + Lattice->BrickTiles) << 3u * k) + (tile - Lattice->BrickTiles) * VolumeTileCells + (c.x | c.y << VolumeTileCellsLog2 | c.z << 2u * VolumeTileCellsLog2);
            }
        }
        const uint3 c = (uint3(voxel) & 7u) >> log2;
        return block << 3u * k | c.x | c.y << k | c.z << 2u * k;
    }
    // The minimum voxel and side of a light cell.
    __attribute__((always_inline)) int4 CellCube(uint cell, uint log2) const {
        const auto split = [](uint c, uint k) { return int3(uint3(c, c >> k, c >> 2u * k) & ((1u << k) - 1u)); };
        if (log2 > VolumeBrickLog2) {
            const uint k = VolumeNodeLog2 - log2, node = cell >> 3u * k;
            return int4(((int3(Lattice->FirstNode) + int3(BoxPlace(node, uint3(Lattice->NodeCount)))) << VolumeNodeLog2) + (split(cell, k) << log2), 1 << log2);
        }
        const uint k = VolumeBrickLog2 - log2, blocks = Lattice->BrickCount + Lattice->BrickTiles, block = cell >> 3u * k;
        if (block < Lattice->BrickCount) return int4(CoordAt(Index + Lattice->Bricks, block) + (split(cell, k) << log2), 1 << log2);
        const bool brick_tile = block < blocks;
        const uint rest = cell - (blocks << 3u * k);
        const VolumeTile tile = Tiles()[brick_tile ? block - Lattice->BrickCount : Lattice->BrickTiles + rest / VolumeTileCells];
        const uint cell_log2 = brick_tile ? log2 : ctz(tile.Side) - VolumeTileCellsLog2;
        const int3 local = brick_tile ? split(cell, k) : split(rest % VolumeTileCells, VolumeTileCellsLog2);
        return int4(int3(tile.Origin) + (local << cell_log2), 1 << cell_log2);
    }
};
