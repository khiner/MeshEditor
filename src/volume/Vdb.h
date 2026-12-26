#pragma once

#include "gpu/VolumeGrid.h"
#include "mesh/NamedAttribute.h"
#include "numeric/Affine64.h"

#include <expected>
#include <optional>

// Read and write OpenVDB's .vdb files. The layout follows OpenVDB's io and tree sources.
namespace vdb {
using Coord = VoxelCoord;

// A brick's voxel (x, y, z) has index x << 6 | y << 3 | z.
inline constexpr uint32_t BrickSide = 8, BrickVoxels = BrickSide * BrickSide * BrickSide;
inline constexpr uint32_t ActiveWords = BrickVoxels / 32; // Of a brick's mask
using BrickMask = std::array<uint64_t, BrickVoxels / 64>;
inline constexpr auto FullBrick = [] {
    BrickMask mask;
    mask.fill(~uint64_t{0});
    return mask;
}();

inline Coord Shift(Coord c, uint32_t log) { return {c[0] >> log, c[1] >> log, c[2] >> log}; }
inline Coord Offset(Coord c, int32_t by) { return {c[0] + by, c[1] + by, c[2] + by}; }
inline Coord Scale(Coord c, int32_t by) { return {c[0] * by, c[1] * by, c[2] * by}; }
inline Coord Min(Coord a, Coord b) { return {std::min(a[0], b[0]), std::min(a[1], b[1]), std::min(a[2], b[2])}; }
inline Coord Max(Coord a, Coord b) { return {std::max(a[0], b[0]), std::max(a[1], b[1]), std::max(a[2], b[2])}; }
// The number of a brick among those of its node.
inline uint32_t BrickInNode(Coord brick) { return (uint32_t(brick[0]) & 15u) | (uint32_t(brick[1]) & 15u) << 4u | (uint32_t(brick[2]) & 15u) << 8u; }
// Visit an inclusive box with x consecutive, then y.
void ForEachCoord(Coord lo, Coord hi, auto &&fn) {
    for (int32_t z = lo[2]; z <= hi[2]; ++z)
        for (int32_t y = lo[1]; y <= hi[1]; ++y)
            for (int32_t x = lo[0]; x <= hi[0]; ++x) fn(Coord{x, y, z});
}

// A box of cells with x consecutive, then y.
struct Cells {
    Coord First{};
    uvec3 Count{};
};
// The cells between two others, or nothing if there are more than `limit`.
inline std::optional<Cells> CellsBetween(Coord first, Coord last, uint64_t limit) {
    Cells cells{first};
    uint64_t total = 1;
    for (int a = 0; a < 3; ++a) {
        cells.Count[a] = uint32_t(last[a] - first[a] + 1);
        if (total *= cells.Count[a]; total > limit) return {};
    }
    return cells;
}
inline size_t CellCount(const Cells &cells) { return size_t{cells.Count.x} * cells.Count.y * cells.Count.z; }
inline bool Holds(const Cells &cells, Coord at) { return uint32_t(at[0] - cells.First[0]) < cells.Count.x && uint32_t(at[1] - cells.First[1]) < cells.Count.y && uint32_t(at[2] - cells.First[2]) < cells.Count.z; }
inline size_t CellIndex(const Cells &cells, Coord at) { return size_t(at[0] - cells.First[0]) + cells.Count.x * (size_t(at[1] - cells.First[1]) + cells.Count.y * size_t(at[2] - cells.First[2])); }

inline Coord CellAt(const Cells &cells, size_t i) { return {cells.First[0] + int32_t(i % cells.Count.x), cells.First[1] + int32_t(i / cells.Count.x % cells.Count.y), cells.First[2] + int32_t(i / (size_t{cells.Count.x} * cells.Count.y))}; }

enum class GridClass : uint32_t { Unknown,
                                  LevelSet,
                                  Fog,
                                  Staggered };

// How the vectors of a grid change when it is transformed.
enum class VectorType : uint32_t { Unset,
                                   Invariant, // Such as a color
                                   Covariant, // By the inverse transpose, such as a gradient
                                   CovariantNormalized, // To unit length after that, such as a unit normal
                                   Contravariant, // Such as a velocity
                                   Position }; // With the translation

using Tile = VolumeTile;
// Visit the bricks of a tile, or only those at its sides.
void ForEachBrick(const Tile &tile, bool sides, auto &&visit) {
    const auto side = int32_t(tile.Side);
    const auto last = [&](int32_t c) { return !c || c == side - 8; };
    for (int32_t x = 0; x < side; x += 8)
        for (int32_t y = 0; y < side; y += 8)
            for (int32_t z = 0; z < side; z += sides && !last(x) && !last(y) ? std::max(side - 8, 8) : 8) visit(Coord{tile.Origin[0] + x, tile.Origin[1] + y, tile.Origin[2] + z});
}
// Voxels outside the bricks and tiles are inactive and have the grid's background value.
struct Topology {
    std::vector<Coord> Bricks{}; // Minimum voxels
    std::vector<BrickMask> Active{};
    std::vector<Tile> Tiles{}; // Those with one brick per side first
    bool operator==(const Topology &) const = default;
};
enum class Scalar : uint32_t { Half,
                               Float,
                               Double,
                               Int32,
                               Int64,
                               Bool };
// The encoding of a grid's values in its file.
struct Encoding {
    Scalar Value{}, Stored{}; // Differ for reals stored as halves
    uint32_t Components{1};
    uint32_t Compression{};
    bool MaskOnly{}; // Each voxel's value is its active state
    bool Legacy{}; // Precedes version 222, which added inactive value compression
    size_t Bricks{}; // Byte offset of the first brick's values
};
// What describes a grid apart from its voxels.
struct GridHeader {
    std::string Name{};
    AttributeType Type{AttributeType::Float}; // Float, Vec3, Int or Bool
    bool Half{}; // Brick values of a Float or Vec3 grid have 16-bit components
    GridClass Class{};
    VectorType Vectors{};
    AttributeValue Background{};
    numeric::Matrix4 Transform{numeric::Identity4}; // From voxel centers at integer coordinates to object space
};
struct Grid : GridHeader {
    uint32_t Topology{};
    std::vector<AttributeValue> Tiles{}; // Values of the topology's tiles
    vdb::Encoding Encoding{}; // Of a grid that was read
};
constexpr uint32_t BrickWords(AttributeType type, bool half) {
    const auto components = type == AttributeType::Vec3 ? 3u : 1u;
    return type == AttributeType::Bool ? BrickVoxels / 32u : BrickVoxels * components / (half ? 2u : 1u);
}

struct File {
    std::vector<Topology> Topologies{}; // Grids with equal topology share one
    std::vector<Grid> Grids{};
    std::vector<std::string> Unread{}; // One message per unsupported or damaged grid
};
std::expected<File, std::string> Read(std::span<const std::byte>);
// The grid with this name and index among the grids of that name. An unnamed grid is selected by index among all grids.
std::optional<uint32_t> FindGrid(const File &, std::string_view name, uint32_t index);
// The inclusive voxel bounds of bricks and tiles. The minimum exceeds the maximum without either.
std::pair<Coord, Coord> BoundsOf(std::span<const Coord> bricks, std::span<const Tile> = {});
// Put the tiles with one brick per side first.
void SortTiles(std::vector<Tile> &, std::vector<AttributeValue> &values);
// Decode the values of a grid's bricks in topology order, BrickWords per brick.
// Store numeric values as consecutive scalars and booleans as bits.
bool ReadValues(std::span<const std::byte>, const File &, uint32_t grid, std::span<uint32_t> values);

// OpenVDB doesn't read files with nearly singular transforms.
bool HoldsTransform(const numeric::Matrix4 &);
// Write LZ4-compressed grids given each grid's brick values, if their transforms can be read.
std::optional<std::vector<std::byte>> Write(std::span<const Topology>, std::span<const Grid>, std::span<const std::span<const uint32_t>> values);
} // namespace vdb
