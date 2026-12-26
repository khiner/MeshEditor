#pragma once

#include "File.h"
#include "gpu/AABB.h"
#include "gpu/Transform.h"
#include "gpu/VolumeGrid.h"
#include "metal/BufferArena.h"
#include "project/store/Hash.h"
#include "volume/Vdb.h"
#include "volume/VolumeSchema.h"
#include "volume/VoxelGrid.h"

#include <future>
#include <set>
#include <unordered_map>

inline store::Hash128 HashOf(const auto &value) { return store::HashBytes(BytesOf(value)); }

// Voxels are Derived. History and saved files hold each mesh's VoxelGrids, and a cook decodes contents that the store doesn't hold.
struct VolumeStore {
    explicit VolumeStore(mtl::BufferContext &);

    struct Lattice {
        store::Hash128 Topology{};
        Range Index{};
        std::vector<vdb::BrickMask> Active{}; // By brick
        vdb::Coord Min{}, Max{}; // Inclusive voxel bounds of the bricks and tiles
        uint64_t ActiveVoxels{};
        uint32_t Grids{}; // Zero for a free slot
    };
    struct Grid : vdb::GridHeader {
        store::Hash128 Content{};
        uint32_t Lattice{};
        Range Values{}; // Bricks, tiles, then one float maximum per brick
        uint64_t Used{}; // Clock value of the last use, or zero for a free slot
        std::vector<vec3> Multiples{}; // What a grid that a material evaluated adds to each part of its volume, per unit of value. Empty for other grids
    };

    // A grid with storage that the store doesn't list yet.
    struct Placed {
        Grid Held;
        uint32_t Source; // The grid's index in its file
        VolumeLattice Record;
        std::span<const uint32_t> Index;
        std::span<uint32_t> Values;
    };
    struct Source {
        File::Mapping Mapping;
        vdb::File Contents;
    };
    // A file that workers read ahead of playback.
    struct Read {
        std::string File;
        std::vector<VoxelGrid> Grids;
        std::future<std::expected<std::shared_ptr<const Source>, std::string>> Opened{};
        std::vector<std::expected<Placed, std::string>> Storage{}; // By grid
        std::future<std::vector<bool>> Decoded{};
        bool Started() const { return Opened.valid() || Decoded.valid(); }
    };

    std::vector<Lattice> Lattices;
    std::vector<Grid> Grids;
    std::unordered_map<store::Hash128, uint32_t, store::Hash128Hasher> Contents; // Several can refer to one grid
    BufferArena<uint32_t> Index, Values;
    mtl::Buffer LatticeRecords, GridRecords;
    uint64_t Clock{}, Budget; // In bytes of values
    int64_t ReadFrame{}; // The frame that Reads look ahead from
    std::vector<Read> Reads; // Destroyed before the buffers that workers write
};
void Reset(VolumeStore &, state::Registry &);

// The grid with this content, marked as used, or null.
const VolumeStore::Grid *FindGrid(VolumeStore &, store::Hash128 content);
const VolumeStore::Grid *FindGrid(const VolumeStore &, store::Hash128 content);
// Whether each component of the grid's vectors lies at the lower face of its voxel along its axis.
inline bool IsStaggered(const vdb::GridHeader &grid) { return grid.Class == vdb::GridClass::Staggered && grid.Type == AttributeType::Vec3; }
inline bool IsLevelSet(const vdb::GridHeader &grid) { return grid.Class == vdb::GridClass::LevelSet; }
// The class of a grid's values at the centers of voxels.
inline vdb::GridClass CenteredClass(const vdb::GridHeader &grid) { return grid.Class == vdb::GridClass::Staggered ? vdb::GridClass::Unknown : grid.Class; }
// A value as the shaders read it, with a number in every component.
vec3 ReadAs(AttributeType, const AttributeValue &);
// The nearest finite half.
inline _Float16 ToHalf(float value) { return _Float16(std::clamp(value, -65504.f, 65504.f)); }
// The words of a value with the precision of a grid's bricks.
AttributeValue WordsOf(AttributeType, bool half, vec3);
VolumeBuffers BuffersOf(const VolumeStore &);
const VolumeLattice &LatticeRecord(const VolumeStore &, uint32_t lattice);
// An edit can evaluate this many voxels, with `words` for each brick.
bool FitsBudget(const VolumeStore &, const vdb::Topology &, uint32_t words);

std::expected<VolumeStore::Placed, std::string> PlaceGrid(VolumeStore &, store::Hash128 content, const vdb::File &, uint32_t grid);
// Allocate a grid without its lattice and values, which the caller writes.
std::expected<VolumeStore::Placed, std::string> PlaceGrid(VolumeStore &, store::Hash128 content, vdb::GridHeader, const vdb::Topology &);
// Decode the values from the mapped file. A worker can run this while the store changes.
bool DecodeValues(const VolumeStore::Placed &, std::span<const std::byte>, const vdb::File &);
// List a decoded grid, or release its storage if decoding failed.
void PublishGrid(VolumeStore &, VolumeStore::Placed, bool decoded);
// List a grid that a material evaluated, or release its storage if its values are all zero or it has no multiples.
void PublishComputed(VolumeStore &, VolumeStore::Placed);
// The values of a new grid.
struct NewBricks {
    std::vector<vdb::Coord> Origins; // Minimum voxels
    std::span<const uint32_t> Values; // BrickWords per brick
    std::span<const vdb::BrickMask> Active;
    std::vector<vdb::Tile> Tiles{};
    std::vector<AttributeValue> TileValues{};
};
// Store a grid under a hash of its values and return it with a transform, or return nothing if it spans too many voxels.
// Store bricks with one value as tiles, and leave out inactive ones that equal the background.
std::optional<VoxelGrid> StoreBricks(VolumeStore &, vdb::GridHeader, NewBricks, const numeric::Matrix4 &placed = numeric::Identity4);
// Append tiles that cover the marked bricks of a box, with x consecutive, then y.
void AppendTiles(std::vector<vdb::Tile> &, const vdb::Cells &bricks, std::span<const uint8_t> marked, bool active);
// The minimum voxels of the bricks that hold the first voxel of a cube of eight adjacent voxels that can lie on both sides of a surface.
// Tiles has a side for each tile of the grid.
std::vector<vdb::Coord> CrossingBricks(const VolumeStore &, const VolumeStore::Grid &, const std::vector<bool> &tiles);
// Fill a half Float grid so that every component of some half Vec3 grids on its lattice is a multiple of it.
// Return the multiples of each grid, or nothing if there are none.
std::vector<vec3> WriteCommonScalar(const VolumeStore::Placed &scalar, std::span<const VolumeStore::Placed> grids);
uint64_t UsedBytes(const VolumeStore &);
// The least recently used grids to release for the values to fit in the budget, without the contents in `held` and the grids that materials evaluated.
std::vector<uint32_t> GridsOverBudget(const VolumeStore &, std::span<const store::Hash128> held);
// Find the grid `same` by this content too, if the store has no grid with it.
void AliasGrid(VolumeStore &, store::Hash128 content, store::Hash128 same);
// Complete GPU reads first.
void ReleaseGrids(VolumeStore &, std::span<const uint32_t>);

// The number of light cells for one light with 2^log2 voxels per side.
// Cells up to a brick in size cover the bricks and tiles, and larger cells cover the nodes.
uint64_t LightCells(const VolumeStore &, uint32_t lattice, uint32_t log2);
// The names that a volume's velocity can have, in metres per second.
inline constexpr std::array<std::string_view, 2> VelocityNames{"velocity", "vel"};
// The type of a grid's vectors, or unset for other values. Staggered grids and those with a velocity's name are velocities.
vdb::VectorType VectorsOf(const VolumeStore &, const VoxelGrid &);
// A hash of what the voxels of a grid show in its volume.
store::Hash128 GridKey(const VoxelGrid &);
// From a grid's values to object space. Vectors without a type don't change, as in OpenVDB.
VectorTransform VectorTransformOf(const VolumeStore &, const VoxelGrid &);
// Whether each component depends on that component alone, so that staggered vectors stay at their faces.
bool KeepsAxes(const VectorTransform &);
// One grid of a mesh, by its slot in the store.
struct GridSource {
    uint32_t Grid{InvalidOffset};
    numeric::Matrix4 ObjectFromVoxel{};
    VectorTransform Vectors{}; // From its values to object space
    bool operator==(const GridSource &) const = default;
};
GridSource SourceOf(const VolumeStore &, const VoxelGrid &);
inline bool Empty(const VolumeStore::Lattice &lattice) { return lattice.Min[0] > lattice.Max[0]; }
// Read a grid at points of a space.
VolumeRead ReadOf(const GridSource &, const numeric::Matrix4 &object_from_point = numeric::Identity4);
// The largest magnitude of the grid's components.
float LargestMagnitude(const VolumeStore &, const VolumeStore::Grid &);
// Bounds of the grid's voxels after its transform and then `placement`.
AABB BoundsOf(const VolumeStore &, const VolumeStore::Grid &, const numeric::Matrix4 &placement);
void Include(AABB &, const AABB &);
AABB BoundsOf(const std::pair<vdb::Coord, vdb::Coord> &voxels, const numeric::Matrix4 &transform);
AABB TransformBox(const Affine &, const AABB &);
inline vec3 ToVec3(vdb::Coord c) { return {float(c[0]), float(c[1]), float(c[2])}; }
inline vdb::Coord FloorCoord(vec3 p) { return {int32_t(std::floor(p.x)), int32_t(std::floor(p.y)), int32_t(std::floor(p.z))}; }
inline vdb::Coord CeilCoord(vec3 p) { return {int32_t(std::ceil(p.x)), int32_t(std::ceil(p.y)), int32_t(std::ceil(p.z))}; }
inline vdb::Cells NodesOf(const VolumeLattice &lattice) { return {lattice.FirstNode, lattice.NodeCount}; }
// The minimum voxels of the bricks.
std::span<const vdb::Coord> BricksOf(const VolumeStore &, uint32_t lattice);
std::span<const vdb::Tile> TilesOf(const VolumeStore &, uint32_t lattice);
// The tile that holds a voxel.
std::optional<uint32_t> TileAt(const VolumeStore &, uint32_t lattice, vdb::Coord voxel);
vdb::Topology TopologyOf(const VolumeStore &, uint32_t lattice);
// The bricks, tiles and active voxels of every lattice, whose voxels coincide.
// A region is a tile only if no lattice has a brick or a smaller tile there.
vdb::Topology UnionOf(const VolumeStore &, const std::set<uint32_t> &lattices);
constexpr uint32_t BricksPerRun = 256; // For parallel work
constexpr uint64_t MaxBrickCells = 1u << 26; // In the box that holds the bricks of an edited grid
// A grid that the voxels of a new grid read, up to Reach voxels away from their place in it.
struct GridRead {
    uint32_t Grid; // Its slot
    Affine GridFromVoxel; // From the voxels of the new grid
    vec3 Reach{};
};
// The bricks of a new grid where the reads meet different values, and a tile per brick where each read meets one.
// Leave out bricks where every read meets a background. Return nothing if they span too many voxels.
std::optional<vdb::Topology> ReachedBricks(const VolumeStore &, std::span<const GridRead>);
// Every brick that touches the inclusive voxel bounds.
vdb::Topology BoxTopology(vdb::Coord min, vdb::Coord max);
std::span<const uint32_t> BrickValues(const VolumeStore &, const VolumeStore::Grid &);
std::vector<AttributeValue> TileValues(const VolumeStore &, const VolumeStore::Grid &);
// The value of a voxel, given the words of its brick or of every brick.
AttributeValue BrickValue(const vdb::GridHeader &, std::span<const uint32_t> bricks, size_t voxel);
// Whether a .vdb file can hold the grid with its transform applied.
bool HoldsTransform(const VolumeStore &, const VoxelGrid &);
// The side of a cube with the volume of a transformed voxel.
float MeanVoxelSize(const numeric::Matrix4 &object_from_voxel);
// Write the grids with their names and transforms applied as a .vdb file. The store holds every grid's content.
// The components of staggered vectors stay at their faces, so WriteVolume writes grids that can turn.
std::optional<std::vector<std::byte>> WriteGrids(const VolumeStore &, std::span<const VoxelGrid>);
