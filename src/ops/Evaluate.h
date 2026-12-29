#pragma once

#include "metal/Program.h"
#include "ops/Compile.h"
#include "ops/OpsSchema.h"

#include "Range.h"
#include "gpu/BakeJob.h"
#include "volume/VolumeStore.h"

struct MeshPipelines;
struct MeshStore;
struct PositionProgram;
namespace mtl {
struct ComputeChain;
} // namespace mtl
namespace state {
struct Registry;
} // namespace state

namespace ops {
// Index becomes available only after linking.
struct Compiled {
    std::expected<Program, std::vector<NodeFault>> Program;
    std::optional<uint32_t> Index{};
};
// Register the drivers of mesh UV layouts, the unit square and volumes on first use.
struct Drivers {
    mtl::ComputeDriver &Elements, &Masks, &Positions, &Point;
    mtl::ProgramRegistry &Registry;
    const MeshPipelines &Pipelines;
    mtl::ComputeDriver *Texels{}, *Grid{}, *Voxels{};
    std::unordered_map<store::Hash128, Compiled, store::Hash128Hasher> Programs{}; // Graph and domain hash
    std::vector<decltype(Programs)::value_type *> Unlinked{};
};
// Initialize the registry and drivers on first use.
Drivers &GetDrivers(state::Registry &);
// Hash domain, graph structure, literals and word addresses independently of runtime word values.
store::Hash128 ShapeOf(const Graph &, Domain);
Compiled &CompileShared(Drivers &, const Graph &, Domain);
// Link all unindexed programs together.
void LinkCompiled(Drivers &);

AttributeDomain AttributeDomainOf(Domain);
Domain DomainOf(AttributeDomain);

// Resolve attributes directly or through incident vertices and faces and omit the value slot for InvalidOffset.
OpAttributeRef AttributeRef(const MeshStore &, Domain, uint32_t attribute);
std::vector<OpAttributeRef> AttributeTable(const MeshStore &, Domain, std::span<const uint32_t> attributes);
// Write one value per live element to each corresponding output attribute.
void RecordElements(mtl::ComputeChain &, const Drivers &, const MeshStore &, uint32_t id, Domain, const Compiled &, SlotOffset values, std::span<const OpAttributeRef> attributes, std::span<const OpImageTexture> images, std::span<const NamedAttributeRef> outputs, float frame, float time);
// Supply zeroed masks with block b at masks.Offset + 8b and set bits for live elements evaluating to true.
void RecordMasks(mtl::ComputeChain &, const Drivers &, const MeshStore &, uint32_t id, Domain, const Compiled &, SlotOffset values, std::span<const OpAttributeRef> attributes, std::span<const OpImageTexture> images, SlotOffset masks, float frame, float time);
// Use the first program output per vertex.
PositionProgram PositionInput(const Drivers &, const MeshStore &, uint32_t id, const Compiled &, SlotOffset values, std::vector<OpAttributeRef> attributes, std::vector<OpImageTexture> images, float frame, float time);
// Read output words from chain scratch after submission.
Range RecordPoint(mtl::ComputeChain &, const Drivers &, const Compiled &, SlotOffset values, std::span<const OpImageTexture> images, float frame, float time);
// Evaluate the first points of OpPointPushConstants. Supply the program's index, needs and values, and the number of words that it writes.
Range RecordPoints(mtl::ComputeChain &, const Drivers &, OpProgramRef, std::span<const OpImageTexture> images, uint32_t attributes, uint32_t words, uint32_t points, float frame, float time);

struct TexelGrid {
    uint32_t Texcoords{InvalidOffset}; // The attribute with the layout, or the grid is the view of Camera
    uint32_t Width, Height, Margin{};
    uint32_t Tile{}; // Zero-based UDIM index
    std::span<const uint32_t> Triangles{}; // Empty selects all live triangles
    TexelCamera Camera{};
};
constexpr uint32_t TexelStride(uint32_t components) { return components <= 2u ? components : 4u; }
// Find the triangle at each texel, in a view the nearest one and its depth, in scratch that the grid's images of the same submit share.
BakeJob RecordCover(mtl::ComputeChain &, const MeshPipelines &, const MeshStore &, uint32_t id, const TexelGrid &);
// Write the first output top row first at TexelStride floats per texel with zeros beyond Margin.
// A texel of a view has the value at the nearest surface that it shows.
void RecordTexels(mtl::ComputeChain &, Drivers &, const MeshStore &, uint32_t id, const Compiled &, SlotOffset values, std::span<const OpAttributeRef> attributes, std::span<const OpImageTexture> images, BakeJob cover, SlotOffset output, float frame, float time);
// Write the distance in front of the view's camera, one float per texel, or with `normals` the normal in camera space from 0 to 1 and a one, four floats per texel.
void RecordViewSurface(mtl::ComputeChain &, const MeshPipelines &, BakeJob cover, bool normals, SlotOffset output);

// Extend the unit UV square by Apron texels on all sides.
struct UvGrid {
    uint32_t Width, Height, Apron, Tile{};
};
constexpr uint32_t GridTexels(UvGrid grid) { return (grid.Width + 2u * grid.Apron) * (grid.Height + 2u * grid.Apron); }
// Return whether every attribute the program reads names the same coordinates.
bool ReadsOneLayout(const Program &);
// Write the first output top row first at TexelStride floats per texel for a program that reads one layout.
void RecordGrid(mtl::ComputeChain &, Drivers &, const Compiled &, SlotOffset values, std::span<const OpImageTexture> images, UvGrid, SlotOffset output, float frame, float time);
// Blur into the square in top-first order with samples clamped to the grid.
// Use box width `size` in UV units or Gaussian deviation `size` / 6 per axis.
void RecordBlur(mtl::ComputeChain &, const MeshPipelines &, UvGrid, SlotOffset texels, uint32_t stride, float size, bool gaussian, SlotOffset output);

// Evaluate a voxel program over the voxels and tiles in the job, which lacks what the other arguments give.
// Read a grid for each attribute, or zeros without one. An attribute without a source keeps its default value.
void RecordVoxels(mtl::ComputeChain &, Drivers &, const VolumeStore &, std::span<const std::optional<GridSource>> reads, std::span<const OpImageTexture> images, const numeric::Matrix4 &object_from_voxel, OpVoxelsPushConstants);
} // namespace ops
