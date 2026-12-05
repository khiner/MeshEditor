#pragma once

#include "Range.h"
#include "gpu/MaterialPattern.h"
#include "gpu/PbrFeature.h"
#include "metal/Buffer.h"
#include "metal/Program.h"
#include "render/RenderSchema.h"

#include <memory>

struct GpuBuffers;
struct PBRMaterial;
struct MeshStore;
struct SceneViewUBO;
namespace state {
struct Registry;
} // namespace state

// An mtl::Gpu resource: the pattern pass's pipelines, the ray hit driver's and the driver of the surfaces that blended surfaces cover, created by the first frame that draws a patterned material.
struct PatternPasses {
    mtl::ComputePipeline Classify, Arguments, HitArguments;
    mtl::ComputeDriver &Driver, &HitDriver, &UnderDriver;
};

// Derived: the pattern of each of the Count materials by record index, then the tables they read, while some material's graph computes inputs.
struct MaterialPatterns {
    std::unique_ptr<mtl::Buffer> Records;
    uint32_t Count{};
    std::vector<Range> Values; // Each pattern's words of the op value store
    uint32_t Words{}; // The most words a pattern writes
};
void Reset(MaterialPatterns &, state::Registry &);
// The pattern of each material by record index, or none while no material's graph computes inputs.
std::span<const MaterialPattern> PatternRecords(const MaterialPatterns &);
// Patterns and the bits of the lobes that the computed inputs, a mask by PbrInput, make live.
PbrFeatureMask PatternFeatures(uint32_t inputs);
// The mesh attributes the pattern reads, which coarse clusters keep, where a mesh with `authored_tangents` keeps its tangents.
uint32_t PatternLodAttributes(const MaterialPattern &, bool authored_tangents);

// The lobes that the materials a scene's shown instances draw make live, by their records and their computed inputs.
// Patterns is among the features when any drawn material computes inputs, and TransparentPatterns says whether such a material is blended or transmissive.
struct DrawnMaterials {
    PbrFeatureMask Features{};
    bool TransparentPatterns{};
};
DrawnMaterials DrawnMaterialFeatures(const MaterialPatterns &, const MeshStore &, const GpuBuffers &, std::span<const PBRMaterial> materials, std::span<const uint8_t> instance_states);
