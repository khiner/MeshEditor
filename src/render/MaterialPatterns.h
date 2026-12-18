#pragma once

#include "Range.h"
#include "gpu/MaterialPattern.h"
#include "gpu/PbrFeature.h"
#include "metal/Buffer.h"
#include "metal/Program.h"
#include "render/RenderSchema.h"

#include <memory>
#include <unordered_map>

struct GpuBuffers;
struct PBRMaterial;
struct MeshStore;
struct SceneViewUBO;
namespace state {
struct Registry;
} // namespace state

// Create pattern, ray hit, covered surface and fragment pipelines on first use of a patterned material.
struct PatternPasses {
    mtl::ComputePipeline Classify, Arguments, HitArguments, UnderList;
    mtl::ComputeDriver &HitDriver, &FragmentDriver;
    std::unordered_map<uint32_t, mtl::ComputeDriver *> Primary{};
};

// Follow Count material patterns in record order with their lookup tables.
struct MaterialPatterns {
    std::unique_ptr<mtl::Buffer> Records;
    uint32_t Count{};
    std::vector<Range> Values;
    uint32_t Words{};
    uint32_t CommonNeeds{InvalidOffset}; // All programs use these inputs, or InvalidOffset for a mixed set.
};
void Reset(MaterialPatterns &, state::Registry &);
// Omit patterns when all material inputs are static.
std::span<const MaterialPattern> PatternRecords(const MaterialPatterns &);
// Derive active lobes from the PbrInput mask of computed inputs.
PbrFeatureMask PatternFeatures(uint32_t inputs);
// Preserve pattern attributes in coarse clusters, including tangents with authored_tangents.
uint32_t PatternLodAttributes(const MaterialPattern &, bool authored_tangents);

// Include lobes from both records and computed inputs on visible instances and enable Patterns for computed inputs.
PbrFeatureMask DrawnMaterialFeatures(const MaterialPatterns &, const MeshStore &, const GpuBuffers &, std::span<const PBRMaterial> materials, std::span<const uint8_t> instance_states);
