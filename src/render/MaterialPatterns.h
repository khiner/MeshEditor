#pragma once

#include "gpu/MaterialPattern.h"
#include "metal/Buffer.h"
#include "metal/Program.h"
#include "render/ImageRead.h"
#include "render/RenderSchema.h"
#include <map>

struct GpuBuffers;
struct PBRMaterial;
struct MeshStore;
struct MaterialUsage;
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
    store::Hash128 Hash{};
    uint32_t Count{}, AttributeStart{InvalidOffset};
    bool DisplacementEdited{}, AnimatedNames{};
    bool HasDisplacement{}; // A second table of Count records follows the surface table.
    std::map<ImageInput, std::vector<uint32_t>> Frames;
    std::vector<Range> Values;
    struct AnimatedBlock {
        uint32_t Material;
        Range Values;
    };
    std::vector<AnimatedBlock> Animated;
};
void Reset(MaterialPatterns &, state::Registry &);
// Omit patterns when all material inputs are static.
std::span<const MaterialPattern> PatternRecords(const MaterialPatterns &);
inline std::span<const MaterialPattern> DisplacementRecords(const MaterialPatterns &p) {
    return p.HasDisplacement ? p.Records->GetSpan<MaterialPattern>({p.Count, p.Count}) : std::span<const MaterialPattern>{};
}
// Preserve pattern attributes in coarse clusters, including tangents with authored_tangents.
uint32_t PatternLodAttributes(const MaterialPattern &, bool authored_tangents);

bool NeedsGlassLighting(const PBRMaterial &, uint64_t inputs);
MaterialUsage DrawnMaterials(const MaterialPatterns &, const MeshStore &, const GpuBuffers &, std::span<const PBRMaterial> materials, std::span<const uint8_t> instance_states, std::span<const uint64_t> animated);
