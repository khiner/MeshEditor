#include "render/MaterialPatterns.h"
#include "SortUnique.h"
#include "gpu/MeshAttributeBit.h"
#include "mesh/MeshStore.h"
#include "render/GpuBufferOps.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"

void Reset(MaterialPatterns &patterns, state::Registry &) {
    patterns.Records.reset();
    patterns.Count = 0u;
    patterns.Values.clear();
    patterns.Words = 0u;
}

std::span<const MaterialPattern> PatternRecords(const MaterialPatterns &patterns) {
    return patterns.Records ? patterns.Records->GetSpan<MaterialPattern>({0u, patterns.Count}) : std::span<const MaterialPattern>{};
}

PbrFeatureMask PatternFeatures(uint32_t inputs) {
    const auto any = [&](std::initializer_list<PbrInput> of) { return std::ranges::any_of(of, [&](PbrInput input) { return (inputs >> uint32_t(input)) & 1u; }); };
    PbrFeatureMask features = FeatureBit(PbrFeature::Patterns);
    if (any({PbrInput::Clearcoat, PbrInput::ClearcoatRoughness, PbrInput::ClearcoatNormal})) features |= PbrFeature::Clearcoat;
    if (any({PbrInput::SheenColor, PbrInput::SheenRoughness})) features |= PbrFeature::Sheen;
    if (any({PbrInput::Iridescence, PbrInput::IridescenceThickness})) features |= PbrFeature::Iridescence;
    if (any({PbrInput::AnisotropyStrength, PbrInput::AnisotropyRotation})) features |= PbrFeature::Anisotropy;
    // A thin wall transmits the diffuse light of its subsurface.
    if (any({PbrInput::SubsurfaceWeight})) features |= PbrFeature::DiffuseTrans;
    return features;
}

uint32_t PatternLodAttributes(const MaterialPattern &pattern, bool authored_tangents) {
    constexpr uint32_t Texcoords = MeshAttributeBit_TexCoord0 | MeshAttributeBit_TexCoord1 | MeshAttributeBit_TexCoord2 | MeshAttributeBit_TexCoord3;
    const auto needs = pattern.Program.Needs;
    return (needs & OpNeedsTexcoords ? Texcoords : 0u) | (authored_tangents && (needs & OpNeedsTangent) ? uint32_t(MeshAttributeBit_Tangent) : 0u);
}

DrawnMaterials DrawnMaterialFeatures(const MaterialPatterns &patterns, const MeshStore &meshes, const GpuBuffers &buffers, std::span<const PBRMaterial> materials, std::span<const uint8_t> instance_states) {
    if (instance_states.empty()) return {};
    const auto instances = buffers.Instances.RecordBuffer.GetSpan<InstanceRecord>();
    std::vector<std::pair<uint32_t, uint32_t>> drawn;
    for (const auto slot : buffers.GpuInstanceSlots.GetSpan<uint32_t>()) {
        if (const auto mesh = instances[slot].Mesh; mesh != InvalidOffset && !(instance_states[slot] & InstanceStateHidden)) drawn.emplace_back(mesh, instances[slot].MaterialOffset);
    }
    SortUnique(drawn);
    const auto records = PatternRecords(patterns);
    DrawnMaterials drawn_materials;
    std::vector<bool> shaded(materials.size());
    uint32_t inputs = 0u;
    bool patterned = false;
    for (const auto &[mesh, override_offset] : drawn) {
        const auto *record = meshes.TryGet(mesh);
        if (!record || !record->TriangleCount) continue;
        ForEachTriangleMaterial(meshes, buffers, *record, override_offset, [&](uint32_t index) {
            if (index < materials.size()) shaded[index] = true;
            if (index >= records.size() || records[index].Program.Index == InvalidOffset) return;
            inputs |= records[index].Inputs;
            patterned = true;
            if (records[index].Alpha) drawn_materials.Features |= PbrFeature::TiledAlpha;
            if (index < materials.size()) drawn_materials.TransparentPatterns |= materials[index].AlphaMode == MaterialAlphaMode::Blend || materials[index].Transmission.Factor > 0.f;
        });
    }
    for (uint32_t index = 0; index < shaded.size(); ++index) {
        if (shaded[index]) drawn_materials.Features |= PbrFeaturesOf(materials[index]);
    }
    if (patterned) drawn_materials.Features |= PatternFeatures(inputs);
    return drawn_materials;
}
