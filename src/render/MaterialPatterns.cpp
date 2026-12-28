#include "render/MaterialPatterns.h"
#include "render/GpuBufferOps.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"

void Reset(MaterialPatterns &patterns, state::Registry &) { patterns = {}; }

std::span<const MaterialPattern> PatternRecords(const MaterialPatterns &patterns) {
    return patterns.Records ? patterns.Records->GetSpan<MaterialPattern>({0u, patterns.Count}) : std::span<const MaterialPattern>{};
}

std::span<const uint32_t> PatternColumns(const MaterialPatterns &patterns, const MaterialPattern &pattern) {
    if (pattern.Program.Attributes.Slot == InvalidSlot) return {};
    const auto words = patterns.Records->GetSpan<uint32_t>();
    const auto first = pattern.Program.Attributes.Offset;
    return words.subspan(first, words[first - 1u]);
}

// Glass rays carry base reflection and transmission. Reconstruct remaining lobes separately.
bool NeedsGlassLighting(const PBRMaterial &m, uint64_t inputs) {
    if (!DeferredGlass(m)) return false;
    if (inputs || m.Transmission.Factor < 1.f || m.Transmission.Texture.Texture.Slot != InvalidSlot || m.MetallicFactor > 0.f || m.Clearcoat.Factor > 0.f) return true;
    if (m.EmissiveStrength > 0.f && m.EmissiveFactor != vec3{}) return true;
    return m.Model == SurfaceModel::OpenPbr ? m.OpenPbr.FuzzWeight > 0.f || m.OpenPbr.TransmissionScatter != vec3{} : m.Sheen.ColorFactor != vec3{};
}

MaterialUsage DrawnMaterials(const MaterialPatterns &patterns, const MeshStore &meshes, const GpuBuffers &buffers, std::span<const PBRMaterial> materials, std::span<const uint8_t> instance_states, std::span<const uint64_t> animated) {
    if (instance_states.empty()) return {};
    const auto instances = buffers.Instances.RecordBuffer.GetSpan<InstanceRecord>();
    const auto varying = [&](uint32_t i) { return animated.empty() ? uint64_t{} : animated[i]; };
    const auto changes_glass = [&](uint32_t i) { return (varying(i) & PbrInputBit(PbrInput::Transmission)) && !(materials[i].GraphInputs & GraphDistribution); };
    MaterialUsage usage;
    // Mixed sidedness and non-opaque casters both require per-hit evaluation.
    constexpr uint8_t Single = 1, Double = 2, Complex = Single | Double;
    MeshMaterialCache<uint8_t> casters{meshes};
    std::vector<uint32_t> complex;
    uint8_t simple = 0;
    auto &shaded = usage.Intersection;
    shaded.resize(materials.size());
    for (const auto slot : buffers.GpuInstanceSlots.GetSpan<uint32_t>()) {
        const auto &instance = instances[slot];
        if (instance.Mesh == InvalidOffset || (instance_states[slot] & InstanceStateHidden)) continue;
        const auto *mesh = meshes.TryGet(instance.Mesh);
        if (!mesh) continue;
        const auto kind = casters.Get(instance, [&]() -> uint8_t {
            const bool trace = Traceable(meshes, *mesh);
            if (!trace && !mesh->TriangleData.Count) return 0;
            if (meshes.HasSplats(mesh->StoreId)) {
                usage.Splats = true;
                return Complex;
            }
            usage.Traceable |= trace;
            uint8_t sides = trace && mesh->PointData.Count ? Complex : 0;
            bool hidden = false;
            ForEachTriangleMaterial(meshes, buffers, *mesh, instance.MaterialOffset, [&](uint32_t i) {
                if (i >= materials.size()) return;
                shaded[i] = true;
                if (!trace) return;
                const auto &m = materials[i];
                if (!HasSurface(m)) {
                    hidden = true;
                    return;
                }
                const bool glass = Transmissive(m), opaque = m.AlphaMode == MaterialAlphaMode::Opaque, animated_glass = changes_glass(i);
                if (LayeredCoverage(m)) {
                    usage.BlendedTransmission |= animated_glass || DeferredGlass(m);
                    usage.Coverage |= animated_glass || !DeferredGlass(m);
                }
                usage.Opaque |= opaque && (!glass || animated_glass);
                if (!opaque || glass || animated_glass) sides = Complex;
                else sides |= m.DoubleSided ? Double : Single;
            });
            return hidden && sides ? Complex : sides;
        });
        if (kind == Complex) complex.push_back(slot);
        else simple |= kind;
    }
    if (simple == Single || simple == Double) {
        usage.CullOpaqueBackfaces = simple == Single;
        usage.OpaqueShadows = complex.empty();
        usage.ComplexCasterSlots = std::move(complex);
    }

    auto &features = usage.Features;
    const auto records = PatternRecords(patterns);
    bool unlit = true;
    uint32_t models = 0;
    uint64_t inputs = 0;
    for (uint32_t i = 0; i < shaded.size(); ++i) {
        if (!shaded[i]) continue;
        const auto &m = materials[i];
        if (!HasSurface(m)) {
            shaded[i] = 1u << 4;
            continue;
        }
        const bool glass = Transmissive(m) || changes_glass(i);
        shaded[i] = 1u | (uint8_t(m.DoubleSided) << 1) | (uint8_t(m.AlphaMode == MaterialAlphaMode::Opaque && !Transmissive(m)) << 2) |
            (uint8_t(SolidMedium(m)) << 3);
        const auto linked = i < records.size() ? records[i].Inputs : 0;
        unlit &= UnlitSurface(m);
        models |= 1u << uint32_t(m.Model);
        features |= PbrFeaturesOf(m, linked | varying(i));
        if (!usage.GlassDirect) usage.GlassDirect = (glass && varying(i)) || NeedsGlassLighting(m, linked);
        if (i >= records.size()) continue;
        if (records[i].Program.Index != InvalidOffset) {
            if (!usage.PatternWords) usage.CommonNeeds = records[i].Program.Needs;
            else if (usage.CommonNeeds != records[i].Program.Needs) usage.CommonNeeds = InvalidOffset;
            usage.PatternWords = std::max(usage.PatternWords, records[i].Words);
            features |= PbrFeature::Patterns;
            inputs |= linked;
        }
        usage.ComputedGlow |= records[i].Glow.Index != InvalidOffset;
        if (glass && records[i].Optics.Index != InvalidOffset) features |= PbrFeature::GraphCoverage;
        if (records[i].Alpha && m.AlphaMode != MaterialAlphaMode::Opaque) features |= (records[i].Alpha & ProceduralAlpha) ? PbrFeature::GraphCoverage : PbrFeature::TiledAlpha;
    }
    if (unlit && models) features |= PbrFeature::UnlitOnly;
    if (std::popcount(models) > 1) features |= PbrFeature::MixedModels;
    if (inputs & PbrInputTriples) features |= PbrFeature::PatternVectors;
    if (inputs & ~(PbrInputTriples | DistributionInputs | LayeredInputs)) features |= PbrFeature::PatternScalars;
    if (HasFeature(features, PbrFeature::Patterns) && usage.PatternWords > DirectPatternWords) features |= PbrFeature::PackedPatterns;
    return usage;
}
