#include "editor/PosedVertex.h"

#include "animation/MorphWeights.h"
#include "armature/ArmatureComponents.h"
#include "armature/SkinPoint.h"
#include "gpu/SurfacePose.h"
#include "graph/Cook.h"
#include "mesh/Mesh.h"
#include "mesh/MeshStore.h"
#include "render/GpuBuffers.h"
#include "render/ObjectGeometry.h"
#include "state/Registry.h"
#include "viewport/InteractionComponents.h"
#include "viewport/ViewportSchema.h"

#include <bit>
#include <cstring>
#include <map>

namespace {
// Follow just the stencil rows contributing to this handle. A control point may occur in many rows.
vec3 RefinedPoint(const SurfacePose &pose, std::span<const uint32_t> words, uint32_t vertex, auto control) {
    std::map<std::pair<uint32_t, uint32_t>, vec3> points;
    const auto sample = [&](this const auto &self, uint32_t step, uint32_t h) -> vec3 {
        auto [it, fresh] = points.try_emplace({step, h});
        auto &out = it->second;
        if (!fresh) return out;
        if (!step) return out = control(h);
        const auto *row = words.data() + pose.Headers[step - 1];
        const auto at = [&](uint32_t i) { return self(step - 1, row[-1 - int64_t(i)]); };
        const auto first = row[2 * h], count = row[2 * h + 1];
        if (!(count & 0x80000000u)) return out = .5f * (at(first) + at(count));
        const auto *weights = row + 2 * (pose.Spans[step - 1] + first);
        for (uint32_t i = 0; i < (count & 0x7fffffffu); ++i)
            out += at(weights[2 * i]) * std::bit_cast<float>(weights[2 * i + 1]);
        return out;
    };
    return sample(pose.Steps, vertex);
}
} // namespace

std::optional<vec3> PosedVertex(const state::Registry &r, state::Entity object, uint32_t vertex) {
    const auto *geometry = r.try_get<const ObjectGeometry>(object);
    if (!geometry) return {};
    const auto mesh = TryGetMesh(r, geometry->Entity);
    if (!mesh || !mesh->vertices().contains({vertex})) return {};

    const auto &store = r.Resources.get<const MeshStore>();
    const auto &record = store.Get(mesh->GetStoreId());
    const auto base = mesh->VertexValues()[vertex].Position;
    if (!record.SkinGroups && !record.MorphTargetCount) return base;

    const auto &buffers = r.Resources.get<const GpuBuffers>();
    const bool edit = r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit;
    std::span<const uint32_t> morphs;
    if (record.MorphTargetCount) {
        const auto &target = r.get<const ShapeTarget>(state::Document);
        const auto *binding = r.try_get<const MorphWeightRange>(object);
        const bool sculpt = edit && target.Mesh == geometry->Entity && FindLayer(record.Shapes, target.Id);
        if (sculpt || (binding && binding->Weights.Count)) {
            const auto offset = sculpt ? 0u : ShapeListOffset(binding->Weights.Offset);
            const auto entries = buffers.ActiveShapes.GetSpan<uint32_t>();
            if (offset < entries.size()) morphs = entries.subspan(offset + 1, 2 * entries[offset]);
        }
    }
    std::span<const mat4> palette;
    const auto *modifier = record.SkinGroups && !edit ? r.try_get<const ArmatureModifier>(object) : nullptr;
    if (modifier)
        if (const auto *pose = r.try_get<const ArmaturePoseState>(modifier->ArmatureObjectEntity))
            if (const auto range = pose->Palette(*modifier); range.Count) palette = buffers.ArmatureDeformBuffer.Get(range);
    if (morphs.empty() && palette.empty()) return base;

    const auto deform = [&](vec3 p, auto morph, auto skin) {
        for (size_t i = 0; i < morphs.size(); i += 2) p += std::bit_cast<float>(morphs[i + 1]) * morph(morphs[i]).PositionDelta;
        return SkinPoint(p, palette, modifier && modifier->DualQuaternion, record.SkinGroups, skin);
    };
    if (!record.CageDeform) {
        const auto &arenas = store.Arenas();
        return deform(base, [&](uint32_t t) { return arenas.Morph.Get(record.Morph, vertex, t, record.MorphTargetCount); }, [&](uint32_t g) { return arenas.Skin.Get(record.Skin, vertex, g, record.SkinGroups); });
    }

    SurfacePose surface;
    std::span<const uint32_t> words;
    if (!SurfacePoseOf(r, geometry->Entity, surface, &words)) return {};
    const auto &cage = surface.Control;
    const auto load = [&]<typename T>(uint32_t offset) {
        T value;
        std::memcpy(&value, words.data() + offset * (sizeof(T) / sizeof(uint32_t)), sizeof(T));
        return value;
    };
    return RefinedPoint(surface, words, vertex, [&](uint32_t h) {
        const auto p = load.template operator()<vec3>(cage.Positions.Offset + h);
        return deform(p, [&](uint32_t t) { return load.template operator()<MorphTargetVertex>(cage.Morph.Offset + ElementAttribute<MorphTargetVertex>::Index({}, h, t, record.MorphTargetCount)); }, [&](uint32_t g) { return load.template operator()<BoneDeformVertex>(cage.Skin.Offset + ElementAttribute<BoneDeformVertex>::Index({}, h, g, record.SkinGroups)); });
    });
}
