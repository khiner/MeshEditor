#include "animation/Fields.h"
#include "action/Dispatch.h"

#include "animation/MorphWeights.h"
#include "graph/Graph.h"
#include "object/ObjectOps.h"
#include "render/GpuBufferOps.h"
#include "render/GpuBuffers.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "render/RenderChanges.h"

namespace animation {
namespace {
using ChannelComponents = TypeList<PosedLocal, BoneDelta, Perspective, Orthographic, SceneLight, ImageLight, Visibility, graph::GeometryCache>;

bool ForChannelComponent(state::TypeKey key, auto &&f) {
    return [&]<typename... Cs>(TypeList<Cs...>) {
        return ((state::Key<Cs>() == key && (f.template operator()<Cs>(), true)) || ...);
    }(ChannelComponents{});
}

bool NearlyEqual(float a, float b) { return std::abs(a - b) <= 1e-5f * std::max({1.f, std::abs(a), std::abs(b)}); }
} // namespace

std::array<ChannelTarget, 3> TextureTransformTargets(const PBRMaterial &record, const TextureInfo &texture) {
    const auto target = [&](const auto &value) {
        using Field = std::remove_cvref_t<decltype(value)>;
        return ChannelTarget{StoreOf<PBRMaterial>(), uint16_t(reinterpret_cast<const std::byte *>(&value) - reinterpret_cast<const std::byte *>(&record)), FieldCount<Field>(), FieldKind<Field>()};
    };
    return {target(texture.UvOffset), target(texture.UvScale), target(texture.UvRotation)};
}

ChannelTarget WeightsTarget(const state::Registry &r, state::Entity e) {
    const auto *weights = r.try_get<const MorphWeightRange>(e);
    return {state::Key<MorphWeightRange>(), 0, uint16_t(weights ? weights->Weights.Count : 0), ValueKind::Float};
}

std::array<ChannelTarget, 3> TransformTargets(const state::Registry &r, state::Entity e) {
    if (r.all_of<BoneDelta>(e)) return {Target<&BoneDelta::Value, &Transform::P>(), Target<&BoneDelta::Value, &Transform::R>(), Target<&BoneDelta::Value, &Transform::S>()};
    return {Target<&Transform::P>(), Target<&Transform::R>(), Target<&Transform::S>()};
}

bool IsChannelStore(state::TypeKey key) {
    return key == state::Key<Material>() || key == state::Key<MorphWeightRange>() || ForChannelComponent(key, []<typename> {});
}

std::string FieldLabel(const ChannelTarget &target) {
    if (target.Component == state::Key<Material>()) return "Material: " + action::FieldAt<PBRMaterial>(target.Offset).Path;
    if (target.Component == state::Key<MorphWeightRange>()) return "Morph weights";
    std::string label;
    ForChannelComponent(target.Component, [&]<typename C> {
        const auto &field = action::FieldAt<C>(target.Offset);
        label = field.Spec.Label ? field.Spec.Label : field.Path;
    });
    return label;
}

bool ReadField(const state::Registry &r, state::Entity e, const ChannelTarget &target, std::span<float> out) {
    if (out.size() != target.Count) return false;
    if (target.Component == state::Key<graph::GeometryCache>() && target.Offset != offsetof(graph::GeometryCache, SourceTime)) return false;
    const auto bytes = target.Count * sizeof(float);
    if (target.Component == state::Key<Material>()) {
        const auto *material = r.try_get<const Material>(e);
        if (!material) return false;
        std::memcpy(out.data(), reinterpret_cast<const std::byte *>(&GetMaterials(r)[material->Index]) + target.Offset, bytes);
        return true;
    }
    if (target.Component == state::Key<MorphWeightRange>()) {
        const auto *weights = r.try_get<const MorphWeightRange>(e);
        const auto first = target.Offset / sizeof(float);
        if (!weights || first + target.Count > weights->Weights.Count) return false;
        std::ranges::copy(r.Resources.get<const GpuBuffers>().MorphWeightBuffer.Get(weights->Weights).subspan(first, target.Count), out.begin());
        return true;
    }
    bool found = false;
    ForChannelComponent(target.Component, [&]<typename C> {
        const void *record = r.try_get<const C>(e);
        if constexpr (std::same_as<C, PosedLocal>) {
            if (!record) record = r.try_get<const Transform>(e);
        }
        // A node without a Visibility flag reads its Hidden state.
        if constexpr (std::same_as<C, Visibility>) {
            if (!record) {
                out[0] = r.all_of<Hidden>(e) ? 0.f : 1.f;
                found = true;
                return;
            }
        }
        if (!record) return;
        const auto *field = static_cast<const std::byte *>(record) + target.Offset;
        if (target.Kind == ValueKind::Bool) {
            uint32_t flag;
            std::memcpy(&flag, field, sizeof flag);
            out[0] = flag ? 1.f : 0.f;
        } else {
            std::memcpy(out.data(), field, bytes);
        }
        found = true;
    });
    return found;
}

void WriteField(state::Registry &r, state::Entity e, const ChannelTarget &target, std::span<const float> in) {
    if (in.size() != target.Count) return;
    const auto source = std::as_bytes(in);
    if (target.Component == state::Key<Material>()) {
        const auto *material = r.try_get<const Material>(e);
        if (!material) return;
        auto &materials = r.Resources.get<MaterialRecords>();
        const auto offset = uint64_t(material->Index) * sizeof(PBRMaterial) + target.Offset;
        if (std::ranges::equal(materials.Contents().subspan(offset, source.size()), source)) return;
        materials.Update(source, offset);
        r.Resources.get<RenderChanges>().Materials.emplace(e);
        return;
    }
    if (target.Component == state::Key<MorphWeightRange>()) {
        const auto *weights = r.try_get<const MorphWeightRange>(e);
        const auto first = target.Offset / sizeof(float);
        if (!weights || first + target.Count > weights->Weights.Count) return;
        auto &buffer = r.Resources.get<GpuBuffers>().MorphWeightBuffer;
        if (std::ranges::equal(std::as_bytes(buffer.Get(weights->Weights).subspan(first, target.Count)), source)) return;
        std::ranges::copy(in, buffer.GetMutable(weights->Weights).begin() + first);
        r.Resources.get<RenderChanges>().MorphWeights.emplace(e);
        return;
    }
    ForChannelComponent(target.Component, [&]<typename C> {
        if constexpr (std::same_as<C, PosedLocal>) return;
        const uint32_t flag = in[0] != 0.f;
        const auto written = target.Kind == ValueKind::Bool ? std::as_bytes(std::span{&flag, 1u}) : source;
        const auto *record = r.try_get<const C>(e);
        if constexpr (std::same_as<C, Visibility>) {
            // A node without a Visibility flag is visible.
            if (!record) {
                if (flag) return;
                record = &r.emplace<C>(e);
            }
        }
        if (!record) return;
        if (std::ranges::equal(std::span{reinterpret_cast<const std::byte *>(record) + target.Offset, written.size()}, written)) return;
        r.patch<C>(e, [&](C &patched) { std::memcpy(reinterpret_cast<std::byte *>(&patched) + target.Offset, written.data(), written.size()); });
        if constexpr (std::same_as<C, Visibility>) ApplyVisibility(r, e);
    });
}

bool SameValue(const ChannelTarget &target, std::span<const float> a, std::span<const float> b) {
    if (a.size() != b.size()) return false;
    // Opposite quaternions rotate the same.
    float sign = 1.f;
    if (target.Kind == ValueKind::Quaternion && a.size() == 4 && a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0.f) sign = -1.f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!NearlyEqual(a[i], sign * b[i])) return false;
    }
    return true;
}
} // namespace animation
