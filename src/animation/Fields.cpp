#include "animation/Fields.h"
#include "action/Dispatch.h"
#include "animation/Clips.h"

#include "animation/MorphWeights.h"
#include "graph/OpNodes.h"
#include "object/ObjectOps.h"
#include "render/GpuBufferOps.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "render/RenderChanges.h"
#include "render/SurfaceFields.h"

namespace animation {
namespace {
using ChannelComponents = TypeList<PosedLocal, BoneDelta, CameraOptics, SceneLight, ImageLight, Visibility, graph::GeometryCache>;

bool ForChannelComponent(state::TypeKey key, auto &&f) {
    return [&]<typename... Cs>(TypeList<Cs...>) {
        return ((state::Key<Cs>() == key && (f.template operator()<Cs>(), true)) || ...);
    }(ChannelComponents{});
}

bool NearlyEqual(float a, float b) { return std::abs(a - b) <= 1e-5f * std::max({1.f, std::abs(a), std::abs(b)}); }
} // namespace

// The material record packs independent surface inputs for color and opacity into one vec4.
ChannelTarget SurfaceTarget(PbrInput input) {
    ChannelTarget target{};
    VisitSurfaceField(input, [&]<PbrInput Id, auto Value, auto Texture = nullptr, auto... Parent>() {
        if constexpr (Value != nullptr) target = Target<Parent..., Value>(); });
    if (input == PbrInput::BaseColor) target.Count = 3;
    if (input == PbrInput::Alpha) {
        target.Offset += sizeof(vec3);
        target.Count = 1;
    }
    return target;
}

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
    return key == state::Key<Material>() || key == state::Key<graph::Op>() || key == state::Key<graph::SubgraphInterface>() || key == state::Key<MorphWeightRange>() || ForChannelComponent(key, []<typename> {});
}

std::string FieldLabel(const state::Registry &r, state::Entity e, const ChannelTarget &target) {
    if (target.Component == state::Key<graph::Op>()) return graph::SocketOf(r, e, target.Offset).Name;
    if (target.Component == state::Key<graph::SubgraphInterface>()) return graph::PortOf(r, e, target.Offset)->Name;
    if (target.Component == state::Key<Material>()) {
        if (target.Offset == offsetof(PBRMaterial, BaseColorFactor) + sizeof(vec3)) return "Material: Opacity";
        return "Material: " + action::FieldAt<PBRMaterial>(target.Offset).Path;
    }
    if (target.Component == state::Key<MorphWeightRange>()) return "Morph weights";
    std::string label;
    ForChannelComponent(target.Component, [&]<typename C> {
        const auto &field = action::FieldAt<C>(target.Offset);
        label = field.Spec.Label ? field.Spec.Label : field.Path;
    });
    return label;
}

const std::byte *FieldData(const state::Registry &r, state::Entity e, const ChannelTarget &target) {
    if (!target.Count) return nullptr;
    if (target.Component == state::Key<graph::Op>() || target.Component == state::Key<graph::SubgraphInterface>())
        return std::as_bytes(graph::SocketWords(r, e, target.Offset, &target)).data();
    const void *record = nullptr;
    if (target.Component == state::Key<Material>()) {
        if (const auto *m = r.try_get<const Material>(e)) record = &GetMaterials(r)[m->Index];
    } else if (target.Component == state::Key<MorphWeightRange>()) {
        const auto *weights = r.try_get<const MorphWeightRange>(e);
        if (weights && target.Offset / sizeof(float) + target.Count <= weights->Weights.Count)
            record = r.Resources.get<const GpuBuffers>().MorphWeightBuffer.Get(weights->Weights).data();
    } else ForChannelComponent(target.Component, [&]<class C> {
        if constexpr (std::same_as<C, graph::GeometryCache>)
            if (target.Offset != offsetof(C, SourceTime)) return;
        record = r.try_get<const C>(e);
        if constexpr (std::same_as<C, PosedLocal>)
            if (!record) record = r.try_get<const Transform>(e);
        if constexpr (std::same_as<C, Visibility>) {
            static constexpr uint32_t visible[]{1, 0};
            if (!record) record = &visible[r.all_of<Hidden>(e)];
        }
    });
    return record ? static_cast<const std::byte *>(record) + target.Offset : nullptr;
}

bool ReadField(const state::Registry &r, state::Entity e, const ChannelTarget &target, std::span<float> out) {
    if (target.WideScalar() || out.size() != target.Count) return false;
    const auto *field = FieldData(r, e, target);
    if (!field) return false;
    if (target.Kind == ValueKind::Choice) out.front() = float(*reinterpret_cast<const uint32_t *>(field));
    else if (target.Kind == ValueKind::Bool) out.front() = *reinterpret_cast<const uint32_t *>(field) != 0;
    else std::memcpy(out.data(), field, out.size_bytes());
    return true;
}

double SampleDouble(const AnimationChannel &ch, std::optional<double> seconds) {
    double value = ch.WideRest;
    if (seconds) SampleOperation(ch, *seconds, std::span{&value, 1});
    return value;
}

namespace {
// Share native field conversion between playback, restore, shutter samples and both exporters.
struct FieldSample {
    double Scalar;
    uint32_t Flag;
    float Local[4];

    std::span<const std::byte> Get(const AnimationChannel &ch, std::optional<double> seconds, std::vector<float> &scratch) {
        if (ch.Target.Kind == ValueKind::Integer) {
            Flag = uint32_t(int32_t(SampleDouble(ch, seconds)));
            return std::as_bytes(std::span{&Flag, 1});
        }
        if (ch.Target.Kind == ValueKind::Double) {
            Scalar = SampleDouble(ch, seconds);
            return std::as_bytes(std::span{&Scalar, 1});
        }
        std::span<const float> value = ch.Rest;
        if (seconds) {
            const auto n = ch.Target.Count;
            if (n > std::size(Local)) scratch.resize(n);
            std::span<float> sample{n > std::size(Local) ? scratch.data() : Local, n};
            EvaluateChannel(ch, *seconds, sample);
            value = sample;
        }
        if (value.size() != ch.Target.Count) return {};
        if (ch.Target.Kind == ValueKind::Choice) Flag = uint32_t(value.front());
        else if (ch.Target.Kind == ValueKind::Bool) Flag = value.front() != 0;
        else return std::as_bytes(value);
        return std::as_bytes(std::span{&Flag, 1});
    }
};
} // namespace

void SampleField(const AnimationChannel &ch, std::optional<double> seconds, void *out) {
    FieldSample sample;
    std::vector<float> scratch;
    const auto data = sample.Get(ch, seconds, scratch);
    if (!data.empty()) std::memcpy(out, data.data(), data.size());
}

void WriteField(state::Registry &r, state::Entity e, const AnimationChannel &ch, std::optional<double> seconds, std::vector<float> *scratch) {
    const auto &target = ch.Target;
    if (target.Component == state::Key<PosedLocal>()) return;
    FieldSample sample;
    std::vector<float> local;
    const auto data = sample.Get(ch, seconds, scratch ? *scratch : local);
    if (data.empty()) return;
    const auto *field = FieldData(r, e, target);
    if (!field || std::memcmp(field, data.data(), data.size()) == 0) return;
    if (target.Component == state::Key<graph::Op>()) {
        auto &buffer = r.Resources.get<GpuBuffers>().OpValues.Buffer;
        buffer.Update(data, field - buffer.Contents().data());
        graph::NoteOpInput(r, e, target.Offset);
    } else if (target.Component == state::Key<graph::SubgraphInterface>()) {
        auto value = *graph::PortLiteral(r, e, target.Offset);
        std::memcpy(value.Words.data(), data.data(), data.size());
        graph::SetParameterDefault(r, e, target.Offset, value);
    } else if (target.Component == state::Key<Material>()) {
        const auto offset = uint64_t(r.get<const Material>(e).Index) * sizeof(PBRMaterial) + target.Offset;
        r.Resources.get<MaterialRecords>().Update(data, offset);
        r.Resources.get<RenderChanges>().Materials.emplace(e);
    } else if (target.Component == state::Key<MorphWeightRange>()) {
        auto &buffer = r.Resources.get<GpuBuffers>().MorphWeightBuffer;
        const auto weights = r.get<const MorphWeightRange>(e).Weights;
        std::ranges::copy(data, std::as_writable_bytes(buffer.GetMutable(weights)).begin() + target.Offset);
        r.Resources.get<RenderChanges>().MorphWeights.emplace(e);
    } else ForChannelComponent(target.Component, [&]<class C> {
        if constexpr (std::same_as<C, Visibility>) r.get_or_emplace<C>(e);
        r.patch<C>(e, [&](C &patched) { std::ranges::copy(data, reinterpret_cast<std::byte *>(&patched) + target.Offset); });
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
