#include "animation/Fields.h"
#include "action/Dispatch.h"
#include "animation/AnimationChanges.h"
#include "animation/Clips.h"
#include "audio/AudioSamples.h"

#include "animation/MorphWeights.h"
#include "graph/MaterialGraphs.h"
#include "graph/OpNodes.h"
#include "object/ObjectOps.h"
#include "render/GpuBufferOps.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "render/RenderChanges.h"
#include "render/SurfaceFields.h"

namespace animation {
namespace {
using ChannelComponents = decltype(Concat(TypeList<PosedLocal, BoneDelta, CameraOptics, AudioEmitter, SceneLight, ImageLight, Visibility, graph::GeometryCache>{}, primitive::AnimatedShapes{}));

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

InputChoice ReadChoice(const state::Registry &r, state::Entity e, const ChannelTarget &target) {
    if (target.Component == state::Key<graph::SubgraphInterface>()) {
        const auto *port = graph::NodePortOf(r, e, target.Offset);
        return port && port->Text ? *port->Text : std::string{};
    }
    const auto &op = r.get<const graph::Op>(e);
    const auto name = graph::ChoiceName(op, target.Offset);
    if (target.Kind == ValueKind::Image) {
        const auto *read = graph::ImageInputOf(r, op, name);
        return read ? *read : ImageRead{};
    }
    if (auto *text = graph::TextInputOf(r, op, name)) return *text;
    if (name == "sourceColorSpace") {
        const auto *read = graph::ImageInputOf(r, op, "file");
        return std::string{!read || read->Auto ? "auto" : read->Srgb ? "sRGB" :
                                                                       "raw"};
    }
    const auto &lib = mx::Libraries();
    for (const auto d : mx::NodeDeclarations(lib, op.Node))
        for (const auto &port : lib.Declarations[d].Inputs)
            if (port.Name == name)
                if (const auto *s = std::get_if<std::string>(&port.Default)) return *s;
    return std::string{};
}
std::string FieldLabel(const state::Registry &r, state::Entity e, const ChannelTarget &target) {
    if (StackChannel(target)) {
        if (const auto *op = r.get<const TransformStack>(e).Find(target.Offset)) return op->Name();
    }
    if (target.Component == state::Key<graph::SubgraphInterface>()) return graph::PortOf(r, e, target.Offset)->Name;
    if (target.Discrete()) return std::string{graph::ChoiceName(r.get<const graph::Op>(e), target.Offset)};
    if (target.Component == state::Key<graph::Op>()) return graph::SocketOf(r, e, target.Offset).Name;
    if (target.Component == state::Key<Material>()) {
        if (target.Offset == offsetof(PBRMaterial, BaseColorFactor) + sizeof(vec3)) return "Material: Opacity";
        return "Material: " + action::FieldAt<PBRMaterial>(target.Offset).Path;
    }
    if (target.Component == state::Key<MorphWeightRange>()) return "Morph weights";
    if (target.Component == state::Key<primitive::Plane>()) return primitive::PlaneDimensions[target.Offset / sizeof(float)];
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
    const std::byte *field = nullptr;
    const auto read = [&](const auto *record) {
        if (record) WithField(*record, target, [&](const void *p) { field = static_cast<const std::byte *>(p); });
    };
    if (target.Component == state::Key<Material>()) {
        if (const auto *m = r.try_get<const Material>(e)) read(&GetMaterials(r)[m->Index]);
    } else if (target.Component == state::Key<MorphWeightRange>()) {
        const auto *weights = r.try_get<const MorphWeightRange>(e);
        if (weights && target.Offset / sizeof(float) + target.Count <= weights->Weights.Count)
            read(r.Resources.get<const GpuBuffers>().MorphWeightBuffer.Get(weights->Weights).data());
    } else ForChannelComponent(target.Component, [&]<class C> {
        if constexpr (std::same_as<C, graph::GeometryCache>)
            if (target.Offset != offsetof(C, SourceTime)) return;
        read(r.try_get<const C>(e));
        if constexpr (std::same_as<C, PosedLocal>)
            if (!field) read(r.try_get<const Transform>(e));
        if constexpr (std::same_as<C, Visibility>) {
            static constexpr uint32_t visible[]{1, 0};
            if (!field) read(&visible[r.all_of<Hidden>(e)]);
        }
    });
    return field;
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

bool ReadRest(const state::Registry &r, state::Entity e, const ChannelTarget &target, std::span<float> out) {
    if (!ReadField(r, e, target, out)) return false;
    for (const auto &ch : ChannelsOf(ActiveClip(r, e))) {
        if (ch.Target.Component != target.Component) continue;
        // A channel can hold one weight or all of them.
        for (size_t i = 0; i < ch.Rest.size(); ++i)
            if (const auto at = ch.Target.Offset / sizeof(float) + i - target.Offset / sizeof(float); at < out.size()) out[at] = ch.Rest[i];
    }
    return true;
}

double SampleDouble(const AnimationChannel &ch, std::optional<double> seconds) {
    double value = ch.WideRest;
    if (seconds) SampleOperation(ch, *seconds, std::span{&value, 1});
    return value;
}

// Convert numeric samples to the field's storage type before comparing or writing bytes.
static void WithSample(const AnimationChannel &ch, std::optional<double> seconds, std::vector<float> *scratch, auto visit) {
    const auto &target = ch.Target;
    if (target.Kind == ValueKind::Integer) return visit(BytesOf(int32_t(SampleDouble(ch, seconds))));
    if (target.Kind == ValueKind::Double) return visit(BytesOf(SampleDouble(ch, seconds)));
    float local[4];
    std::vector<float> large;
    std::span<const float> values = ch.Rest;
    if (seconds) {
        auto &storage = scratch ? *scratch : large;
        if (target.Count > std::size(local)) storage.resize(target.Count);
        std::span<float> sample{target.Count > std::size(local) ? storage.data() : local, target.Count};
        EvaluateChannel(ch, *seconds, sample);
        values = sample;
    }
    if (values.size() != target.Count) return;
    if (target.Kind == ValueKind::Choice) return visit(BytesOf(uint32_t(values.front())));
    if (target.Kind == ValueKind::Bool) return visit(BytesOf(uint32_t(values.front() != 0)));
    visit(BytesOf(values));
}

void SampleField(const AnimationChannel &ch, std::optional<double> seconds, void *out) {
    WithSample(ch, seconds, nullptr, [&](auto data) { std::memcpy(out, data.data(), data.size()); });
}

void WriteField(state::Registry &r, state::Entity e, const AnimationChannel &ch, std::optional<double> seconds, std::vector<float> *scratch) {
    const auto &target = ch.Target;
    if (target.Component == state::Key<PosedLocal>()) return;
    if (target.Discrete()) {
        const auto &choice = ch.Choice(seconds);
        if (ReadChoice(r, e, target) == choice) return;
        if (target.Component == state::Key<graph::SubgraphInterface>()) return graph::SetInputText(r, e, target.Offset, std::get<std::string>(choice));
        auto &op = r.edit<graph::Op>(e);
        const std::string name{graph::ChoiceName(op, target.Offset)};
        if (const auto *read = std::get_if<ImageRead>(&choice)) op.Images.insert_or_assign(name, *read);
        else op.Texts.insert_or_assign(name, std::get<std::string>(choice));
        if (op.Node == "geompropvalue" && r.all_of<graph::MaterialGraph>(graph::GraphOf(r, e))) graph::NoteAttributeName(r);
        else if (op.Node != "image" && op.Node != "UsdUVTexture" && op.Node != "tiledimage") r.patch<graph::Op>(e);
        return;
    }
    WithSample(ch, seconds, scratch, [&](std::span<const std::byte> data) {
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
            if constexpr (graph::Generator<C>) r.Resources.get<AnimationChanges>().Dimensions.push_back(e);
            const auto write = [&](C &value) { WithField(value, target, [&](void *out) { std::memcpy(out, data.data(), data.size()); }); };
            if constexpr (std::same_as<C, AudioEmitter>) {
                auto value = r.get<C>(e);
                write(value);
                StoreEmitter(r, e, std::move(value));
            } else r.patch<C>(e, write);
            if constexpr (std::same_as<C, Visibility>) ApplyVisibility(r, e);
        });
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
