#pragma once

#include "CameraTypes.h"
#include "action/Core.h"
#include "gpu/PBRMaterial.h"
#include "scene/WorldTransform.h"

struct SceneLight;
struct Visibility;
struct Material;
enum class PbrInput : uint32_t;

namespace state {
struct Registry;
} // namespace state

namespace animation {
template<typename F>
concept KeyableField = std::floating_point<F> || std::same_as<F, quat> || (action::VectorField<F> && std::floating_point<typename F::value_type>);

template<KeyableField F> constexpr uint16_t FieldCount() {
    if constexpr (std::floating_point<F>) return 1;
    else if constexpr (std::same_as<F, quat>) return 4;
    else return uint16_t(F::ComponentCount);
}
template<KeyableField F> constexpr ValueKind FieldKind() { return std::same_as<F, double> ? ValueKind::Double : std::same_as<F, quat> ? ValueKind::Quaternion :
                                                                                                                                        ValueKind::Float; }

// Transform channels update node poses and PBRMaterial channels update material buffer records.
template<typename C> consteval state::TypeKey StoreOf() {
    if constexpr (std::same_as<C, Transform>) return state::Key<PosedLocal>();
    else if constexpr (std::same_as<C, PBRMaterial>) return state::Key<Material>();
    else return state::Key<C>();
}

template<class C, class F>
concept KeyableMember = KeyableField<F> || std::same_as<F, MaterialAlphaMode> || (std::same_as<F, uint32_t> && (std::same_as<C, SceneLight> || std::same_as<C, Visibility> || std::same_as<C, CameraOptics>));

template<auto Member> constexpr bool MaterialChoice = [] {
    if constexpr (std::same_as<decltype(Member), uint32_t PBRMaterial::*>) return Member == &PBRMaterial::Presence || Member == &PBRMaterial::SpecularWorkflow;
    else return false;
}();

template<auto... Ms>
    requires(KeyableMember<action::detail::first_class<Ms...>, action::detail::last_field<Ms...>> || (MaterialChoice<Ms> || ...))
ChannelTarget Target() {
    using F = action::detail::last_field<Ms...>;
    using C = action::detail::first_class<Ms...>;
    const auto offset = action::detail::FieldOffset<Ms...>();
    if constexpr (std::same_as<F, MaterialAlphaMode>) return {StoreOf<C>(), offset, 1, ValueKind::Choice};
    else if constexpr (std::same_as<F, uint32_t>) return {StoreOf<C>(), offset, 1, std::same_as<C, SceneLight> ? ValueKind::Choice : ValueKind::Bool};
    else return {StoreOf<C>(), offset, FieldCount<F>(), FieldKind<F>()};
}

ChannelTarget SurfaceTarget(PbrInput);
std::array<ChannelTarget, 3> TextureTransformTargets(const PBRMaterial &, const TextureInfo &);

// Return a zero-count target when the entity has no morph weights.
ChannelTarget WeightsTarget(const state::Registry &, state::Entity);

std::array<ChannelTarget, 3> TransformTargets(const state::Registry &, state::Entity);

const std::byte *FieldData(const state::Registry &, state::Entity, const ChannelTarget &);
inline double WideField(const ChannelTarget &t, const std::byte *p) {
    return t.Kind == ValueKind::Integer ? double(*reinterpret_cast<const int32_t *>(p)) : *reinterpret_cast<const double *>(p);
}
double SampleDouble(const AnimationChannel &, std::optional<double>);
void SampleField(const AnimationChannel &, std::optional<double> seconds, void *out);
// Use the same storage rules for live components and parameters sampled into local copies.
template<class C> void WithField(C &record, const ChannelTarget &target, auto visit) {
    using Byte = std::conditional_t<std::is_const_v<C>, const std::byte, std::byte>;
    auto *field = reinterpret_cast<Byte *>(&record) + target.Offset;
    if constexpr (requires { WithDimension(record, field, target.Count, visit); }) WithDimension(record, field, target.Count, visit);
    else visit(field);
}
template<class C> void ApplyChannel(C &record, const AnimationChannel &channel, std::optional<double> seconds = {}) {
    if (channel.Target.Component == StoreOf<C>()) WithField(record, channel.Target, [&](void *out) { SampleField(channel, seconds, out); });
}
bool IsChannelStore(state::TypeKey);
InputChoice ReadChoice(const state::Registry &, state::Entity, const ChannelTarget &);
std::string FieldLabel(const state::Registry &, state::Entity, const ChannelTarget &);

// Read the current value, using Transform for a missing pose, and return false for absent fields.
bool ReadField(const state::Registry &, state::Entity, const ChannelTarget &, std::span<float> out);
// The value the field returns to when the active animation stops
bool ReadRest(const state::Registry &, state::Entity, const ChannelTarget &, std::span<float> out);
// Write changed values only for non-pose targets.
// Poses derive from Transform and active channels.
void WriteField(state::Registry &, state::Entity, const AnimationChannel &, std::optional<double> seconds = {}, std::vector<float> *scratch = nullptr);

// Allow float rounding and either quaternion sign.
bool SameValue(const ChannelTarget &, std::span<const float>, std::span<const float>);
} // namespace animation
