#pragma once

#include "action/ActionSchema.h"
#include "action/Emit.h"
#include "viewport/ViewportDisplay.h"

#include <variant>

namespace state {
struct DirtySet;
}

namespace action {
struct OnActive {};
struct OnSelected {};
struct OnSelectedDelta {}; // Apply the active target's drag delta to each selected target.
using Target = std::variant<OnActive, OnSelected, OnSelectedDelta, state::Entity>;

// Compute each preview and replay from the same initial field value plus delta.
struct DragFieldStart {
    state::TypeId Comp;
    uint16_t Offset, Size;
    std::array<std::byte, 16> Bytes; // Fits the widest Update field, a vec4
};

template<typename F>
concept ScalarField = std::floating_point<F> || (std::integral<F> && !std::same_as<F, bool>);
template<typename F>
concept VectorField = requires { F::ComponentCount; } && ScalarField<typename F::value_type>;
template<typename F>
concept RotationField = std::same_as<F, quat>;
template<typename F> inline constexpr bool DeltaField = ScalarField<F> || VectorField<F> || RotationField<F>;

template<typename F> struct LimitOf {
    using Type = F;
};
template<VectorField F> struct LimitOf<F> {
    using Type = F::value_type;
};
template<typename F> using Limit = LimitOf<F>::Type;
template<typename F> inline constexpr int Components = 1;
template<VectorField F> inline constexpr int Components<F> = int(F::ComponentCount);

// Use the field type's extremes for open bounds.
template<typename F> constexpr Limit<F> LowerBound(const FieldSpec &spec) { return spec.HasMin() ? Limit<F>(spec.Min) : std::numeric_limits<Limit<F>>::lowest(); }
template<typename F> constexpr Limit<F> UpperBound(const FieldSpec &spec) { return spec.HasMax() ? Limit<F>(spec.Max) : std::numeric_limits<Limit<F>>::max(); }
template<typename F> constexpr F ClampField(F v, const FieldSpec &spec) {
    const auto lo = LowerBound<F>(spec), hi = UpperBound<F>(spec);
    if constexpr (VectorField<F>) {
        for (int c = 0; c < Components<F>; ++c) v[c] = std::clamp(v[c], lo, hi);
        return v;
    } else {
        return std::clamp(v, lo, hi);
    }
}

// Clamp updates to field bounds on every target.
template<typename T>
struct Update {
    Target Target{OnActive{}};
    state::TypeKey ComponentType;
    uint16_t Offset;
    T Value;
};

// Initialize missing components from domain defaults before assignment.
template<typename Component, typename Field>
struct PatchFields {
    uint16_t Offset;
    Field Value;
    state::Entity Entity{state::Null};
};

struct DestroyEntity {
    state::Entity Entity;
};

template<typename T> inline constexpr bool IsUpdate = false;
template<typename T> inline constexpr bool IsUpdate<Update<T>> = true;
template<typename T> inline constexpr bool IsPatchFields = false;
template<typename C, typename F> inline constexpr bool IsPatchFields<PatchFields<C, F>> = true;

namespace detail {
// A non-virtual data-member pointer's bit pattern is the byte offset.
constexpr std::ptrdiff_t MemPtrOffset(auto p) { return std::bit_cast<std::ptrdiff_t>(p); }
template<typename T, size_t I>
std::ptrdiff_t MemPtrOffset(field::At<T, I>) {
    static const auto offset = [] {
        const T value{};
        auto &[... members] = value;
        return reinterpret_cast<const std::byte *>(&members...[I]) - reinterpret_cast<const std::byte *>(&value);
    }();
    return offset;
}

template<auto... Ms>
uint16_t FieldOffset() { return uint16_t((MemPtrOffset(Ms) + ...)); }

template<auto M, auto...> inline constexpr auto first_v = M;
template<auto... Ms> inline constexpr auto last_v = (Ms, ...);
template<auto... Ms> using first_class = field::Owner<first_v<Ms...>>;
template<auto... Ms> using last_field = field::Type<last_v<Ms...>>;
} // namespace detail

// Identify enums by component and offset and encode as equal-width unsigned integers.
template<typename F>
concept EnumeratedField = std::is_enum_v<F> && field::Enumerated<F>;
template<typename F> struct UpdateValueOf {
    using Type = F;
};
template<EnumeratedField F> struct UpdateValueOf<F> {
    static_assert(sizeof(F) == 1 || sizeof(F) == 4, "An enumerated field in an Update must be one or four bytes");
    using Type = std::conditional_t<sizeof(F) == 1, uint8_t, uint32_t>;
};
template<typename F> using UpdateValue = UpdateValueOf<F>::Type;
template<typename F> constexpr UpdateValue<F> ToUpdateValue(F v) { return UpdateValue<F>(v); }

using Core = std::variant<
    Update<bool>, Update<uint8_t>, Update<uint32_t>, Update<float>, Update<double>,
    Update<vec2>, Update<uvec2>, Update<vec3>, Update<vec4>, Update<quat>, Update<state::Entity>,
    Update<std::optional<uint32_t>>, Update<std::optional<float>>, Update<std::optional<vec3>>, Update<std::optional<MotionBlur>>,
    DestroyEntity>;
void Append(Destination, Core);

// Return no action for an invalid component or field address.
std::optional<Core> ReadUpdate(const state::Registry &, state::Entity, state::TypeKey, uint16_t offset);
std::optional<state::TypeId> UpdatedType(state::TypeKey component);
// Copy the base component with the specified field bytes only if the base component exists.
void StoreField(state::Registry &, state::Entity, state::Entity base, state::TypeKey, uint16_t offset, const std::array<uint32_t, 4> &words);
// Track removals of components readable by ReadUpdate.
void TrackFieldRemovals(state::DirtySet &);
state::Entity ActiveUpdateTarget(const state::Registry &, state::TypeKey component);
void Apply(state::Registry &, const Core &);
// Exclude workspace updates from recording.
bool IsRecordable(const Core &);
} // namespace action
