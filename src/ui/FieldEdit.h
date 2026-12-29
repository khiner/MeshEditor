#pragma once

// Record one gesture per field edit.
// Edit{R} targets the active entity or the selection with Alt, and Edit{R, E} targets E.
// PatchEdit{value} patches the active entity and ValueEdit{value} edits in place.

#include "Variant.h"
#include "action/Build.h"
#include "animation/Fields.h"
#include "animation/Keying.h"
#include "graph/ItemGraph.h"
#include "numeric/Angles.h"
#include "scene/RotationUi.h"
#include "state/Registry.h"

#include "ui/ScopedID.h"

namespace ui {
using numeric::Degrees;

// Reserve Alt for selection edits and use Shift for 0.05x drag precision.
inline float DragSpeed(float speed) { return ImGui::GetIO().KeyShift ? speed * 0.05f : speed; }
inline bool DragFloat(const char *label, float *v, float speed = 1.f, float lo = 0.f, float hi = 0.f, const char *fmt = "%.3f") {
    return ImGui::DragFloat(label, v, DragSpeed(speed), lo, hi, fmt, ImGuiSliderFlags_NoSpeedTweaks);
}

// Apply Alt-modified drags as per-entity deltas and other Alt-modified edits as copied values.
action::Target TargetFromAlt(bool delta_capable = false);

// Return no keying state for fields unavailable to animation on this entity.
std::optional<animation::ChannelState> QueryKey(const state::Registry &, state::Entity, const ChannelTarget &);

// Pointers to hovered item details have static lifetime.
struct FieldInfo {
    const char *Label{}, *Path{}, *Type{}, *Help{}, *Status{};
    const FieldSpec *Spec{};
    bool Selection{}; // Alt applies the edit to every selected entity
    std::optional<animation::ChannelState> Key{};
};
inline FieldInfo Hovered{};
inline void Describe(const char *label, const char *help) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) Hovered = {.Label = label, .Help = help};
}

// Scope the shared field widgets to the object inspector. Other editors keep their native layout.
struct PropertyGroup;
struct PropertySheet {
    explicit PropertySheet(std::string_view search);
    ~PropertySheet();
    std::string_view Search;
    bool Whole{}, Found{};
    const char *Pending{};
    PropertyGroup *Group{};
    float Left{}, LabelWidth{}, KeyX{};
    static inline PropertySheet *Current{};
    static bool InRow() { return Current && Current->KeyX; }
    bool Matches(std::string_view label, const char *terms = nullptr) const;
    void Reveal();
};

// During search defer headers until a visible row matches. Compound editors can match as one control.
bool PropertySection(const char *name, bool expanded = false, const char *terms = nullptr);
bool PropertyMatches(std::string_view label);
struct PropertyGroup {
    explicit PropertyGroup(const char *name, const char *terms = nullptr, bool expanded = false);
    ~PropertyGroup();
    void Reveal();
    explicit operator bool() const { return Open || Pending; }
    const char *Pending{};
    PropertyGroup *Parent{};
    bool Open{}, Whole{};
};

struct PropertyRow {
    enum Layout { Standard,
                  WithButton };
    explicit PropertyRow(const char *label, Layout layout = Standard, std::string_view terms = {});
    ~PropertyRow();
    const char *Label;
    float PreviousKeyX{};
    bool Aligned{}, Hovered{};
    explicit operator bool() const { return Label; }
};

namespace detail {
inline bool CompositeGestureOpen{false};
inline std::optional<animation::ChannelState> RunKey{};
inline bool RunSelection{false};

// Continue, cancel or commit the last item's gesture and return a target only for staged changes.
std::optional<action::Target> FieldGesture(bool changed, bool selection, bool delta_capable);

// Return a zero-count target for fields unavailable to animation.
template<auto... Ms>
ChannelTarget Channel() {
    if constexpr (requires { animation::Target<Ms...>(); }) {
        if (const auto target = animation::Target<Ms...>(); animation::IsChannelStore(target.Component)) return target;
    }
    return {};
}
} // namespace detail

// Tint animated fields green, current keys yellow and changed values orange within this scope.
struct KeyTint {
    explicit KeyTint(const std::optional<animation::ChannelState> &);
    ~KeyTint();
    int Pushed{0};
};

// Show a dot for no channel, a diamond for a channel and a filled diamond for a key at this frame.
// The object inspector always keys the displayed object, even while pinned or posing bones.
void KeyDecorator(const state::Registry &, state::Entity, const ChannelTarget &, const animation::ChannelState &, bool interactive = true, const std::function<void()> &prepare = {});
void KeyedRow(const state::Registry &r, state::Entity entity, const ChannelTarget &target, const char *label, auto draw) {
    PropertyRow row{label};
    if (!row) return;
    const auto key = QueryKey(r, entity, target);
    {
        const KeyTint tint{key};
        draw(row.Label);
    }
    if (key) KeyDecorator(r, entity, target, *key);
}

void FieldPromotionMenu(const state::Registry &, const graph::PromotedField &);

namespace detail {
bool RunWidget(const std::optional<animation::ChannelState> &state, auto widget, bool selection, bool delta_capable, bool interactive, auto emit) {
    RunKey = state;
    RunSelection = selection;
    const KeyTint tint{state};
    const bool changed = widget();
    if (interactive)
        if (const auto target = FieldGesture(changed, selection, delta_capable)) emit(*target);
    return changed;
}

// Stage widget changes through emit(scope, v) and apply keying colors and controls to animated targets.
bool RunField(state::Registry &r, state::Entity entity, const ChannelTarget &channel, auto v, auto widget, bool selection, bool delta_capable, auto emit, const graph::PromotedField *promoted = nullptr) {
    const auto state = channel.Count ? QueryKey(r, entity, channel) : std::nullopt;
    const bool changed = RunWidget(state, [&] { return widget(v); }, selection, delta_capable, true, [&](auto target) { emit(target, v); });
    if (promoted) FieldPromotionMenu(r, *promoted);
    if (state) KeyDecorator(r, entity, channel, *state);
    return changed;
}
} // namespace detail

inline void NoteGesture(bool edited, bool &changed, bool &finished) {
    changed |= edited;
    finished |= ImGui::IsItemDeactivatedAfterEdit() || (edited && !ImGui::IsItemActive());
    if (ImGui::IsItemDeactivated() && !ImGui::IsItemDeactivatedAfterEdit()) action::Cancel();
}

// Group a composite editor into one recorded action per drag.
void Gesture(bool changed, auto &&make) {
    if (changed) {
        action::Emit(make(), action::Phase::Stage);
        detail::CompositeGestureOpen = true;
    } else if (detail::CompositeGestureOpen && !ImGui::IsAnyItemActive()) {
        action::Commit();
        detail::CompositeGestureOpen = false;
    }
}

template<typename F>
consteval ImGuiDataType ImGuiDt() {
    if constexpr (std::same_as<F, int8_t>) return ImGuiDataType_S8;
    else if constexpr (std::same_as<F, uint8_t>) return ImGuiDataType_U8;
    else if constexpr (std::same_as<F, int16_t>) return ImGuiDataType_S16;
    else if constexpr (std::same_as<F, uint16_t>) return ImGuiDataType_U16;
    else if constexpr (std::same_as<F, int32_t>) return ImGuiDataType_S32;
    else if constexpr (std::same_as<F, uint32_t>) return ImGuiDataType_U32;
    else if constexpr (std::same_as<F, int64_t>) return ImGuiDataType_S64;
    else if constexpr (std::same_as<F, uint64_t>) return ImGuiDataType_U64;
    else if constexpr (std::same_as<F, float>) return ImGuiDataType_Float;
    else if constexpr (std::same_as<F, double>) return ImGuiDataType_Double;
    else static_assert(false, "ImGuiDt: unsupported scalar type");
}

// Append the unit symbol to Format or the conversion derived from Digits, such as "%.3f m".
template<typename C> std::array<char, 24> NumberFormat(const FieldSpec &spec) {
    std::array<char, 24> out{};
    const auto *symbol = UnitSymbol(spec.Unit).data();
    if (spec.Format) snprintf(out.data(), out.size(), "%s%s", spec.Format, symbol);
    else if constexpr (std::floating_point<C>) snprintf(out.data(), out.size(), "%%.%uf%s", unsigned(spec.Digits.value_or(UnitDigits(spec.Unit))), symbol);
    else snprintf(out.data(), out.size(), "%s%s", std::signed_integral<C> ? "%d" : "%u", symbol);
    return out;
}

template<typename T> struct OptionalTraits {
    static constexpr bool Is = false;
    using Value = T;
};
template<typename T> struct OptionalTraits<std::optional<T>> {
    static constexpr bool Is = true;
    using Value = T;
};

template<typename T> T InitialValue(const FieldSpec &spec) {
    if constexpr (action::ScalarField<T> || action::VectorField<T>) {
        using L = action::Limit<T>;
        if (!std::isnan(spec.Initial)) return T(L(spec.Initial));
        return T(std::clamp(L{}, action::LowerBound<T>(spec), action::UpperBound<T>(spec)));
    } else {
        return T{};
    }
}

template<typename F>
inline constexpr bool DrawableField = std::is_arithmetic_v<F> || std::is_enum_v<F> || action::VectorField<F> || std::same_as<F, quat> || std::same_as<F, mat3> || std::same_as<F, mat4>;
template<typename T> inline constexpr bool DrawableField<std::optional<T>> = DrawableField<T>;

// Keep all axes in one field for dragging, undo and keying.
inline bool AxisFields(const char *label, std::string_view axes, auto draw) {
    using namespace ImGui;
    const ui::ScopedID id{label};
    BeginGroup();
    PushStyleVarY(ImGuiStyleVar_ItemSpacing, 1.f);
    bool changed = false;
    for (int i = 0; i < int(axes.size()); ++i) {
        const ui::ScopedID component{i};
        const ImVec2 pos = GetCursorScreenPos();
        const float x = pos.x - GetStyle().ItemInnerSpacing.x - GetFontSize();
        GetWindowDrawList()->AddText({x, pos.y + GetStyle().FramePadding.y}, GetColorU32(ImGuiCol_Text), &axes[i], &axes[i] + 1);
        changed |= draw(i);
    }
    PopStyleVar();
    EndGroup();
    return changed;
}

// Preserve the last rotation representation (quaternion, XYZ Euler degrees or axis-angle).
inline bool RotationWidget(const char *label, quat &rotation) {
    using namespace ImGui;
    auto *storage = GetStateStorage();
    ui::ScopedID fieldID{label};
    const auto mode_key = GetID("mode"), active_key = GetID("active"), value_key = GetID("value");
    int mode = storage->GetInt(mode_key, 0);
    static constexpr const char *Modes[]{"Quaternion (XYZW)", "XYZ Euler (deg)", "Axis Angle (deg)"};
    static constexpr const char *Compact[]{"Quaternion", "XYZ Euler", "Axis Angle"};
    if (Combo("##mode", &mode, PropertySheet::InRow() ? Compact : Modes, IM_ARRAYSIZE(Modes))) storage->SetInt(mode_key, mode);
    if (!std::string_view{label}.starts_with("##")) {
        SameLine();
        TextUnformatted(label);
    }
    auto ui = ToUiVariant(rotation, size_t(mode));
    // Retain the displayed values while dragging to avoid rotation conversion errors.
    const bool changed = std::visit([&]<typename R>(R &v) {
        constexpr bool euler = std::same_as<R, RotationEuler>, axis_angle = std::same_as<R, RotationAxisAngle>;
        constexpr std::string_view axes = axis_angle ? "XYZA" : (euler ? "XYZ" : "XYZW");
        if (storage->GetBool(active_key))
            for (ImGuiID i = 0; i < axes.size(); ++i) v.Value[i] = storage->GetFloat(value_key + i);

        bool edited, active;
        if (PropertySheet::InRow()) {
            edited = AxisFields("##value", axes, [&](int i) {
                const bool degrees = euler || (axis_angle && i == 3);
                return ui::DragFloat("##component", &v.Value[i], degrees ? 1.f : .01f, 0, 0, degrees ? "%.3f°" : "%.3f");
            });
            active = IsItemActive();
        } else {
            edited = DragScalarN(axis_angle ? "##axis" : "##value", ImGuiDataType_Float, &v.Value[0], axis_angle ? 3 : int(axes.size()), DragSpeed(euler ? 1.f : .01f), nullptr, nullptr, "%.3f", ImGuiSliderFlags_NoSpeedTweaks);
            active = IsItemActive();
            if constexpr (axis_angle) {
                edited |= ui::DragFloat("##angle", &v.Value.w, 1.f);
                active |= IsItemActive();
            }
        }
        storage->SetBool(active_key, active);
        if (active)
            for (ImGuiID i = 0; i < axes.size(); ++i) storage->SetFloat(value_key + i, v.Value[i]);
        return edited;
    },
                                    ui);
    if (changed) rotation = ToRotation(ui);
    return changed;
}

// Display enum labels for an unsigned integer value.
template<std::unsigned_integral V>
bool DrawChoice(const char *label, V &v, std::span<const uint32_t> values, std::span<const char *const> labels) {
    auto i = int(std::ranges::find(values, uint32_t(v)) - values.begin());
    if (!ImGui::Combo(label, &i, labels.data(), int(labels.size()))) return false;
    v = V(values[size_t(i)]);
    return true;
}

// Edit empty enums as integers, radians in degrees and optional values with a presence checkbox.
template<typename F>
bool DrawField(const char *label, F &v, const FieldSpec &spec) {
    if constexpr (OptionalTraits<F>::Is) {
        ui::ScopedID fieldID{label};
        ImGui::BeginGroup();
        bool present = v.has_value();
        bool changed = ImGui::Checkbox("##present", &present);
        if (changed) {
            if (present) v = InitialValue<typename F::value_type>(spec);
            else v.reset();
        }
        if (v) {
            if (!PropertySheet::InRow() || !action::VectorField<typename F::value_type>) {
                ImGui::SameLine();
                if (PropertySheet::InRow()) ImGui::SetNextItemWidth(std::max(1.f, ImGui::CalcItemWidth() - ImGui::GetFrameHeight() - ImGui::GetStyle().ItemSpacing.x));
            }
            changed |= DrawField(label, *v, spec);
        } else if (!std::string_view{label}.starts_with("##")) {
            ImGui::SameLine();
            ImGui::TextUnformatted(label);
        }
        ImGui::EndGroup();
        return changed;
    } else if constexpr (std::same_as<F, bool>) {
        return ImGui::Checkbox(label, &v);
    } else if constexpr (std::is_enum_v<F>) {
        constexpr auto &values = field::EnumValues<F>;
        constexpr auto &names = field::EnumLabels<F>;
        if constexpr (values.empty()) {
            auto underlying = std::to_underlying(v);
            if (!DrawField(label, underlying, spec)) return false;
            v = F(underlying);
            return true;
        } else {
            auto i = int(std::ranges::find(values, v) - values.begin());
            if (!ImGui::Combo(label, &i, names.data(), int(names.size()))) return false;
            v = values[size_t(i)];
            return true;
        }
    } else if constexpr (std::same_as<F, quat>) {
        ImGui::BeginGroup();
        const bool changed = RotationWidget(label, v);
        ImGui::EndGroup();
        return changed;
    } else if constexpr (std::same_as<F, mat3> || std::same_as<F, mat4>) {
        constexpr int N = std::same_as<F, mat3> ? 3 : 4;
        ui::ScopedID matrixID{label};
        ImGui::BeginGroup();
        bool changed = false;
        for (int row = 0; row < N; ++row) {
            std::array<float, N> values;
            for (int column = 0; column < N; ++column) values[column] = v[column][row];
            ui::ScopedID rowID{row};
            if (ImGui::DragScalarN(row == 0 ? label : "##row", ImGuiDataType_Float, values.data(), N, DragSpeed(spec.Speed), nullptr, nullptr, "%.3f", ImGuiSliderFlags_NoSpeedTweaks)) {
                for (int column = 0; column < N; ++column) v[column][row] = values[column];
                changed = true;
            }
        }
        ImGui::EndGroup();
        return changed;
    } else if constexpr (action::ScalarField<F> || action::VectorField<F>) {
        using C = action::Limit<F>;
        if constexpr (std::integral<F>) {
            if (spec.Widget == FieldWidget::Checkbox) {
                bool on = v != 0;
                if (!ImGui::Checkbox(label, &on)) return false;
                v = on ? 1 : 0;
                return true;
            }
        }
        if constexpr (std::same_as<F, vec3> || std::same_as<F, vec4>) {
            if (spec.Widget == FieldWidget::Color) {
                const auto flags = PropertySheet::InRow() ? ImGuiColorEditFlags_NoInputs : ImGuiColorEditFlags_None;
                if constexpr (std::same_as<F, vec3>) return ImGui::ColorEdit3(label, &v.x, flags);
                else return ImGui::ColorEdit4(label, &v.x, flags);
            }
        }
        if constexpr (action::VectorField<F>) {
            if (PropertySheet::InRow()) return AxisFields(label, std::string_view{"XYZW", action::Components<F>}, [&](int i) { return DrawField("##component", v[i], spec); });
        }
        C lo = action::LowerBound<F>(spec), hi = action::UpperBound<F>(spec);
        const bool radians = spec.Unit == FieldUnit::Radians;
        const auto number_format = NumberFormat<C>(spec);
        const char *format = number_format.data();
        const bool slider = spec.Widget == FieldWidget::Slider || (spec.Widget == FieldWidget::Auto && spec.HasMin() && spec.HasMax());
        const ImGuiSliderFlags scale = spec.Scale == FieldScale::Logarithmic ? ImGuiSliderFlags_Logarithmic : ImGuiSliderFlags_None;
        // Sliders use soft bounds and typed values use hard bounds.
        if (spec.HasSoftRange() && spec.Widget == FieldWidget::Auto && !radians) {
            const auto soft_lo = C(spec.SoftMin), soft_hi = C(spec.SoftMax);
            if (!ImGui::SliderScalarN(label, ImGuiDt<C>(), &v, action::Components<F>, &soft_lo, &soft_hi, format, scale)) return false;
            auto *components = reinterpret_cast<C *>(&v);
            for (int i = 0; i < action::Components<F>; ++i) components[i] = std::clamp(components[i], lo, hi);
            return true;
        }
        if constexpr (std::same_as<F, float>) {
            if (radians) {
                lo = Degrees(lo);
                hi = Degrees(hi);
                if (slider) return ImGui::SliderAngle(label, &v, lo, hi, format, scale | ImGuiSliderFlags_AlwaysClamp);
                float degrees = Degrees(v);
                if (!ImGui::DragFloat(label, &degrees, DragSpeed(spec.Speed), lo, hi, format, scale | ImGuiSliderFlags_NoSpeedTweaks | ImGuiSliderFlags_AlwaysClamp)) return false;
                v = numeric::Radians(degrees);
                return true;
            }
        }
        if (slider) return ImGui::SliderScalarN(label, ImGuiDt<C>(), &v, action::Components<F>, &lo, &hi, format, scale | ImGuiSliderFlags_AlwaysClamp);
        return ImGui::DragScalarN(label, ImGuiDt<C>(), &v, action::Components<F>, DragSpeed(spec.Speed), spec.Bounded() ? &lo : nullptr, spec.Bounded() ? &hi : nullptr, format, scale | ImGuiSliderFlags_NoSpeedTweaks | ImGuiSliderFlags_AlwaysClamp);
    } else {
        static_assert(false, "DrawField: unsupported field type");
    }
}

// Edits a computed value through its action, using the standard field widget and gesture handling.
template<typename T>
void ActionField(const char *label, T value, auto make_action, const FieldSpec &spec = {}, bool interactive = true) {
    PropertyRow row{label};
    if (!row) return;
    const bool changed = DrawField(row.Label, value, spec);
    if (row.Hovered || ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) Hovered = {.Label = label, .Path = label, .Type = field::TypeName<T>.c_str(), .Help = spec.Help};
    if (interactive && detail::FieldGesture(changed, false, false)) action::Emit(make_action(value), action::Phase::Stage);
}

// Provide Run<Ms...>(widget, delta_capable) to read a field and stage widget changes.
template<auto... Prefix>
struct FieldWidgets {
    template<auto... Ms> using Field = action::detail::last_field<Prefix..., Ms...>;

    template<auto... Members>
    void DrawEach(this auto &&self) { (self.template Draw<Members>(), ...); }

    template<auto... Ms>
    bool Draw(this auto &&self, const char *label = nullptr) {
        using F = Field<Ms...>;
        constexpr auto &spec = field::ChainSpecOf<Prefix..., Ms...>;
        static_assert(spec.Widget != FieldWidget::Color || std::same_as<F, vec3> || std::same_as<F, vec4>, "Edit::Draw: a color field must be a vec3 or vec4");
        static_assert(spec.Widget != FieldWidget::Slider || (spec.HasMin() && spec.HasMax()), "Edit::Draw: a slider field must declare both Min and Max");
        return self.template Draw<Ms...>([&](const char *name, F &v) { return DrawField(name, v, spec); }, label);
    }

    template<auto... Ms, typename Widget>
        requires std::invocable<Widget &, const char *, Field<Ms...> &>
    bool Draw(this auto &&self, Widget widget, const char *label = nullptr) {
        using F = Field<Ms...>;
        constexpr auto &spec = field::ChainSpecOf<Prefix..., Ms...>;
        PropertyRow row{label ? label : field::ChainLabel<Prefix..., Ms...>.c_str()};
        if (!row) return false;
        detail::RunKey.reset();
        detail::RunSelection = false;
        return self.template Run<Ms...>([&](F &v) {
            const bool changed = widget(row.Label, v);
            if (row.Hovered || ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                Hovered = {
                    .Label = field::ChainLabel<Prefix..., Ms...>.c_str(),
                    .Path = field::ChainPath<Prefix..., Ms...>.c_str(),
                    .Type = field::TypeName<typename OptionalTraits<F>::Value>.c_str(),
                    .Help = spec.Help,
                    .Spec = &spec,
                    .Selection = detail::RunSelection,
                    .Key = detail::RunKey,
                };
                if constexpr (requires { self.Status; }) Hovered.Status = self.Status;
            }
            return changed;
        },
                                        /*delta_capable=*/true);
    }

    template<auto M>
    void Section() {
        ImGui::SeparatorText(field::ChainLabel<Prefix..., M>.c_str());
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            constexpr auto &spec = field::ChainSpecOf<Prefix..., M>;
            Hovered = {.Label = field::ChainLabel<Prefix..., M>.c_str(), .Path = field::ChainPath<Prefix..., M>.c_str(), .Help = spec.Help};
        }
    }
};

// Edits component fields on an entity through Update actions.
template<auto... Prefix>
struct Edit : FieldWidgets<Prefix...> {
    Edit(state::Registry &r, std::optional<state::Entity> e = {}) : R{r}, E{e} {}

    state::Registry &R;
    std::optional<state::Entity> E;

    template<auto... More>
    Edit<Prefix..., More...> Sub() const { return {R, E}; }

    template<typename C> state::Entity ReadFrom() const {
        static_assert(action::Updatable<C>);
        return E ? *E : action::ActiveUpdateTarget(R, state::Key<C>());
    }
    // Record the gesture target for active-entity edits and the specified entity otherwise.
    action::Target Recorded(action::Target gesture = TargetFromAlt()) const {
        return E ? action::Target{*E} : gesture;
    }

    template<auto... Ms>
    auto Read() const {
        using C = action::detail::first_class<Prefix..., Ms...>;
        return field::Get<Prefix..., Ms...>(R.template get<const C>(ReadFrom<C>()));
    }

    template<auto... Ms>
    bool Run(auto widget, bool delta_capable = false) {
        using Field = action::detail::last_field<Prefix..., Ms...>;
        using C = action::detail::first_class<Prefix..., Ms...>;
        const auto entity = ReadFrom<C>();
        const graph::PromotedField promoted{entity, state::Key<C>(), action::detail::FieldOffset<Prefix..., Ms...>()};
        return detail::RunField(
            R, entity, detail::Channel<Prefix..., Ms...>(), field::Get<Prefix..., Ms...>(R.template get<const C>(entity)), widget,
            !E, delta_capable && action::DeltaField<Field>,
            [&](action::Target gesture, const Field &v) { action::Emit(action::UpdateOf<Prefix..., Ms...>(Recorded(gesture), v), action::Phase::Stage); }, &promoted
        );
    }

    template<auto... Ms>
    void Set(action::detail::last_field<Prefix..., Ms...> value) const {
        action::Emit(action::UpdateOf<Prefix..., Ms...>(Recorded(), std::move(value)));
    }
};

Edit(state::Registry &, std::optional<state::Entity> = {}) -> Edit<>;

template<typename Component, auto... Prefix>
struct PatchEdit : FieldWidgets<Prefix...> {
    explicit PatchEdit(const Component &current, state::Entity entity = state::Null) : Current{current}, Entity{entity} {}

    const Component &Current;
    state::Entity Entity;

    template<auto... More>
    PatchEdit<Component, Prefix..., More...> Sub() const { return PatchEdit<Component, Prefix..., More...>{Current, Entity}; }

    template<auto... Ms>
    auto Action(action::detail::last_field<Prefix..., Ms...> value) const {
        using F = action::detail::last_field<Prefix..., Ms...>;
        return action::PatchFields<Component, F>{action::detail::FieldOffset<Prefix..., Ms...>(), std::move(value), Entity};
    }

    template<auto... Ms>
    auto Read() const { return field::Get<Prefix..., Ms...>(Current); }

    template<auto... Ms>
    bool Run(auto widget, bool = false) {
        auto value = Read<Ms...>();
        const bool changed = widget(value);
        Gesture(changed, [&] { return Action<Ms...>(std::move(value)); });
        return changed;
    }

    template<auto... Ms>
    void Set(action::detail::last_field<Prefix..., Ms...> value) const { action::Emit(Action<Ms...>(std::move(value))); }
};

// Report any in-place change and optionally whether a gesture finished.
template<typename T, auto... Prefix>
struct ValueEdit : FieldWidgets<Prefix...> {
    ValueEdit(T &value, bool &changed, bool *finished = nullptr) : Value{value}, Changed{changed}, Finished{finished} {}

    T &Value;
    bool &Changed;
    bool *Finished;

    template<auto... More>
    ValueEdit<T, Prefix..., More...> Sub() const { return {Value, Changed, Finished}; }

    template<auto... Ms>
    auto Read() const { return field::Get<Prefix..., Ms...>(Value); }

    template<auto... Ms>
    bool Run(auto widget, bool = false) {
        const bool changed = widget(field::Get<Prefix..., Ms...>(Value));
        if (Finished) NoteGesture(changed, Changed, *Finished);
        else Changed |= changed;
        return changed;
    }

    template<auto... Ms>
    void Set(action::detail::last_field<Prefix..., Ms...> value) {
        field::Get<Prefix..., Ms...>(Value) = std::move(value);
        Changed = true;
    }
};
template<typename T> ValueEdit(T &, bool &, bool * = nullptr) -> ValueEdit<T>;

// Declare DrawEditor(editor, std::type_identity<T>{}) in T's namespace to customize editing.
template<typename T>
concept HasEditor = requires(ValueEdit<T> &e) { DrawEditor(e, std::type_identity<T>{}); };

// Draw fields from Specs in declaration order except for Skip members.
template<typename C, auto... Skip> void DrawFields(auto &&e);

namespace detail {
template<typename C, size_t I, auto... Skip>
void DrawMember(auto &e) {
    if constexpr (!(... || (field::IndexOf<Skip> == I))) {
        constexpr field::At<C, I> member{};
        using F = field::At<C, I>::Field;
        if constexpr (requires { e.template Leaf<member>(); }) {
            e.template Leaf<member>();
        } else if constexpr (requires(decltype(e.template Sub<member>()) &sub) { DrawEditor(sub, std::type_identity<F>{}); }) {
            ui::ScopedID memberID{int(I)};
            auto sub = e.template Sub<member>();
            DrawEditor(sub, std::type_identity<F>{});
        } else if constexpr (field::Walkable<F>) {
            e.template Section<member>();
            ui::ScopedID memberID{int(I)};
            DrawFields<F>(e.template Sub<member>());
        } else if constexpr (DrawableField<F>) {
            e.template Draw<member>();
        } else {
            static_assert(false, "DrawFields: this field has no widget, give the editor a Leaf for it or skip it");
        }
    }
}
} // namespace detail

template<typename C, auto... Skip> void DrawFields(auto &&e) {
    [&]<size_t... Is>(std::index_sequence<Is...>) { (..., detail::DrawMember<C, Is, Skip...>(e)); }(std::make_index_sequence<field::detail::Count<C>()>{});
}
} // namespace ui
