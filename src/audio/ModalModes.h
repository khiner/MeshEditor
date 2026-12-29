#pragma once

#include <FastFEM/Surface2Modes.h>

#include "Field.h"
#include "audio/AudioSchema.h"

#include <ranges>

struct ModalModes : fastfem::ModalModes {
    std::vector<uint32_t> Vertices; // Mesh vertex handles for excitation positions in Shapes.
    // Optional triangle indices over the sample points for shape interpolation.
    std::vector<uint32_t> Indices;

    bool operator==(const ModalModes &) const = default;
};

// Keep the values at the listed sample points, in ascending order.
template<typename T> void KeepSamplePoints(std::vector<T> &values, std::span<const uint32_t> points) {
    values = points | std::views::filter([&](uint32_t i) { return i < values.size(); }) | std::views::transform([&](uint32_t i) { return std::move(values[i]); }) | std::ranges::to<std::vector>();
}
// Keep the listed sample points, in ascending order, and the triangles between them.
void KeepSamplePoints(ModalModes &, std::span<const uint32_t> points);
// Return the modes at the sample points whose vertex the object's displayed mesh has, or none without such a point.
std::optional<ModalModes> DisplayedModes(const state::Registry &, state::Entity sound_entity);

namespace zpp::bits {
template<std::size_t>
struct members;
} // namespace zpp::bits

auto serialize(const ModalModes &) -> zpp::bits::members<8>;

constexpr auto serialize(auto &archive, ModalModes &modes) {
    return archive(modes.Freqs, modes.T60s, modes.Shapes, modes.Vertices, modes.Positions, modes.Indices, modes.OriginalFundamentalFreq, modes.BakedScale);
}

constexpr auto serialize(auto &archive, const ModalModes &modes) {
    return archive(modes.Freqs, modes.T60s, modes.Shapes, modes.Vertices, modes.Positions, modes.Indices, modes.OriginalFundamentalFreq, modes.BakedScale);
}

struct ModalGain {
    float Value{1.f};
};
template<> inline constexpr field::SpecTable<ModalGain> Specs<ModalGain>{{&ModalGain::Value, {.Min = 0, .Max = 2, .Label = "Gain", .Help = "Output gain of the object's modes"}}};

struct ModalTuning {
    std::optional<float> FundamentalFreq{}; // First-mode frequency (Hz) for proportional tuning or empty for baked frequencies.
    float T60Scale{1.f}; // Multiplies every mode's T60.
};
template<> inline constexpr field::SpecTable<ModalTuning> Specs<ModalTuning>{
    {&ModalTuning::FundamentalFreq, {.Min = 20, .Max = 16000, .Initial = 440, .Unit = FieldUnit::Hertz, .Scale = FieldScale::Logarithmic, .Label = "Fundamental", .Help = "Target lowest mode frequency, shifting every mode proportionally. Absent keeps the solved tuning."}},
    {&ModalTuning::T60Scale, {.Min = 0.1, .Max = 10, .Help = "Multiplier on every mode's T60 decay time"}},
};
