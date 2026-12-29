#include "mesh/Splats.h"

#include "Parallel.h"
#include "Profile.h"
#include "mesh/MeshCreate.h"
#include "mesh/PointGeometry.h"
#include "numeric/QuaternionMath.h"

using namespace numeric;

namespace {
// Move each of the low 21 bits to every third bit.
uint64_t SpreadBits(uint64_t v) {
    v = (v | v << 32u) & 0x1f00000000ffffull;
    v = (v | v << 16u) & 0x1f0000ff0000ffull;
    v = (v | v << 8u) & 0x100f00f00f00f00full;
    v = (v | v << 4u) & 0x10c30c30c30c30c3ull;
    return (v | v << 2u) & 0x1249249249249249ull;
}

bool IsFinite(const SplatSource &source, uint32_t splat) {
    const auto finite = [](auto v) { return std::isfinite(Dot(v, v)); };
    const auto reads_finite = [&](const auto &read) { return !read || finite(read(splat)); };
    std::array<vec3, MaxHarmonics> harmonics;
    const auto held = std::span{harmonics}.first(source.HarmonicCount);
    if (!held.empty()) source.Harmonics(splat, held);
    return reads_finite(source.Position) && reads_finite(source.Place) && reads_finite(source.Rotation) && reads_finite(source.Scale) &&
        (!source.Opacity || std::isfinite(source.Opacity(splat))) && std::ranges::all_of(held, finite);
}

struct SplatPlace {
    uint64_t Code;
    uint32_t Splat;
    auto operator<=>(const SplatPlace &) const = default;
};

// Order the finite splats along a curve through a grid over their bounds.
std::vector<SplatPlace> SpatialOrder(const SplatSource &source) {
    const auto &place = source.Place ? source.Place : source.Position;
    std::vector<SplatPlace> order(source.Count);
    ParallelEach(order.size(), [&](size_t i) { order[i].Splat = IsFinite(source, uint32_t(i)) ? uint32_t(i) : InvalidOffset; });
    std::erase_if(order, [](const SplatPlace &p) { return p.Splat == InvalidOffset; });
    std::vector<vec3> places(order.size());
    ParallelEach(order.size(), [&](size_t i) { places[i] = place(order[i].Splat); });
    vec3 low{std::numeric_limits<float>::max()}, high{std::numeric_limits<float>::lowest()};
    for (const auto p : places) low = Min(low, p), high = Max(high, p);
    const auto size = high - low;
    constexpr float Last = float((1u << 21u) - 1u);
    const float scale = Last / std::max({size.x, size.y, size.z, std::numeric_limits<float>::min()});
    const auto cell = [&](float v) { return SpreadBits(uint64_t(std::clamp(v * scale, 0.f, Last))); };
    ParallelEach(order.size(), [&](size_t i) {
        const auto p = places[i] - low;
        order[i].Code = cell(p.x) | cell(p.y) << 1u | cell(p.z) << 2u;
    });
    ParallelSort(std::span{order});
    return order;
}
} // namespace

MeshSource SplatCloud(const SplatSource &source) {
    const profile::CpuScope scope{"SplatCloud"};
    const auto order = SpatialOrder(source);
    const auto count = order.size();
    MeshSource mesh;
    mesh.Data.Positions.resize(count);
    ParallelEach(count, [&](size_t i) { mesh.Data.Positions[i] = source.Position(order[i].Splat); });

    auto &attributes = mesh.Attrs.Custom;
    const auto add = [&]<class T>(std::string_view name, std::type_identity<T>) {
        constexpr auto Type = AttributeTypeOf<T>;
        return reinterpret_cast<T *>(attributes.emplace_back(AttributeNameOf(name), Type, std::vector<uint32_t>(count * AttributeComponents(Type))).Words.data());
    };
    const auto fill = [&](std::string_view name, auto &&read) {
        auto *values = add(name, std::type_identity<std::invoke_result_t<decltype(read), uint32_t>>{});
        ParallelEach(count, [&](size_t i) { values[i] = read(order[i].Splat); });
    };
    fill(RotationName, [&](uint32_t splat) { return std::bit_cast<vec4>(source.Rotation ? UnitRotation(source.Rotation(splat)) : quat{}); });
    fill(ScaleName, [&](uint32_t splat) { return source.Scale ? source.Scale(splat) : vec3{1.f}; });
    if (source.Opacity) fill(OpacityName, source.Opacity);
    std::array<vec3 *, MaxHarmonics> harmonics;
    for (uint32_t k = 0; k < source.HarmonicCount; ++k) harmonics[k] = add(HarmonicName(k), std::type_identity<vec3>{});
    if (source.HarmonicCount) ParallelEach(count, [&](size_t i) {
        std::array<vec3, MaxHarmonics> values;
        source.Harmonics(order[i].Splat, std::span{values}.first(source.HarmonicCount));
        for (uint32_t k = 0; k < source.HarmonicCount; ++k) harmonics[k][i] = values[k];
    });
    for (const auto &[name, type, words, domain, interpolation, corners] : source.Attributes) {
        if (std::ranges::contains(attributes, name, &CustomAttribute::Name)) continue;
        const auto width = AttributeComponents(type);
        auto &ordered = attributes.emplace_back(name, type, std::vector<uint32_t>(count * width), domain, interpolation, corners).Words;
        ParallelEach(count, [&](size_t i) { std::copy_n(words.begin() + size_t(order[i].Splat) * width, width, ordered.begin() + i * width); });
    }
    PointBuilder builder;
    builder.Topology(PointBasis::Gaussians, CurveWrap::Open, uint32_t(count), {}).value();
    builder.Geometry.SplatFlags = source.Flags;
    mesh.Attrs.PointData = builder.Finish();
    return mesh;
}
