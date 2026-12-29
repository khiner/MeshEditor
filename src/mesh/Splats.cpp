#include "mesh/Splats.h"

#include "Parallel.h"
#include "Profile.h"
#include "mesh/Bounds.h"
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
    const auto bounds = BoundsOf(places.size(), 1u << 14u, [&](AABB &box, size_t i) { Include(box, {places[i], places[i]}); });
    const auto size = bounds.Max - bounds.Min;
    constexpr float Last = float((1u << 21u) - 1u);
    const float scale = Last / std::max({size.x, size.y, size.z, std::numeric_limits<float>::min()});
    const auto cell = [&](float v) { return SpreadBits(uint64_t(std::clamp(v * scale, 0.f, Last))); };
    ParallelEach(order.size(), [&](size_t i) {
        const auto p = places[i] - bounds.Min;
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
    auto &attributes = mesh.Attrs.Custom;
    attributes = {{AttributeNameOf(RotationName), AttributeType::Vec4}, {AttributeNameOf(ScaleName), AttributeType::Vec3}};
    if (source.Opacity) attributes.emplace_back(AttributeNameOf(OpacityName), AttributeType::Float);
    const auto first_harmonic = attributes.size();
    for (uint32_t k = 0; k < source.HarmonicCount; ++k) attributes.emplace_back(AttributeNameOf(HarmonicName(k)), AttributeType::Vec3);
    const auto first_other = attributes.size();
    for (const auto &other : source.Attributes) {
        if (std::ranges::contains(attributes, other.Name, &CustomAttribute::Name)) continue;
        attributes.emplace_back(other.Name, other.Type, std::vector<uint32_t>{}, other.Domain, other.Interpolation, other.OnCorners);
    }
    // The first write of a new page takes longer than the values.
    ParallelFor(uint32_t(attributes.size()), [&](uint32_t a) { attributes[a].Words.resize(count * AttributeComponents(attributes[a].Type)); });
    const auto values_of = [&]<class T>(size_t attribute, std::type_identity<T>) { return reinterpret_cast<T *>(attributes[attribute].Words.data()); };
    auto *rotations = values_of(0u, std::type_identity<quat>{});
    auto *scales = values_of(1u, std::type_identity<vec3>{});
    auto *opacities = source.Opacity ? values_of(2u, std::type_identity<float>{}) : nullptr;
    std::array<vec3 *, MaxHarmonics> harmonics;
    for (uint32_t k = 0; k < source.HarmonicCount; ++k) harmonics[k] = values_of(first_harmonic + k, std::type_identity<vec3>{});
    ParallelEach(count, [&](size_t i) {
        const auto splat = order[i].Splat;
        mesh.Data.Positions[i] = source.Position(splat);
        rotations[i] = source.Rotation ? UnitRotation(source.Rotation(splat)) : quat{};
        scales[i] = source.Scale ? source.Scale(splat) : vec3{1.f};
        if (opacities) opacities[i] = source.Opacity(splat);
        if (!source.HarmonicCount) return;
        std::array<vec3, MaxHarmonics> values;
        source.Harmonics(splat, std::span{values}.first(source.HarmonicCount));
        for (uint32_t k = 0; k < source.HarmonicCount; ++k) harmonics[k][i] = values[k];
    });
    for (auto &other : std::span{attributes}.subspan(first_other)) {
        const auto width = AttributeComponents(other.Type);
        const auto words = std::ranges::find(source.Attributes, other.Name, &CustomAttribute::Name)->Words.begin();
        ParallelEach(count, [&](size_t i) { std::copy_n(words + size_t(order[i].Splat) * width, width, other.Words.begin() + i * width); });
    }
    PointBuilder builder;
    builder.Topology(PointBasis::Gaussians, CurveWrap::Open, uint32_t(count), {}).value();
    builder.Geometry.SplatFlags = source.Flags;
    mesh.Attrs.PointData = builder.Finish();
    return mesh;
}
