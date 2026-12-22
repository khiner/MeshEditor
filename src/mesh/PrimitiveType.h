#pragma once

#include "Field.h"
#include "TypeList.h"
#include "mesh/MeshSchema.h"
#include "numeric/uvec2.h"
#include "numeric/vec2.h"
#include "numeric/vec3.h"

#include <variant>

namespace primitive {
using numeric::uvec2, numeric::vec2, numeric::vec3;

constexpr float MinSize = 0.01f, MaxSize = 100.f;

enum class FillType : uint8_t { None,
                                Face,
                                Fan };
enum class QuadSphereMethod : uint8_t { EvenArea,
                                        EvenAngle };

// A grid of quads in the XZ plane facing +Y, centered at the origin.
struct Points {
    uint32_t Count{8};
    float Spacing{.25f}, Radius{.075f};
};
enum class CurveType : uint8_t { Linear,
                                 Bezier,
                                 BSpline,
                                 CatmullRom,
                                 Hermite };
struct Curve {
    CurveType Basis{CurveType::Bezier};
    float Length{2}, Radius{.035f};
    bool Cyclic{};
};
struct Plane {
    vec2 HalfExtents{1, 1};
    uvec2 Subdivisions{1, 1};
};
struct Circle {
    float Radius{1};
    uint32_t Segments{32};
    FillType Fill{FillType::Face};
};
struct Cube {
    vec3 HalfExtents{1, 1, 1};
};
struct IcoSphere {
    float Radius{1};
    uint32_t Subdivisions{3};
};
struct UVSphere {
    float Radius{1};
    uint32_t Slices{32}, Stacks{16};
};
struct QuadSphere {
    float Radius{1};
    uint32_t Segments{4};
    QuadSphereMethod Method{QuadSphereMethod::EvenArea};
};
struct Torus {
    float MajorRadius{1}, MinorRadius{0.5};
    uint32_t MajorSegments{32}, MinorSegments{16};
};
// A zero top radius produces a cone.
struct Cylinder {
    float Radius{1}, Height{2};
    std::optional<float> TopRadius{};
    uint32_t Slices{32};
    FillType Cap{FillType::Face};
};
// Tangent spherical caps meet the ends of a straight side along the Y axis.
struct Capsule {
    float Radius{0.5}, Height{1};
    std::optional<float> TopRadius{};
    uint32_t Slices{32}, Rings{8};
};
} // namespace primitive

using PrimitiveParameters = std::variant<primitive::Plane, primitive::Circle, primitive::Cube, primitive::IcoSphere, primitive::UVSphere, primitive::QuadSphere, primitive::Torus, primitive::Cylinder, primitive::Capsule, primitive::Points, primitive::Curve>;

namespace primitive {
using AnimatedShapes = TypeList<Capsule, Cylinder, Cube, Plane, UVSphere>;
template<class T>
concept AnimatedShape = InTypeList<std::remove_const_t<T>, AnimatedShapes>;
inline constexpr const char *PlaneDimensions[]{"Half width", "Half length"};

// An animated cube has one uniform half extent. A missing top radius follows the base.
template<AnimatedShape T> void WithDimension(T &shape, auto *field, uint16_t count, auto visit) {
    if constexpr (requires { shape.TopRadius; }) {
        if (static_cast<const void *>(field) == &shape.TopRadius) {
            if (shape.TopRadius) visit(&*shape.TopRadius);
            return;
        }
    }
    visit(field);
    if constexpr (std::same_as<T, Cube>)
        if (count == 1) shape.HalfExtents = vec3{shape.HalfExtents.x};
}

struct Preset {
    const char *Label;
    PrimitiveParameters Parameters;
};
inline const std::array<Preset, 12> Presets{{
    {"Plane", Plane{}},
    {"Circle", Circle{}},
    {"Cube", Cube{}},
    {"UV Sphere", UVSphere{}},
    {"Ico Sphere", IcoSphere{}},
    {"Quad Sphere", QuadSphere{}},
    {"Torus", Torus{}},
    {"Cylinder", Cylinder{}},
    {"Cone", Cylinder{.TopRadius = 0.f}},
    {"Capsule", Capsule{}},
    {"Points", Points{}},
    {"Curve", Curve{}},
}};

constexpr FieldSpec SizeSpec(const char *help) { return {.Min = MinSize, .Max = MaxSize, .Speed = 0.01f, .Unit = FieldUnit::Meters, .Widget = FieldWidget::Drag, .Help = help}; }
constexpr FieldSpec HalfExtentsSpec(const char *help) { return {.Min = MinSize / 2, .Max = MaxSize / 2, .Speed = 0.01f, .Unit = FieldUnit::Meters, .Widget = FieldWidget::Drag, .Label = "Half extents", .Help = help}; }
} // namespace primitive

template<> inline constexpr field::SpecTable<primitive::Points> Specs<primitive::Points>{
    {&primitive::Points::Count, {.Min = 1, .Max = 1000000, .Help = "Number of particles along X"}},
    {&primitive::Points::Spacing, primitive::SizeSpec("Distance between successive centers")},
    {&primitive::Points::Radius, primitive::SizeSpec("Radius of every particle")},
};
template<> inline constexpr field::SpecTable<primitive::Curve> Specs<primitive::Curve>{
    {&primitive::Curve::Basis, {.Help = "Interpolation between controls"}},
    {&primitive::Curve::Length, primitive::SizeSpec("Width of the initial curve along X")},
    {&primitive::Curve::Radius, primitive::SizeSpec("Radius along the strand")},
    {&primitive::Curve::Cyclic, {.Help = "Close the strand across its seam, except for Hermite curves"}},
};
template<> inline constexpr field::SpecTable<primitive::Plane> Specs<primitive::Plane>{
    {&primitive::Plane::HalfExtents, primitive::HalfExtentsSpec("Distance from the center to each edge along X and Z.")},
    {&primitive::Plane::Subdivisions, {.Min = 1, .Max = 256, .Help = "Number of faces along X and Z"}},
};
template<> inline constexpr field::SpecTable<primitive::Circle> Specs<primitive::Circle>{
    {&primitive::Circle::Radius, primitive::SizeSpec("Distance from the center to the rim.")},
    {&primitive::Circle::Segments, {.Min = 3, .Max = 128, .Help = "Number of vertices around the rim"}},
    {&primitive::Circle::Fill, {.Help = "Leave the rim open, fill it with one face, or fan triangles around a center vertex"}},
};
template<> inline constexpr field::SpecTable<primitive::Cube> Specs<primitive::Cube>{
    {&primitive::Cube::HalfExtents, primitive::HalfExtentsSpec("Distance from the center to each face along X, Y, and Z.")},
};
template<> inline constexpr field::SpecTable<primitive::IcoSphere> Specs<primitive::IcoSphere>{
    {&primitive::IcoSphere::Radius, primitive::SizeSpec("Distance from the center to each vertex.")},
    {&primitive::IcoSphere::Subdivisions, {.Min = 1, .Max = 6, .Help = "Number of times each icosahedron triangle splits into four. Each level quadruples the face count."}},
};
template<> inline constexpr field::SpecTable<primitive::UVSphere> Specs<primitive::UVSphere>{
    {&primitive::UVSphere::Radius, primitive::SizeSpec("Distance from the center to the surface.")},
    {&primitive::UVSphere::Slices, {.Min = 3, .Max = 128, .Help = "Number of segments around the vertical axis"}},
    {&primitive::UVSphere::Stacks, {.Min = 2, .Max = 64, .Help = "Number of rings from pole to pole"}},
};
template<> inline constexpr field::SpecTable<primitive::QuadSphere> Specs<primitive::QuadSphere>{
    {&primitive::QuadSphere::Radius, primitive::SizeSpec("Distance from the center to the surface.")},
    {&primitive::QuadSphere::Segments, {.Min = 1, .Max = 128, .Help = "Number of quads along each cube edge"}},
    {&primitive::QuadSphere::Method, {.Help = "Even area spaces vertices to equalize face areas, and even angle spaces them at equal angles so each axis line is an exact circle"}},
};
template<> inline constexpr field::SpecTable<primitive::Torus> Specs<primitive::Torus>{
    {&primitive::Torus::MajorRadius, primitive::SizeSpec("Distance from the center to the middle of the tube.")},
    {&primitive::Torus::MinorRadius, primitive::SizeSpec("Radius of the tube.")},
    {&primitive::Torus::MajorSegments, {.Min = 3, .Max = 256, .Help = "Number of segments around the ring"}},
    {&primitive::Torus::MinorSegments, {.Min = 3, .Max = 256, .Help = "Number of segments around the tube"}},
};
template<> inline constexpr field::SpecTable<primitive::Cylinder> Specs<primitive::Cylinder>{
    {&primitive::Cylinder::Radius, primitive::SizeSpec("Radius of the base.")},
    {&primitive::Cylinder::Height, primitive::SizeSpec("Distance from the base to the top.")},
    {&primitive::Cylinder::TopRadius, {.Min = 0, .Max = primitive::MaxSize, .Initial = 0, .Speed = 0.01f, .Unit = FieldUnit::Meters, .Widget = FieldWidget::Drag, .Help = "Radius of the top when it differs from the base, with zero for a tip"}},
    {&primitive::Cylinder::Slices, {.Min = 3, .Max = 128, .Help = "Number of segments around the side"}},
    {&primitive::Cylinder::Cap, {.Help = "Leave the ends open, close each with one face, or fan triangles around a center vertex"}},
};
template<> inline constexpr field::SpecTable<primitive::Capsule> Specs<primitive::Capsule>{
    {&primitive::Capsule::Radius, primitive::SizeSpec("Base radius, shared by both ends unless a top radius is specified.")},
    {&primitive::Capsule::Height, {.Min = 0, .Max = primitive::MaxSize, .Speed = 0.01f, .Unit = FieldUnit::Meters, .Widget = FieldWidget::Drag, .Help = "Length of the side between the two hemispheres"}},
    {&primitive::Capsule::TopRadius, {.Min = 0, .Max = primitive::MaxSize, .Initial = 0.5f, .Speed = 0.01f, .Unit = FieldUnit::Meters, .Widget = FieldWidget::Drag, .Help = "Independent radius at the top of the side"}},
    {&primitive::Capsule::Slices, {.Min = 3, .Max = 128, .Help = "Number of segments around the Y axis"}},
    {&primitive::Capsule::Rings, {.Min = 1, .Max = 64, .Help = "Number of rings over each hemisphere"}},
};
