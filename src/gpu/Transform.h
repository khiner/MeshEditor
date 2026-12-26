#pragma once

#include "gpu/Types.h"
#ifndef __METAL_VERSION__
#include "Field.h"
#endif

struct Affine {
    mat3 Linear DEFAULT(1.f);
    vec3 P DEFAULT();
#ifndef __METAL_VERSION__
    bool operator==(const Affine &) const = default;
#endif
};
static_assert(sizeof(Affine) == 48 && __builtin_offsetof(Affine, Linear) == 0 && __builtin_offsetof(Affine, P) == 36);

// From the vectors of one space to those of another. A normalized result has unit length, except for a zero vector.
enum class VectorChange : uint32_t { None,
                                     Transform,
                                     Normalize };
struct VectorTransform {
    Affine Matrix DEFAULT();
    VectorChange Change DEFAULT();
#ifndef __METAL_VERSION__
    bool operator==(const VectorTransform &) const = default;
#endif
};

struct Transform {
    vec3 P DEFAULT();
    quat R DEFAULT(1, 0, 0, 0);
    vec3 S DEFAULT(1, 1, 1);
#ifndef __METAL_VERSION__
    bool operator==(const Transform &) const = default;
#endif
};
#ifndef __METAL_VERSION__
#include "gpu/GpuSchema.h"
template<> inline constexpr field::SpecTable<Transform> Specs<Transform>{
    {&Transform::P, {.Speed = 0.01f, .Unit = FieldUnit::Meters, .Label = "Position", .Help = "Translation relative to the parent"}},
    {&Transform::R, {.Label = "Rotation", .Help = "Orientation relative to the parent"}},
    {&Transform::S, {.Min = 0.01, .Max = 10, .Speed = 0.01f, .Widget = FieldWidget::Drag, .Label = "Scale", .Help = "Scale along each local axis"}},
};
#endif
