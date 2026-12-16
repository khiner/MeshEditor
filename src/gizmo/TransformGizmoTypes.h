#pragma once

#include "gpu/Transform.h"
#include "numeric/QuaternionMath.h"

using numeric::I3;

namespace TransformGizmo {

enum class Mode : uint8_t {
    Local,
    World
};
} // namespace TransformGizmo

struct GizmoTransform : Transform {
    TransformGizmo::Mode Mode;

    using enum TransformGizmo::Mode;

    // AxisScale carries the handedness of a mirrored frame on X.
    vec3 Mirror(vec3 v) const { return S.x < 0 ? vec3{-v.x, v.y, v.z} : v; }
    vec3 AxisDirWs(uint32_t i) const { return LocalDirToWorld(I3[i]); }
    vec3 LocalDirToWorld(vec3 d_local, bool apply_scale = false) const {
        if (apply_scale) d_local *= Mirror(S);
        return Mode == World ? d_local : R * Mirror(d_local);
    }
    vec3 WorldDirToLocal(vec3 d_ws) const { return Mode == World ? d_ws : Mirror(Conjugate(R) * d_ws); }
};

namespace TransformGizmo {
enum class Type : uint8_t {
    None,
    Translate,
    Rotate,
    Scale,
    Universal,
};

enum class TransformType : uint8_t {
    Translate,
    Rotate,
    Scale,
};

struct Config {
    Type Type{};
    vec3 SnapValue{0.5};
    bool Snap{false};
};
} // namespace TransformGizmo
