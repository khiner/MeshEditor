#pragma once

#include "CameraTypes.h"
#include "numeric/Angles.h"

using numeric::Clamp, numeric::Radians;

inline CameraLens ViewLens(const CameraOptics &c) {
    const float near = c.Parallel ? c.NearClip : std::max(c.NearClip, 1.e-10f);
    const float far = c.FarClip > near ? c.FarClip : near + std::max(1.f, std::abs(near));
    const vec2 shift{c.ShiftX, c.ShiftY};
    const float height = std::max(c.HalfHeight, 1.e-10f);
    if (c.Parallel) return Orthographic{{std::max(c.HalfWidth(), 1.e-10f), height}, far, near, shift};
    const float aspect = c.Angular ? c.Horizontal : c.Horizontal / height;
    return Perspective{std::clamp(c.Angle(), 1.e-8f, 3.1415925f), far, near, aspect, shift / std::max(c.FocalLength(), 1.e-10f)};
}

inline float AspectRatio(const CameraLens &camera) {
    if (const auto *persp = std::get_if<Perspective>(&camera)) return persp->HasAspectRatio() ? persp->AspectRatio : DefaultAspectRatio;
    const auto &mag = std::get<Orthographic>(camera).Mag;
    return mag.x / mag.y;
}

// Preserve the projection across a round trip at the same distance.
inline Perspective PerspectiveFromOrthographic(const Orthographic &orthographic, float distance) {
    return {
        .FieldOfViewRad = Clamp(2.f * std::atan(orthographic.Mag.y / distance), Radians(1.f), Radians(179.f)),
        .FarClip = orthographic.FarClip,
        .NearClip = orthographic.NearClip,
        .AspectRatio = orthographic.Mag.x / orthographic.Mag.y,
    };
}

inline Orthographic OrthographicFromPerspective(const Perspective &perspective, float distance, std::optional<float> aspect_ratio = {}) {
    const float aspect = perspective.HasAspectRatio() ? perspective.AspectRatio : aspect_ratio.value_or(DefaultAspectRatio);
    const float mag_y = distance * std::tan(perspective.FieldOfViewRad * 0.5f);
    return {
        .Mag = {mag_y * aspect, mag_y},
        .FarClip = perspective.FarClip,
        .NearClip = perspective.NearClip,
    };
}

// Grow the aperture's short side to match `aspect`, as UsdRender's `expandAperture` conform policy does.
inline CameraLens ExpandAperture(CameraLens camera, float aspect) {
    const float current = AspectRatio(camera);
    if (current == aspect) return camera;
    if (auto *p = std::get_if<Perspective>(&camera)) {
        if (aspect < current) p->FieldOfViewRad = std::min(2.f * std::atan(std::tan(p->FieldOfViewRad * .5f) * current / aspect), Radians(179.f));
        p->AspectRatio = aspect;
    } else {
        auto &mag = std::get<Orthographic>(camera).Mag;
        if (aspect < current) mag.y = mag.x / aspect;
        else mag.x = mag.y * aspect;
    }
    return camera;
}

inline float LookThroughFrameRatio(float camera_aspect, float viewport_aspect, float pad_ratio = 0.9f) {
    return camera_aspect > viewport_aspect ? viewport_aspect * pad_ratio / camera_aspect : pad_ratio;
}

inline CameraLens WidenForLookThrough(CameraLens camera, float viewport_aspect, float pad_ratio = 0.9f) {
    const float zoom = 1.f / LookThroughFrameRatio(AspectRatio(camera), viewport_aspect, pad_ratio);
    if (auto *p = std::get_if<Perspective>(&camera)) p->FieldOfViewRad = std::min(2.f * std::atan(std::tan(p->FieldOfViewRad * .5f) * zoom), Radians(179.f));
    else std::get<Orthographic>(camera).Mag *= zoom;
    return camera;
}

inline float ScreenPixelScale(const CameraLens &camera, float viewport_height) {
    if (const auto *p = std::get_if<Perspective>(&camera)) return 2.f * std::tan(p->FieldOfViewRad * .5f) / viewport_height;
    return -(2.f * std::get<Orthographic>(camera).Mag.y / viewport_height);
}
