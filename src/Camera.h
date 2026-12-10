#pragma once

#include "CameraTypes.h"
#include "numeric/Angles.h"

using numeric::Clamp, numeric::Radians;

inline float AspectRatio(const CameraLens &camera) {
    if (const auto *persp = std::get_if<Perspective>(&camera)) return persp->HasAspectRatio() ? persp->AspectRatio : DefaultAspectRatio;
    const auto &mag = std::get<Orthographic>(camera).Mag;
    return mag.x / mag.y;
}

// Convert projections so applying the inverse conversion at the same distance restores the original projection.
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
inline CameraLens ExpandAperture(const CameraLens &camera, float aspect) {
    const float camera_aspect = AspectRatio(camera);
    if (camera_aspect == aspect) return camera;
    return std::visit(
        [camera_aspect, aspect](const auto &projection) -> CameraLens {
            using Projection = std::decay_t<decltype(projection)>;
            auto expanded = projection;
            if constexpr (std::same_as<Projection, Perspective>) {
                if (aspect < camera_aspect) expanded.FieldOfViewRad = std::min(2.f * std::atan(std::tan(projection.FieldOfViewRad * 0.5f) * camera_aspect / aspect), Radians(179.f));
                expanded.AspectRatio = aspect;
            } else {
                if (aspect < camera_aspect) expanded.Mag.y = projection.Mag.x / aspect;
                else expanded.Mag.x = projection.Mag.y * aspect;
            }
            return expanded;
        },
        camera
    );
}

inline float LookThroughFrameRatio(float camera_aspect, float viewport_aspect, float pad_ratio = 0.9f) {
    return camera_aspect > viewport_aspect ? viewport_aspect * pad_ratio / camera_aspect : pad_ratio;
}

inline CameraLens WidenForLookThrough(const CameraLens &camera, float viewport_aspect, float pad_ratio = 0.9f) {
    const float zoom = 1.f / LookThroughFrameRatio(AspectRatio(camera), viewport_aspect, pad_ratio);
    return std::visit(
        [zoom](const auto &projection) -> CameraLens {
            using Projection = std::decay_t<decltype(projection)>;
            if constexpr (std::same_as<Projection, Perspective>) {
                auto widened = projection;
                widened.FieldOfViewRad = std::min(2.f * std::atan(std::tan(projection.FieldOfViewRad * 0.5f) * zoom), Radians(179.f));
                return widened;
            } else {
                auto widened = projection;
                widened.Mag *= zoom;
                return widened;
            }
        },
        camera
    );
}

inline float ScreenPixelScale(const CameraLens &camera, float viewport_height) {
    return std::visit(
        [viewport_height](const auto &projection) -> float {
            using Projection = std::decay_t<decltype(projection)>;
            if constexpr (std::same_as<Projection, Perspective>) return 2.f * std::tan(projection.FieldOfViewRad * 0.5f) / viewport_height;
            else return -(2.f * projection.Mag.y / viewport_height);
        },
        camera
    );
}
