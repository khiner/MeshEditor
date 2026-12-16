#include "viewport/ViewCamera.h"

#include "Camera.h"
#include "numeric/MatrixMath.h"
#include "viewport/RenderView.h"

#include "viewport/ScreenSpace.h"

using numeric::Mix, numeric::OrthoRh, numeric::PerspectiveRh;

namespace {
constexpr vec3 WorldUp{0, 1, 0};
constexpr float MinDistance{0.001f};
constexpr uint32_t DurationFrames{12}; // ~200ms at 60fps.
// An orthographic view without a far clip places its far plane this many view heights behind the target.
constexpr float OrthoFarViewHeights{2048.f};
// That view's depth range reaches this many times farther in front of the far plane than the target.
constexpr float OrthoDepthRange{0x1p30f};
// Overlays draw this many pixel footprints nearer than they are for the hardware depth test.
constexpr float EarlyDepthPixels{8.f};

constexpr float Smoothstep(float t) { return t * t * (3.f - 2.f * t); }
} // namespace

bool CameraView::IsAligned(vec3 direction) const { return Dot(Forward(), Normalize(direction)) > 0.999f; }
bool CameraView::IsInFront(vec3 p) const { return Dot(p - Position(), -Forward()) > NearClip(); }

float CameraView::NearClip() const {
    if (const auto *perspective = std::get_if<Perspective>(&Data)) return perspective->NearClip;
    const auto &orthographic = std::get<Orthographic>(Data);
    return orthographic.HasFarClip() ? orthographic.NearClip : FarClip() - (FarClip() - Distance) * OrthoDepthRange;
}

float CameraView::FarClip() const {
    if (const auto *perspective = std::get_if<Perspective>(&Data)) return perspective->HasFarClip() ? perspective->FarClip : MaxFarClip;
    const auto &orthographic = std::get<Orthographic>(Data);
    return orthographic.HasFarClip() ? orthographic.FarClip : Distance + OrthoFarViewHeights * 2.f * orthographic.Mag.y;
}

ray CameraView::PixelToWorldRay(vec2 mouse_px, rect viewport) const {
    const auto rel = (mouse_px - viewport.pos) / viewport.size;
    const auto ndc = UvToNdc(rel);
    if (const auto *perspective = std::get_if<Perspective>(&Data)) {
        const auto aspect = PixelAspect * (viewport.size.x / viewport.size.y);
        const auto t = std::tan(perspective->FieldOfViewRad * 0.5f);
        // Convert a view-space direction to world space with +Z along the camera view direction.
        return {Position(), Basis() * Normalize(vec3{ndc.x * aspect * t + perspective->Offset.x, ndc.y * t + perspective->Offset.y, 1.f})};
    }

    const auto &orthographic = std::get<Orthographic>(Data);
    const auto basis = Basis();
    const auto view_dir = Tilt == vec2{} ? -Forward() : Normalize(basis * vec3{Tilt.x, Tilt.y, 1});
    const auto aspect = PixelAspect * (viewport.size.x / viewport.size.y);
    const vec2 mag{orthographic.Mag.y * aspect, orthographic.Mag.y};
    return {Position() + basis[0] * (ndc.x * mag.x + orthographic.Offset.x) + basis[1] * (ndc.y * mag.y + orthographic.Offset.y), view_dir};
}

quat ViewCamera::OrientationFromAway(vec3 away) {
    away = Normalize(away);
    auto right = Cross(WorldUp, away);
    const float right_len = Length(right);
    // Use a default azimuth near ±WorldUp where the horizontal axis is ambiguous.
    right = right_len > 1e-4f ? right / right_len : vec3{1, 0, 0};
    return ToQuat(mat3{right, Cross(away, right), away});
}

mat4 CameraView::View() const { return LookAt(Position(), Target, Up()); }
mat4 CameraView::Projection(float aspect_ratio) const {
    aspect_ratio *= PixelAspect;
    if (const auto *p = std::get_if<Perspective>(&Data)) {
        auto m = PerspectiveRh(p->FieldOfViewRad, aspect_ratio, p->NearClip, p->FarClip > p->NearClip ? p->FarClip : p->NearClip + MinNearFarDelta);
        m[2].x = p->Offset.x * m[0].x;
        m[2].y = p->Offset.y * m[1].y;
        return m;
    }
    const auto &o = std::get<Orthographic>(Data);
    const vec2 mag{o.Mag.y * aspect_ratio, o.Mag.y};
    auto m = OrthoRh(-mag.x, mag.x, -mag.y, mag.y, NearClip(), FarClip() > NearClip() ? FarClip() : NearClip() + MinNearFarDelta);
    m[3].x = -o.Offset.x * m[0].x;
    m[3].y = -o.Offset.y * m[1].y;
    m[2].x = Tilt.x * m[0].x;
    m[2].y = Tilt.y * m[1].y;
    return m;
}
mat3 CameraView::Basis() const {
    const auto m = ToMat3(Orientation); // {Right, Up, Away}
    return {m[0], m[1], -m[2]}; // {Right, Up, -Forward}
}

void ViewCamera::ApplyDistance(float new_distance) {
    if (auto *orthographic = std::get_if<Orthographic>(&Data)) orthographic->Mag *= new_distance / Distance;
    Distance = new_distance;
}

void ViewCamera::RotateBy(vec2 delta) {
    if (delta == vec2{0}) return;
    Anim.reset();
    // Apply turntable yaw about world up and pitch about the camera local right axis.
    Orientation = Normalize(AngleAxis(-delta.x, WorldUp) * Orientation * AngleAxis(-delta.y, vec3{1, 0, 0}));
}

void ViewCamera::ZoomBy(float factor) {
    if (factor == 1.f) return;
    Anim.reset();
    ApplyDistance(std::max(Distance * factor, MinDistance));
}

void ViewCamera::SetTargetDirection(vec3 away) { AnimateTo(Target, OrientationFromAway(away), Distance); }

void ViewCamera::AnimateTo(vec3 target, quat orientation, float distance) {
    distance = std::max(distance, MinDistance);
    orientation = Normalize(orientation);
    // Take the shorter of the two equivalent quaternions so the slerp follows the shortest arc.
    if (Dot(Orientation, orientation) < 0.f) orientation = -orientation;
    if (target == Target && distance == Distance && orientation == Orientation) {
        Anim.reset();
        return;
    }
    Anim = Animation{
        .SrcTarget = Target,
        .DstTarget = target,
        .SrcDistance = Distance,
        .DstDistance = distance,
        .SrcOrientation = Orientation,
        .DstOrientation = orientation,
        .Frame = 0,
    };
}

void ViewCamera::AnimateToLookThrough(vec3 camera_position, quat orientation, float distance) {
    orientation = Normalize(orientation);
    distance = std::max(distance, MinDistance);
    // Position() == Target + Distance * Forward(), with Forward() == orientation * +Z at the destination.
    AnimateTo(camera_position - orientation * vec3{0, 0, 1} * distance, orientation, distance);
}

bool ViewCamera::Tick() {
    if (!Anim) return false;
    ++Anim->Frame;
    const float t = std::min(float(Anim->Frame) / float(DurationFrames), 1.f);
    const float k = Smoothstep(t);
    Target = Mix(Anim->SrcTarget, Anim->DstTarget, k);
    ApplyDistance(Mix(Anim->SrcDistance, Anim->DstDistance, k));
    Orientation = Slerp(Anim->SrcOrientation, Anim->DstOrientation, k);
    if (Anim->Frame >= DurationFrames) Anim.reset();
    return true;
}

void RenderView::ApplyTo(SceneViewUBO &view) const {
    const float aspect = Extent.x == 0 || Extent.y == 0 ? 1.f : Extent.x / Extent.y;
    const auto camera_view = Camera.View();
    const auto projection = Camera.Projection(aspect);
    view.ViewProj = projection * camera_view;
    view.ViewRotation = ToMat3(camera_view);
    view.CameraPosition = Camera.Position();
    view.CameraNear = Camera.NearClip();
    const auto *perspective = std::get_if<Perspective>(&Camera.Data);
    view.CameraSlope = perspective ? perspective->Offset : Camera.Tilt;
    view.CameraFar = Camera.FarClip();
    view.TargetDepth = std::holds_alternative<Orthographic>(Camera.Data) ? (Camera.FarClip() - Camera.Distance) / (Camera.FarClip() - Camera.NearClip()) : 0.f;
    // Positive values scale with perspective depth and negative values give absolute orthographic pixel sizes.
    view.ScreenPixelScale = ScreenPixelScale(Camera.Data, std::max(Extent.y, 1.f));
    view.ViewportSize = Extent;
    // `projection[2][2]` is the stored depth per unit of view distance.
    if (view.ScreenPixelScale < 0.f) {
        view.EarlyDepthScale = 1.f;
        view.EarlyDepthOffset = EarlyDepthPixels * -view.ScreenPixelScale * projection[2][2];
    } else {
        // A perspective pixel footprint is a fraction of the view distance.
        const float nearer = std::min(EarlyDepthPixels * view.ScreenPixelScale, 0.5f);
        view.EarlyDepthScale = 1.f / (1.f - nearer);
        view.EarlyDepthOffset = projection[2][2] * nearer / (1.f - nearer);
    }
}
