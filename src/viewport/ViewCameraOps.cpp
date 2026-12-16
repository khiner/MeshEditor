#include "viewport/ViewCameraOps.h"
#include "Camera.h"
#include "TransformMath.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "viewport/RenderExtent.h"
#include "viewport/Viewport.h"

OutputFrame ResolveOutput(const state::Registry &r, const OutputChoice &choice) {
    OutputFrame result;
    const auto *outputs = r.try_get<const RenderOutputs>(state::Document);
    if (!outputs || choice.Settings.empty()) return result;
    auto it = outputs->Settings.find(choice.Settings);
    if (it == outputs->Settings.end()) return result;
    auto &f = result.Fields;
    f = it->second.Fields;
    if (!choice.Product.empty()) {
        if (!std::ranges::contains(it->second.Products, choice.Product)) return result;
        auto product = outputs->Products.find(choice.Product);
        if (product == outputs->Products.end()) return result;
        const auto &p = product->second.Fields;
        if (p.Camera != state::Null || !product->second.CameraPath.empty()) f.Camera = p.Camera;
        if (p.Resolution) f.Resolution = p.Resolution;
        if (p.PixelAspect) f.PixelAspect = p.PixelAspect;
        if (p.Policy) f.Policy = p.Policy;
        if (p.Window) f.Window = p.Window;
        if (p.Shutter) f.Shutter = p.Shutter;
        if (p.DisableDof) f.DisableDof = p.DisableDof;
    }
    const auto size = f.Resolution.value_or(std::array{2048, 1080});
    const auto window = f.Window.value_or(numeric::vec4{0, 0, 1, 1});
    if (size[0] <= 0 || size[1] <= 0 || !(f.PixelAspect.value_or(1) > 0)) return result;
    auto edge = [](float u, int d) { return std::ceil(double(u) * d - .5); };
    const double x = edge(window.x, size[0]), y = edge(window.y, size[1]);
    const auto w = edge(window.z, size[0]) - x, h = edge(window.w, size[1]) - y;
    if (!(w > 0 && h > 0 && w <= 16384 && h <= 16384 && std::abs(x) < INT_MAX && std::abs(y) < INT_MAX)) return result;
    f.Resolution = size;
    result.Extent = {uint32_t(w), uint32_t(h)};
    result.Origin = {float(x), float(y)};
    result.Valid = true;
    return result;
}
OutputFrame OutputOf(const state::Registry &r, state::Entity viewport) {
    const auto *view = r.try_get<const ViewCameraState>(viewport);
    if (!view) return {};
    const auto &choice = view->Output;
    OutputFrame output;
    if (!choice.Settings.empty()) {
        output = ResolveOutput(r, choice);
        if (!output.Valid) return {};
        output.Exact = choice.Exact;
    }
    auto &camera = output.Fields.Camera;
    if (!output.Valid || choice.OverrideCamera) camera = view->LookThrough;
    if (camera == state::Null || !r.all_of<CameraOptics>(camera) || !InScene(r, camera, SceneOf(r, viewport))) return {};
    return output;
}
bool ExactOutput(const state::Registry &r, state::Entity viewport) { return OutputOf(r, viewport).Exact; }
state::Entity LookThroughCamera(const state::Registry &r, state::Entity viewport) { return OutputOf(r, viewport).Fields.Camera; }

float FocusDepth(const state::Registry &r, state::Entity camera, const CameraOptics &c) {
    if (c.FocusTarget != state::Null && r.valid(c.FocusTarget)) {
        auto subject = c.FocusTarget;
        if (const auto at = PlacedAtOf(r, camera)) subject = PlacedFor(r, at->Owner, subject, at->Placement, at->Placed->Nodes[at->Node].Placer);
        const auto *wt = WorldTransformOf(r, camera), *target = WorldTransformOf(r, subject);
        if (wt && target) {
            float depth = Dot(target->P - wt->P, RotationOf(*wt) * vec3{0, 0, -1});
            if (depth > 0) return depth;
        }
    }
    return c.FocusDistance;
}
void SetLookThrough(const state::Registry &r, ViewCameraState &state, state::Entity target) {
    if (!r.all_of<CameraOptics>(target)) return;
    if (state.LookThrough == state::Null) state.LookThroughSaved = state.Active;
    state.LookThrough = target;
    state.Output = {};
}

void ClearLookThrough(ViewCameraState &state) {
    if (state.LookThrough == state::Null) return;
    if (state.LookThroughSaved) state.Active = *state.LookThroughSaved;
    state.LookThrough = state::Null;
    state.Output = {};
}

void LeaveLookThrough(ViewCameraState &state, const ViewCamera &shown) {
    if (state.LookThrough == state::Null) return;
    const auto &previous = state.LookThroughSaved ? *state.LookThroughSaved : state.Active;
    const auto position = shown.Position(), away = shown.Forward();
    const float depth = Dot(position - previous.Target, away);
    state.Active = shown;
    state.Active.PixelAspect = 1;
    state.Active.Distance = depth > std::numeric_limits<float>::epsilon() ? depth : previous.Distance;
    state.Active.Target = position - away * state.Active.Distance;
    state.LookThrough = state::Null;
    state.Output = {};
    state.LookThroughSaved.reset();
}

CameraLens LookThroughLens(const state::Registry &r, state::Entity viewport, const OutputFrame &output, const CameraOptics *sample) {
    const auto &c = sample ? *sample : r.get<const CameraOptics>(output.Fields.Camera);
    if (output.Valid) {
        const auto &f = output.Fields;
        const auto size = *f.Resolution;
        const float aspect = float(size[0]) * f.PixelAspect.value_or(1) / float(size[1]);
        float w = c.HalfWidth(aspect), h = c.HalfHeight;
        const auto policy = f.Policy.value_or(Conform::Expand);
        if (policy != Conform::PixelAspect) {
            const bool width = policy == Conform::Width || (policy == Conform::Expand && w < h * aspect) || (policy == Conform::Crop && w > h * aspect);
            if (width) w = h * aspect;
            else h = w / aspect;
        }
        auto framed = c;
        framed.Lens = c.FocalLength();
        framed.Angular = false;
        framed.Horizontal = w * float(output.Extent.x) / float(size[0]);
        framed.HalfHeight = h * float(output.Extent.y) / float(size[1]);
        framed.ShiftX += w * ((2 * output.Origin.x + float(output.Extent.x)) / float(size[0]) - 1);
        framed.ShiftY += h * ((2 * output.Origin.y + float(output.Extent.y)) / float(size[1]) - 1);
        return ViewLens(framed);
    }
    const auto lens = ViewLens(c);
    const auto &live = r.get<const Viewport>(viewport);
    return IsRecording(live) && live.Recording->CameraAspect > 0 ? ExpandAperture(lens, live.Recording->CameraAspect) : lens;
}

ViewCamera ViewCameraOf(const state::Registry &r, state::Entity viewport, const OutputFrame &output, const CameraOptics *sample) {
    const auto &active = r.get<const ViewCameraState>(viewport).Active;
    const auto camera = output.Fields.Camera;
    if (camera == state::Null) return active;
    auto lens = LookThroughLens(r, viewport, output, sample);
    const auto aspect = AspectRatio(RenderExtentPx(r, viewport, output));
    const bool exact = output.Exact;
    if (!exact) lens = WidenForLookThrough(lens, aspect);
    if (active.IsAnimating()) {
        auto view = active;
        view.Data = lens;
        return view;
    }
    const auto &world = *WorldTransformOf(r, camera);
    ViewCamera view{world.P, RotationOf(world), lens};
    if (exact) view.PixelAspect = AspectRatio(lens) / aspect;
    return view;
}
