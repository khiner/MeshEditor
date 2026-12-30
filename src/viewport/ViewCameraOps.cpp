#include "viewport/ViewCameraOps.h"
#include "Camera.h"
#include "TransformMath.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "usd/Kept.h"
#include "usd/SceneImport.h"
#include "viewport/RenderExtent.h"
#include "viewport/Viewport.h"

#include <unordered_set>

state::Entity OutputId(const state::Registry &r, std::string_view path) {
    if (!path.empty())
        for (auto [e, out] : r.view<const OutputDefinition>().each())
            if (out.Path == path) return e;
    return state::Null;
}
const OutputDefinition *OutputAt(const state::Registry &r, std::string_view path) {
    const auto id = OutputId(r, path);
    return id == state::Null ? nullptr : &r.get<const OutputDefinition>(id);
}

OutputChoice SelectOutput(const state::Registry &r, std::string_view settings, std::string_view product, std::string_view pass, std::string_view variable) {
    OutputChoice choice{OutputId(r, settings), OutputId(r, product), OutputId(r, pass), OutputId(r, variable), true};
    if ((!product.empty() && choice.Product == state::Null) || (!pass.empty() && choice.Pass == state::Null) || (!variable.empty() && choice.Variable == state::Null)) return {};
    return choice;
}

// A forwarded property may itself be a terminal attribute (for example a foreign job).
std::vector<std::string> OutputTargets(const state::Registry &r, const OutputDefinition::Relationship &rel) {
    std::vector<std::string> result;
    if (!rel) return result;
    if (rel->size() == 1 && !rel->front().contains('.')) return *rel;
    std::unordered_set<std::string> visited;
    const auto walk = [&](this auto &&self, const std::string &path) -> void {
        if (!visited.insert(path).second) return;
        const auto dot = path.find('.');
        if (dot != path.npos) {
            const auto owner = path.substr(0, dot), key = path.substr(dot + 1);
            if (const auto *out = OutputAt(r, owner)) {
                const OutputDefinition::Relationship *links = nullptr;
                if (out->LinkName() && key == out->LinkName()) links = &out->Links;
                else if (key == "camera" && (out->Kind == OutputKind::Settings || out->Kind == OutputKind::Product)) links = &out->Camera;
                else if (key == "renderSource" && out->Kind == OutputKind::Pass) links = &out->Source;
                if (links) {
                    if (*links) {
                        for (const auto &target : **links) self(target);
                    } else if (links == &out->Camera && r.valid(out->Fields.Camera)) {
                        // A direct camera edit stores its entity and clears the original relationship.
                        self(usd::PrimPathOf(r, out->Fields.Camera));
                    }
                    return;
                }
            }
            for (auto [_, kept] : r.view<const usd::KeptPrims>().each()) {
                auto p = kept.Prims.find(owner);
                if (p == kept.Prims.end()) continue;
                const auto prop = p->second.Properties.find(key);
                if (prop != p->second.Properties.end() && prop->second.TypeName.empty()) {
                    for (const auto &target : prop->second.Targets) self(target);
                    return;
                }
            }
        }
        result.push_back(path);
    };
    for (const auto &path : *rel) walk(path);
    return result;
}

bool TargetsOutput(const state::Registry &r, const OutputDefinition::Relationship &rel, const std::string &path) {
    if (!rel) return false;
    if (std::ranges::contains(*rel, path)) return true;
    return std::ranges::any_of(*rel, [](const auto &p) { return p.contains('.'); }) && std::ranges::contains(OutputTargets(r, rel), path);
}

OutputField PreviewField(const state::Registry &r, state::Entity viewport) {
    const auto id = r.get<const ViewCameraState>(viewport).Output.Variable;
    if (id != state::Null && r.valid(id))
        if (const auto *var = r.try_get<const OutputDefinition>(id)) return var->Field();
    return {};
}

OutputFrame ResolveOutput(const state::Registry &r, const OutputChoice &choice) {
    OutputFrame result;
    const auto lookup = [&](state::Entity id, OutputKind kind) -> const OutputDefinition * {
        const auto *out = r.valid(id) ? r.try_get<const OutputDefinition>(id) : nullptr;
        return out && out->Kind == kind ? out : nullptr;
    };
    const auto *settings = lookup(choice.Settings, OutputKind::Settings);
    if (!settings) return result;
    if (choice.Pass != state::Null) {
        const auto *pass = lookup(choice.Pass, OutputKind::Pass);
        if (!pass || OutputTargets(r, pass->Source) != std::vector{settings->Path}) return result;
    }
    const auto shutter = [](const OutputDefinition &def) {
        if (def.Fields.Shutter || !def.Instantaneous) return def.Fields.Shutter;
        return std::optional{*def.Instantaneous ? ShutterMode::Open : ShutterMode::Camera};
    };
    auto &f = result.Fields;
    f = settings->Fields;
    const auto *camera = settings;
    f.Shutter = shutter(*settings);
    if (choice.Product != state::Null) {
        const auto *product = lookup(choice.Product, OutputKind::Product);
        if (!product || !TargetsOutput(r, settings->Links, product->Path)) return result;
        if (choice.Variable != state::Null) {
            const auto *variable = lookup(choice.Variable, OutputKind::Variable);
            if (!variable || !TargetsOutput(r, product->Links, variable->Path) || !variable->Field()) return result;
        }
        const auto &p = product->Fields;
        if (p.Camera != state::Null || (product->Camera && !product->Camera->empty())) camera = product;
        if (p.Resolution) f.Resolution = p.Resolution;
        if (p.PixelAspect) f.PixelAspect = p.PixelAspect;
        if (p.Policy) f.Policy = p.Policy;
        if (p.Window) f.Window = p.Window;
        if (auto mode = shutter(*product)) f.Shutter = mode;
        if (p.DisableDof) f.DisableDof = p.DisableDof;
    }
    f.Camera = camera->Fields.Camera;
    // A forwarded relationship can change without editing this product or its settings.
    if (camera->Camera && std::ranges::any_of(*camera->Camera, [](const auto &target) { return target.contains('.'); })) {
        const auto paths = OutputTargets(r, camera->Camera);
        if (paths.size() != 1) f.Camera = state::Null;
        else if (!r.valid(f.Camera) || usd::PrimPathOf(r, f.Camera) != paths.front()) {
            f.Camera = state::Null;
            for (auto e : r.view<const CameraOptics>(state::Documents))
                if (usd::PrimPathOf(r, e) == paths.front()) {
                    f.Camera = e;
                    break;
                }
        }
    }
    f.PixelAspect = f.PixelAspect.value_or(1.f);
    f.Policy = f.Policy.value_or(Conform::Expand);
    f.Shutter = f.Shutter.value_or(ShutterMode::Camera);
    f.DisableDof = f.DisableDof.value_or(false);
    const auto size = f.Resolution.value_or(std::array{2048, 1080});
    const auto window = f.Window.value_or(numeric::vec4{0, 0, 1, 1});
    if (size[0] <= 0 || size[1] <= 0 || !(*f.PixelAspect > 0) || !std::isfinite(*f.PixelAspect)) return result;
    auto edge = [](float u, int d) { return std::ceil(double(u) * d - .5); };
    const double x = edge(window.x, size[0]), y = edge(window.y, size[1]);
    const auto w = edge(window.z, size[0]) - x, h = edge(window.w, size[1]) - y;
    if (!(w > 0 && h > 0 && w <= 16384 && h <= 16384 && std::abs(x) < 16777216 && std::abs(y) < 16777216 && double(size[1]) - y <= INT_MAX)) return result;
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
    if (choice.Settings != state::Null) {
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
        const float aspect = float(size[0]) * *f.PixelAspect / float(size[1]);
        float w = c.HalfWidth(aspect), h = c.HalfHeight;
        const auto policy = *f.Policy;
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
