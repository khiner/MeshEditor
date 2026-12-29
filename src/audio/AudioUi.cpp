#include "audio/AudioUi.h"
#include "animation/AnimationData.h"
#include "animation/Keying.h"
#include "graph/AudioGraphs.h"
#include "graph/Graph.h"
#include "graph/NodeEditor.h"
#include "timeline/Timeline.h"

#include "FileDialog.h"
#include "action/Audio.h"
#include "audio/AudioDevice.h"
#include "audio/AudioOutputConfig.h"
#include "audio/AudioQueries.h"
#include "audio/FftAnalysis.h"
#include "audio/SoundVertices.h"
#include "editor/AudioExcitation.h"
#include "editor/AudioIntegration.h"
#include "editor/AudioJobs.h"
#include "implot.h"
#include "imspinner.h"
#include "mesh/MeshStore.h"
#include "render/ObjectGeometry.h"
#include "scene/Entity.h"
#include "selection/SelectionComponents.h"
#include "ui/ChoiceCombo.h"
#include "ui/FieldEdit.h"
#include "ui/InterfaceTheme.h"
#include "ui/InterfaceUi.h"
#include "viewport/FrameState.h"
#include "viewport/InteractionComponents.h"
#include "viewport/ViewportIcons.h"

#include <format>

using numeric::dvec3;

namespace fs = std::filesystem;
using SurfaceSolveConfig = fastfem::SurfaceSolveConfig;
using ModalSolverConfig = fastfem::SolverConfig;
using TetConfig = fastfem::TetrahedralizationConfig;

using std::ranges::to;
using std::views::transform;
using namespace ImGui;

namespace {
constexpr ImVec2 ChartSize{-1, 160};

enum class WaveHit { None,
                     Start,
                     End,
                     Move,
                     Select };

WaveHit TrimWave(ClipRange &trim, uint64_t total, uint64_t at, float start, float end) {
    const bool active = IsItemActive(), released = IsItemDeactivated() && IsMouseReleased(ImGuiMouseButton_Left);
    if (!IsItemHovered() && !active && !released) return WaveHit::None;

    const auto &io = GetIO();
    const float left = GetItemRectMin().x, right = GetItemRectMax().x;
    const float l = start < left - .5f ? FLT_MAX : std::abs(start - io.MousePos.x);
    const float r = end > right + .5f ? FLT_MAX : std::abs(end - io.MousePos.x);
    auto hit = WaveHit::Select;
    if (!io.KeyShift && std::min(l, r) <= 8) hit = l < r ? WaveHit::Start : WaveHit::End;
    else if (!io.KeyShift && (trim.First || trim.End.value_or(total) < total) && io.MousePos.x >= start && io.MousePos.x < end) hit = WaveHit::Move;

    // ImGui has one active item. Hold only the grab origin and stage the edited range each frame.
    static struct {
        ClipRange Range;
        uint64_t Frame;
        WaveHit Handle;
    } grab;
    if (IsItemActivated()) grab = {trim, at, hit};
    if (active || released) hit = grab.Handle;
    if (hit == WaveHit::Move) SetMouseCursor(active ? ImGuiMouseCursor_ResizeAll : ImGuiMouseCursor_Hand);
    else if (hit == WaveHit::Select) SetMouseCursor(ImGuiMouseCursor_TextInput);
    else SetMouseCursor(ImGuiMouseCursor_ResizeEW);
    if (active && IsKeyPressed(ImGuiKey_Escape)) {
        ClearActiveID();
        action::Cancel();
        return WaveHit::None;
    }
    if ((!active && !released) || !IsMouseDragPastThreshold(ImGuiMouseButton_Left, 1.f)) return hit;

    const auto origin = grab.Range.Within(total);
    const auto shift = [&](uint64_t edge) {
        if (io.MousePos.x <= left) return at;
        if (io.MousePos.x >= right) return at + 1;
        return std::max(edge + at, grab.Frame) - grab.Frame;
    };
    trim = grab.Range;
    if (at != grab.Frame) {
        if (hit == WaveHit::Start) trim.First = std::min(shift(origin.First), std::max<uint64_t>(1, *origin.End) - 1);
        else if (hit == WaveHit::End) trim.End = std::clamp(shift(*origin.End), std::min(origin.First + 1, total), total);
        else if (hit == WaveHit::Move) {
            const auto first = std::min(total - origin.Size(), shift(origin.First));
            trim = {first, first + origin.Size()};
        } else trim = {std::min(grab.Frame, at), std::max(grab.Frame, at) + 1};
    }
    if (released) action::Commit();
    return hit;
}

// Draw only the visible columns. Keep the source extrema independent of trim and transport.
void WaveEditor(state::Registry &r, const ClipView &view, ClipRange &trim, std::optional<uint64_t> marker) {
    const auto &media = *view.Media;
    const auto base = view.Range.First, total = view.Range.Size();
    auto selected = trim.Within(total);
    auto &storage = *GetStateStorage();
    const auto zoom_id = GetID("Wave zoom"), scroll_id = GetID("Wave scroll");
    double width = double(total) / std::clamp(double(storage.GetFloat(zoom_id, 1)), 1., double(total));
    double left = std::clamp(double(storage.GetFloat(scroll_id)), 0., double(total) - width);
    const auto set_view = [&](double start, double count) {
        width = std::clamp(count, 1., double(total));
        left = std::clamp(start, 0., double(total) - width);
        storage.SetFloat(zoom_id, float(double(total) / width));
        storage.SetFloat(scroll_id, float(left));
    };
    const ImVec2 a = GetCursorScreenPos(), size{std::max(1.f, GetContentRegionAvail().x), 112};
    const auto b = ImVec2{a.x + size.x, a.y + size.y};
    InvisibleButton("Waveform", size);
    const auto &io = GetIO();
    const double mouse = std::clamp(io.MousePos.x - a.x, 0.f, size.x);
    const bool hover = IsItemHovered(), active = IsItemActive();
    if (!IsItemVisible() && !active && !IsItemDeactivated()) return;
    if (hover && !active) {
        auto &frame = r.Resources.get<FrameState>();
        const float pinch = std::exchange(frame.Magnification, 0.f);
        const float wheel = io.KeyCtrl ? io.MouseWheel : 0;
        if (pinch || wheel) {
            const double next = std::clamp(width * std::exp(-pinch - .35 * wheel), 1., double(total));
            set_view(left + mouse / size.x * (width - next), next);
        } else if (width < total) {
            // AppKit sends Shift-wheel as horizontal scroll. ImGui scales precise deltas by 0.01.
            const float pan = io.MouseWheelRequestAxisSwap ? io.MouseWheel : io.MouseWheelH;
            if (pan && (io.KeyShift || std::abs(pan) > std::abs(io.MouseWheel))) {
                const float points = pan * (frame.PreciseScrolling ? 100.f : 20.f);
                set_view(left - points * width / size.x, width);
            }
        }
    }
    if (hover && IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
        if (width < total || !selected.Size()) set_view(0, total);
        else set_view(selected.First, selected.Size());
    }
    if (BeginPopupContextItem()) {
        if (MenuItem("Fit selection", nullptr, false, selected.Size() > 0)) set_view(selected.First, selected.Size());
        if (MenuItem("Show all", nullptr, false, width < total)) set_view(0, total);
        EndPopup();
    }
    const double step = width / size.x;
    const auto x = [&](double t) { return a.x + float((t - left) / step); };
    const auto y = [&](float v) { return a.y + .5f * size.y * (1.f - .86f * v); };
    const auto at = std::min<uint64_t>(total - 1, uint64_t(left + step * mouse));
    const auto hit = TrimWave(trim, total, at, x(selected.First), x(*selected.End));
    selected = trim.Within(total);

    auto &draw = *GetWindowDrawList();
    draw.PushClipRect(a, b, true);
    draw.AddRectFilled(a, b, IM_COL32(16, 23, 33, 255));
    const float first = std::clamp(x(selected.First), a.x, b.x), end = std::clamp(x(*selected.End), a.x, b.x);
    draw.AddRectFilled({first, a.y}, {end, b.y}, GetColorU32(ImGuiCol_FrameBg));
    draw.AddLine({a.x, y(0)}, {b.x, y(0)}, IM_COL32(153, 191, 230, 65));
    constexpr auto color = IM_COL32(154, 204, 250, 255);
    auto samples = media.Mono();
    std::vector<float> window;
    const auto begin_frame = size_t(left);
    const auto end_frame = std::min<uint64_t>(total, size_t(left + step * size.x) + 2);
    if (media.Pages && step < Waveform::Block && end_frame - begin_frame <= 131072) {
        window = media.Read({base + begin_frame, base + end_frame}, true, false);
        samples = window;
    }
    const auto sample = [&](size_t i) { return samples[media.Pages ? i - begin_frame : base + i]; };
    if (step < 1. && !samples.empty()) {
        ImVec2 last{};
        for (size_t i = size_t(left); i < total && double(i) <= left + step * size.x + 1; ++i) {
            ImVec2 point{x(double(i) + .5), y(sample(i))};
            if (i != size_t(left)) draw.AddLine(last, point, color);
            if (step < .25) draw.AddCircleFilled(point, 2.f, color);
            last = point;
        }
    } else {
        for (int i = 0; i < int(std::ceil(size.x)); ++i) {
            const auto begin = size_t(left + i * step);
            const auto end = i + 1 >= size.x ? size_t(std::ceil(left + size.x * step)) : size_t(left + (i + 1) * step);
            if (begin >= total) break;
            const auto stop = std::min<uint64_t>(total, std::max(begin + 1, end));
            const auto peak = !media.Pages ? media.Peaks.Peak(samples, base + begin, base + stop) :
                samples.empty()            ? media.Peaks.Overview(base + begin, base + stop) :
                                             WavePeak::Of(samples.subspan(begin - begin_frame, stop - begin));
            draw.AddLine({a.x + i, y(peak.High)}, {a.x + i, y(peak.Low) + 1}, color);
        }
    }
    constexpr auto shade = IM_COL32(16, 23, 33, 155);
    draw.AddRectFilled(a, {first, b.y}, shade);
    draw.AddRectFilled({end, a.y}, b, shade);
    const auto handle = [&](float edge, float direction, WaveHit target) {
        if (edge < a.x - .5f || edge > b.x + .5f) return;
        const auto tint = GetColorU32(hit == target ? ImGuiCol_Text : ImGuiCol_SliderGrabActive);
        const float p = std::clamp(edge, a.x, b.x);
        const float bar = direction > 0 ? p : p - 2;
        draw.AddRectFilled({bar, a.y}, {bar + 2, b.y}, tint);
        draw.AddTriangleFilled({p, a.y}, {p + 10 * direction, a.y}, {p, a.y + 10}, tint);
    };
    handle(x(selected.First), 1, WaveHit::Start);
    handle(x(*selected.End), -1, WaveHit::End);
    if (marker) draw.AddLine({x(*marker), a.y}, {x(*marker), b.y}, GetColorU32(ImGuiCol_PlotLinesHovered), 2.f);
    draw.PopClipRect();
    if (hover) {
        static char status[64];
        float value;
        if (media.Copy(base + at, std::span{&value, 1}, true, false))
            ImFormatString(status, sizeof(status), "Frame %llu   ·   %.5f", (unsigned long long)at, value);
        else ImFormatString(status, sizeof(status), "Frame %llu", (unsigned long long)at);
        static constexpr auto help = "Scroll horizontally or Shift+scroll to pan. Pinch or Cmd+scroll to zoom. Double-click to fit the selection or show all. "
                                     "Drag an edge to trim, drag inside to move, or Shift-drag to select.";
        ui::Hovered = {.Label = "Waveform", .Help = help, .Status = status};
    }
}

void PlotMagnitudeSpectrum(const ClipView &clip) {
    if (!CollapsingHeader("Impact spectrum")) return;
    const auto rate = clip.Media->Rate;
    if (clip.Range.Size() < rate / 16 || rate / 16 <= 30) return TextDisabled("The impact window needs %u frames.", rate / 16);
    // The onset depends only on the immutable media and the first frame.
    static std::weak_ptr<const ClipMedia> source;
    static uint64_t first{};
    static std::vector<float> magnitude;
    static double spacing{};
    if (source.lock() != clip.Media || first != clip.Range.First) {
        const auto window = clip.Onset(false);
        if (window.empty()) return TextDisabled("Loading impact window…");
        const auto fft = ComputeFft(window, rate);
        source = clip.Media;
        first = clip.Range.First;
        spacing = double(rate) / fft.NumReal;
        const auto n = fft.NumReal / 2;
        magnitude.resize(n);
        for (size_t i = 0; i < n; ++i)
            magnitude[i] = 20.f * std::log10(std::max(1e-10f, std::abs(fft.Bins[i]) / float(n)));
    }
    if (ImPlot::BeginPlot("##spectrum", ChartSize)) {
        ImPlot::SetupAxes("Frequency (Hz)", "Magnitude (dB)");
        ImPlot::SetupAxesLimits(0, rate / 2., -200, 0, ImPlotCond_Always);
        ImPlot::PlotShaded("", magnitude.data(), int(magnitude.size()), -200., spacing);
        ImPlot::EndPlot();
    }
}

void EditRange(ClipRange &range, const ClipView &view) {
    const float space = GetContentRegionAvail().x - 2 * GetStyle().ItemSpacing.x;
    const bool narrow = space < GetFontSize() * 24;
    const float width = space * (narrow ? 1.f / 3 : .30f);
    const uint64_t zero = 0, last = view.Range.Size() - 1;
    auto end = range.End.value_or(view.Range.Size());
    if (end) --end;
    SetNextItemWidth(width);
    DragScalar("##start", ImGuiDataType_U64, &range.First, 1, &zero, &end, "Start  %llu", ImGuiSliderFlags_AlwaysClamp);
    ui::Describe("Start frame", "First sample frame to play.");
    SameLine();
    SetNextItemWidth(width);
    if (DragScalar("##end", ImGuiDataType_U64, &end, 1, &range.First, &last, "End  %llu", ImGuiSliderFlags_AlwaysClamp)) range.End = end + 1;
    ui::Describe("End frame", "Last sample frame to play, inclusive.");
    SameLine();
    SetNextItemWidth(-1);
    const auto rate = view.Media->Rate;
    double duration = double(view.Range.Slice(range).Size()) / rate;
    const double shortest = 1. / rate, longest = double(view.Range.Slice({range.First}).Size()) / rate;
    if (DragScalar("##duration", ImGuiDataType_Double, &duration, ui::DragSpeed(.001f), &shortest, &longest, narrow ? "%.6f s" : "Duration  %.6f s") && duration >= 0 && duration <= longest)
        range.End = duration == 0 ? std::nullopt : std::optional{range.First + std::max<uint64_t>(1, uint64_t(duration * rate + .5))};
    ui::Describe("Duration", "Selection length in seconds. Set to zero to follow the end of the file.");
}

void EditRegion(state::Registry &r, SoundVoice voice, ClipRange &range, const LiveSound *live = nullptr) {
    auto &audio = r.Resources.get<AudioSamples>();
    auto &view = voice.Clip;
    const auto *preview = audio.Live->Preview.get();
    const bool playing = preview && !preview->Finished.load();
    const bool current = playing && preview->Voice.Entity == voice.Entity && preview->Voice.Vertex == voice.Vertex;
    if (current) live = preview;
    std::optional<uint64_t> marker;
    if (view && live && !live->Finished.load() && live->Voice.Clip.Media == view.Media) {
        const auto at = live->Voice.Clip.Range.First + live->Frame.load();
        if (at >= view.Range.First && at < *view.Range.End) marker = at - view.Range.First;
    }

    const auto *icons = r.Resources.find<ViewportIcons>();
    const auto button = [&](const char *label, const char *help, auto icon, bool active = false, bool enabled = true) {
        BeginDisabled(!enabled);
        const bool clicked = ui::IconButton(label, icons ? &(icons->Timeline.*icon) : nullptr, active);
        EndDisabled();
        ui::Describe(label, help);
        return clicked;
    };
    const bool node = r.all_of<graph::Clip>(voice.Entity);
    const float h = GetFrameHeight(), width = GetContentRegionAvail().x;
    const float rounding = r.get<const InterfaceTheme>(state::Document).IconButtonRounding;
    ui::BeginIconButtonGroup(ImGuiAxis_X, {h, h}, node ? 4 : 2, rounding);
    const bool play = button("Play selection", "Preview the selected range without scene spatialization.", &TimelineIcons::Play, current, bool(view));
    const bool stop = button("Stop preview", "Stop the current preview.", &TimelineIcons::Stop, false, playing);
    if (node) {
        if (button("Loop", "Repeat the selection in both the audio graph and the preview.", &TimelineIcons::Loop, voice.Loop)) {
            voice.Loop = !voice.Loop;
            action::Emit(action::UpdateOf<&graph::Clip::Loop>(voice.Entity, voice.Loop));
        }
        if (button("Retrigger", "Restart the clip in the audio graph, including downstream effects.", &TimelineIcons::JumpStart, false, bool(view))) {
            ++audio.Retriggers[voice.Entity];
            graph::InvalidateAudioGraph(r);
        }
    }
    ui::EndIconButtonGroup();
    if (view) {
        const float space = width - GetItemRectSize().x - h;
        const auto channels = view.Media->Channels;
        const auto layout = channels == 1 ? "Mono" : channels == 2 ? "Stereo" :
                                                                     std::format("{} ch", channels);
        auto info = std::format("{:g} kHz   ·   {}   ·   {:.3f} s", view.Media->Rate / 1000., layout, view.Duration());
        if (CalcTextSize(info.c_str()).x + 2 * GetStyle().ItemSpacing.x > space) info = std::format("{:.3f} s", view.Duration());
        const float gap = (space - CalcTextSize(info.c_str()).x) * .5f;
        if (gap >= GetStyle().ItemSpacing.x) {
            SameLine(0, gap);
            AlignTextToFramePadding();
            TextColored({.68f, .75f, .83f, 1.f}, "%s", info.c_str());
            SameLine(0, gap);
        } else SameLine(0, std::max(1.f, space));
        ui::BeginIconButtonGroup(ImGuiAxis_X, {h, h}, 1, rounding);
        if (button("Reset trim", "Select the entire source.", &TimelineIcons::ResetTrim, false, range != ClipRange{})) range = {};
        ui::EndIconButtonGroup();
        WaveEditor(r, view, range, marker);
        EditRange(range, view);
        view.Range = view.Range.Slice(range);
        if (!view) TextDisabled("Empty selection");
    } else TextDisabled("%s", audio.Waiting ? "Loading recording…" : "Missing or empty recording");

    if (stop || (current && (!view || preview->Voice.Clip.Media != view.Media))) audio.Preview();
    else if (play) audio.Preview(voice);
    else if (current) {
        const auto &old = preview->Voice;
        if (old.Loop != voice.Loop || old.Spatial != voice.Spatial || old.Clip.Range != view.Range || old.Clip.Level != view.Level) {
            const auto at = old.Clip.Range.First + preview->Frame.load();
            audio.Preview(voice, at >= view.Range.First && at < *view.Range.End ? at - view.Range.First : 0);
        }
    }
    if (view) {
        view.Prefetch();
        PlotMagnitudeSpectrum(view);
    }
}

void EditSample(state::Registry &r, SampleClip &clip, SoundVoice voice, const LiveSound *live = nullptr) {
    if (!clip.File.empty()) TextWrapped("%s", clip.File.filename().c_str());
    voice.Clip = r.Resources.get<AudioSamples>().Source(clip);
    voice.Clip.Level *= clip.Level;
    EditRegion(r, voice, clip.Range, live);
}

void PlotModeData(std::span<const float> data, const char *label, const char *units) {
    if (data.empty() || !ImPlot::BeginPlot(label, ChartSize)) return;
    ImPlot::SetupAxes("Mode index", units);
    ImPlot::SetupAxesLimits(-.5, data.size() - .5, 0, std::ranges::max(data), ImPlotCond_Always);
    ImPlot::PlotBars("", data.data(), int(data.size()), .9);
    ImPlot::EndPlot();
}

void DrawModalSettings(state::Registry &r, state::Entity e, const ModalSolveSettings &settings, const AcousticMaterial &material) {
    const ContactSurface default_surface = WithPreset({}, surfaces::acoustic::Default);
    const auto &surface = r.all_of<ContactSurface>(e) ? r.get<const ContactSurface>(e) : default_surface;
    ui::PatchEdit fs{settings, e};

    if (ui::PropertyGroup group{"Material and contact"}) {
        if (ui::PropertyRow row{"Presets"}) ui::ChoiceCombo(row.Label, material.Name, materials::acoustic::All | transform(&AcousticMaterial::Name), std::identity{}, [&](const std::string &name) {
            action::Emit(action::audio::SetMaterialPreset{name, false, e});
        });
        ui::DrawFields<AcousticMaterialProperties>(ui::PatchEdit{material, e}.Sub<&AcousticMaterial::Properties>());
        DrawContactSurfaceControls(r, e, surface, material);
    }
    ui::PropertyGroup solver{"Solver settings"};
    if (!solver) return;
    if (ui::PropertyMatches("Modes")) SeparatorText("Modes");
    ui::DrawFields<ModalSolverConfig>(fs.Sub<&ModalSolveSettings::Solve, &SurfaceSolveConfig::Modal>());

    fs.Draw<&ModalSolveSettings::Discretization>();
    auto solve = fs.Sub<&ModalSolveSettings::Solve>();
    if (settings.Discretization == fastfem::Discretization::Tet10) {
        const char *label = field::ChainLabel<&SurfaceSolveConfig::Tetrahedralization>.c_str();
        if (ui::PropertyMatches(label)) SeparatorText(label);
        auto tet = solve.Sub<&SurfaceSolveConfig::Tetrahedralization>();
        ui::DrawFields<TetConfig, &TetConfig::Holes>(tet);
        solve.Draw<&SurfaceSolveConfig::SurfaceSimplificationRatio>();
        if (settings.Solve.Tetrahedralization.Refinement == fastfem::TetRefinement::QualityAndResolution) solve.Draw<&SurfaceSolveConfig::Resolution>();
        if (ui::PropertyMatches("Add hole seed remove hole seed holes")) tet.Run<&TetConfig::Holes>([](std::vector<dvec3> &holes) {
            constexpr auto &spec = field::SpecOf<&TetConfig::Holes>;
            bool changed = false;
            std::optional<size_t> removed;
            for (size_t i = 0; i < holes.size(); ++i) {
                ui::ScopedID itemID{int(i)};
                changed |= InputScalarN(spec.Label, ImGuiDataType_Double, &holes[i].x, 3);
                ui::Describe(spec.Label, spec.Help);
                SameLine();
                if (ui::RemoveButton("Remove hole seed", "Remove this point from the list of holes for tetrahedralization.")) removed = i;
            }
            if (removed) holes.erase(holes.begin() + *removed);
            if (Button("Add hole seed")) {
                holes.emplace_back();
                changed = true;
            }
            ui::Describe("Add hole seed", spec.Help);
            return changed || removed;
        });
    } else {
        ui::DrawFields<SurfaceSolveConfig, &SurfaceSolveConfig::Modal, &SurfaceSolveConfig::Tetrahedralization, &SurfaceSolveConfig::SurfaceSimplificationRatio>(solve);
    }
}

void DrawVertexSamples(state::Registry &r, state::Entity e, const VertexSamples *samples, const std::vector<uint32_t> &selected) {
    if (selected.empty()) {
        PushTextWrapPos(0);
        TextDisabled("Select vertices in Edit mode or strike one in Excite mode.");
        PopTextWrapPos();
        return;
    }
    const auto assign = [e](std::vector<uint32_t> vertices, const SampleClip &clip) {
        return action::audio::AssignVertexSamples{std::move(vertices), std::make_unique<SampleClip>(clip), e};
    };

    // Keep the drag targets separate if their values pass through another group's values.
    static ImGuiID editing{};
    static std::vector<uint32_t> targets;
    if (editing != GetActiveID()) {
        editing = 0;
        targets.clear();
    }
    std::vector<std::vector<uint32_t>> groups;
    std::vector<uint32_t> assigned;
    if (samples) {
        std::map<std::pair<bool, const SampleClip &>, size_t> index;
        for (auto vertex : selected) {
            const auto it = samples->Clips.find(vertex);
            if (it == samples->Clips.end()) continue;
            assigned.push_back(vertex);
            const bool held = std::ranges::binary_search(targets, vertex);
            const auto [group, added] = index.try_emplace({held, it->second}, groups.size());
            if (added) groups.emplace_back();
            groups[group->second].push_back(vertex);
        }
    }

    const auto label = selected.size() > 1 ? std::format("Assign sample to {} vertices…", selected.size()) : std::string{assigned.empty() ? "Assign sample…" : "Replace sample…"};
    if (Button(label.c_str())) {
        FileDialog::ShowOpen(AudioFileExtensions, [&r, e, epoch = r.Epoch, selected, assign](const fs::path &path) mutable {
            if (r.Epoch == epoch && r.valid(e)) action::Emit(assign(std::move(selected), {path}));
        });
    }
    if (!assigned.empty()) {
        SameLine();
        const auto remove = assigned.size() > 1 ? std::format("Remove {} samples", assigned.size()) : std::string{"Remove sample"};
        if (Button(remove.c_str())) return action::Emit(action::audio::RemoveVertexSamples{std::move(assigned), e});
    }
    const bool shared = groups.size() == 1 && assigned.size() == selected.size();
    if (!shared) {
        SampleClip source;
        ChooseClip(r, source);
        if (source.Node != state::Null) action::Emit(assign(selected, source));
    }

    for (const auto &vertices : groups) {
        const auto &mix = *r.Resources.get<AudioSamples>().Live;
        const auto vertex = vertices.front();
        const auto &current = samples->Clips.at(vertex);
        auto clip = current;
        const auto matches = [&](const auto &hit) { return hit->Voice.Entity == e && std::ranges::binary_search(vertices, hit->Voice.Vertex); };
        const auto live = std::ranges::find_if(mix.Live, matches);
        const auto preview = mix.Preview && matches(mix.Preview) ? mix.Preview->Voice.Vertex : vertex;
        ui::ScopedID vertexID{int(vertex)};
        if (vertices.size() == 1) SeparatorText(std::format("Vertex {}", vertex).c_str());
        else if (vertices.size() <= 6) SeparatorText(std::format("Vertices {:n}", vertices).c_str());
        else SeparatorText(std::format("{} selected vertices", vertices.size()).c_str());
        if (shared || clip.Node != state::Null) ChooseClip(r, clip);
        EditSample(r, clip, {.Entity = e, .Vertex = preview}, live == mix.Live.end() ? nullptr : live->get());
        DragFloat("Level", &clip.Level, .01f, 0.f, 4.f);
        ui::Gesture(clip != current, [&] {
            if (!editing && IsAnyItemActive()) {
                editing = GetActiveID();
                targets = vertices;
            }
            return assign(vertices, clip);
        });
    }
}

bool ImpulseJoystick(vec2 &pos) {
    constexpr float radius{32.f};
    const auto p0 = GetCursorScreenPos();
    InvisibleButton("impulse", {radius * 2, radius * 2}, ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
    const ImVec2 center{p0.x + radius, p0.y + radius};
    bool changed = false;
    if (IsItemActive() && IsMouseDown(ImGuiMouseButton_Left)) {
        const auto m = GetIO().MousePos;
        pos = {(m.x - center.x) / radius, -(m.y - center.y) / radius};
        if (const float len = Length(pos); len > 1.f) pos /= len;
        changed = true;
    } else if (IsItemClicked(ImGuiMouseButton_Right)) {
        pos = {0, 0};
        changed = true;
    }
    if (changed) MarkItemEdited(GetItemID());
    auto &dl = *GetWindowDrawList();
    dl.AddCircleFilled(center, radius, GetColorU32(ImGuiCol_FrameBg));
    dl.AddCircle(center, radius, GetColorU32(ImGuiCol_Border));
    dl.AddCircleFilled({center.x + pos.x * radius, center.y - pos.y * radius}, 4.f, GetColorU32(IsItemActive() ? ImGuiCol_SliderGrabActive : ImGuiCol_SliderGrab));
    return changed;
}
} // namespace

std::string ChooseClip(const state::Registry &r, SampleClip &clip, bool required) {
    const auto &audio = r.Resources.get<const AudioSamples>();
    if (audio.Outputs.empty() && clip.Node == state::Null) return {};
    const auto name = [&](graph::ClipOutput output) -> std::string {
        if (output.Node == state::Null) return clip.File.empty() ? "Choose clip…" : "File";
        if (!audio.Outputs.contains({output.Node, output.Socket})) return "Missing clip";
        auto title = graph::NodeTitle(r, output.Node);
        if (const auto *label = graph::SocketOf(r, output.Node, output.Socket).Name) title += std::format(": {}", label);
        return title;
    };
    const auto pick = [&](graph::ClipOutput output) { clip = {.Node = output.Node, .Socket = output.Socket}; };
    if (required && !audio.Outputs.contains({clip.Node, clip.Socket})) {
        const auto clips = graph::ClipOutputs(r);
        if (clips.empty()) return {};
        pick(clips.front());
    }
    ui::ChoiceCombo(required ? "Clip" : "Clip output", graph::ClipOutput{clip.Node, clip.Socket}, [&] { return graph::ClipOutputs(r); }, name, pick);
    if (required) return name({clip.Node, clip.Socket});
    const auto &output = audio.Output(clip.Node, clip.Socket);
    if (!output.File.empty() && !output.Stem && Button("Unlink and keep selection")) clip = audio.Flatten(clip);
    return {};
}

void DrawClipEditor(state::Registry &r, state::Entity node) {
    auto &audio = r.Resources.get<AudioSamples>();
    const auto link = graph::InputOf(r, node, graph::ParameterSocket<&graph::Clip::File>);
    const auto &input = audio.Output(link.FromNode, link.FromSocket);
    auto view = input.File.empty() ? audio.Source(audio.Output(node, graph::InputCountOf(r, node))) : audio.Resolve(input);
    const auto &clip = r.get<const graph::Clip>(node);
    auto range = clip.Range;
    ui::ScopedID nodeID{node};
    view.Level *= clip.Level;
    EditRegion(r, {.Clip = view, .Entity = node, .Spatial = false, .Loop = clip.Loop}, range);
    ui::Gesture(range != clip.Range, [&] { return action::audio::EditClipRange{node, range}; });
}

void DrawEmitterEditor(state::Registry &r, state::Entity e) {
    const auto *sound = r.try_get<const AudioEmitter>(e);
    const bool nested = !sound || r.get<const ObjectKind>(e).Value != ObjectType::Empty;
    std::optional<ui::PropertyGroup> group;
    if (nested && !group.emplace("Scene sound", nullptr, sound)) return;
    const auto fps = r.get<const TimelineRange>(state::Document).Fps;
    const auto set = [e](AudioEmitter value) { return action::audio::SetEmitter{e, std::make_unique<AudioEmitter>(std::move(value))}; };
    const auto start = animation::CurrentSeconds(r);
    const auto file = sound ? "Replace file…" : "Attach file…";
    if (ui::PropertyMatches(file) && Button(file)) {
        FileDialog::ShowOpen(AudioFileExtensions, [&r, e, epoch = r.Epoch, start, set](const fs::path &path) {
            if (r.Epoch != epoch || !r.valid(e)) return;
            const auto *current = r.try_get<const AudioEmitter>(e);
            auto value = current ? *current : AudioEmitter{.Start = start};
            value.Clip = {path};
            action::Emit(set(std::move(value)));
        });
    }
    auto value = sound ? *sound : AudioEmitter{.Start = start};
    if (ui::PropertyMatches("Audio clip")) ChooseClip(r, value.Clip);
    if (sound) {
        if (ui::PropertyMatches("Sample waveform region preview play")) EditSample(r, value.Clip, {.Entity = e, .Spatial = value.Spatial, .Loop = value.Loops()});
        int mode = int(value.Mode);
        if (ui::PropertyRow row{"Playback"}; row && Combo(row.Label, &mode, "Once\0Once to end frame\0Loop\0Loop to end frame\0Loop from stage start\0")) value.Mode = SoundMode(mode);
        const auto edit_time = [&](const char *label, double &time) {
            double frame = 1. + time * fps;
            if (ui::PropertyRow row{label}; row && InputDouble(row.Label, &frame, 1, 10, "%.5f")) time = (frame - 1.) / fps;
        };
        if (value.Mode != SoundMode::LoopStage) edit_time("Scene start frame", value.Start);
        if (value.HasEnd()) edit_time("Scene stop frame", value.End);
        if (ui::PropertyRow row{"First pass offset (s)"}) InputDouble(row.Label, &value.Offset, 0, 0, "%.6f");
        ui::KeyedRow(r, e, animation::Target<&AudioEmitter::Gain>(), "Gain", [&](const char *label) { InputDouble(label, &value.Gain); });
        if (ui::PropertyRow row{"Spatial"}) Checkbox(row.Label, &value.Spatial);
    }
    if (sound && ui::PropertyMatches("Detach sound") && Button("Detach sound")) action::Emit(action::audio::DetachEmitter{e});
    else ui::Gesture(sound ? value != *sound : value.Clip.Node != state::Null, [&] { return set(std::move(value)); });
}

namespace {
void DrawStrike(state::Registry &r, state::Entity e, state::Entity mesh, const SoundVertices &sound, uint32_t vertex, const StrikePoint &point) {
    BeginDisabled(!point);
    Button("Strike");
    if (IsItemActivated()) action::Emit(action::audio::StartExcite{vertex, e, StrikeSeconds(r)});
    else if (IsItemDeactivated()) action::Emit(action::audio::StopExcite{e});
    EndDisabled();
    ui::Describe("Strike", "Simulate an impact at the chosen vertex. Auto keying records the strike on the timeline.");
    SameLine();

    const auto &tool = r.get<const Interaction>(state::Document);
    const auto &store = r.Resources.get<const MeshStore>();
    const auto vertices = store.Arenas().SoundVertices.Get(sound.Vertices);
    const auto selected = [&] {
        const auto mask = store.GetSelectedElements(GetMesh(r, mesh).GetStoreId(), Element::Vertex);
        return vertices | std::views::filter([&](uint32_t v) { return mask.Contains(v); }) | to<std::vector>();
    };
    const auto name = [&](uint32_t v) -> std::string {
        if (v == InvalidOffset) return "Select vertex";
        const auto p = v == vertex ? point : StrikePointAt(r, e, v);
        return std::format("{}   ·   {}", v, !p.Sample ? "Modal" : p.ModalIndex ? "Sample + Modal" :
                                                                                  "Sample");
    };
    const auto pick = [&](uint32_t v) { action::Emit(action::audio::SetExciteVertex{v, e}); };
    const bool edit = tool.Mode == InteractionMode::Edit;
    BeginDisabled(edit && (r.get<const EditMode>(state::Document).Value != Element::Vertex || !r.all_of<MeshElementSelection>(mesh)));
    if (edit) ui::ChoiceCombo("Vertex", point ? vertex : InvalidOffset, selected, name, pick);
    else ui::ChoiceCombo("Vertex", point ? vertex : InvalidOffset, vertices, name, pick);
    EndDisabled();
    ui::Describe("Vertex", "Choose a strike point. In Edit mode only selected vertices are listed.");

    if (point.Sample && point.ModalIndex) {
        ui::InlineLabel("At shared points");
        const auto source = [&](const char *label, bool modal) {
            if (RadioButton(label, point.Modal == modal) && point.Modal != modal) action::Emit(action::audio::SetStrikeSource{e, modal});
            ui::Describe("Strike source", "Use this response for strikes and collisions at every vertex on this object with both a sample and a modal impact point.");
        };
        source("Sample", false);
        SameLine();
        source("Modal", true);
    }
    if (point.Modal) {
        TextUnformatted("Impact angle");
        ui::Edit{r, state::Document}.Run<&Striker::Tilt>(ImpulseJoystick);
        ui::Describe("Impact angle", "Strike direction relative to the surface, from perpendicular at the center to tangent at the edge. Right-click to recenter.");
    }
}

void DrawModalModel(state::Registry &r, state::Entity e, state::Entity mesh, const ModalModes *modes, std::optional<uint32_t> index) {
    const auto defaults = DefaultModalSettings(r, e);
    const auto &settings = r.all_of<ModalSolveSettings>(e) ? r.get<const ModalSolveSettings>(e) : defaults;
    const auto &material = r.all_of<AcousticMaterial>(e) ? r.get<const AcousticMaterial>(e) : materials::acoustic::All.front();
    const auto count = GetMesh(r, mesh).VertexCount();
    const bool solving = IsSolving(r, e);
    const auto *samples = r.try_get<const VertexSamples>(e);
    const bool missing = !count ||
        (settings.Points == ImpactPoints::ExistingModelPoints && (!modes || modes->Vertices.empty())) ||
        (settings.Points == ImpactPoints::SampleVertices && (!samples || samples->Clips.empty())) ||
        (settings.Points == ImpactPoints::SelectedVertices && SelectedSoundVertices(r, mesh).empty());
    const char *label = solving ? "Solving…" : modes ? "Update model" :
                                                       "Create model";
    const bool show = ui::PropertyMatches(label);
    if (show) {
        BeginDisabled(solving || missing);
        if (Button(label)) {
            if (!modes) action::Emit(action::audio::EnsureModalSettings{e});
            LaunchModalSolve(r, e, settings, material);
        }
        EndDisabled();
    }
    if (modes && ui::PropertyMatches("Remove model")) {
        if (show && GetContentRegionAvail().x >= GetItemRectSize().x + GetStyle().ItemSpacing.x + CalcTextSize("Remove model").x + 2 * GetStyle().FramePadding.x) SameLine();
        if (Button("Remove model")) action::Emit(action::audio::RemoveModalModel{e});
        ui::Describe("Remove model", "Remove the modal response and its impact points. Keep vertex samples, solver settings and recorded strikes.");
    }

    ui::PatchEdit fields{settings, e};
    fields.Draw<&ModalSolveSettings::Points>();
    if (missing && ui::PropertyMatches("Impact points")) TextWrapped("No vertices available for these impact points.");
    if (count && settings.Points == ImpactPoints::Automatic) {
        fields.Draw<&ModalSolveSettings::NumVertices>([&](const char *label, uint32_t &value) {
            const uint32_t min = 1;
            value = std::clamp(value, min, count);
            return SliderScalar(label, ImGuiDataType_U32, &value, &min, &count);
        });
    }
    DrawModalSettings(r, e, settings, material);
    if (!modes) return;
    if (ui::PropertyGroup group{"Synthesis"}) {
        ui::Edit fe{r, e};
        ui::DrawFields<ModalGain>(fe);
        ui::DrawFields<ModalTuning>(fe);
    }
    if (ui::PropertyGroup group{"Modal data charts", "Mode frequencies T60s gains"}) {
        PlotModeData(modes->Freqs, "Mode frequencies", "Frequency (Hz)");
        PlotModeData(modes->T60s, "Mode T60s", "T60 decay time (s)");
        if (index && *index < modes->Shapes.size()) {
            const auto direction = ExciteDirection(r, e, modes->Vertices[*index]);
            const auto gains = modes->Shapes[*index] | transform([&](const vec3 &s) { return std::abs(Dot(s, direction)); }) | to<std::vector>();
            PlotModeData(gains, "Mode gains", "Gain");
        }
    }
}

void DrawRecordedStrikes(state::Registry &r, state::Entity e) {
    const auto animation = r.get<const Animations>(state::Document).Active;
    std::optional<ui::PropertyGroup> strikes;
    for (auto [id, hit] : r.view<const AudioStrike>().each()) {
        if (hit.Owner != e || hit.Animation != animation) continue;
        if (!strikes && !strikes.emplace("Recorded strikes", "Scene frame delete strike")) return;
        ui::ScopedID sampleID{id};
        const auto fps = r.get<const TimelineRange>(state::Document).Fps;
        double frame = 1. + hit.Seconds * fps;
        Text("Vertex %u   ·   %s", hit.Vertex, hit.Modal ? "Modal" : "Sample");
        if (hit.Modal) {
            const auto target = StrikeTarget(r, hit);
            if (target == state::Null || !StrikePointAt(r, target, hit.Vertex).ModalIndex) TextDisabled("Modal impact point unavailable");
        }
        if (InputDouble("Scene frame", &frame, 1., 10., "%.5f")) action::Emit(action::audio::EditStrike{id, (frame - 1.) / fps});
        if (Button("Delete strike")) action::Emit(action::audio::EditStrike{id, {}});
    }
}
} // namespace

void DrawObjectAudioControls(state::Registry &r, state::Entity e, state::Entity mesh) {
    if (e == state::Null || mesh == state::Null) return;
    const auto *samples = r.try_get<const VertexSamples>(e);
    const auto *modes = r.try_get<const ModalModes>(e);
    const auto vertex = ActiveMeshVertex(r, mesh);
    const auto point = StrikePointAt(r, e, vertex);
    if (const auto *sound = r.try_get<const SoundVertices>(e); sound && ui::PropertyMatches("Strike impact")) DrawStrike(r, e, mesh, *sound, vertex, point);
    const bool editing = r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit;
    const auto sample_label = std::format("Vertex samples   {}###Vertex samples", samples ? samples->Clips.size() : 0);
    if (ui::PropertyGroup group{sample_label.c_str(), "sample clips assign vertices load clear", samples || editing}) {
        DrawVertexSamples(r, e, samples, SelectedSoundVertices(r, mesh));
    }
    const auto points = modes ? modes->Positions.size() : 0;
    const auto modal_label = std::format("Modal model   {} impact point{}###Modal model", points, points == 1 ? "" : "s");
    if (ui::PropertyGroup group{modal_label.c_str(), nullptr, bool(modes)}) {
        DrawModalModel(r, e, mesh, modes, point.ModalIndex);
    }
    DrawRecordedStrikes(r, e);
}

void DrawGlobalSynthControls(state::Registry &r) {
    ui::Edit f{r, state::Document};
    const bool samples = !r.view<const VertexSamples>().empty(), modes = !r.view<const ModalModes>().empty();
    if ((samples || modes) && CollapsingHeader("Impacts", ImGuiTreeNodeFlags_DefaultOpen)) {
        f.Draw<&ModalSoundControls::MinContactSpeed>();
        if (samples) f.Draw<&ModalSoundControls::SampleGain>();
    }
    if (modes && CollapsingHeader("Modal synthesis", ImGuiTreeNodeFlags_DefaultOpen)) {
        ui::DrawFields<ModalSoundControls, &ModalSoundControls::SampleGain, &ModalSoundControls::MinContactSpeed>(f);

        DrawSurfaceSynthControls(r);

        SeparatorText("Striker");
        const auto &striker = r.get<const Striker>(state::Document);
        ui::ChoiceCombo("Material", striker.Material.Name, materials::acoustic::All | transform(&AcousticMaterial::Name), std::identity{}, [&](const std::string &name) {
            action::Emit(action::audio::SetMaterialPreset{name, true});
        });
        ui::DrawFields<Striker, &Striker::Material>(f);
        Text("Mass: %.3g kg", StrikerMass(striker));
        ui::Describe("Striker mass", "Mass of the capsule mallet that strikes objects. A harder material or lighter capsule brightens the contact.");
    }
}

void DrawAudioDebug(const state::Registry &r) {
    const auto &m = r.Resources.get<const ModalAudio>();
    const auto &bank = *m.Live;

    SeparatorText("Device");
    if (const auto rate = r.Resources.get<const AudioDeviceInfo>().SampleRate) {
        const auto &name = r.Resources.get<const AudioOutputConfig>().DeviceName;
        Text("%s at %u Hz", name.empty() ? "System default" : name.c_str(), rate);
    } else {
        TextUnformatted("No output device");
    }

    SeparatorText("Modal bank");
    Text("Objects: %zu, modes: %zu", bank.Entities.size(), bank.CoeffRe.size());
    Text("Impacts: %u / %u", m.ActiveImpacts.load(std::memory_order_relaxed), m.MaxImpacts.load(std::memory_order_relaxed));
    Text("Energy: %.3g J, peak %.3g J", m.ModalEnergy.load(std::memory_order_relaxed), m.PeakModalEnergy.load(std::memory_order_relaxed));
    ui::Describe("Modal energy", "Mechanical energy in the mode banks, in joules. A peak that rises between strikes means a channel is feeding the modes.");

    SeparatorText("Render");
    const auto share = m.RenderShare.load(std::memory_order_relaxed);
    static constexpr const char *RenderHelp{"Render time per audio block as a share of the block's duration. Above 100% the device underruns."};
    Text("Block: %.2f ms (%.0f%% of budget)", m.RenderSeconds.load(std::memory_order_relaxed) * 1e3f, share * 100);
    ui::Describe("Render block", RenderHelp);
    Text("Worst: %.0f%%", m.PeakRenderShare.load(std::memory_order_relaxed) * 100);
    ui::Describe("Worst render block", RenderHelp);

    SeparatorText("Event queue");
    const auto queued = m.EventWrite.load(std::memory_order_relaxed) - m.EventRead.load(std::memory_order_acquire);
    Text("Queued: %u / %u", queued, ModalAudio::EventCapacity);
    Text("Dropped: %llu", m.EventsDropped);
    ui::Describe("Dropped events", "Strike and contact events dropped because the queue was full");

    DrawSurfaceContactDebug(r);
}

namespace {
std::string_view SolveStageLabel(fastfem::SolveStage stage) {
    using enum fastfem::SolveStage;
    switch (stage) {
        case PreparingSurface: return "Preparing surface";
        case GeneratingTetrahedra: return "Generating tetrahedra";
        case BuildingFiniteCellGrid: return "Building finite-cell grid";
        case ComputingMassProperties: return "Computing mass properties";
        case BuildingTopology: return "Building topology";
        case AssemblingOperators: return "Assembling operators";
        case Factorizing: return "Factorizing";
        case SolvingEigenproblem: return "Solving eigenproblem";
        case SamplingModes: return "Sampling modes";
        case Finalizing: return "Finalizing modal model";
        case Complete: return "Complete";
    }
}
} // namespace

void DrawModalJobsOverlay(state::Registry &r) {
    const auto &jobs = r.Resources.get<const ModalSolveJobs>().Jobs;
    if (jobs.empty()) return;

    constexpr float Pad{12.f};
    const auto anchor = GetWindowPos() + ImVec2{Pad, GetWindowSize().y - Pad};
    SetNextWindowPos(anchor, ImGuiCond_Always, {0.f, 1.f});
    SetNextWindowBgAlpha(0.85f);
    PushStyleVar(ImGuiStyleVar_WindowPadding, {10.f, 6.f});
    PushStyleVar(ImGuiStyleVar_WindowRounding, 6.f);
    PushStyleVar(ImGuiStyleVar_ItemSpacing, {GetStyle().ItemSpacing.x, 6.f});
    PushStyleVar(ImGuiStyleVar_FramePadding, {8.f, 3.f});
    constexpr ImGuiWindowFlags OverlayFlags =
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
        ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoMove;
    if (Begin("Modal solve jobs", nullptr, OverlayFlags)) {
        BringWindowToDisplayFront(GetCurrentWindow());
        for (const auto &job : jobs) {
            const auto &monitor = *job->Work.Monitor;
            ui::ScopedID jobID{job.get()};
            BeginGroup();
            AlignTextToFramePadding();
            ImSpinner::SpinnerRotateSegmentsPulsar("##spinner", GetTextLineHeight() * 0.5f, 2.f, GetColorU32(ImGuiCol_Text), 1.1f, 3, 3);
            SameLine();
            const auto stage = SolveStageLabel(monitor.Stage.load(std::memory_order_relaxed));
            Text("%s: %.*s", job->Work.Title.c_str(), int(stage.size()), stage.data());
            SameLine(0.f, GetStyle().ItemSpacing.x * 3.f);
            const bool cancelled = job->Work.Cancelled();
            if (cancelled) BeginDisabled();
            if (Button("Cancel")) job->Work.RequestCancel();
            if (cancelled) EndDisabled();
            EndGroup();
            const float progress = monitor.Progress.load(std::memory_order_relaxed);
            ProgressBar(progress > 0.f ? progress : -float(GetTime()), {GetItemRectSize().x, 3.f}, "");
        }
    }
    End();
    PopStyleVar(4);
}
