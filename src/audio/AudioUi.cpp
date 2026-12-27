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
#include "editor/AudioJobs.h"
#include "implot.h"
#include "imspinner.h"
#include "mesh/MeshStore.h"
#include "render/ObjectGeometry.h"
#include "scene/Entity.h"
#include "selection/SelectionComponents.h"
#include "ui/ChoiceCombo.h"
#include "ui/FieldEdit.h"
#include "ui/InterfaceUi.h"
#include "viewport/InteractionComponents.h"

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

// Draw only the visible columns. Keep the source extrema independent of trim and transport.
void WaveEditor(const ClipView &view, ClipRange &trim, std::optional<uint64_t> marker) {
    const auto &media = *view.Media;
    const auto base = view.Range.First, total = view.Range.Size();
    const ImVec2 a = GetCursorScreenPos(), size{std::max(1.f, GetContentRegionAvail().x), 112};
    auto &storage = *GetStateStorage();
    const auto zoom_id = GetID("Wave zoom"), scroll_id = GetID("Wave scroll");
    double zoom = std::clamp(double(storage.GetFloat(zoom_id, 1)), 1., double(total));
    double left = std::clamp(double(storage.GetFloat(scroll_id)), 0., double(total) - total / zoom);
    const auto set_view = [&](double x, double width) {
        storage.SetFloat(zoom_id, float(double(total) / std::clamp(width, 1., double(total))));
        storage.SetFloat(scroll_id, float(x));
    };
    InvisibleButton("Waveform", size, ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonMiddle);
    const auto &io = GetIO();
    const double step = double(total) / (zoom * size.x);
    const double mouse = std::clamp(io.MousePos.x - a.x, 0.f, size.x);
    const auto x = [&](double t) { return a.x + float((t - left) / step); };
    const auto y = [&](float v) { return a.y + .5f * size.y * (1.f - .94f * v); };
    const auto frame = [&](double px) { return std::min<uint64_t>(total - 1, uint64_t(left + step * px)); };
    const auto at = frame(mouse);
    if (IsItemHovered() && !IsItemActive() && io.MouseWheel != 0.f) {
        const double width = std::clamp(step * size.x * std::pow(.7, io.MouseWheel), 1., double(total));
        set_view(left + mouse * (step - width / size.x), width);
    }
    if (IsItemActive() && IsMouseDown(ImGuiMouseButton_Middle)) set_view(left - io.MouseDelta.x * step, step * size.x);
    auto selected = trim.Within(total);
    // Derive the preview from the current range. Only the release commits an edit.
    if ((IsItemActive() || IsItemDeactivated()) && GetMouseDragDelta(ImGuiMouseButton_Left, 1.f).x != 0) {
        const float down = io.MouseClickedPos[ImGuiMouseButton_Left].x;
        const auto anchor = frame(std::clamp(down - a.x, 0.f, size.x));
        const float l = std::abs(x(selected.First) - down), r = std::abs(x(*selected.End) - down);
        auto edit = trim;
        if (std::min(l, r) <= 7) {
            if (l < r) edit.First = std::min(at, std::max<uint64_t>(1, *selected.End) - 1);
            else edit.End = std::max(at, selected.First) + 1;
        } else if (anchor >= selected.First && anchor < *selected.End) {
            const auto first = std::min(total - selected.Size(), std::max(selected.First + at, anchor) - anchor);
            edit = {first, first + selected.Size()};
        } else edit = {std::min(anchor, at), std::max(anchor, at) + 1};
        selected = edit.Within(total);
        if (IsItemDeactivated() && IsMouseReleased(ImGuiMouseButton_Left)) trim = edit;
    }
    const auto b = ImVec2{a.x + size.x, a.y + size.y};
    auto &draw = *GetWindowDrawList();
    draw.PushClipRect(a, b, true);
    draw.AddRectFilled(a, b, GetColorU32(ImGuiCol_FrameBg));
    draw.AddLine({a.x, y(0)}, {b.x, y(0)}, GetColorU32(ImGuiCol_Border));
    const auto color = GetColorU32(ImGuiCol_PlotLines);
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
    const float first = std::clamp(x(selected.First), a.x, b.x), end = std::clamp(x(*selected.End), a.x, b.x);
    draw.AddRectFilled(a, {first, b.y}, IM_COL32(0, 0, 0, 135));
    draw.AddRectFilled({end, a.y}, b, IM_COL32(0, 0, 0, 135));
    for (const float edge : {x(selected.First), x(*selected.End)}) draw.AddLine({edge, a.y}, {edge, b.y}, GetColorU32(ImGuiCol_SliderGrabActive), 3.f);
    if (marker) draw.AddLine({x(*marker), a.y}, {x(*marker), b.y}, GetColorU32(ImGuiCol_PlotLinesHovered), 2.f);
    draw.PopClipRect();
    if (IsItemHovered()) {
        float value;
        if (media.Copy(base + at, std::span{&value, 1}, true, false))
            SetTooltip("Frame %llu   •   %.5f\nScroll to zoom, middle drag to pan", (unsigned long long)at, value);
        else SetTooltip("Frame %llu", (unsigned long long)at);
    }
    if (SmallButton("All")) set_view(0, total);
    SameLine();
    if (SmallButton("Fit region") && selected.Size()) set_view(selected.First, selected.Size());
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
    const auto rate = view.Media->Rate;
    auto first = range.First;
    auto last = range.End.value_or(view.Range.Size());
    if (last) --last;
    if (InputScalar("Start frame", ImGuiDataType_U64, &first) && (!range.End || first < *range.End)) range.First = first;
    if (InputScalar("End frame", ImGuiDataType_U64, &last) && last >= range.First && last < UINT64_MAX) range.End = last + 1;
    double duration = double(view.Range.Slice(range).Size()) / rate;
    if (InputDouble("Duration (s)", &duration, 0, 0, "%.6f") && duration >= 0 && duration < double(UINT64_MAX - range.First) / rate)
        range.End = duration == 0 ? std::nullopt : std::optional{range.First + std::max<uint64_t>(1, uint64_t(duration * rate + .5))};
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

    if (view) {
        Text("%u Hz   •   %u ch   •   %.3f s", view.Media->Rate, view.Media->Channels, view.Duration());
        WaveEditor(view, range, marker);
        SameLine();
        if (SmallButton("Reset trim")) range = {};
        EditRange(range, view);
        view.Range = view.Range.Slice(range);
        if (!view) TextDisabled("Empty selection");
    } else TextDisabled("%s", audio.Waiting ? "Loading recording…" : "Missing or empty recording");

    BeginDisabled(!view);
    const bool play = Button("Play");
    EndDisabled();
    SameLine();
    const bool stop = Button("Stop");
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

bool DrawModalModelActions(
    state::Registry &r, state::Entity e, state::Entity mesh_entity,
    const ModalSolveSettings &settings, const AcousticMaterial &material
) {
    const bool present = r.all_of<ModalModes>(e);
    const bool solving = IsSolving(r, e);
    bool has_action = false;
    if (r.all_of<SoundVerticesModel>(e)) {
        if (Button(present ? "Delete sound object ●" : "Delete sound object")) {
            action::Emit(action::audio::DeleteSoundObject{e});
            return true;
        }
        has_action = true;
    }
    if (!present) {
        if (has_action) SameLine();
        if (solving) BeginDisabled();
        if (Button("Create modal model ○")) {
            action::Emit(action::audio::EnsureModalSettings{e});
            LaunchModalSolve(r, e, settings, material);
        }
        if (solving) EndDisabled();
    }
    if (present && !solving && r.all_of<ModalSolveSettings, AcousticMaterial>(e) &&
        ModalModelStale(r, e, BuildSolveInputs(r, e, mesh_entity, settings), material)) {
        if (has_action) SameLine();
        if (Button("Update modal model")) LaunchModalSolve(r, e, settings, material);
    }
    return false;
}

void DrawModalModelSettings(
    state::Registry &r, state::Entity e, state::Entity mesh_entity,
    const ModalSolveSettings &settings, const AcousticMaterial &material
) {
    const ContactSurface default_surface = WithPreset({}, surfaces::acoustic::Default);
    const auto &surface = r.all_of<ContactSurface>(e) ? r.get<const ContactSurface>(e) : default_surface;
    ui::PatchEdit fs{settings, e};

    SeparatorText("Material properties");
    ui::ChoiceCombo("Presets", material.Name, materials::acoustic::All | transform(&AcousticMaterial::Name), std::identity{}, [&](const std::string &name) {
        action::Emit(action::audio::SetMaterialPreset{name, false, e});
    });
    ui::DrawFields<AcousticMaterialProperties>(ui::PatchEdit{material, e}.Sub<&AcousticMaterial::Properties>());

    DrawContactSurfaceControls(r, e, surface, material);

    SeparatorText("Modes");
    ui::DrawFields<ModalSolverConfig>(fs.Sub<&ModalSolveSettings::Solve, &SurfaceSolveConfig::Modal>());

    SeparatorText("Discretization");
    fs.Draw<&ModalSolveSettings::Discretization>();
    auto solve = fs.Sub<&ModalSolveSettings::Solve>();
    if (settings.Discretization == fastfem::Discretization::Tet10) {
        SeparatorText(field::ChainLabel<&SurfaceSolveConfig::Tetrahedralization>.c_str());
        auto tet = solve.Sub<&SurfaceSolveConfig::Tetrahedralization>();
        ui::DrawFields<TetConfig, &TetConfig::Holes>(tet);
        solve.Draw<&SurfaceSolveConfig::SurfaceSimplificationRatio>();
        if (settings.Solve.Tetrahedralization.Refinement == fastfem::TetRefinement::QualityAndResolution) solve.Draw<&SurfaceSolveConfig::Resolution>();
        tet.Run<&TetConfig::Holes>([](std::vector<dvec3> &holes) {
            constexpr auto &spec = field::SpecOf<&TetConfig::Holes>;
            bool changed = false;
            std::optional<size_t> removed;
            for (size_t i = 0; i < holes.size(); ++i) {
                PushID(int(i));
                changed |= InputScalarN(spec.Label, ImGuiDataType_Double, &holes[i].x, 3);
                ui::Describe(spec.Label, spec.Help);
                SameLine();
                if (ui::RemoveButton("Remove hole seed", "Remove this point from the list of holes for tetrahedralization.")) removed = i;
                PopID();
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

    SeparatorText("Excitation vertices");
    const uint32_t num_vertices = GetMesh(r, mesh_entity).VertexCount();
    const bool has_excitable = r.all_of<SoundVertices>(e);
    const bool reuse = has_excitable && settings.CopySoundVertices;
    if (has_excitable) fs.Draw<&ModalSolveSettings::CopySoundVertices>();
    if (reuse) BeginDisabled();
    fs.Draw<&ModalSolveSettings::NumVertices>([&](const char *label, uint32_t &count) {
        const uint32_t min_vertices = 1, max_vertices = num_vertices;
        count = reuse ? r.get<const SoundVertices>(e).Vertices.Count : std::clamp(count, min_vertices, max_vertices);
        return SliderScalar(label, ImGuiDataType_U32, &count, &min_vertices, &max_vertices);
    });
    if (reuse) EndDisabled();
}

std::vector<uint32_t> SelectedSoundVertices(const state::Registry &r, state::Entity mesh) {
    const auto mode = r.get<const Interaction>(state::Document).Mode;
    if (mode == InteractionMode::Excite) {
        if (const auto *active = r.try_get<const MeshActiveElement>(mesh)) return {active->Handle};
    }
    std::vector<uint32_t> vertices;
    if (mode == InteractionMode::Edit && r.all_of<MeshElementSelection>(mesh)) {
        const auto selected = r.Resources.get<const MeshStore>().GetSelectedElements(GetMesh(r, mesh).GetStoreId(), Element::Vertex);
        vertices.reserve(selected.Count());
        selected.ForEach([&](uint32_t vertex) { vertices.push_back(vertex); });
    }
    return vertices;
}

void DrawVertexSamples(state::Registry &r, state::Entity e, const VertexSamples *samples, const std::vector<uint32_t> &selected) {
    if (selected.empty()) {
        if (samples) TextDisabled("Select vertices in Edit mode or strike one in Excite mode.");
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
        PushID(int(vertex));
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
        PopID();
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
    if (!output.File.empty() && !output.Stem && SmallButton("Unlink and keep selection")) clip = audio.Flatten(clip);
    return {};
}

void DrawClipEditor(state::Registry &r, state::Entity node) {
    auto &audio = r.Resources.get<AudioSamples>();
    const auto link = graph::InputOf(r, node, graph::ParameterSocket<&graph::Clip::File>);
    const auto &input = audio.Output(link.FromNode, link.FromSocket);
    auto view = input.File.empty() ? audio.Source(audio.Output(node, graph::InputCountOf(r, node))) : audio.Resolve(input);
    const auto &clip = r.get<const graph::Clip>(node);
    auto range = clip.Range;
    PushID(int(state::Integral(node)));
    view.Level *= clip.Level;
    EditRegion(r, {.Clip = view, .Entity = node, .Spatial = false, .Loop = clip.Loop}, range);
    ui::Gesture(range != clip.Range, [&] { return action::audio::EditClipRange{node, range}; });
    if (Button("Retrigger")) {
        ++audio.Retriggers[node];
        graph::InvalidateAudioGraph(r);
    }
    PopID();
}

void DrawEmitterEditor(state::Registry &r, state::Entity e) {
    const auto *sound = r.try_get<const AudioEmitter>(e);
    if (!CollapsingHeader("Scene sound", sound ? ImGuiTreeNodeFlags_DefaultOpen : 0)) return;
    PushID("Scene sound");
    const auto fps = r.get<const TimelineRange>(state::Document).Fps;
    const auto set = [e](AudioEmitter value) { return action::audio::SetEmitter{e, std::make_unique<AudioEmitter>(std::move(value))}; };
    const auto start = animation::CurrentSeconds(r);
    if (Button(sound ? "Replace file…" : "Attach file…")) {
        FileDialog::ShowOpen(AudioFileExtensions, [&r, e, epoch = r.Epoch, start, set](const fs::path &path) {
            if (r.Epoch != epoch || !r.valid(e)) return;
            const auto *current = r.try_get<const AudioEmitter>(e);
            auto value = current ? *current : AudioEmitter{.Start = start};
            value.Clip = {path};
            action::Emit(set(std::move(value)));
        });
    }
    auto value = sound ? *sound : AudioEmitter{.Start = start};
    ChooseClip(r, value.Clip);
    if (sound) {
        EditSample(r, value.Clip, {.Entity = e, .Spatial = value.Spatial, .Loop = value.Loops()});
        int mode = int(value.Mode);
        if (Combo("Playback", &mode, "Once\0Once to end frame\0Loop\0Loop to end frame\0Loop from stage start\0")) value.Mode = SoundMode(mode);
        const auto edit_time = [&](const char *label, double &time) {
            double frame = 1. + time * fps;
            if (InputDouble(label, &frame, 1, 10, "%.5f")) time = (frame - 1.) / fps;
        };
        if (value.Mode != SoundMode::LoopStage) edit_time("Scene start frame", value.Start);
        if (value.HasEnd()) edit_time("Scene stop frame", value.End);
        InputDouble("First pass offset (s)", &value.Offset, 0, 0, "%.6f");
        const auto gain = animation::Target<&AudioEmitter::Gain>();
        {
            const ui::KeyTint tint{ui::QueryKey(r, e, gain)};
            InputDouble("Gain", &value.Gain);
        }
        ui::KeyDecorator(r, e, gain);
        Checkbox("Spatial", &value.Spatial);
    }
    if (sound && Button("Detach sound")) action::Emit(action::audio::DetachEmitter{e});
    else ui::Gesture(sound ? value != *sound : value.Clip.Node != state::Null, [&] { return set(std::move(value)); });
    PopID();
}

void DrawObjectAudioControls(state::Registry &r, state::Entity e, state::Entity mesh_entity) {
    if (e == state::Null || mesh_entity == state::Null) return;

    const ModalSolveSettings default_settings;
    const auto &settings = r.all_of<ModalSolveSettings>(e) ? r.get<const ModalSolveSettings>(e) : default_settings;
    const auto &material = r.all_of<AcousticMaterial>(e) ? r.get<const AcousticMaterial>(e) : materials::acoustic::All.front();
    if (DrawModalModelActions(r, e, mesh_entity, settings, material)) return;

    const bool has_model = r.all_of<SoundVerticesModel>(e);
    if (!has_model) DrawModalModelSettings(r, e, mesh_entity, settings, material);

    const auto *samples = r.try_get<const VertexSamples>(e);
    const auto *modal_modes = r.try_get<const ModalModes>(e);
    const auto *excitable = r.try_get<const SoundVertices>(e);
    auto model = has_model ? r.get<SoundVerticesModel>(e) : SoundVerticesModel::Samples;
    const uint32_t active_vi = excitable ? GetActiveVertexIndex(r, e) : InvalidOffset;
    if (samples && modal_modes) {
        PushID("SelectAudioModel");
        auto edit_model = int(model);
        bool model_changed = RadioButton("Recordings", &edit_model, int(SoundVerticesModel::Samples));
        SameLine();
        model_changed |= RadioButton("Modal", &edit_model, int(SoundVerticesModel::Modal));
        PopID();
        if (model_changed) {
            model = SoundVerticesModel(edit_model);
            action::Emit(action::audio::SetModel{model, e});
        }
    }

    if (has_model && excitable) {
        const auto &store = r.Resources.get<const MeshStore>();
        const auto excitable_vertices = store.Arenas().SoundVertices.Get(excitable->Vertices);
        BeginDisabled(active_vi == InvalidOffset);
        Button("Strike");
        if (IsItemActivated()) action::Emit(action::audio::StartExcite{excitable_vertices[active_vi], e, StrikeSeconds(r)});
        else if (IsItemDeactivated()) action::Emit(action::audio::StopExcite{e});
        EndDisabled();
        ui::Describe("Strike", "Simulate an impact at the chosen vertex. Auto keying records the strike on the timeline.");
        SameLine();
        const bool edit = r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit;
        const auto indices = std::views::iota(0u, uint32_t(excitable_vertices.size()));
        const auto selected_indices = [&] {
            const auto selected = store.GetSelectedElements(GetMesh(r, mesh_entity).GetStoreId(), Element::Vertex);
            return indices | std::views::filter([&](uint32_t i) { return selected.Contains(excitable_vertices[i]); }) | to<std::vector>();
        };
        const auto name = [&](uint32_t i) { return i == InvalidOffset ? "Select vertex" : std::to_string(excitable_vertices[i]); };
        const auto pick = [&](uint32_t i) { action::Emit(action::audio::SetExciteVertex{i, excitable_vertices[i], e}); };
        BeginDisabled(edit && (r.get<const EditMode>(state::Document).Value != Element::Vertex || !r.all_of<MeshElementSelection>(mesh_entity)));
        if (edit) ui::ChoiceCombo("Vertex", active_vi, selected_indices, name, pick);
        else ui::ChoiceCombo("Vertex", active_vi, indices, name, pick);
        EndDisabled();
        ui::Describe("Vertex", "Choose where to strike. In Edit mode only selected sound vertices are available.");

        if (model == SoundVerticesModel::Modal) {
            TextUnformatted("Impact angle");
            ui::Edit{r, state::Document}.Run<&Striker::Tilt>(ImpulseJoystick);
            ui::Describe("Impact angle", "Strike direction relative to the surface, from perpendicular at the center to tangent at the edge. Right-click to recenter.");
        }
    }

    if (model == SoundVerticesModel::Samples) DrawVertexSamples(r, e, samples, SelectedSoundVertices(r, mesh_entity));
    if (const auto &a = r.get<const Animations>(state::Document); !r.view<const AudioStrike>().empty() && CollapsingHeader("Recorded strikes")) {
        const auto fps = r.get<const TimelineRange>(state::Document).Fps;
        for (auto [id, hit] : r.view<const AudioStrike>().each()) {
            if (hit.Owner != e || hit.Animation != a.Active) continue;
            PushID(int(state::Integral(id)));
            double frame = 1. + hit.Seconds * fps;
            Text("Vertex %u", hit.Vertex);
            if (InputDouble("Scene frame", &frame, 1., 10., "%.5f")) action::Emit(action::audio::EditStrike{id, (frame - 1.) / fps});
            if (SmallButton("Delete strike")) action::Emit(action::audio::EditStrike{id, {}});
            PopID();
        }
    }

    if (!has_model) return;

    DrawModalModelSettings(r, e, mesh_entity, settings, material);

    if (model != SoundVerticesModel::Modal || !excitable || !modal_modes) return;

    if (CollapsingHeader("Modal data charts")) {
        PlotModeData(modal_modes->Freqs, "Mode frequencies", "Frequency (Hz)");
        PlotModeData(modal_modes->T60s, "Mode T60s", "T60 decay time (s)");
        if (active_vi < modal_modes->Shapes.size()) {
            const auto direction = ExciteDirection(r, e, modal_modes->Vertices[active_vi]);
            const auto gains = modal_modes->Shapes[active_vi] | transform([&](const vec3 &s) { return std::abs(Dot(s, direction)); }) | to<std::vector>();
            PlotModeData(gains, "Mode gains", "Gain");
        }
    }

    if (CollapsingHeader("Synthesis")) {
        ui::Edit fe{r, e};
        ui::DrawFields<ModalGain>(fe);
        ui::DrawFields<ModalTuning>(fe);
    }
}

void DrawGlobalSynthControls(state::Registry &r) {
    ui::Edit f{r, state::Document};
    if (!r.view<const ModalModes>().empty() && CollapsingHeader("Modal synthesis", ImGuiTreeNodeFlags_DefaultOpen)) {
        ui::DrawFields<ModalSoundControls, &ModalSoundControls::SampleGain>(f);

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
    if (!r.view<const VertexSamples>().empty() && CollapsingHeader("Samples", ImGuiTreeNodeFlags_DefaultOpen)) {
        f.Draw<&ModalSoundControls::SampleGain>();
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
            PushID(job.get());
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
            PopID();
        }
    }
    End();
    PopStyleVar(4);
}
