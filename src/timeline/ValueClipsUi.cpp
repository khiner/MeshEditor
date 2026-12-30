#include "timeline/TimelineUi.h"

#include "FileDialog.h"
#include "Panel.h"
#include "action/Animation.h"
#include "graph/MaterialImport.h"
#include "project/Assets.h"
#include "scene/Entity.h"
#include "ui/ChoiceCombo.h"
#include "ui/Context.h"
#include "ui/FieldEdit.h"
#include "ui/InterfaceUi.h"
#include "usd/Kept.h"

#include <charconv>
#include <format>
#include <imgui_stdlib.h>
#include <numeric>

namespace ui {
namespace {
using namespace ImGui;
using namespace usd;
using View = PanelsState::ClipView;
constexpr auto TimingHelp = "Choose Timing > Add timing point to change which source frame plays at the playhead.";

double Mapped(const ClipPoints &v, double t) {
    if (v.empty()) return t;
    const auto i = ClipIndex(v, t);
    if (i + 1 == v.size() || t <= v[i][0]) return v[i][1];
    return std::lerp(v[i][1], v[i + 1][1], (t - v[i][0]) / (v[i + 1][0] - v[i][0]));
}
std::string Filename(const std::string &path) { return std::filesystem::path(path).filename().string(); }

// A jump has two values at the same frame. Edits at the playhead address the right one.
size_t Put(ClipPoints &points, double time, double value) {
    auto it = std::ranges::upper_bound(points, time, {}, PointTime);
    if (it == points.begin() || PointTime(it[-1]) != time) return points.insert(it, {time, value}) - points.begin();
    it[-1][1] = value;
    return it - points.begin() - 1;
}

// Copy the schedule only on an edit. A drag commits once on release.
struct Editor {
    state::Entity Owner;
    const ValueClips &Binding;
    size_t Index{};
    std::optional<action::animation::EditValueClips> Pending;
    ClipSets &All() {
        if (!Pending) Pending.emplace(Owner, Binding.Sets);
        return Pending->Sets;
    }
    ClipSet &Set() { return All()[Index]; }
    void Submit(bool interactive, std::optional<int> end = {}) {
        if (!interactive || !Pending) return;
        if (end) action::Emit(action::Phase::Record, std::move(*Pending), action::timeline::SetEndFrame{*end});
        else action::Emit(std::move(*Pending));
    }
    void Point(const View &view, ClipPoint value) {
        auto &points = Set().Points(view.Timing);
        auto i = view.Index;
        // Equal times keep their order at a jump.
        while (i && points[i - 1][0] > value[0]) {
            points[i] = points[i - 1];
            --i;
        }
        while (i + 1 < points.size() && points[i + 1][0] < value[0]) {
            points[i] = points[i + 1];
            ++i;
        }
        points[i] = value;
        if (i != view.Index) action::Post(action::timeline::SelectPoint{i, view.Timing});
    }
};

void Discover(ui::Context::ClipSource &draft) {
    draft.Pattern.clear();
    draft.Frames.clear();
    draft.Sequence = false;
    const auto pattern = graph::SequencePattern(draft.File, false);
    if (!pattern) return;
    const auto name = pattern->filename().string();
    const auto offset = name.find('{');
    if (offset == std::string::npos) return;
    std::error_code error;
    auto &numbers = draft.Frames;
    for (const auto &entry : std::filesystem::directory_iterator(pattern->parent_path(), error)) {
        auto file = entry.path().filename().string();
        if (file.size() <= offset) continue;
        int n;
        if (std::from_chars(file.data() + offset, file.data() + file.size(), n).ec == std::errc{} && n >= 0 && FrameFile(name, n) == file) numbers.push_back(n);
    }
    if (numbers.size() < 2) return;
    std::ranges::sort(numbers);
    draft.First = numbers.front();
    draft.Last = numbers.back();
    draft.Stride = 0;
    for (int n : numbers) draft.Stride = std::gcd(draft.Stride, n - draft.First);
    draft.Pattern = pattern->string();
    draft.Sequence = true;
}

void AddSet(Editor &editor, double fps) {
    auto &d = ui::Context::Current().ClipDraft;
    if (Button("Add clip set")) {
        d = {.Name = editor.Binding.Sets.empty() ? "default" : std::format("set{}", editor.Binding.Sets.size() + 1)};
        OpenPopup("Add clips");
    }
    Describe("Add clip set", "Drive animation on this object and its children from USD files. The files stay external.");
    if (!BeginPopup("Add clips")) return;
    InputText("Set name", &d.Name);
    InputTextWithHint("Source prim", "Default or first root", &d.Prim);
    InputText("File", &d.File);
    if (IsItemDeactivatedAfterEdit()) Discover(d);
    SameLine();
    if (Button("Browse")) FileDialog::ShowOpen("usd;usda;usdc;usdz", [&d](const auto &file) {
        d.File = file.string();
        Discover(d);
    });
    const auto included = [&](int n) { return d.Stride > 0 && n >= d.First && n <= d.Last && (int64_t(n) - d.First) % d.Stride == 0; };
    if (!d.Pattern.empty()) {
        Checkbox("Numbered sequence", &d.Sequence);
        if (d.Sequence) {
            TextUnformatted(Filename(d.Pattern).c_str());
            InputInt("First", &d.First);
            InputInt("Last", &d.Last);
            InputInt("Stride", &d.Stride);
            Describe("Stride", "Use every Nth source frame. Missing files leave gaps in the switch schedule.");
            if (d.Last >= d.First && d.Stride > 0) {
                const auto count = std::ranges::count_if(d.Frames, included);
                ImGui::Text("%td files, %lld missing", count, (int64_t(d.Last) - d.First) / d.Stride + 1 - count);
            }
        }
    }
    BeginDisabled(d.File.empty() || d.Name.empty() || (d.Sequence && (d.Stride < 1 || d.Last < d.First)));
    if (Button("Add")) {
        auto &set = editor.All().emplace_back();
        set.Name = d.Name;
        set.Prim = d.Prim;
        if (d.Sequence) {
            for (int i : d.Frames) {
                if (!included(i)) continue;
                const double t = editor.Binding.Time(1. + i - d.First, fps);
                set.Times.push_back({t, double(i)});
                set.Active.push_back({t, double(set.Files.size())});
                set.Files.push_back(FrameFile(d.Pattern, i));
            }
        } else set.Files.push_back(d.File);
        CloseCurrentPopup();
    }
    EndDisabled();
    EndPopup();
}

void SetProperties(state::Registry &r, const PanelsState &panels, Editor &editor, double fps, bool interactive) {
    const auto owner = editor.Owner;
    const auto &b = editor.Binding;
    const auto &view = panels.Clips;
    auto &storage = *GetStateStorage();
    const auto id = GetID("Set");
    const auto index = std::min(view.Owner == owner ? view.Set : size_t(storage.GetInt(id)), b.Sets.size() - 1);
    editor.Index = index;
    const auto &s = b.Sets[index];
    const auto select = [&](size_t i) {
        storage.SetInt(id, int(i));
        if (view.Owner == owner) action::Post(action::timeline::ShowEditor{owner, i});
    };
    if (PropertyRow row{"Set", PropertyRow::WithButton, "Clip set edit clip set"}) {
        ChoiceCombo(row.Label, index, std::views::iota(size_t{}, b.Sets.size()), [&](size_t i) -> const auto & { return b.Sets[i].Name; }, select);
        Describe("Clip set", "Sets higher in the list take precedence when more than one supplies the same property.");
        SameLine();
        if (BeginEditPopup(r, "Edit clip set", "Change the name, source prim, strength or handling of missing samples.")) {
            auto name = s.Name, prim = s.Prim;
            if (InputText("Name", &name, ImGuiInputTextFlags_EnterReturnsTrue)) editor.Set().Name = std::move(name);
            if (InputText("Source prim", &prim, ImGuiInputTextFlags_EnterReturnsTrue)) {
                editor.Set().Prim = std::move(prim);
                editor.Set().Manifest.clear();
            }
            Describe("Source prim", "Absolute path in each source file that corresponds to this object. Its children map by relative path.");
            bool interpolate = s.InterpolateMissing;
            if (Checkbox("Interpolate missing values", &interpolate)) editor.Set().InterpolateMissing = interpolate;
            Describe("Interpolate missing values", "Interpolate between neighboring clips when an active file has no samples for a property.");
            if (b.Sets.size() > 1 && MenuItem("Make strongest", nullptr, false, index != 0)) {
                auto &sets = editor.All();
                std::rotate(sets.begin(), sets.begin() + index, sets.begin() + index + 1);
                select(0);
            }
            if (MenuItem(b.Sets.size() == 1 ? "Detach and freeze geometry" : "Remove set")) editor.All().erase(editor.All().begin() + index);
            Describe("Remove clip set", "Detaching the last set leaves the current geometry static and keeps property animation as local keys.");
            EndPopup();
        }
    }
    const auto t = b.Time(r.get<const TimelinePlayback>(state::Document).CurrentFrame, fps);
    const auto active = size_t(s.Active[ClipIndex(s.Active, t)][1]);
    const auto label = [&](size_t i) {
        const auto &file = s.Files[i];
        const bool missing = !file.contains('[') && !std::filesystem::exists(project::ResolveAsset(r, file));
        return (missing ? "Missing   " : "") + Filename(file);
    };
    if (PropertyMatches("Edit in Timeline reload source time mapping")) {
        ImGui::TextWrapped("%s   ·   Source %.9g", label(active).c_str(), Mapped(s.Times, t));
        if (Button("Edit in Timeline")) action::Post(action::timeline::ShowEditor{owner, index});
        Describe("Edit in Timeline", "Edit file switches above the source time curve. Scrub with the ruler.");
        SameLine();
        if (Button("Reload")) editor.Pending.emplace(owner, b.Sets, true);
        Describe("Reload", "Read the clip files again and refresh geometry and property animation.");
    }
    std::string summary = std::format("Sources ({})", s.Files.size());
    if (s.Files.size() > 2) {
        const auto pattern = graph::SequencePattern(s.Files.front(), false, s.Files);
        if (pattern && pattern == graph::SequencePattern(s.Files.back(), false, s.Files))
            summary = std::format("{}   {} files", pattern->filename().string(), s.Files.size());
    }
    summary += "###files";
    if (PropertyGroup group{summary.c_str(), "Files sources relink source remove source add source"}) {
        if (s.Files.size() > 2 && s.Active.size() == s.Files.size()) {
            const auto first = b.Frame(s.Active.front()[0], fps), last = b.Frame(s.Active.back()[0], fps);
            ImGui::Text("Frames %g to %g    First step %g", first, last, b.Frame(s.Active[1][0], fps) - first);
        }
        const auto choose = [&](size_t i) {
            FileDialog::ShowOpen("usd;usda;usdc;usdz", [copy = b.Sets, owner, index, i, t, interactive](const auto &file) mutable {
                auto &set = copy[index];
                if (i < set.Files.size()) set.Files[i] = file.string();
                else {
                    set.Files.push_back(file.string());
                    Put(set.Active, t, double(i));
                }
                set.Manifest.clear();
                if (interactive) action::Emit(action::animation::EditValueClips{owner, std::move(copy)});
            });
        };
        ClippedRows(s.Files, [&](const auto &file, int i) {
            const auto name = (active == size_t(i) ? "•  " : "") + label(i);
            const float h = GetFrameHeight();
            if (SelectableRow(name.c_str(), active == size_t(i), std::max(h, GetContentRegionAvail().x - 2 * h - 2 * GetStyle().ItemSpacing.x)))
                Put(editor.Set().Active, t, i);
            Describe("Source", "Select to switch to this file at the playhead. The timing curve stays unchanged.");
            SameLine();
            if (BeginEditPopup(r, "Relink source", "Inspect or replace the external USD file.")) {
                TextUnformatted(file.c_str());
                if (Button("Relink")) choose(i);
                EndPopup();
            }
            SameLine();
            BeginDisabled(s.Files.size() == 1);
            if (RemoveButton("Remove source", "Remove the file and its switches. The source file is untouched.")) {
                auto &set = editor.Set();
                set.Files.erase(set.Files.begin() + i);
                std::erase_if(set.Active, [&](auto p) { return p[1] == i; });
                for (auto &p : set.Active)
                    if (p[1] > i) --p[1];
                if (set.Active.empty()) set.Active.push_back({t, 0});
                set.Manifest.clear();
            }
            EndDisabled();
        });
        if (Button("Add source")) choose(s.Files.size());
        Describe("Add source", "Switch to another USD file at the current frame, retaining the source time mapping.");
    }
}

void Trim(ClipSet &s, double a, double b) {
    const auto start = Mapped(s.Times, a), end = Mapped(s.Times, b);
    const auto file = s.Active[ClipIndex(s.Active, a)][1];
    auto outside = [&](auto point) { return PointTime(point) < a || PointTime(point) > b; };
    std::erase_if(s.Times, outside);
    std::erase_if(s.Active, outside);
    Put(s.Active, a, file);
    if (s.Times.size() > 1 && PointTime(s.Times[1]) == a) s.Times.erase(s.Times.begin());
    Put(s.Times, a, start);
    Put(s.Times, b, end);
}
} // namespace

void ValueClipProperties(state::Registry &r, state::Entity owner, bool interactive) {
    if (PropertySection("Value Clips")) {
        ui::ScopedID ownerID{int(owner)};
        const auto &panels = r.Resources.get<const PanelsState>();
        const auto fps = r.get<const TimelineRange>(state::Document).Fps;
        const auto *b = r.try_get<const ValueClips>(owner);
        const ValueClips empty{.Rate = fps};
        Editor editor{owner, b ? *b : empty};
        if (b) SetProperties(r, panels, editor, fps, interactive);
        if (PropertyMatches("Add clip set")) AddSet(editor, fps);
        editor.Submit(interactive);
    }
}

const ValueClips *ClipToolbar(state::Registry &r, const TimelineRange &range, double frame, bool interactive) {
    auto *panels = r.Resources.find<PanelsState>();
    if (!panels || !r.valid(panels->Clips.Owner)) return nullptr;
    auto &view = panels->Clips;
    const auto *b = r.try_get<const ValueClips>(view.Owner);
    if (!b || b->Sets.empty()) return nullptr;
    view.Set = std::min(view.Set, b->Sets.size() - 1);
    const auto &set = b->Sets[view.Set];
    Editor editor{view.Owner, *b, view.Set};
    std::optional<int> extend;
    if (set.Times.empty()) view.Timing = false;
    const auto &points = set.Points(view.Timing);
    view.Index = std::min(view.Index, points.size() - 1);
    const auto fps = range.Fps, t = b->Time(frame, fps);
    const auto start = b->Time(range.StartFrame, fps), end = b->Time(range.EndFrame, fps);
    const double first = set.Times.empty() ? std::min(set.First(), start) : set.First();
    const double last = set.Times.empty() ? std::max(set.Last(), end) : set.Last();
    if (view.Fit && interactive && action::Begin(action::Phase::Record)) {
        action::AddToGesture(action::timeline::FrameClips{view.Owner, uint32_t(view.Set), GetWindowWidth() - 60});
        view.Fit = false;
    }
    if (Button("X##close_clips")) {
        action::Post(action::timeline::ShowEditor{});
        return nullptr;
    }
    Describe("Close value clips", "Return to the keyframe summary.");
    SameLine();
    if (Button(std::format("{} / {}##clip", GetName(r, view.Owner), set.Name).c_str())) action::Post(action::timeline::FitEditor{});
    Describe("Frame clips", "Fit the timeline view around the clip and playback range.");
    SameLine();
    auto &gesture = ui::Context::Current().Clips;
    if (gesture.Owner != view.Owner || gesture.Epoch != r.Epoch || gesture.Set != view.Set) gesture = {view.Owner, r.Epoch, view.Set};
    auto v = gesture.Point.value_or(points[view.Index]);
    auto number = [&](const char *label, double &value) {
        SetNextItemWidth(GetFontSize() * 5);
        return InputDouble(label, &value, 0, 0, "%.9g", ImGuiInputTextFlags_EnterReturnsTrue);
    };
    double at = b->Frame(v[0], fps);
    if (number(view.Timing ? "Frame" : "Switch", at)) editor.Point(view, {b->Time(at, fps), v[1]});
    Describe("Timeline frame", "Enter a frame number, including fractional frames, and press Enter.");
    SameLine();
    if (view.Timing) {
        if (number("Source", v[1])) editor.Point(view, v);
        Describe("Source time", "The source file time code at this frame. Equal times hold, decreasing times reverse and two values at one frame make a jump.");
    } else {
        const auto f = size_t(v[1]);
        SetNextItemWidth(GetFontSize() * 12);
        ChoiceCombo("##source", f, std::views::iota(size_t{}, set.Files.size()), [&](size_t i) { return Filename(set.Files[i]); }, [&](size_t i) { editor.Point(view, {v[0], double(i)}); });
        Describe("Source file", "Select the file to use from this switch until the next.");
    }
    SameLine();
    BeginDisabled(!view.Timing && points.size() == 1);
    if (RemoveButton("Remove point", "Remove only the selected timing point or file switch.")) {
        auto &v = editor.Set().Points(view.Timing);
        v.erase(v.begin() + view.Index);
    }
    EndDisabled();
    const auto split = [&](bool timing, bool jump = false) {
        if (!interactive) return;
        auto &v = editor.Set().Points(timing);
        if (timing && v.empty() && start < end) v = {{start, start}, {end, end}};
        auto index = Put(v, t, timing ? Mapped(v, t) : v[ClipIndex(v, t)][1]);
        if (jump) v.insert(v.begin() + ++index, {t, v.front()[1]});
        action::Post(action::timeline::SelectPoint{index, timing});
    };
    SameLine();
    if (Button("Split")) split(view.Timing);
    Describe("Split", "Insert a switch or timing point at the playhead on the selected row.");
    SameLine();
    if (Button("Timing")) OpenPopup("Timing edits");
    Describe("Timing", set.Times.empty() ? TimingHelp : "Change playback speed, hold a frame, or reverse a segment.");
    if (BeginPopup("Timing edits")) {
        const auto &times = set.Times;
        const auto i = view.Timing ? view.Index : ClipIndex(times, t);
        if (MenuItem("Add timing point")) split(true);
        if (MenuItem("Jump at playhead", nullptr, false, t > first && std::ranges::equal_range(set.Times, t, {}, PointTime).size() < 2)) split(true, true);
        Describe("Jump", "Restart at the first source time. Edit the right-hand point to skip to a different time.");
        Separator();
        if (times.size() >= 2) {
            const auto k = i && (i + 1 == times.size() || PointTime(times[i]) == PointTime(times[i + 1])) ? i - 1 : i;
            const auto a = times[k], z = times[k + 1];
            const double duration = b->Frame(PointTime(z), fps) - b->Frame(PointTime(a), fps);
            const auto segment = [&](double left, double right) {
                auto &v = editor.Set().Times;
                v[k][1] = left;
                v[k + 1][1] = right;
                // Keep adjacent segments intact by using USD's left and right values at a jump.
                if (k + 2 < v.size() && PointTime(v[k + 2]) > PointTime(z) && right != z[1]) v.insert(v.begin() + k + 2, z);
                if (k && PointTime(v[k - 1]) < PointTime(a) && left != a[1]) v.insert(v.begin() + k, a);
                CloseCurrentPopup();
            };
            if (duration > 0) {
                ImGui::TextDisabled("Segment   %g to %g", b->Frame(PointTime(a), fps), b->Frame(PointTime(z), fps));
                double speed = (z[1] - a[1]) / duration;
                if (number("Speed", speed)) segment(a[1], a[1] + speed * duration);
                Describe("Speed", "Source time codes per timeline frame. Enter a negative value for reverse or zero for a hold.");
                if (MenuItem("Hold segment")) segment(a[1], a[1]);
                if (MenuItem("Reverse segment")) segment(z[1], a[1]);
            }
        }
        Separator();
        if (MenuItem("Trim to range", nullptr, false, end > start)) Trim(editor.Set(), start, end);
        Describe("Trim to range", "Keep the part between Start and End. The first and last poses hold outside this range.");
        if (MenuItem("Repeat", nullptr, false, last > first) && interactive) {
            auto &s = editor.Set();
            Trim(s, first, last);
            // The last frame belongs to the first pass, even if a file switch lands on it.
            const double next = last + b->Rate / fps;
            for (bool timing : {false, true}) {
                auto &points = s.Points(timing);
                const auto count = points.size();
                points.reserve(2 * count + 1);
                if (timing && points.back()[1] != points.front()[1]) points.push_back({next, points.back()[1]});
                for (size_t i = 0; i < count; ++i) points.push_back({next + (points[i][0] - first), points[i][1]});
            }
            const double extended = std::ceil(b->Frame(s.Times.back()[0], fps) - 1e-8);
            if (last == end && extended <= INT_MAX) extend = int(extended);
            action::Post(action::timeline::FitEditor{});
        }
        Describe("Repeat", "Start another pass one frame later. Extend playback if the clip ends at the end of the range.");
        if (MenuItem("Fit to range", nullptr, false, last > first && end > start)) {
            auto &s = editor.Set();
            Trim(s, first, last);
            for (auto *v : {&s.Active, &s.Times})
                for (auto &p : *v) p[0] = std::lerp(start, end, (p[0] - first) / (last - first));
            action::Post(action::timeline::FitEditor{});
        }
        Describe("Fit to range", "Stretch file switches and timing together to fill the playback range.");
        EndPopup();
    }
    if (GetItemRectMax().x + GetFontSize() * 10 < GetWindowPos().x + GetWindowWidth()) {
        SameLine();
        TextDisabled("Source %.7g", Mapped(set.Times, t));
        Describe("Source time", "The time code read from the source file at the playhead.");
    }
    editor.Submit(interactive, extend);
    return b;
}

void ClipRows(state::Registry &r, const ValueClips &b, double fps, const TimelineView &timeline, ImVec2 min, ImVec2 max, bool interactive) {
    auto &gesture = ui::Context::Current().Clips;
    auto &drag = gesture.Point;
    auto v = r.Resources.get<const PanelsState>().Clips;
    if (max.y <= min.y) return;
    const auto &set = b.Sets[v.Set];
    const auto mouse = GetIO().MousePos;
    auto *draw = GetWindowDrawList();
    const float h = std::min(GetFrameHeight() * 1.25f, (max.y - min.y) * .45f);
    const float bottom = max.y - 7, top = min.y + h + 7, height = std::max(1.f, bottom - top);
    const float center = std::midpoint(min.x, max.x);
    const auto x = [&](double t) { return timeline.X(b.Frame(t, fps), center); };
    const auto time = [&](float px) { return b.Time(timeline.Frame(px, center), fps); };
    if (!drag && !set.Times.empty()) {
        const auto [low, high] = std::ranges::minmax(set.Times | std::views::elements<1>);
        gesture.Low = low == high ? low - 1 : low;
        gesture.High = low == high ? high + 1 : high;
    }
    const auto y = [&](double value) { return bottom - height * float((value - gesture.Low) / (gesture.High - gesture.Low)); };
    const bool hovered = IsItemHovered() && mouse.y >= min.y;
    const bool timing = mouse.y > min.y + h;
    const auto &p = set.Points(timing);
    if (hovered && p.empty()) Describe("Timing", TimingHelp);
    else if (hovered) {
        const auto t = time(mouse.x);
        auto index = ClipIndex(p, t);
        float distance = 9;
        for (size_t i = ClipIndex(p, time(mouse.x - 10)); i < p.size() && x(p[i][0]) <= mouse.x + 10; ++i) {
            const float d = std::hypot(x(p[i][0]) - mouse.x, timing ? y(p[i][1]) - mouse.y : 0);
            if (d < distance) {
                index = i;
                distance = d;
            }
        }
        if (distance < 9) SetMouseCursor(timing ? ImGuiMouseCursor_ResizeAll : ImGuiMouseCursor_ResizeEW);
        Describe(timing ? "Source time" : "File switch", timing ? "Select a segment or drag its diamond. Shift allows fractional frames. Escape cancels the drag." : "Drag a divider to move the switch. Select a strip to change its file.");
        if (interactive && IsMouseClicked(0)) {
            action::Post(action::timeline::SelectPoint{index, timing});
            v.Timing = timing;
            v.Index = index;
            if (distance < 9) drag = p[index];
        }
    }
    if (drag) {
        const auto &dest = set.Points(v.Timing);
        if (IsKeyPressed(ImGuiKey_Escape) || v.Index >= dest.size() || !interactive) drag.reset();
        else {
            const auto delta = GetMouseDragDelta(0);
            const auto &start = dest[v.Index];
            if (!delta.x && !delta.y) drag = start;
            else {
                const double frame = b.Frame(start[0], fps) + delta.x / timeline.PixelsPerFrame;
                auto at = b.Time(SnapFrame(frame), fps);
                if (v.Timing) (*drag)[1] = start[1] - delta.y * (gesture.High - gesture.Low) / height;
                if (v.Index) at = std::max(at, dest[v.Index - 1][0]);
                if (v.Index + 1 < dest.size()) at = std::min(at, dest[v.Index + 1][0]);
                // A switch needs its own frame. Two timing points may coincide to create a jump.
                const size_t gap = v.Timing ? 2 : 1;
                if ((v.Index < gap || dest[v.Index - gap][0] < at) && (v.Index + gap >= dest.size() || at < dest[v.Index + gap][0])) (*drag)[0] = at;
            }
        }
    }
    draw->PushClipRect(min, max, true);
    const auto point = [&](bool row, size_t i) { return drag && row == v.Timing && i == v.Index ? *drag : set.Points(row)[i]; };
    const auto text = GetColorU32(ImGuiCol_Text);
    for (size_t i = ClipIndex(set.Active, time(min.x - 10)); i < set.Active.size(); ++i) {
        const auto a = point(false, i);
        const float left = x(a[0]);
        if (i && left > max.x + 10) break;
        const float l = i ? std::max(min.x, left) : min.x;
        const float right = i + 1 < set.Active.size() ? std::min(max.x, x(point(false, i + 1)[0])) : max.x;
        const size_t file = size_t(a[1]);
        const auto color = file % 2 ? ImGuiCol_HeaderHovered : ImGuiCol_Header;
        draw->AddRectFilled({l, min.y}, {right, min.y + h - 1}, GetColorU32(!v.Timing && i == v.Index ? ImGuiCol_HeaderActive : color), 3);
        if (right - l > 30) {
            const auto name = Filename(set.Files[file]);
            draw->PushClipRect({l + 5, min.y}, {right - 5, min.y + h}, true);
            draw->AddText({std::max(l + 6, (l + right - CalcTextSize(name.c_str()).x) * .5f), min.y + (h - GetFontSize()) * .5f}, text, name.c_str());
            draw->PopClipRect();
        }
        if (i) draw->AddRectFilled({left - 2, min.y + 2}, {left + 2, min.y + h - 3}, text, 2);
    }
    const auto color = IM_COL32(255, 198, 105, 255);
    if (bottom > top) {
        for (size_t i = ClipIndex(set.Times, time(min.x - 10)); i < set.Times.size(); ++i) {
            const auto a = point(true, i);
            const ImVec2 pos{x(a[0]), y(a[1])};
            if (pos.x > max.x + 10) break;
            const auto next = i + 1 < set.Times.size() ? point(true, i + 1) : a;
            draw->AddLine(pos, i + 1 < set.Times.size() ? ImVec2{x(next[0]), y(next[1])} : ImVec2{max.x, pos.y}, color, 2);
            if (!i) draw->AddLine({min.x, pos.y}, pos, color);
            if (v.Timing && i == v.Index) draw->AddCircle(pos, 7, text);
            draw->AddQuadFilled({pos.x, pos.y - 5}, {pos.x + 5, pos.y}, {pos.x, pos.y + 5}, {pos.x - 5, pos.y}, color);
            if (height > GetFontSize() * 2 && pos.x > min.x && pos.x < max.x && ((v.Timing && i == v.Index) || i + 1 == set.Times.size() || x(next[0]) - pos.x > GetFontSize() * 5))
                draw->AddText({pos.x + 7, pos.y > bottom - GetFontSize() ? pos.y - GetFontSize() : pos.y}, text, std::format("{:.6g}", a[1]).c_str());
        }
    }
    draw->PopClipRect();
    // The edit is applied after this frame, so draw the preview through mouse-up.
    if (drag && !IsMouseDown(0)) {
        if (*drag != set.Points(v.Timing)[v.Index]) {
            Editor editor{v.Owner, b, v.Set};
            editor.Point(v, *drag);
            editor.Submit(interactive);
        }
        drag.reset();
    }
}
} // namespace ui
