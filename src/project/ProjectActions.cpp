#include "project/ProjectActions.h"
#include "scene/SceneChanges.h"

#include "Compress.h"
#include "PathSerialize.h"
#include "StoredInput.h"
#include "action/Dispatch.h"
#include "action/Errors.h"
#include "animation/Keying.h"
#include "graph/Cook.h"
#include "graph/Graph.h"
#include "graph/ModelResults.h"
#include "mesh/MeshStore.h"
#include "numeric/Serialize.h"
#include "project/Assets.h"
#include "state/EntityReferences.h"
#include "viewport/FrameState.h"
#include "viewport/Viewport.h"

namespace {
// An empty action list indicates an open gesture.
std::optional<std::pair<std::vector<action::Action>, action::Phase>> Emitted;
// Commit each posted action separately.
std::vector<action::Action> Steps;
bool CommitRequested = false, CancelRequested = false;

void Push(action::Destination destination, action::Action a) {
    if (destination == action::Destination::Step) Steps.push_back(std::move(a));
    else if (Emitted) Emitted->first.push_back(std::move(a));
}
} // namespace

namespace action {
bool Begin(Phase phase) {
    if (Emitted && !Emitted->first.empty()) return false;
    Emitted.emplace(std::vector<Action>{}, phase);
    return true;
}
void Append(Destination d, Core a) { Push(d, std::move(a)); }
void Append(Destination d, selection::Action a) { Push(d, std::move(a)); }
void Append(Destination d, object::Action a) { Push(d, std::move(a)); }
void Append(Destination d, view::Action a) { Push(d, std::move(a)); }
void Append(Destination d, physics::Action a) { Push(d, std::move(a)); }
void Append(Destination d, audio::Action a) { Push(d, std::move(a)); }
void Append(Destination d, bone::Action a) { Push(d, std::move(a)); }
void Append(Destination d, timeline::Action a) { Push(d, std::move(a)); }
void Append(Destination d, io::Action a) { Push(d, std::move(a)); }
void Append(Destination d, animation::Action a) { Push(d, std::move(a)); }
void Append(Destination d, mesh::Action a) { Push(d, std::move(a)); }
void Append(Destination d, nodes::Action a) { Push(d, std::move(a)); }
void Append(Destination d, scene::Action a) { Push(d, std::move(a)); }
void Commit() { CommitRequested = true; }
void Cancel() { CancelRequested = true; }
} // namespace action

namespace project {
struct OpenStep {
    std::vector<action::Action> Actions;
    std::optional<EditDraft> Draft;
};

namespace {
// Continuations require the same action kind and, for updates, the same target and field.
bool Continues(const action::Action &a, const action::Action &previous) {
    return std::visit([&]<typename Domain>(const Domain &domain) {
        const auto *prior = std::get_if<Domain>(&previous);
        if (!prior || domain.index() != prior->index()) return false;
        if constexpr (std::same_as<Domain, action::Core>) {
            return std::visit([&]<typename A>(const A &leaf) {
                if constexpr (action::IsUpdate<A>) {
                    const auto &other = std::get<A>(*prior);
                    if (leaf.ComponentType != other.ComponentType || leaf.Offset != other.Offset || leaf.Target.index() != other.Target.index()) return false;
                    if (const auto *entity = std::get_if<state::Entity>(&leaf.Target)) return *entity == std::get<state::Entity>(other.Target);
                }
                return true;
            },
                              domain);
        }
        return true;
    },
                      a);
}
template<typename A> const A *LeafOf(const action::Action &a) {
    const auto *domain = std::get_if<action::DomainIndex<A>>(&a);
    return domain ? std::get_if<A>(domain) : nullptr;
}
template<typename A> bool Is(const action::Action &a) { return LeafOf<A>(a) != nullptr; }
bool ContinuesSelection(const action::Action &a) {
    if (const auto *tool = LeafOf<action::view::SetActiveTool>(a)) return tool->Value == action::view::SetActiveTool::Tool::SelectBox || tool->Value == action::view::SetActiveTool::Tool::SelectClick;
    return !action::IsRecordable(a) || Is<action::nodes::FinishSelection>(a) || Is<action::selection::ApplyEditElementClick>(a) ||
        Is<action::selection::ApplyBoxSelect>(a) || Is<action::selection::SelectAll>(a) || Is<action::selection::DeselectAll>(a) || Is<action::view::SetEditMode>(a);
}

// Used only by an assert.
[[maybe_unused]] bool NamesDerived(action::Action &a) {
    bool derived = false;
    state::ForEachEntity(a, [&](state::Entity e) { derived |= e != state::Null && state::IsDerived(e); });
    return derived;
}

// Pass a mutable reference to avoid incorrect zpp encoding of const aggregates.
std::vector<std::byte> Encode(std::vector<action::Action> &recorded_actions) {
    std::vector<std::byte> bytes;
    if (!recorded_actions.empty()) zpp::bits::out{bytes}(recorded_actions).or_throw();
    return bytes;
}
std::expected<std::vector<action::Action>, std::string> Decode(std::span<const std::byte> bytes) {
    std::vector<action::Action> recorded_actions;
    if (!bytes.empty() && zpp::bits::failure(StoredInput(bytes)(recorded_actions))) return std::unexpected{"recorded actions do not decode"};
    return recorded_actions;
}
bool Editable(std::span<const action::Action> recorded_actions) {
    return std::ranges::any_of(recorded_actions, [](const auto &recorded_action) {
        return action::VisitLeaf(recorded_action, []<typename L>(const L &) { return !std::is_empty_v<L>; });
    });
}
std::filesystem::path *SourcePath(action::Action &a) {
    return action::VisitLeaf(a, []<typename A>(A &leaf) -> std::filesystem::path * {
        if constexpr (std::same_as<A, action::io::Load> || std::same_as<A, action::io::LoadGltf> || std::same_as<A, action::io::LoadRealImpact> || std::same_as<A, action::object::ImportMesh> || std::same_as<A, action::audio::ApplyModalModel> || std::same_as<A, action::nodes::ApplyModelResult> || std::same_as<A, action::object::ApplyRig> || std::same_as<A, action::object::ApplySkin> || std::same_as<A, action::animation::ApplyMotion> || std::same_as<A, action::animation::ApplyFace> || std::same_as<A, action::object::PaintFromImage>) return &leaf.Path;
        // Editing a trim also carries the existing project-relative reference. Only new absolute
        // files need conversion. Keep stored package members visible to ReferencedAssets.
        else if constexpr (std::same_as<A, action::audio::AssignVertexSamples> || std::same_as<A, action::audio::SetEmitter>) {
            auto *path = [&] {
                if constexpr (std::same_as<A, action::audio::AssignVertexSamples>) return leaf.Clip ? &leaf.Clip->File : nullptr;
                else return leaf.Value ? &leaf.Value->Clip.File : nullptr;
            }();
            return path && (path->is_absolute() || path->native().starts_with("asset:/")) ? path : nullptr;
        } else if constexpr (std::same_as<A, action::nodes::SetTextParameter>) return std::get_if<std::filesystem::path>(&leaf.Value);
        else return nullptr;
    });
}
std::expected<std::vector<std::string>, std::string> ReferencedAssets(const store::History &history, std::span<const uint32_t> nodes) {
    namespace fs = std::filesystem;
    const Assets assets{.Directory = history.Dir};
    std::set<std::string> found;
    for (const auto node : nodes) {
        for (auto &recorded : Decode(history.ActionsOf(history.Nodes[node])).value()) {
            const auto *path = SourcePath(recorded);
            if (!path || !path->native().starts_with("asset:/")) continue;
            const auto relative = fs::path{path->native().substr(7)}.lexically_normal();
            if (relative.empty() || relative.is_absolute() || *relative.begin() == "..") return std::unexpected{"Invalid asset reference: " + path->string()};
            std::error_code ec;
            if (!fs::is_regular_file(assets.Resolve(*path), ec)) return std::unexpected{"Cannot read referenced asset: " + path->string()};
            found.insert((fs::path{Assets::DirectoryName} / relative).string());
        }
    }
    return std::vector<std::string>{found.begin(), found.end()};
}

// Evaluate the recorded frame before setting the playback frame to match action input order.
void SettleRecordedFrame(Project &session, double frame, double playback_frame) {
    auto &r = session.R;
    if (r.get<const TimelinePlayback>(state::Document).CurrentFrame != frame) {
        r.patch<TimelinePlayback>(state::Document, [&](auto &p) { p.CurrentFrame = frame; });
        r.edit<PlaybackFrame>(state::Document).Value = frame;
        session.Settle(EventPass::Settle);
    }
    r.edit<PlaybackFrame>(state::Document).Value = playback_frame;
}
void Dispatch(state::Registry &r, const action::Action &a) {
    struct Applying {
        state::Registry &R;
        ~Applying() { R.Applying = false; }
    } applying{r};
    r.Applying = true;
    std::visit([&](const auto &domain) { Apply(r, domain); }, a);
}
// Actions read selection state derived for the acting scene, so settle a change of scene before the next one.
void EnterScene(Project &session, state::Entity scene) {
    if (std::exchange(session.R.Resources.get<FrameState>().Scene, scene) != scene) session.Settle(EventPass::Settle);
}
void Tick(Project &session, const action::Action &a, EventPass pass = EventPass::Frame) {
    const auto acting = ActingScene(session.R);
    Dispatch(session.R, a);
    // Replay keeps the recorded scene unless the action changes it, because the displayed viewports are not recorded.
    if (const auto scene = ActingScene(session.R); scene != acting) session.R.Resources.get<FrameState>().Scene = scene;
    session.Settle(pass);
}
std::expected<void, std::string> RunRecorded(Project &session, store::History &source, std::span<const action::Action> actions, std::span<const uint32_t> workspaces) {
    if (actions.size() != workspaces.size()) return std::unexpected{"Action workspace count mismatch"};
    auto &frame = session.R.Resources.get<FrameState>();
    const auto saved = frame;
    auto live = session.Entities.Workspace.Pin();
    const auto errors = session.R.Resources.get<action::Errors>().Messages.size();
    bool staged = false;
    for (size_t i = 0; i < actions.size(); ++i) {
        if (auto restored = source.RestoreWorkspace(workspaces[i]); !restored) {
            action::Fail(session.R, restored.error());
            break;
        }
        ReconcileWorkspace(session.R);
        const auto inputs = session.R.get<const ActionInputs>(state::Document);
        frame.DisplayFramebufferScale = inputs.FramebufferScale;
        SettleRecordedFrame(session, inputs.CurrentFrame, inputs.PlaybackFrame);
        if (frame.Scene != inputs.Scene || !session.R.Resources.get<const SceneChanges>().Filters.empty()) {
            frame.Scene = inputs.Scene;
            session.Settle(EventPass::Settle);
        }
        frame.DeltaTime = inputs.DeltaTime;
        frame.FixedFrameStep = inputs.FixedFrameStep;
        // Finish the staged gesture before replaying an unstaged action.
        if (staged && !inputs.Staged) session.EndGesture();
        staged = inputs.Staged;
        frame.GestureOpen = staged;
        if (inputs.Pivot) session.R.emplace_or_replace<StartPivot>(state::Document, *inputs.Pivot);
        Tick(session, actions[i], inputs.Pass);
        if (session.R.Resources.get<action::Errors>().Messages.size() != errors) break;
    }
    session.EndGesture();
    if (!session.Entities.Workspace.Restore(live)) action::Fail(session.R, "Live workspace restore mismatch");
    session.Entities.Workspace.Trie.Release(live);
    ReconcileWorkspace(session.R);
    const auto scene = frame.Scene;
    frame = saved;
    frame.Scene = scene;
    EnterScene(session, ActingScene(session.R));
    const auto &messages = session.R.Resources.get<action::Errors>().Messages;
    if (messages.size() != errors) return std::unexpected{messages[errors]};
    return {};
}
// Replacing a preview or discarding playback results must keep the live playhead, including subframes.
void RestoreAtPlayhead(Project &session, const store::Snapshot &base) {
    auto &r = session.R;
    const auto playback = r.get<const TimelinePlayback>(state::Document);
    const auto playback_frame = r.get<const PlaybackFrame>(state::Document).Value;
    if (session.History.Restore(base) && playback.Playing) SettleRecordedFrame(session, playback.CurrentFrame, playback_frame);
}
// Only graph outputs changed during playback, so preserve modal solves, posted steps and interaction state.
void ReturnToRecorded(Project &session) {
    auto base = *std::exchange(session.PlaybackBase, std::nullopt);
    session.Returning = true;
    RestoreAtPlayhead(session, base);
    session.Returning = false;
    session.History.Release(base);
}
// Evaluate frame-dependent graphs during playback without recording changes to the base state.
void PinPlaybackBase(Project &session) {
    if (!session.PlaybackBase && session.R.get<const TimelinePlayback>(state::Document).Playing && !session.R.view<const graph::TimeReads>().empty()) session.PlaybackBase = session.History.Pin();
}
bool Record(Project &session, std::span<action::Action> actions, EventPass pass, bool staged = false) {
    auto recordable = actions | std::views::filter([](const auto &a) { return action::IsRecordable(a); });
    // Apply unrecorded actions against the playback base.
    if (recordable.empty()) PinPlaybackBase(session);
    else if (session.PlaybackBase) ReturnToRecorded(session);
    if (staged && !session.GestureBase && !recordable.empty()) {
        session.GestureBase = session.History.Pin();
        session.GestureStart = session.Recorded->Actions.size();
    }
    const bool same_kind = staged && session.StageFirst && std::ranges::equal(recordable, std::span{session.Recorded->Actions}.subspan(*session.StageFirst), Continues);
    const bool single = actions.size() == 1;
    // Repeating from the gesture base reproduces the recorded state.
    // Reevaluate other replacements at commit to remove dependencies on superseded actions.
    const bool preview = !single || action::IsPreview(actions.front());
    const bool reapplies = same_kind && preview && (!single || !action::PatchesPreview(actions.front()));
    const bool replaces = same_kind && !(reapplies && *session.StageFirst == session.GestureStart);
    // Only subsequent evaluations can depend on the first replaced result.
    if (replaces && !session.Replaced) ClearCookDependence(session.R);
    session.Replaced |= replaces;
    if (reapplies) RestoreAtPlayhead(session, *session.StageBase);
    else if (!same_kind && preview && staged && !recordable.empty()) {
        if (session.StageBase) session.History.Release(*session.StageBase);
        session.StageBase = session.History.Pin();
    }
    auto before = single ? std::optional<store::Snapshot>{} : session.History.Pin();
    const auto first = same_kind ? *session.StageFirst : session.Recorded->Actions.size();
    const auto errors = session.R.Resources.get<action::Errors>().Messages.size();
    bool recorded = false;
    for (auto &a : actions) {
        if (auto *path = SourcePath(a); path && !path->native().starts_with("asset:/")) {
            std::error_code ec;
            const auto absolute = std::filesystem::absolute(*path, ec);
            if (ec) action::Fail(session.R, "Cannot resolve '" + path->string() + "': " + ec.message());
            else *path = session.R.Resources.get<Assets>().Reference(absolute);
        }
        const bool keep = action::IsRecordable(a);
        EnterScene(session, ActingScene(session.R));
        auto &frame = session.R.Resources.get<FrameState>();
        if (keep) {
            const auto &playback = session.R.get<const TimelinePlayback>(state::Document);
            ActionInputs inputs{frame.Scene, frame.DeltaTime, session.R.get<const PlaybackFrame>(state::Document).Value, playback.CurrentFrame, frame.FixedFrameStep, pass, frame.DisplayFramebufferScale, staged};
            if (staged && playback.Playing)
                if (auto *pivot = session.R.try_get<const StartPivot>(state::Document)) inputs.Pivot = *pivot;
            if (session.R.all_of<ActionInputs>(state::Document)) session.R.replace_if_changed(state::Document, inputs);
            else session.R.emplace<ActionInputs>(state::Document, inputs);
        }
        const auto workspace = keep ? std::optional{session.History.CaptureWorkspace()} : std::nullopt;
        frame.GestureOpen |= staged;
        if (session.R.Resources.get<action::Errors>().Messages.size() == errors) Tick(session, a, pass);
        pass = EventPass::Settle;
        if (session.R.Resources.get<action::Errors>().Messages.size() != errors) {
            if (workspace) session.History.ReleaseWorkspace(*workspace);
            if (staged) session.CancelGesture();
            else if (before) {
                (void)session.History.Restore(*before);
                session.ResizeRecorded(first);
            }
            recorded = false;
            break;
        }
        if (!keep) continue;
        // Replay starts without Derived entities, so recorded actions must use document identities.
        assert(!NamesDerived(a));
        if (!recorded) {
            session.ResizeRecorded(first);
            if (staged) session.StageFirst = first;
        }
        session.Recorded->Actions.push_back(std::move(a));
        session.RecordedWorkspaces.push_back(*workspace);
        ++session.Revision;
        recorded = true;
    }
    if (before) session.History.Release(*before);
    return recorded;
}
bool Record(Project &session, action::Action a, EventPass pass, bool staged = false) { return Record(session, std::span{&a, 1}, pass, staged); }
// Finish the open gesture and commit these actions together, optionally keying changed properties.
// Return the current node if nothing was recorded or a selection edit remains open.
std::optional<uint32_t> Step(Project &session, std::span<action::Action> actions, EventPass pass, std::string label, bool keys) {
    auto &r = session.R;
    if (r.all_of<graph::SelectionEditing>(state::Document) && std::ranges::any_of(actions, [](const auto &a) { return !ContinuesSelection(a); })) session.FinishGesture();
    session.FinishGesture(true);
    if (label.empty()) label = Label(actions.back());
    const bool recorded = Record(session, actions, pass, Is<action::nodes::EditSelection>(actions.front()));
    if (!recorded || r.all_of<graph::SelectionEditing>(state::Document)) return session.History.Present;
    // Standalone transforms finish here, without a later drag release.
    if (r.all_of<StartPivot>(state::Document)) session.EndGesture();
    if (keys) session.RecordKeys();
    const auto committed = session.Commit(std::move(label));
    session.ReleaseGesture();
    return committed;
}
bool LiveDuringGesture(const action::Action &a) {
    return action::VisitLeaf(a, []<typename T>(const T &) { return action::Live<T>; });
}
EventPass ApplyPosted(Project &session, EventPass pass, bool gesture_open = false) {
    if (gesture_open && std::ranges::none_of(Steps, LiveDuringGesture)) return pass;

    // Drop a result whose node or object changed since it was posted, or that the node holds already.
    const auto takes = [&](const action::Action &a) {
        return action::VisitLeaf(a, [&]<typename A>(const A &leaf) {
            if constexpr (std::same_as<A, action::nodes::ApplyModelResult> || std::same_as<A, action::nodes::FailModelResult>) {
                if (!leaf.Node || !graph::TakesModelResult(session.R, *leaf.Node)) return false;
                const auto *held = graph::CookedOf<graph::HeldResult>(session.R, *leaf.Node);
                if constexpr (std::same_as<A, action::nodes::ApplyModelResult>) return !held || *held != graph::HeldResult{.Path = leaf.Path};
                else return !held || held->Failed != leaf.Result;
            } else if constexpr (std::same_as<A, action::object::ApplyRig>) return graph::TakesRig(session.R, leaf.Object);
            else if constexpr (std::same_as<A, action::object::ApplySkin>) return graph::TakesSkin(session.R, leaf.Object, leaf.Armature);
            else if constexpr (std::same_as<A, action::animation::ApplyMotion>) return graph::TakesMotion(session.R, leaf.Armature);
            else if constexpr (std::same_as<A, action::animation::ApplyFace>) return leaf.Objects && !graph::FacesIn(session.R, *leaf.Objects).empty();
            else return true;
        });
    };
    for (auto &a : std::exchange(Steps, {})) {
        if (action::VisitLeaf(a, []<typename T>(const T &) { return action::PanelOnly<T>; })) {
            EnterScene(session, ActingScene(session.R));
            Dispatch(session.R, a);
        } else if (gesture_open && !LiveDuringGesture(a)) Steps.push_back(std::move(a));
        else if (takes(a)) {
            if (gesture_open) Record(session, std::move(a), pass);
            else Step(session, std::span{&a, 1}, pass, {}, false);
            pass = EventPass::Settle;
        }
    }
    return pass;
}
} // namespace

std::string Label(const action::Action &a) {
    return action::VisitLeaf(a, []<typename A>(const A &leaf) {
        if constexpr (action::IsUpdate<A>) {
            const auto [component, field] = action::UpdatedField(leaf.ComponentType, leaf.Offset);
            return "Update " + component + ":" + field.Path;
        } else if constexpr (action::object::IsUpdateMaterial<A>) {
            return "Update Material:" + action::FieldAt<PBRMaterial>(leaf.Offset).Path;
        } else if constexpr (action::IsPatchFields<A>) {
            return [&]<typename C, typename F>(const action::PatchFields<C, F> &patch) {
                return "Patch " + std::string{state::LeafName<C>()} + ":" + action::FieldAt<C>(patch.Offset).Path;
            }(leaf);
        } else {
            return std::string{state::LeafName<A>()};
        }
    });
}

std::expected<void, std::string> WriteActionsArchive(const store::History &history, const std::filesystem::path &path, std::span<const std::byte> workspace) {
    File::TemporaryDirectory export_dir{history.Dir.parent_path()};
    const auto written = history.WriteActions(export_dir.Path / store::History::ActionsLogName);
    if (!written) return std::unexpected{written.error()};
    const auto referenced = ReferencedAssets(history, *written);
    if (!referenced) return std::unexpected{referenced.error()};
    for (const auto &entry : *referenced) {
        std::error_code ec;
        const auto target = export_dir.Path / entry;
        std::filesystem::create_directories(target.parent_path(), ec);
        if (!ec) std::filesystem::copy_file(history.Dir / entry, target, ec);
        if (ec) return std::unexpected{"Cannot export asset: " + ec.message()};
    }
    if (!Compress(export_dir.Path, path, workspace)) return std::unexpected{"cannot write " + path.string()};
    return {};
}

bool Project::Begin(const std::filesystem::path &dir) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    File::DirectoryLock lock{dir};
    if (ec || !lock) {
        action::Fail(R, "Cannot create or exclusively open project '" + dir.string() + "'.");
        return false;
    }
    auto &directory = R.Resources.get<Assets>().Directory;
    const auto previous = std::exchange(directory, dir);
    WaitForRender(R);
    Settle(EventPass::Settle);
    FinishSourceStates(R);
    EndCookStep(R);
    const bool editable = Editable(Recorded->Actions);
    // Ensure all referenced states resolve in the new history.
    const auto states = DocumentStates(R);
    const bool begun = History.Begin(dir, Encode(Recorded->Actions), std::exchange(RecordedWorkspaces, {}), states);
    ResizeRecorded(0);
    if (begun) {
        InactiveFocus.clear();
        RecordMeshStates(R, states);
        History.Nodes.front().Editable = editable;
        DirectoryLock = std::move(lock);
        SavedPath.clear();
        RestoredWorkspace.clear();
        ++Revision;
    } else {
        directory = previous;
    }
    return begun;
}
bool Project::New(const std::filesystem::path &dir, bool empty) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        action::Fail(R, "Cannot create project directory: " + ec.message());
        return false;
    }
    if (History.Present && !Save()) return false;
    ResizeRecorded(0);
    auto left = LeaveDocument();
    if (empty) Record(*this, action::MakeAction(action::io::LoadEmptyScene{}), EventPass::Settle);
    else Record(*this, action::MakeAction(action::io::LoadDefaultScene{}), EventPass::Settle);
    const bool begun = Begin(dir);
    if (!begun) ReturnToLeft(left);
    History.Release(left.Pin);
    Entities.Workspace.Trie.Release(left.Workspace);
    return begun;
}
bool Project::Save() {
    if (!History.Present) return true;
    WaitForRender(R);
    FinishGesture();
    Record(*this, action::MakeAction(action::timeline::SetFrame{R.get<const TimelinePlayback>(state::Document).CurrentFrame}), EventPass::Settle);
    Commit("Playback position");
    return History.Save();
}
std::unique_ptr<OpenStep, void (*)(OpenStep *)> NewOpenStep() {
    return {new OpenStep, [](OpenStep *step) { delete step; }};
}
std::expected<void, std::string> RunEncoded(Project &session, store::History &source, std::span<const std::byte> actions, std::span<const uint32_t> workspaces) {
    const auto decoded = Decode(actions);
    if (!decoded) return std::unexpected{decoded.error()};
    return RunRecorded(session, source, *decoded, workspaces);
}
std::expected<bool, std::string> EditableEncoded(std::span<const std::byte> actions) {
    return Decode(actions).transform([](const auto &decoded) { return Editable(decoded); });
}
void DiscardPostedSteps(state::Registry &r, bool keep_live) {
    for (auto &a : std::exchange(Steps, {})) {
        if (keep_live && LiveDuringGesture(a)) {
            Steps.push_back(std::move(a));
            continue;
        }
        action::VisitLeaf(a, [&]<typename A>(const A &leaf) {
            if constexpr (std::same_as<A, action::nodes::ApplyModelResult> || std::same_as<A, action::nodes::FailModelResult>) r.Resources.get<graph::ModelResults>().Lost.insert(*leaf.Node);
        });
    }
}
void DiscardPostedModel(state::Entity object) {
    std::erase_if(Steps, [&](const action::Action &a) {
        const auto *model = LeafOf<action::audio::ApplyModalModel>(a);
        return model && model->SoundEntity == object;
    });
}

std::optional<uint32_t> Do(Project &session, action::Action a, std::string label) {
    WaitForRender(session.R);
    return Step(session, std::span{&a, 1}, EventPass::Frame, std::move(label), true);
}
EditDraft &DraftOf(Project &session, uint32_t node) {
    if (!session.Recorded->Draft || session.Recorded->Draft->Node != node || session.Recorded->Draft->Revision != session.History.Revision) session.Recorded->Draft = EditDraft{node, session.History.Revision, Decode(session.History.ActionsOf(session.History.Nodes[node])).value()};
    return *session.Recorded->Draft;
}
void Project::ApplySteps() {
    WaitForRender(R);
    ApplyPosted(*this, EventPass::Frame);
}
void Project::ResizeRecorded(size_t count) {
    while (RecordedWorkspaces.size() > count) {
        History.ReleaseWorkspace(RecordedWorkspaces.back());
        RecordedWorkspaces.pop_back();
    }
    Recorded->Actions.resize(count);
}
void Project::RecordKeys() {
    if (!R.get<const Animations>(state::Document).Record) return;
    const auto seconds = animation::CurrentSeconds(R);
    if (animation::AnyChanged(R, seconds)) Record(*this, action::MakeAction(action::animation::RecordChanged{}), EventPass::Settle);
}
void Project::RequestMissingResults(bool opened) {
    if (!graph::InvalidateMissingResults(R, opened)) return;
    // Only the requests of this cook are wanted, since a cook outside a step may store other node results than the step did.
    PlaybackBase = History.Pin();
    Settle(EventPass::Settle);
    ReturnToRecorded(*this);
}
uint32_t Project::Commit(std::string label, std::optional<uint32_t> replace) {
    if (!Recorded->Actions.empty() && Is<action::nodes::EditSelection>(Recorded->Actions.front())) label = "Edit selection";
    // New Source nodes reference the state recorded at the end of this step.
    FinishSourceStates(R);
    EndCookStep(R);
    R.Resources.get<MeshStore>().IndexHistory();
    const bool editable = Editable(Recorded->Actions);
    auto bytes = Encode(Recorded->Actions);
    const bool in_place = replace && History.Nodes[*replace].Children.empty();
    const auto created = uint32_t(History.Nodes.size());
    // Showing an object just hidden is another undoable click, even if it restores the parent state.
    const bool reuse_parent = Recorded->Actions.empty() || !Is<action::scene::SetViewportVisibility>(Recorded->Actions.front());
    const auto node = in_place ? History.Replace(*replace, std::move(bytes), std::exchange(RecordedWorkspaces, {})) : History.Commit(std::move(label), std::move(bytes), std::exchange(RecordedWorkspaces, {}), reuse_parent);
    RecordMeshStates(R);
    if (in_place || node == created) History.Nodes[node].Editable = editable;
    Editing.reset();
    ResizeRecorded(0);
    History.Evict(MemoryCap);
    auto &reports = R.Resources.get<action::Reports>();
    reports.Read = reports.Log.size();
    RequestMissingResults();
    return node;
}
void Project::FinishGesture(bool keep_selection) {
    if (!HasStaged()) return;
    if (keep_selection && R.all_of<graph::SelectionEditing>(state::Document)) {
        EndGesture();
        if (StageBase) History.Release(*StageBase);
        StageBase.reset();
        StageFirst.reset();
        return;
    }
    if (R.all_of<graph::SelectionEditing>(state::Document)) Record(*this, action::MakeAction(action::nodes::FinishSelection{}), EventPass::Settle);
    if (Editing) {
        R.Resources.get<FrameState>().GestureOpen = false;
        Settle(EventPass::Settle);
        Commit(History.Nodes[*Editing].Label, Editing);
    } else {
        std::vector<std::string> names;
        for (size_t i = GestureStart; i < Recorded->Actions.size(); ++i) {
            if (auto name = Label(Recorded->Actions[i]); !std::ranges::contains(names, name)) names.push_back(std::move(name));
        }
        std::string label;
        for (const auto &name : names) label += (label.empty() ? "" : ", ") + name;
        StageFirst.reset();
        // Replay from the gesture base if evaluation depended on a replaced step.
        if (Replaced && CooksDependOnEarlierCooks(R) && History.Restore(*GestureBase)) {
            const auto actions = Decode(Encode(Recorded->Actions)).value();
            (void)RunRecorded(*this, History, std::span{actions}.subspan(GestureStart), std::span{RecordedWorkspaces}.subspan(GestureStart));
        }
        EndGesture();
        RecordKeys();
        Commit(label);
    }
    ReleaseGesture();
}
void Project::EndGesture() {
    R.clear<StartLocal, StartBone, StartPivot, action::DragFieldStart, AdditiveBoxSelectBaseline>();
    R.remove<StartScreenTransform>(state::Document);
    R.Resources.get<FrameState>().GestureOpen = false;
    Settle(EventPass::Settle);
}
void Project::RestageDraft() {
    if (!Recorded->Draft) return;
    if (Editing != Recorded->Draft->Node && !EditNode(Recorded->Draft->Node)) return;
    if (GestureBase) {
        if (!History.Restore(*GestureBase)) return;
    } else {
        GestureBase = History.Pin();
        GestureStart = Recorded->Actions.size();
    }
    ResizeRecorded(GestureStart);
    // Copy actions to preserve draft values across edits.
    auto recorded_actions = Decode(Encode(Recorded->Draft->RecordedActions)).value();
    const auto workspaces = History.WorkspacesOf(History.Nodes[Recorded->Draft->Node]);
    if (!RunRecorded(*this, History, recorded_actions, workspaces)) {
        CancelGesture();
        return;
    }
    for (auto &recorded_action : recorded_actions) Recorded->Actions.push_back(std::move(recorded_action));
    for (auto id : workspaces) {
        History.RetainWorkspace(id);
        RecordedWorkspaces.push_back(id);
    }
    ++Revision;
}
void Project::ReleaseGesture() {
    R.Resources.get<FrameState>().GestureOpen = false;
    Replaced = false;
    EndCookStep(R);
    if (GestureBase) History.Release(*GestureBase);
    if (StageBase) History.Release(*StageBase);
    GestureBase.reset();
    StageBase.reset();
    StageFirst.reset();
}
void Project::CancelGesture() {
    if (!GestureBase) return;
    ResizeRecorded(0);
    ClearInteraction();
    RestoreAtPlayhead(*this, *GestureBase);
    ReleaseGesture();
    if (const auto node = std::exchange(Editing, std::nullopt)) History.Navigate(*node);
    Recorded->Draft.reset();
    ++Revision;
}
std::optional<Command> Project::Frame() {
    auto emitted = std::exchange(Emitted, {});
    const bool commit_requested = std::exchange(CommitRequested, false), cancel_requested = std::exchange(CancelRequested, false);
    WaitForRender(R);
    EnterScene(*this, ActingScene(R));
    // The displayed overlay has consumed the previous action's one-shot transform request.
    if (R.all_of<StartScreenTransform>(state::Document)) {
        const auto *viewport = R.try_get<const Viewport>(FindActiveViewport(R));
        if (viewport && viewport->Shown) R.remove<StartScreenTransform>(state::Document);
    }
    auto request = std::exchange(Pending, {});
    if (const auto *step = std::get_if<HistoryStep>(&request)) {
        if (*step == HistoryStep::Undo) Undo();
        else Redo();
        return {};
    }
    if (const auto *item = std::get_if<NavigateTo>(&request)) {
        Navigate(item->Node);
        return {};
    }
    if (const auto *cap = std::get_if<SetMemoryCap>(&request)) {
        MemoryCap = cap->Bytes;
        History.Evict(MemoryCap);
    }
    auto pass = EventPass::Frame;
    if (std::exchange(RestageRequested, false)) {
        RestageDraft();
        pass = EventPass::Settle;
    }
    if (cancel_requested && HasStaged()) {
        CancelGesture();
        Settle();
        pass = EventPass::Settle;
    }
    if (emitted && !emitted->first.empty()) {
        auto &[actions, phase] = *emitted;
        if (phase == action::Phase::Cancel) {
            std::optional<action::Action> duplicate;
            for (auto &a : Recorded->Actions)
                if (Is<action::object::Duplicate>(a) || Is<action::object::DuplicateLinked>(a)) duplicate.emplace(std::move(a));
            CancelGesture();
            if (duplicate) Record(*this, std::move(*duplicate), EventPass::Settle, true);
            for (const auto &a : actions) {
                Tick(*this, a, pass);
                pass = EventPass::Settle;
            }
        } else if (phase == action::Phase::Record) {
            Step(*this, actions, pass, {}, true);
        } else {
            if (R.all_of<graph::SelectionEditing>(state::Document) && std::ranges::any_of(actions, [](const auto &a) { return !ContinuesSelection(a); })) {
                FinishGesture();
            }
            Record(*this, actions, pass, true);
        }
        pass = EventPass::Settle;
    }
    if (commit_requested && HasStaged()) {
        // Commit at the last action's frame. Playback on release belongs to the next frame.
        FinishGesture(true);
        if (!R.get<const TimelinePlayback>(state::Document).Playing) pass = EventPass::Settle;
    }
    if (ApplyPosted(*this, pass, HasStaged()) == EventPass::Frame) {
        PinPlaybackBase(*this);
        Settle();
    }
    if (auto *command = std::get_if<Command>(&request)) return std::move(*command);
    return {};
}
bool Project::EditNode(uint32_t node) {
    const auto parent = History.Nodes[node].Parent;
    if (!parent) return false;
    Navigate(*parent);
    if (History.Present != parent) return false;
    Editing = node;
    return true;
}
} // namespace project
