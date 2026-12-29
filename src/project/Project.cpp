#include "project/Project.h"

#include "Compress.h"
#include "Profile.h"
#include "StoredInput.h"
#include "action/Errors.h"
#include "armature/ArmatureComponents.h"
#include "editor/AudioIntegration.h"
#include "gizmo/GizmoInteraction.h"
#include "graph/Cook.h"
#include "graph/Graph.h"
#include "graph/MaterialGraphs.h"
#include "graph/ModelResults.h"
#include "mesh/MeshStores.h"
#include "project/Assets.h"
#include "render/GpuBufferOps.h"
#include "render/GpuSceneState.h"
#include "render/ObjectGeometry.h"
#include "render/RenderChanges.h"
#include "render/RenderStores.h"
#include "render/Textures.h"
#include "scene/Collections.h"
#include "scene/Entity.h"
#include "selection/SelectionComponents.h"
#include "state/Allocation.h"
#include "viewport/FrameState.h"
#include "viewport/GizmoDrag.h"
#include "viewport/Viewport.h"
#include "viewport/ViewportComponents.h"

namespace project {
namespace {
struct SavedState {
    store::HistoryPosition Position;
    std::vector<std::byte> Workspace;
};

std::vector<std::byte> SaveMetadata(const store::History &history, std::span<const std::byte> workspace) {
    std::vector<std::byte> bytes;
    const auto &node = history.Nodes[*history.Present];
    zpp::bits::out{bytes}(history.Present, node.Stamps, node.Roots, workspace).or_throw();
    return bytes;
}

std::optional<SavedState> ReadSavedState(Project &project, const std::filesystem::path &path) {
    if (const auto bytes = ReadArchiveMetadata(path)) {
        auto in = StoredInput(*bytes);
        SavedState state;
        if (zpp::bits::success(in(state)) && in.position() == bytes->size() &&
            state.Position.Stamps.size() == project.History.Tracks.size() && state.Position.Roots.size() == project.History.Tracks.size()) return state;
    }
    action::Fail(project.R, "Cannot read saved project position from '" + path.string() + "'.");
    return std::nullopt;
}
// Release playback state before restoring or replacing the document.
void ReleasePlaybackBase(Project &project) {
    if (!project.PlaybackBase) return;
    project.History.Release(*project.PlaybackBase);
    project.PlaybackBase.reset();
}
} // namespace

Project &Session(state::Registry &r) { return *r.Resources.get<Project *>(); }

Project::Project(state::Registry &r) : Entities(r, History, snapshot::SnapshotTable()), Recorded(NewOpenStep()), R(r) {
    R.Resources.emplace<Project *>(this);
    R.Resources.emplace<Assets>();
}
Project::~Project() {
    Close();
    R.Resources.erase<Project *>();
    R.Resources.erase<Assets>();
}

void Project::TrackStores() {
    auto &meshes = R.Resources.get<MeshStore>();
    meshes.Track(History);

    R.Resources.get<MaterialRecords>().Track(History, "material.values", mtl::HostValuePageBytes);
    R.Resources.get<GpuBuffers>().MorphWeightBuffer.Track(History, "morph.weights", mtl::HostValuePageBytes);
    R.Resources.get<GpuBuffers>().OpValues.Track(History, "op.values", mtl::HostValuePageBytes);
    History.Callbacks = {
        .Editable = EditableEncoded,
        .Replay = [this](store::History &source, std::span<const std::byte> bytes, std::span<const uint32_t> workspaces) {
            const MeshStore::HistoryScope source_history{R.Resources.get<MeshStore>(), source};
            auto replayed = RunEncoded(*this, source, bytes, workspaces);
            Settle(EventPass::Settle);
            FinishSourceStates(R);
            RecordMeshStates(R);
            EndCookStep(R);
            return replayed; },
        .Reset = [this](const std::filesystem::path &dir) {
            R.Resources.get<Assets>().Directory = dir;
            auto workspace = Entities.Workspace.Pin();
            ClearDocument();
            (void)Entities.Workspace.Restore(workspace);
            Entities.Workspace.Trie.Release(workspace);
            ReconcileWorkspace(R); },
        .BeforeRestore = [this] {
            WaitForRender(R);
            if (!Returning) {
                CancelModalSolves(R);
                DropRequests(R.Resources.get<graph::ModelResults>());
                DiscardPostedSteps();
                if (!GestureBase) ClearInteraction();
            }
            ReleasePlaybackBase(*this);
            R.Resources.get<MeshStore>().IndexHistory();
            Entities.BeginRestore(); },
        .AfterTracks = [this] {
            const profile::CpuScope scope{"RestoreAfterTracks"};
            const auto removed = Entities.RemovedEntities();
            // Release instance slots before deleting referenced meshes, including all slots of any block using a removed mesh range.
            const auto &owners = R.Resources.get<const GpuBuffers>().Instances.Owners;
            for (const auto e : removed) {
                R.remove<RenderInstance>(e);
                const auto *models = R.try_get<const ModelsBuffer>(e);
                if (!models) continue;
                for (uint32_t slot = models->InstanceRange.Offset; slot < models->InstanceRange.Offset + models->InstanceCount; ++slot) {
                    const auto owner = owners[slot];
                    if (owner == state::Null || !R.valid(owner) || !R.storage<RenderInstance>().contains(owner)) continue;
                    if (state::IsDerived(owner)) ReleaseBlockSlots(R, *R.BlockOf(owner));
                    else R.remove<RenderInstance>(owner);
                }
                FreeInstances(R, models->InstanceRange);
            }
            R.Resources.get<MeshStore>().FinishRestore();
            Entities.FinishRestore(removed); },
        .AfterRestore = [this](store::History &source) -> std::expected<void, std::string> {
            const MeshStore::HistoryScope source_history{R.Resources.get<MeshStore>(), source};
            const auto errors = R.Resources.get<action::Errors>().Messages.size();
            AfterRestore();
            const auto &messages = R.Resources.get<action::Errors>().Messages;
            if (messages.size() != errors) return std::unexpected{messages[errors]};
            return {}; },
    };
}

bool Project::Open(const std::filesystem::path &dir, const std::filesystem::path &saved_path) {
    if (dir == History.Dir && saved_path.empty()) return true;
    std::optional<SavedState> saved;
    if (!saved_path.empty()) {
        saved = ReadSavedState(*this, saved_path);
        if (!saved) return false;
    }
    File::DirectoryLock lock;
    if (dir != History.Dir) lock = File::DirectoryLock{dir};
    if (dir != History.Dir && !lock) {
        action::Fail(R, "Project is already open or unavailable: '" + dir.string() + "'.");
        return false;
    }
    auto &directory = R.Resources.get<Assets>().Directory;
    const auto previous = std::exchange(directory, dir);
    const auto errors = R.Resources.get<action::Errors>().Messages.size();
    std::optional<LeftDocument> left;
    if (dir != History.Dir) left = LeaveDocument();
    if (!History.Open(dir, saved ? &saved->Position : nullptr)) {
        directory = previous;
        if (left) {
            ReturnToLeft(*left);
            History.Release(left->Pin);
            Entities.Workspace.Trie.Release(left->Workspace);
        }
        const auto error = History.TakeIntegrityError();
        if (R.Resources.get<action::Errors>().Messages.size() == errors && !error.empty()) action::Fail(R, error);
        return false;
    }
    if (left) {
        History.Release(left->Pin);
        Entities.Workspace.Trie.Release(left->Workspace);
    }
    InactiveFocus.clear();
    ReleaseGesture();
    History.Evict(MemoryCap);
    if (lock) DirectoryLock = std::move(lock);
    SavedPath = saved_path;
    RestoredWorkspace = saved ? std::move(saved->Workspace) : std::vector<std::byte>{};
    ResizeRecorded(0);
    DiscardPostedSteps();
    RequestMissingResults(true);
    ++Revision;
    return true;
}
bool Project::SaveArchive(const std::filesystem::path &path, ArchiveForm form, std::span<const std::byte> workspace) {
    if (!Save()) return false;
    if (form == ArchiveForm::Actions) {
        const auto written = WriteActionsArchive(History, path, workspace);
        if (!written) action::Fail(R, "Cannot save actions '" + path.string() + "': " + written.error() + ".");
        return bool(written);
    }
    return Compress(History.Dir, path, SaveMetadata(History, workspace));
}
bool Project::SaveAs(const std::filesystem::path &directory, std::span<const std::byte> workspace) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const auto destination = fs::weakly_canonical(directory, ec);
    if (ec) {
        action::Fail(R, "Cannot resolve project directory: " + ec.message());
        return false;
    }
    const auto source = fs::weakly_canonical(SavedPath.empty() ? History.Dir : SavedPath.parent_path(), ec);
    if (!SavedPath.empty() && destination == source) return SaveArchive(SavedPath, ArchiveForm::Project, workspace);
    const auto relative = destination.lexically_relative(source), inverse = source.lexically_relative(destination);
    if (ec || relative.empty() || *relative.begin() != ".." || inverse.empty() || *inverse.begin() != "..") {
        action::Fail(R, "Choose a location outside the current project and its parent directories.");
        return false;
    }
    const bool exists = fs::exists(directory, ec);
    File::DirectoryLock destination_lock;
    if (exists) {
        const bool project = fs::is_regular_file(directory / "Saved.project", ec) && fs::is_directory(directory / "working", ec);
        if (!project && !fs::is_empty(directory, ec)) {
            action::Fail(R, "Cannot replace a nonempty folder that is not a MeshEditor project.");
            return false;
        }
        destination_lock = File::DirectoryLock{project ? directory / "working" : directory};
        if (!destination_lock) {
            action::Fail(R, "Project is already open or unavailable: '" + destination.string() + "'.");
            return false;
        }
    }
    if (!Save()) return false;
    File::TemporaryDirectory staging{directory.parent_path()};
    const auto fail = [&] {
        action::Fail(R, "Cannot save project directory '" + directory.string() + "'.");
        return false;
    };
    if (staging.Path.empty()) return fail();
    fs::copy(History.Dir, staging.Path / "working", fs::copy_options::recursive, ec);
    if (ec || !Compress(staging.Path / "working", staging.Path / "Saved.project", SaveMetadata(History, workspace))) return fail();
    File::DirectoryLock lock{staging.Path / "working"};
    if (!lock) return fail();
    const auto rename_flags = exists ? RENAME_SWAP : 0;
    if (::renamex_np(staging.Path.c_str(), directory.c_str(), rename_flags) != 0) return fail();
    const auto previous = History.Dir;
    const bool unnamed = SavedPath.empty();
    if (!History.Relocate(directory / "working")) {
        if (::renamex_np(directory.c_str(), staging.Path.c_str(), rename_flags) != 0 && exists) {
            action::Fail(R, "Previous project retained at '" + staging.Path.string() + "'.");
            staging.Path.clear();
        }
        return false;
    }
    const auto previous_lock = std::move(DirectoryLock);
    DirectoryLock = std::move(lock);
    R.Resources.get<Assets>().Directory = History.Dir;
    SavedPath = directory / "Saved.project";
    if (unnamed) fs::remove_all(previous, ec);
    return true;
}
bool Project::RevertSaved() {
    if (SavedPath.empty()) return false;
    auto saved = ReadSavedState(*this, SavedPath);
    if (!saved) return false;
    const auto node = History.FindPosition(saved->Position);
    if (!node) {
        action::Fail(R, "Saved position is missing from project history.");
        return false;
    }
    if (!Save()) return false;
    Navigate(*node);
    if (History.Present != node) return false;
    RestoredWorkspace = std::move(saved->Workspace);
    return true;
}
bool Project::ClearHistory() {
    WaitForRender(R);
    FinishGesture();
    Settle(EventPass::Settle);
    std::optional<SavedState> saved;
    if (!SavedPath.empty()) {
        saved = ReadSavedState(*this, SavedPath);
        if (!saved) return false;
    }
    ReleasePlaybackBase(*this);
    if (!History.Clear(saved ? &saved->Position : nullptr)) return false;
    InactiveFocus.clear();
    ResizeRecorded(0);
    ++Revision;
    return true;
}
bool Project::Close() {
    ReleaseGesture();
    ReleasePlaybackBase(*this);
    ResizeRecorded(0);
    InactiveFocus.clear();
    const bool closed = History.Close();
    DirectoryLock = {};
    SavedPath.clear();
    RestoredWorkspace.clear();
    return closed;
}

void Project::Settle(EventPass pass) {
    ProcessComponentEvents(R, pass);
    History.SettleHashes();
}
void Project::ClearInteraction() {
    R.clear<StartLocal, StartBone, StartPivot, StartScreenTransform, PendingTransform, action::DragFieldStart, AdditiveBoxSelectBaseline, PendingViewSetup>();
    if (auto *gizmo = R.try_edit<GizmoInteraction>(state::Document)) *gizmo = {};
    auto &frame = R.Resources.get<FrameState>();
    frame.BoxDrag.reset();
    frame.OperationStart.reset();
}
void Project::ClearDocument() {
    WaitForRender(R);
    // Wait for submitted event work before reset frees its resources.
    R.Resources.get<const mtl::Context>().WaitIdle();
    R.Resources.get<GpuBuffers>().Ctx.ReclaimRetiredBuffers(true);
    DiscardPostedSteps();
    ClearInteraction();
    R.clear<Viewport>();
    R.Reset();
    [[maybe_unused]] const auto document = R.create();
    assert(document == state::Document);
    SetupDocument(R);
}
Project::LeftDocument Project::LeaveDocument() {
    ReleasePlaybackBase(*this);
    LeftDocument left{History.Pin(), Entities.Workspace.Pin()};
    ClearDocument();
    for (auto type : snapshot::TypesOf(snapshot::Role::Workspace)) snapshot::SnapshotTable()[type].ClearRetained(R);
    return left;
}
void Project::ReturnToLeft(const LeftDocument &left) {
    ClearDocument();
    (void)History.Restore(left.Pin);
    (void)Entities.Workspace.Restore(left.Workspace);
    ReconcileWorkspace(R);
    Settle(EventPass::Settle);
}
namespace {
// A first-generation slot already allocated at the fork cannot have been
// recycled. Read generation pages only for references to reused slots.
void ReconcileBranch(Project &project, store::History::BranchSwitch branch) {
    auto &r = project.R;
    auto &history = project.History;
    const auto &fork = history.Nodes[branch.Fork];
    const auto track = project.Entities.TableTrack;
    const auto per_page = project.Entities.Table.P.PageBytes / sizeof(uint32_t);
    std::optional<store::StateReader> reader;
    std::unordered_map<uint32_t, std::vector<std::byte>> pages;
    const auto replaced = [&](state::Entity e) {
        if (e == state::Null) return false;
        const auto slot = state::EntitySlot(e);
        if (track >= fork.Stamps.size() || slot >= fork.Stamps[track].Length / sizeof(uint32_t)) return true;
        if (!state::Generation(e)) return false;
        if (track >= fork.Roots.size()) return true;
        if (!reader) reader.emplace(history);
        auto [it, first] = pages.try_emplace(slot / per_page);
        if (first) {
            auto page = reader->Read(track, fork.Roots[track], it->first);
            if (page) it->second = std::move(*page);
        }
        const auto offset = (slot % per_page) * sizeof(uint32_t);
        const auto expected = state::Alive | state::Generation(e);
        return it->second.size() < offset + sizeof(uint32_t) || std::memcmp(&expected, it->second.data() + offset, sizeof(expected)) != 0;
    };
    if (replaced(r.get<const WorkspaceFocus>(state::Document).PinnedObject)) r.edit<WorkspaceFocus>(state::Document).PinnedObject = state::Null;
    for (const auto &[scene, view] : r.view<const CollectionView>().each()) {
        if (replaced(view.Focus)) project.InactiveFocus[{branch.From, scene}] = std::exchange(r.edit<CollectionView>(scene).Focus, state::Null);
        if (auto incoming = project.InactiveFocus.extract({branch.To, scene}); incoming && view.Focus == state::Null)
            r.edit<CollectionView>(scene).Focus = incoming.mapped();
    }
}
} // namespace

void Project::Navigate(uint32_t node) {
    const profile::CpuScope scope{"Navigate"};
    CancelGesture();
    Editing.reset();
    ResizeRecorded(0);
    if (node == History.Present) History.Revert();
    else
        for (auto branch : History.Navigate(node) | std::views::reverse) ReconcileBranch(*this, branch);
    // Check the final destination. A replay can temporarily visit a state before the pinned object was created.
    const auto pin = R.get<const WorkspaceFocus>(state::Document).PinnedObject;
    if (pin != state::Null && !R.all_of<ObjectKind>(pin)) R.edit<WorkspaceFocus>(state::Document).PinnedObject = state::Null;
    History.Evict(MemoryCap);
    ++Revision;
}
bool Project::Replay() {
    FinishGesture();
    ResizeRecorded(0);
    if (const auto diff = History.Replay(); !diff.empty()) {
        action::FailDocument(R, "Action replay differs in " + diff + ". The document is unchanged.");
        return false;
    }
    History.Evict(MemoryCap);
    ++Revision;
    return true;
}
void Project::Undo() {
    CancelGesture();
    if (const auto node = History.UndoTarget()) Navigate(*node);
}
void Project::Redo() {
    CancelGesture();
    if (const auto node = History.RedoTarget()) Navigate(*node);
}
bool Project::Audit(std::string &why) {
    try {
        snapshot::VerifyCoverage(R);
    } catch (const std::exception &error) {
        why = error.what();
        return false;
    }
    for (const auto [entity, evaluated] : R.view<const EvaluatedMesh>().each()) {
        if (MeshEntityOf(R, evaluated.StoreId) == entity) continue;
        why = "Mesh store " + std::to_string(evaluated.StoreId) + " does not map to its entity.";
        return false;
    }
    return R.Resources.get<const MeshStore>().Audit(why) && History.Audit(why);
}

void Project::AfterRestore() {
    const profile::CpuScope scope{"AfterRestore"};
    ReconcileWorkspace(R);
    const struct ReadOnly {
        state::Registry &R;
        explicit ReadOnly(state::Registry &r) : R(r) { R.DocumentReadOnly = true; }
        ~ReadOnly() { R.DocumentReadOnly = false; }
    } read_only{R};
    bool images_changed = false;
    std::vector<state::Entity> restored_meshes, deformed;
    for (const auto &[type, entity, event] : Entities.TakeChanges()) {
        if (type == state::Type<MorphWeightRange>() || type == state::Type<ObjectGeometry>()) deformed.push_back(entity);
        if (type == state::Type<Armature>()) {
            for (const auto [object, armature] : R.view<const ArmatureObject>().each())
                if (armature.Entity == entity) R.remove<ArmaturePoseState>(object);
        } else if (type == state::Type<ArmatureObject>()) R.remove<ArmaturePoseState>(entity);
        const bool drawn_record = type == state::Type<MeshHandle>() || type == state::Type<EvaluatedMesh>() || type == state::Type<VertexStoreId>();
        // Reconcile surviving meshes through vertex storage change events.
        if (drawn_record && R.valid(entity) && !R.all_of<graph::GraphNode>(entity) && (type != state::Type<VertexStoreId>() || !DrawsMesh(R, entity))) restored_meshes.push_back(entity);
        images_changed |= type == state::Type<Image>();
    }
    // Restored image nodes retain texture slots but dependent image lights require decoding again.
    if (images_changed) {
        ReserveImageSlots(R);
        Reset(R.Resources.get<EnvironmentStore>(), R);
        auto &render = R.Resources.get<RenderChanges>();
        render.SceneLighting.emplace(state::Document);
        render.LightLayout.emplace(state::Document);
    }
    auto &buffers = R.Resources.get<GpuBuffers>();
    const bool materials_changed = !R.Resources.get<MaterialRecords>().History()->Trie.TakeChanged().empty();
    if (materials_changed) {
        R.Resources.get<RenderChanges>().Materials.emplace(state::Document);
        R.Resources.get<graph::GraphChanges>().Pages.emplace(state::Document);
    }
    // Refresh geometry nodes after changes to either material indices or the referenced materials.
    const auto restored = ReconcileRestoredMeshes(R, std::move(restored_meshes));
    for (const auto mesh : R.view<const graph::GeometryGraph>()) {
        if (materials_changed || std::ranges::binary_search(restored, mesh)) R.Resources.get<graph::GraphChanges>().Nodes.emplace(mesh);
    }
    for (const auto e : deformed) {
        if (const auto *geometry = R.valid(e) ? R.try_get<const ObjectGeometry>(e) : nullptr) R.emplace_or_replace<MeshLayoutDirty>(geometry->Entity);
    }
    if (!buffers.MorphWeightBuffer.Buffer.History()->Trie.TakeChanged().empty()) R.Resources.get<RenderChanges>().MorphWeights.emplace(state::Document);
    if (!buffers.OpValues.Buffer.History()->Trie.TakeChanged().empty()) graph::NoteAllMaterialValues(R);
    Settle(EventPass::Restore);
}
} // namespace project
