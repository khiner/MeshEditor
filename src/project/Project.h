#pragma once

#include "File.h"
#include "ProcessEvents.h"
#include "project/EntityStore.h"
#include "project/ProjectSchema.h"
#include "project/store/History.h"
#include "viewport/Products.h"

#include <map>
#include <variant>

namespace project {
struct Project;
// Keep the full action type for recordings and drafts in ProjectActions.cpp.
struct OpenStep;
std::unique_ptr<OpenStep, void (*)(OpenStep *)> NewOpenStep();

// Apply encoded actions with their recorded workspaces from source.
std::expected<void, std::string> RunEncoded(Project &, store::History &source, std::span<const std::byte> actions, std::span<const uint32_t> workspaces);
// Return whether any action has editable parameters or report the decoding error.
std::expected<bool, std::string> EditableEncoded(std::span<const std::byte> actions);
// A node whose posted result is discarded requests it again at the next commit.
void DiscardPostedSteps(state::Registry &, bool keep_live = false);
// Discard the solved modal model that waits for the open gesture or the next frame.
void DiscardPostedModel(state::Entity object);

// Project archives include the working directory and actions archives include actions, workspace pages and assets.
// Both include a final workspace snapshot.
enum class ArchiveForm : uint8_t { Project,
                                   Actions };
std::expected<void, std::string> WriteActionsArchive(const store::History &, const std::filesystem::path &path, std::span<const std::byte> workspace);

// Project commands run at a frame boundary outside the document's action history.
enum class HistoryStep : uint8_t { Undo,
                                   Redo };
struct NavigateTo {
    uint32_t Node;
};
struct SetMemoryCap {
    uint64_t Bytes;
};
struct Command {
    enum Kind : uint8_t { New,
                          NewEmpty,
                          Open,
                          Restore,
                          Save,
                          SaveAs,
                          Revert,
                          ClearHistory,
                          ValidateHistory,
                          WriteProducts };
    Kind Operation;
    std::filesystem::path Path;
    std::shared_ptr<ProductRequest> Products{};
    state::Entity Viewport{state::Null};
};

// Construct before engine initialization so all document entities use the versioned allocator.
// Close history before tearing down the scene's stores.
struct Project {
    explicit Project(state::Registry &);
    ~Project();
    void TrackStores();
    bool Begin(const std::filesystem::path &);
    bool New(const std::filesystem::path &, bool empty = true);
    bool Open(const std::filesystem::path &working, const std::filesystem::path &saved = {});
    bool Save();
    // A project archive also records the saved position and workspace.
    bool SaveArchive(const std::filesystem::path &, ArchiveForm, std::span<const std::byte> workspace);
    // Obtain user confirmation before replacing an existing project directory.
    bool SaveAs(const std::filesystem::path &directory, std::span<const std::byte> workspace);
    bool RevertSaved();
    bool ClearHistory();
    bool Close();

    // Allow workspace changes during a gesture and defer posted edits and job starts until it ends.
    // Return file and application commands for the host to apply after presenting the UI.
    std::optional<Command> Frame();
    // Finish the gesture and commit each posted step separately.
    void ApplySteps();
    bool HasStaged() const { return GestureBase.has_value(); }
    void CancelGesture();
    void Settle(EventPass = EventPass::Frame);
    void Navigate(uint32_t node);
    void Undo();
    void Redo();
    bool Replay();
    // Cancelling a history edit returns to the edited node before stepping from it.
    bool CanStep(HistoryStep step) const {
        if (step == HistoryStep::Undo) return Editing || History.CanUndo();
        return Editing ? History.Nodes[*Editing].RedoChild.has_value() : History.CanRedo();
    }
    void Request(HistoryStep step) {
        if (CanStep(step)) Pending = step;
    }
    void RequestNavigate(uint32_t node) { Pending = NavigateTo{node}; }
    void Request(SetMemoryCap cap) { Pending = cap; }
    void RequestProducts(state::Entity viewport, ProductRequest request) { Pending = Command{Command::WriteProducts, {}, std::make_shared<ProductRequest>(std::move(request)), viewport}; }
    void Request(Command::Kind op, std::filesystem::path path = {}) { Pending = Command{op, std::move(path)}; }
    bool Audit(std::string &why);

    store::History History;
    File::DirectoryLock DirectoryLock;
    std::filesystem::path SavedPath;
    std::vector<std::byte> RestoredWorkspace;
    EntityStore Entities;
    // Keep collection focus local to the branch that created the collection.
    std::map<std::pair<uint32_t, state::Entity>, state::Entity> InactiveFocus;
    uint64_t MemoryCap{64ull << 20};
    uint64_t Revision{};

    std::unique_ptr<OpenStep, void (*)(OpenStep *)> Recorded;
    std::vector<uint32_t> RecordedWorkspaces;
    std::optional<size_t> StageFirst;
    std::optional<store::Snapshot> GestureBase;
    std::optional<store::Snapshot> StageBase; // Restore this initial state before each stage preview
    std::optional<store::Snapshot> PlaybackBase; // State after the last recorded action, before frame-dependent graph evaluation
    bool Returning{}; // Preserve solve inputs, posted steps and interaction when restoring PlaybackBase
    size_t GestureStart{};
    bool Replaced{}; // The current gesture step replaced the previous step's actions
    std::optional<uint32_t> Editing; // The node the open gesture replaces on commit

    bool RestageRequested{false};
    // Replay the draft on its parent at frame end and commit by replacing a leaf or adding a sibling.
    void RequestRestage() { RestageRequested = true; }

    void ResizeRecorded(size_t);
    // With replace set, overwrite a leaf or add a sibling to a node with children.
    // Mark all session reports as read.
    uint32_t Commit(std::string label, std::optional<uint32_t> replace = {});
    // Request the model results that a restore left without a request.
    void RequestMissingResults(bool opened = false);
    void FinishGesture(bool keep_selection = false);
    // Clear drag-start records created by gesture updates.
    void EndGesture();
    // Start editing from the parent to replace the node on commit.
    bool EditNode(uint32_t node);
    void RestageDraft();
    // Key changed animated properties before committing a recorded edit.
    void RecordKeys();
    void ReleaseGesture();
    void ClearInteraction();
    void ClearDocument();
    void AfterRestore();
    state::Registry &R;

private:
    std::variant<std::monostate, HistoryStep, NavigateTo, SetMemoryCap, Command> Pending;
    struct LeftDocument {
        store::Snapshot Pin;
        store::Version Workspace;
    };
    LeftDocument LeaveDocument();
    // Restore the pinned document and workspace after a failed switch.
    void ReturnToLeft(const LeftDocument &);
};

// Output jobs and individual shutter samples can nest. Restore each before resuming playback.
struct RenderSnapshot {
    Project &Session;
    store::Snapshot Document{Session.History.Pin()};
    store::Version Workspace{Session.Entities.Workspace.Pin()};
    std::optional<store::Snapshot> Playback{std::exchange(Session.PlaybackBase, std::nullopt)};

    std::expected<void, std::string> Restore() {
        const bool returning = std::exchange(Session.Returning, true);
        auto result = Session.History.Restore(Document);
        Session.Returning = returning;
        Session.History.Release(Document);
        (void)Session.Entities.Workspace.Restore(Workspace);
        Session.Entities.Workspace.Trie.Release(Workspace);
        Session.PlaybackBase = std::move(Playback);
        return result;
    }
};

Project &Session(state::Registry &);
} // namespace project
