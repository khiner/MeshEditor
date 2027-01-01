#include "action/Animation.h"
#include "action/Io.h"
#include "action/Object.h"
#include "action/Scene.h"
#include "action/Selection.h"
#include "action/View.h"
#include "metal/AutoreleaseScope.h"

#include "Compress.h"

#include "FileDialog.h"
#include "MacPlatform.h"
#include "Paths.h"
#include "Profile.h"
#include "TransformMath.h"
#include "WorkspaceState.h"
#include "action/Errors.h"
#include "audio/AudioDevice.h"
#include "audio/AudioOutputConfig.h"
#include "audio/AudioUi.h"
#include "audio/ScenePlayback.h"
#include "editor/AudioIntegration.h"
#include "editor/Engine.h"
#include "gltf/GltfScene.h"
#include "graph/Cook.h"
#include "graph/ModelResults.h"
#include "graph/NodeEditor.h"
#include "image/ImageDecode.h"
#include "image/ImageEncode.h"
#include "mesh/MeshStore.h"
#include "metal/ImGuiRenderer.h"
#include "metal/MetalCpp.h"
#include "metal/RenderTarget.h"
#include "ml/Models.h"
#include "physics/PhysicsTypes.h"
#include "project/HistoryUi.h"
#include "project/Sessions.h"
#include "render/GpuBuffers.h"
#include "render/ObjectGeometry.h"
#include "render/Pipelines.h"
#include "render/RenderStores.h"
#include "render/SceneUpdates.h"
#include "render/Textures.h"
#include "scene/Entity.h"
#include "scene/SceneChanges.h"
#include "scene/SceneControlsUi.h"
#include "selection/SelectionGpu.h"
#include "selection/SelectionState.h"
#include "timeline/TimelineTheme.h"
#include "timeline/TimelineUi.h"
#include "ui/Context.h"
#include "ui/CtrlShortcut.h"
#include "ui/FieldEdit.h"
#include "ui/InterfaceTheme.h"
#include "ui/InterfaceUi.h"
#include "ui/MacBackend.h"
#include "ui/PanelUi.h"
#include "ui/ReportsUi.h"
#include "usd/SceneExport.h"
#include "usd/SceneImport.h"
#include "viewport/FrameState.h"
#include "viewport/MaterialPreview.h"
#include "viewport/Products.h"
#include "viewport/RenderExtent.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/Viewport.h"
#include "viewport/ViewportComponents.h"
#include "viewport/ViewportConsumerFence.h"
#include "viewport/ViewportIcons.h"
#include "viewport/ViewportUi.h"

#include "implot.h"
#include "imspinner_demo.h"

#include <charconv>
#include <print>

using std::ranges::any_of, std::ranges::all_of;

namespace fs = std::filesystem;

namespace {
using SteadyClock = std::chrono::steady_clock;
double ElapsedMs(SteadyClock::time_point begin) { return std::chrono::duration<double, std::milli>(SteadyClock::now() - begin).count(); }

// Return the frame serial or zero if every drawable is in flight.
uint64_t RenderAndPresentFrame(const mtl::Context &ctx, mtl::ImGuiRenderer &ui, CA::MetalLayer *layer, ImDrawData *draw_data) {
    const mtl::AutoreleaseScope native_scope;
    const profile::CpuScope scope{"ImGuiRenderSubmit"};
    auto *drawable = layer->nextDrawable();
    if (!drawable) return 0u;

    const std::array colors{mtl::ClearColor(drawable->texture(), {0.45, 0.55, 0.60, 1.0})};
    const auto pass = mtl::MakePassDescriptor(colors);
    auto command = ctx.Begin();
    {
        mtl::PassChain chain{command};
        ui.Render(draw_data, chain.BeginRender(pass.get(), "ImGui"));
    }
    const profile::CpuScope present_scope{"Present"};
    command.Present(drawable);
    return ctx.Commit(std::move(command));
}

using namespace ImGui;

void InitFonts(float scale = 1.f) {
    constexpr float FontAtlasScale = 2;
    const auto fonts = Paths::Res() / "fonts";
    auto &io = GetIO();
    ImFontConfig inter;
    inter.GlyphOffset.y = -FontAtlasScale; // Center Inter's capital letters in the line box.
    io.Fonts->AddFontFromFileTTF((fonts / "Inter-Regular.ttf").c_str(), 15 * FontAtlasScale, &inter);
    io.Fonts->AddFontFromFileTTF((fonts / "JetBrainsMono-Regular.ttf").c_str(), 17 * FontAtlasScale);
    io.FontGlobalScale = scale / FontAtlasScale;
}

} // namespace

namespace {
struct Sample {
    std::string Label;
    fs::path Path;
    std::set<std::string> Extensions;
};

struct SampleTree {
    std::map<std::string, SampleTree> Children;
    std::vector<Sample> Files;
};

std::set<std::string> ReadExtensionsUsed(const fs::path &path) {
    std::ifstream f{path, std::ios::binary};
    if (!f) return {};
    const std::string json = [&] {
        if (path.extension() != ".glb") return std::string{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
        // GLB stores JSON after a 12-byte file header and an 8-byte chunk header containing length and type.
        char header[20];
        if (!f.read(header, sizeof(header)) || std::memcmp(header, "glTF", 4) != 0) return std::string{};
        uint32_t chunk_len{}, chunk_type{};
        std::memcpy(&chunk_len, header + 12, 4);
        std::memcpy(&chunk_type, header + 16, 4);
        if (chunk_type != 0x4E4F534A /* 'JSON' */) return std::string{};
        std::string s(chunk_len, '\0');
        f.read(s.data(), chunk_len);
        return s;
    }();
    const auto key_pos = json.find("\"extensionsUsed\"");
    if (key_pos == std::string::npos) return {};
    const auto open = json.find('[', key_pos);
    if (open == std::string::npos) return {};
    const auto close = json.find(']', open);
    if (close == std::string::npos) return {};
    std::set<std::string> result;
    for (auto i = open + 1; i < close;) {
        const auto str_open = json.find('"', i);
        if (str_open == std::string::npos || str_open >= close) break;
        const auto str_close = json.find('"', str_open + 1);
        if (str_close == std::string::npos || str_close >= close) break;
        result.insert(json.substr(str_open + 1, str_close - str_open - 1));
        i = str_close + 1;
    }
    return result;
}

// Preserve duplicate file stems across variant directories.
std::vector<Sample> CollectSamples(const fs::path &root) {
    if (!fs::is_directory(root)) return {};
    std::vector<Sample> samples;
    for (const auto &entry : fs::recursive_directory_iterator(root)) {
        const auto ext = entry.path().extension();
        const bool gltf = ext == ".glb" || ext == ".gltf";
        const bool usd = std::ranges::contains(usd::StageExtensions, ext.string());
        if (entry.is_regular_file() && (gltf || usd)) {
            samples.emplace_back(entry.path().filename().string(), entry.path(), gltf ? ReadExtensionsUsed(entry.path()) : std::set<std::string>{});
        }
    }
    std::ranges::sort(samples, [](const auto &a, const auto &b) { return a.Path < b.Path; });
    return samples;
}

// Collapse single-child directories and single files named after their directory.
// Preserve directories with multiple format variants.
SampleTree BuildSampleTree(const fs::path &root) {
    SampleTree tree;
    for (auto &s : CollectSamples(root)) {
        auto *node = &tree;
        for (const auto &c : s.Path.lexically_relative(root).parent_path()) {
            node = &node->Children[c.string()];
        }
        node->Files.emplace_back(std::move(s));
    }
    const auto flatten_named = [](this auto &&self, SampleTree &n) -> void {
        for (auto it = n.Children.begin(); it != n.Children.end();) {
            self(it->second);
            auto &child = it->second;
            if (child.Children.empty() && child.Files.size() == 1 && it->first == child.Files.front().Path.stem().string()) {
                n.Files.emplace_back(std::move(child.Files.front()));
                it = n.Children.erase(it);
            } else {
                ++it;
            }
        }
    };
    const auto merge_sole_child = [](this auto &&self, SampleTree &n) -> void {
        for (auto &[_, child] : n.Children) self(child);
        while (n.Files.empty() && n.Children.size() == 1) {
            auto child = std::move(n.Children.begin()->second);
            n.Children = std::move(child.Children);
            n.Files = std::move(child.Files);
        }
    };
    merge_sole_child(tree);
    flatten_named(tree);
    return tree;
}

// Scan File menu samples once at startup on a worker thread.
struct SampleTrees {
    SampleTree Examples, Benchmarks, SampleAssets, Physics, PhysicalAudio, UsdAssets, UsdMuseum, MaterialX;
    std::set<std::string> SampleAssetsExtensions;
};

SampleTrees BuildSampleTrees() {
    SampleTrees t{
        .Examples = BuildSampleTree(Paths::Res() / "examples"),
        .Benchmarks = BuildSampleTree(Paths::Res() / "benchmarks"),
#ifdef GLTF_SAMPLE_ASSETS_DIR
        .SampleAssets = BuildSampleTree(fs::path{GLTF_SAMPLE_ASSETS_DIR} / "Models"),
#endif
#ifdef GLTF_PHYSICS_DIR
        .Physics = BuildSampleTree(GLTF_PHYSICS_DIR),
#endif
#ifdef GLTF_PHYSICAL_AUDIO_DIR
        .PhysicalAudio = BuildSampleTree(GLTF_PHYSICAL_AUDIO_DIR),
#endif
#ifdef USD_ASSETS_DIR
        .UsdAssets = BuildSampleTree(USD_ASSETS_DIR),
#endif
#ifdef USD_MUSEUM_DIR
        .UsdMuseum = BuildSampleTree(USD_MUSEUM_DIR),
#endif
        .MaterialX = BuildSampleTree(Paths::Res() / "materialx"),
    };
#ifdef GLTF_SAMPLE_ASSETS_DIR
    [&](this auto &&self, const SampleTree &n) -> void {
        for (const auto &f : n.Files) t.SampleAssetsExtensions.insert_range(f.Extensions);
        for (const auto &[_, c] : n.Children) self(c);
    }(t.SampleAssets);
#endif
    return t;
}

std::future<SampleTrees> SampleTreesFuture;

using project::Session;

// Apply pending view changes before the next action reads or overrides them.
void Perform(state::Registry &r, auto action) {
    action::Post(std::move(action));
    Session(r).ApplySteps();
}

void QuiesceScene(state::Registry &r) {
    WaitForRender(r);
    const auto &playback = r.get<const TimelinePlayback>(state::Document);
    if (playback.Playing) Perform(r, action::timeline::TogglePlay{playback.CurrentFrame});
}

constexpr std::string_view ProjectExt{".project"}, ActionsExt{".actions"};
fs::path HeadlessDirectory;
#ifdef VALIDATE_ACTIONS
// Use the headless ImGui renderer for validation captures.
mtl::ImGuiRenderer *HeadlessValidationRenderer{};
#endif
[[maybe_unused]] uint64_t RestoreGeneration{};
fs::path CachedWorkspacePath;
std::vector<std::byte> CachedWorkspaceBytes;

workspace::State CaptureWorkspace(state::Registry &r) {
    return workspace::Capture(r, r.Resources.get<const PanelsState>());
}

bool SaveWorkspace(state::Registry &r, bool force = true) {
    if (Paths::Project().empty()) return true;
    const auto path = Paths::Project() / workspace::FileName;
    auto bytes = workspace::Serialize(CaptureWorkspace(r));
    if (!force && path == CachedWorkspacePath && bytes == CachedWorkspaceBytes) return true;
    if (!workspace::Save(path, bytes)) {
        action::Fail(r, "Failed to save workspace state.");
        return false;
    }
    CachedWorkspacePath = path;
    CachedWorkspaceBytes = std::move(bytes);
    return true;
}

bool UiGestureSettled(const ImGuiWindow *frame_focus) {
    // Dock decorations can lag focus changes by a frame, including when ImGui restores focus after a popup closes.
    const auto *focus = GImGui->NavWindow;
    if (focus != frame_focus || (focus && !focus->Active) || GImGui->ActiveId || GImGui->ActiveIdPreviousFrame || !GImGui->OpenPopupStack.empty() || GImGui->MovingWindow || GImGui->DragDropActive) return false;
    const auto &io = GetIO();
    for (int button = 0; button < ImGuiMouseButton_COUNT; ++button) {
        if (io.MouseDown[button] || io.MouseReleased[button]) return false;
    }
    return true;
}

fs::path NewWorkingDirectory() {
    if (HeadlessDirectory.empty()) return project::ReserveRestoreSession();
    File::TemporaryDirectory directory{HeadlessDirectory};
    return std::exchange(directory.Path, {});
}

// Document identities can be reused in another project. Keep only the layout and
// panel visibility unless the incoming workspace supplies its own settings.
bool SwitchProject(state::Registry &r, auto load, const fs::path &workspaceFile = {}) {
    auto &panels = r.Resources.get<PanelsState>();
    auto previous = std::exchange(panels, {});
    if (!load()) {
        panels = std::move(previous);
        return false;
    }
    SetPanelVisibility(panels, GetPanelVisibility(previous));
    panels.LayoutLoaded = previous.LayoutLoaded;
    // The last submitted frame may still sample the old node preview.
    panels.Nodes.NodeImage = std::move(previous.Nodes.NodeImage);
    if (GetCurrentContext()) {
        ClearActiveID();
        ui::Context::Current() = {};
    }
    const auto stored = workspaceFile.empty() ? workspace::Deserialize(Session(r).RestoredWorkspace) : workspace::Load(workspaceFile);
    if (stored) workspace::Apply(r, panels, *stored);
    ++RestoreGeneration;
    return true;
}

bool NewScene(state::Registry &r, bool empty) {
    if (!SaveWorkspace(r)) return false;
    const auto dir = NewWorkingDirectory();
    if (dir.empty() || !SwitchProject(r, [&] { return Session(r).New(dir, empty); })) return false;
    Paths::SetProject(dir);
    return true;
}

struct RestoreTimings {
    double ResetMs{}, RestoreMs{}, RenderMs{}, CaptureMs{};
};

bool OpenProjectDir(state::Registry &r, const fs::path &working_dir, const fs::path &saved = {}) {
    auto &session = Session(r);
    if (session.History.Present && (!SaveWorkspace(r) || !session.Save())) return false;
    WaitForRender(r);
    const auto old_dir = Paths::Project(); // NOLINT(performance-unnecessary-copy-initialization) SetProject replaces the referenced path.
    Paths::SetProject(working_dir);
    const auto workspaceFile = saved.empty() ? working_dir / workspace::FileName : fs::path{};
    if (SwitchProject(r, [&] { return session.Open(working_dir, saved); }, workspaceFile)) return true;
    Paths::SetProject(old_dir);
    return false;
}

void FailOpen(state::Registry &r, const fs::path &path) {
    action::FailDocument(r, std::format("Failed to open project '{}'. The current document stays open.", path.string()));
}

bool OpenProjectFile(state::Registry &r, const fs::path &path) {
    std::error_code ec;
    const bool directory = fs::is_directory(path, ec);
    if (directory && HeadlessDirectory.empty()) {
        if (OpenProjectDir(r, path / "working", path / "Saved.project")) return true;
        FailOpen(r, path);
        return false;
    }
    const auto working = NewWorkingDirectory();
    if (working.empty()) return false;
    bool copied;
    File::DirectoryLock source_lock;
    if (directory) {
        source_lock = File::DirectoryLock{path / "working"};
        if (source_lock) fs::copy(path / "working", working, fs::copy_options::recursive, ec);
        copied = source_lock && !ec;
    } else {
        copied = Decompress(path, working);
        if (copied && path.extension() == ActionsExt) {
            const auto workspace_bytes = ReadArchiveMetadata(path);
            copied = workspace_bytes && workspace::Deserialize(*workspace_bytes) && workspace::Save(working / workspace::FileName, *workspace_bytes);
        }
    }
    if (!copied || !OpenProjectDir(r, working, directory ? path / "Saved.project" : fs::path{})) {
        if (Paths::Project() != working) fs::remove_all(working, ec);
        FailOpen(r, path);
        return false;
    }
    if (directory) Session(r).SavedPath.clear();
    return true;
}

using project::Command, project::HistoryStep;

bool IsProjectPath(const fs::path &path) {
    std::error_code ec;
    const auto ext = path.extension();
    return fs::is_directory(path, ec) || ext == ProjectExt || ext == ActionsExt;
}

void RequestSave(state::Registry &r, Command::Kind kind) {
    const auto &saved = Session(r).SavedPath;
    if (kind == Command::Save && !saved.empty()) return Session(r).Request(kind);
    FileDialog::ShowSave(nullptr, saved.empty() ? fs::path{"Untitled"} : saved.parent_path(), [&r](const fs::path &directory) {
        Session(r).Request(Command::SaveAs, directory);
    });
}

void ApplyProjectCommand(state::Registry &r, const Command &command, bool &validation_requested, MacPlatform::Window &window) {
    auto &session = Session(r);
    const auto &path = command.Path;
    switch (command.Operation) {
        case Command::New:
        case Command::NewEmpty: NewScene(r, command.Operation == Command::NewEmpty); break;
        case Command::Open: OpenProjectFile(r, path); break;
        case Command::Restore:
            if (!OpenProjectDir(r, path)) FailOpen(r, path);
            break;
        case Command::Save: {
            const auto &saved = session.SavedPath;
            const auto form = saved.extension() == ActionsExt ? project::ArchiveForm::Actions : project::ArchiveForm::Project;
            if (!SaveWorkspace(r) || !session.SaveArchive(saved, form, CachedWorkspaceBytes)) action::FailDocument(r, std::format("Failed to save project '{}'. The file is unchanged.", saved.string()));
            break;
        }
        case Command::SaveAs:
            if (SaveWorkspace(r) && session.SaveAs(path, CachedWorkspaceBytes)) Paths::SetProject(session.History.Dir);
            else action::FailDocument(r, std::format("Failed to save project '{}'. The open project is unchanged.", path.string()));
            break;
        case Command::Revert: SwitchProject(r, [&] { return session.RevertSaved(); }); break;
        case Command::ClearHistory:
            if (SaveWorkspace(r)) session.ClearHistory();
            break;
        case Command::ValidateHistory: validation_requested = true; break;
        case Command::WriteProducts:
            if (command.Products && r.valid(command.Viewport)) {
                auto result = WriteProducts(r, command.Viewport, *command.Products, [&](const auto &title) { return window.RenderProgress(title); });
                window.RenderProgress({});
                if (!result) action::Fail(r, result.error());
            }
            break;
    }
}

void BuildDefaultDockLayout(const PanelsState &panels, ImGuiID dockspace_id) {
    auto controls_node_id = DockBuilderSplitNode(dockspace_id, ImGuiDir_Left, 0.3f, nullptr, &dockspace_id);
    auto extra_node_id = DockBuilderSplitNode(controls_node_id, ImGuiDir_Down, 0.4f, nullptr, &controls_node_id);
    const auto properties_node_id = DockBuilderSplitNode(controls_node_id, ImGuiDir_Down, 0.6f, nullptr, &controls_node_id);
    const auto info_node_id = DockBuilderSplitNode(extra_node_id, ImGuiDir_Down, 0.25f, nullptr, &extra_node_id);
    auto nodes_node_id = DockBuilderSplitNode(dockspace_id, ImGuiDir_Down, 0.3f, nullptr, &dockspace_id);
    const auto timeline_node_id = DockBuilderSplitNode(nodes_node_id, ImGuiDir_Down, 0.35f, nullptr, &nodes_node_id);
    for (const Panel *panel : std::array<const Panel *, 6>{&panels.History, &panels.Style, &panels.Debug, &panels.ImGuiDemo, &panels.ImSpinnerDemo, &panels.ImPlotDemo}) DockBuilderDockWindow(panel->Name, extra_node_id);
    DockBuilderDockWindow(panels.SceneControls.Name, controls_node_id);
    DockBuilderDockWindow(panels.Timeline.Name, timeline_node_id);
    DockBuilderDockWindow(panels.Nodes.Name, nodes_node_id);
    DockBuilderDockWindow(panels.Properties.Name, properties_node_id);
    DockBuilderDockWindow(panels.Info.Name, info_node_id);
    DockBuilderGetNode(extra_node_id)->SelectedTabId = ImHashStr(panels.History.Name);
}

void RenderDebugPanel(state::Registry &r, CA::MetalLayer *layer, const PanelsState &panels) {
    ui::DrawPanel(panels.Debug, [&] {
        const auto &io = GetIO();
        const auto &ctx = r.Resources.get<const mtl::Context>();
        if (BeginTabBar("Debug")) {
            if (BeginTabItem("ImGui")) {
                Text("Dear ImGui %s (%d)", IMGUI_VERSION, IMGUI_VERSION_NUM);
                Text("Application average %.3f ms/frame (%.1f FPS)", 1000.0f / io.Framerate, io.Framerate);
                Text("%d vertices, %d indices (%d triangles)", io.MetricsRenderVertices, io.MetricsRenderIndices, io.MetricsRenderIndices / 3);
                const auto &g = *GImGui;
                Text("%d visible windows, %d current allocations", io.MetricsRenderWindows, g.DebugAllocInfo.TotalAllocCount - g.DebugAllocInfo.TotalFreeCount);
                Separator();
                Text("See [Panels->%s] for more details.", panels.ImGuiDemo.Name);
                EndTabItem();
            }
            if (BeginTabItem("Metal")) {
                SeparatorText("Device");
                Text("Name: %s", ctx.Device->name()->utf8String());
                Text("Unified memory: %s", ctx.Device->hasUnifiedMemory() ? "yes" : "no");
                Text("Argument buffer tier: %ld", long(ctx.Device->argumentBuffersSupport()) + 1);
                Text("BC texture compression: %s", ctx.Device->supportsBCTextureCompression() ? "yes" : "no");
                Text("Max buffer length: %llu MB", (unsigned long long)(ctx.Device->maxBufferLength() / (1024 * 1024)));
                if (layer) {
                    SeparatorText("Window surface");
                    const auto drawable_size = layer->drawableSize();
                    Text("Drawable: %.0fx%.0f", drawable_size.width, drawable_size.height);
                    Text("Display sync: %s", layer->displaySyncEnabled() ? "on" : "off");
                }
                EndTabItem();
            }
            if (BeginTabItem("Engine")) {
                if (Button("Recompile shaders")) action::Post(action::view::RecompileShaders{});
                SeparatorText("Buffer memory");
                TextUnformatted(DebugBufferHeapUsage(r).c_str());
                EndTabItem();
            }
            if (BeginTabItem("Audio")) {
                DrawAudioDebug(r);
                EndTabItem();
            }
            EndTabBar();
        }
    });
}

void DrawStylePanel(state::Registry &r, const Panel &panel) {
    ui::DrawPanel(panel, [&] {
        if (!BeginTabBar("Style")) return;
        const auto tab = [&](const char *name, auto draw) {
            if (!BeginTabItem(name)) return;
            draw(r);
            EndTabItem();
        };
        tab("Viewport", DrawViewportStyle);
        tab("Nodes", graph::DrawNodeStyle);
        tab("Timeline", DrawTimelineStyle);
        tab("Interface", ui::DrawInterfaceStyle);
        EndTabBar();
    });
}

// Append the unit to the shortest representation, omitting decimals for whole numbers.
void FormatBound(std::span<char> out, double value, FieldUnit unit) {
    snprintf(out.data(), out.size(), value == std::floor(value) ? "%.0f%s" : "%g%s", value, UnitSymbol(unit).data());
}

void DrawFieldTypeLine(const char *type, const FieldSpec *spec) {
    if (!spec || !spec->Bounded()) {
        Text("Type: %s", type);
        return;
    }
    const bool radians = spec->Unit == FieldUnit::Radians;
    const auto bound = [radians](double value) { return radians ? double(numeric::Degrees(float(value))) : value; };
    char lo[32] = "-inf", hi[32] = "inf";
    if (spec->HasMin()) FormatBound(lo, bound(spec->Min), spec->Unit);
    if (spec->HasMax()) FormatBound(hi, bound(spec->Max), spec->Unit);
    Text("Type: %s | Range: %c%s, %s%c", type, spec->HasMin() ? '[' : '(', lo, hi, spec->HasMax() ? ']' : ')');
}

// Draw last to report the current frame's hovered item.
void DrawInfoPanel(state::Registry &r, Panel &panel) {
    const auto info = std::exchange(ui::Hovered, {});
    ui::DrawPanel(panel, [&] {
        if (!info.Label) {
            TextDisabled("Hover a field for its description.");
        } else {
            TextUnformatted(info.Label);
            if (info.Path) TextDisabled("%s", info.Path);
            if (info.Type) DrawFieldTypeLine(info.Type, info.Spec);
            if (info.Help) TextWrapped("%s%s", info.Help, std::string_view{info.Help}.ends_with('.') ? "" : ".");
            if (info.Status) TextUnformatted(info.Status);
            if (info.Selection && SelectedIn(r).size() > 1) TextUnformatted("Alt applies the edit to every selected object");
            if (info.Key && info.Key->HasChannel) {
                Text("%s%s", info.Key->KeyAtFrame ? "Keyed on this frame" : "Animated", info.Key->Changed ? ", changed since the key" : "");
            }
        }
    });
}

// Keep the ImGui ID stable across viewport renames.
std::string ViewportPanelName(const state::Registry &r, state::Entity viewport) {
    return std::format("{}###Viewport{}", GetName(r, viewport), state::Index(viewport));
}

// Activate the hovered viewport only when gestures, buttons and popups are idle.
void FollowHoveredViewport(const state::Registry &r) {
    const auto &frame = ui::Context::Current().Pointer;
    if (frame.MeshDrag || frame.BoxDrag || frame.Gizmo.IsUsing()) return;
    if (IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel)) return;
    const auto &io = GetIO();
    for (int button = 0; button < ImGuiMouseButton_COUNT; ++button) {
        if (io.MouseDown[button] || io.MouseReleased[button]) return;
    }
    const auto *hovered = GImGui->HoveredWindow;
    if (!hovered) return;
    const auto viewports = r.view<const Viewport>();
    const auto it = std::ranges::find(viewports, hovered->RootWindow->ID, [&](state::Entity viewport) { return ImHashStr(ViewportPanelName(r, viewport).c_str()); });
    if (it != viewports.end() && r.get<const WorkspaceFocus>(state::Document).Viewport != *it) action::Post(action::view::FocusViewport{*it});
}

struct OpenPanel {
    state::Entity Entity;
    uvec2 Extent;
};

#ifdef DEBUG_BUILD

// Include vertices, indices and draw commands when comparing UI frames.
uint64_t DrawDataHash(const ImDrawData *draw_data) {
    uint64_t hash = 0;
    const auto mix = [&](const void *data, size_t bytes) { hash = hash * 0x9E3779B97F4A7C15ull + std::hash<std::string_view>{}({static_cast<const char *>(data), bytes}); };
    for (const auto *list : draw_data->CmdLists) {
        mix(list->VtxBuffer.Data, size_t(list->VtxBuffer.Size) * sizeof(ImDrawVert));
        mix(list->IdxBuffer.Data, size_t(list->IdxBuffer.Size) * sizeof(ImDrawIdx));
        for (const auto &cmd : list->CmdBuffer) {
            mix(&cmd.ClipRect, sizeof(cmd.ClipRect));
            mix(&cmd.ElemCount, sizeof(cmd.ElemCount));
            mix(&cmd.TexRef, sizeof(cmd.TexRef));
        }
    }
    return hash;
}

void WriteValidationProject(const store::History &history, std::span<const std::byte> workspace) {
    const auto path = fs::temp_directory_path() / "MeshEditor-validation.actions";
    if (project::WriteActionsArchive(history, path, workspace)) std::println(stderr, "[validation] wrote action replay archive to {}", path.string());
}

fs::path WriteValidationImage(const mtl::Context &ctx, std::string_view name, const mtl::Texture &image) {
    auto rgba = ReadbackImageRgba8(ctx, image, 0, 0, image.Extent);
    for (size_t i = 0; i < rgba.size(); i += 4) std::swap(rgba[i], rgba[i + 2]);
    const auto encoded = EncodeImagePngRgba8(rgba, image.Extent.Width, image.Extent.Height, name);
    if (!encoded) return {};
    const auto path = fs::temp_directory_path() / std::format("MeshEditor-validation-{}.png", name);
    std::ofstream out{path, std::ios::binary};
    out.write(reinterpret_cast<const char *>(encoded->data()), std::streamsize(encoded->size()));
    return out ? path : fs::path{};
}

void RenderAppImage(const mtl::Context &ctx, mtl::ImGuiRenderer &ui, ImDrawData *draw_data, mtl::Texture &image) {
    const mtl::AutoreleaseScope native_scope;
    const mtl::Extent2D extent{
        uint32_t(std::ceil(draw_data->DisplaySize.x * draw_data->FramebufferScale.x)),
        uint32_t(std::ceil(draw_data->DisplaySize.y * draw_data->FramebufferScale.y)),
    };
    if (!image || image.Extent != extent) {
        image = mtl::CreateTexture2D(
            ctx, mtl::Format::Color, extent,
            MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead, 1, MTL::StorageModePrivate
        );
    }
    const std::array colors{mtl::ClearColor(*image, {0.45, 0.55, 0.60, 1.0})};
    const auto pass = mtl::MakePassDescriptor(colors);
    auto command = ctx.Begin();
    {
        mtl::PassChain chain{command};
        ui.Render(draw_data, chain.BeginRender(pass.get(), "ValidationApp"));
    }
    if (const auto completion = ctx.Run(std::move(command)); !completion.Error.empty()) {
        std::println(stderr, "[validation] app render failed: {}", completion.Error);
        std::abort();
    }
}

// Share the live font atlas and renderer with the offscreen context.
struct ValidationUi {
    ui::Context Inputs;
    ImGuiContext *LiveImGui{ImGui::GetCurrentContext()}, *Gui{};
    ImPlotContext *LiveImPlot{ImPlot::GetCurrentContext()}, *Plot{};

    ValidationUi() {
        auto *fonts = LiveImGui ? GetIO().Fonts : nullptr;
        const auto font_scale = LiveImGui ? GetIO().FontGlobalScale : 1.f;
        Gui = ui::CreateContext(Inputs, fonts);
        Plot = ImPlot::CreateContext(); // NOLINT(cppcoreguidelines-prefer-member-initializer) Created under the current ImGui context.
        ImPlot::SetCurrentContext(Plot);
        auto &io = GetIO();
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
        io.BackendFlags |= mtl::ImGuiRenderer::BackendFlags;
        io.FontGlobalScale = font_scale;
        ui::StyleColors();
    }
    void ActivateLive() const {
        ImGui::SetCurrentContext(LiveImGui);
        ImPlot::SetCurrentContext(LiveImPlot);
    }
    ~ValidationUi() {
        ImGui::SetCurrentContext(Gui);
        ImPlot::SetCurrentContext(Plot);
        ImPlot::DestroyContext(Plot);
        ImGui::DestroyContext(Gui);
        ActivateLive();
    }
};

#endif

void DrawMainMenuBar(state::Registry &r, PanelsState &panels) {
    if (BeginMainMenuBar()) {
        if (BeginMenu("File")) {
            if (BeginMenu("New")) {
                if (MenuItem("Default")) Session(r).Request(Command::New);
                if (MenuItem("Empty")) Session(r).Request(Command::NewEmpty);
                EndMenu();
            }
            if (MenuItem("Open")) {
                FileDialog::ShowOpen("project;actions", [&r](const fs::path &path) { Session(r).Request(Command::Open, path); }, /*directories=*/true);
            }
            if (MenuItem("Save", "Cmd+S")) RequestSave(r, Command::Save);
            if (MenuItem("Save as...", "Cmd+Shift+S")) RequestSave(r, Command::SaveAs);
            if (MenuItem("Revert to Saved", nullptr, false, !Session(r).SavedPath.empty())) Session(r).Request(Command::Revert);
            if (BeginMenu("Restore")) {
                const auto sessions = project::ListRestoreSessions();
                for (const auto &session : sessions) {
                    const std::time_t t = session.UnixSeconds;
                    char date[32];
                    std::strftime(date, sizeof date, "%Y-%m-%d %H:%M:%S", std::localtime(&t));
                    const auto label = std::format("{} ({})", date, session.Path.filename().string());
                    if (MenuItem(label.c_str())) Session(r).Request(Command::Restore, session.Path);
                }
                EndMenu();
            }
            const auto import_dialog = [](const char *extensions, bool splats = false) {
                FileDialog::ShowOpen(extensions, [splats](const fs::path &path) { action::Emit(action::io::Load{.Path = path, .Splats = splats}); });
            };
            if (BeginMenu("Import")) {
                if (MenuItem("glTF 2.0 (.glb/.gltf)")) import_dialog("gltf;glb");
                if (MenuItem("USD (.usd/.usda/.usdc/.usdz)")) import_dialog("usd;usda;usdc;usdz");
                if (MenuItem("OpenVDB (.vdb)")) import_dialog("vdb");
                if (MenuItem("Wavefront (.obj)")) import_dialog("obj");
                if (MenuItem("Stanford PLY (.ply)")) import_dialog("ply");
                if (MenuItem("MaterialX (.mtlx)")) import_dialog("mtlx");
                if (ml::ModelNodesBuilt && MenuItem("Mesh from image", nullptr, false, ml::Installed("image2mesh"))) {
                    import_dialog(ImageFileExtensions);
                }
                if (ml::ModelNodesBuilt && MenuItem("Splats from image", nullptr, false, ml::Installed("image2splats"))) {
                    import_dialog(ImageFileExtensions, true);
                }
                if (MenuItem("RealImpact")) {
                    FileDialog::ShowPickFolder([](const fs::path &path) { action::Emit(action::io::LoadRealImpact{.Path = path}); });
                }
                EndMenu();
            }
            const auto render_tree = [&](this auto &&self, const SampleTree &n, const auto &passes) -> void {
                const auto has_visible = [&](this auto &&rec, const SampleTree &m) -> bool {
                    return any_of(m.Files, passes) || any_of(m.Children, [&](const auto &c) { return rec(c.second); });
                };
                struct Item {
                    const std::string *Name;
                    const SampleTree *Child;
                    const Sample *File;
                };
                std::vector<Item> items;
                items.reserve(n.Children.size() + n.Files.size());
                for (const auto &[name, c] : n.Children) items.emplace_back(&name, &c, nullptr);
                for (const auto &f : n.Files) items.emplace_back(&f.Label, nullptr, &f);
                std::ranges::sort(items, {}, [](const Item &it) { return *it.Name; });
                for (const auto &it : items) {
                    if (it.Child) {
                        if (!has_visible(*it.Child)) continue;
                        if (BeginMenu(it.Name->c_str())) {
                            self(*it.Child, passes);
                            EndMenu();
                        }
                    } else {
                        if (!passes(*it.File)) continue;
                        if (MenuItem(it.File->Label.c_str())) action::Emit(action::io::Load{.Path = it.File->Path});
                    }
                }
            };
            const auto render_submenu = [&](const char *label, const SampleTree &tree) {
                if (tree.Children.empty() && tree.Files.empty()) return;
                if (BeginMenu(label)) {
                    render_tree(tree, [](const Sample &) { return true; });
                    EndMenu();
                }
            };
            static std::optional<SampleTrees> trees;
            if (!trees && SampleTreesFuture.valid() && SampleTreesFuture.wait_for(std::chrono::seconds{0}) == std::future_status::ready) trees = SampleTreesFuture.get();
            if (trees) {
                render_submenu("Examples", trees->Examples);
                render_submenu("Benchmarks", trees->Benchmarks);
                if (!trees->SampleAssets.Files.empty() || !trees->SampleAssets.Children.empty()) {
                    if (BeginMenu("glTF Samples")) {
                        auto &sample_assets_filter = ui::Context::Current().SampleAssetsFilter;
                        if (BeginMenu("Filter extensions")) {
                            PushItemFlag(ImGuiItemFlags_AutoClosePopups, false);
                            for (const auto &ext : trees->SampleAssetsExtensions) {
                                const bool checked = sample_assets_filter.contains(ext);
                                if (MenuItem(ext.c_str(), nullptr, checked)) {
                                    if (checked) sample_assets_filter.erase(ext);
                                    else sample_assets_filter.insert(ext);
                                }
                            }
                            PopItemFlag();
                            EndMenu();
                        }
                        render_tree(trees->SampleAssets, [&](const Sample &f) { return all_of(sample_assets_filter, [&](const auto &e) { return f.Extensions.contains(e); }); });
                        EndMenu();
                    }
                }
                render_submenu("glTF_Physics Samples", trees->Physics);
                render_submenu("glTF_PhysicalAudio Samples", trees->PhysicalAudio);
                render_submenu("USD Samples", trees->UsdAssets);
                render_submenu("USD Museum Samples", trees->UsdMuseum);
                render_submenu("MaterialX Samples", trees->MaterialX);
            }
            if (MenuItem("Save glTF", nullptr)) {
                FileDialog::ShowSave("gltf;glb", "scene.gltf", [](const fs::path &path) { action::Emit(action::io::SaveGltf{.Path = path}); });
            }
            const auto save_usd = [](uint32_t samples) {
                FileDialog::ShowSaveUsd([samples](const fs::path &path, uint32_t preview_size) { action::Emit(action::io::SaveUsd{.Path = path, .SamplesPerFrame = samples, .PreviewSize = preview_size}); });
            };
            if (TimeDependentMeshes(r).empty()) {
                if (MenuItem("Save USD", nullptr)) save_usd(1);
            } else if (BeginMenu("Save USD")) {
                const auto &range = r.get<const TimelineRange>(state::Document);
                Text("Frames %d to %d at %g fps", range.StartFrame, range.EndFrame, range.Fps);
                TextDisabled("Baked motion can differ between samples.");
                SeparatorText("Geometry samples per frame");
                for (const auto count : {1u, 2u, 4u, 8u})
                    if (MenuItem(std::format("{}  ({} samples/s)", count, count * range.Fps).c_str())) save_usd(count);
                EndMenu();
            }
            EndMenu();
        }
        if (BeginMenu("Edit")) {
            auto &session = Session(r);
            if (MenuItem("Undo", "Cmd+Z", false, session.CanStep(HistoryStep::Undo))) session.Request(HistoryStep::Undo);
            if (MenuItem("Redo", "Cmd+Shift+Z", false, session.CanStep(HistoryStep::Redo))) session.Request(HistoryStep::Redo);
            EndMenu();
        }
        if (BeginMenu("Panels")) {
            for (const auto *panel : AllPanels(panels))
                if (MenuItem(panel->Name, nullptr, panel->Visible)) action::Post(action::view::SetPanelVisible{panel->Name, !panel->Visible});
            Separator();
            for (const auto viewport : r.view<const Viewport>()) {
                if (bool open = r.get<const ViewportPanel>(viewport).Open; MenuItem(ViewportPanelName(r, viewport).c_str(), nullptr, &open)) {
                    action::Post(action::view::SetViewportOpen{viewport, open});
                }
            }
            if (MenuItem("New Viewport")) action::Emit(action::view::AddViewport{});
            EndMenu();
        }
        if (graph::ComputingModelResults(r)) {
            Separator();
            TextDisabled("Model running");
        }
        EndMainMenuBar();
    }
}

void HandleEditorShortcuts(state::Registry &r) {
    if (GetIO().WantTextInput) return;
    auto &session = Session(r);
    constexpr auto repeat = ImGuiInputFlags_RouteGlobal | ImGuiInputFlags_Repeat;
    if (CtrlShortcut(ImGuiMod_Ctrl | ImGuiKey_Z, repeat)) session.Request(HistoryStep::Undo);
    if (CtrlShortcut(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_Z, repeat)) session.Request(HistoryStep::Redo);
    if (CtrlShortcut(ImGuiMod_Ctrl | ImGuiKey_S, ImGuiInputFlags_RouteGlobal)) RequestSave(r, Command::Save);
    if (CtrlShortcut(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_S, ImGuiInputFlags_RouteGlobal)) RequestSave(r, Command::SaveAs);
    HandleTimelineShortcuts(r.get<const TimelinePlayback>(state::Document));
}

constexpr const char *ViewportPanels{"Viewports"};

// Return visible viewports in entity index order.
std::vector<OpenPanel> BeginEditorFrame(state::Registry &r, CA::MetalLayer *layer, bool interactive) {
    auto &panels = r.Resources.get<PanelsState>();
    const auto dockspace_id = DockSpaceOverViewport(0, nullptr, ImGuiDockNodeFlags_PassthruCentralNode | ImGuiDockNodeFlags_AutoHideTabBar);
    if (!panels.LayoutLoaded) {
        BuildDefaultDockLayout(panels, dockspace_id);
        panels.LayoutLoaded = true;
    }
    DrawMainMenuBar(r, panels);
    if (interactive) HandleEditorShortcuts(r);
    RenderDebugPanel(r, layer, panels);
    project::DrawHistoryPanel(Session(r), panels.History, interactive);
    DrawStylePanel(r, panels.Style);
    ui::DrawPanel(panels.ImGuiDemo, ImGui::ShowDemoWindow);
    ui::DrawPanel(panels.ImSpinnerDemo, [] { ImSpinner::demoSpinners(); });
    ui::DrawPanel(panels.ImPlotDemo, ImPlot::ShowDemoWindow);
    ui::DrawPanel(panels.SceneControls, [&] { RenderControls(r); });
    CollectionPicker(r);
    bool scrubbing = false;
    ui::DrawPanel(panels.Timeline, [&] { RenderTimeline(r, scrubbing, interactive); }, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    graph::DrawNodesPanel(r, panels.Nodes, interactive);
    graph::DrawPropertiesPanel(r, panels.Nodes, panels.Properties, interactive);
    if (interactive) r.Resources.get<FrameState>().Scrubbing = scrubbing;

    if (interactive) FollowHoveredViewport(r);
    auto &frame_state = ui::Context::Current().Pointer;
    const auto viewports = r.view<const Viewport>();
    const auto active = FindActiveViewport(r);
    const bool closable = viewports.size() > 1;
    std::vector<OpenPanel> open_panels;
    for (const auto viewport : viewports) {
        const profile::CpuScope scope{ViewportPanels};
        // Skip rendering for hidden dock tabs.
        r.edit<Viewport>(viewport).Shown = false;
        if (!r.get<const ViewportPanel>(viewport).Open) continue;
        const auto name = ViewportPanelName(r, viewport);
        // Dock new panels beside the active viewport or in the central dock node if it has no panel yet.
        if (const auto id = ImHashStr(name.c_str()); !FindWindowByID(id) && !FindWindowSettingsByID(id)) {
            const auto *beside = viewport == active ? nullptr : FindWindowByName(ViewportPanelName(r, active).c_str());
            const auto *central = DockBuilderGetCentralNode(dockspace_id);
            SetNextWindowDockID(beside ? beside->DockId : central ? central->ID :
                                                                    0);
        }
        PushStyleVar(ImGuiStyleVar_WindowPadding, {0, 0});
        bool open = true;
        if (Begin(name.c_str(), closable ? &open : nullptr)) {
            r.edit<Viewport>(viewport).Shown = true;
            if (interactive && viewport == active) Interact(r, frame_state);
            auto &draw_list = *GetWindowDrawList();
            draw_list.ChannelsSplit(3);
            draw_list.ChannelsSetCurrent(2);
            InteractOverlay(r, frame_state, viewport, viewport == active);
            if (open_panels.empty()) DrawModalJobsOverlay(r);
            const auto content_region = GetContentRegionAvail();
            open_panels.push_back({viewport, {uint32_t(std::max(content_region.x, 0.f)), uint32_t(std::max(content_region.y, 0.f))}});
        }
        End();
        PopStyleVar();
        if (!open) action::Emit(action::view::RemoveViewport{viewport});
    }
    return open_panels;
}

// Insert submitted viewport images beneath existing panel overlays.
void EndEditorFrame(state::Registry &r, std::span<const OpenPanel> open_panels) {
    const auto active = FindActiveViewport(r);
    for (const auto &panel : open_panels) {
        const profile::CpuScope scope{ViewportPanels};
        if (!r.all_of<Viewport>(panel.Entity)) continue;
        Begin(ViewportPanelName(r, panel.Entity).c_str());
        DisplayViewport(r, panel.Entity, panel.Entity == active);
        GetWindowDrawList()->ChannelsMerge();
        End();
    }
    auto &panels = r.Resources.get<PanelsState>();
    DrawInfoPanel(r, panels.Info);
    Render();
    workspace::ApplyPending(panels);
}

#ifdef DEBUG_BUILD

struct ValidationEngine {
    std::optional<Engine> Core;
    const fs::path Directory = fs::temp_directory_path() / std::format("MeshEditor-validation-{}", uintptr_t(this));
    mtl::Texture App;
    std::optional<ValidationUi> Ui;

    explicit ValidationEngine(mtl::Gpu &gpu) {
        Core.emplace(gpu, true);
        InitViewportMedia(Core->R);
    }
    ~ValidationEngine() {
        WaitForRender(Core->R);
        Ui.reset();
        App = {};
        Core.reset();
        std::error_code ec;
        fs::remove_all(Directory, ec);
    }
};

} // namespace
// Reuse one offscreen engine to compare replay and cold restore separately against the live session.
struct ValidationSession {
    ValidationEngine Restored;
    mtl::Texture Live;
    mtl::ComputePipeline Compare;
    mtl::ResidentBuffer Differences;

    ValidationSession(state::Registry &r)
        : Restored(r.Resources.get<mtl::Gpu>()),
          Compare(r.Resources.get<mtl::LibraryCache>(), {"ValidationCompare.metal", "CompareValidationImages"}),
          Differences(r.Resources.get<const mtl::Context>(), 2 * sizeof(uint32_t)) {}
};
namespace {

struct ValidationInputs {
    fs::path WorkingDir;

    workspace::State Workspace;
    PanelsState::CurveView Curve;
    PanelsState::ClipView Clips;
    std::optional<uint32_t> CollapsedHistoryNode;
    action::Reports Reports;
    AudioOutputConfig AudioOutput;
    AudioDeviceInfo Device;
    CA::MetalLayer *Layer{};
    ImVec2 DisplaySize{}, FramebufferScale{}, MousePos{};
    ImGuiID HoveredIdPreviousFrame{};
    float HoveredIdTimer{}, HoveredIdNotActiveTimer{};
    std::string FocusedWindow;
    ImGuiID NavId{};
    bool NavCursorVisible{}, NavHighlightItemUnderNav{};
    bool Capturing{}, RenderingStill{}, Scrubbing{};
    double PlaybackFrame{};
    TimelinePlayback Playback{};
};

ImDrawData *RenderValidationApp(
    state::Registry &r, const ValidationInputs &inputs
) {
    auto &io = GetIO();
    io.MousePos = {-FLT_MAX, -FLT_MAX};
    const auto render_frame = [&](bool restore_hover = false) {
        io.DisplaySize = inputs.DisplaySize;
        io.DisplayFramebufferScale = inputs.FramebufferScale;
        io.DeltaTime = 1.f / 60.f;
        NewFrame();
        if (restore_hover) {
            GImGui->HoveredIdPreviousFrame = inputs.HoveredIdPreviousFrame;
            GImGui->HoveredIdTimer = inputs.HoveredIdTimer;
            GImGui->HoveredIdNotActiveTimer = inputs.HoveredIdNotActiveTimer;
            GImGui->NavId = inputs.NavId;
            GImGui->NavCursorVisible = inputs.NavCursorVisible;
            GImGui->NavHighlightItemUnderNav = inputs.NavHighlightItemUnderNav;
        }

        EndEditorFrame(r, BeginEditorFrame(r, inputs.Layer, /*interactive=*/false));
    };

    render_frame(); // Instantiate the panels referenced by the restored dock layout.
    render_frame(); // Bind those panels to their dock nodes.
    render_frame(); // Settle docked child sizes and scrollbars.
    // Restore focus last so dock binding and the menu bar cannot move it again.
    SetWindowFocus(inputs.FocusedWindow.empty() ? nullptr : inputs.FocusedWindow.c_str());
    io.MousePos = inputs.MousePos;
    std::optional<uint64_t> previous;
    for (uint32_t frame = 0;; ++frame) {
        render_frame(/*restore_hover=*/true);
        const auto hash = DrawDataHash(GetDrawData());
        if (previous == hash) break;
        if (frame == 15) {
            std::println(stderr, "[validation] restored UI did not settle");
            std::abort();
        }
        previous = hash;
    }
    if (const std::string_view focused = GImGui->NavWindow ? GImGui->NavWindow->Name : ""; focused != inputs.FocusedWindow) {
        std::println(stderr, "[validation] focus DIVERGED (live '{}' / restored '{}')", inputs.FocusedWindow, focused);
        std::abort();
    }
    return GetDrawData();
}

struct ValidationResult {
    std::vector<std::byte> State, Workspace;
    RestoreTimings Timings;
};

ValidationResult RestoreForValidation(
    ValidationEngine &engine, const mtl::Context &ctx, mtl::ImGuiRenderer &ui, const ValidationInputs &inputs, const store::History &live, bool replay
) {
    auto &restored = engine.Core->R;
    ValidationResult result;
    auto &timings = result.Timings;
    auto begin = SteadyClock::now();
    engine.Ui.emplace();
    restored.Resources.get<PanelsState>() = {};
    restored.Resources.get<action::Errors>() = {};
    auto &frame = restored.Resources.get<FrameState>();
    frame = {.DisplayFramebufferScale = std::bit_cast<vec2>(inputs.FramebufferScale), .Scrubbing = inputs.Scrubbing, .Capturing = inputs.Capturing, .RenderingStill = inputs.RenderingStill};
    engine.Core->P->Close();
    fs::create_directories(engine.Directory);
    std::error_code asset_ec;
    fs::remove(engine.Directory / "assets", asset_ec);
    if (fs::is_directory(inputs.WorkingDir / "assets")) fs::create_directory_symlink(inputs.WorkingDir / "assets", engine.Directory / "assets");
    for (const auto *name : {"leaves.log", "nodes.log", "tree.log"}) fs::copy_file(inputs.WorkingDir / name, engine.Directory / name, fs::copy_options::overwrite_existing);
    const auto reset_ms = ElapsedMs(begin);

    begin = SteadyClock::now();
    if (!engine.Core->P->Open(engine.Directory) || (replay && !engine.Core->P->Replay())) {
        for (const auto &error : restored.Resources.get<action::Errors>().Messages) std::println(stderr, "[validation] {}", error);
        std::println(stderr, "[validation] {}", engine.Core->P->History.TakeIntegrityError());
        WriteValidationProject(live, workspace::Serialize(inputs.Workspace));
        std::abort();
    }
    timings.RestoreMs = ElapsedMs(begin);
    auto &panels = restored.Resources.get<PanelsState>();
    workspace::Apply(restored, panels, inputs.Workspace);
    panels.Curve = inputs.Curve;
    panels.Clips = inputs.Clips;
    engine.Ui->Inputs.CollapsedHistoryNode = inputs.CollapsedHistoryNode;
    restored.Resources.get<action::Reports>() = inputs.Reports;
    restored.Resources.get<AudioOutputConfig>() = inputs.AudioOutput;
    restored.Resources.get<AudioDeviceInfo>() = inputs.Device;
    frame.Scene = ActingScene(restored);
    begin = SteadyClock::now();
    restored.replace<TimelinePlayback>(state::Document, inputs.Playback);
    restored.edit<PlaybackFrame>(state::Document).Value = inputs.PlaybackFrame;
    for (const auto viewport : restored.view<const Viewport>()) {
        if (Displayed(restored, viewport)) PresentViewport(restored, viewport);
    }
    ConvergeViewportImages(restored);
    timings.ResetMs += reset_ms;
    auto *draw_data = RenderValidationApp(restored, inputs);
    // Submit a viewport frame to render the restored material preview.
    SubmitMaterialPreview(restored);
    WaitForRender(restored);
    RenderAppImage(ctx, ui, draw_data, engine.App);
    timings.RenderMs += ElapsedMs(begin);
    begin = SteadyClock::now();
    result.State = engine.Core->P->History.MaterializeLive();
    result.Workspace = workspace::Serialize(CaptureWorkspace(restored));
    timings.CaptureMs = ElapsedMs(begin);
    engine.Ui->ActivateLive();
    return result;
}

void RequireEqual(const store::History &live, std::string_view what, std::span<const std::byte> expected, std::span<const std::byte> actual, std::span<const std::byte> workspace) {
    if (!std::ranges::equal(expected, actual)) {
        std::println(
            stderr, "[validation] {} DIVERGED at byte {} (expected {} / actual {})",
            what, std::ranges::mismatch(expected, actual).in1 - expected.begin(), expected.size(), actual.size()
        );
        WriteValidationProject(live, workspace);
        std::abort();
    }
}

// Identify image differences by restore method for both the window and the viewport.
void CompareValidationImages(state::Registry &r, ValidationSession &session, std::string_view restore) {
    const mtl::AutoreleaseScope native_scope;
    const auto &ctx = r.Resources.get<const mtl::Context>();
    const auto &restored_viewport = session.Restored.Core->R.get<const Viewport>(FirstViewport(session.Restored.Core->R)).Targets.Screen->FinalColorImage;
    const std::array<const mtl::Texture *, 2> expected{&session.Live, &r.get<const Viewport>(FirstViewport(r)).Targets.Screen->FinalColorImage};
    const std::array<const mtl::Texture *, 2> restored{&session.Restored.App, &restored_viewport};
    const std::array names{std::format("{}-app", restore), std::format("{}-viewport", restore)};
    const bool traced_app = MaterialPreviewInProgress(r) || std::ranges::any_of(r.view<const Viewport>(), [&](state::Entity e) {
                                return Displayed(r, e) && RayTracingActive(r.get<const Viewport>(e));
                            });
    const std::array compare{!traced_app, !RayTracingActive(r.get<const Viewport>(FirstViewport(r)))};
    for (uint32_t i = 0; i < restored.size(); ++i) {
        if (restored[i]->Extent != expected[i]->Extent) {
            const auto actual = restored[i]->Extent, extent = expected[i]->Extent;
            std::println(stderr, "[validation] {} extent DIVERGED ({}x{} / {}x{})", names[i], extent.Width, extent.Height, actual.Width, actual.Height);
            std::abort();
        }
    }
    auto *differences = reinterpret_cast<uint32_t *>(session.Differences.Contents().data());
    std::fill_n(differences, restored.size(), UINT32_MAX);
    auto command = ctx.Begin();
    {
        mtl::PassChain chain{command};
        const auto encoder = chain.BeginCompute("ValidationCompare");
        session.Compare.Bind(encoder);
        for (uint32_t i = 0; i < restored.size(); ++i) {
            if (!compare[i]) continue;
            command.SetTexture(**expected[i], 0);
            command.SetTexture(**restored[i], 1);
            command.SetBuffer(*session.Differences, i * sizeof(uint32_t), 0);
            const auto extent = expected[i]->Extent;
            encoder->dispatchThreads(MTL::Size(extent.Width, extent.Height, 1), MTL::Size(16, 16, 1));
        }
    }
    const auto completion = ctx.Run(std::move(command));
    if (!completion.Error.empty()) throw std::runtime_error(completion.Error);
    for (uint32_t i = 0; i < restored.size(); ++i) {
        if (differences[i] == UINT32_MAX) continue;
        const auto byte = differences[i], pixel = byte / 4;
        const auto extent = expected[i]->Extent;
        std::println(stderr, "[validation] {} DIVERGED at pixel ({}, {}), channel {} (byte {} of {})", names[i], pixel % extent.Width, pixel / extent.Width, byte % 4, byte, uint64_t(extent.Width) * extent.Height * 4);
        const auto expected_path = WriteValidationImage(ctx, i == 0 ? "live-app" : "live-viewport", *expected[i]);
        const auto actual_path = WriteValidationImage(ctx, names[i], *restored[i]);
        if (!expected_path.empty() && !actual_path.empty()) std::println(stderr, "[validation] wrote {} and {}", expected_path.string(), actual_path.string());
        WriteValidationProject(Session(r).History, workspace::Serialize(CaptureWorkspace(r)));
        std::abort();
    }
}

// Compare state exactly even when ray-traced images differ due to temporal history.
void ValidateRoundTrip(
    state::Registry &r, CA::MetalLayer *layer,
    ImDrawData *draw_data, std::unique_ptr<ValidationSession> &session, mtl::ImGuiRenderer &ui, uint64_t presented_frame = 0u
) {
    const auto total_begin = SteadyClock::now();
    auto begin = total_begin;
    if (!session) session = std::make_unique<ValidationSession>(r);
    const auto init_ms = ElapsedMs(begin);
    begin = SteadyClock::now();
    const auto &ctx = r.Resources.get<const mtl::Context>();
    (void)ctx.Wait(presented_frame);
    RenderAppImage(ctx, ui, draw_data, session->Live);
    WaitForRender(r);
    if (!Session(r).History.Save()) {
        std::println(stderr, "[validation] {}", Session(r).History.TakeIntegrityError());
        std::abort();
    }
    if (std::string why; !Session(r).Audit(why)) {
        std::println(stderr, "[validation] live audit failed: {}", why);
        std::abort();
    }

    const auto live_state = Session(r).History.MaterializeLive();
    const auto &panels = r.Resources.get<const PanelsState>();
    const auto &curve = panels.Curve;
    const auto &context = ui::Context::Current();
    const ValidationInputs inputs{
        .WorkingDir = Paths::Project(),
        .Workspace = CaptureWorkspace(r),
        .Curve = {curve.Owner, curve.Target, curve.Selected, curve.Bottom, curve.Top, curve.Start, curve.Duration},
        .Clips = panels.Clips,
        .CollapsedHistoryNode = context.CollapsedHistoryNode,
        .Reports = r.Resources.get<const action::Reports>(),
        .AudioOutput = r.Resources.get<const AudioOutputConfig>(),
        .Device = r.Resources.get<const AudioDeviceInfo>(),
        .Layer = layer,
        .DisplaySize = draw_data->DisplaySize,
        .FramebufferScale = draw_data->FramebufferScale,
        .MousePos = GetIO().MousePos,
        .HoveredIdPreviousFrame = GImGui->HoveredIdPreviousFrame,
        .HoveredIdTimer = GImGui->HoveredIdTimer,
        .HoveredIdNotActiveTimer = GImGui->HoveredIdNotActiveTimer,
        .FocusedWindow = GImGui->NavWindow ? std::string{GImGui->NavWindow->Name} : std::string{},
        .NavId = GImGui->NavId,
        .NavCursorVisible = GImGui->NavCursorVisible,
        .NavHighlightItemUnderNav = GImGui->NavHighlightItemUnderNav,
        .Capturing = r.Resources.get<FrameState>().Capturing,
        .RenderingStill = r.Resources.get<FrameState>().RenderingStill,
        .Scrubbing = r.Resources.get<FrameState>().Scrubbing,
        .PlaybackFrame = r.get<const PlaybackFrame>(state::Document).Value,
        .Playback = r.get<const TimelinePlayback>(state::Document),
    };

    const auto capture_ms = ElapsedMs(begin);
    const auto &live = Session(r).History;
    const auto replay = RestoreForValidation(session->Restored, ctx, ui, inputs, live, true);
    begin = SteadyClock::now();
    const auto workspace_bytes = workspace::Serialize(inputs.Workspace);
    RequireEqual(live, "replay state", live_state, replay.State, workspace_bytes);
    CompareValidationImages(r, *session, "replay");
    auto compare_ms = ElapsedMs(begin);
    const auto restored = RestoreForValidation(session->Restored, ctx, ui, inputs, live, false);
    begin = SteadyClock::now();
    RequireEqual(live, "stored state", live_state, restored.State, workspace_bytes);
    RequireEqual(live, "replay/stored workspace", replay.Workspace, restored.Workspace, workspace_bytes);
    CompareValidationImages(r, *session, "stored");
    compare_ms += ElapsedMs(begin);
    begin = SteadyClock::now();
    session->Restored.Ui.reset();
    const auto cleanup_ms = ElapsedMs(begin);
    std::println("[validation] total {:.2f} ms (init {:.2f}; capture {:.2f}; compare {:.2f}; cleanup {:.2f})", ElapsedMs(total_begin), init_ms, capture_ms, compare_ms, cleanup_ms);
    const auto report = [](std::string_view name, const RestoreTimings &v) {
        std::println("[validation] {} reset {:.2f}, restore {:.2f}, render {:.2f}, capture {:.2f} ms", name, v.ResetMs, v.RestoreMs, v.RenderMs, v.CaptureMs);
    };
    report("replay", replay.Timings);
    report("stored", restored.Timings);
}
#endif

std::expected<fs::path, std::string> SaveScreenshot(state::Registry &r, state::Entity viewport, const fs::path &path) {
    auto image = ReadbackViewportImage(r, viewport);
    if (!image) return std::unexpected{std::move(image.error())};

    auto ext = path.extension().string();
    std::ranges::transform(ext, ext.begin(), [](unsigned char c) { return std::tolower(c); });
    auto out_path = ext.empty() ? fs::path{path}.replace_extension(".webp") : path;
    const auto name = out_path.filename().string();
    const float pixel_aspect = ExactOutput(r, viewport) ? ViewCameraOf(r, viewport).PixelAspect : 1.f;
    if (ext != ".png" && std::abs(pixel_aspect - 1) > 1.e-6f) std::println(stderr, "Warning: {} cannot record pixel aspect {}. Use PNG to keep it.", name, pixel_aspect);
    const auto encoded = ext == ".jpg" || ext == ".jpeg" ? EncodeImageJpegRgba8(image->Pixels, image->Width, image->Height, 95, name) :
        ext == ".png"                                    ? EncodeImagePngRgba8(image->Pixels, image->Width, image->Height, name, pixel_aspect) :
                                                           EncodeImageWebpRgba8(image->Pixels, image->Width, image->Height, name);
    if (!encoded) return std::unexpected{std::move(encoded.error())};

    std::ofstream out{out_path, std::ios::binary};
    out.write(reinterpret_cast<const char *>(encoded->data()), std::streamsize(encoded->size()));
    if (!out) return std::unexpected{std::format("failed to write '{}'", out_path.string())};
    return out_path;
}

void ReportScreenshot(state::Registry &r, state::Entity viewport, const fs::path &path) {
    if (auto saved = SaveScreenshot(r, viewport, path); saved) std::println("Saved screenshot: {}", saved->string());
    else action::Fail(r, "Screenshot: " + saved.error());
}

constexpr uvec2 DefaultWindowSize{1280, 800};

constexpr std::string_view Usage{
    R"(Usage: MeshEditor [scene] [options]

Loads a scene file, project directory, or .project/.actions archive, or the default scene when none is given.

Scene:
  --empty                     Start with an empty scene
  --camera NAME               Frame the named camera
  --render-settings PATH      Render at the output extent (use active for the stage selection)
  --render-product PATH       Select a product of those settings
  --render-pass PATH          Select a local RenderPass and its settings
  --write-products FOLDER     Write EXR, PNG, JPEG or WebP products in headless mode
  --frame-range FIRST LAST    Write the inclusive frame range
  --overwrite                 Replace existing product files
  --shading MODE              wireframe | solid | preview | rendered
  --ray-tracing N             Enable hardware ray tracing with 1-64 indirect samples
  --ray-roughness N           Reflection roughness cutoff (default .5; 1 traces all)
  --ray-resolution MODE       full | half (default) | quarter indirect ray grid
  --ray-gi-resolution MODE    full | half (default) | quarter Fast GI grid
  --ray-refinement-frames N   Stationary refinement budget, 1–4096 (default 64)
  --ray-diffuse               Trace one diffuse bounce
  --ray-fast-gi               Use EEVEE screen-space diffuse and rough lighting
  --ray-gi-distance N         Fast GI search radius in scene units (default 10)
  --ray-gi-thickness N        Fast GI minimum thickness (default .1)
  --ray-raw                   Disable noise filtering (grid reconstruction remains)
  --no-shadows                Turn off shadows of scene lights
  --shadow-samples N          Rays per sized light, 1-64 (default 1)
  --shadow-refinement-frames N  Raster soft-shadow refinement budget, 1-4096 (default 16)
  --opaque-shadows            Block glass in shadow rays instead of straight-ray transmission
  --edit ELEMENT              Enter edit mode on vertex | edge | face
  --select-all                Select all objects or edited elements
  --xray                      Turn on X-ray for the capture's shading mode
  --overlays                  Draw the editor overlays
  --no-overlays               Hide editor overlays, including during benchmarks
  --lod-error PIXELS          Screen-space error budget for the cluster LOD cut
  --display LIST              Comma-separated: vertex-normals, face-normals, bounds, tet-wireframe,
                              volume-bounds, volume-bricks, volume-slice

Capture:
  --screenshot PATH           Write one image and exit
  --record PATH               Record a video, or audio alone for a .wav path
  --record-audio              Record audio alongside the video
  --render BASENAME           Write one scene's corpus artifacts under BASENAME
  --render-queue DIR          Claim jobs from a render spool until it empties (headless)
  --fps RATE                  Interactive recording rate (default 60). Headless recording uses the timeline rate.
  --timeline-end SECONDS      Stop the captured timeline at SECONDS
  --motion-blur off|fast|N    Disable blur, use Fast (default), or 1-64 shutter samples
  --play [SECONDS]            Play the timeline, optionally for SECONDS

Benchmarking:
  --headless                  Run without a window
  --frames N                  Render N frames and exit
  --bench-warmup N            Render N stationary frames before the headless benchmark
  --bench-settle N            Render N stationary frames after the headless benchmark
  --bench-recovery FILE       Log elapsed ms from the last moving frame with normal viewport refinement
                              With --screenshot, save numbered images of every recovery frame
  --bench-action ACTION       steady | orbit | transform | drag | animation | material | visibility | box-select | box-select-orbit | pick-cycle
  --bench-action-count N      Objects the transform and visibility actions touch (default 64)
  --profile                   Print the profile report on exit, in a build with PROFILE=1
  --bench-cameras PATH        Export headless benchmark camera matrices as JSON lines
  --profile-json PATH         Write the profile report to PATH, in a build with PROFILE=1

Other:
  --help, -h                  Show this message)"
};

struct CaptureRequest {
    enum class BenchmarkAction { Steady,
                                 Orbit,
                                 Transform,
                                 Drag,
                                 Animation,
                                 Material,
                                 Visibility,
                                 BoxSelect,
                                 BoxSelectOrbit,
                                 PickCycle };

    bool Play{false};
    double PlayDuration{0};
    double Fps{60};
    bool RecordAudio{false}; // Include master audio except in video-only corpus captures
    fs::path RecordPath{}, ScreenshotPath{}, BenchCameras{}, BenchRecovery{};
    fs::path RenderBasename{};
    std::optional<MotionBlur> Blur{};
    double TimelineEnd{0}; // Positive seconds override the timeline end to prevent looping
    int BenchFrames{0}, BenchSettle{0}, BenchWarmup{0};
    BenchmarkAction BenchAction{BenchmarkAction::Steady};
    uint32_t BenchActionCount{64};
    std::string CameraName;
    ProductRequest Products;
    std::optional<ViewportShadingMode> Shading{};
    std::optional<bool> Overlays{}; // Override the capture or editor default when set
    std::optional<Element> EditMode{}; // Select mesh objects and enter this element mode when set
    bool XRay{false};
    bool SelectAll{false};
    RayTracingSettings Rays;
    std::optional<ShadowSettings> Shadows;
    float LodErrorPixels{-1.f}; // LOD error in pixels, negative for the viewport setting
    SelectionOverlays Selection{};
    VolumeBoxes VolumeBoxes{VolumeBoxes::None};
    bool VolumeSlice{false};
};

struct BenchmarkDriver {
    using BenchAction = CaptureRequest::BenchmarkAction;
    BenchAction Action;
    std::vector<std::pair<state::Entity, vec3>> Positions;
    action::selection::ApplyTreeSelection Selection;
    uint32_t Frame{}, TotalFrames{};
    state::Entity MaterialEntity{state::Null};

    BenchmarkDriver(state::Registry &r, const CaptureRequest &capture) : Action(capture.BenchAction), TotalFrames(uint32_t(capture.BenchFrames)) {
        if (Action != BenchAction::Transform && Action != BenchAction::Visibility && Action != BenchAction::Drag && Action != BenchAction::Material) return;
        std::vector<state::Entity> entities;
        for (const auto [entity, kind] : r.view<const ObjectKind>(state::Documents, state::Exclude<SubElementOf>).each()) {
            if (kind.Value == ObjectType::Mesh && r.all_of<ObjectGeometry, Transform>(entity) && !r.all_of<Hidden>(entity)) entities.emplace_back(entity);
        }
        std::ranges::sort(entities);
        entities.resize(std::min<size_t>(entities.size(), capture.BenchActionCount));
        if (Action == BenchAction::Transform) {
            for (const auto entity : entities) Positions.emplace_back(entity, r.get<const Transform>(entity).P);
        } else if (Action == BenchAction::Material) {
            const auto &meshes = r.Resources.get<const MeshStore>();
            for (const auto entity : entities) {
                const auto mesh = GetMesh(r, r.get<const ObjectGeometry>(entity).Entity);
                const auto materials = meshes.Arenas().PrimitiveMaterials.Get(meshes.Get(mesh.GetStoreId()).PrimitiveMaterials);
                if (!materials.empty() && (MaterialEntity = MaterialAt(r, materials.front())) != state::Null) {
                    std::println("Benchmark material: {} (slot {})", r.get<const Material>(MaterialEntity).Name, materials.front());
                    return;
                }
            }
            std::println(stderr, "Material benchmark requires an assigned mesh material");
            std::exit(1);
        } else if (!entities.empty()) {
            Selection.NavToActive = entities.front();
            Selection.SelectCount = uint32_t(entities.size());
            Selection.Clear = action::selection::ApplyTreeSelection::ClearKind::All;
            Selection.Entities = std::move(entities);
        }
    }

    void Apply(state::Registry &r, state::Entity viewport, uvec2 extent) {
        switch (Action) {
            case BenchAction::Steady: break;
            case BenchAction::Orbit:
                action::Emit(action::view::OrbitViewCamera{viewport, {0.01f, 0.f}});
                break;
            case BenchAction::Transform: {
                const float offset = Frame % 2 == 0 ? 0.05f : 0.f;
                if (action::Begin(action::Phase::Record)) {
                    for (const auto &[entity, base] : Positions) action::AddToGesture(action::UpdateOf<&Transform::P>(entity, base + vec3{0, offset, 0}));
                }
                break;
            }
            case BenchAction::Drag: {
                if (Frame == 0) {
                    if (Selection.SelectCount) action::Emit(std::move(Selection));
                } else {
                    action::Emit(action::view::TransformSelection{Transform{.P = {0, .25f * std::sin(float(Frame) * .05f), 0}}}, action::Phase::Stage);
                    if (Frame + 1u == TotalFrames) action::Commit();
                }
                break;
            }
            case BenchAction::Animation: {
                const auto &range = r.get<const TimelineRange>(state::Document);
                action::Emit(action::timeline::SetFrame{double(range.StartFrame) + int(Frame + 1u) % std::max(1, range.EndFrame - range.StartFrame + 1)});
                break;
            }
            case BenchAction::Material:
                action::Emit(action::object::UpdateMaterial<float>{MaterialEntity, offsetof(PBRMaterial, RoughnessFactor), .05f + .35f * (.5f + .5f * std::sin(float(Frame) * .08f))});
                break;
            case BenchAction::Visibility: {
                if (!action::Begin(action::Phase::Record)) break;
                if (Frame == 0 && Selection.SelectCount) action::AddToGesture(std::move(Selection));
                action::AddToGesture(action::object::SetVisible{Frame % 2 != 0});
                break;
            }
            case BenchAction::BoxSelectOrbit:
                if (Frame % 2 != 0) {
                    // Keep both benchmark viewpoints on the scene throughout long runs.
                    action::Emit(action::view::OrbitViewCamera{viewport, {Frame % 4 == 1 ? 0.6f : -0.6f, 0.f}});
                    break;
                }
                [[fallthrough]];
            case BenchAction::BoxSelect: {
                if (extent == uvec2{}) break;
                // Alternate box insets to change the selection every frame.
                const float inset = Frame % 2 == 0 ? 4.f : 8.f;
                const vec2 size{float(extent.x), float(extent.y)};
                action::Emit(action::selection::ApplyBoxSelect{
                    .Box = {vec2{inset} / size, (size - vec2{inset + 1.f}) / size},
                    .Additive = false,
                });
                break;
            }
            case BenchAction::PickCycle: {
                const auto center = SelectionPixel(r.get<const Viewport>(viewport).FrameView.Extent, {.5f, .5f});
                action::Emit(action::selection::Pick{false, PickObject(r, viewport, center, Frame != 0)});
                break;
            }
        }
        // Redraw unchanged views without invalidating their depth pyramid.
        r.edit<Viewport>(viewport).RenderRequested = true;
        ++Frame;
    }
};

bool SelectSceneCamera(state::Registry &r, std::string_view name) {
    if (name.empty()) return true;
    for (const auto [entity, object_name] : r.view<const Name>(state::Documents).each()) {
        const auto *node = r.try_get<const GltfNode>(entity);
        if ((object_name.Value != name && !(node && node->CameraName == name)) || !r.all_of<CameraOptics>(entity)) continue;
        Perform(r, action::view::SetLookThroughCamera{FirstViewport(r), entity});
        return true;
    }
    std::println(stderr, "No scene camera named '{}'.", name);
    return false;
}

// Failures take priority over unsupported extensions.
enum class SceneStatus {
    Ok,
    Unsupported,
    Failed
};

// Log reports to stderr and the session, including one failure per GPU command error.
SceneStatus ReportActionErrors(state::Registry &r) {
    if (const auto error = Session(r).History.TakeIntegrityError(); !error.empty()) action::FailDocument(r, "The project history is damaged: " + error);
    for (const auto &failure : r.Resources.get<const mtl::Context>().TakeFailures()) action::Fail(r, "A GPU command failed: " + failure);
    const auto &errors = r.Resources.get<const action::Errors>();
    for (const auto &warning : errors.Warnings) std::println(stderr, "Warning: {}", warning);
    for (const auto &message : errors.Messages) std::println(stderr, "{}", message);
    const auto status = errors.Messages.empty() ? SceneStatus::Ok : errors.OnlyUnsupportedExtensions ? SceneStatus::Unsupported :
                                                                                                       SceneStatus::Failed;
    action::AppendReports(r);
    return status;
}

// Preserve the initial load's error classification for capture and queue results.
SceneStatus SeedScene(state::Registry &r, const CaptureRequest &capture, const char *initial_file, bool empty) {
    const fs::path path = initial_file ? initial_file : "";
    bool loaded;
    if (IsProjectPath(path)) loaded = OpenProjectFile(r, path);
    else {
        loaded = NewScene(r, initial_file || empty);
        if (loaded && initial_file) {
            Perform(r, action::io::Load{.Path = initial_file});
            if (const auto status = ReportActionErrors(r); status != SceneStatus::Ok) return status;
        }
    }
    if (!loaded || !SelectSceneCamera(r, capture.CameraName)) return SceneStatus::Failed;
    const auto &request = capture.Products;
    if (request.Directory.empty() && (!request.Settings.empty() || !request.Product.empty() || !request.Pass.empty())) {
        const auto settings = ProductSettings(r, request);
        if (!settings) {
            std::println(stderr, "{}", settings.error());
            return SceneStatus::Failed;
        }
        auto choice = SelectOutput(r, *settings, request.Product, request.Pass);
        choice.OverrideCamera = !capture.CameraName.empty();
        const auto image = ResolveOutput(r, choice);
        const auto viewport = FirstViewport(r);
        const auto camera = capture.CameraName.empty() ? image.Fields.Camera : LookThroughCamera(r, viewport);
        if (!image.Valid || camera == state::Null || !r.all_of<CameraOptics>(camera)) {
            std::println(stderr, "Cannot resolve output '{}' / '{}' and its camera.", *settings, request.Product);
            return SceneStatus::Failed;
        }
        if (!capture.RecordPath.empty() && capture.RecordPath.extension() != ".wav" && (image.Extent.x & 1)) {
            std::println(stderr, "Video recording requires an even output width.");
            return SceneStatus::Failed;
        }
        Perform(r, action::view::SetLookThroughCamera{viewport, camera, choice});
        if (!ExactOutput(r, viewport)) return SceneStatus::Failed;
    }
    return SceneStatus::Ok;
}

bool MediaReady(state::Registry &r) {
    return !r.Resources.get<const AudioSamples>().Waiting && !graph::ComputingModelResults(r);
}

[[maybe_unused]] bool ReadyToValidate(state::Registry &r) {
    return !Session(r).HasStaged() && !HasPendingModalSolves(r) && MediaReady(r) && !AwaitingPipelines(r) && !ViewportsRefining(r);
}

struct CaptureDriver {
    // Fixed steps capture one timeline frame per GPU tick and wall-clock mode samples every 1/Fps seconds.
    CaptureDriver(state::Registry &r, const CaptureRequest &capture, bool play, bool fixed_step)
        : Play(play), PlayDuration(capture.PlayDuration),
          FixedStep(fixed_step || !capture.RenderBasename.empty()),
          RecordPath(capture.RecordPath), ScreenshotPath(capture.ScreenshotPath), RenderBasename(capture.RenderBasename) {
        if (RenderMode()) {
            const auto with = [&](const char *ext) { return fs::path{capture.RenderBasename.string() + ext}; };
            const bool dynamic = !r.view<const AudioEmitter>().empty() || !r.view<const AudioStrike>().empty() || !r.view<const PhysicsMotion>().empty() || !r.view<const AnimationClips>().empty() || !r.view<const graph::TimeReads>().empty();
            if (dynamic) RecordPath = with(".mp4");
            else ScreenshotPath = with(".webp");
        }
        const double timeline_fps = r.get<const TimelineRange>(state::Document).Fps;
        RenderDt = float(1.0 / timeline_fps);
        RecordFps = FixedStep ? timeline_fps : capture.Fps;
        // A collision can play a vertex sample or a modal model without recorded strikes.
        RecordAudio = capture.RecordAudio || (RenderMode() && (!r.view<const VertexSamples>().empty() || !r.view<const ModalModes>().empty() || !r.view<const AudioEmitter>().empty() || !r.view<const AudioStrike>().empty()));
        if (RenderMode() && ScreenshotMode()) {
            // Skip choices already active for every owner because the default image covers them.
            std::map<std::pair<std::string, std::string>, bool> choices;
            for (const auto &set : usd::ObjectVariantSets(r)) {
                Originals.emplace(std::pair{set.PrimPath, set.Name}, set.Selection);
                for (const auto &variant : set.Variants) choices[{set.Name, variant}] |= variant != set.Selection;
            }
            for (const auto &[choice, changes] : choices) {
                if (changes) ObjectVariantChoices.emplace_back(choice);
            }
        }
    }

    // Return the next variant name or nullopt after the final capture.
    // Apply an object choice to matching sets that contain it and restore loaded selections elsewhere.
    std::optional<std::string> SelectNextVariant(state::Registry &r) {
        if (const auto *mv = r.try_get<const MaterialVariants>(state::Document); mv && NextRenderVariant < mv->Names.size()) {
            const auto variant = NextRenderVariant++;
            action::Emit(action::UpdateOf<&MaterialVariants::Active>(state::Document, std::optional{variant}));
            return mv->Names[variant].empty() ? std::format("Variant {}", variant) : mv->Names[variant];
        }
        if (NextObjectVariant >= ObjectVariantChoices.size()) return {};
        const auto &[set, variant] = ObjectVariantChoices[NextObjectVariant++];
        Switched.clear();
        return set + "/" + variant;
    }
    // Attempt one switch per set per choice, returning true if a switch was emitted.
    // Read sets outermost first each frame because switching can replace descendant prims or convert USD sets to material sets.
    bool SwitchTowardChoice(state::Registry &r) {
        if (NextObjectVariant == 0) return false;
        const auto &[set, variant] = ObjectVariantChoices[NextObjectVariant - 1];
        auto sets = usd::ObjectVariantSets(r);
        std::ranges::stable_sort(sets, {}, [](const usd::ObjectVariantSet &held) { return held.PrimPath.size(); });
        for (const auto &held : sets) {
            const auto original = Originals.find({held.PrimPath, held.Name});
            const auto &loaded = original != Originals.end() ? original->second : held.Selection;
            const auto &selection = held.Name == set && std::ranges::contains(held.Variants, variant) ? variant : loaded;
            if (held.Selection == selection || !Switched.emplace(held.PrimPath, held.Name).second) continue;
            action::Emit(action::scene::SelectVariant{held.Owner, std::make_unique<action::scene::VariantName>(held.Prim, held.Name, selection)});
            return true;
        }
        return false;
    }

    bool RenderMode() const { return !RenderBasename.empty(); }
    bool RecordingMode() const { return !RecordPath.empty(); }
    bool ScreenshotMode() const { return !ScreenshotPath.empty(); }
    bool AudioOnly() const { return RecordPath.extension() == ".wav" && !ScreenshotMode(); }
    bool Presenting() const { return Play || ScreenshotMode() || RecordingMode(); }
    bool Framed(bool settled) const { return settled && (ViewFramed || !Presenting()); }

    bool DurationElapsed(const Viewport &viewport) const {
        if (PlayDuration <= 0) return false;
        if (viewport.Recording && viewport.Recording->RemainingAudioFrames) return *viewport.Recording->RemainingAudioFrames == 0;
        const double elapsed = RecordingMode() ? double(CapturedFrameCount(viewport)) / RecordFps : ElapsedPlayTime;
        return elapsed >= PlayDuration;
    }

    // Emit capture actions before Project::Frame, after sizing the viewport.
    void EmitFrameActions(state::Registry &r, state::Entity viewport, bool settled, uvec2 extent) {
        settled = settled && MediaReady(r);
        if (!ViewFramed && Presenting() && extent != uvec2{}) {
            const bool framed = !r.view<const CameraOptics>().empty() ||
                action::scene::FrameGeometry(r, viewport, float(extent.x) / float(extent.y));
            ViewFramed = settled && framed;
        }
        // Arm the recorder before the first playback tick can reach the audio device.
        const bool ready = RenderMode() || RecordingMode() ? IsRecording(r.get<const Viewport>(viewport)) : Play;
        if (!PlaybackStarted && Framed(settled) && ready) {
            const auto &playback = r.get<const TimelinePlayback>(state::Document);
            if (!playback.Playing) action::Emit(action::timeline::TogglePlay{playback.CurrentFrame});
            PlaybackStarted = true;
            if (RecordingMode() && !FixedStep) NextCapture = SteadyClock::now();
        }
    }

    bool CaptureFrame(state::Registry &r, state::Entity viewport, bool settled) {
        bool done = false;
        settled = settled && MediaReady(r);
        if (settled && (RecordingMode() || ScreenshotMode())) {
            const auto &error = r.get<const Viewport>(viewport).SurfaceError;
            if (!error.empty()) {
                action::Fail(r, error);
                return true;
            }
        }
        if (ScreenshotMode() && !ScreenshotSaved && settled && !SwitchTowardChoice(r)) {
            ReportScreenshot(r, viewport, ScreenshotPath);
            if (auto name = RenderMode() ? SelectNextVariant(r) : std::nullopt) {
                std::ranges::replace(*name, '/', '-');
                ScreenshotPath = fs::path{RenderBasename.string() + "." + *name + ".webp"};
            } else {
                ScreenshotSaved = true;
                if (!RecordingMode() && PlayDuration <= 0) done = true;
            }
        }
        const auto &live = r.get<const Viewport>(viewport);
        if (RecordingMode() && settled) {
            if (!RecordingStarted) {
                RecordingStarted = true;
                StartRecording(r, viewport, RecordPath, RecordFps, RecordAudio, PlayDuration);
            }
            if (!IsRecording(live)) {
                // Early termination truncates the recording relative to its timeline.
                action::Fail(r, std::format("The recording to '{}' stopped after {} frames, before the capture ended.", RecordPath.string(), CapturedFrameCount(live)));
                done = true;
            }
        }
        const bool loop_end = r.get<const TimelinePlayback>(state::Document).CurrentFrame == r.get<const TimelineRange>(state::Document).EndFrame;
        if (IsRecording(live)) {
            if (FixedStep) {
                // Emit clip switches to avoid an extra playback tick from mid-loop Perform calls.
                CaptureRecordFrame(r, viewport);
                if (loop_end) {
                    if (RenderMode()) {
                        if (NextRenderClip < r.get<const Animations>(state::Document).Names.size()) action::Emit(action::animation::SelectAnimation{NextRenderClip++});
                        else done = true;
                    } else if (PlayDuration <= 0) {
                        done = true;
                    }
                }
            } else if (PlaybackStarted && SteadyClock::now() >= NextCapture) {
                CaptureRecordFrame(r, viewport);
                NextCapture += std::chrono::round<SteadyClock::duration>(std::chrono::duration<double>{1.0 / RecordFps});
            }
        } else if (FixedStep && !RecordingMode() && PlaybackStarted && PlayDuration <= 0 && loop_end) {
            // End duration-less fixed-step playback after one timeline loop.
            done = true;
        }
        return done;
    }

    bool Play;
    SceneStatus SeedStatus{SceneStatus::Ok};
    double PlayDuration;
    bool FixedStep;
    fs::path RecordPath, ScreenshotPath, RenderBasename;
    float RenderDt; // Fixed-step seconds per tick (one timeline frame).
    double RecordFps;
    bool RecordAudio;
    SteadyClock::time_point NextCapture;
    float ElapsedPlayTime{0}; // Elapsed simulation time for the playback limit
    uint32_t NextRenderClip{1};
    uint32_t NextRenderVariant{0};
    std::vector<std::pair<std::string, std::string>> ObjectVariantChoices; // Each object variant set and variant, captured after the document variants.
    std::map<std::pair<std::string, std::string>, std::string> Originals; // Initial variant by prim path and set name
    std::set<std::pair<std::string, std::string>> Switched; // Sets already switched for this choice, by prim path and name
    size_t NextObjectVariant{0};
    bool PlaybackStarted{false}, ScreenshotSaved{false}, ViewFramed{false}, RecordingStarted{false};
};

CaptureDriver BeginCaptureSession(state::Registry &r, const CaptureRequest &capture, const char *initial_file, bool empty, bool fixed_step) {
    // The load action cooks geometry too. Use the same subdivision rules
    // during load and replay, before we know whether a render is animated.
    auto &state = r.Resources.get<FrameState>();
    state.Capturing = !capture.RecordPath.empty() && capture.RecordPath.extension() != ".wav";
    state.RenderingStill = !capture.ScreenshotPath.empty() || !capture.RenderBasename.empty();
    const auto seeded = SeedScene(r, capture, initial_file, empty);
    std::error_code ec;
    if (const auto parent = capture.RenderBasename.parent_path(); !parent.empty()) fs::create_directories(parent, ec);
    if (seeded != SceneStatus::Ok || ec) {
        if (ec) action::Fail(r, "Cannot create capture directory: " + ec.message());
        const auto errors = ReportActionErrors(r);
        CaptureDriver failed{r, capture, false, fixed_step};
        failed.SeedStatus = std::max(seeded, errors);
        return failed;
    }
    if (capture.EditMode) {
        std::vector<state::Entity> meshes;
        for (const auto [entity, kind, _] : r.view<const ObjectKind, const ObjectGeometry>(state::Documents).each()) {
            if (kind.Value == ObjectType::Mesh) meshes.emplace_back(entity);
        }
        std::ranges::sort(meshes);
        if (!meshes.empty()) {
            Perform(r, action::selection::ApplyTreeSelection{
                           .Entities = meshes,
                           .SelectCount = uint32_t(meshes.size()),
                           .NavToActive = meshes.front(),
                           .Clear = action::selection::ApplyTreeSelection::ClearKind::All,
                       });
            Perform(r, action::view::SetInteractionMode{InteractionMode::Edit});
            Perform(r, action::view::SetEditMode{*capture.EditMode});
        }
    }
    if (capture.SelectAll) Perform(r, action::selection::SelectAll{});
    if (const auto *animations = !capture.RenderBasename.empty() ? r.try_get<const Animations>(state::Document) : nullptr; animations && !animations->Names.empty()) {
        Perform(r, action::animation::SelectAnimation{animations->Active});
    }
    if (capture.TimelineEnd > 0) {
        const double fps = r.get<const TimelineRange>(state::Document).Fps;
        Perform(r, action::timeline::SetEndFrame{int(std::ceil(capture.TimelineEnd * fps))});
    }
    CaptureDriver driver{r, capture, capture.Play, fixed_step};
    // Reset a playing document to its starting frame because capture starts playback after recording begins.
    if (driver.Presenting() && r.get<const TimelinePlayback>(state::Document).Playing) Perform(r, action::timeline::CancelPlay{});
    // Preserve the editor view for benchmark frames and screenshots.
    const auto viewport = FirstViewport(r);
    if (driver.Presenting() && capture.BenchFrames == 0) Perform(r, action::timeline::EnterPresentation{capture.Shading.has_value() || ExactOutput(r, viewport)});
    const auto apply = [&]<auto group, auto... fields>(const auto &settings) {
        (Perform(r, action::UpdateOf<group, fields>(viewport, settings.*fields)), ...);
    };
    if (capture.Rays.Enabled) {
        using Ray = RayTracingSettings;
        // Headless flags override these fields and preserve the loaded viewport's reflection setting.
        apply.operator()<&ViewportDisplay::RayTracing, &Ray::Enabled, &Ray::Samples, &Ray::Resolution, &Ray::FastGiResolution, &Ray::RefinementFrames, &Ray::MaxRoughness, &Ray::Diffuse, &Ray::FastGiDistance, &Ray::FastGiThickness, &Ray::Denoise>(capture.Rays);
    }
    if (capture.Shadows) apply.operator()<&ViewportDisplay::Shadows, &ShadowSettings::Enabled, &ShadowSettings::Samples, &ShadowSettings::RefinementFrames, &ShadowSettings::Transmission>(*capture.Shadows);
    if (capture.Overlays || ExactOutput(r, viewport)) Perform(r, action::UpdateOf<&ViewportDisplay::ShowOverlays>(viewport, capture.Overlays.value_or(false)));
    if (capture.LodErrorPixels >= 0.f) {
        Perform(r, action::UpdateOf<&ViewportDisplay::LodErrorPixels>(viewport, capture.LodErrorPixels));
    }
    // Authored renders and disposable headless jobs bypass workspace visibility. Screenshots of the live viewport keep it.
    auto &changes = r.Resources.get<SceneChanges>();
    changes.IgnoreFilters = driver.RenderMode() || driver.RecordingMode() || ExactOutput(r, viewport);
    if (changes.IgnoreFilters)
        for (auto scene : r.view<const ViewportFilters>()) changes.Filters.emplace(scene);
    r.Resources.get<FrameState>().FixedFrameStep = driver.FixedStep;
    // The viewport determines motion blur support for the active renderer.
    r.Resources.get<FrameState>().Capturing = driver.RecordingMode() && !driver.AudioOnly();
    r.Resources.get<FrameState>().RenderingStill = driver.ScreenshotMode();
    if (capture.Blur) {
        Perform(r, action::UpdateOf<&ViewportDisplay::MotionBlur>(viewport, capture.Blur));
    }
    if (capture.Shading || ExactOutput(r, viewport)) {
        Perform(r, action::view::SetViewportShading{viewport, capture.Shading.value_or(ViewportShadingMode::Rendered)});
    }
    if (capture.XRay && !XRayFlag(r.get<const ViewportDisplay>(viewport))) Perform(r, action::view::ToggleXRay{viewport});
    return driver;
}

void run(const char *initial_file, bool empty, const CaptureRequest &capture) {
    MacPlatform::InitPaths();

    MacPlatform::Window window;

    mtl::Gpu gpu;
    std::optional<Engine> engine;
    engine.emplace(gpu, true);
    auto &r = engine->R;
    const auto &ctx = r.Resources.get<const mtl::Context>();
    InitViewportMedia(r);
    // Continue interactive drawing during pipeline compilation and preserve every requested render or benchmark frame.
    const bool interactive = capture.RenderBasename.empty() && capture.BenchFrames == 0;
    if (interactive) r.Resources.emplace<usd::ExportReview>(FileDialog::ConfirmReplace);
    GetPipelines(r).Main.Compiler.Background = interactive;

    auto *const layer = window.Layer();
    layer->setDevice(ctx.Device.get());
    layer->setPixelFormat(mtl::Format::Color);
    // The layer manages drawable residency through the end of each frame.
    ctx.Queue->addResidencySet(layer->residencySet());
    // Disable present pacing for fixed-step rendering and throughput benchmarks.
    layer->setDisplaySyncEnabled(interactive);

    IMGUI_CHECKVERSION();
    ui::Context inputs;
    ui::CreateContext(inputs);
    ImPlot::CreateContext();

    auto &io = GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
    io.ConfigDebugIgnoreFocusLoss = true; // Keep input state across Cmd+Tab so in-flight gizmo drags survive focus loss.
    io.ConfigDragClickToInputText = true;
    // Reserve Ctrl+Tab for pose mode by disabling ImGui window cycling.
    GetCurrentContext()->ConfigNavWindowingKeyNext = GetCurrentContext()->ConfigNavWindowingKeyPrev = 0;

    ui::StyleColors();

    ui::MacBackend mac_backend{window};
    std::optional<mtl::ImGuiRenderer> ui;
    ui.emplace(r.Resources.get<mtl::LibraryCache>(), mtl::Format::Color);

    InitFonts();

    profile::Init(ctx);
    // Read the DPI scale from NewFrame before initializing DPI-scaled GPU state.
    mac_backend.NewFrame();
    r.Resources.get<FrameState>().DisplayFramebufferScale = std::bit_cast<vec2>(io.DisplayFramebufferScale);
    ProcessComponentEvents(r);

    if (const auto stored = LoadAudioOutputConfig()) r.Resources.get<AudioOutputConfig>() = *stored;
    // Fixed-step renders have a single audio producer driven by the video frame boundaries.
    if (capture.RenderBasename.empty()) ReconcileOutputDevice(r, r.Resources.emplace<AudioDeviceResource>(r));

    SampleTreesFuture = std::async(std::launch::async, BuildSampleTrees);

    auto driver = BeginCaptureSession(r, capture, initial_file, empty, /*fixed_step=*/false);
    BenchmarkDriver benchmark{r, capture};

    bool validation_requested = false;
#ifdef DEBUG_BUILD
    std::unique_ptr<ValidationSession> validation_session;
    std::optional<uint64_t> previous_ui_hash;
#endif
#ifdef VALIDATE_ACTIONS
    std::pair validated_revision{uint64_t{0}, RestoreGeneration};
#endif
    bool done{driver.SeedStatus != SceneStatus::Ok};
    uint8_t startup_frames_remaining{2};
    // Project commands after presentation can release viewport textures in this same frame.
    auto &last_frame = r.Resources.get<ViewportConsumerFence>().Value;
    int bench_ticks{0};
    while (!done) {
        const auto frame_pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        if (bench_ticks == 1) {
            profile::ReportCpuPhase("Scene load CPU timings");
            profile::ClearStats();
        }
        const profile::CpuScope frame_scope{"Frame"};
        const auto events = window.PollEvents();
        r.Resources.get<AudioSamples>().PressTime = events.PressTime;
        for (const auto &path : events.DroppedFiles) {
            if (IsProjectPath(path)) ApplyProjectCommand(r, {Command::Open, path}, validation_requested, window);
            else action::Emit(action::io::Load{.Path = path});
        }
        auto &frame_state = r.Resources.get<FrameState>();
        auto &pointer = inputs.Pointer;
        pointer.Sync(frame_state.InteractionRevision);
        pointer.PreciseWheelDelta = vec2{events.ScrollX, events.ScrollY};
        pointer.PreciseScrolling = events.PreciseScrolling;
        pointer.Magnification = events.Magnification;
        done = events.Quit;
        if (driver.DurationElapsed(r.get<const Viewport>(FirstViewport(r)))) done = true;

#ifdef DEBUG_BUILD
        const auto ui_revision = std::pair{Session(r).Revision, RestoreGeneration};
        const bool ui_has_staged = Session(r).HasStaged();
        const bool ui_has_pending_solves = HasPendingModalSolves(r);
#endif

        mac_backend.NewFrame();
        driver.ElapsedPlayTime += io.DeltaTime;
        // Use FrameState::DeltaTime for scene updates and wall-clock io.DeltaTime only for UI.
        r.Resources.get<FrameState>().DeltaTime = driver.FixedStep ? driver.RenderDt : io.DeltaTime;
        const auto *ui_focus = GImGui->NavWindow;
        NewFrame();
        if (IsMouseClicked(ImGuiMouseButton_Left)) {
            for (const auto [viewport, camera] : r.view<const ViewCameraState>().each()) {
                if (camera.Active.IsAnimating()) {
                    action::Post(action::view::StopCameraMotion{});
                    break;
                }
            }
        }

        const auto open_panels = BeginEditorFrame(r, layer, /*interactive=*/true);
        // Capture and benchmarks use the first viewport.
        const auto first_viewport = FirstViewport(r);
        const auto first_panel = std::ranges::find(open_panels, first_viewport, &OpenPanel::Entity);
        const auto new_logical_extent = first_panel != open_panels.end() ? first_panel->Extent : uvec2{};
        const bool viewport_settled = new_logical_extent != uvec2{} && new_logical_extent == r.get<const ViewportPanel>(first_viewport).Extent;
        if (capture.BenchFrames > 0 && viewport_settled) {
            benchmark.Apply(r, first_viewport, RenderExtentPx(r, first_viewport));
            if (++bench_ticks >= capture.BenchFrames) done = true;
        }
        // Give interaction gestures priority in the frame buffer.
        driver.EmitFrameActions(r, first_viewport, viewport_settled, new_logical_extent);
        if (pointer.BoxDrag) {
            const auto active = FindActiveViewport(r);
            const auto panel = std::ranges::find(open_panels, active, &OpenPanel::Entity);
            if (panel == open_panels.end() || panel->Extent != r.get<const ViewportPanel>(active).Extent || frame_state.DisplayFramebufferScale != std::bit_cast<vec2>(io.DisplayFramebufferScale)) {
                action::Commit();
                pointer.BoxDrag.reset();
            }
        }
        // Actions can invalidate all viewport references by adding or removing viewports.
        const auto command = Session(r).Frame();
        pointer.Sync(frame_state.InteractionRevision);
        frame_state.GizmoActive = pointer.Gizmo.IsUsing();
        ReportActionErrors(r);
        if (!pointer.BoxDrag) {
            for (const auto [viewport, camera] : r.view<const ViewCameraState>().each()) {
                if (camera.Active.IsAnimating()) r.patch<ViewCameraState>(viewport, [](ViewCameraState &state) { state.Active.Tick(); });
            }
        }
        // Finish actions against the displayed raster mapping before replacing it.
        frame_state.DisplayFramebufferScale = std::bit_cast<vec2>(io.DisplayFramebufferScale);
        for (const auto &panel : open_panels) {
            if (r.all_of<ViewportPanel>(panel.Entity) && panel.Extent != uvec2{} && panel.Extent != r.get<const ViewportPanel>(panel.Entity).Extent) {
                r.patch<ViewportPanel>(panel.Entity, [&](ViewportPanel &open) { open.Extent = panel.Extent; });
            }
        }

        // Submit updates and rendering before WaitForRender synchronizes image sampling.
        // Before resizing, wait for the previous UI frame to finish sampling the viewport.
        SubmitViewports(r);
        ui::DrawDocumentErrors(r);
        EndEditorFrame(r, open_panels);
        mac_backend.HonorMouseWarp();
        auto *draw_data = GetDrawData();
        const bool ui_gesture_settled = UiGestureSettled(ui_focus);
        if (const bool is_minimized = (draw_data->DisplaySize.x <= 0.0f || draw_data->DisplaySize.y <= 0.0f); !is_minimized) {
            WaitForRender(r);
            CompleteViewportImages(r);
            if (driver.CaptureFrame(r, FirstViewport(r), driver.Framed(viewport_settled))) done = true;

#ifdef DEBUG_BUILD
            const auto scene_revision = std::pair{Session(r).Revision, RestoreGeneration};
#ifdef VALIDATE_ACTIONS
            const bool validate = validation_requested || scene_revision != validated_revision;
#else
            const bool validate = validation_requested;
#endif
            // Require two identical live UI frames to match the stability criterion for the restored UI.
            const auto ui_hash = validate && !ui_has_staged && ui_revision == scene_revision ? std::optional{DrawDataHash(draw_data)} : std::nullopt;
            const bool ui_matches_scene = ui_revision == scene_revision && ui_hash && ui_hash == previous_ui_hash;
            previous_ui_hash = ui_hash;
            // Wait until transient progress indicators disappear before comparing frames.
            const bool validation_ready = validate && ui_gesture_settled && !ui_has_pending_solves && ReadyToValidate(r);
            const bool present_frame = !validation_ready || ui_matches_scene;
#else
            constexpr bool present_frame{true};
#endif

            [[maybe_unused]] uint64_t presented_frame{};
            if (present_frame) {
                if (const auto frame = RenderAndPresentFrame(ctx, *ui, layer, draw_data)) {
                    // ImGui makes newly bound dock nodes visible on the following frame.
                    if (startup_frames_remaining > 0 && --startup_frames_remaining == 0) {
                        (void)ctx.Wait(frame);
                        window.Show();
                    }
                    presented_frame = frame;
                    last_frame = frame;
                }
            }

#ifdef DEBUG_BUILD
            if (validation_ready && presented_frame && GetFrameCount() > 1 && viewport_settled && ViewportImageReady(r.get<const Viewport>(FirstViewport(r)))) {
                ValidateRoundTrip(r, layer, draw_data, validation_session, *ui, presented_frame);
                validation_requested = false;
#ifdef VALIDATE_ACTIONS
                validated_revision = scene_revision;
#endif
            }
#endif
        }

        if (command) ApplyProjectCommand(r, *command, validation_requested, window);
        static auto next_workspace_save = SteadyClock::now();
        if (ui_gesture_settled && (io.WantSaveIniSettings || SteadyClock::now() >= next_workspace_save)) {
            SaveWorkspace(r, /*force=*/false);
            io.WantSaveIniSettings = false;
            next_workspace_save = SteadyClock::now() + std::chrono::milliseconds{250};
        }
    }

    SaveWorkspace(r);
    Session(r).Save();
    if (!SaveAudioOutputConfig(r.Resources.get<const AudioOutputConfig>())) action::Fail(r, "Failed to save the audio output preference.");
    ReportActionErrors(r);
    (void)ctx.Wait(last_frame);

    r.Resources.erase<AudioDeviceResource>();
#ifdef DEBUG_BUILD
    validation_session.reset();
#endif
    profile::Report();
    profile::Deinit();
    ui.reset();
    engine.reset();

    mac_backend.Shutdown();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
}

SceneStatus RunHeadlessScene(state::Registry &r, const char *initial_file, bool empty, const CaptureRequest &capture) {
    // Initialize recorded inputs independently of the previous queued scene.
    auto &frame_state = r.Resources.get<FrameState>();
    frame_state.DeltaTime = 0;
    frame_state.FixedFrameStep = false;
    const auto scene_start = std::chrono::steady_clock::now();
    auto driver = BeginCaptureSession(r, capture, initial_file, empty, /*fixed_step=*/true);
    if (driver.SeedStatus != SceneStatus::Ok) {
        return driver.SeedStatus;
    }
    // Resolve the viewport after loading the project's workspace, defaulting to the window size.
    const auto viewport = FirstViewport(r);
    if (r.get<const ViewportPanel>(viewport).Extent == uvec2{}) r.patch<ViewportPanel>(viewport, [](ViewportPanel &panel) { panel.Extent = DefaultWindowSize; });
    if (!capture.Products.Directory.empty()) {
        auto request = capture.Products;
        if (!capture.CameraName.empty()) request.Camera = LookThroughCamera(r, viewport);
        while (!MediaReady(r)) {
            Session(r).Frame();
            if (ReportActionErrors(r) == SceneStatus::Failed) return SceneStatus::Failed;
        }
        if (auto written = WriteProducts(r, viewport, request); !written) {
            std::println(stderr, "Write products failed: {}", written.error());
            return SceneStatus::Failed;
        }
        return SceneStatus::Ok;
    }
    if (capture.Selection.VertexNormals) Perform(r, action::UpdateOf<&ViewportDisplay::Selection, &SelectionOverlays::VertexNormals>(viewport, true));
    if (capture.Selection.FaceNormals) Perform(r, action::UpdateOf<&ViewportDisplay::Selection, &SelectionOverlays::FaceNormals>(viewport, true));
    if (capture.Selection.BoundingBoxes) Perform(r, action::UpdateOf<&ViewportDisplay::Selection, &SelectionOverlays::BoundingBoxes>(viewport, true));
    if (capture.Selection.TetWireframe) Perform(r, action::UpdateOf<&ViewportDisplay::Selection, &SelectionOverlays::TetWireframe>(viewport, true));
    if (capture.VolumeBoxes != VolumeBoxes::None) Perform(r, action::UpdateOf<&ViewportDisplay::Volumes, &VolumeDisplay::Boxes>(viewport, capture.VolumeBoxes));
    if (capture.VolumeSlice) Perform(r, action::UpdateOf<&ViewportDisplay::Volumes, &VolumeDisplay::Slice>(viewport, true));

    frame_state.DeltaTime = driver.RenderDt;
    int bench_frames = capture.BenchFrames + capture.BenchSettle;
    int warmup_frames = capture.BenchWarmup;
    BenchmarkDriver benchmark{r, capture};
    std::ofstream camera_log;
    if (!capture.BenchCameras.empty()) {
        camera_log.open(capture.BenchCameras);
        if (!camera_log) throw std::runtime_error("Cannot open benchmark camera export");
        camera_log << std::setprecision(9);
    }
    std::ofstream recovery;
    std::chrono::steady_clock::time_point recovery_start;
    if (!capture.BenchRecovery.empty()) {
        recovery.open(capture.BenchRecovery);
        if (!recovery) throw std::runtime_error("Cannot open benchmark recovery log");
    }
    bool profile_cleared{false};
    bool submitted{false};
    bool done{false};
#ifdef VALIDATE_ACTIONS
    auto &validation_session = r.Resources.get<std::unique_ptr<ValidationSession>>();
    std::optional<std::pair<uint64_t, uint64_t>> validated_revision;
#endif
    std::chrono::steady_clock::time_point first_frame_at{};
    while (!done) {
        const auto frame_pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        if (driver.DurationElapsed(r.get<const Viewport>(viewport))) break;
        const auto extent = r.get<const ViewportPanel>(viewport).Extent;
        // Require a submission for this scene because workers retain images between jobs.
        const bool settled = submitted && ViewportImageReady(r.get<const Viewport>(viewport));
        if (settled && !warmup_frames && !profile_cleared) {
            if (profile::Enabled) {
                const auto ms_since_start = [scene_start](auto point) { return std::chrono::duration<float, std::milli>(point - scene_start).count(); };
                std::println(
                    "Scene ready: first frame {:.1f} ms, settled {:.1f} ms",
                    ms_since_start(first_frame_at), ms_since_start(std::chrono::steady_clock::now())
                );
            }
            profile::ReportCpuPhase("Scene load CPU timings");
            profile::ClearStats();
            profile_cleared = true;
        }
        {
            const profile::CpuScope scope{"Frame"};
            if (!warmup_frames && bench_frames > capture.BenchSettle && settled) benchmark.Apply(r, viewport, RenderExtentPx(r, viewport));
            driver.EmitFrameActions(r, viewport, settled, extent);
            Session(r).Frame();
            // Stop on failure to prevent errors from affecting later frames.
            if (ReportActionErrors(r) == SceneStatus::Failed) return SceneStatus::Failed;
            // Continue event processing while audio-only capture suppresses GPU rendering after initial framing.
            if (!driver.AudioOnly() || !driver.RecordingStarted) SubmitViewports(r);
            WaitForRender(r);
            // Measure each benchmark frame immediately and save captures after refinement.
            if (capture.BenchFrames > 0) CompleteViewportImages(r);
            else ConvergeViewportImages(r);
            if (!submitted) first_frame_at = std::chrono::steady_clock::now();
            submitted = true;
        }
        if (settled && warmup_frames > 0) {
            --warmup_frames;
            continue;
        }
#ifdef VALIDATE_ACTIONS
        const auto revision = std::pair{Session(r).Revision, RestoreGeneration};
        if (settled && revision != validated_revision && ReadyToValidate(r)) {
            const ValidationInputs inputs{
                .WorkingDir = Paths::Project(),
                .Workspace = CaptureWorkspace(r),
                .AudioOutput = r.Resources.get<const AudioOutputConfig>(),
                .Device = r.Resources.get<const AudioDeviceInfo>(),
                .DisplaySize = {float(DefaultWindowSize.x), float(DefaultWindowSize.y)},
                .FramebufferScale = std::bit_cast<ImVec2>(frame_state.DisplayFramebufferScale),
                .MousePos = {-FLT_MAX, -FLT_MAX},
            };
            auto *draw_data = RenderValidationApp(r, inputs);
            SubmitMaterialPreview(r);
            WaitForRender(r);
            ValidateRoundTrip(r, nullptr, draw_data, validation_session, *HeadlessValidationRenderer);
            validated_revision = revision;
        }
#endif
        if (bench_frames > 0) {
            if (settled && recovery.is_open() && bench_frames <= capture.BenchSettle + 1) {
                const int index = capture.BenchSettle + 1 - bench_frames;
                const auto now = std::chrono::steady_clock::now();
                if (index == 0) recovery_start = now;
                recovery << std::chrono::duration<double, std::milli>(now - recovery_start).count() << '\n';
                if (driver.ScreenshotMode()) {
                    const auto &path = driver.ScreenshotPath;
                    const auto numbered = std::format("{}-{:03}{}", path.stem().string(), index, path.extension().string());
                    if (auto saved = SaveScreenshot(r, viewport, path.parent_path() / numbered); !saved) throw std::runtime_error(saved.error());
                }
            }
            if (settled && camera_log.is_open()) {
                const auto &camera = r.get<const Viewport>(viewport).FrameView.Camera;
                const auto size = RenderExtentPx(r, viewport);
                camera_log << "{\"width\":" << size.x << ",\"height\":" << size.y;
                const auto matrix = [&](const char *name, const mat4 &m) {
                    camera_log << ",\"" << name << "\":[";
                    for (uint32_t row = 0; row < 4; ++row) {
                        camera_log << (row ? ",[" : "[");
                        for (uint32_t col = 0; col < 4; ++col) camera_log << (col ? "," : "") << m[col][row];
                        camera_log << "]";
                    }
                    camera_log << "]";
                };
                matrix("cameraToWorld", Inverse(camera.View()));
                matrix("projection", camera.Projection(AspectRatio(size)));
                camera_log << "}\n";
            }
            if (driver.RecordingMode() && driver.CaptureFrame(r, viewport, driver.Framed(settled))) done = true;
            if (settled && --bench_frames == 0) {
                if (driver.ScreenshotMode() && !recovery.is_open()) {
                    ReportScreenshot(r, viewport, driver.ScreenshotPath);
                }
                done = true;
            }
            if (!recovery.is_open() || bench_frames > capture.BenchSettle) RequestRender(r, /*disoccludes=*/false);
        } else {
            if (driver.CaptureFrame(r, viewport, driver.Framed(settled))) done = true;
            // End an idle headless run after one completed frame.
            if (!driver.Presenting() && settled) done = true;
        }
        driver.ElapsedPlayTime += frame_state.DeltaTime;
    }
    return !capture.RenderBasename.empty() || Session(r).Save() ? SceneStatus::Ok : SceneStatus::Failed;
}

void RunHeadlessEngine(auto &&scenes) {
    MacPlatform::InitPaths();
    const File::TemporaryDirectory temporary{fs::temp_directory_path()};
    if (temporary.Path.empty()) throw std::runtime_error("Cannot create headless working directory.");
    HeadlessDirectory = temporary.Path;

    mtl::Gpu gpu;
    Engine engine{gpu, true};
    auto &r = engine.R;
    const auto &ctx = gpu.get<const mtl::Context>();
#ifdef VALIDATE_ACTIONS
    ValidationUi ui;
    mtl::ImGuiRenderer renderer{r.Resources.get<mtl::LibraryCache>(), mtl::Format::Color};
    HeadlessValidationRenderer = &renderer;
    r.Resources.emplace<std::unique_ptr<ValidationSession>>();
    InitFonts();
    InitViewportMedia(r);
#endif
    profile::Init(ctx);
    r.Resources.get<FrameState>().DisplayFramebufferScale = {2, 2}; // Match Retina pixel density and DPI-scaled rendering.
    ProcessComponentEvents(r);

    scenes(r);

    WaitForRender(r);
#ifdef VALIDATE_ACTIONS
    r.Resources.erase<std::unique_ptr<ValidationSession>>();
    HeadlessValidationRenderer = nullptr;
#endif
    profile::Report();
    profile::Deinit();
    Paths::SetProject({});
    HeadlessDirectory.clear();
}

SceneStatus FinishHeadlessScene(state::Registry &r, SceneStatus status) {
    QuiesceScene(r);
    for (const auto [_, viewport] : r.view<Viewport>().each()) viewport.Recording.reset();
    EndAudioCapture(r);
    const auto working = Paths::Project(); // NOLINT(performance-unnecessary-copy-initialization) SetProject replaces the referenced path.
    const bool closed = Session(r).Close();
    const auto errors = ReportActionErrors(r);
    Paths::SetProject({});
    std::error_code ec;
    if (!working.empty()) fs::remove_all(working, ec);
    return std::max(status, closed ? errors : SceneStatus::Failed);
}

bool RunHeadless(const char *initial_file, bool empty, const CaptureRequest &capture) {
    bool ok = true;
    RunHeadlessEngine([&](state::Registry &r) {
        ok = FinishHeadlessScene(r, RunHeadlessScene(r, initial_file, empty, capture)) == SceneStatus::Ok;
    });
    return ok;
}

struct LaunchOptions {
    std::string InitialFile{};
    bool Empty{false}, Headless{false};
    fs::path RenderQueue{};
    CaptureRequest Capture;
};

std::expected<LaunchOptions, int> ParseLaunchOptions(std::span<const std::string> args, CaptureRequest capture_defaults = {}) {
    const auto looks_numeric = [](std::string_view s) {
        return !s.empty() && std::isdigit(uint8_t(s[0]));
    };

    LaunchOptions options{.Capture = std::move(capture_defaults)};
    auto &[initial_file, empty, headless, render_queue, capture] = options;
    const auto shadows = [&capture]() -> ShadowSettings & { return capture.Shadows ? *capture.Shadows : capture.Shadows.emplace(); };
    for (auto it = args.begin(); it != args.end(); ++it) {
        const std::string_view a{*it};
        if (a == "--help" || a == "-h") {
            std::println("{}", Usage);
            return std::unexpected(0);
        }
        if (a == "--play") {
            capture.Play = true;
            if (std::next(it) != args.end() && looks_numeric(*std::next(it))) capture.PlayDuration = std::atof((++it)->c_str());
        } else if (a == "--record" && std::next(it) != args.end()) {
            capture.RecordPath = *++it;
        } else if (a == "--record-audio") {
            capture.RecordAudio = true;
        } else if (a == "--screenshot" && std::next(it) != args.end()) {
            capture.ScreenshotPath = *++it;
        } else if (a == "--render" && std::next(it) != args.end()) {
            capture.RenderBasename = *++it;
        } else if (a == "--render-queue" && std::next(it) != args.end()) {
            render_queue = *++it;
        } else if (a == "--empty") {
            empty = true;
        } else if (a == "--headless") {
            headless = true;
        } else if (a == "--no-overlays") {
            capture.Overlays = false;
        } else if (a == "--overlays") {
            capture.Overlays = true;
        } else if (a == "--edit" && std::next(it) != args.end()) {
            const std::string_view mode{*++it};
            if (mode == "vertex") capture.EditMode = Element::Vertex;
            else if (mode == "edge") capture.EditMode = Element::Edge;
            else if (mode == "face") capture.EditMode = Element::Face;
            else {
                std::println(stderr, "Unknown edit element '{}'.", mode);
                return std::unexpected(1);
            }
        } else if (a == "--lod-error" && std::next(it) != args.end()) {
            capture.LodErrorPixels = std::stof(std::string{*++it});
        } else if (a == "--xray") {
            capture.XRay = true;
        } else if (a == "--select-all") {
            capture.SelectAll = true;
        } else if (a == "--display" && std::next(it) != args.end()) {
            const std::string_view names{*++it};
            for (size_t start = 0; start <= names.size();) {
                const auto end = std::min(names.find(',', start), names.size());
                const auto item = names.substr(start, end - start);
                start = end + 1;
                if (item == "vertex-normals") capture.Selection.VertexNormals = true;
                else if (item == "face-normals") capture.Selection.FaceNormals = true;
                else if (item == "bounds") capture.Selection.BoundingBoxes = true;
                else if (item == "tet-wireframe") capture.Selection.TetWireframe = true;
                else if (item == "volume-bounds") capture.VolumeBoxes = VolumeBoxes::Bounds;
                else if (item == "volume-bricks") capture.VolumeBoxes = VolumeBoxes::Bricks;
                else if (item == "volume-slice") capture.VolumeSlice = true;
                else {
                    std::println(stderr, "Unknown display overlay '{}'.", item);
                    return std::unexpected(1);
                }
            }
        } else if (a == "--fps" && std::next(it) != args.end()) {
            capture.Fps = std::atof((++it)->c_str());
        } else if (a == "--timeline-end" && std::next(it) != args.end()) {
            capture.TimelineEnd = std::atof((++it)->c_str());
        } else if (a == "--motion-blur" && std::next(it) != args.end()) {
            const std::string_view method = *++it;
            capture.Blur = method == "off" ? MotionBlur{.Shutter = 0.f} : method == "fast" ? MotionBlur{} :
                                                                                             MotionBlur{.Steps = uint8_t(std::clamp(std::atoi(method.data()), 1, 64)), .Method = MotionBlurMethod::FullSampling};
        } else if (a == "--frames" && std::next(it) != args.end()) {
            capture.BenchFrames = std::atoi((++it)->c_str());
        } else if (a == "--bench-warmup" && std::next(it) != args.end()) {
            capture.BenchWarmup = std::clamp(std::atoi((++it)->c_str()), 0, 4096);
        } else if (a == "--bench-recovery" && std::next(it) != args.end()) {
            capture.BenchRecovery = *++it;
        } else if (a == "--bench-settle" && std::next(it) != args.end()) {
            capture.BenchSettle = std::clamp(std::atoi((++it)->c_str()), 0, 4096);
        } else if (a == "--bench-action" && std::next(it) != args.end()) {
            const std::string_view action{*++it};
            if (action == "steady") capture.BenchAction = CaptureRequest::BenchmarkAction::Steady;
            else if (action == "orbit") capture.BenchAction = CaptureRequest::BenchmarkAction::Orbit;
            else if (action == "transform") capture.BenchAction = CaptureRequest::BenchmarkAction::Transform;
            else if (action == "drag") capture.BenchAction = CaptureRequest::BenchmarkAction::Drag;
            else if (action == "animation") capture.BenchAction = CaptureRequest::BenchmarkAction::Animation;
            else if (action == "material") capture.BenchAction = CaptureRequest::BenchmarkAction::Material;
            else if (action == "visibility") capture.BenchAction = CaptureRequest::BenchmarkAction::Visibility;
            else if (action == "box-select") capture.BenchAction = CaptureRequest::BenchmarkAction::BoxSelect;
            else if (action == "box-select-orbit") capture.BenchAction = CaptureRequest::BenchmarkAction::BoxSelectOrbit;
            else if (action == "pick-cycle") capture.BenchAction = CaptureRequest::BenchmarkAction::PickCycle;
            else {
                std::println(stderr, "Unknown benchmark action '{}'.", action);
                return std::unexpected(1);
            }
        } else if (a == "--bench-action-count" && std::next(it) != args.end()) {
            capture.BenchActionCount = uint32_t(std::max(1, std::atoi((++it)->c_str())));
        } else if (a == "--render-pass" && std::next(it) != args.end()) {
            capture.Products.Pass = *++it;
        } else if (a == "--write-products" && std::next(it) != args.end()) {
            capture.Products.Directory = *++it;
            if (capture.Products.Directory.empty()) return std::unexpected(1);
        } else if (a == "--overwrite") {
            capture.Products.Overwrite = true;
        } else if (a == "--frame-range" && args.end() - it > 2) {
            auto &range = capture.Products.Frames.emplace();
            for (auto &frame : range) {
                const auto &str = *++it;
                const auto [end, ec] = std::from_chars(str.data(), str.data() + str.size(), frame);
                if (ec != std::errc{} || end != str.data() + str.size()) {
                    std::println(stderr, "Invalid output frame {}", str);
                    return std::unexpected(1);
                }
            }
        } else if (a == "--render-settings" && std::next(it) != args.end()) {
            capture.Products.Settings = *++it;
        } else if (a == "--render-product" && std::next(it) != args.end()) {
            capture.Products.Product = *++it;
        } else if (a == "--camera" && std::next(it) != args.end()) {
            capture.CameraName = *++it;
        } else if (a == "--shading" && std::next(it) != args.end()) {
            const std::string_view mode{*++it};
            capture.Shading = mode == "wireframe" ? ViewportShadingMode::Wireframe :
                mode == "solid"                   ? ViewportShadingMode::Solid :
                mode == "preview"                 ? ViewportShadingMode::MaterialPreview :
                                                    ViewportShadingMode::Rendered;
        } else if (a == "--ray-tracing" && std::next(it) != args.end()) {
            capture.Rays.Enabled = true;
            capture.Rays.Samples = uint8_t(std::clamp(std::atoi((++it)->c_str()), 1, 64));
        } else if (a == "--shadow-samples" && std::next(it) != args.end()) {
            shadows().Samples = uint8_t(std::clamp(std::atoi((++it)->c_str()), 1, 64));
        } else if ((a == "--ray-resolution" || a == "--ray-gi-resolution") && std::next(it) != args.end()) {
            const auto &mode = *++it;
            auto &resolution = a == "--ray-resolution" ? capture.Rays.Resolution : capture.Rays.FastGiResolution;
            if (mode == "full") resolution = RayTracingResolution::Full;
            else if (mode == "half") resolution = RayTracingResolution::Half;
            else if (mode == "quarter") resolution = RayTracingResolution::Quarter;
            else {
                std::println(stderr, "Invalid ray resolution: {}", mode);
                return std::unexpected(1);
            }
        } else if ((a == "--ray-refinement-frames" || a == "--shadow-refinement-frames") && std::next(it) != args.end()) {
            const auto &value = *++it;
            unsigned frames{};
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), frames);
            if (error != std::errc{} || end != value.data() + value.size() || frames < 1u || frames > 4096u) {
                std::println(stderr, "Refinement frames must be an integer between 1 and 4096: {}", value);
                return std::unexpected(1);
            }
            (a == "--ray-refinement-frames" ? capture.Rays.RefinementFrames : shadows().RefinementFrames) = frames;
        } else if (a == "--ray-roughness" && std::next(it) != args.end()) {
            const auto &value = *++it;
            float roughness{};
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), roughness);
            if (error != std::errc{} || end != value.data() + value.size() || !std::isfinite(roughness) || roughness < 0.f || roughness > 1.f) {
                std::println(stderr, "Ray roughness must be a finite number between zero and one: {}", value);
                return std::unexpected(1);
            }
            capture.Rays.MaxRoughness = roughness;
        } else if (a == "--ray-fast-gi") {
            if (capture.Rays.Diffuse != DiffuseLighting::RayTraced) capture.Rays.Diffuse = DiffuseLighting::FastGI;
        } else if (a == "--ray-gi-distance" && std::next(it) != args.end()) {
            capture.Rays.FastGiDistance = std::clamp(std::stof(*++it), .01f, 1000.f);
        } else if (a == "--ray-gi-thickness" && std::next(it) != args.end()) {
            capture.Rays.FastGiThickness = std::clamp(std::stof(*++it), 0.f, 10.f);
        } else if (a == "--ray-diffuse") {
            capture.Rays.Diffuse = DiffuseLighting::RayTraced;
        } else if (a == "--opaque-shadows") {
            shadows().Transmission = false;
        } else if (a == "--no-shadows") {
            shadows().Enabled = false;
        } else if (a == "--ray-raw") {
            capture.Rays.Denoise = false;
        } else if (a == "--bench-cameras" && std::next(it) != args.end()) {
            capture.BenchCameras = *++it;
#ifdef PROFILE_BUILD
        } else if (a == "--profile") {
            profile::Enable(true);
        } else if (a == "--profile-json" && std::next(it) != args.end()) {
            profile::Enable(true);
            profile::JsonPath = *++it;
#else
        } else if (a == "--profile" || a == "--profile-json") {
            std::println(stderr, "'{}' needs a build with PROFILE=1.", a);
            return std::unexpected(1);
#endif
        } else if (a.starts_with('-')) {
            std::println(stderr, "Unknown option '{}'. Run with --help for the option list.", a);
            return std::unexpected(1);
        } else if (initial_file.empty()) {
            initial_file = *it;
        }
    }
    if (!capture.Products.Settings.empty() && !capture.Products.Pass.empty()) {
        std::println(stderr, "Choose either --render-settings or --render-pass");
        return std::unexpected(1);
    }
    if ((capture.Products.Frames || capture.Products.Overwrite) && capture.Products.Directory.empty()) {
        std::println(stderr, "--frame-range and --overwrite require --write-products");
        return std::unexpected(1);
    }
    if (!capture.Products.Directory.empty() && (!headless || !capture.RecordPath.empty() || !capture.ScreenshotPath.empty() || !capture.RenderBasename.empty() || !render_queue.empty() || capture.BenchFrames || capture.Play)) {
        std::println(stderr, "Use --write-products with --headless and no other capture mode");
        return std::unexpected(1);
    }
    if (capture.BenchSettle && (!headless || capture.BenchFrames <= 0 || capture.BenchFrames > INT_MAX - capture.BenchSettle)) {
        std::println(stderr, "--bench-settle requires --headless and a positive --frames count within the integer limit");
        return std::unexpected(1);
    }
    if (!capture.BenchRecovery.empty() && (!capture.BenchSettle || !capture.RecordPath.empty() || capture.Play)) {
        std::println(stderr, "--bench-recovery requires --bench-settle and no playback or recording");
        return std::unexpected(1);
    }
    if (capture.BenchWarmup && (!headless || capture.BenchFrames <= 0 || capture.Play || !capture.RecordPath.empty())) {
        std::println(stderr, "--bench-warmup requires --headless, a positive --frames count, and no --play or recording");
        return std::unexpected(1);
    }
    if (!std::isfinite(capture.Fps) || capture.Fps <= 0) capture.Fps = 60;
    if (capture.RecordPath.extension() == ".wav") capture.RecordAudio = true;
    if (!capture.RenderBasename.empty() && (!capture.RecordPath.empty() || !capture.ScreenshotPath.empty())) {
        std::println(stderr, "--render cannot be combined with --record or --screenshot");
        return std::unexpected(1);
    }
    if (!render_queue.empty() && (!initial_file.empty() || !capture.RenderBasename.empty() || !capture.RecordPath.empty() || !capture.ScreenshotPath.empty())) {
        std::println(stderr, "--render-queue cannot be combined with a scene file or capture flags");
        return std::unexpected(1);
    }

    return options;
}

// Each numbered .job file lists an output basename followed by one argument per line.
// Report the job index and status at start and completion.
struct RenderJob {
    size_t Index;
    fs::path OutBasename;
    std::vector<std::string> Args{};
};

// Atomically rename and return the next pending job.
std::optional<RenderJob> ClaimRenderJob(const fs::path &spool) {
    std::vector<fs::path> pending;
    std::error_code ec;
    for (const auto &entry : fs::directory_iterator{spool, ec}) {
        if (entry.path().extension() == ".job") pending.emplace_back(entry.path());
    }
    std::ranges::sort(pending);
    for (const auto &path : pending) {
        auto claimed = path;
        claimed += ".claimed";
        std::error_code rename_ec;
        fs::rename(path, claimed, rename_ec);
        if (rename_ec) continue;
        std::ifstream in{claimed};
        std::string line;
        if (!std::getline(in, line)) continue;
        RenderJob job{.Index = std::stoull(path.stem().string()), .OutBasename = std::move(line)};
        while (std::getline(in, line)) job.Args.push_back(std::move(line));
        return job;
    }
    return std::nullopt;
}

// Reuse one engine with separate scene logs and stop on failure to prevent state from affecting subsequent jobs.
bool RunHeadlessQueue(const fs::path &spool, const CaptureRequest &harness) {
    bool succeeded = true;
    RunHeadlessEngine([&](state::Registry &r) {
        const int launcher_out = ::dup(STDOUT_FILENO), launcher_err = ::dup(STDERR_FILENO);
        for (std::optional<RenderJob> job; succeeded && (job = ClaimRenderJob(spool));) {
            const auto begin = SteadyClock::now();
            const auto out = job->OutBasename.string();
            std::println(R"({{"job":{},"status":"started"}})", job->Index);
            std::fflush(stdout);
            std::fflush(stderr);
            if (const int log_fd = ::open((out + ".log").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644); log_fd >= 0) {
                ::dup2(log_fd, STDOUT_FILENO);
                ::dup2(log_fd, STDERR_FILENO);
                ::close(log_fd);
            }
            auto status = SceneStatus::Failed;
            if (const auto options = ParseLaunchOptions(job->Args, harness)) {
                const auto &file = options->InitialFile;
                status = RunHeadlessScene(r, file.empty() ? nullptr : file.c_str(), options->Empty, options->Capture);
            }
            status = FinishHeadlessScene(r, status);
            succeeded &= status != SceneStatus::Failed;
            std::fflush(stdout);
            std::fflush(stderr);
            ::dup2(launcher_out, STDOUT_FILENO);
            ::dup2(launcher_err, STDERR_FILENO);
            std::println(R"({{"job":{},"status":"{}","seconds":{:.2f}}})", job->Index, std::array{"ok", "unsupported", "failed"}[size_t(status)], ElapsedMs(begin) / 1000.0);
            std::fflush(stdout);
        }
        ::close(launcher_out);
        ::close(launcher_err);
    });
    return succeeded;
}
} // namespace

int main(int argc, char **argv) {
    const auto autorelease_pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

    std::set_terminate([]() {
        try {
            if (const auto eptr = std::current_exception()) std::rethrow_exception(eptr);
            std::println(stderr, "Terminated without an active exception");
        } catch (const std::exception &e) {
            std::println(stderr, "{}", e.what());
        } catch (...) {
            std::println(stderr, "Unhandled unknown exception");
        }
        std::abort();
    });

    const auto options = ParseLaunchOptions(std::vector<std::string>{argv + 1, argv + argc});
    if (!options) return options.error();
    const auto &[file, empty, headless, render_queue, capture] = *options;
    const char *initial_file = file.empty() ? nullptr : file.c_str();

    bool headless_ok = true;
    if (!render_queue.empty()) headless_ok = RunHeadlessQueue(render_queue, capture);
    else if (headless) headless_ok = RunHeadless(initial_file, empty, capture);
    else run(initial_file, empty, capture);
    return !headless_ok || VideoRecorder::AnyFailed() ? 1 : 0;
}
