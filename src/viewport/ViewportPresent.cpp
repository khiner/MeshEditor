#include "viewport/Viewport.h"

#include "Camera.h"
#include "animation/Keying.h"
#include "audio/AudioSystem.h"
#include "metal/ImGuiTexture.h"
#include "render/GpuBuffers.h"
#include "render/Pipelines.h"
#include "render/Textures.h"
#include "state/Registry.h"
#include "ui/Context.h"
#include "ui/ReportsUi.h"
#include "viewport/FrameState.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/ViewportComponents.h"
#include "viewport/ViewportIcons.h"
#include "viewport/ViewportUi.h"

#include <cmath>
#include <print>

namespace {

std::pair<uvec2, mtl::Extent2D> GetCaptureRegion(const state::Registry &r, state::Entity viewport) {
    const auto full = r.get<const Viewport>(viewport).Targets.Screen->FinalColorImage.Extent;
    const auto output = OutputOf(r, viewport);
    if (output.Fields.Camera == state::Null || output.Exact) return {{0, 0}, full};

    const auto cam_aspect = AspectRatio(LookThroughLens(r, viewport, output));
    const auto ratio = LookThroughFrameRatio(cam_aspect, float(full.Width) / float(full.Height));
    // yuv420p requires even width and height.
    // An aperture ratio rounded down by one ulp must not remove a column from both sides.
    const auto w = uint32_t(std::nextafter(float(full.Height) * cam_aspect * ratio, INFINITY)) & ~1u;
    const auto h = uint32_t(float(full.Height) * ratio) & ~1u;
    return {{(full.Width - w) / 2, (full.Height - h) / 2}, {w, h}};
}
} // namespace

void InitViewportMedia(state::Registry &r) {
    LoadViewportIcons(r);
}

void DisplayViewport(state::Registry &r, state::Entity viewport, bool active) {
    auto &dl = *ImGui::GetWindowDrawList();
    dl.ChannelsSetCurrent(0);
    const auto p = ImGui::GetCursorScreenPos();
    const auto extent = r.get<const ViewportPanel>(viewport).Extent;
    if (const auto &targets = r.get<const Viewport>(viewport).Targets; targets.Screen) {
        const auto image = ViewportImageRect(r, viewport);
        dl.AddImage(mtl::ImGuiTextureId(*targets.Screen->FinalColorImage), std::bit_cast<ImVec2>(image.pos), std::bit_cast<ImVec2>(image.max()));
    }

    dl.ChannelsSetCurrent(1);
    auto &frame = ui::Context::Current().Pointer;
    DrawOverlay(r, frame, viewport, active);
    const auto &live = r.get<const Viewport>(viewport);
    // Status and report lines stack upward from the lower left corner.
    constexpr float Margin{8};
    ImVec2 lower_left{p.x + Margin, p.y + float(extent.y) - Margin};
    // Hide the indicator when compilation finishes by the next frame.
    if (live.Compiling && GetPipelines(r).Main.Compiler.Compiling()) {
        dl.AddText(lower_left - ImVec2{0, ImGui::GetTextLineHeight()}, IM_COL32(255, 190, 90, 255), "Compiling shaders");
        lower_left.y -= ImGui::GetTextLineHeightWithSpacing();
    }
    if (active && ui::DrawReportLine(r, lower_left, {std::max(float(extent.x) - 2 * Margin, 0.f), std::max(lower_left.y - p.y - Margin, 0.f)})) frame.OverlayControlsHovered = true;
}

// Recording state changes outside Apply and is excluded from replay.
void StartRecording(state::Registry &r, state::Entity viewport, const std::filesystem::path &path, double fps, bool with_audio, double duration) {
    auto &live = r.edit<Viewport>(viewport);
    live.Recording.reset();
    EndAudioCapture(r);
    if (!live.Targets.Screen) {
        std::println(stderr, "StartRecording: render resources not ready");
        return;
    }
    const auto region = GetCaptureRegion(r, viewport);
    if (ExactOutput(r, viewport) && path.extension() != ".wav" && (region.second.Width & 1u)) {
        std::println(stderr, "Video recording requires an even output width.");
        return;
    }
    const auto camera = LookThroughCamera(r, viewport);
    const float camera_aspect = camera != state::Null ? AspectRatio(ViewLens(r.get<const CameraOptics>(camera))) : 0.f;
    const auto &ctx = r.Resources.get<const mtl::Context>();
    // Zero selects video-only encoding.
    // Render one audio frame per captured video frame when live device capture is unavailable.
    const auto device_rate = with_audio ? BeginAudioCapture(r) : 0u;
    // Match the modal bank rate at any AUDIO_SAMPLE_RATE for headless capture.
    const auto offline_rate = with_audio && device_rate == 0 ? DeviceSampleRate(r) : 0u;
    const auto audio_rate = device_rate ? device_rate : offline_rate;
    // Use device units for video playback and pascals for WAV measurements.
    const bool monitor = with_audio && path.extension() != ".wav";
    live.Recording.emplace(VideoRecording{.Recorder = std::make_unique<VideoRecorder>(ctx, GetPipelines(r).VideoYuv, path, region.first.x, region.first.y, region.second, fps, audio_rate, ExactOutput(r, viewport) ? ViewCameraOf(r, viewport).PixelAspect : 1.f), .Region = region, .CameraAspect = camera_aspect, .Monitor = monitor, .OfflineRate = offline_rate, .Fps = fps, .Origin = animation::CurrentSeconds(r)});
    if (duration > 0 && path.extension() == ".wav") live.Recording->RemainingAudioFrames = AudioFrame(duration, audio_rate);
}

uint64_t CapturedFrameCount(const Viewport &viewport) {
    const auto &rec = viewport.Recording;
    return rec && rec->Recorder ? rec->Recorder->CapturedFrameCount() : 0;
}

void CaptureRecordFrame(state::Registry &r, state::Entity viewport) {
    auto &live = r.edit<Viewport>(viewport);
    const auto &targets = live.Targets;
    auto &rec = live.Recording;
    if (!rec || !rec->Recorder || !rec->Recorder->IsActive() || !targets.Screen) return;
    if (GetCaptureRegion(r, viewport) != rec->Region) {
        std::println(stderr, "Viewport: capture region changed; stopping recording.");
        rec->Recorder->Stop();
        return;
    }
    // Drain all device audio produced since the last frame to preserve wall-clock duration.
    // A no-op when recording without audio.
    rec->Drained.clear();
    if (rec->OfflineRate > 0) {
        // Round the boundaries of each frame so fractional samples never accumulate.
        const auto sample = [&](uint64_t frame) { return AudioFrame(rec->Origin + double(frame) / rec->Fps, rec->OfflineRate); };
        const auto frame = rec->Recorder->CapturedFrameCount();
        const auto count = std::min<uint64_t>(sample(frame + 1) - sample(frame), rec->RemainingAudioFrames.value_or(UINT64_MAX));
        RenderAudioOffline(r, rec->Drained, uint32_t(count));
    } else if (!DrainAudioCapture(r, rec->Drained)) {
        std::println(stderr, "Device audio stopped or overran the recording buffer. Recording stopped.");
        rec->Recorder->Stop();
        EndAudioCapture(r);
        return;
    }
    if (auto &remaining = rec->RemainingAudioFrames) {
        const auto count = std::min(*remaining, uint64_t(rec->Drained.size() / OutputChannels));
        rec->Drained.resize(count * OutputChannels);
        *remaining -= count;
    }
    if (rec->Monitor) MonitorFrames(r, rec->Drained, rec->Limiter);
    rec->Recorder->CaptureAudio(rec->Drained);
    rec->Recorder->CaptureFrame(targets.Screen->FinalColorImage);
}

std::expected<ViewportImageRgba8, std::string> ReadbackViewportImage(state::Registry &r, state::Entity viewport) {
    const auto &targets = r.get<const Viewport>(viewport).Targets;
    if (!targets.Screen) return std::unexpected{"render resources not ready"};

    const auto [offset, extent] = GetCaptureRegion(r, viewport);
    if (extent.Width == 0 || extent.Height == 0) return std::unexpected{"viewport extent is zero"};

    const auto &ctx = r.Resources.get<const mtl::Context>();
    auto pixels = ReadbackImageRgba8(ctx, targets.Screen->FinalColorImage, offset.x, offset.y, extent);
    // Swap red and blue for BGRA Format::Color.
    for (size_t i = 0; i < pixels.size(); i += 4) std::swap(pixels[i], pixels[i + 2]);

    return ViewportImageRgba8{std::move(pixels), extent.Width, extent.Height};
}

std::string DebugBufferHeapUsage(const state::Registry &r) {
    return r.Resources.get<const GpuBuffers>().Ctx.DebugHeapUsage();
}
