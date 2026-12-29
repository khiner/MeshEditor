#include "audio/AudioDevice.h"
#include "audio/AudioGraphRender.h"
#include "audio/AudioQueries.h"
#include "audio/ContactScene.h"
#include "scene/Entity.h"
#include "selection/SelectionComponents.h"
#include "timeline/Timeline.h"
#include "viewport/InteractionComponents.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/Viewport.h"
namespace fs = std::filesystem;
uint32_t DeviceSampleRate(const state::Registry &r) {
    const auto *info = r.Resources.find<const AudioDeviceInfo>();
    if (info && info->SampleRate) return info->SampleRate;
    // AUDIO_SAMPLE_RATE overrides the 48 kHz default when no device provides a rate.
    static const uint32_t fallback = [] {
        const char *env = std::getenv("AUDIO_SAMPLE_RATE");
        const auto rate = env ? std::atoi(env) : 0;
        return rate > 0 ? uint32_t(rate) : 48'000u;
    }();
    return fallback;
}
double StrikeSeconds(const state::Registry &r) {
    const auto &playback = r.get<const TimelinePlayback>(state::Document);
    const auto &range = r.get<const TimelineRange>(state::Document);
    const auto &audio = r.Resources.get<const AudioSamples>();
    if (playback.Playing && !playback.Reverse && audio.Live->Transport->Seek.load() == INT64_MIN) {
        if (const auto t = audio.Clock.At(audio.PressTime))
            return std::clamp(*t, (range.StartFrame - 1.) / range.Fps, std::nextafter(range.EndFrame / range.Fps, -INFINITY));
    }
    return (playback.CurrentFrame - 1.) / range.Fps;
}

uint32_t DeviceCallbackFrames(const state::Registry &r) {
    const auto *info = r.Resources.find<const AudioDeviceInfo>();
    return info && info->CallbackFrames ? info->CallbackFrames : AudioBlock;
}

ModalSolveSettings DefaultModalSettings(const state::Registry &r, state::Entity e) {
    if (const auto *modes = r.try_get<const ModalModes>(e); modes && !modes->Vertices.empty()) return {.Points = ImpactPoints::ExistingModelPoints};
    if (r.all_of<VertexSamples>(e)) return {.Points = ImpactPoints::SampleVertices};
    return {};
}

uint32_t ActiveMeshVertex(const state::Registry &r, state::Entity mesh) {
    if (r.get<const Interaction>(state::Document).Mode != InteractionMode::Edit) {
        const auto *active = r.try_get<const MeshActiveVertex>(mesh);
        return active ? active->Handle : InvalidOffset;
    }
    if (r.get<const EditMode>(state::Document).Value != Element::Vertex || !r.all_of<MeshElementSelection>(mesh)) return InvalidOffset;
    const auto *active = r.try_get<const MeshActiveElement>(mesh);
    auto vertex = active ? active->Handle : InvalidOffset;
    const auto selected = r.Resources.get<const MeshStore>().GetSelectedElements(GetMesh(r, mesh).GetStoreId(), Element::Vertex);
    // MeshActiveElement can outlive its selection.
    if (!selected.Contains(vertex)) {
        if (selected.Count() != 1) return InvalidOffset;
        selected.ForEach([&](uint32_t v) { vertex = v; });
    }
    return vertex;
}

std::vector<uint32_t> SelectedSoundVertices(const state::Registry &r, state::Entity mesh) {
    const auto mode = r.get<const Interaction>(state::Document).Mode;
    if (mode == InteractionMode::Excite) {
        if (const auto *active = r.try_get<const MeshActiveVertex>(mesh)) return {active->Handle};
    }
    std::vector<uint32_t> vertices;
    if (mode == InteractionMode::Edit && r.all_of<MeshElementSelection>(mesh)) {
        const auto selected = r.Resources.get<const MeshStore>().GetSelectedElements(GetMesh(r, mesh).GetStoreId(), Element::Vertex);
        vertices.reserve(selected.Count());
        selected.ForEach([&](uint32_t vertex) { vertices.push_back(vertex); });
    }
    return vertices;
}

void KeepSamplePoints(ModalModes &modes, std::span<const uint32_t> points) {
    KeepSamplePoints(modes.Vertices, points);
    KeepSamplePoints(modes.Positions, points);
    KeepSamplePoints(modes.Shapes, points);
    std::vector<uint32_t> indices;
    for (size_t t = 0; t + 3 <= modes.Indices.size(); t += 3) {
        const auto triangle = std::span{modes.Indices}.subspan(t, 3);
        if (!std::ranges::all_of(triangle, [&](uint32_t i) { return std::ranges::binary_search(points, i); })) continue;
        for (const auto i : triangle) indices.push_back(uint32_t(std::ranges::lower_bound(points, i) - points.begin()));
    }
    modes.Indices = std::move(indices);
}

std::optional<ModalModes> DisplayedModes(const state::Registry &r, state::Entity e) {
    const auto *modes = r.try_get<const ModalModes>(e);
    if (!modes) return {};
    const auto *geometry = r.try_get<const ObjectGeometry>(e);
    const auto mesh = geometry ? TryGetMesh(r, geometry->Entity) : std::nullopt;
    if (!mesh || modes->Vertices.empty()) return *modes;
    const auto points = std::views::iota(0u, uint32_t(modes->Vertices.size())) | std::views::filter([&](uint32_t i) { return mesh->vertices().contains({modes->Vertices[i]}); }) | std::ranges::to<std::vector>();
    if (points.empty()) return {};
    auto displayed = *modes;
    if (points.size() < modes->Vertices.size()) KeepSamplePoints(displayed, points);
    return displayed;
}

StrikePoint StrikePointAt(const state::Registry &r, state::Entity e, uint32_t vertex) {
    StrikePoint point;
    if (vertex == InvalidOffset) return point;
    const auto *samples = r.try_get<const VertexSamples>(e);
    if (samples)
        if (const auto it = samples->Clips.find(vertex); it != samples->Clips.end()) point.Sample = &it->second;
    if (const auto *modes = r.try_get<const ModalModes>(e)) point.ModalIndex = FindSoundVertexIndex(modes->Vertices, vertex);
    point.Modal = point.ModalIndex && (!point.Sample || samples->PreferModal);
    return point;
}

std::optional<vec3> ListenerPosition(const state::Registry &r) {
    const auto viewport = FindActiveViewport(r);
    if (viewport == state::Null) return std::nullopt;
    return ViewCameraOf(r, viewport).Position();
}

void UpdateListenerGains(const state::Registry &r, ModalBank &b, vec3 listener_pos) {
    b.GainListener = listener_pos;
    for (uint32_t slot = 0; slot < uint32_t(b.Entities.size()); ++slot) {
        const auto e = b.Entities[slot];
        const auto *world = r.valid(e) ? WorldTransformOf(r, e) : nullptr;
        const float distance = world ? Distance(listener_pos, world->P) : ListenerDistance;
        std::atomic_ref{b.ListenerGain[slot]}.store(ListenerDistance / std::max(distance, ListenerDistance), std::memory_order_relaxed);
    }
}

// Publish the ring with the scene so a callback can safely finish during stop or restart.
struct MasterCapture {
    std::vector<float> Ring;
    std::atomic<uint64_t> Written{0}, Read{0};
    std::atomic<bool> Overrun{};

    void Write(const SceneTransport &transport, const float *output, uint32_t frame_count) {
        const auto capacity = uint64_t(Ring.size());
        const auto written = Written.load(std::memory_order_relaxed);
        // Skip callbacks between arming and the first playback block, including any modal preroll.
        if (!written && (!transport.Running || transport.Seek.load() != INT64_MIN)) return;
        const auto used = written - Read.load(std::memory_order_acquire);
        const auto size = uint64_t(frame_count) * OutputChannels;
        if (used + size > capacity) Overrun.store(true);
        else {
            const auto pos = written % capacity;
            const auto first = std::min(size, capacity - pos);
            std::copy_n(output, first, Ring.data() + pos);
            std::copy_n(output + first, size - first, Ring.data());
            Written.store(written + size, std::memory_order_release);
        }
    }
};

uint32_t BeginAudioCapture(state::Registry &r) {
    const auto *info = r.Resources.find<const AudioDeviceInfo>();
    const auto rate = info ? info->SampleRate : 0u;
    if (rate == 0) return 0;
    if (const auto *device = r.Resources.find<const AudioDeviceResource>(); device && !device->Started) return 0;
    auto &audio = r.Resources.get<AudioSamples>();
    auto mix = std::make_unique<SceneMix>(*audio.Live);
    mix->Capture = std::make_shared<MasterCapture>();
    mix->Capture->Ring.resize(size_t(rate) * 2 * OutputChannels);
    audio.Install(std::move(mix));
    return rate;
}

void EndAudioCapture(state::Registry &r) {
    auto *audio = r.Resources.find<AudioSamples>();
    if (!audio || !audio->Live->Capture) return;
    auto mix = std::make_unique<SceneMix>(*audio->Live);
    mix->Capture.reset();
    audio->Install(std::move(mix));
}

void RenderAudioOffline(state::Registry &r, std::vector<float> &out, uint32_t frame_count) {
    const auto first = out.size();
    out.resize(first + size_t(frame_count) * OutputChannels);
    ProcessAudio(r, out.data() + first, frame_count);
}

bool DrainAudioCapture(state::Registry &r, std::vector<float> &out) {
    auto *capture = r.Resources.get<AudioSamples>().Live->Capture.get();
    if (!capture) return true;
    if (const auto *device = r.Resources.find<const AudioDeviceResource>(); device && !device->Started) return false;
    if (capture->Overrun.load()) return false;
    const auto written = capture->Written.load(std::memory_order_acquire);
    const auto read = capture->Read.load(std::memory_order_relaxed);
    const std::span ring{capture->Ring};
    const size_t pos = read % ring.size(), count = written - read;
    const auto first = std::min(count, ring.size() - pos);
    out.append_range(ring.subspan(pos, first));
    out.append_range(ring.first(count - first));
    capture->Read.store(written, std::memory_order_release);
    return true;
}

void MonitorFrames(state::Registry &r, std::span<float> frames, MonitorLimiter &limiter) {
    const float release = std::exp(-1.f / (0.1f * float(DeviceSampleRate(r))));
    auto envelope = limiter.Envelope;
    for (; !frames.empty(); frames = frames.subspan(OutputChannels)) {
        envelope *= release;
        // One gain per frame preserves the balance between channels.
        const auto frame = frames.first(OutputChannels);
        for (auto &x : frame) envelope = std::max(envelope, std::abs(x /= FullScalePressure));
        for (auto &x : frame) x /= std::max(envelope, 1.f);
    }
    limiter.Envelope = envelope;
}

void ProcessAudio(state::Registry &r, float *output, uint32_t frame_count, bool monitor, DeviceTimestamp stamp) {
    std::fill_n(output, frame_count * OutputChannels, 0.f);
    auto &m = r.Resources.get<ModalAudio>();
    // The frame handler reads camera state and updates listener gains during device playback.
    if (!monitor) {
        if (const auto listener = ListenerPosition(r)) UpdateListenerGains(r, LiveBank(m), *listener);
    }
    auto &audio = r.Resources.get<AudioSamples>();
    const SeqPublished<SceneMix>::Reader reading{audio};
    const auto rate = DeviceSampleRate(r);
    RenderScene(*reading.Value, m, audio.Clock, output, frame_count, rate, FullScalePressure, audio.SampleGain.load(), monitor, stamp);
    // Scale the audio graph's normalized samples to pressure at the monitor calibration.
    if (auto *graph = r.Resources.find<AudioGraphRender>()) RenderAudioGraph(*graph, output, frame_count, FullScalePressure, !monitor);

    if (auto *capture = reading.Value->Capture.get()) capture->Write(*reading.Value->Transport, output, frame_count);

    // Capture pressure before monitoring.
    if (monitor) MixPreview(*reading.Value, rate, output, frame_count, FullScalePressure);
    if (monitor) MonitorFrames(r, {output, size_t(frame_count) * OutputChannels}, r.Resources.get<MonitorLimiter>());
}
