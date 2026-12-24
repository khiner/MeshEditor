#include "audio/AudioDevice.h"
#include "audio/AudioGraphRender.h"
#include "audio/AudioQueries.h"
#include "audio/ContactScene.h"
#include "scene/Entity.h"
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
uint32_t DeviceCallbackFrames(const state::Registry &r) {
    const auto *info = r.Resources.find<const AudioDeviceInfo>();
    return info && info->CallbackFrames ? info->CallbackFrames : AudioBlock;
}

const std::vector<float> &GetSampleFrames(const state::Registry &r, const fs::path &path) {
    static const std::vector<float> EmptyFrames{};
    const auto &samples = r.Resources.get<const AudioSamples>().ByPath;
    const auto it = samples.find(path);
    return it != samples.end() ? it->second : EmptyFrames;
}
// The SoundVertices index of the mesh's active element, or zero when no element is active.
uint32_t GetActiveVertexIndex(const state::Registry &r, state::Entity object_entity) {
    const auto &excitable = r.get<const SoundVertices>(object_entity);
    const auto mesh_entity = r.get<const ObjectGeometry>(object_entity).Entity;
    if (const auto *active = r.try_get<const MeshActiveElement>(mesh_entity)) {
        const auto &meshes = r.Resources.get<const MeshStore>();
        if (auto vi = FindSoundVertexIndex(meshes.Arenas().SoundVertices.Get(excitable.Vertices), active->Handle)) return *vi;
    }
    return 0;
}

std::optional<fs::path> ActiveSamplePath(const state::Registry &r, state::Entity object_entity) {
    const auto *samples = r.try_get<const VertexSamples>(object_entity);
    if (!samples) return std::nullopt;
    const auto mesh_entity = r.get<const ObjectGeometry>(object_entity).Entity;
    const auto *active = r.try_get<const MeshActiveElement>(mesh_entity);
    if (!active) return std::nullopt;
    const auto it = samples->PathByVertex.find(active->Handle);
    return it != samples->PathByVertex.end() ? std::optional{it->second} : std::nullopt;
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

// The device-to-main-thread ring overwrites old audio instead of blocking the callback.
struct MasterCapture {
    std::vector<float> Ring;
    std::atomic<uint64_t> Written{0}, Read{0};
};

uint32_t BeginAudioCapture(state::Registry &r) {
    const auto *info = r.Resources.find<const AudioDeviceInfo>();
    const auto rate = info ? info->SampleRate : 0u;
    if (rate == 0) return 0;
    auto &capture = r.Resources.emplace<MasterCapture>();
    capture.Ring.assign(size_t(rate) * 2 * OutputChannels, 0.f);
    capture.Written.store(0, std::memory_order_relaxed);
    capture.Read.store(0, std::memory_order_relaxed);
    return rate;
}

void EndAudioCapture(state::Registry &r) { r.Resources.erase<MasterCapture>(); }

void RenderAudioOffline(state::Registry &r, std::vector<float> &out, uint32_t frame_count) {
    const auto first = out.size();
    out.resize(first + size_t(frame_count) * OutputChannels);
    ProcessAudio(r, out.data() + first, frame_count);
}

void DrainAudioCapture(state::Registry &r, std::vector<float> &out) {
    auto *capture = r.Resources.find<MasterCapture>();
    if (!capture || capture->Ring.empty()) return;
    const auto written = capture->Written.load(std::memory_order_acquire);
    auto read = capture->Read.load(std::memory_order_relaxed);
    const auto capacity = uint64_t(capture->Ring.size());
    if (written - read > capacity) read = written - capacity;
    for (auto pos = size_t(read % capacity); read < written; ++read) {
        out.push_back(capture->Ring[pos]);
        if (++pos == capacity) pos = 0;
    }
    capture->Read.store(read, std::memory_order_relaxed);
}

// The pressure in Pa that a full-scale device sample represents, 120 dB SPL.
constexpr float FullScalePressure{20.f};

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

void ProcessAudio(state::Registry &r, float *output, uint32_t frame_count, bool monitor) {
    std::fill_n(output, frame_count * OutputChannels, 0.f);
    auto &m = r.Resources.get<ModalAudio>();
    // The frame handler reads camera state and updates listener gains during device playback.
    if (!monitor) {
        if (const auto listener = ListenerPosition(r)) UpdateListenerGains(r, LiveBank(m), *listener);
    }
    // Mix the mono modal bank and recorded samples in the first frame_count floats.
    RenderModal(m, output, frame_count);

    const auto *controls = r.try_get<const ModalSoundControls>(state::Document);
    // Convert normalized recordings at monitor calibration to preserve full scale.
    const float sample_gain = (controls ? controls->SampleGain : ModalSoundControls{}.SampleGain) * FullScalePressure;
    for (const auto [entity, model] : r.view<const SoundVerticesModel>().each()) {
        if (model == SoundVerticesModel::Samples) {
            auto *samples = r.try_edit<SamplePlayback>(entity);
            if (!samples || samples->Stopped) continue;
            const auto path = ActiveSamplePath(r, entity);
            if (!path) continue;
            const auto &impact_samples = GetSampleFrames(r, *path);
            for (uint32_t i = 0; i < frame_count; ++i) {
                output[i] += (samples->Frame < impact_samples.size() ? impact_samples[samples->Frame++] : 0.0f) * sample_gain;
            }
        } else if (model == SoundVerticesModel::Modal) {
            if (auto *recording = r.try_edit<Recording>(entity)) {
                for (uint32_t i = 0; i < frame_count && !recording->Complete(); ++i) recording->Record(output[i]);
            }
        }
    }

    // Interleave in place from the last sample, so none is overwritten before it is read.
    for (uint32_t i = frame_count * OutputChannels; i-- > 0;) output[i] = output[i / OutputChannels];
    // Scale the audio graph's normalized samples to pressure at the monitor calibration.
    if (auto *graph = r.Resources.find<AudioGraphRender>()) RenderAudioGraph(*graph, output, frame_count, FullScalePressure, !monitor);

    if (auto *capture = r.Resources.find<MasterCapture>(); capture && !capture->Ring.empty()) {
        const auto capacity = uint64_t(capture->Ring.size());
        auto written = capture->Written.load(std::memory_order_relaxed);
        auto pos = size_t(written % capacity);
        for (uint32_t i = 0; i < frame_count * OutputChannels; ++i, ++written) {
            capture->Ring[pos] = output[i];
            if (++pos == capacity) pos = 0;
        }
        capture->Written.store(written, std::memory_order_release);
    }

    // Capture pressure before monitoring.
    if (monitor) MonitorFrames(r, {output, size_t(frame_count) * OutputChannels}, r.Resources.get<MonitorLimiter>());
}
