#pragma once

#include "audio/AudioSamples.h"
#include "audio/ModalAudio.h"
#include "audio/PlaybackClock.h"
#include "audio/SeqPublished.h"

#include <future>
#include <map>
#include <set>

struct StereoGain {
    float Left{1.f}, Right{1.f};
    bool operator==(const StereoGain &) const = default;
};

struct SoundVoice {
    ClipView Clip;
    state::Entity Entity{state::Null};
    uint32_t Vertex{UINT32_MAX};
    bool Spatial{true}, Loop{};
    alignas(8) mutable StereoGain Gain;
    int64_t Start{}, Stop{};
    double Offset{}; // Source frames
    double PositionAt(int64_t frame, uint32_t rate) const {
        return Offset + double(std::max(frame, Start) - Start) * Clip.Media->Rate / rate;
    }
};

struct LiveSound {
    SoundVoice Voice;
    double Position{};
    std::atomic<uint64_t> Frame{};
    std::atomic<bool> Finished{};
};

// Index start-sorted voices by the latest stop in each subtree. Playback, seeks and pose updates
// visit only intervals overlapping the requested span, without callback-owned cursor storage.
struct SceneSchedule {
    std::vector<SoundVoice> Cues;
    std::vector<ScheduledImpact> Impacts;
    // Index bodies once. A seek to the loop start needs no walk of the recorded hits.
    std::map<uint32_t, state::Entity> Bodies;
    std::vector<int64_t> LatestStop;
    void Index();

    void Visit(int64_t start, int64_t end, auto &&visit) const {
        const auto walk = [&](this auto &self, size_t lo, size_t hi) -> void {
            if (lo == hi || Cues[lo].Start >= end) return;
            const auto mid = lo + (hi - lo) / 2;
            if (LatestStop[mid] <= start) return;
            self(lo, mid);
            const auto &cue = Cues[mid];
            if (cue.Start < end && cue.Stop > start) visit(cue);
            self(mid + 1, hi);
        };
        walk(0, Cues.size());
    }
};

// A seek and its prepared resonator state travel with the corresponding schedule.
// Replacing a preview or a live voice must not consume or repeat the seek.
struct SceneTransport {
    bool Running{};
    std::atomic<int64_t> Seek{INT64_MIN};
    std::atomic<bool> Ready{true};
    std::vector<std::pair<uint32_t, state::Entity>> Bodies;
    std::optional<ModalState> Tails;
    uint32_t EventBoundary{};
};

struct MasterCapture;
struct SceneMix {
    std::shared_ptr<SceneTransport> Transport{std::make_shared<SceneTransport>()};
    std::shared_ptr<const SceneSchedule> Schedule;
    std::vector<std::shared_ptr<LiveSound>> Live;
    std::shared_ptr<LiveSound> Preview;
    std::shared_ptr<MasterCapture> Capture;
};

using PendingClip = std::shared_future<std::shared_ptr<const ClipMedia>>;
PendingClip PrepareClipAsync(std::function<std::shared_ptr<const ClipMedia>()>);

// The graph resolves each output once. Name identifies the result even while a model is producing its file.
struct GraphClip : SampleClip {
    std::filesystem::path Name;
    bool Loop{};
    bool operator==(const GraphClip &) const = default;
};

struct AudioSamples : SeqPublished<SceneMix> {
    using Key = std::pair<std::filesystem::path, std::optional<uint32_t>>;
    struct File {
        std::shared_ptr<const ClipMedia> Media;
        PendingClip Pending;
        std::string Revision;
        enum { Unused,
               Scene,
               Graph } Use{};
    };
    std::map<Key, File> Files;
    std::map<std::filesystem::path, std::filesystem::path> Paths;
    std::map<std::pair<state::Entity, uint16_t>, GraphClip> Outputs;
    std::map<state::Entity, uint64_t> Retriggers;
    std::vector<AudioStrike> Attacks;
    // Recorded onsets are heard live once. A transport discontinuity admits them for replay.
    std::set<state::Entity> Monitored;
    std::optional<uint64_t> NextStrikeOrder;
    struct Stage {
        state::Entity Scene{state::Null};
        uint32_t Animation{}, Rate{};
        double Start{}, Stop{};
    } Current;
    bool Dirty{true}, Waiting{}, Playing{}, Reposition{};
    double LastTime{};
    // Explicit anchors restart the audio clock at a seek. Otherwise it advances by samples.
    PlaybackClock Clock;
    double PressTime{};
    std::atomic<float> SampleGain{1};

    const GraphClip &Output(state::Entity, uint16_t socket) const;
    // Source excludes the local trim and gain. Resolve includes them.
    ClipView Source(const SampleClip &) const;
    ClipView Resolve(const SampleClip &) const;
    SampleClip Flatten(const SampleClip &) const;
    void Preview(SoundVoice = {}, uint64_t frame = 0);
    void Stop(state::Entity);
    bool Poll(); // True when a graph output finished loading
};

void Reset(AudioSamples &, state::Registry &);
void SeekScene(SceneMix &, const ModalAudio &, int64_t frame, bool running, bool device);
void RenderScene(SceneMix &, ModalAudio &, PlaybackClock &, float *output, uint32_t count, uint32_t rate, float pressure, float sample_gain, bool monitor, DeviceTimestamp);
void MixScene(SceneMix &, int64_t position, bool playing, uint32_t rate, float *output, uint32_t count, float pressure, float sample_gain, bool wait = false);
void MixPreview(SceneMix &, uint32_t rate, float *output, uint32_t count, float pressure);
