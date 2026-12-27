#pragma once

#include "audio/AudioSamples.h"
#include "audio/SeqPublished.h"
#include "audio/WorkerStream.h"
#include "ml/Models.h"
#include "state/Entity.h"

#include <array>
#include <filesystem>
#include <tuple>
#include <vector>

struct ClipReader;

// Publish only complete native-rate runs. The allocation stays fixed while the audio thread reads its prefix.
struct ClipSamples {
    explicit ClipSamples(uint32_t rate) : Rate{rate} {}
    void Begin() {
        Samples = std::make_unique_for_overwrite<float[]>(Capacity);
        Started = std::chrono::steady_clock::now();
    }
    void Append(std::span<const float> run) {
        const auto n = std::min<size_t>(run.size(), Capacity - Written);
        std::copy_n(run.begin(), n, Samples.get() + Written);
        Written += uint32_t(n);
        // Start playback once generation has caught up to real time.
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - Started;
        if (Available.load(std::memory_order_relaxed) || Written >= elapsed.count() * Rate) Available.store(Written, std::memory_order_release);
    }
    void End() {
        Available.store(Written, std::memory_order_release);
        Total.store(Written, std::memory_order_release);
    }
    ClipReader Reader(ClipRange, uint32_t rate, bool loop) const;

private:
    const uint32_t Rate, Capacity{Rate * 7'200u};
    std::unique_ptr<float[]> Samples;
    uint32_t Written{};
    std::atomic<uint32_t> Available{}, Total{UINT32_MAX};
    std::chrono::steady_clock::time_point Started;
};

inline constexpr uint32_t AudioBlock{ml::PedalBlock};
inline constexpr uint32_t NoAudioStep{UINT32_MAX};

enum class AudioStepKind : uint8_t { Tone,
                                     Noise,
                                     File,
                                     Effect,
                                     Worker };

// Access a live program's settings and level through std::atomic_ref: only the main thread writes them, and the audio thread reads them once per block.
struct alignas(16) AudioSettings {
    float Level{1.f};
    float Frequency{}; // Tone only, in hertz
    uint32_t Loop{};
};
static_assert(std::atomic_ref<AudioSettings>::is_always_lock_free);

struct AudioStep {
    state::Entity Node{state::Null};
    uint16_t Socket{};
    AudioStepKind Kind{};
    uint32_t Input{NoAudioStep};
    std::filesystem::path ClipName; // Names the clip's content
    std::shared_ptr<const ClipSamples> Clip; // In-progress speech
    ClipView View;
    uint64_t Retrigger{};
    std::array<std::shared_ptr<ml::EffectStream>, OutputChannels> Streams; // Effect only
    std::shared_ptr<WorkerStream> Worker;
    uint32_t Choice{}; // Of the worker's stream, for a node with several
    // A program with the same sources continues the playback of the previous one.
    auto Source() const { return std::tie(Node, Socket, Kind, Input, ClipName); }

    AudioSettings Settings;
};

// Audio-thread state kept between blocks
struct AudioPlayback {
    struct Step {
        uint32_t Channels{1u};
        double Phase{}; // Tone only, in cycles
        uint32_t Random{0x9E3779B9u};
        double Position{};
        uint64_t First{}, End{}, Retrigger{};
    };
    explicit AudioPlayback(size_t steps) : Steps(steps), Blocks((steps + 1u) * OutputChannels * AudioBlock) {}

    std::vector<Step> Steps;
    std::vector<float> Blocks; // One block per channel of each step, silent until written, then of the mix
    uint32_t Taken{AudioBlock};
};

// Steps follow their inputs. Only the first Played steps run and reach the mix.
struct AudioProgram {
    uint32_t SampleRate{}, CallbackFrames{};
    std::vector<AudioStep> Steps;
    size_t Played{};
    std::vector<uint32_t> Outputs;
    float Level{1.f};
    std::shared_ptr<AudioPlayback> Playback;
};

struct AudioGraphRender : SeqPublished<AudioProgram> {
    ~AudioGraphRender();
};
void Reset(AudioGraphRender &, state::Registry &);
// Add to `out`, which has OutputChannels samples per frame, on the audio thread without blocking.
// `wait` blocks on worker streams, for an offline render.
void RenderAudioGraph(AudioGraphRender &, float *out, uint32_t frame_count, float gain, bool wait = false);
