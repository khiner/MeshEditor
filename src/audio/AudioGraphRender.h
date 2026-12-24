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

// One producer appends frames at Rate while the audio thread plays those before Available, and reads nothing else until then.
// Nothing is available until the producer ends or appends faster than real time, so a started clip does not wait on its producer.
struct ClipSamples {
    static constexpr uint32_t NoTotal{UINT32_MAX};

    explicit ClipSamples(uint32_t rate) : Rate{rate} {}
    // A whole clip. The copy holds no unused capacity.
    ClipSamples(uint32_t rate, uint32_t channels, const std::vector<float> &samples) : Rate{rate}, Channels{channels}, Samples{samples} { End(); }

    // Reserve two hours, since a reallocation would move the samples being played. Unwritten pages take no memory.
    void Begin() {
        Samples.reserve(size_t{Rate} * 7'200u);
        Started = std::chrono::steady_clock::now();
    }
    // Drop mono samples beyond the reserve.
    void Append(std::span<const float> samples) {
        Samples.append_range(samples.first(std::min(samples.size(), Samples.capacity() - Samples.size())));
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - Started;
        Plays |= double(Samples.size()) >= elapsed.count() * double(Rate);
        if (Plays) Available.store(uint32_t(Samples.size()), std::memory_order_release);
    }
    void End() {
        const auto frames = uint32_t(Samples.size() / Channels);
        Available.store(frames, std::memory_order_release);
        Total.store(frames, std::memory_order_release);
    }

    const uint32_t Rate;
    uint32_t Channels{1u};
    std::vector<float> Samples; // Interleaved
    std::atomic<uint32_t> Available{0u}, Total{NoTotal};

private:
    std::chrono::steady_clock::time_point Started;
    bool Plays{};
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
    uint32_t Length{}; // File frames to play, or zero for the whole clip
    uint32_t Loop{};
};
static_assert(std::atomic_ref<AudioSettings>::is_always_lock_free);

struct AudioStep {
    state::Entity Node{state::Null};
    uint16_t Socket{};
    AudioStepKind Kind{};
    uint32_t Input{NoAudioStep};
    std::filesystem::path ClipName; // Names the clip's content
    std::shared_ptr<const ClipSamples> Clip;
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
        uint32_t Frame{};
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
