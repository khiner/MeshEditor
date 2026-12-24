#include "graph/AudioGraphs.h"

#include "File.h"
#include "ProcessEvents.h"
#include "audio/AudioGraphRender.h"
#include "audio/AudioSystem.h"
#include "audio/WavWriter.h"
#include "graph/GeometryCache.h"
#include "graph/ModelResults.h"
#include "project/Assets.h"
#include "state/Registry.h"

#include <cmath>
#include <filesystem>
#include <format>
#include <map>

namespace graph {
namespace fs = std::filesystem;

namespace {
// Name changes with the content. Name is empty when the node cannot produce the file, and File until the node holds the result.
struct ClipValue {
    fs::path Name, File;
    std::optional<uint32_t> Stem; // Of a Separate Stems file, whose frames hold each stem's channels in stem order
    float Seconds{}; // The length that plays, or zero for the whole file
    float Level{1.f};
    bool Loop{};
};

// Indexed by SpeechVoice
constexpr std::array VoiceNames{"af_heart", "am_michael", "bf_emma", "bm_george"};

// Interleave the file's own channels.
std::vector<float> ClipFrames(const ClipValue &clip, uint32_t rate, uint32_t &channels) {
    auto frames = LoadAudioFrames(clip.File, rate, &channels);
    if (clip.Stem) {
        if (channels % ml::StemCount != 0u) return {};
        const auto all = std::exchange(channels, channels / ml::StemCount);
        for (size_t i = 0u; i < frames.size() / ml::StemCount; ++i) frames[i] = frames[i / channels * all + *clip.Stem * channels + i % channels];
        frames.resize(frames.size() / ml::StemCount);
    }
    if (clip.Seconds > 0.f) frames.resize(std::min(frames.size(), size_t(clip.Seconds * float(rate)) * channels));
    return frames;
}
// The model separates stereo, so each stem of a mono clip is the mean of the model's two channels.
bool WriteStems(const ClipValue &clip, const fs::path &file) {
    uint32_t channels{1u};
    auto stereo = ClipFrames(clip, ml::StemRate, channels);
    stereo = MixChannels(std::move(stereo), channels, 2u);
    channels = std::min(channels, 2u);
    auto stems = ml::SeparateAudio(stereo);
    if (channels == 1u) stems = MixChannels(std::move(stems), 2u, 1u);
    return !stems.empty() && WavWriter{file, ml::StemRate, channels * ml::StemCount}.Write(stems);
}
std::vector<float> MonoFrames(const ClipValue &clip, uint32_t rate) {
    uint32_t channels{1u};
    auto frames = ClipFrames(clip, rate, channels);
    return MixChannels(std::move(frames), channels, 1u);
}
bool WriteTranscript(const ClipValue &clip, const fs::path &file) {
    const auto samples = MonoFrames(clip, ml::HearingRate);
    const auto heard = samples.empty() ? std::nullopt : ml::HeardText(samples);
    return heard && File::WriteAtomic(file, std::as_bytes(std::span{*heard})).has_value();
}
} // namespace

// Samples is keyed by clip name. A Text to Speech request and its computation share theirs.
struct AudioGraphChanges {
    state::DirtySet Changed;
    state::Entity Graph{state::Null}; // Of the live program
    std::map<fs::path, std::shared_ptr<ClipSamples>> Samples;
    std::map<state::Entity, NodeFault> Faults;
};
void Reset(AudioGraphChanges &changes, state::Registry &) { changes.Samples.clear(); }

namespace {
void SetFault(state::Registry &r, state::Entity node, NodeFault fault) { r.Resources.get<AudioGraphChanges>().Faults.insert_or_assign(node, fault); }
ClipValue HeldOf(state::Registry &r, state::Entity node, ModelResults::Request request, std::string_view model) {
    auto name = request.Result;
    if (auto held = HeldModelResult(r, std::array{node}, std::move(request), model)) return {std::move(name), std::move(*held)};
    SetFault(r, node, NodeFault::Model);
    return {};
}
// Of the frames that play. Empty if the file does not read.
std::string ClipIdentity(state::Registry &r, const ClipValue &clip) {
    const auto file = FileIdentity(r, clip.File);
    if (!file) return {};
    return store::Hex(*file) + (clip.Stem ? std::format("\nstem {}", *clip.Stem) : "") + (clip.Seconds > 0.f ? std::format("\n{}", clip.Seconds) : "");
}
ClipValue FileResult(state::Registry &r, state::Entity node, std::string_view model, const ClipValue &clip, std::string_view extension, bool (*write)(const ClipValue &, const fs::path &)) {
    if (clip.File.empty()) return {};
    const auto identity = ClipIdentity(r, clip);
    if (identity.empty()) {
        SetFault(r, node, NodeFault::Parameter);
        return {};
    }
    return HeldOf(r, node, {ModelResultName(model, identity, extension), [clip, write](const fs::path &writing) { return write(clip, writing); }}, model);
}
// The computation also appends each finished run to Samples at the device's rate, so an audio input plays the speech before the model ends.
ModelResults::Request SpeechRequest(state::Registry &r, const std::string &text, SpeechVoice voice) {
    const std::string name{VoiceNames[uint32_t(voice)]};
    auto result = ModelResultName("text2speech", name + '\n' + text, ".wav");
    auto &samples = r.Resources.get<AudioGraphChanges>().Samples[result];
    if (!samples) samples = std::make_shared<ClipSamples>(DeviceSampleRate(r));
    return {std::move(result), [text, name, samples](const fs::path &writing) {
                samples->Begin();
                WavWriter writer{writing, ml::SpeechRate};
                const auto resample = MakeResampler(ml::SpeechRate, samples->Rate);
                bool wrote = writer.IsOpen();
                const bool spoke = ml::Speak(text, name, [&](std::span<const float> run) {
                    wrote = wrote && writer.Write(run);
                    samples->Append(resample(run));
                });
                samples->Append(resample({}));
                samples->End();
                return spoke && wrote;
            }};
}

ClipValue OutputClip(state::Registry &, state::Entity node, uint16_t socket);
template<auto M> std::string TextOf(state::Registry &r, state::Entity node) {
    const auto link = InputOf(r, node, ParameterSocket<M>);
    return link.FromNode != state::Null ? AudioNodeText(r, link.FromNode) : r.get<const field::Owner<M>>(node).*M;
}
template<auto M> ClipValue ClipOf(state::Registry &r, state::Entity node) {
    const auto link = InputOf(r, node, ParameterSocket<M>);
    const auto whole = [&](const fs::path &path) -> ClipValue {
        if (path.empty()) return {};
        auto file = project::ResolveAsset(r, path);
        const auto identity = FileIdentity(r, file);
        const auto &samples = r.Resources.get<AudioGraphChanges>().Samples;
        const auto played = identity ? samples.find(store::Hex(*identity)) : samples.end();
        if (!identity || (played != samples.end() && played->second->Total.load() == 0u)) SetFault(r, node, NodeFault::Parameter);
        return identity ? ClipValue{store::Hex(*identity), std::move(file)} : ClipValue{};
    };
    if (link.FromNode == state::Null) return whole(r.get<const field::Owner<M>>(node).*M);
    if (SocketOf(r, link.FromNode, link.FromSocket).Types & TypeBit(DataType::Clip)) return OutputClip(r, link.FromNode, link.FromSocket);
    return whole(AudioNodeText(r, link.FromNode));
}
template<auto M> ClipValue DescribedClip(state::Registry &r, state::Entity node, std::string_view model, uint32_t rate, std::span<const uint32_t> lengths, std::vector<float> (*make)(std::string_view, uint32_t, int32_t)) {
    const auto text = TextOf<M>(r, node);
    if (text.empty()) return {};
    const auto &p = r.get<const field::Owner<M>>(node);
    const auto seconds = ml::NearestLength(lengths, p.Seconds);
    return HeldOf(r, node, {ModelResultName(model, std::format("{}\n{}\n{}", seconds, p.Seed, text), ".wav"), [text, seconds, seed = int32_t(p.Seed), rate, make](const fs::path &writing) {
                                const auto stereo = make(text, seconds, seed);
                                return !stereo.empty() && WavWriter{writing, rate, 2u}.Write(stereo);
                            }},
                  model);
}
ClipValue OutputClip(state::Registry &r, state::Entity node, uint16_t socket) {
    DropModelRequest(r, std::array{node});
    if (const auto *clip = r.try_get<const Clip>(node)) {
        auto value = ClipOf<&Clip::File>(r, node);
        if (clip->Duration && *clip->Duration > 0.f) value.Seconds = value.Seconds > 0.f ? std::min(value.Seconds, *clip->Duration) : *clip->Duration;
        value.Level *= clip->Level;
        value.Loop = clip->Loop;
        return value;
    }
    if (const auto *speech = r.try_get<const TextToSpeech>(node)) {
        const auto text = TextOf<&TextToSpeech::Text>(r, node);
        return text.empty() ? ClipValue{} : HeldOf(r, node, SpeechRequest(r, text, speech->Voice), "text2speech");
    }
    if (r.all_of<TextToMusic>(node)) return DescribedClip<&TextToMusic::Description>(r, node, "text2music", ml::MusicRate, ml::MusicSeconds, ml::TextMusic);
    if (r.all_of<TextToSoundEffect>(node)) return DescribedClip<&TextToSoundEffect::Description>(r, node, "text2sfx", ml::SoundRate, ml::SoundSeconds, ml::TextSound);
    if (r.all_of<SeparateStems>(node)) {
        // A stem already has the source's length.
        auto value = ClipOf<&SeparateStems::File>(r, node);
        auto stems = FileResult(r, node, "audio-separate", value, ".wav", WriteStems);
        const auto stem = uint32_t(socket) - InputCountOf(r, node);
        if (stems.Name.empty() || stem >= ml::StemCount) return {};
        return {stems.Name / std::to_string(stem), std::move(stems.File), stem, 0.f, value.Level, value.Loop};
    }
    return {};
}
} // namespace

// Evaluating a node drops its request, and requests its result again while it has its inputs.
std::string AudioNodeText(state::Registry &r, state::Entity node) {
    DropModelRequest(r, std::array{node});
    fs::path file;
    if (r.all_of<SpeechToText>(node)) {
        file = FileResult(r, node, "speech2text", ClipOf<&SpeechToText::File>(r, node), ".txt", WriteTranscript).File;
    } else if (const auto *answer = r.try_get<const TextToText>(node)) {
        auto prompt = TextOf<&TextToText::Prompt>(r, node);
        const auto context = TextOf<&TextToText::Context>(r, node);
        // Wait for the text of a linked prompt or context.
        const auto waits = [&](uint16_t input, const std::string &text) { return text.empty() && InputOf(r, node, input).FromNode != state::Null; };
        const bool lacks = (prompt.empty() && context.empty()) || waits(ParameterSocket<&TextToText::Prompt>, prompt) || waits(ParameterSocket<&TextToText::Context>, context);
        if (lacks) return {};
        if (!context.empty()) prompt += (prompt.empty() ? "" : "\n\n") + context;
        file = HeldOf(r, node, AnswerRequest("text2text", std::move(prompt), int32_t(answer->Seed)), "text2text").File;
    }
    return file.empty() ? std::string{} : File::ReadAsString(file).value_or({});
}
bool AudioNodeClipExists(state::Registry &r, state::Entity node) { return !OutputClip(r, node, InputCountOf(r, node)).File.empty(); }

namespace {
std::vector<state::Entity> AudioNodes(const state::Registry &r) {
    const auto graph = AudioGraphOf(r);
    return graph == state::Null ? std::vector<state::Entity>{} : NodesOf(r, graph);
}
} // namespace

std::vector<ClipOutput> ClipOutputs(const state::Registry &r) {
    std::vector<ClipOutput> outputs;
    for (const auto node : AudioNodes(r)) {
        for (auto socket = InputCountOf(r, node); socket < SocketsOf(r, node).size(); ++socket) {
            if (SocketOf(r, node, socket).Types & TypeBit(DataType::Clip)) outputs.push_back({node, socket});
        }
    }
    return outputs;
}
namespace {
HeardSound HeardOf(state::Registry &r, ClipValue clip) {
    if (clip.File.empty()) return {};
    auto identity = ClipIdentity(r, clip);
    return {std::move(identity), [clip = std::move(clip)] { return MonoFrames(clip, ml::HearingRate); }};
}
} // namespace
HeardSound HeardSoundOf(state::Registry &r, ClipOutput output) { return std::ranges::contains(ClipOutputs(r), output) ? HeardOf(r, OutputClip(r, output.Node, output.Socket)) : HeardSound{}; }
HeardSound HeardSoundOf(state::Registry &r, fs::path file) { return HeardOf(r, {.File = std::move(file)}); }

state::Entity AudioGraphOf(const state::Registry &r) {
    const auto graphs = r.view<const AudioGraph>();
    return graphs.empty() ? state::Null : *graphs.begin();
}

void RegisterAudioGraphHandlers(state::Registry &r) {
    using state::On;
    auto &changed = r.Resources.emplace<AudioGraphChanges>().Changed.bind(r);
    changed.on<GraphNode>(On::Create | On::Update).on<GraphNodes>(On::Create | On::Update).on<NodeInputs>(On::Update).on<HeldResult>(On::Create | On::Update | On::Destroy);
    ForEachKind([&]<typename K> {
        if constexpr (Kind<K>.Group == KindGroup::Audio) changed.on<K>(On::Update);
    });
}

void InvalidateAudioGraph(state::Registry &r) { r.Resources.get<AudioGraphChanges>().Changed.emplace(AudioGraphOf(r)); }

bool AudioStreamFailed(const state::Registry &r, state::Entity node) {
    const auto *render = r.Resources.find<const AudioGraphRender>();
    return render && std::ranges::any_of(render->Live->Steps, [&](const AudioStep &step) { return step.Node == node && step.Worker && step.Worker->Failed(); });
}

void SettleAudioGraph(state::Registry &r, EventPass pass) {
    auto &changes = r.Resources.get<AudioGraphChanges>();
    auto *render = r.Resources.find<AudioGraphRender>();
    const auto rate = DeviceSampleRate(r), callback = DeviceCallbackFrames(r);
    const auto graph = AudioGraphOf(r);
    // The nodes and links of every other graph are also marked, and a removed graph is not.
    const auto own = [&](state::Entity marked) {
        const auto *node = r.try_get<const GraphNode>(marked);
        return marked == graph || (node && node->Graph == graph);
    };
    const bool changed = graph != changes.Graph || std::ranges::any_of(changes.Changed, own);
    changes.Changed.clear();
    if (!render) return;
    const auto &live = *render->Live;
    for (const auto &step : live.Steps) {
        if (step.Worker) step.Worker->DropReplaced();
    }
    if (!changed && rate == live.SampleRate && callback == live.CallbackFrames) return;
    if (rate != live.SampleRate) changes.Samples.clear();
    changes.Faults.clear();
    changes.Graph = graph;

    const auto nodes = AudioNodes(r);
    auto next = std::make_unique<AudioProgram>();
    next->SampleRate = rate;
    next->CallbackFrames = callback;
    auto &steps = next->Steps;
    // Add each step after its input's step, which ends because links form no cycles.
    const auto step_from = [&](this const auto &self, SocketLink link) -> uint32_t {
        const auto node = link.FromNode;
        if (node == state::Null) return NoAudioStep;
        const auto found = std::ranges::find_if(steps, [&](const AudioStep &step) { return step.Node == node && step.Socket == link.FromSocket; });
        if (found != steps.end()) return uint32_t(found - steps.begin());
        AudioStep step{.Node = node, .Socket = link.FromSocket};
        if (SocketOf(r, node, 0u).Types & TypeBit(DataType::Audio)) step.Input = self(InputOf(r, node, 0u));
        // Reuse the live program's streams, which are slow to make and hold state.
        const auto old = std::ranges::find(live.Steps, node, &AudioStep::Node);
        const bool held = old != live.Steps.end() && rate == live.SampleRate;
        const auto add_effect = [&](uint32_t choice, float mix, auto &&make) {
            step.Kind = AudioStepKind::Effect;
            if (held) step.Streams = old->Streams;
            else std::ranges::generate(step.Streams, make);
            for (auto &stream : step.Streams) {
                if (stream) stream->Set(choice, mix);
            }
            if (!step.Streams[0]) SetFault(r, node, NodeFault::Model);
        };
        // A change to the graph makes a failed stream again.
        const auto add_worker = [&](auto &&make, auto settings, uint32_t choice = 0u) {
            using Stream = std::invoke_result_t<decltype(make)>::element_type;
            step.Kind = AudioStepKind::Worker;
            step.Choice = choice;
            if (held && old->Worker && callback == live.CallbackFrames && old->Choice == choice && !old->Worker->Failed()) step.Worker = old->Worker;
            else if (auto stream = make()) step.Worker = std::make_shared<WorkerStream>(std::move(stream), rate, callback, held ? WorkerStream::Playing(old->Worker) : nullptr);
            if (!step.Worker) return SetFault(r, node, NodeFault::Model);
            static_cast<Stream &>(*step.Worker->Stream).Set(std::move(settings));
        };
        if (const auto *tone = r.try_get<const Tone>(node)) {
            step.Kind = AudioStepKind::Tone;
            step.Settings = {.Level = tone->Level, .Frequency = tone->Frequency};
        } else if (const auto *noise = r.try_get<const Noise>(node)) {
            step.Kind = AudioStepKind::Noise;
            step.Settings.Level = noise->Level;
        } else if (const auto *distort = r.try_get<const Distort>(node)) {
            add_effect(uint32_t(distort->Pedal), 1.f, ml::MakePedalStream);
            step.Settings.Level = distort->Level;
        } else if (const auto *isolate = r.try_get<const IsolateVoice>(node)) {
            add_effect(isolate->HighQuality, isolate->Mix, [&] { return ml::MakeVoiceStream(double(rate)); });
        } else if (const auto *music = r.try_get<const TextToMusicStream>(node)) {
            auto clip = HeardOf(r, ClipOf<&TextToMusicStream::File>(r, node));
            add_worker(ml::MakeMusicStream, ml::MusicSteering{
                                                .Prompt = TextOf<&TextToMusicStream::Prompt>(r, node),
                                                .ClipName = std::move(clip.Identity),
                                                .Clip = std::move(clip.Samples),
                                                .ClipShare = music->FileShare,
                                                .Drums = music->Drums,
                                                .PromptGuidance = music->PromptGuidance,
                                                .DrumGuidance = music->DrumGuidance,
                                                .Temperature = music->Temperature,
                                                .TopK = music->TopK,
                                                .Seed = music->Seed,
                                            });
            step.Settings.Level = music->Level;
        } else if (const auto *transfer = r.try_get<const TransferTimbre>(node)) {
            const auto timbre = uint32_t(transfer->Timbre);
            add_worker([&] { return ml::MakeTimbreStream(ml::Timbres[timbre]); }, ml::TimbreSettings{.Mix = transfer->Mix, .Variation = transfer->Variation}, timbre);
        } else if (SocketOf(r, node, link.FromSocket).Types & TypeBit(DataType::Clip)) {
            auto clip = OutputClip(r, node, link.FromSocket);
            step.Kind = AudioStepKind::File;
            step.Settings = {.Level = clip.Level, .Length = uint32_t(std::lround(std::max(clip.Seconds, 0.f) * float(rate))), .Loop = clip.Loop};
            if (!clip.Name.empty()) {
                auto &samples = changes.Samples[clip.Name];
                if (!samples) samples = std::make_shared<ClipSamples>(rate);
                // A model ends its samples before its result is written, so a file whose samples have no Total has no producer.
                if (!clip.File.empty() && samples->Total.load() == ClipSamples::NoTotal) {
                    clip.Seconds = 0.f; // Another clip may play more of the file.
                    uint32_t channels{1u};
                    auto frames = ClipFrames(clip, rate, channels);
                    const auto kept = std::min(channels, OutputChannels);
                    samples = std::make_shared<ClipSamples>(rate, kept, MixChannels(std::move(frames), channels, kept));
                } else if (samples->Total.load() != ClipSamples::NoTotal && samples->Samples.capacity() > samples->Samples.size()) {
                    // Replace ended speech with a copy that holds no reserve, since the audio thread may be playing the original.
                    samples = std::make_shared<ClipSamples>(rate, 1u, samples->Samples);
                }
                step.ClipName = std::move(clip.Name);
                step.Clip = samples;
            }
        } else return NoAudioStep;
        steps.push_back(std::move(step));
        return uint32_t(steps.size() - 1u);
    };
    for (const auto node : nodes) {
        if (const auto *output = r.try_get<const AudioOutput>(node)) {
            next->Level = output->Level;
            for (const auto link : InputLinks(r, node, 0u)) {
                if (const auto from = step_from(link); from != NoAudioStep) next->Outputs.push_back(from);
            }
        }
    }
    next->Played = steps.size();
    // The other streams keep what is slow to make until they play.
    for (const auto node : nodes) {
        if (r.any_of<Tone, Noise, Distort, IsolateVoice, TextToMusicStream, TransferTimbre>(node)) step_from({node, InputCountOf(r, node)});
    }

    const bool continues = rate == live.SampleRate && next->Outputs == live.Outputs && std::ranges::equal(steps, live.Steps, {}, &AudioStep::Source, &AudioStep::Source);
    const auto same = [&](auto held) { return std::ranges::equal(steps, live.Steps, {}, held, held); };
    if (continues && same(&AudioStep::Clip) && same(&AudioStep::Worker)) {
        // Write only the settings, since installing a program waits for a running callback.
        for (size_t i = 0u; i < steps.size(); ++i) std::atomic_ref{render->Live->Steps[i].Settings}.store(steps[i].Settings, std::memory_order_relaxed);
        std::atomic_ref{render->Live->Level}.store(next->Level, std::memory_order_relaxed);
    } else {
        next->Playback = continues ? live.Playback : std::make_shared<AudioPlayback>(steps.size());
        render->Install(std::move(next));
    }
    std::erase_if(changes.Samples, [](const auto &held) { return held.second.use_count() == 1; });
    if (pass == EventPass::Restore) return;

    // Also request the result of a node that no other node reads.
    for (const auto node : nodes) {
        if (r.any_of<TextToText, SpeechToText>(node)) AudioNodeText(r, node);
        else OutputClip(r, node, InputCountOf(r, node));
        if (const auto fault = changes.Faults.find(node); fault != changes.Faults.end()) Keep<NodeError>(r, std::array{node}, {fault->second});
        else Drop<NodeError>(r, std::array{node});
    }
}
} // namespace graph
