#include "graph/AudioGraphs.h"

#include "File.h"
#include "ProcessEvents.h"
#include "audio/AudioDevice.h"
#include "audio/AudioGraphRender.h"
#include "audio/AudioSystem.h"
#include "audio/ScenePlayback.h"
#include "audio/WavWriter.h"
#include "graph/GeometryCache.h"
#include "graph/ModelResults.h"
#include "graph/NodeView.h"
#include "project/Assets.h"
#include "state/Registry.h"

#include <cmath>
#include <filesystem>
#include <format>
#include <map>

namespace graph {
namespace fs = std::filesystem;

namespace {
// A model job holds its source revision while it runs, independent of later edits.
struct ModelClip : SampleClip {
    std::shared_ptr<const ClipMedia> Media;
    PendingClip Pending;
};

// Indexed by SpeechVoice
constexpr std::array VoiceNames{"af_heart", "am_michael", "bf_emma", "bm_george"};

std::string RevisionOf(state::Registry &r, const fs::path &file) {
    const auto id = FileIdentity(r, file);
    return id ? store::Hex(*id) : std::string{};
}

ClipMedia Decode(const fs::path &file, std::optional<uint32_t> stem) {
    return LoadClipMedia(file, 0, stem.value_or(0), stem ? ml::StemCount : 1u);
}

std::vector<float> ClipFrames(const ModelClip &clip, uint32_t rate, uint32_t &channels) {
    const auto loaded = clip.Pending.valid() ? clip.Pending.get() : clip.Media;
    const auto fallback = loaded ? ClipMedia{} : Decode(clip.File, clip.Stem);
    const auto &media = loaded ? *loaded : fallback;
    auto part = media.Read(clip.Range, false);
    if (part.empty()) return {};
    channels = media.Channels;
    if (media.Rate == rate) return part;
    const auto convert = MakeResampler(media.Rate, rate, channels);
    auto result = convert(part);
    result.append_range(convert({}));
    return result;
}
// The model separates stereo, so each stem of a mono clip is the mean of the model's two channels.
bool WriteStems(const ModelClip &clip, const fs::path &file) {
    uint32_t channels{1u};
    auto stereo = ClipFrames(clip, ml::StemRate, channels);
    stereo = MixChannels(std::move(stereo), channels, 2u);
    channels = std::min(channels, 2u);
    auto stems = ml::SeparateAudio(stereo);
    if (channels == 1u) stems = MixChannels(std::move(stems), 2u, 1u);
    return !stems.empty() && WavWriter{file, ml::StemRate, channels * ml::StemCount}.Write(stems);
}
std::vector<float> MonoFrames(const ModelClip &clip, uint32_t rate) {
    uint32_t channels{1u};
    auto frames = ClipFrames(clip, rate, channels);
    return MixChannels(std::move(frames), channels, 1u);
}
bool WriteTranscript(const ModelClip &clip, const fs::path &file) {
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
GraphClip HeldOf(state::Registry &r, state::Entity node, ModelResults::Request request, std::string_view model) {
    auto name = request.Result;
    if (auto held = HeldModelResult(r, std::array{node}, std::move(request), model)) return {{std::move(*held)}, std::move(name)};
    SetFault(r, node, NodeFault::Model);
    return {};
}
// Of the frames that play. Empty if the file does not read.
std::string ModelInput(state::Registry &r, ModelClip &clip) {
    const auto &files = r.Resources.get<AudioSamples>().Files;
    const auto it = files.find({clip.File, clip.Stem});
    const auto *file = it == files.end() ? nullptr : &it->second;
    const auto revision = file && file->Use == AudioSamples::File::Graph ? file->Revision : RevisionOf(r, clip.File);
    if (revision.empty()) return {};
    if (file && file->Revision == revision) {
        clip.Media = file->Media;
        clip.Pending = file->Pending;
    }
    return revision + (clip.Stem ? std::format("\nstem {}", *clip.Stem) : "") + std::format("\n{}:{}", clip.Range.First, clip.Range.End.value_or(UINT64_MAX));
}
GraphClip FileResult(state::Registry &r, state::Entity node, std::string_view model, SampleClip source, std::string_view extension, bool (*write)(const ModelClip &, const fs::path &)) {
    if (source.File.empty()) return {};
    ModelClip clip{std::move(source)};
    const auto identity = ModelInput(r, clip);
    if (identity.empty()) {
        SetFault(r, node, NodeFault::Parameter);
        return {};
    }
    return HeldOf(r, node, {ModelResultName(model, identity, extension), [clip, write](const fs::path &writing) { return write(clip, writing); }}, model);
}
ModelResults::Request SpeechRequest(state::Registry &r, const std::string &text, SpeechVoice voice) {
    const std::string name{VoiceNames[uint32_t(voice)]};
    auto result = ModelResultName("text2speech", name + '\n' + text, ".wav");
    auto &samples = r.Resources.get<AudioGraphChanges>().Samples[result];
    if (!samples) samples = std::make_shared<ClipSamples>(ml::SpeechRate);
    return {std::move(result), [text, name, samples](const fs::path &writing) {
                samples->Begin();
                WavWriter writer{writing, ml::SpeechRate};
                bool wrote = writer.IsOpen();
                const bool spoke = ml::Speak(text, name, [&](std::span<const float> run) {
                    wrote = wrote && writer.Write(run);
                    samples->Append(run);
                });
                samples->End();
                return spoke && wrote;
            }};
}

const GraphClip &OutputClip(state::Registry &, state::Entity node, uint16_t socket);
template<auto M> std::string TextOf(state::Registry &r, state::Entity node) {
    const auto link = InputOf(r, node, ParameterSocket<M>);
    return link.FromNode != state::Null ? AudioNodeText(r, link.FromNode) : r.get<const field::Owner<M>>(node).*M;
}
template<auto M> GraphClip ClipOf(state::Registry &r, state::Entity node) {
    const auto link = InputOf(r, node, ParameterSocket<M>);
    if (link.FromNode == state::Null) return {{project::ResolveAsset(r, r.get<const field::Owner<M>>(node).*M)}};
    if (SocketOf(r, link.FromNode, link.FromSocket).Types & TypeBit(DataType::Clip)) return OutputClip(r, link.FromNode, link.FromSocket);
    return {{project::ResolveAsset(r, AudioNodeText(r, link.FromNode))}};
}
template<auto M> GraphClip DescribedClip(state::Registry &r, state::Entity node, std::string_view model, uint32_t rate, std::span<const uint32_t> lengths, std::vector<float> (*make)(std::string_view, uint32_t, int32_t)) {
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
GraphClip EvaluateClip(state::Registry &r, state::Entity node, uint16_t socket) {
    DropModelRequest(r, std::array{node});
    if (const auto *clip = r.try_get<const Clip>(node)) {
        auto value = ClipOf<&Clip::File>(r, node);
        value.Range = value.Range.Slice(clip->Range);
        value.Level *= clip->Level;
        value.Loop = clip->Loop;
        return value;
    }
    if (const auto *speech = r.try_get<const TextToSpeech>(node)) {
        const auto text = TextOf<&TextToSpeech::Text>(r, node);
        return text.empty() ? GraphClip{} : HeldOf(r, node, SpeechRequest(r, text, speech->Voice), "text2speech");
    }
    if (r.all_of<TextToMusic>(node)) return DescribedClip<&TextToMusic::Description>(r, node, "text2music", ml::MusicRate, ml::MusicSeconds, ml::TextMusic);
    if (r.all_of<TextToSoundEffect>(node)) return DescribedClip<&TextToSoundEffect::Description>(r, node, "text2sfx", ml::SoundRate, ml::SoundSeconds, ml::TextSound);
    if (r.all_of<SeparateStems>(node)) {
        // A stem already has the source's length.
        auto value = ClipOf<&SeparateStems::File>(r, node);
        auto stems = FileResult(r, node, "audio-separate", value, ".wav", WriteStems);
        const auto stem = uint32_t(socket) - InputCountOf(r, node);
        if (stems.Name.empty() || stem >= ml::StemCount) return {};
        return {{.File = std::move(stems.File), .Level = value.Level, .Stem = stem}, stems.Name / std::to_string(stem), value.Loop};
    }
    return {};
}
// A graph pass owns its files until the next graph edit. Scene edits only revisit standalone recordings.
const AudioSamples::File &PrepareFile(state::Registry &r, const SampleClip &source, bool graph) {
    auto &audio = r.Resources.get<AudioSamples>();
    const auto path = project::ResolveAsset(r, source.File);
    if (path != source.File) audio.Paths[source.File] = path;
    auto &file = audio.Files[{path, source.Stem}];
    if (file.Use != AudioSamples::File::Unused) return file;
    file.Use = graph ? AudioSamples::File::Graph : AudioSamples::File::Scene;
    auto revision = RevisionOf(r, path);
    if (file.Revision == revision) return file;
    audio.Dirty = true;
    file = {.Revision = std::move(revision), .Use = file.Use};
    if (file.Revision.empty()) return file;
    const auto decode = [path, stem = source.Stem]() -> std::shared_ptr<const ClipMedia> {
        return std::make_shared<ClipMedia>(Decode(path, stem));
    };
    if (!r.Resources.find<AudioDeviceResource>()) file.Media = decode();
    else {
        file.Pending = PrepareClipAsync(decode);
        audio.Waiting = true;
    }
    return file;
}

// Clip chains, graph sinks and scene links read the same producer once per settlement.
const GraphClip &OutputClip(state::Registry &r, state::Entity node, uint16_t socket) {
    auto &outputs = r.Resources.get<AudioSamples>().Outputs;
    const auto [it, inserted] = outputs.try_emplace({node, socket});
    if (!inserted) return it->second;
    auto &clip = it->second;
    clip = EvaluateClip(r, node, socket);
    if (clip.File.empty()) return clip;
    const auto &file = PrepareFile(r, clip, true);
    if (file.Revision.empty() || (file.Media && !file.Media->Frames())) SetFault(r, node, NodeFault::Parameter);
    if (clip.Name.empty()) clip.Name = file.Revision;
    if (clip.Name.empty()) clip = {};
    return clip;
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
bool AudioNodeClipExists(const state::Registry &r, state::Entity node) {
    return !r.Resources.get<const AudioSamples>().Output(node, InputCountOf(r, node)).File.empty();
}

std::string ClipOutputName(const state::Registry &r, ClipOutput output) {
    if (!r.Resources.get<const AudioSamples>().Outputs.contains({output.Node, output.Socket})) return "Missing clip";
    const auto kind = r.get<const GraphNode>(output.Node).Kind;
    std::string title = kind == KindOf<SubgraphNode> ? SubgraphNodeName(r, output.Node) : KindTitles[kind];
    if (const auto *label = SocketOf(r, output.Node, output.Socket).Name) title += std::format(": {}", label);
    return title;
}

std::vector<ClipOutput> ClipOutputs(const state::Registry &r) {
    const auto graph = AudioGraphOf(r);
    if (graph == state::Null) return {};
    std::vector<ClipOutput> outputs;
    for (auto node = FirstNode(r, graph); node != state::Null; node = r.get<const GraphNode>(node).Next) {
        for (auto socket = InputCountOf(r, node); socket < SocketsOf(r, node).size(); ++socket) {
            if (SocketOf(r, node, socket).Types & TypeBit(DataType::Clip)) outputs.push_back({node, socket});
        }
    }
    return outputs;
}
namespace {
HeardSound HeardOf(state::Registry &r, SampleClip source) {
    if (source.File.empty()) return {};
    ModelClip clip{std::move(source)};
    auto identity = ModelInput(r, clip);
    if (identity.empty()) return {};
    return {std::move(identity), [clip = std::move(clip)] { return MonoFrames(clip, ml::HearingRate); }};
}
} // namespace
HeardSound HeardSoundOf(state::Registry &r, ClipOutput output) {
    return HeardOf(r, r.Resources.get<const AudioSamples>().Output(output.Node, output.Socket));
}
HeardSound HeardSoundOf(state::Registry &r, fs::path file) { return HeardOf(r, {std::move(file)}); }

ClipView ClipSource(const state::Registry &r, state::Entity node) {
    const auto &audio = r.Resources.get<const AudioSamples>();
    const auto link = InputOf(r, node, ParameterSocket<&Clip::File>);
    const auto &input = audio.Output(link.FromNode, link.FromSocket);
    auto view = input.File.empty() ? audio.Source(audio.Output(node, InputCountOf(r, node))) : audio.Resolve(input);
    view.Level *= r.get<const Clip>(node).Level;
    return view;
}

state::Entity AudioGraphOf(const state::Registry &r) {
    const auto graphs = r.view<const AudioGraph>();
    return graphs.empty() ? state::Null : *graphs.begin();
}

void PrepareClip(state::Registry &r, const SampleClip &source) {
    if (!source.File.empty()) PrepareFile(r, source, false);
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
    if (!render) return;
    auto &audio = r.Resources.get<AudioSamples>();
    const bool changed = audio.Poll() || graph != changes.Graph || std::ranges::any_of(changes.Changed, own);
    changes.Changed.clear();
    const auto &live = *render->Live;
    for (const auto &step : live.Steps) {
        if (step.Worker) step.Worker->DropReplaced();
    }
    if (!changed && rate == live.SampleRate && callback == live.CallbackFrames) return;
    changes.Faults.clear();
    changes.Graph = graph;

    const auto nodes = graph == state::Null ? std::vector<state::Entity>{} : NodesOf(r, graph);
    const auto previous = std::exchange(audio.Outputs, {});
    for (auto &[_, file] : audio.Files) file.Use = AudioSamples::File::Unused;
    for (const auto output : ClipOutputs(r)) OutputClip(r, output.Node, output.Socket);
    if (audio.Outputs != previous) audio.Dirty = true;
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
            const auto input = ClipOf<&TextToMusicStream::File>(r, node);
            auto clip = HeardOf(r, input);
            if (!input.File.empty() && clip.Identity.empty()) SetFault(r, node, NodeFault::Parameter);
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
            const auto &clip = OutputClip(r, node, link.FromSocket);
            step.Kind = AudioStepKind::File;
            step.Settings = {.Level = clip.Level, .Loop = clip.Loop};
            step.ClipName = clip.Name;
            step.Retrigger = audio.Retriggers[node];
            step.View = audio.Resolve(clip);
            step.View.Prefetch(0., clip.Loop);
            if (!step.View.Media) {
                step.View.Range = clip.Range;
                const auto it = changes.Samples.find(clip.Name);
                if (it != changes.Samples.end()) step.Clip = it->second;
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
    const auto inputs = [](const AudioStep &s) { return std::tie(s.Clip, s.Worker, s.Retrigger, s.View.Media, s.View.Range); };
    if (continues && std::ranges::equal(steps, live.Steps, {}, inputs, inputs)) {
        // Write only the settings, since installing a program waits for a running callback.
        for (size_t i = 0u; i < steps.size(); ++i) std::atomic_ref{render->Live->Steps[i].Settings}.store(steps[i].Settings, std::memory_order_relaxed);
        std::atomic_ref{render->Live->Level}.store(next->Level, std::memory_order_relaxed);
    } else {
        next->Playback = continues ? live.Playback : std::make_shared<AudioPlayback>(steps.size());
        render->Install(std::move(next));
    }
    std::erase_if(changes.Samples, [](const auto &held) { return held.second.use_count() == 1; });
    if (pass != EventPass::Restore)
        for (const auto node : nodes) {
            if (r.any_of<TextToText, SpeechToText>(node)) AudioNodeText(r, node);
            if (const auto fault = changes.Faults.find(node); fault != changes.Faults.end()) Keep<NodeError>(r, std::array{node}, {fault->second});
            else Drop<NodeError>(r, std::array{node});
        }
}
} // namespace graph
