#include "audio/ScenePlayback.h"
#include "audio/ClipPages.h"

#include <dispatch/dispatch.h>

void SceneSchedule::Index() {
    std::ranges::stable_sort(Cues, {}, &SoundVoice::Start);
    std::ranges::stable_sort(Impacts, {}, &ScheduledImpact::Frame);
    Bodies.clear();
    for (const auto &hit : Impacts) Bodies.try_emplace(hit.Event.Object, hit.Entity);
    LatestStop.resize(Cues.size());
    const auto index = [&](this auto &self, size_t lo, size_t hi) -> int64_t {
        if (lo == hi) return INT64_MIN;
        const auto mid = lo + (hi - lo) / 2;
        return LatestStop[mid] = std::max({Cues[mid].Stop, self(lo, mid), self(mid + 1, hi)});
    };
    index(0, Cues.size());
}

void Reset(AudioSamples &audio, state::Registry &) {
    audio.Install(std::make_unique<SceneMix>());
    audio.Files.clear();
    audio.Paths.clear();
    audio.Outputs.clear();
    audio.Retriggers.clear();
    audio.Attacks.clear();
    audio.Monitored.clear();
    audio.NextStrikeOrder.reset();
    audio.Clock.Presented.store({});
    audio.Current = {};
    audio.SampleGain.store(1);
    audio.PressTime = audio.LastTime = 0;
    audio.Dirty = audio.Reposition = true;
    audio.Waiting = audio.Playing = false;
}

const GraphClip &AudioSamples::Output(state::Entity node, uint16_t socket) const {
    static const GraphClip empty;
    const auto it = Outputs.find({node, socket});
    return it == Outputs.end() ? empty : it->second;
}

SampleClip AudioSamples::Flatten(const SampleClip &clip) const {
    if (clip.Node == state::Null) return clip;
    SampleClip source = Output(clip.Node, clip.Socket);
    source.Range = source.Range.Slice(clip.Range);
    source.Level *= clip.Level;
    return source;
}

ClipView AudioSamples::Source(const SampleClip &clip) const {
    if (clip.Node != state::Null) return Resolve(Output(clip.Node, clip.Socket));
    const auto path = Paths.find(clip.File);
    const auto it = Files.find({path == Paths.end() ? clip.File : path->second, clip.Stem});
    if (it == Files.end() || !it->second.Media) return {};
    const auto &media = it->second.Media;
    return {media, {0, media->Frames()}};
}

ClipView AudioSamples::Resolve(const SampleClip &clip) const {
    auto view = Source(clip);
    view.Range = view.Range.Slice(clip.Range);
    view.Level *= clip.Level;
    return view;
}

PendingClip PrepareClipAsync(std::function<std::shared_ptr<const ClipMedia>()> render) {
    auto task = std::make_shared<std::packaged_task<std::shared_ptr<const ClipMedia>()>>(std::move(render));
    auto result = task->get_future();
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ (*task)(); });
    return result;
}

bool AudioSamples::Poll() {
    if (!Waiting) return false;
    Waiting = false;
    bool graph_changed = false;
    for (auto &[_, file] : Files) {
        if (!file.Pending.valid()) continue;
        if (file.Pending.wait_for(std::chrono::seconds{0}) != std::future_status::ready) {
            Waiting = true;
            continue;
        }
        file.Media = file.Pending.get();
        file.Pending = {};
        Dirty = true;
        if (file.Use == File::Graph) graph_changed = true;
    }
    return graph_changed;
}

void AudioSamples::Preview(SoundVoice voice, uint64_t frame) {
    auto mix = std::make_unique<SceneMix>(*Live);
    mix->Preview.reset();
    if (voice.Clip) {
        voice.Clip.Prefetch(frame, voice.Loop);
        mix->Preview = std::make_shared<LiveSound>();
        mix->Preview->Voice = std::move(voice);
        mix->Preview->Position = double(frame);
        mix->Preview->Frame.store(frame);
    }
    Install(std::move(mix));
}

void AudioSamples::Stop(state::Entity e) {
    for (const auto &hit : Live->Live) {
        if (hit->Voice.Entity == e) hit->Finished.store(true);
    }
}

namespace {
void Mix(const SoundVoice &voice, double &position, float *output, uint32_t n, uint32_t rate, float gain, bool wait) {
    auto reader = ClipReader::Of(voice.Clip, rate, voice.Loop, voice.Spatial, wait);
    const auto balance = std::atomic_ref{voice.Gain}.load(std::memory_order_relaxed);
    const float l = balance.Left * voice.Clip.Level * gain;
    const float r = balance.Right * voice.Clip.Level * gain;
    for (uint32_t i = 0; i < n; ++i) {
        float x, y;
        if (!reader.Read(position, x, y)) break;
        output[2 * i] += x * l;
        output[2 * i + 1] += y * r;
    }
}

void MixLive(LiveSound &hit, uint32_t rate, float *output, uint32_t count, float pressure, bool wait = false) {
    if (hit.Finished.load(std::memory_order_relaxed)) return;
    Mix(hit.Voice, hit.Position, output, count, rate, pressure, wait);
    const auto size = hit.Voice.Clip.Range.Size();
    if (!hit.Voice.Loop && hit.Position >= double(size)) hit.Finished.store(true);
    else hit.Frame.store(uint64_t(hit.Position) % size, std::memory_order_relaxed);
}
} // namespace

void MixPreview(SceneMix &mix, uint32_t rate, float *output, uint32_t count, float pressure) {
    if (mix.Preview) MixLive(*mix.Preview, rate, output, count, pressure);
}

void MixScene(SceneMix &mix, int64_t position, bool playing, uint32_t rate, float *output, uint32_t count, float pressure, float sample_gain, bool wait) {
    for (const auto &hit : mix.Live) MixLive(*hit, rate, output, count, pressure * sample_gain, wait);
    if (!playing || !mix.Schedule) return;
    const auto end = position + count;
    mix.Schedule->Visit(position, end, [&](const SoundVoice &voice) {
        const auto lo = std::max(position, voice.Start), hi = std::min(end, voice.Stop);
        auto cursor = voice.PositionAt(position, rate);
        Mix(voice, cursor, output + 2 * (lo - position), uint32_t(hi - lo), rate, pressure * (voice.Vertex == UINT32_MAX ? 1.f : sample_gain), wait);
    });
}

namespace {
// Copy only the fixed resonator inputs. The audio thread may be updating every dynamic state in the source.
void CopyBody(ModalBank &dst, const ModalBank &src, uint32_t slot) {
    const auto first = src.ModeOffset[slot], count = src.ModeCount[slot];
    const auto shape = src.ShapeOffset[slot];
    const auto end = slot + 1 < src.Entities.size() ? src.ShapeOffset[slot + 1] : src.ShapeX.size();
    dst.AddBody(src.Entities[slot], count, src.TunedModeCount[slot], src.OutGain[slot]);
    for (auto column : {&ModalBank::ShapeX, &ModalBank::ShapeY, &ModalBank::ShapeZ})
        (dst.*column).append_range(std::span{src.*column}.subspan(shape, end - shape));
    for (auto column : {&ModalBank::CoeffRe, &ModalBank::CoeffIm, &ModalBank::OutPhaseRe, &ModalBank::OutPhaseIm, &ModalBank::RadiationGain})
        (dst.*column).append_range(std::span{src.*column}.subspan(first, count));
}

// Advance from the first strike up to, but excluding, the requested sample. Skip silent gaps.
void PreRoll(const std::weak_ptr<SceneTransport> &destination, ModalAudio &scratch, std::span<const ScheduledImpact> events, int64_t frame, std::span<const uint32_t> slots) {
    auto &bank = LiveBank(scratch);
    std::array<float, 512> block;
    auto cursor = events.empty() ? frame : events.front().Frame;
    while (cursor < frame) {
        if (destination.expired()) return;
        if (bank.Impacts.empty() && !std::ranges::contains(bank.Ringing, 1)) {
            const auto next = std::ranges::lower_bound(events, cursor, {}, &ScheduledImpact::Frame);
            if (next == events.end() || next->Frame >= frame) break;
            cursor = next->Frame;
        }
        const auto count = uint32_t(std::min<int64_t>(block.size(), frame - cursor));
        block.fill(0.f);
        RenderPerformance(scratch, block.data(), count, cursor, events, slots);
        cursor += count;
    }
    if (const auto target = destination.lock()) {
        target->Tails.emplace(std::move(bank));
        target->Ready.store(true, std::memory_order_release);
        target->Ready.notify_all();
    }
}

// Only the callback writes the playing bank. Restore each recorded body's state once.
void RestoreTails(ModalAudio &audio, const SceneTransport &transport, bool play) {
    const SeqPublished<ModalBank>::Reader reading{audio};
    auto &bank = *reading.Value;
    // A new take may contain none of the previously sounding bodies. Leave unrelated live voices alone.
    for (uint32_t o = 0; o < bank.Recorded.size(); ++o)
        if (bank.Recorded[o]) bank.ClearBody(o);
    if (transport.Bodies.empty()) return;
    const auto *tails = play && transport.Tails ? &*transport.Tails : nullptr;
    const auto valid = [&](size_t i) {
        const auto [o, e] = transport.Bodies[i];
        return o < bank.Entities.size() && bank.Entities[o] == e && (!tails || bank.ModeCount[o] == tails->ModeCount[i]);
    };
    const auto read = audio.EventRead.load(std::memory_order_relaxed);
    if (transport.EventBoundary - read <= audio.EventWrite.load(std::memory_order_acquire) - read)
        audio.EventRead.store(transport.EventBoundary, std::memory_order_relaxed);
    for (size_t i = 0; i < transport.Bodies.size(); ++i) {
        if (!valid(i)) continue;
        const auto o = transport.Bodies[i].first;
        if (bank.Ringing[o]) bank.ClearBody(o);
        if (!tails || !tails->Ringing[i]) continue;
        bank.Ringing[o] = bank.Recorded[o] = 1;
        bank.LiveModeCount[o] = tails->LiveModeCount[i];
        for (auto column : {&ModalBank::StateRe, &ModalBank::StateIm})
            std::copy_n((tails->*column).begin() + tails->ModeOffset[i], bank.ModeCount[o], (bank.*column).begin() + bank.ModeOffset[o]);
    }
    if (tails)
        for (auto pulse : tails->Impacts) {
            if (!valid(pulse.Object) || bank.Impacts.size() >= audio.MaxImpacts.load()) continue;
            pulse.Object = transport.Bodies[pulse.Object].first;
            if (bank.HasShape(pulse.Object, pulse.ExPos)) bank.Impacts.push_back(pulse);
        }
}
} // namespace

void SeekScene(SceneMix &mix, const ModalAudio &audio, int64_t frame, bool running, bool device) {
    mix.Transport = std::make_shared<SceneTransport>();
    auto &transport = *mix.Transport;
    transport.Running = running;
    transport.Seek.store(frame);
    if (!mix.Schedule || mix.Schedule->Impacts.empty()) return;
    transport.EventBoundary = audio.EventWrite.load(std::memory_order_acquire);
    const auto &source = *audio.Live;
    const auto &impacts = mix.Schedule->Impacts;
    for (const auto &[slot, entity] : mix.Schedule->Bodies)
        if (slot < source.Entities.size() && source.Entities[slot] == entity) transport.Bodies.emplace_back(slot, entity);
    if ((device && !running) || frame <= impacts.front().Frame) return;
    const auto scratch = std::make_shared<ModalAudio>();
    scratch->MaxImpacts.store(audio.MaxImpacts.load());
    auto &bank = LiveBank(*scratch);
    bank.SampleRate = source.SampleRate;
    std::vector<uint32_t> slots(source.Entities.size(), UINT32_MAX);
    for (const auto &[slot, entity] : transport.Bodies) {
        slots[slot] = uint32_t(bank.Entities.size());
        CopyBody(bank, source, slot);
    }
    transport.Ready.store(false);
    const auto prepare = [target = std::weak_ptr{mix.Transport}, scratch, schedule = mix.Schedule, slots = std::move(slots), frame] {
        PreRoll(target, *scratch, schedule->Impacts, frame, slots);
    };
    if (!device) return prepare();
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ prepare(); });
}

void RenderScene(SceneMix &mix, ModalAudio &modal, PlaybackClock &clock, float *output, uint32_t count, uint32_t rate, float pressure, float sample_gain, bool monitor, DeviceTimestamp stamp) {
    auto &transport = *mix.Transport;
    if (!monitor) transport.Ready.wait(false, std::memory_order_acquire);
    if (!transport.Ready.load(std::memory_order_acquire)) return;
    const auto seek = transport.Seek.exchange(INT64_MIN);
    const bool play = transport.Running || !monitor;
    if (seek != INT64_MIN) RestoreTails(modal, transport, play);
    clock.Begin(seek, transport.Running, count, rate, stamp);
    if (play && mix.Schedule && !mix.Schedule->Impacts.empty()) RenderPerformance(modal, output, count, clock.Frame, mix.Schedule->Impacts);
    else RenderModal(modal, output, count);
    for (uint32_t i = count * OutputChannels; i-- > 0;) output[i] = output[i / OutputChannels];
    MixScene(mix, clock.Frame, play, rate, output, count, pressure, sample_gain, !monitor);
    if (play) clock.Frame += count;
}
