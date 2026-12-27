#include "audio/AudioGraphRender.h"
#include "audio/ClipPages.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <span>

ClipReader ClipSamples::Reader(ClipRange range, uint32_t rate, bool loop) const {
    range = range.Within(Total.load(std::memory_order_acquire));
    const auto n = Available.load(std::memory_order_acquire);
    if (!n || !rate) return {};
    return {.Range = range, .Samples = Samples.get(), .Step = double(Rate) / rate, .Loop = loop && *range.End <= n, .Available = n};
}

namespace {
using Block = std::span<float, AudioBlock>;

void RenderBlock(AudioProgram &p, bool wait) {
    auto &playback = *p.Playback;
    const auto block = [&](size_t step, uint32_t channel = 0u) { return Block{playback.Blocks.data() + (step * OutputChannels + channel) * AudioBlock, AudioBlock}; };
    for (size_t s = 0u; s < p.Played; ++s) {
        auto &step = p.Steps[s];
        const auto [level, frequency, loop] = std::atomic_ref{step.Settings}.load(std::memory_order_relaxed);
        auto &state = playback.Steps[s];
        const auto out = block(s);
        state.Channels = 1u;
        switch (step.Kind) {
            case AudioStepKind::Tone: {
                const double advance = double(frequency) / double(p.SampleRate);
                for (auto &frame : out) {
                    frame = float(std::sin(2. * std::numbers::pi * state.Phase));
                    state.Phase += advance;
                    state.Phase -= std::floor(state.Phase);
                }
                break;
            }
            case AudioStepKind::Noise:
                for (auto &frame : out) {
                    state.Random ^= state.Random << 13u;
                    state.Random ^= state.Random >> 17u;
                    state.Random ^= state.Random << 5u;
                    frame = float(state.Random >> 8u) * (2.f / 16777216.f) - 1.f;
                }
                break;
            case AudioStepKind::File: {
                auto reader = step.Clip ? step.Clip->Reader(step.View.Range, p.SampleRate, loop) : ClipReader::Of(step.View, p.SampleRate, loop, false, wait);
                if (!reader.Step) {
                    std::ranges::fill(out, 0.f);
                    break;
                }
                const auto &range = reader.Range;
                if (state.Retrigger != step.Retrigger) state.Position = 0.;
                else if (state.First != range.First) state.Position = std::max(0., state.Position + double(state.First) - double(range.First));
                if (loop && state.End != *range.End && state.Position >= double(range.Size())) state.Position = 0.;
                state.End = *range.End;
                state.First = range.First;
                state.Retrigger = step.Retrigger;
                state.Channels = std::min(reader.Channels, OutputChannels);
                for (uint32_t i = 0; i < AudioBlock; ++i) {
                    float left{}, right{};
                    reader.Read(state.Position, left, right);
                    out[i] = left;
                    if (state.Channels == 2) block(s, 1)[i] = right;
                }
                break;
            }
            case AudioStepKind::Effect:
                if (step.Input == NoAudioStep) break;
                state.Channels = playback.Steps[step.Input].Channels;
                for (uint32_t channel = 0u; channel < state.Channels; ++channel) {
                    const auto from = block(step.Input, channel), to = block(s, channel);
                    if (!step.Streams[channel] || !step.Streams[channel]->Run(from, to)) std::ranges::copy(from, to.begin());
                }
                break;
            case AudioStepKind::Worker: {
                const bool reads = step.Input != NoAudioStep;
                const auto channels = reads ? playback.Steps[step.Input].Channels : 0u;
                const auto *in = reads ? block(step.Input).data() : nullptr;
                if (step.Worker && (reads || !step.Worker->Stream->Format.Inputs) && step.Worker->Read(in, channels, out.data(), wait)) {
                    state.Channels = step.Worker->Stream->Format.Outputs;
                } else if (reads) {
                    // An effect that failed or has no model passes its input through.
                    state.Channels = channels;
                    std::copy_n(in, channels * AudioBlock, out.data());
                } else std::ranges::fill(out, 0.f);
                break;
            }
        }
        for (uint32_t channel = 0u; channel < state.Channels; ++channel) {
            for (auto &frame : block(s, channel)) frame *= level;
        }
    }
    // A mono stream goes equally to both channels of the mix.
    const float level = std::atomic_ref{p.Level}.load(std::memory_order_relaxed);
    for (uint32_t channel = 0u; channel < OutputChannels; ++channel) {
        const auto mix = block(p.Steps.size(), channel);
        std::ranges::fill(mix, 0.f);
        for (const auto output : p.Outputs) {
            const auto from = block(output, playback.Steps[output].Channels > channel ? channel : 0u);
            for (uint32_t i = 0u; i < AudioBlock; ++i) mix[i] += from[i];
        }
        for (auto &frame : mix) frame *= level;
    }
}
} // namespace

AudioGraphRender::~AudioGraphRender() {
    Install(std::make_unique<AudioProgram>());
    WorkerStream::WaitForThreads();
}
void Reset(AudioGraphRender &g, state::Registry &) { g.Install(std::make_unique<AudioProgram>()); }

void RenderAudioGraph(AudioGraphRender &g, float *out, uint32_t frame_count, float gain, bool wait) {
    const SeqPublished<AudioProgram>::Reader reading{g};
    auto &p = *reading.Value;
    if (p.Outputs.empty()) return;
    auto &[_, blocks, taken] = *p.Playback;
    const auto *mix = blocks.data() + p.Steps.size() * OutputChannels * AudioBlock;
    for (uint32_t i = 0u; i < frame_count; ++i, ++taken) {
        if (taken == AudioBlock) {
            RenderBlock(p, wait);
            taken = 0u;
        }
        for (uint32_t channel = 0u; channel < OutputChannels; ++channel) *out++ += gain * mix[channel * AudioBlock + taken];
    }
}
