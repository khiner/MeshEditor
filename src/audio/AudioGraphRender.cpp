#include "audio/AudioGraphRender.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <span>

namespace {
using Block = std::span<float, AudioBlock>;

void RenderBlock(AudioProgram &p, bool wait) {
    auto &playback = *p.Playback;
    const auto block = [&](size_t step, uint32_t channel = 0u) { return Block{playback.Blocks.data() + (step * OutputChannels + channel) * AudioBlock, AudioBlock}; };
    for (size_t s = 0u; s < p.Played; ++s) {
        auto &step = p.Steps[s];
        const auto [level, frequency, length, loop] = std::atomic_ref{step.Settings}.load(std::memory_order_relaxed);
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
                // Load Available first, because the producer stores it after the samples and their channels.
                const uint32_t available = step.Clip ? step.Clip->Available.load(std::memory_order_acquire) : 0u;
                const uint32_t total = available ? step.Clip->Total.load(std::memory_order_acquire) : 0u;
                const uint32_t end = length ? std::min(length, total) : total;
                if (available) state.Channels = step.Clip->Channels;
                for (uint32_t i = 0u; i < AudioBlock; ++i) {
                    if (state.Frame >= end && loop) state.Frame = 0u;
                    const float *frame = state.Frame < std::min(end, available) ? step.Clip->Samples.data() + size_t(state.Frame++) * state.Channels : nullptr;
                    for (uint32_t channel = 0u; channel < state.Channels; ++channel) block(s, channel)[i] = frame ? frame[channel] : 0.f;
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
