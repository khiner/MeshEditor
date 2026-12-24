#include "TestPaths.h"
#include "audio/AudioGraphRender.h"
#include "audio/AudioSystem.h"
#include "audio/WavWriter.h"
#include <boost/ut.hpp>

using namespace boost::ut;

constexpr uint32_t SampleRate = 48'000;
const boost::ut::suite AudioFile = [] {
    "streaming a wav agrees with decoding the whole file"_test = [] {
        const TestDir dir{"MeshEditor-audio-file-test"};
        std::filesystem::create_directories(dir.Path);
        const auto path = dir.Path / "test.wav";
        std::vector<float> source(8'192);
        for (size_t i = 0; i < source.size(); ++i) source[i] = float(int(i % 257) - 128) / 128.f;
        for (const uint32_t channels : {1u, 2u}) {
            {
                WavWriter writer{path, SampleRate, channels};
                expect(writer.Write(std::span{source}.first(3'000)));
                expect(writer.Write(std::span{source}.subspan(3'000)));
                expect(writer.FramesWritten() == source.size() / channels);
            }
            uint32_t own{};
            expect(LoadAudioFrames(path, SampleRate, &own) == source && own == channels);
            std::vector<float> mono;
            for (size_t i = 0; i < source.size(); i += channels) mono.push_back(.5f * (source[i] + source[i + channels - 1u]));
            expect(LoadAudioFrames(path, SampleRate) == mono);

            const auto resample = MakeResampler(SampleRate, SampleRate / 2);
            std::vector<float> stream;
            for (const auto part : {std::span{mono}.first(1'000), std::span{mono}.subspan(1'000), std::span<float>{}}) stream.append_range(resample(part));
            expect(stream.size() == source.size() / (2u * channels));
            expect(std::ranges::equal(stream, LoadAudioFrames(path, SampleRate / 2), [](float a, float b) { return std::abs(a - b) < 1e-5f; })) << channels;
        }
    };

    "a clip resumes at the next sample after each underrun"_test = [] {
        std::vector<float> ramp(SampleRate + 2u * AudioBlock);
        for (uint32_t i = 0u; i < ramp.size(); ++i) ramp[i] = 1e-5f * float(i + 1u);
        AudioGraphRender render;
        const auto samples = std::make_shared<ClipSamples>(SampleRate);
        render.Install(std::make_unique<AudioProgram>(AudioProgram{.Steps = {{.Kind = AudioStepKind::File, .Clip = samples}}, .Played = 1u, .Outputs = {0u}, .Playback = std::make_shared<AudioPlayback>(1u)}));
        const auto plays = [&](std::span<const float> expected) {
            std::vector<float> mix(expected.size() * OutputChannels);
            RenderAudioGraph(render, mix.data(), uint32_t(expected.size()), 1.f);
            std::vector<float> reference;
            for (const float frame : expected) reference.insert(reference.end(), OutputChannels, frame);
            expect(mix == reference);
        };
        samples->Begin();
        const std::vector<float> silence(AudioBlock);
        for (const auto part : {std::span{ramp}.first(SampleRate), std::span{ramp}.subspan(SampleRate)}) {
            plays(silence);
            samples->Append(part);
            plays(part);
        }
        samples->End();
        plays(silence);
    };
};
