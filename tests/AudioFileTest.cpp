#include "TestPaths.h"
#include "audio/AudioGraphRender.h"
#include "audio/AudioSystem.h"
#include "audio/WavWriter.h"
#include <boost/ut.hpp>

using namespace boost::ut;
namespace fs = std::filesystem;

constexpr uint32_t SampleRate = 48'000;
const boost::ut::suite AudioFile = [] {
    "CoreAudio float wav round trip"_test = [] {
        const TestDir dir{"MeshEditor-audio-file-test"};
        fs::create_directories(dir.Path);
        const auto path = dir.Path / "test.wav";

        std::vector<float> source(8'192);
        for (size_t i = 0; i < source.size(); ++i) source[i] = float(int(i % 257) - 128) / 128.f;
        for (const uint32_t channels : {1u, 2u}) {
            {
                WavWriter writer{path, SampleRate, channels};
                expect(writer.IsOpen());
                expect(writer.Write(std::span{source}.first(3'000)));
                expect(writer.Write(std::span{source}.subspan(3'000)));
                expect(writer.FramesWritten() == source.size() / channels);
            }
            uint32_t own{};
            expect(LoadAudioFrames(path, SampleRate, &own) == source && own == channels);

            // A mono read averages each frame's samples.
            const auto decoded = LoadAudioFrames(path, SampleRate);
            expect(decoded.size() == source.size() / channels);
            float max_error = 0;
            for (size_t i = 0; i < decoded.size(); ++i) max_error = std::max(max_error, std::abs(decoded[i] - .5f * (source[channels * i] + source[channels * i + channels - 1u])));
            expect(max_error < 1e-6f) << max_error;

            const auto half_rate = LoadAudioFrames(path, SampleRate / 2);
            const size_t expected_half_frames = decoded.size() / 2;
            expect(half_rate.size() >= expected_half_frames - 2);
            expect(half_rate.size() <= expected_half_frames + 2);
        }
    };

    "A clip plays the samples its producer has added"_test = [] {
        constexpr uint32_t First = SampleRate, More = 2u * AudioBlock;
        std::vector<float> ramp(First + More);
        for (uint32_t i = 0u; i < ramp.size(); ++i) ramp[i] = 1e-5f * float(i + 1u);
        const std::span source{ramp};
        const std::vector<float> silence(AudioBlock);
        AudioGraphRender render;
        const auto samples = std::make_shared<ClipSamples>(SampleRate);
        render.Install(std::make_unique<AudioProgram>(AudioProgram{.Steps = {{.Kind = AudioStepKind::File, .Clip = samples}}, .Outputs = {0u}, .Playback = std::make_shared<AudioPlayback>(1u)}));
        const auto plays = [&](std::span<const float> expected) {
            std::vector<float> mix(expected.size() * OutputChannels);
            RenderAudioGraph(render, mix.data(), uint32_t(expected.size()), 1.f);
            for (size_t i = 0u; i < mix.size(); ++i) expect(mix[i] == expected[i / OutputChannels]) << i;
        };
        samples->Begin();
        plays(silence);
        // A second of samples appended at once is ahead of playback, so the clip plays.
        samples->Append(source.first(First));
        plays(source.first(First));
        plays(silence);
        samples->Append(source.subspan(First));
        plays(source.subspan(First));
        samples->End();
        plays(silence);
        render.Live->Steps[0].Settings.Loop = true;
        plays(source.first(AudioBlock));
    };

    "The parts of a stream resample as the whole of it"_test = [] {
        constexpr uint32_t From = 24'000, To = 48'000;
        const auto sine = [](size_t i, uint32_t rate) { return std::sin(2.f * std::numbers::pi_v<float> * 440.f * float(i) / float(rate)); };
        std::vector<float> tone(2'400);
        for (size_t i = 0; i < tone.size(); ++i) tone[i] = sine(i, From);
        const auto resample = MakeResampler(From, To);
        std::vector<float> converted;
        for (const auto part : {std::span{tone}.first(1'000), std::span{tone}.subspan(1'000), std::span<float>{}}) converted.append_range(resample(part));
        expect(converted.size() == 2u * tone.size());
        for (size_t i = 100; i + 100 < converted.size(); ++i) expect(std::abs(converted[i] - sine(i, To)) < 1e-3f) << i;
    };
};
