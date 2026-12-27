#include "TestPaths.h"
#include "audio/AudioGraphRender.h"
#include "audio/AudioSystem.h"
#include "audio/ClipPages.h"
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
            const auto media = LoadClipMedia(path);
            expect(media.Samples == source && media.Channels == channels && media.Rate == SampleRate);
            std::vector<float> mono;
            for (size_t i = 0; i < source.size(); i += channels) mono.push_back(.5f * (source[i] + source[i + channels - 1u]));
            expect(std::ranges::equal(media.Mono(), mono));

            const auto resample = MakeResampler(SampleRate, SampleRate / 2);
            std::vector<float> stream;
            for (const auto part : {std::span{mono}.first(1'000), std::span{mono}.subspan(1'000), std::span<float>{}}) stream.append_range(resample(part));
            expect(stream.size() == source.size() / (2u * channels));
            expect(std::ranges::equal(stream, LoadClipMedia(path, SampleRate / 2).Mono(), [](float a, float b) { return std::abs(a - b) < 1e-5f; })) << channels;
        }
    };

    "a trim spanning two pages plays like its exported WAV"_test = [] {
        const TestDir dir{"MeshEditor-long-clip"};
        std::filesystem::create_directories(dir.Path);
        constexpr size_t edge = 150 * ClipPages::Block;
        std::vector<float> stereo(2 * (edge + 43));
        for (size_t i = 0; i < stereo.size(); ++i) stereo[i] = float(int(i % 127) - 63) / 128.f;
        stereo[2 * edge] = stereo[2 * edge + 1] = 1.f;
        const auto file = dir.Path / "long.wav", exported = dir.Path / "trim.wav";
        expect(fatal(WavWriter{file, SampleRate, 2}.Write(stereo)));
        const auto media = std::make_shared<ClipMedia>(LoadClipMedia(file));
        expect(fatal(media->Pages && media->Frames() == stereo.size() / 2));
        expect(media->Peaks.Overview(0, media->Frames()).High == 1.f);
        const ClipView trim{media, {edge - 10, edge + 36}};
        expect(fatal(WriteClipFrames(exported, trim)));
        const auto saved = std::make_shared<ClipMedia>(LoadClipMedia(exported));
        expect(fatal(std::ranges::equal(saved->Samples, std::span{stereo}.subspan(2 * trim.Range.First, 2 * trim.Range.Size()))));
        expect(std::ranges::equal(trim.Onset(true), saved->Mono()));
        for (const auto rate : {SampleRate, 44100u, 24000u}) {
            for (const bool mono : {false, true}) {
                auto paged = ClipReader::Of(trim, rate, true, mono, true);
                auto resident = ClipReader::Of({saved, {0, saved->Frames()}}, rate, true, mono);
                double a{}, b{};
                std::array<float, 2> x{}, y{};
                size_t i = 0;
                while (i < AudioBlock && paged.Read(a, x[0], x[1]) && resident.Read(b, y[0], y[1]) && x == y) ++i;
                expect(i == AudioBlock) << rate << mono << "first wrong sample" << i;
            }
        }
    };

    "a clip resumes at the next sample after each underrun"_test = [] {
        std::vector<float> ramp(SampleRate + 2u * AudioBlock);
        for (uint32_t i = 0u; i < ramp.size(); ++i) ramp[i] = 1e-5f * float(i + 1u);
        AudioGraphRender render;
        const auto samples = std::make_shared<ClipSamples>(SampleRate);
        render.Install(std::make_unique<AudioProgram>(AudioProgram{.SampleRate = SampleRate, .Steps = {{.Kind = AudioStepKind::File, .Clip = samples}}, .Played = 1u, .Outputs = {0u}, .Playback = std::make_shared<AudioPlayback>(1u)}));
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
