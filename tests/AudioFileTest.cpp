#include "TestPaths.h"
#include "audio/AudioSystem.h"
#include "audio/WavWriter.h"
#include <boost/ut.hpp>

using namespace boost::ut;
namespace fs = std::filesystem;

const boost::ut::suite AudioFile = [] {
    "CoreAudio float wav round trip"_test = [] {
        constexpr uint32_t SampleRate = 48'000;
        const TestDir dir{"MeshEditor-audio-file-test"};
        fs::create_directories(dir.Path);
        const auto path = dir.Path / "test.wav";

        std::vector<float> source(8'192);
        for (size_t i = 0; i < source.size(); ++i) source[i] = float(int(i % 257) - 128) / 128.f;
        {
            WavWriter writer{path, SampleRate};
            expect(writer.IsOpen());
            expect(writer.Write(std::span{source}.first(3'000)));
            expect(writer.Write(std::span{source}.subspan(3'000)));
            expect(writer.FramesWritten() == source.size());
        }

        const auto decoded = LoadAudioFrames(path, SampleRate);
        expect(decoded.size() == source.size());
        float max_error = 0.f;
        for (size_t i = 0; i < std::min(decoded.size(), source.size()); ++i) {
            max_error = std::max(max_error, std::abs(decoded[i] - source[i]));
        }
        expect(max_error <= 0.0000001_f) << max_error;

        const auto half_rate = LoadAudioFrames(path, SampleRate / 2);
        const auto expected_half_frames = source.size() / 2;
        expect(half_rate.size() >= expected_half_frames - 2);
        expect(half_rate.size() <= expected_half_frames + 2);
    };
};
