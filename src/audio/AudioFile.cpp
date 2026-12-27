#include "AudioSystem.h"
#include "CoreAudioTypes.h"
#include "WavWriter.h"

#include <cmath>
#include <print>

namespace {
CFURLRef FileUrl(const std::filesystem::path &path) {
    const auto utf8 = path.string();
    return CFURLCreateFromFileSystemRepresentation(
        kCFAllocatorDefault, reinterpret_cast<const UInt8 *>(utf8.data()), utf8.size(), false
    );
}

} // namespace

struct WavWriter::Impl {
    ExtAudioFileRef File{nullptr};
    uint64_t FramesWritten{0};
    uint32_t Channels{1};
};

WavWriter::WavWriter(const std::filesystem::path &path, uint32_t sample_rate, uint32_t channels) : State{std::make_unique<Impl>()} {
    if (!sample_rate || !channels) return;
    State->Channels = channels;
    CFURLRef url = FileUrl(path);
    if (!url) return;
    const auto format = FloatAudioFormat(sample_rate, channels);
    const OSStatus status = ExtAudioFileCreateWithURL(url, kAudioFileWAVEType, &format, nullptr, kAudioFileFlags_EraseFile, &State->File);
    CFRelease(url);
    if (status != noErr) State->File = nullptr;
}

WavWriter::~WavWriter() {
    if (State->File) ExtAudioFileDispose(State->File);
}

bool WavWriter::IsOpen() const { return State->File != nullptr; }

bool WavWriter::Write(std::span<const float> frames) {
    if (!State->File) return false;
    const auto channels = State->Channels;
    while (frames.size() >= channels) {
        const size_t most = std::numeric_limits<UInt32>::max() / sizeof(float) / channels;
        const auto count = UInt32(std::min(frames.size() / channels, most));
        const AudioBufferList buffers{
            .mNumberBuffers = 1,
            .mBuffers = {{.mNumberChannels = channels, .mDataByteSize = count * channels * UInt32(sizeof(float)), .mData = const_cast<float *>(frames.data())}},
        };
        if (ExtAudioFileWrite(State->File, count, &buffers) != noErr) return false;
        State->FramesWritten += count;
        frames = frames.subspan(size_t(count) * channels);
    }
    return true;
}

uint64_t WavWriter::FramesWritten() const { return State->FramesWritten; }

std::vector<float> MixChannels(std::vector<float> frames, uint32_t from, uint32_t to) {
    if (from == to) return frames;
    std::vector<float> mixed(frames.size() / from * to);
    for (size_t i = 0; i < mixed.size(); ++i) {
        const auto frame = std::span{frames}.subspan(i / to * from, from);
        mixed[i] = to == 1 ? std::ranges::fold_left(frame, 0.f, std::plus{}) / float(from) : frame[std::min<size_t>(i % to, from - 1u)];
    }
    return mixed;
}

ClipMedia LoadClipMedia(const std::filesystem::path &file_path, uint32_t rate, uint32_t group, uint32_t groups) {
    CFURLRef url = FileUrl(file_path);
    ExtAudioFileRef file{nullptr};
    if (!url || ExtAudioFileOpenURL(url, &file) != noErr) {
        if (url) CFRelease(url);
        std::println(stderr, "Failed to open audio file: {}", file_path.string());
        return {};
    }
    CFRelease(url);
    const auto fail = [&](std::string_view operation) {
        ExtAudioFileDispose(file);
        std::println(stderr, "Failed to {} audio file: {}", operation, file_path.string());
        return ClipMedia{};
    };

    AudioStreamBasicDescription source_format{};
    UInt32 property_size = sizeof(source_format);
    if (ExtAudioFileGetProperty(file, kExtAudioFileProperty_FileDataFormat, &property_size, &source_format) != noErr) return fail("read");
    const auto own = source_format.mChannelsPerFrame;
    if (!rate) rate = uint32_t(std::lround(source_format.mSampleRate));
    if (!rate || !own || group >= groups || own % groups) return fail("configure");
    const auto client_format = FloatAudioFormat(rate, own);
    if (ExtAudioFileSetProperty(file, kExtAudioFileProperty_ClientDataFormat, sizeof(client_format), &client_format) != noErr) return fail("configure");

    ClipMedia media{rate, own / groups};
    std::vector<float> chunk(size_t{4096} * own);
    for (;;) {
        UInt32 count = 4096;
        AudioBufferList buffers{
            .mNumberBuffers = 1,
            .mBuffers = {{.mNumberChannels = own, .mDataByteSize = UInt32(chunk.size() * sizeof(float)), .mData = chunk.data()}},
        };
        if (ExtAudioFileRead(file, &count, &buffers) != noErr) return fail("decode");
        if (count == 0) break;
        const auto n = media.Channels;
        if (groups > 1) {
            for (size_t i = 0; i < size_t(count) * n; ++i)
                chunk[i] = chunk[(i / n * groups + group) * n + i % n];
        }
        if (!media.Append(std::span{chunk}.first(size_t(count) * n))) return fail("store decoded");
    }
    ExtAudioFileDispose(file);
    if (!media.Prepare()) return {};
    return media;
}

bool WriteClipFrames(const std::filesystem::path &path, const ClipView &clip) {
    if (!clip) return false;
    const auto &media = *clip.Media;
    const auto channels = media.Channels;
    WavWriter writer{path, media.Rate, channels};
    if (!writer.IsOpen()) return false;
    if (!media.Pages) {
        return writer.Write(std::span{media.Samples}.subspan(clip.Range.First * channels, clip.Range.Size() * channels));
    }
    std::vector<float> chunk(8192 * channels);
    for (auto first = clip.Range.First; first < *clip.Range.End;) {
        const auto frames = std::min<uint64_t>(8192, *clip.Range.End - first);
        auto out = std::span{chunk}.first(frames * channels);
        if (!media.Copy(first, out, false, true) || !writer.Write(out)) return false;
        first += frames;
    }
    return true;
}

std::function<std::vector<float>(std::span<const float>)> MakeResampler(uint32_t from, uint32_t to, uint32_t channels) {
    if (from == to) return [](std::span<const float> frames) { return std::vector<float>(std::from_range, frames); };
    const auto source = FloatAudioFormat(from, channels), target = FloatAudioFormat(to, channels);
    AudioConverterRef made{};
    AudioConverterNew(&source, &target, &made);
    return [converter = std::shared_ptr<OpaqueAudioConverter>{made, AudioConverterDispose}, ratio = double(to) / from, channels](std::span<const float> frames) {
        struct Input {
            std::span<const float> Frames;
            uint32_t Channels;
            OSStatus Empty; // An error with no frames keeps the converter open for more.
        } input{frames, channels, frames.empty() ? noErr : -1};
        const auto read = [](AudioConverterRef, UInt32 *count, AudioBufferList *data, AudioStreamPacketDescription **, void *context) -> OSStatus {
            auto &[frames, channels, empty] = *static_cast<Input *>(context);
            const auto given = frames.first(std::min<size_t>(size_t{*count} * channels, frames.size()));
            frames = frames.subspan(given.size());
            *count = given.size() / channels;
            data->mBuffers[0] = {channels, UInt32(given.size_bytes()), const_cast<float *>(given.data())};
            return given.empty() ? empty : noErr;
        };
        // Leave room for earlier input the converter held back.
        UInt32 count = double(frames.size() / channels + 8192u) * ratio;
        std::vector<float> out(size_t{count} * channels);
        AudioBufferList buffers{.mNumberBuffers = 1, .mBuffers = {{channels, UInt32(out.size() * sizeof(float)), out.data()}}};
        AudioConverterFillComplexBuffer(converter.get(), read, &input, &count, &buffers, nullptr);
        out.resize(size_t{count} * channels);
        return out;
    };
}
