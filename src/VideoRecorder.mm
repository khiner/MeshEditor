#include "VideoRecorder.h"

#include "audio/AudioSamples.h"
#include "audio/CoreAudioTypes.h"
#include "audio/WavWriter.h"
#include "gpu/VideoYuvPushConstants.h"
#include "metal/AutoreleaseScope.h"
#include "metal/MetalCpp.h"
#include "metal/PassChain.h"
#include "metal/Shader.h"

#import <AVFoundation/AVFoundation.h>

#include <cmath>
#include <deque>
#include <fstream>
#include <numeric>
#include <print>
#include <thread>

namespace {
// Preserve recording failures until the process reports its exit status.
bool RecordingFailed{false};

template<typename... Args> void Fail(std::format_string<Args...> format, Args &&...args) {
    RecordingFailed = true;
    std::println(stderr, "VideoRecorder failed: {}", std::format(format, std::forward<Args>(args)...));
}

// Keep the default MP4 clock when it represents whole frames.
// Decimal and broadcast rates can use 1000 or 1001 ticks per frame.
CMTimeScale VideoTimeScale(double fps) {
    if (std::fmod(600.0, fps) == 0) return 600;
    for (const int ticks : {1000, 1001}) {
        const double scale = std::round(fps * ticks);
        if (scale > 0 && scale <= INT32_MAX && std::abs(scale / ticks - fps) < 1e-9) return CMTimeScale(scale);
    }
    // For other rates, round each absolute frame boundary to the nearest microsecond.
    return 1'000'000;
}

uint64_t BigEndian(const uint8_t *bytes, uint32_t count) {
    uint64_t value = 0;
    for (uint32_t i = 0; i < count; ++i) value = value << 8u | bytes[i];
    return value;
}

// Remove SEI messages because one varies between encoder sessions.
CMSampleBufferRef WithoutSei(CMSampleBufferRef sample) {
    auto *block = CMSampleBufferGetDataBuffer(sample);
    std::vector<uint8_t> in(CMBlockBufferGetDataLength(block)), out;
    CMBlockBufferCopyDataBytes(block, 0, in.size(), in.data());
    // Each NAL unit follows its 4-byte length, and an HEVC NAL unit's type is the high 6 bits after the forbidden bit.
    for (size_t at = 0; at + 5u <= in.size();) {
        const auto end = at + 4u + BigEndian(&in[at], 4u);
        if (const auto type = (in[at + 4u] >> 1u) & 0x3fu; type != 39u && type != 40u) out.insert(out.end(), in.begin() + at, in.begin() + end);
        at = end;
    }
    CMBlockBufferRef stripped = nullptr;
    CMBlockBufferCreateWithMemoryBlock(nullptr, nullptr, out.size(), nullptr, nullptr, 0, out.size(), kCMBlockBufferAssureMemoryNowFlag, &stripped);
    CMBlockBufferReplaceDataBytes(out.data(), stripped, 0, out.size());
    CMSampleTimingInfo timing;
    CMSampleBufferGetSampleTimingInfo(sample, 0, &timing);
    const size_t size = out.size();
    CMSampleBufferRef result = nullptr;
    CMSampleBufferCreateReady(nullptr, stripped, CMSampleBufferGetFormatDescription(sample), 1, 1, &timing, 1, &size, &result);
    CFRelease(stripped);
    auto *from = CMSampleBufferGetSampleAttachmentsArray(sample, false);
    auto *to = CMSampleBufferGetSampleAttachmentsArray(result, true);
    if (from && CFArrayGetCount(from)) {
        CFDictionaryApplyFunction(static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(from, 0)), [](const void *key, const void *value, void *into) { CFDictionarySetValue(static_cast<CFMutableDictionaryRef>(into), key, value); }, const_cast<void *>(CFArrayGetValueAtIndex(to, 0)));
    }
    return result;
}

// Clear writer timestamps in movie, track and media headers for reproducible files.
void ZeroMovieTimes(std::fstream &file, uint64_t begin, uint64_t end) {
    for (uint64_t at = begin; at + 8u <= end;) {
        std::array<uint8_t, 16> head{};
        file.seekg(int64_t(at));
        file.read(reinterpret_cast<char *>(head.data()), head.size());
        file.clear();
        uint64_t size = BigEndian(head.data(), 4u), header = 8u;
        if (size == 1u) {
            size = BigEndian(&head[8], 8u);
            header = 16u;
        } else if (size == 0u) {
            size = end - at;
        }
        if (size < header) return;
        const std::string_view type{reinterpret_cast<const char *>(&head[4]), 4u};
        if (type == "moov" || type == "trak" || type == "mdia") {
            ZeroMovieTimes(file, at + header, at + size);
        } else if (type == "mvhd" || type == "tkhd" || type == "mdhd") {
            // Version 1 uses 64-bit timestamps after the version and flags.
            const std::array<char, 16> zeros{};
            file.seekp(int64_t(at + 12u));
            file.write(zeros.data(), head[8] == 1u ? 16 : 8);
        }
        at += size;
    }
}
} // namespace

// The MP4 writer requires the first encoded frame to determine the video format before accepting video or audio.
struct VideoRecorder::Encoder {
    VTCompressionSessionRef Session{};
    AVAssetWriter *File{};
    AVAssetWriterInput *VideoInput{}, *AudioInput{};
    CMAudioFormatDescriptionRef AudioFormat{};
    std::filesystem::path Path;
    double Fps{};
    CMTimeScale TimeScale{};
    uint32_t SampleRate{};
    uint64_t AudioFrames{};
    std::mutex Lock;
    std::deque<CMSampleBufferRef> Frames;
    std::string EncodeError;
    std::deque<CMSampleBufferRef> Sounds;

    ~Encoder() {
        if (Session) {
            VTCompressionSessionInvalidate(Session);
            CFRelease(Session);
        }
        for (auto *queue : {&Frames, &Sounds}) {
            for (auto *sample : *queue) CFRelease(sample);
        }
        if (AudioFormat) CFRelease(AudioFormat);
    }

    CMTime Timestamp(uint64_t frame) const {
        return CMTimeMake(std::llround(double(frame) * TimeScale / Fps), TimeScale);
    }

    std::string Open(mtl::Extent2D extent, float pixel_aspect) {
        NSDictionary *source = @{
            (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange),
            (id)kCVPixelBufferWidthKey : @(extent.Width),
            (id)kCVPixelBufferHeightKey : @(extent.Height),
            (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
            (id)kCVPixelBufferMetalCompatibilityKey : @YES,
        };
        const auto output = [](void *encoder, void *, OSStatus status, VTEncodeInfoFlags, CMSampleBufferRef sample) {
            auto &self = *static_cast<Encoder *>(encoder);
            const std::scoped_lock lock{self.Lock};
            if (status != noErr) self.EncodeError = std::format("the encoder returned {}", status);
            else if (!sample) self.EncodeError = "the encoder dropped a frame";
            else self.Frames.push_back(WithoutSei(sample));
        };
        if (const auto status = VTCompressionSessionCreate(nullptr, int32_t(extent.Width), int32_t(extent.Height), kCMVideoCodecType_HEVC, nullptr, (__bridge CFDictionaryRef)source, nullptr, output, this, &Session); status != noErr) {
            return std::format("VTCompressionSessionCreate returned {}", status);
        }
        if (std::abs(pixel_aspect - 1) > 1e-6f) {
            const int y = int(60000 / std::max(1.f, pixel_aspect));
            const int x = int(std::round(y * pixel_aspect));
            NSDictionary *ratio = @{(id)kCMFormatDescriptionKey_PixelAspectRatioHorizontalSpacing : @(x),
                                    (id)kCMFormatDescriptionKey_PixelAspectRatioVerticalSpacing : @(y)};
            if (!x || !y || VTSessionSetProperty(Session, kVTCompressionPropertyKey_PixelAspectRatio, (__bridge CFDictionaryRef)ratio) != noErr)
                return "the encoder cannot store the requested pixel aspect ratio";
        }
        // At the faster preset, quality 0.75 matches full-chroma x264 CRF 10 error with smaller files.
        // Disable lookahead to make encoding independent of frame arrival times.
        VTSessionSetProperty(Session, kVTCompressionPropertyKey_ProfileLevel, kVTProfileLevel_HEVC_Main42210_AutoLevel);
        VTSessionSetProperty(Session, kVTCompressionPropertyKey_Quality, (__bridge CFNumberRef) @0.75);
        VTSessionSetProperty(Session, kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality, kCFBooleanTrue);
        VTSessionSetProperty(Session, kVTCompressionPropertyKey_SuggestedLookAheadFrameCount, (__bridge CFNumberRef) @0);
        // Use only the initial keyframe to avoid the default 30-frame interval.
        VTSessionSetProperty(Session, kVTCompressionPropertyKey_MaxKeyFrameInterval, (__bridge CFNumberRef) @(INT32_MAX));
        VTSessionSetProperty(Session, kVTCompressionPropertyKey_RealTime, kCFBooleanFalse);
        VTSessionSetProperty(Session, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse);
        VTSessionSetProperty(Session, kVTCompressionPropertyKey_ExpectedFrameRate, (__bridge CFNumberRef) @(Fps));
        VTSessionSetProperty(Session, kVTCompressionPropertyKey_ColorPrimaries, kCVImageBufferColorPrimaries_ITU_R_709_2);
        VTSessionSetProperty(Session, kVTCompressionPropertyKey_TransferFunction, kCVImageBufferTransferFunction_sRGB);
        VTSessionSetProperty(Session, kVTCompressionPropertyKey_YCbCrMatrix, kCVImageBufferYCbCrMatrix_ITU_R_709_2);
        if (SampleRate) {
            const auto pcm = FloatAudioFormat(double(SampleRate), OutputChannels);
            CMAudioFormatDescriptionCreate(nullptr, &pcm, 0, nullptr, 0, nullptr, nullptr, &AudioFormat);
        }
        return {};
    }

    std::string Start(CMFormatDescriptionRef video) {
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:Path.c_str()]];
        [[NSFileManager defaultManager] removeItemAtURL:url error:nil];
        NSError *error = nil;
        File = [AVAssetWriter assetWriterWithURL:url fileType:AVFileTypeMPEG4 error:&error];
        if (!File) return error.localizedDescription.UTF8String;
        VideoInput = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:nil sourceFormatHint:video];
        // Keep the movie's edit list from rounding either track to the other track's clock.
        const auto scale = SampleRate ? std::lcm(int64_t{TimeScale}, SampleRate) : TimeScale;
        if (scale <= INT32_MAX) File.movieTimeScale = CMTimeScale(scale);
        VideoInput.mediaTimeScale = TimeScale;
        VideoInput.expectsMediaDataInRealTime = NO;
        [File addInput:VideoInput];
        if (SampleRate) {
            AudioInput = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio
                                                            outputSettings:@{AVFormatIDKey : @(kAudioFormatMPEG4AAC),
                                                                             AVSampleRateKey : @(SampleRate),
                                                                             AVNumberOfChannelsKey : @(OutputChannels),
                                                                             AVEncoderBitRateKey : @192000}];
            AudioInput.expectsMediaDataInRealTime = NO;
            [File addInput:AudioInput];
        }
        if (![File startWriting]) return File.error.localizedDescription.UTF8String;
        [File startSessionAtSourceTime:kCMTimeZero];
        return {};
    }

    void AddAudio(std::span<const float> frames) {
        if (!AudioFormat || frames.empty()) return;
        const auto bytes = frames.size_bytes();
        CMBlockBufferRef block = nullptr;
        CMBlockBufferCreateWithMemoryBlock(nullptr, nullptr, bytes, nullptr, nullptr, 0, bytes, kCMBlockBufferAssureMemoryNowFlag, &block);
        CMBlockBufferReplaceDataBytes(frames.data(), block, 0, bytes);
        CMSampleBufferRef sample = nullptr;
        CMAudioSampleBufferCreateReadyWithPacketDescriptions(nullptr, block, AudioFormat, CMItemCount(frames.size() / OutputChannels), CMTimeMake(int64_t(AudioFrames), int32_t(SampleRate)), nullptr, &sample);
        CFRelease(block);
        Sounds.push_back(sample);
        AudioFrames += frames.size() / OutputChannels;
    }

    // Append available samples and, when finishing, wait for both inputs to drain before returning.
    std::string Drain(bool finishing) {
        const std::scoped_lock lock{Lock};
        if (!EncodeError.empty()) return EncodeError;
        if (!File) {
            if (Frames.empty()) return {};
            if (auto error = Start(CMSampleBufferGetFormatDescription(Frames.front())); !error.empty()) return error;
        }
        const auto feed = [finishing](AVAssetWriterInput *__strong &input, std::deque<CMSampleBufferRef> &samples) {
            bool fed = false;
            while (input && !samples.empty() && input.readyForMoreMediaData) {
                if (![input appendSampleBuffer:samples.front()]) return false;
                CFRelease(samples.front());
                samples.pop_front();
                fed = true;
            }
            if (finishing && input && samples.empty()) {
                [input markAsFinished];
                input = nil;
            }
            return fed;
        };
        for (;;) {
            const bool fed_video = feed(VideoInput, Frames), fed_audio = feed(AudioInput, Sounds);
            if (File.status == AVAssetWriterStatusFailed) return File.error.localizedDescription.UTF8String;
            if (!finishing || (!VideoInput && !AudioInput)) return {};
            if (!fed_video && !fed_audio) std::this_thread::sleep_for(std::chrono::milliseconds{1});
        }
    }

    std::string Finish() {
        if (const auto status = VTCompressionSessionCompleteFrames(Session, kCMTimeInvalid); status != noErr) return std::format("completing the frames returned {}", status);
        if (auto error = Drain(true); !error.empty()) return error;
        if (!File) return "no frame was encoded";
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [File finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(done); }];
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        if (File.status != AVAssetWriterStatusCompleted) return File.error.localizedDescription.UTF8String;
        std::fstream file{Path, std::ios::in | std::ios::out | std::ios::binary};
        ZeroMovieTimes(file, 0u, std::filesystem::file_size(Path));
        return file ? std::string{} : "zeroing the movie times failed";
    }
};

VideoRecorder::VideoRecorder(
    const mtl::Context &ctx, const mtl::ComputePipeline &yuv,
    const std::filesystem::path &output_path, uint32_t x, uint32_t y, mtl::Extent2D extent, double fps,
    uint32_t audio_sample_rate, float pixel_aspect
) : Ctx{&ctx}, Yuv{&yuv}, OffsetX{x}, OffsetY{y}, Ex{extent.Width & ~1u, extent.Height}, FinalPath{output_path} {
    if (output_path.extension() == ".wav") {
        if (audio_sample_rate == 0) {
            Fail("{} needs audio, so nothing records.", output_path.string());
            return;
        }
        Wav = std::make_unique<WavWriter>(output_path, audio_sample_rate, OutputChannels);
        if (!Wav->IsOpen()) {
            Wav.reset();
            Fail("could not open {}, so nothing records.", output_path.string());
            return;
        }
        std::println("VideoRecorder: audio only @ {} Hz -> {}", audio_sample_rate, output_path.string());
        return;
    }
    if (Ex.Width == 0 || Ex.Height == 0) {
        Fail("the viewport extent is under 2x1, so nothing records.");
        return;
    }
    std::println("VideoRecorder: {}x{} @ {}fps{} -> {}", Ex.Width, Ex.Height, fps, audio_sample_rate ? " with audio" : "", output_path.string());
    const mtl::AutoreleaseScope pool;
    Video = std::make_unique<Encoder>();
    Video->Path = output_path;
    Video->Fps = fps;
    Video->TimeScale = VideoTimeScale(fps);
    Video->SampleRate = audio_sample_rate;
    if (const auto error = Video->Open(Ex, pixel_aspect); !error.empty()) {
        Fail("could not open the encoder for {}: {}", output_path.string(), error);
        Video.reset();
    }
}

VideoRecorder::~VideoRecorder() { Stop(); }

bool VideoRecorder::AnyFailed() { return RecordingFailed; }

void VideoRecorder::Stop() {
    if (!Video) {
        if (Wav) std::println("VideoRecorder: wrote {} audio frames to {}", Wav->FramesWritten(), FinalPath.string());
        Wav.reset();
        return;
    }
    const mtl::AutoreleaseScope pool;
    if (const auto error = Video->Finish(); !error.empty()) Fail("encoding {} failed: {}", FinalPath.string(), error);
    std::println("VideoRecorder: wrote {} frames", FrameCount);
    if (Video->AudioFormat) std::println("VideoRecorder: wrote {} audio frames", Video->AudioFrames);
    Video.reset();
}

void VideoRecorder::CaptureAudio(std::span<const float> frames) {
    if (Video) return Video->AddAudio(frames);
    if (!Wav || Wav->Write(frames)) return;
    Fail("the wav write to {} failed, which stops the recording.", FinalPath.string());
    Wav.reset();
}

void VideoRecorder::CaptureFrame(const mtl::Texture &texture) {
    // Count audio-only frames for pacing and duration accounting.
    if (!Video) {
        if (Wav) ++FrameCount;
        return;
    }

    const mtl::AutoreleaseScope pool;
    const auto stop = [this](const std::string &error) {
        Fail("recording {} stopped: {}", FinalPath.string(), error);
        Stop();
    };
    CVPixelBufferRef pixels = nullptr;
    if (const auto status = CVPixelBufferPoolCreatePixelBuffer(nullptr, VTCompressionSessionGetPixelBufferPool(Video->Session), &pixels); status != kCVReturnSuccess) {
        return stop(std::format("no pixel buffer for a frame ({})", status));
    }
    // Plane textures share storage with the pixel buffer.
    const auto plane = [&](MTL::PixelFormat format, uint32_t width, uint32_t index) {
        auto *descriptor = MTL::TextureDescriptor::texture2DDescriptor(format, width, Ex.Height, false);
        descriptor->setUsage(MTL::TextureUsageShaderWrite);
        descriptor->setStorageMode(MTL::StorageModeShared);
        return mtl::Texture{*Ctx, NS::TransferPtr(Ctx->Device->newTexture(descriptor, CVPixelBufferGetIOSurface(pixels), index)), {width, Ex.Height}};
    };
    const auto luma = plane(MTL::PixelFormatR16Uint, Ex.Width, 0u), chroma = plane(MTL::PixelFormatRG16Uint, Ex.Width / 2u, 1u);
    auto command = Ctx->Begin();
    {
        mtl::PassChain chain{command};
        const auto compute = chain.BeginCompute("VideoYuv");
        Yuv->Bind(compute);
        compute.Cmd->SetTexture(*texture, 0);
        compute.Cmd->SetTexture(*luma, 1);
        compute.Cmd->SetTexture(*chroma, 2);
        compute.Cmd->SetBytes(VideoYuvPushConstants{.OriginX = OffsetX, .OriginY = OffsetY, .Width = Ex.Width, .Height = Ex.Height}, 0);
        compute->dispatchThreads(MTL::Size(Ex.Width / 2u, Ex.Height, 1), MTL::Size(16, 16, 1));
    }
    const auto completion = Ctx->Run(std::move(command));
    const auto pts = Video->Timestamp(FrameCount);
    const auto duration = CMTimeSubtract(Video->Timestamp(FrameCount + 1), pts);
    const auto encoded = completion.Error.empty() ? VTCompressionSessionEncodeFrame(Video->Session, pixels, pts, duration, nullptr, nullptr, nullptr) : noErr;
    CVPixelBufferRelease(pixels);
    if (!completion.Error.empty()) return stop(std::format("the frame conversion failed: {}", completion.Error));
    if (encoded != noErr) return stop(std::format("encoding a frame returned {}", encoded));
    ++FrameCount;
    if (auto error = Video->Drain(false); !error.empty()) stop(error);
}
