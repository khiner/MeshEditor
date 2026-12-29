#include "VideoReader.h"

#import <AVFoundation/AVFoundation.h>
#import <Accelerate/Accelerate.h>
#import <VideoToolbox/VideoToolbox.h>

#include <bit>
#include <cmath>
#include <utility>

namespace {
double SecondsOf(id sample) { return CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp((__bridge CMSampleBufferRef)sample)); }
CVPixelBufferRef PictureOf(id sample) { return CMSampleBufferGetImageBuffer((__bridge CMSampleBufferRef)sample); }

// Convert a video's pictures to another encoding.
struct Converter {
    OSType Format;
    CFStringRef Primaries, Transfer, Matrix;
    id Session{}, Picture{};

    // The result is valid until the next call, and null on failure.
    CVPixelBufferRef Convert(CVPixelBufferRef from) {
        if (!from) return nullptr;
        if (!Session) {
            VTPixelTransferSessionRef session{};
            CVPixelBufferRef picture{};
            auto *attributes = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}};
            if (VTPixelTransferSessionCreate(nullptr, &session) != noErr) return nullptr;
            Session = CFBridgingRelease(session);
            VTSessionSetProperty(session, kVTPixelTransferPropertyKey_DestinationColorPrimaries, Primaries);
            VTSessionSetProperty(session, kVTPixelTransferPropertyKey_DestinationTransferFunction, Transfer);
            VTSessionSetProperty(session, kVTPixelTransferPropertyKey_DestinationYCbCrMatrix, Matrix);
            if (CVPixelBufferCreate(nullptr, CVPixelBufferGetWidth(from), CVPixelBufferGetHeight(from), Format, (__bridge CFDictionaryRef)attributes, &picture) != kCVReturnSuccess) return nullptr;
            Picture = CFBridgingRelease(picture);
        }
        auto *to = (__bridge CVPixelBufferRef)Picture;
        return VTPixelTransferSessionTransferImage((__bridge VTPixelTransferSessionRef)Session, from, to) == noErr ? to : nullptr;
    }
};
} // namespace

struct VideoReader::Decoder {
    AVAssetReader *Reader;
    AVAssetReaderTrackOutput *Output;
    CGAffineTransform Turn; // From the stored picture to the shown one, in texels of its natural size, with vImage's upward axes
    CGSize Natural, Size;
    double Start, End, Rate;
    bool HighRange;
    uint64_t Frames, Frame{0u};
    id Shown{}, Following{};
    Converter ToPq{kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, kCVImageBufferColorPrimaries_ITU_R_2020, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, kCVImageBufferYCbCrMatrix_ITU_R_2020};
    Converter ToRec709{kCVPixelFormatType_32BGRA, kCVImageBufferColorPrimaries_ITU_R_709_2, kCVImageBufferTransferFunction_ITU_R_709_2, kCVImageBufferYCbCrMatrix_ITU_R_709_2};

    id Read() const {
        // Some buffers mark an edit or a gap, and have no picture.
        id sample = nil;
        do sample = CFBridgingRelease([Output copyNextSampleBuffer]);
        while (sample && !PictureOf(sample));
        return sample;
    }
};

VideoReader::VideoReader(const std::filesystem::path &path, double start, double seconds, double rate) {
    @autoreleasepool {
        auto *asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:@(path.c_str())] options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}];
        AVAssetTrack *track = [asset.tracks filteredArrayUsingPredicate:[NSPredicate predicateWithFormat:@"mediaType == %@", AVMediaTypeVideo]].firstObject;
        auto *reader = track ? [AVAssetReader assetReaderWithAsset:asset error:nil] : nil;
        const auto frames = std::llround(seconds * rate);
        if (!reader || !(start >= 0.) || frames < 1) return;
        // The system converts HLG to a darker picture than its SDR version, and PQ to a matching one, so high dynamic range goes through PQ.
        // The asset reader does not convert a phone's Dolby Vision file to PQ, so Next does.
        const bool high_range = [track hasMediaCharacteristic:AVMediaCharacteristicContainsHDRVideo];
        auto *settings = high_range ? @{(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange)} : @{
            (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
            // Without these, the pictures keep the video's own encoding.
            AVVideoColorPropertiesKey : @{
                AVVideoColorPrimariesKey : AVVideoColorPrimaries_ITU_R_709_2,
                AVVideoTransferFunctionKey : AVVideoTransferFunction_ITU_R_709_2,
                AVVideoYCbCrMatrixKey : AVVideoYCbCrMatrix_ITU_R_709_2,
            },
        };
        auto *output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track outputSettings:settings];
        output.alwaysCopiesSampleData = NO;
        if (![reader canAddOutput:output]) return;
        [reader addOutput:output];
        reader.timeRange = CMTimeRangeMake(CMTimeMakeWithSeconds(start, 90'000), kCMTimePositiveInfinity);
        if (![reader startReading]) return;
        auto turn = track.preferredTransform;
        turn = CGAffineTransformMake(turn.a, -turn.b, -turn.c, turn.d, 0., 0.);
        const auto shown = CGRectApplyAffineTransform({CGPointZero, track.naturalSize}, turn);
        turn.tx = -shown.origin.x, turn.ty = -shown.origin.y;
        auto video = std::make_unique<Decoder>(reader, output, turn, track.naturalSize, shown.size, start, CMTimeGetSeconds(CMTimeRangeGetEnd(track.timeRange)), rate, high_range, uint64_t(frames));
        video->Shown = video->Read(), video->Following = video->Read();
        if (video->Shown) Video = std::move(video);
    }
}
VideoReader::~VideoReader() = default;

uint32_t VideoReader::Next(DecodedImage &frame) {
    if (!Video || Video->Frame == Video->Frames) return 0u;
    @autoreleasepool {
        auto &video = *Video;
        // A frame shows the picture nearest in time from before the middle of this frame and the next.
        // Where two are as near, the last bit of these sums decides.
        const auto at = [&] { return video.Start + double(video.Frame) / video.Rate; };
        const auto passed = [&] { return video.Following && SecondsOf(video.Following) < at() + .5 / video.Rate; };
        while (passed()) video.Shown = std::exchange(video.Following, video.Read());
        const auto first = video.Frame;
        const bool failed = !video.Following && video.Reader.status == AVAssetReaderStatusFailed;
        while (video.Frame < video.Frames && !passed() && (video.Following || (!failed && at() < video.End))) ++video.Frame;
        if (video.Frame == first) return 0u;

        auto *picture = PictureOf(video.Shown);
        if (video.HighRange) picture = video.ToRec709.Convert(video.ToPq.Convert(picture));
        if (!picture) return 0u;
        frame.Width = uint32_t(std::lround(video.Size.width)), frame.Height = uint32_t(std::lround(video.Size.height));
        frame.Pixels.resize(size_t(frame.Width) * frame.Height * 4u);
        CVPixelBufferLockBaseAddress(picture, kCVPixelBufferLock_ReadOnly);
        const vImage_Buffer in{CVPixelBufferGetBaseAddress(picture), CVPixelBufferGetHeight(picture), CVPixelBufferGetWidth(picture), CVPixelBufferGetBytesPerRow(picture)};
        const vImage_Buffer out{frame.Pixels.data(), frame.Height, frame.Width, frame.Width * 4u};
        const auto turn = CGAffineTransformScale(video.Turn, video.Natural.width / double(in.width), video.Natural.height / double(in.height));
        const auto warp = std::bit_cast<vImage_CGAffineTransform>(turn);
        // The warp takes longer than the rest, and slows the work after it.
        const bool warps = !CGAffineTransformIsIdentity(turn);
        constexpr uint8_t ToRgba[]{2, 1, 0, 3}, Black[4]{};
        if (warps) vImageAffineWarpCG_ARGB8888(&in, &out, nullptr, &warp, Black, kvImageEdgeExtend);
        vImagePermuteChannels_ARGB8888(warps ? &out : &in, &out, ToRgba, kvImageNoFlags);
        CVPixelBufferUnlockBaseAddress(picture, kCVPixelBufferLock_ReadOnly);
        return uint32_t(video.Frame - first);
    }
}
