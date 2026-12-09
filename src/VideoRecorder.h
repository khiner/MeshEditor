#pragma once

#include "metal/Image.h"

#include <filesystem>

namespace mtl {
struct ComputePipeline;
} // namespace mtl
struct WavWriter;

// Record a fixed viewport region as H.264 or mono float audio to a .wav path.
// Video encodes in process, byte for byte as `ffmpeg -pix_fmt yuv444p -c:v libx264` encodes the region's BGRA pixels.
// Muxing audio into a video requires ffmpeg on PATH.
// IsActive is false when startup fails.
// Stop muxes captured audio when the audio sample rate is nonzero.
struct VideoRecorder {
    // `yuv` converts the captured region to the planes of a video frame.
    VideoRecorder(
        const mtl::Context &, const mtl::ComputePipeline &yuv,
        const std::filesystem::path &output_path, uint32_t x, uint32_t y, mtl::Extent2D extent, int fps,
        uint32_t audio_sample_rate = 0
    );
    ~VideoRecorder();

    VideoRecorder(const VideoRecorder &) = delete;
    VideoRecorder &operator=(const VideoRecorder &) = delete;

    void CaptureFrame(const mtl::Texture &);

    // Capture mono frames at the configured sample rate.
    void CaptureAudio(std::span<const float>);

    bool IsActive() const { return Wav || Video; }
    uint64_t CapturedFrameCount() const { return FrameCount; }

    // Return whether any recording failed during this process.
    static bool AnyFailed();

private:
    struct Encoder;

    void Stop();

    const mtl::Context *Ctx{nullptr};
    const mtl::ComputePipeline *Yuv{nullptr};
    uint32_t OffsetX{0}, OffsetY{0};
    mtl::Extent2D Ex{};

    mtl::ResidentBuffer Planes; // The Y, U and V planes of the frame being encoded.

    std::unique_ptr<Encoder> Video;
    uint64_t FrameCount{0};

    std::filesystem::path FinalPath, VideoPath, AudioPath;
    std::unique_ptr<WavWriter> Wav;
};
