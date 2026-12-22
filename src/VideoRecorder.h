#pragma once

#include "metal/Image.h"

#include <filesystem>

namespace mtl {
struct ComputePipeline;
} // namespace mtl
struct WavWriter;

// Record 10-bit 4:2:2 HEVC with optional AAC of the master mix at a nonzero sample rate, or the master mix's float audio for .wav.
// Video omits the last column of odd-width regions.
// Identical inputs produce identical files.
// IsActive remains false on startup failure.
struct VideoRecorder {
    // `yuv` writes the captured region into the planes of a video frame.
    VideoRecorder(
        const mtl::Context &, const mtl::ComputePipeline &yuv,
        const std::filesystem::path &output_path, uint32_t x, uint32_t y, mtl::Extent2D extent, double fps,
        uint32_t audio_sample_rate = 0, float pixel_aspect = 1
    );
    ~VideoRecorder();

    VideoRecorder(const VideoRecorder &) = delete;
    VideoRecorder &operator=(const VideoRecorder &) = delete;

    void CaptureFrame(const mtl::Texture &);

    // Interleaved frames of OutputChannels samples
    void CaptureAudio(std::span<const float>);

    bool IsActive() const { return Wav || Video; }
    uint64_t CapturedFrameCount() const { return FrameCount; }

    // Finish recording and preserve the frame count across subsequent ignored captures.
    void Stop();

    // Return whether any recording failed during this process.
    static bool AnyFailed();

private:
    struct Encoder;

    const mtl::Context *Ctx{nullptr};
    const mtl::ComputePipeline *Yuv{nullptr};
    uint32_t OffsetX{0}, OffsetY{0};
    mtl::Extent2D Ex{};

    std::unique_ptr<Encoder> Video;
    uint64_t FrameCount{0};

    std::filesystem::path FinalPath;
    std::unique_ptr<WavWriter> Wav;
};
