#pragma once

#include "metal/Image.h"

#include <filesystem>

namespace mtl {
struct ComputePipeline;
} // namespace mtl
struct WavWriter;

// Record a fixed viewport region as an HEVC video, with mono AAC audio when the audio sample rate is nonzero, or mono float audio to a .wav path.
// Video frames are 10-bit 4:2:2 with an even width, so a region of odd width leaves out its last column.
// Equal frames and audio write equal files.
// IsActive is false when startup fails.
struct VideoRecorder {
    // `yuv` writes the captured region into the planes of a video frame.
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

    // Finish the file. Later captures do nothing, and the frame count remains.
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
    std::unique_ptr<WavWriter> Wav; // Writes an audio-only recording.
};
