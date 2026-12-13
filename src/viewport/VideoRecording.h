#pragma once

#include "VideoRecorder.h"
#include "audio/AudioTypes.h"

struct VideoRecording {
    std::unique_ptr<VideoRecorder> Recorder;
    std::pair<uvec2, mtl::Extent2D> Region; // Locked at StartRecording.
    float CameraAspect{0}; // The look-through camera's aspect at StartRecording, or 0 without one.
    std::vector<float> Drained{}; // Temporary audio drained per frame
    // Use the monitor-level master mix for playback recordings and pascals for measurements.
    bool Monitor{false};
    MonitorLimiter Limiter{}; // Recording envelope independent of the device envelope
    // Render audio on this thread per captured frame when no device produces audio.
    uint32_t OfflineRate{0};
    double OfflineCarry{0}; // Carry fractional audio frames to keep audio synchronized at nonintegral frames per video frame.
    int Fps{0};
};
