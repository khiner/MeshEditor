#pragma once

// Streams float frames of interleaved channels into a 32-bit float wav file.
struct WavWriter {
    // Writes have no effect after an open failure.
    WavWriter(const std::filesystem::path &, uint32_t sample_rate, uint32_t channels = 1);
    ~WavWriter();

    WavWriter(const WavWriter &) = delete;
    WavWriter &operator=(const WavWriter &) = delete;

    bool IsOpen() const;
    // Return false on write failure.
    bool Write(std::span<const float>);
    uint64_t FramesWritten() const;

private:
    struct Impl;
    std::unique_ptr<Impl> State;
};
