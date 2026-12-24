#pragma once

#include "ml/Models.h"

#include <atomic>
#include <memory>

// Runs a HopStream on its own thread. A source stops when nothing reads it (see HopStream::Continues).
// Late frames play as silence. A source then resumes where it stopped, and an effect drops them.
struct WorkerStream {
    // `callback` is the most frames of one read. `replaced` plays until this stream's first frames, then fades into it.
    WorkerStream(std::shared_ptr<ml::HopStream>, uint32_t rate, uint32_t callback = ml::PedalBlock, std::shared_ptr<WorkerStream> replaced = {});
    // Ends the thread after the hop it runs, without waiting for it.
    ~WorkerStream();

    const std::shared_ptr<ml::HopStream> Stream;

    // Audio thread, once per block. `in` and `out` hold AudioBlock frames per channel, one channel after another.
    bool Read(const float *in, uint32_t channels, float *out, bool wait);

    bool Failed() const;

    // `stream`, or the stream that still plays in its place
    static std::shared_ptr<WorkerStream> Playing(std::shared_ptr<WorkerStream> stream);
    // Not for the audio thread: it frees memory.
    void DropReplaced();

    static void WaitForThreads();

private:
    struct Shared;
    enum class Fade : uint8_t { Waits,
                                Fades,
                                Never,
                                Ended };

    bool ReadOwn(const float *in, uint32_t channels, float *out, bool wait);

    const std::shared_ptr<Shared> State;
    std::shared_ptr<WorkerStream> Replaced; // The audio thread reads it until the fade has ended.
    std::atomic<Fade> FadeState;
    uint32_t Faded{0u}; // Frames, audio thread only
};
