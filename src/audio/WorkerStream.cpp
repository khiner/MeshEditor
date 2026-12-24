#include "audio/WorkerStream.h"
#include "audio/AudioSystem.h"

#include <AudioToolbox/AudioToolbox.h>
#include <mach/mach_time.h>
#include <os/workgroup.h>
#include <pthread.h>

#include <bit>
#include <cmath>
#include <optional>
#include <thread>

namespace {
constexpr uint32_t Block{ml::PedalBlock};
// A resampler holds back up to 20 of its input frames until more follow.
constexpr uint32_t HeldBack{32};
constexpr uint32_t FadeFrames{8u * Block};

// Destroyed streams whose threads still run
std::atomic<int64_t> Ending{0};

// One thread writes from Written, and another reads the frames before it.
struct Ring {
    Ring(uint32_t channels, uint64_t frames) : Channels{channels}, Size{std::bit_ceil(frames)}, Frames(Size * channels) {}

    std::span<float> At(uint64_t frame) { return std::span{Frames}.subspan((frame & (Size - 1u)) * Channels, Channels); }

    const uint32_t Channels;
    const uint64_t Size;
    std::vector<float> Frames;
    std::atomic<uint64_t> Written{0u}, Read{0u};
};

// The system sets the speed of the thread's core for each run to end by its deadline.
// Without one, an idle machine runs a hop at a third of full speed.
struct Deadlines {
    explicit Deadlines(double seconds) {
        mach_timebase_info_data_t tick;
        mach_timebase_info(&tick);
        Allowed = uint64_t(seconds * 1e9 * tick.denom / tick.numer);
        Joined = Interval && os_workgroup_join(Interval, &Token) == 0;
    }
    ~Deadlines() {
        if (Joined) os_workgroup_leave(Interval, &Token);
        if (Interval) os_release(Interval);
    }

    bool Run(auto &&run) {
        const uint64_t start = mach_absolute_time();
        const bool started = Joined && os_workgroup_interval_start(Interval, start, start + Allowed, nullptr) == 0;
        const bool ran = run();
        if (started) (void)os_workgroup_interval_finish(Interval, nullptr);
        return ran;
    }

    const os_workgroup_interval_t Interval{AudioWorkIntervalCreate("WorkerStream", OS_CLOCK_MACH_ABSOLUTE_TIME, nullptr)};
    os_workgroup_join_token_s Token{};
    uint64_t Allowed;
    bool Joined;
};
} // namespace

struct WorkerStream::Shared {
    Shared(std::shared_ptr<ml::HopStream> stream, uint32_t rate, uint32_t callback)
        : Stream{std::move(stream)}, Rate{rate}, Hop{Device(Shape.Hop)}, Ahead{Reserve(std::max(callback, Block))},
          Latency{Hop + Ahead + (Rate == Shape.Rate ? 0u : HeldBack + Device(HeldBack))}, In{Shape.Inputs, Rate + Latency}, Out{Shape.Outputs, Rate + Latency} {}

    uint32_t Device(uint32_t frames) const { return uint32_t(std::ceil(double(frames) * Rate / Shape.Rate)); }
    uint32_t Reserve(uint32_t callback) const {
        // A callback reads all its blocks at once, and up to a block more when it is not a whole number of them.
        const uint32_t whole = (Device(Shape.Ahead) + callback - 1u) / callback * callback + (callback % Block ? Block - 1u : 0u);
        // An effect's hop of whole blocks at the device's rate has its input when a block ends, a block before any other may.
        return Shape.Inputs && Rate == Shape.Rate && Shape.Hop % Block == 0u ? whole - std::min(whole, Block) : whole;
    }

    void Work() {
        const auto to_stream = MakeResampler(Rate, Shape.Rate, std::max(Shape.Inputs, 1u)), to_device = MakeResampler(Shape.Rate, Rate, Shape.Outputs);
        const size_t hop = size_t(Shape.Hop) * Shape.Inputs;
        std::vector<float> heard, out(size_t(Shape.Hop) * Shape.Outputs), run; // `heard` has not run yet.
        // Half the reserve is left for a run that starts late. A source's run waits for a model's thread, which a deadline for this one does not speed up.
        std::optional<Deadlines> deadlines;
        if (Shape.Inputs) deadlines.emplace(.5 * Shape.Ahead / Shape.Rate);
        const auto runs = [&] { return Stream->Run(std::span{heard}.first(hop), out); };
        Wakes.wait(0);
        for (auto seen = Wakes.load(); !Ended.load(); seen = Wakes.load()) {
            const uint64_t fed = In.Written.load(std::memory_order_acquire);
            run.clear();
            for (uint64_t frame = In.Read.load(std::memory_order_relaxed); frame < fed; ++frame) run.append_range(In.At(frame));
            if (!run.empty()) heard.append_range(to_stream(run));
            In.Read.store(fed, std::memory_order_release);
            const uint64_t written = Out.Written.load(std::memory_order_relaxed), read = Out.Read.load(std::memory_order_acquire);
            if (Shape.Inputs ? heard.size() < hop : !Stream->Continues(uint32_t((written - read) * Shape.Rate / Rate)) && written - read >= Ahead) {
                if (Shape.Inputs) {
                    // A resampler may also give the frames it held back, so the hop may have its input that many frames sooner.
                    const uint64_t lacking = (hop - heard.size()) / Shape.Inputs * Rate / Shape.Rate;
                    Due.store(fed + lacking - std::min<uint64_t>(lacking, HeldBack), std::memory_order_relaxed);
                }
                Wakes.wait(seen);
                continue;
            }
            // Skip a hop that an effect would finish too late to play.
            if (Shape.Inputs && written + Hop <= read) std::ranges::fill(out, 0.f);
            else if (!(deadlines ? deadlines->Run(runs) : runs())) {
                Failed.store(true);
                break;
            }
            heard.erase(heard.begin(), heard.begin() + ptrdiff_t(hop));
            run = to_device(out);
            for (size_t i = 0u; i < run.size(); ++i) Out.At(written + i / Shape.Outputs)[i % Shape.Outputs] = run[i];
            Out.Written.store(written + run.size() / Shape.Outputs, std::memory_order_release);
            Advance(Runs);
        }
        Advance(Runs);
    }
    static void Advance(std::atomic<int64_t> &count) {
        count.fetch_add(1);
        count.notify_all();
    }

    const std::shared_ptr<ml::HopStream> Stream;
    const ml::HopStream::Shape Shape{Stream->Format};
    const uint32_t Rate, Hop, Ahead, Latency;
    Ring In, Out;
    std::atomic<int64_t> Wakes{0}, Runs{0}; // The worker waits on Wakes, and a waiting reader on Runs.
    std::atomic<uint64_t> Due{0u}; // Frames of In before which an effect's next hop lacks input
    std::atomic<bool> Ended{false}, Failed{false};

    // Audio thread only
    bool Plays{false};
    bool Late{false};
    bool Sounds{false};
    std::array<float, OutputChannels> Last{};
};

WorkerStream::WorkerStream(std::shared_ptr<ml::HopStream> stream, uint32_t rate, uint32_t callback, std::shared_ptr<WorkerStream> replaced)
    : Stream{std::move(stream)}, State{std::make_shared<Shared>(Stream, rate, callback)}, Replaced{std::move(replaced)}, FadeState{Replaced ? Fade::Waits : Fade::Ended} {
    std::thread{[state = State] mutable {
        // A new thread has the default class, which the work of any other program delays.
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        state->Work();
        state->Ended.wait(false);
        state.reset();
        Shared::Advance(Ending);
    }}.detach();
}
WorkerStream::~WorkerStream() {
    Ending.fetch_sub(1);
    State->Ended.store(true);
    State->Ended.notify_all();
    Shared::Advance(State->Wakes);
}
void WorkerStream::WaitForThreads() {
    for (int64_t ending = Ending.load(); ending < 0; ending = Ending.load()) Ending.wait(ending);
}

bool WorkerStream::Failed() const { return State->Failed.load(); }

std::shared_ptr<WorkerStream> WorkerStream::Playing(std::shared_ptr<WorkerStream> stream) {
    while (stream) {
        auto state = Fade::Waits;
        if (!stream->FadeState.compare_exchange_strong(state, Fade::Never) && state != Fade::Never) break;
        stream = stream->Replaced;
    }
    return stream && !stream->Failed() ? stream : nullptr;
}
void WorkerStream::DropReplaced() {
    if (FadeState.load(std::memory_order_acquire) == Fade::Ended) Replaced.reset();
    else Replaced->DropReplaced();
}

bool WorkerStream::Read(const float *in, uint32_t channels, float *out, bool wait) {
    const bool plays = ReadOwn(in, channels, out, wait);
    auto state = FadeState.load(std::memory_order_relaxed);
    if (state == Fade::Ended) return plays;
    if (state == Fade::Waits && (!plays || State->Sounds) && FadeState.compare_exchange_strong(state, Fade::Fades)) state = Fade::Fades;
    if (state == Fade::Fades && !plays) {
        FadeState.store(Fade::Ended, std::memory_order_release);
        return false;
    }
    std::array<float, OutputChannels * Block> replaced{};
    Replaced->Read(in, channels, replaced.data(), wait);
    for (uint32_t channel = 0u; channel < State->Shape.Outputs; ++channel) {
        for (uint32_t i = 0u; i < Block; ++i) {
            auto &to = out[channel * Block + i];
            to = std::lerp(replaced[channel * Block + i], plays ? to : 0.f, state == Fade::Fades ? float(Faded + i + 1u) / FadeFrames : 0.f);
        }
    }
    if (state == Fade::Fades && (Faded += Block) == FadeFrames) FadeState.store(Fade::Ended, std::memory_order_release);
    return true;
}
bool WorkerStream::ReadOwn(const float *in, uint32_t channels, float *out, bool wait) {
    auto &s = *State;
    const auto until = [&](auto &&ready) {
        for (auto seen = s.Runs.load(); !ready(); seen = s.Runs.load()) {
            if (!wait || s.Failed.load()) return false;
            s.Runs.wait(seen);
        }
        return true;
    };
    bool fits = true, wakes = true;
    auto first = int64_t(s.Out.Read.load(std::memory_order_relaxed));
    // A stream that does not play starts with the frames to last through its next hop.
    const int64_t needed = s.Plays || wait ? Block : s.Ahead;
    if (s.Shape.Inputs) {
        const uint64_t fed = s.In.Written.load(std::memory_order_relaxed);
        fits = until([&] { return fed + Block - s.In.Read.load(std::memory_order_acquire) <= s.In.Size; });
        if (fits) {
            for (uint32_t channel = 0u; channel < s.Shape.Inputs; ++channel) {
                for (uint32_t i = 0u; i < Block; ++i) {
                    s.In.At(fed + i)[channel] = s.Shape.Inputs < channels ? .5f * (in[i] + in[Block + i]) : in[std::min(channel, channels - 1u) * Block + i];
                }
            }
            s.In.Written.store(fed + Block, std::memory_order_release);
            first = int64_t(fed) - int64_t(s.Latency);
            wakes = fed + Block >= s.Due.load(std::memory_order_relaxed);
        }
    }
    if (wakes) Shared::Advance(s.Wakes);
    const bool ready = fits && until([&] { return int64_t(s.Out.Written.load(std::memory_order_acquire)) - first >= needed; });
    if (s.Failed.load()) return false;

    // Fade over the block after an underrun, and over the first one that plays again.
    s.Late |= !ready && s.Plays;
    const bool rises = ready && !s.Plays && s.Late;
    for (uint32_t channel = 0u; channel < s.Shape.Outputs; ++channel) {
        auto *to = out + channel * Block;
        for (uint32_t i = 0u; i < Block; ++i) {
            const float gain = float(i + 1u) / Block;
            if (!ready) to[i] = s.Last[channel] * (1.f - gain);
            else to[i] = first + int64_t(i) < 0 ? 0.f : (rises ? gain : 1.f) * s.Out.At(uint64_t(first + int64_t(i)))[channel];
        }
        s.Last[channel] = to[Block - 1u];
    }
    s.Plays = ready;
    s.Sounds = ready && first >= 0;
    if (s.Shape.Inputs ? fits : ready) s.Out.Read.store(uint64_t(std::max<int64_t>(first + Block, 0)), std::memory_order_release);
    return true;
}
