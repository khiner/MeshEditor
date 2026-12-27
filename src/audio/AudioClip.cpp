#include "audio/AudioClip.h"
#include "audio/ClipPages.h"

#include <array>
#include <bit>
#include <numbers>

SoundInterval ScheduleSound(const AudioEmitter &sound, double duration, double stage_start, double stage_stop) {
    double start = sound.Mode == SoundMode::LoopStage ? stage_start : sound.Start;
    double stop = stage_stop;
    if (sound.HasEnd()) {
        if (!std::isfinite(sound.End)) return {};
        start = std::min(sound.Start, sound.End);
        stop = std::min(stop, std::max(sound.Start, sound.End));
    }
    if (!(duration > 0) || !std::isfinite(start) || !std::isfinite(sound.Offset)) return {};
    const double offset = std::clamp(sound.Offset, 0., duration);
    if (!sound.Loops()) stop = std::min(stop, start + (duration - offset));
    return {start, stop, offset, sound.Loops()};
}

namespace {
// Sample a Blackman-windowed sinc once. A per-voice rate ratio scales its support, so
// seeking needs no converter history and filtering can never reach past a trim boundary.
constexpr int Radius = 16, Resolution = 1024;
const auto Sinc = [] {
    std::array<float, Radius * Resolution + 2> table{};
    table[0] = 1.f;
    for (size_t i = 1; i < Radius * Resolution; ++i) {
        const double x = std::numbers::pi * double(i) / Resolution;
        table[i] = float(std::sin(x) / x * (.42 + .5 * std::cos(x / Radius) + .08 * std::cos(2 * x / Radius)));
    }
    return table;
}();

} // namespace

void Waveform::Append(std::span<const float> mono, uint64_t first) {
    while (!mono.empty()) {
        const auto block = first / Block, offset = first % Block;
        const auto n = std::min<size_t>(Block - offset, mono.size());
        auto root = 2 * block + 1;
        const auto peak = WavePeak::Of(mono.first(n));
        if (offset) Tree[root].Add(peak);
        else Tree.insert(Tree.end(), {WavePeak{}, peak});
        // Finish each subtree whose rightmost leaf is this block, including a partially filled last block.
        for (size_t stride = 1; block & stride; stride *= 2) {
            root -= stride;
            Tree[root] = Tree[root - stride];
            Tree[root].Add(Tree[root + stride]);
        }
        first += n;
        mono = mono.subspan(n);
    }
}

WavePeak Waveform::Peak(std::span<const float> mono, size_t begin, size_t end) const {
    end = std::min(end, mono.size());
    if (begin >= end) return {};
    if (Tree.empty() || end - begin < Block) return WavePeak::Of(mono.subspan(begin, end - begin));
    WavePeak peak{mono[begin], mono[begin]};
    const size_t first = (begin + Block - 1) / Block, last = end / Block;
    if (begin < first * Block) peak.Add(WavePeak::Of(mono.subspan(begin, first * Block - begin)));
    if (first < last) peak.Add(Overview(first * Block, last * Block));
    if (last * Block < end) peak.Add(WavePeak::Of(mono.subspan(last * Block, end - last * Block)));
    return peak;
}

// At a distant zoom include both edge blocks. A short impulse remains visible even without its PCM page.
WavePeak Waveform::Overview(uint64_t begin, uint64_t end) const {
    if (Tree.empty() || begin >= end) return {};
    const auto first = begin / Block, last = (end - 1) / Block + 1;
    WavePeak peak{INFINITY, -INFINITY};
    for (size_t i = first; i < last;) {
        const auto width = size_t{1} << std::min<size_t>(std::countr_zero(i), std::bit_width(last - i) - 1);
        peak.Add(Tree[2 * i + width]);
        i += width;
    }
    return peak;
}

namespace {
float Mean(const float *frame, uint32_t channels) {
    float sum{};
    for (uint32_t c = 0; c < channels; ++c) sum += frame[c];
    return sum / float(channels);
}

void DownmixFrames(std::span<const float> frames, uint32_t channels, std::span<float> mono) {
    for (size_t i = 0; i < mono.size(); ++i) mono[i] = Mean(frames.data() + i * channels, channels);
}
} // namespace

uint64_t ClipMedia::Frames() const {
    if (Pages) return Pages->Frames;
    return Channels ? Samples.size() / Channels : 0;
}

void ClipMedia::AddPeaks(std::span<const float> samples, uint64_t first) {
    if (Channels > 1) {
        Downmix.resize(samples.size() / Channels);
        DownmixFrames(samples, Channels, Downmix);
        samples = Downmix;
    }
    Peaks.Append(samples, first);
}

bool ClipMedia::Append(std::span<const float> samples) {
    if (!Channels || samples.size() % Channels) return false;
    if (!Pages && (Samples.size() + samples.size()) * sizeof(float) <= ClipPages::Budget / 2) {
        Samples.append_range(samples);
        return true;
    }
    if (!Pages) {
        Pages = std::make_shared<ClipPages>(Channels);
        if (!Append(Samples)) return false;
        std::vector<float>{}.swap(Samples);
    }
    const auto first = Frames();
    if (!Pages->Append(samples)) return false;
    AddPeaks(samples, first);
    return true;
}

bool ClipMedia::Prepare() {
    if (Pages) std::vector<float>{}.swap(Downmix);
    else {
        Peaks.Tree.clear();
        AddPeaks(Samples, 0);
    }
    Peaks.Tree.shrink_to_fit();
    return !Pages || Pages->Start();
}

void ClipView::Prefetch(double position, bool loop) const {
    if (!*this || !Media->Pages) return;
    const uint64_t length = Range.Size();
    if (position >= double(length)) {
        if (!loop) return;
        position = std::fmod(position, double(length));
    }
    // Include the resampler's support on both sides of the starting frame.
    constexpr uint64_t radius = 128;
    const auto index = uint64_t(position);
    const auto last = length - 1;
    const auto nearby = [&](uint64_t center) {
        const auto request = [&](uint64_t at) { Media->Pages->Request(int((Range.First + at) / ClipPages::Block)); };
        request(center > radius ? center - radius : 0);
        request(std::min(last, center + radius));
    };
    nearby(index);
    if (loop && index < radius) nearby(last);
    if (loop && last - index < radius) nearby(0);
}

bool ClipMedia::Copy(uint64_t first, std::span<float> out, bool mono, bool wait) const {
    const auto stride = mono ? 1u : Channels;
    if (!stride || out.size() % stride || first > Frames() || out.size() / stride > Frames() - first) return false;
    if (!Pages) {
        const auto source = mono ? Mono() : std::span{Samples};
        std::ranges::copy(source.subspan(first * stride, out.size()), out.begin());
        return true;
    }
    bool ready = true;
    while (!out.empty()) {
        ClipPages::Pin pin;
        const auto *data = Pages->Read(pin, first, wait);
        const auto count = std::min<size_t>(out.size() / stride, ClipPages::Block - first % ClipPages::Block);
        if (!data) ready = false;
        else if (mono && Channels > 1) DownmixFrames({data, count * Channels}, Channels, out.first(count));
        else std::copy_n(data, count * stride, out.data());
        first += count;
        out = out.subspan(count * stride);
    }
    return ready;
}

std::vector<float> ClipMedia::Read(ClipRange range, bool mono, bool wait) const {
    range = range.Within(Frames());
    std::vector<float> frames(range.Size() * (mono ? 1 : Channels));
    if (!Copy(range.First, frames, mono, wait)) return {};
    return frames;
}

std::vector<float> ClipView::Onset(bool wait) const {
    if (!*this) return {};
    return Media->Read(Range.Slice({0, Media->Rate / 16}), true, wait);
}

ClipReader ClipReader::Of(const ClipView &clip, uint32_t rate, bool loop, bool mono, bool wait) {
    if (!clip || !rate) return {};
    const auto &media = *clip.Media;
    if (*clip.Range.End > media.Frames()) return {};
    if (mono && !media.Pages) return {clip.Range, media.Mono().data(), 1, double(media.Rate) / rate, loop};
    return {clip.Range, media.Samples.data(), media.Channels, double(media.Rate) / rate, loop, mono, wait, media.Pages.get()};
}

bool ClipReader::Read(double &position, float &left, float &right) {
    if (!Step) return false;
    const auto length = Range.Size();
    if (position >= double(length)) {
        if (!Loop || !length) return false;
        position = std::fmod(position, double(length));
    }
    const auto frame = int64_t(position);
    const auto data = [&](uint64_t index) -> const float * {
        const auto at = Range.First + index;
        if (at >= Available) return nullptr;
        return Pages ? Pages->Read(Pin, at, Wait) : Samples + at * Channels;
    };
    const auto unpack = [&](const float *p, float &l, float &r) {
        if (Mono && Channels > 1) l = r = Mean(p, Channels);
        else {
            l = p[0];
            r = p[Channels > 1 ? 1 : 0];
        }
    };
    if (Pages) {
        const auto future = uint64_t(frame) + ClipPages::Block / 2;
        if (future < length || Loop) Pages->Request(int((Range.First + (future < length ? future : 0)) / ClipPages::Block));
    }
    if ((Step <= 1. && position == double(frame)) || (length == 1 && Loop)) {
        const auto *p = data(frame);
        if (!p) return false;
        unpack(p, left, right);
    } else {
        // Widen the low-pass filter for downsampling, with bounded work at unusual device rates.
        const double cutoff = Step > 1. ? .94 / Step : 1.;
        const int radius = int(std::min(128., std::ceil(Radius / cutoff)));
        const auto first = frame - radius + 1, last = frame + radius;
        // Most kernels fit in one resident run. Only boundaries need a lookup per tap.
        const bool contiguous = first >= 0 && uint64_t(last) < length && Range.First + last < Available &&
            (!Pages || (Range.First + first) / ClipPages::Block == (Range.First + last) / ClipPages::Block);
        const auto *run = contiguous ? data(first) : nullptr;
        if (contiguous && !run) return false;
        float l{}, r{}, norm{};
        for (auto tap = first; tap <= last; ++tap) {
            const double x = std::abs(double(tap) - position) * (cutoff * Resolution);
            if (x >= Radius * Resolution) continue;
            const auto i = size_t(x);
            const float k = Sinc[i] + float(x - double(i)) * (Sinc[i + 1] - Sinc[i]);
            norm += k;
            const float *p;
            if (run) p = run + (tap - first) * Channels;
            else {
                auto index = tap;
                if (uint64_t(index) >= length) {
                    if (!Loop) continue;
                    index %= int64_t(length);
                    if (index < 0) index += int64_t(length);
                }
                p = data(index);
                if (!p) return false;
            }
            float x0, x1;
            unpack(p, x0, x1);
            l += k * x0;
            r += k * x1;
        }
        left = l / norm;
        right = r / norm;
    }
    position += Step;
    return true;
}
