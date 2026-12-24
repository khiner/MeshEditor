#include "ml/Compiled.h"
#include "ml/Models.h"

#include "File.h"

#include <CoreFoundation/CoreFoundation.h>

#include <atomic>
#include <charconv>
#include <cmath>
#include <format>
#include <future>
#include <mutex>
#include <numeric>
#include <ranges>
#include <unordered_map>

// Magenta RealTime 2, through the functions MeshEditorML's models/magenta-realtime-2/export.py writes
namespace ml {
namespace {
constexpr uint32_t FrameSize{1920}; // 25 frames a second
// Frames that play while a job stops a frame, which took up to 0.6 s here.
// MLX builds each kernel of a job's first run with its library lock held, which stops a frame for 0.1 to 0.2 s.
constexpr uint32_t JobAhead{MusicRate / 4u * 3u};
// What steers a frame: the style's tokens, then a number per MIDI pitch and one for drums. NotGiven leaves the choice to the model.
constexpr size_t StyleTokens{12}, Pitches{128}, DrumsAt{StyleTokens + Pitches};
constexpr int32_t NotGiven{-1};
constexpr int PromptLength{128}, StyleClip{int(HearingRate) * 10}, StyleSize{768};
constexpr int32_t PromptStart{1}, FirstByte{3};

struct Piece {
    int32_t Number;
    float Score;
};
// File format: a line per token in number order, as its score, a tab and its text. The first tokens are not text: three for control, then the 256 bytes.
const auto &Loaded() {
    static const auto pieces = [] {
        std::unordered_map<std::string, Piece> read;
        int32_t number{};
        for (const auto entry : std::views::split(File::ReadAsString(FileOf("text2musicstream", ".vocab")).value_or({}), '\n')) {
            const std::string_view line{entry};
            const auto tab = line.find('\t');
            if (tab == std::string_view::npos) continue;
            float score{};
            std::from_chars(line.data(), line.data() + tab, score);
            if (number++ >= FirstByte + 256) read.emplace(line.substr(tab + 1u), Piece{number - 1, score});
        }
        return read;
    }();
    return pieces;
}

// Lowercase, in SentencePiece's normal form, with each word after a U+2581
// File format: the size of a double-array trie of the byte sequences to replace, the trie, and the replacements, each ended by a zero byte. The longest sequence applies.
std::string Normalized(std::string_view prompt) {
    static const auto table = File::ReadAsString(FileOf("text2musicstream", ".charsmap")).value_or({});
    const auto lower = CFStringCreateMutable(nullptr, 0);
    CFStringAppendCString(lower, std::string{prompt}.c_str(), kCFStringEncodingUTF8); // Leaves it empty if the prompt is not UTF-8
    CFStringLowercase(lower, nullptr);
    std::string given(size_t(CFStringGetMaximumSizeForEncoding(CFStringGetLength(lower), kCFStringEncodingUTF8)) + 1u, '\0');
    const bool converted = CFStringGetCString(lower, given.data(), CFIndex(given.size()), kCFStringEncodingUTF8);
    CFRelease(lower);
    if (!converted) return {};
    given.resize(std::strlen(given.data()));

    const auto word = [](size_t index) {
        uint32_t value{};
        table.copy(reinterpret_cast<char *>(&value), sizeof(value), std::min(table.size(), index * sizeof(value)));
        return value;
    };
    const auto size = word(0u);
    const auto unit = [&](uint32_t node) { return node < size / sizeof(uint32_t) ? word(node + 1u) : 0u; };
    const auto children = [&](uint32_t node) { return node ^ (unit(node) >> 10u) << ((unit(node) & 512u) >> 6u); };
    std::string normal;
    for (size_t at = 0u; at < given.size();) {
        size_t end = at + 1u;
        std::string_view replacement{given.data() + at, 1u};
        uint32_t node{};
        for (size_t i = at; i < given.size(); ++i) {
            const auto byte = uint8_t(given[i]);
            node = children(node) ^ byte;
            if ((unit(node) & 0x800000FFu) != byte) break;
            if (unit(node) >> 8u & 1u) {
                end = i + 1u;
                replacement = table.c_str() + std::min(table.size(), sizeof(size) + size + (unit(children(node)) & 0x7FFFFFFFu));
            }
        }
        normal += replacement;
        at = end;
    }

    std::string words;
    for (const auto part : std::views::split(normal, ' ')) {
        if (!part.empty()) words += "\u2581" + std::string{std::string_view{part}};
    }
    return words;
}

// SentencePiece's unigram tokens: the split into pieces with the greatest sum of scores. A character in no piece becomes its bytes.
std::vector<int32_t> PromptTokens(std::string_view prompt) {
    const auto &pieces = Loaded();
    static const size_t longest = std::ranges::max(pieces | std::views::transform([](const auto &piece) { return piece.first.size(); }));
    static const float unknown = std::ranges::min(pieces | std::views::transform([](const auto &piece) { return piece.second.Score; })) - 10.f;
    const auto text = Normalized(prompt);
    const auto starts = [&](size_t at) { return at == text.size() || (uint8_t(text[at]) & 0xC0u) != 0x80u; };
    struct Split {
        double Score{-INFINITY};
        size_t Start{};
        int32_t Number{-1}; // -1 for a character in no piece
    };
    std::vector<Split> best(text.size() + 1u);
    best[0].Score = 0.;
    for (size_t start = 0u; start < text.size(); ++start) {
        if (!starts(start)) continue;
        bool character = true;
        for (size_t end = start + 1u; end <= text.size() && (character || end - start <= longest); ++end) {
            if (!starts(end)) continue;
            const auto piece = pieces.find(text.substr(start, end - start));
            const auto score = best[start].Score + (piece != pieces.end() ? piece->second.Score : character ? unknown :
                                                                                                              -INFINITY);
            if (score > best[end].Score) best[end] = {score, start, piece != pieces.end() ? piece->second.Number : -1};
            character = false;
        }
    }
    std::vector<int32_t> tokens;
    for (size_t end = text.size(); end > 0u; end = best[end].Start) {
        if (best[end].Number >= 0) tokens.push_back(best[end].Number);
        else {
            for (size_t i = end; i-- > best[end].Start;) tokens.push_back(FirstByte + uint8_t(text[i]));
        }
    }
    tokens.push_back(PromptStart);
    std::ranges::reverse(tokens);
    return tokens;
}

// A frame reuses about 90 MB of arrays. A larger cache stays in the footprint for as long as a stream plays.
auto RunLive(auto &&task, bool often = false) { return Run(std::forward<decltype(task)>(task), CacheBytes / 2u, often, ModelThread::Live); }
// A style takes a bounded time, so it always stops the job. A stream stops it for frames only while it keeps up.
// A style's batches end often, which frees the 32-bit copies of its weights sooner: 0.1 to 0.2 GB less peak memory, in no more time.
auto RunStyle(auto &&task) {
    const JobPause pause;
    return RunLive(std::forward<decltype(task)>(task), true);
}
std::vector<mx::array> Call(std::string_view part, const std::vector<mx::array> &inputs) { return Evaluated(FunctionOf(std::format("text2musicstream.{}.mlx", part))(inputs)); }
// Styles have length one, and are empty if the model failed.
std::vector<float> PromptStyle(std::span<const int32_t> tokens) {
    return RunStyle([&] { return Values(Call("text", TokenRows(tokens, {1, PromptLength}, int32_t{0}))[0]); });
}
std::vector<float> PieceStyle(std::span<const float> samples) {
    return RunStyle([&] { return Values(Call("clip", {View(samples, {1, StyleClip})})[0]); });
}
std::vector<int32_t> TokensOf(std::span<const float> style) {
    return RunStyle([&] {
        const auto tokens = Evaluated(mx::contiguous(Call("style", {View(style, {int(style.size())})})[0]));
        return std::vector(tokens.data<int32_t>(), tokens.data<int32_t>() + StyleTokens);
    });
}

struct MagentaStream final : MusicStream {
    MagentaStream() : MusicStream{{.Rate = MusicRate, .Hop = FrameSize, .Inputs = 0u, .Outputs = 2u, .Ahead = 2u * FrameSize}} { Steering.fill(NotGiven); }

    ~MagentaStream() override { Ended.store(true); }

    void Set(MusicSteering next) override {
        const std::scoped_lock lock{Lock};
        Next = std::move(next);
    }

    bool Continues(uint32_t waiting) override {
        if (waiting > (JobRuns() ? JobAhead : Format.Ahead)) {
            Pause.reset();
            Refills = 0u;
            return false;
        }
        // Frames that take longer to compute than to play never fill up, and then do not stop the job.
        if (++Refills > 4u * JobAhead / FrameSize) Pause.reset();
        else if (!Pause) Pause.emplace();
        return true;
    }

    // The mean of its ten-second pieces' styles, of length one. Frames run between the pieces.
    // Empty for a clip without samples, and none if the model failed.
    static std::optional<std::vector<float>> ClipStyle(std::vector<float> samples, const std::atomic<bool> &ended) {
        samples.resize((samples.size() + StyleClip - 1u) / StyleClip * StyleClip);
        std::vector<float> style;
        for (size_t at = 0u; at < samples.size() && !ended.load(); at += StyleClip) {
            const auto piece = PieceStyle(std::span{samples}.subspan(at, StyleClip));
            if (piece.empty()) return {};
            style.resize(piece.size());
            for (size_t i = 0u; i < style.size(); ++i) style[i] += piece[i];
        }
        const float length = std::sqrt(std::inner_product(style.begin(), style.end(), style.begin(), 0.f));
        for (auto &value : style) value /= length;
        return style;
    }
    // A clip's style outlasts the waiting frames, so the old style plays until it is ready.
    bool Listen(const MusicSteering &next, bool &changed) {
        while (Listening.valid() || next.ClipName != ClipName) {
            if (!Listening.valid()) {
                ListeningTo = next.ClipName;
                Listening = std::async(std::launch::async, [this, read = next.Clip, given = !next.ClipName.empty()] { return ClipStyle(given ? read() : std::vector<float>{}, Ended); });
            }
            if (!State.empty() && Listening.wait_for(std::chrono::seconds{0}) != std::future_status::ready) return true;
            auto style = Listening.get();
            if (!style) return false;
            Clip = std::move(*style);
            ClipName = ListeningTo;
            changed = true;
        }
        return true;
    }
    bool Restyle(const MusicSteering &next) {
        bool changed = next.ClipShare != Now.ClipShare;
        if (!Listen(next, changed)) return false;
        if (next.Prompt != Now.Prompt) {
            changed = true;
            Text.clear();
            if (const auto tokens = PromptTokens(next.Prompt); tokens.size() > 1u) {
                Text = PromptStyle(tokens);
                if (Text.empty()) return false;
            }
        }
        if (!changed) return true;
        auto style = Text.empty() ? Clip : Text;
        if (!Text.empty() && !Clip.empty()) {
            for (size_t i = 0u; i < style.size(); ++i) style[i] = (1.f - next.ClipShare) * Text[i] + next.ClipShare * Clip[i];
        }
        const auto tokens = style.empty() ? std::vector(StyleTokens, NotGiven) : TokensOf(style);
        std::ranges::copy(tokens, Steering.begin());
        return !tokens.empty();
    }

    // A function's first use in the process builds its kernels, which outlasts the waiting frames, so compute a style once before the first frame.
    static bool BuildKernels() {
        static std::atomic<bool> built{false};
        if (!built) {
            const JobPause pause;
            built = !PromptStyle(std::array{PromptStart}).empty() && !PieceStyle(std::vector<float>(StyleClip)).empty() && !TokensOf(std::vector<float>(StyleSize, 1.f)).empty();
        }
        return built;
    }
    bool Run(std::span<const float>, std::span<float> out) override {
        const bool ran = Frame(out);
        if (!ran) Pause.reset();
        return ran;
    }
    bool Frame(std::span<float> out) {
        if (State.empty() && !BuildKernels()) return false;
        MusicSteering next;
        {
            const std::scoped_lock lock{Lock};
            next = Next;
        }
        if (next.Seed != Now.Seed) State.clear();
        if (!Restyle(next)) return false;
        Now = std::move(next);
        Steering[DrumsAt] = Now.Drums ? NotGiven : 0;
        // Notes are not given, so their guidance has no effect.
        const std::array controls{Now.Temperature, float(Now.TopK), Now.PromptGuidance, 1.f, Now.DrumGuidance};
        return RunLive([&] {
            const ExactProducts exact;
            if (State.empty()) State = Call("start", {mx::array({Now.Seed}, {1})});
            std::vector<mx::array> given{mx::array{Steering.data(), {int(Steering.size())}}, mx::array{controls.data(), {int(controls.size())}}};
            given.append_range(State);
            auto frame = Call("frame", given);
            State.assign(frame.begin() + 1, frame.end());
            return Copied(frame[0], out);
        });
    }

    std::mutex Lock;
    MusicSteering Next; // Guarded by Lock

    MusicSteering Now;
    std::vector<float> Text, Clip;
    std::string ClipName, ListeningTo;
    std::array<int32_t, StyleTokens + Pitches + 1u> Steering;
    std::vector<mx::array> State;
    std::optional<JobPause> Pause;
    uint32_t Refills{0u}; // Frames since enough of them waited to play
    std::atomic<bool> Ended{false};
    std::future<std::optional<std::vector<float>>> Listening; // Last, so that it is destroyed first and waits for its thread
};
} // namespace

std::shared_ptr<MusicStream> MakeMusicStream() { return Installed("text2musicstream") && !Loaded().empty() ? std::make_shared<MagentaStream>() : nullptr; }
} // namespace ml
