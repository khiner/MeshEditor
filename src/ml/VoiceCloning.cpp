#include "ml/Compiled.h"
#include "ml/LastRead.h"
#include "ml/Models.h"
#include "ml/Text.h"

#include <future>
#include <mutex>
#include <numeric>
#include <ranges>

namespace ml {
namespace {
// From MeshEditorML's models/reverb-tts/native.py: the traced sizes in frames of 40 ms and in steps of a prompt, which are its tokens and the voice's frames, and the main passes, the codebooks they decide, and the code of an undecided frame
constexpr size_t VoiceFrames{256}, Prompts[]{256, 512, 768}, Frames[]{128, 256, 384, 768}, FrameSamples{960};
constexpr int Codebooks{8}, Passes{8}, CoarseCodebooks{2}, Undecided{1024};
// The constants below are the authors' (tts.py, text.py and audio.py). Levels are over 10 ms.
constexpr size_t LevelSamples{SpeechRate / 100u};
// A text over LongestFrames is spoken in pieces of up to PieceFrames.
constexpr size_t LongestFrames{750}, PieceFrames{375};

std::mutex Lock;

struct TextLibrary {
    char *(*Process)(const char *language, const char *text);
};
// The text as the model reads it: numbers, symbols and abbreviations as words, no brackets, and single spaces. Empty on failure.
std::string Prepared(std::string_view text, const std::string &language) {
    static const auto library = LoadLibrary<TextLibrary>(ModelsFolder() / "speech-clone.verbalis" / "libverbalis.dylib", {"verbalis_process"});
    const auto composed = StringOf(text);
    if (!library || !composed) return {};
    CFStringNormalize(composed.get(), kCFStringNormalizationFormC);
    const std::unique_ptr<char, decltype(&std::free)> words{library->Process(language.c_str(), Utf8(composed.get()).c_str()), std::free};
    std::string prepared;
    bool spaced = false;
    for (const auto c : Characters(words ? words.get() : "")) {
        if (std::u32string_view{U"()[]{}"}.contains(c)) continue;
        if (u_isUWhiteSpace(UChar32(c))) spaced = !prepared.empty();
        else prepared += (std::exchange(spaced, false) ? " " : "") + Utf8(c);
    }
    return prepared;
}
// The language of the recording's words, or `other` if the model does not speak it
std::string LanguageOf(std::string_view words, std::string_view other) {
    const auto text = StringOf(words);
    const CFOwned<CFStringRef> language{text ? CFStringTokenizerCopyBestStringLanguage(text.get(), {0, CFStringGetLength(text.get())}) : nullptr};
    const auto code = language ? Utf8(language.get()).substr(0u, 2u) : std::string{};
    return std::string{std::ranges::contains(SpeechLanguages, code) ? std::string_view{code} : other};
}

// How long the text takes to speak, relative to a letter
double Weight(std::string_view text) {
    double weight{};
    for (const auto c : Characters(text)) {
        const auto category = U_GET_GC_MASK(UChar32(c));
        weight += category & U_GC_Z_MASK           ? .2 :
            category & U_GC_M_MASK                 ? 0. :
            category & (U_GC_P_MASK | U_GC_S_MASK) ? .5 :
            category & U_GC_N_MASK                 ? 3.5 :
                                                     1.;
    }
    return weight;
}

// The mean square of each whole window
std::vector<double> Levels(std::span<const float> samples) { return Energies(samples.first(samples.size() / LevelSamples * LevelSamples), LevelSamples); }
// The windows at or over a mean square
std::vector<size_t> Loud(std::span<const float> samples, double level) {
    const auto levels = Levels(samples);
    return std::views::iota(size_t{0}, levels.size()) | std::views::filter([&](size_t i) { return levels[i] >= level; }) | std::ranges::to<std::vector>();
}
// The frames in which the recording speaks. A pause counts for up to half a second, silence before the speech for a tenth, and after it for a fifth.
double SpokenFrames(std::span<const float> voice) {
    const auto loud = Loud(voice, 1e-3 * Energy(voice) / double(voice.size()));
    if (loud.empty()) return double(voice.size()) / double(FrameSamples);
    size_t windows = loud.size() + std::min(loud.front(), size_t{10}) + std::min(voice.size() / LevelSamples - 1u - loud.back(), size_t{20});
    for (const auto [before, after] : loud | std::views::pairwise) windows += std::min(after - before - 1u, size_t{50});
    return std::max(std::nearbyint(double(windows * LevelSamples) / double(FrameSamples)), 1.);
}
// Without the silence at each end, except a tenth of a second, and without a burst of the codec alone there
std::span<const float> Trimmed(std::span<const float> samples) {
    constexpr size_t Gap{20}, Burst{12}, Kept{10};
    const auto loud = Loud(samples, 1e-5);
    if (loud.empty()) return samples;
    auto runs = loud | std::views::chunk_by([](size_t before, size_t after) { return after - before <= Gap; }) | std::ranges::to<std::vector>();
    if (runs.size() > 1u && runs.front().size() <= Burst) runs.erase(runs.begin());
    if (runs.size() > 1u && runs.back().size() <= Burst) runs.pop_back();
    const size_t first = runs.front().front(), from = first - std::min(first, Kept), to = std::min(runs.back().back() + 1u + Kept, samples.size() / LevelSamples);
    return samples.subspan(from * LevelSamples, (to - from) * LevelSamples);
}

// Append parts of the text that the model `takes`, without the space at their ends: all of it, or else pieces that are `brief`, cut at the ends of sentences, then of clauses, then of words, and then at any character.
bool Cut(std::string_view text, uint32_t level, const auto &takes, const auto &brief, std::vector<std::string_view> &pieces) {
    static constexpr std::string_view Ends[]{".!?", ",;:"};
    text = text.substr(0u, text.find_last_not_of(' ') + 1u);
    if (takes(text)) {
        pieces.push_back(text);
        return true;
    }
    if (level > std::size(Ends) + 1u) return false;
    const auto cuts = [&](size_t at) {
        if (level > std::size(Ends)) return !Continues(text[at]);
        return text[at - 1u] == ' ' && (level == std::size(Ends) || (at > 1u && Ends[level].contains(text[at - 2u])));
    };
    size_t start = 0u, end = 0u;
    for (size_t at = 1u; at <= text.size(); ++at) {
        if (at < text.size() && !cuts(at)) continue;
        if (end > start && !brief(text.substr(start, at - start))) {
            if (!Cut(text.substr(start, end - start), level + 1u, takes, brief, pieces)) return false;
            start = end;
        }
        end = at;
    }
    return Cut(text.substr(start), level + 1u, takes, brief, pieces);
}
} // namespace

std::span<const float> VoicePart(std::span<const float> samples) {
    constexpr size_t Most{VoiceFrames * FrameSamples / LevelSamples}, Edge{10};
    if (samples.size() <= Most * LevelSamples) return samples;
    const auto levels = Levels(samples);
    const size_t count = levels.size();
    std::vector<double> sums(count + 1u);
    std::inclusive_scan(levels.begin(), levels.end(), sums.begin() + 1);
    std::vector<double> edges;
    for (size_t at = 0u; at <= count; ++at) {
        const size_t from = at - std::min(at, Edge), to = std::min(at + Edge, count);
        edges.push_back((sums[to] - sums[from]) / double(to - from));
    }
    // Prefer much speech between two quiet edges.
    double best{-INFINITY};
    size_t start{}, size{Most};
    for (size_t from = 0u; from + Most / 2u <= count; ++from) {
        for (size_t to = from + Most / 2u; to <= std::min(from + Most, count); ++to) {
            const double score = sums[to] - sums[from] - double(to - from) * (edges[from] + edges[to]);
            if (score > best) best = score, start = from, size = to - from;
        }
    }
    return samples.subspan(start * LevelSamples, size * LevelSamples);
}

bool CloneSpeech(std::string_view text, std::string_view language, std::span<const float> voice, const std::function<std::string()> &words, uint32_t seed, const std::function<void(std::span<const float>)> &spoken) {
    const std::scoped_lock lock{Lock};
    const auto failed = [](const char *why) { return Failed("The voice cloning model could not speak the text", why); };
    const double level = voice.empty() ? 0. : std::sqrt(Energy(voice) / double(voice.size()));
    if (level == 0. || voice.size() > VoiceFrames * FrameSamples) return failed("the voice's clip is silent or too long");
    // The voice's level is the speech's. The model's code raises one below -40 dB to -20 dB.
    const auto loudest = std::abs(*std::ranges::max_element(voice, {}, [](float x) { return std::abs(x); }));
    const float gain = level < .01 ? std::min(.1f / float(level), .99f / loudest) : 1.f;
    const size_t heard = (voice.size() + FrameSamples - 1u) / FrameSamples;
    // While the caller finds the words
    auto encoded = std::async(std::launch::async, [&] {
        return LastRead(voice, [&] { return Run([&] { return Values<int32_t>(FunctionOf("speech-clone.encode.mlx")({mx::array(gain) * Padded(voice, VoiceFrames * FrameSamples), mx::array(int(heard))})[0]); }, SmallCacheBytes); });
    });

    const auto clip_words = words();
    const std::string code{language};
    const auto said = Prepared(clip_words, LanguageOf(clip_words, language)), read = Prepared(text, code);
    if (!HasWords(said)) return failed("the voice's clip has no words");
    if (!HasWords(read)) return failed("the text has no words or cannot be read");

    const double pace = SpokenFrames(voice) / Weight(said);
    const auto frames_of = [&](std::string_view piece) {
        const double frames = pace * Weight(piece);
        return size_t(std::max(frames < 50. ? 50. * std::cbrt(frames / 50.) : frames, 1.));
    };
    const auto tokens_of = [&](std::string_view piece) { return Tokens("speech-clone", said + ' ' + std::string{piece}, "{language}", code); };
    std::vector<std::string_view> pieces;
    const auto takes = [&](std::string_view piece) { return frames_of(piece) <= LongestFrames && tokens_of(piece).size() + heard <= std::ranges::max(Prompts); };
    if (!Cut(read, 0u, takes, [&](std::string_view piece) { return frames_of(piece) <= PieceFrames; }, pieces)) return failed("the voice has too many words");

    const auto codes = encoded.get();
    if (codes.size() != size_t(Codebooks) * VoiceFrames) return failed("the voice's clip did not encode");
    for (uint32_t i = 0u; i < pieces.size(); ++i) {
        // The codec can leave a burst of noise at the very end.
        constexpr size_t EndCut{SpeechRate / 5u};
        const auto piece = pieces[i];
        const size_t frames = frames_of(piece);
        const auto tokens = tokens_of(piece);
        // A row of tokens and one for each codebook, in which the voice's codes follow the tokens
        const size_t length = *std::ranges::lower_bound(Prompts, tokens.size() + heard);
        std::vector<int32_t> prompt((1u + Codebooks) * length);
        std::ranges::copy(tokens, prompt.begin());
        for (size_t book = 0u; book < Codebooks; ++book) std::copy_n(codes.begin() + book * VoiceFrames, heard, prompt.begin() + (book + 1u) * length + tokens.size());
        const auto samples = Run([&] {
            const int size = int(*std::ranges::lower_bound(Frames, frames));
            const auto noise = mx::random::uniform({Passes, CoarseCodebooks, size}, mx::float32, mx::random::key(seed + i));
            // The functions of `networks` in native.py, called as its `speak` does
            const auto &function = FunctionOf("speech-clone.speak.mlx");
            const auto words = mx::array(int(tokens.size())), of_voice = mx::array(int(heard)), count = mx::array(int(frames));
            const auto held = function({View<int32_t>(prompt, {1 + Codebooks, int(length)}), words, of_voice})[0];
            auto spoken_codes = mx::full({Codebooks, size}, Undecided, mx::int32);
            for (int pass = 0; pass < Passes; ++pass) spoken_codes = function({held, words, of_voice, spoken_codes, count, noise, mx::array(pass)})[0];
            spoken_codes = function({held, words, of_voice, spoken_codes, count})[0];
            auto made = Values(function({spoken_codes, count})[0]);
            made.resize(std::max(frames * FrameSamples, EndCut) - EndCut);
            return made;
        },
                                 SmallCacheBytes);
        if (samples.empty()) return failed("a run of the model failed");
        spoken(Trimmed(samples));
    }
    return true;
}
} // namespace ml
