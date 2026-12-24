#include "ml/Compiled.h"
#include "ml/Models.h"

#include "File.h"

#include <espeak-ng/speak_lib.h>

#include <cctype>
#include <format>
#include <map>
#include <mutex>
#include <ranges>

namespace ml {
namespace {
// A voice's file has one style of StyleSize floats per token count.
constexpr size_t Styles{510}, StyleSize{256};
// A shorter sentence is spoken with the next.
constexpr size_t SentenceTokens{48};

using Vocabulary = std::map<std::string, int32_t, std::less<>>;
std::mutex Lock;
// Empty on failure
const Vocabulary &Loaded() {
    static const auto vocabulary = [] {
        Vocabulary read;
        if (espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, 0, nullptr, espeakINITIALIZE_DONT_EXIT) < 0) return read;
        // File format: one line per phoneme, as its token, a tab and the phoneme.
        for (const auto entry : std::views::split(File::ReadAsString(FileOf("text2speech", ".vocab")).value_or({}), '\n')) {
            const std::string_view line{entry};
            if (const auto tab = line.find('\t'); tab != std::string_view::npos) read.emplace(line.substr(tab + 1u), std::atoi(line.data()));
        }
        return read;
    }();
    return vocabulary;
}

// UTF-8 continuation byte
bool Continues(char byte) { return (uint8_t(byte) & 0xC0u) == 0x80u; }

using Rewrite = std::pair<std::string_view, std::string_view>;
void Replace(std::string &text, std::span<const Rewrite> pairs) {
    for (const auto &[from, to] : pairs) {
        for (size_t at = 0u; (at = text.find(from, at)) != std::string::npos; at += to.size()) text.replace(at, from.size(), to);
    }
}

// Kokoro writes a diphthong or an affricate as one letter, and has its own letters for some of espeak's.
std::string WordPhonemes(const std::string &words, bool british) {
    static constexpr Rewrite Rewrites[]{
        {"ʔˌn̩", "ʔn"},
        {"ʔn̩", "ʔn"},
        {"a^ɪ", "I"},
        {"a^ʊ", "W"},
        {"d^ʒ", "ʤ"},
        {"e^ɪ", "A"},
        {"t^ʃ", "ʧ"},
        {"ɔ^ɪ", "Y"},
        {"ə^l", "ᵊl"},
        {"ʲo", "jo"},
        {"ʲə", "jə"},
        {"ʲ", ""},
        {"ɚ", "əɹ"},
        {"e", "A"},
        {"r", "ɹ"},
        {"x", "k"},
        {"ç", "k"},
        {"ɐ", "ə"},
        {"ɬ", "l"},
        {"̃", ""},
    };
    static constexpr Rewrite British[]{{"e^ə", "ɛː"}, {"iə", "ɪə"}, {"ə^ʊ", "Q"}};
    static constexpr Rewrite American[]{{"o^ʊ", "O"}, {"ɜːɹ", "ɜɹ"}, {"ɜː", "ɜɹ"}, {"ɪə", "iə"}, {"ː", ""}};
    static constexpr Rewrite Last[]{{"o", "ɔ"}, {"ɾ", "T"}, {"ʔ", "t"}, {"^", ""}};
    std::string phonemes;
    // IPA, with the caret as the tie
    constexpr int mode = (int('^') << 8) | 0x80 | espeakPHONEMES_IPA;
    for (const void *rest = words.c_str(); rest;) {
        const char *clause = espeak_TextToPhonemes(&rest, espeakCHARS_UTF8, mode);
        if (!clause || !*clause) continue;
        if (!phonemes.empty()) phonemes += ' ';
        phonemes += clause;
    }
    Replace(phonemes, Rewrites);
    // Replace a syllabic mark with a small schwa before its consonant.
    for (size_t at; (at = phonemes.find("̩")) != std::string::npos; phonemes.insert(at, "ᵊ")) {
        phonemes.erase(at, 2u);
        while (at > 0u && Continues(phonemes[--at])) {}
    }
    Replace(phonemes, british ? std::span<const Rewrite>{British} : American);
    Replace(phonemes, Last);
    return phonemes;
}

std::string Phonemes(std::string_view text, bool british) {
    // espeak drops this punctuation, which the model reads as tokens.
    static constexpr std::string_view Punctuation[]{";", ":", ",", ".", "!", "?", "—", "…", "\"", "(", ")", "“", "”"};
    // espeak drops the end of a word of many phonemes. Split a longer word at every WordBytes, and between its digits, which espeak reads one by one in a number this long.
    constexpr size_t WordBytes{28};
    const auto in_word = [](char byte) { return uint8_t(byte) >= 0x80u || std::isalnum(uint8_t(byte)); };
    // The British voice's file is named for the language alone.
    if (espeak_SetVoiceByName(british ? "en" : "en-us") != EE_OK) return {};
    std::string phonemes;
    while (!text.empty()) {
        size_t end = text.size();
        std::string_view mark;
        for (const auto candidate : Punctuation) {
            if (const auto found = text.find(candidate); found < end) end = found, mark = candidate;
        }
        std::string words;
        for (const auto word : text.substr(0u, end) | std::views::chunk_by([&](char a, char b) { return in_word(a) == in_word(b); })) {
            for (size_t i = 0u; i < word.size(); ++i) {
                if (word.size() > WordBytes && !Continues(word[i]) && (i % WordBytes == 0u || std::isdigit(uint8_t(word[i])))) words += ' ';
                words += word[i];
            }
        }
        if (words.find_first_not_of(" \n\t") != std::string::npos) {
            if (!phonemes.empty() && phonemes.back() != ' ') phonemes += ' ';
            phonemes += WordPhonemes(words, british);
        }
        phonemes += mark;
        text.remove_prefix(end + mark.size());
    }
    return phonemes;
}

std::vector<std::vector<int32_t>> TokenRuns(const Vocabulary &vocabulary, std::string_view phonemes) {
    std::vector<std::vector<int32_t>> runs(1u);
    bool ended = false;
    for (const auto bytes : phonemes | std::views::chunk_by([](char, char next) { return Continues(next); })) {
        const std::string_view letter{bytes};
        const auto token = vocabulary.find(letter);
        if (token == vocabulary.end()) continue;
        if (letter == " " && ended && runs.back().size() >= SentenceTokens) runs.emplace_back();
        else runs.back().push_back(token->second);
        ended = letter == "." || letter == "!" || letter == "?";
    }
    if (runs.back().empty()) runs.pop_back();
    return runs;
}

// `tokens` has the padding token at each end. Empty for more than 256 tokens or more than 512 frames, which is 12.8 seconds.
std::vector<float> SpeechSamples(std::span<const int32_t> tokens, std::span<const float> style) {
    // From MeshEditorML's models/kokoro-82m/native.py
    constexpr int TokenSizes[]{64, 128, 256}, FrameSizes[]{128, 256, 512}, FrameSamples{600}, Harmonics{9};
    const auto size = std::ranges::lower_bound(TokenSizes, int(tokens.size()));
    if (size == std::end(TokenSizes)) return {};
    return Run([&] -> std::vector<float> {
        const auto voice = View(style, {1, int(StyleSize)});
        const auto read = Evaluated(FunctionOf("text2speech.text.mlx")({TokenRows(tokens, {1, *size}, int32_t{0})[0], mx::array(int(tokens.size())), voice}));
        const auto lengths = Values(read[0]);
        std::vector<int32_t> token_of;
        for (size_t token = 0u; token < tokens.size(); ++token) token_of.insert(token_of.end(), size_t(std::max(1l, std::lround(lengths[token]))), int32_t(token));
        const int count = int(token_of.size());
        const auto frames = std::ranges::lower_bound(FrameSizes, count);
        if (frames == std::end(FrameSizes)) return {};
        token_of.resize(size_t(*frames), 0);
        const auto along = View<int32_t>(token_of, {*frames});
        // Fixed keys, so the same tokens and voice produce the same samples.
        const auto [start_key, noise_key] = mx::random::split(mx::random::key(0u));
        const auto start = mx::concatenate({mx::zeros({1, 1}), mx::random::uniform({1, Harmonics - 1}, mx::float32, start_key)}, 1);
        const auto noise = mx::random::normal({1, *frames * FrameSamples, Harmonics}, mx::float32, noise_key);
        auto samples = Values(FunctionOf("text2speech.speech.mlx")({mx::expand_dims(mx::take(read.at(1), along, 0), 0), mx::expand_dims(mx::take(read.at(2), along, 0), 0), mx::array(count), voice, start, noise})[0]);
        samples.resize(std::min(samples.size(), size_t(count) * FrameSamples));
        return samples;
    },
               size_t{64} << 20u);
}
} // namespace

bool Speak(std::string_view text, std::string_view voice, const std::function<void(std::span<const float>)> &spoken) {
    const std::scoped_lock lock{Lock};
    const auto &vocabulary = Loaded();
    const auto pauses = TokenRuns(vocabulary, ",;:—"), spaces = TokenRuns(vocabulary, " ");
    const auto styles = File::Read(FileOf("text2speech", std::format(".{}.voice", voice)));
    if (pauses.empty() || spaces.empty() || !styles || styles->size() < Styles * StyleSize * sizeof(float)) return false;
    // Prefer the space nearest the middle that follows a pause mark, within the middle half, then the space nearest the middle.
    const auto parting = [&](std::span<const int32_t> run) {
        const size_t size = run.size();
        return std::ranges::min(std::views::iota(size_t{1}, size), {}, [&](size_t at) {
            const size_t away = at > size / 2u ? at - size / 2u : size / 2u - at;
            if (run[at] != spaces[0][0]) return 2u * size + away;
            return away < size / 4u && std::ranges::contains(pauses[0], run[at - 1u]) ? away : size + away;
        });
    };
    // Speak a run as two parts if it has more tokens or frames than the model takes at once.
    const auto speak = [&](this const auto &self, std::span<const int32_t> run) -> bool {
        std::vector<int32_t> ids{0};
        ids.append_range(run);
        ids.push_back(0);
        const std::span style{reinterpret_cast<const float *>(styles->data()) + std::min(run.size(), Styles - 1u) * StyleSize, StyleSize};
        if (const auto samples = SpeechSamples(ids, style); !samples.empty()) {
            spoken(samples);
            return true;
        }
        if (run.size() < 2u) return false;
        const auto at = parting(run);
        return self(run.first(at)) && self(run.subspan(at));
    };
    const auto runs = TokenRuns(vocabulary, Phonemes(text, voice.starts_with('b')));
    return !runs.empty() && std::ranges::all_of(runs, speak);
}
} // namespace ml
