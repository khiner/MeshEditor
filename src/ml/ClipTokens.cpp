#include "ml/Models.h"

#include "File.h"

#include <CoreFoundation/CoreFoundation.h>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

#include <map>
#include <mutex>
#include <ranges>
#include <unordered_map>

// CLIP's tokenizer, read from the file MeshEditorML's common/standalone/clip.py writes.
namespace ml {
namespace {
constexpr int32_t Open{49406}, Close{49407};

// File format: one token per line in number order
const auto &NumbersOf(std::string_view node) {
    static std::mutex lock;
    static std::map<std::string, std::unordered_map<std::string, int32_t>, std::less<>> read;
    const std::scoped_lock held{lock};
    auto &numbers = read[std::string{node}];
    if (numbers.empty()) {
        const auto text = File::ReadAsString(FileOf(node, ".vocab")).value_or({});
        for (const auto line : std::views::split(text, '\n') | std::views::take_while([](auto line) { return !line.empty(); })) numbers.emplace(std::string_view{line}, int32_t(numbers.size()));
    }
    return numbers;
}

std::string Utf8(uint32_t c) {
    std::string bytes(U8_LENGTH(c), '\0');
    size_t at = 0u;
    U8_APPEND_UNSAFE(bytes.data(), at, c);
    return bytes;
}
// The vocabulary writes a printable byte as its own code point, and the others, in order, as code points from 256.
std::string Shown(uint8_t byte) {
    const bool prints = (byte >= 33u && byte <= 126u) || (byte >= 161u && byte <= 172u) || byte >= 174u;
    return Utf8(prints ? byte : byte <= 32u ? 256u + byte :
                    byte <= 160u            ? 289u + (byte - 127u) :
                                              323u);
}

bool After(char32_t c, uint8_t major) {
    UVersionInfo age;
    u_charAge(UChar32(c), age);
    return age[0] > major;
}
// CLIP's tokenizer reads letters, digits, spaces and case from Unicode 16, and composes by Unicode 9.
constexpr uint8_t ClassifiedVersion{16}, ComposedVersion{9};

enum class Kind { Letter,
                  Digit,
                  Space,
                  Mark };
Kind KindOf(char32_t c) {
    // The system assigns categories to private characters, which have none in Unicode.
    if (After(c, ClassifiedVersion) || (c >= U'\uE000' && c <= U'\uF8FF')) return Kind::Mark;
    if (u_isUWhiteSpace(UChar32(c))) return Kind::Space;
    const auto category = U_GET_GC_MASK(UChar32(c));
    return category & U_GC_L_MASK ? Kind::Letter : category & U_GC_N_MASK ? Kind::Digit :
                                                                            Kind::Mark;
}

struct Release {
    void operator()(const void *object) const { CFRelease(object); }
};
std::u32string Composed(std::u32string_view characters) {
    const std::unique_ptr<const __CFString, Release> read{CFStringCreateWithBytes(nullptr, reinterpret_cast<const UInt8 *>(characters.data()), CFIndex(characters.size() * sizeof(char32_t)), kCFStringEncodingUTF32LE, false)};
    const std::unique_ptr<__CFString, Release> text{CFStringCreateMutableCopy(nullptr, 0, read.get())};
    // Composing alone leaves the marks of a decomposed Tibetan vowel out of order.
    CFStringNormalize(text.get(), kCFStringNormalizationFormD);
    CFStringNormalize(text.get(), kCFStringNormalizationFormC);
    const CFRange whole{0, CFStringGetLength(text.get())};
    std::u32string composed(size_t(whole.length), U'\0');
    CFIndex bytes = 0;
    CFStringGetBytes(text.get(), whole, kCFStringEncodingUTF32LE, 0, false, reinterpret_cast<UInt8 *>(composed.data()), CFIndex(composed.size() * sizeof(char32_t)), &bytes);
    composed.resize(size_t(bytes) / sizeof(char32_t));
    return composed;
}
std::u32string Normalized(std::string_view text) {
    std::u32string read;
    for (size_t at = 0u; at < text.size();) {
        UChar32 c;
        U8_NEXT(text.data(), at, text.size(), c);
        if (c < 0) return {};
        read.push_back(char32_t(c));
    }
    std::u32string characters;
    // A character that the composition does not know stays in place and separates those around it.
    for (const auto run : read | std::views::chunk_by([](char32_t a, char32_t b) { return !After(a, ComposedVersion) && !After(b, ComposedVersion); })) {
        for (const auto c : After(run.front(), ComposedVersion) ? std::u32string{run.front()} : Composed(std::u32string_view{run})) {
            // The one character whose lowercase is two
            if (c == U'\u0130') characters += U"i\u0307";
            else characters.push_back(After(c, ClassifiedVersion) ? c : char32_t(u_tolower(UChar32(c))));
        }
    }
    return characters;
}
} // namespace

std::vector<int32_t> ClipTokens(std::string_view node, std::string_view prompt, size_t length) {
    const auto &numbers = NumbersOf(node);
    if (numbers.empty()) return {};
    const auto text = Normalized(prompt);
    std::vector<int32_t> tokens{Open};
    static constexpr std::array<std::u32string_view, 7> Endings{U"'s", U"'t", U"'re", U"'ve", U"'m", U"'ll", U"'d"};
    for (size_t at = 0u, end = 0u; at < text.size() && tokens.size() < length; at = end) {
        const auto kind = KindOf(text[at]);
        end = at + 1u;
        if (kind == Kind::Space) continue;
        if (const auto ending = std::ranges::find_if(Endings, [&](std::u32string_view e) { return std::u32string_view{text}.substr(at).starts_with(e); }); ending != Endings.end()) {
            end = at + ending->size();
        } else {
            while (kind != Kind::Digit && end < text.size() && KindOf(text[end]) == kind) ++end;
        }
        std::vector<std::string> parts;
        for (size_t i = at; i < end; ++i) {
            for (const char byte : Utf8(text[i])) parts.push_back(Shown(uint8_t(byte)));
        }
        parts.back() += "</w>";
        while (true) {
            // Merge the pair with the lowest token number. A pair that a merge creates has a higher one.
            auto least = numbers.end();
            size_t where = 0u;
            for (size_t i = 0u; i + 1u < parts.size(); ++i) {
                if (const auto number = numbers.find(parts[i] + parts[i + 1u]); number != numbers.end() && (least == numbers.end() || number->second < least->second)) least = number, where = i;
            }
            if (least == numbers.end()) break;
            parts[where] = least->first;
            parts.erase(parts.begin() + ptrdiff_t(where) + 1);
        }
        for (const auto &part : parts) {
            if (const auto number = numbers.find(part); number != numbers.end()) tokens.push_back(number->second);
        }
    }
    tokens.resize(std::min(tokens.size(), length - 1u));
    tokens.push_back(Close);
    return tokens;
}
} // namespace ml
