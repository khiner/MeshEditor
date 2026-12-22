#include "ml/Compiled.h"
#include "ml/Models.h"

#include "File.h"

#include <array>
#include <cctype>
#include <ranges>
#include <unordered_map>

// CLIP's tokenizer, read from the file MeshEditorML's models/sam3/export.py writes.
namespace ml {
namespace {
constexpr size_t PromptLength{32};
constexpr int32_t Open{49406}, Close{49407};

// File format: one token per line in number order
const auto &Loaded() {
    static const auto numbers = [] {
        std::unordered_map<std::string, int32_t> read;
        const auto text = File::ReadAsString(FileOf("image2mask", ".vocab")).value_or({});
        for (const auto line : std::views::split(text, '\n') | std::views::take_while([](auto line) { return !line.empty(); })) read.emplace(std::string_view{line}, int32_t(read.size()));
        return read;
    }();
    return numbers;
}

// The vocabulary writes a printable byte as its own code point, and the others, in order, as code points from 256.
std::string Shown(uint8_t byte) {
    const bool prints = (byte >= 33u && byte <= 126u) || (byte >= 161u && byte <= 172u) || byte >= 174u;
    const uint32_t character = prints ? byte : byte <= 32u ? 256u + byte : byte <= 160u ? 289u + (byte - 127u) : 323u;
    if (character < 128u) return {char(character)};
    return {char(0xC0u | character >> 6u), char(0x80u | (character & 0x3Fu))};
}
// Every non-ASCII byte counts as a letter.
enum class Kind { Letter, Digit, Space, Mark };
Kind KindOf(char c) {
    const auto byte = uint8_t(c);
    return byte >= 0x80u || std::isalpha(byte) ? Kind::Letter : std::isdigit(byte) ? Kind::Digit : std::isspace(byte) ? Kind::Space : Kind::Mark;
}

// Byte-pair encoding per word. Only ASCII letters are lowercased.
std::vector<int32_t> PromptTokens(std::string_view prompt) {
    const auto &numbers = Loaded();
    std::string text{prompt};
    for (auto &c : text) c = uint8_t(c) < 0x80u ? char(std::tolower(c)) : c;
    std::vector<int32_t> tokens{Open};
    static constexpr std::array<std::string_view, 7> Endings{"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
    for (size_t at = 0u, end = 0u; at < text.size() && tokens.size() < PromptLength; at = end) {
        const auto kind = KindOf(text[at]);
        end = at + 1u;
        if (kind == Kind::Space) continue;
        if (const auto ending = std::ranges::find_if(Endings, [&](std::string_view e) { return std::string_view{text}.substr(at).starts_with(e); }); ending != Endings.end()) {
            end = at + ending->size();
        } else {
            while (kind != Kind::Digit && end < text.size() && KindOf(text[end]) == kind) ++end;
        }
        std::vector<std::string> parts;
        for (size_t i = at; i < end; ++i) parts.push_back(Shown(uint8_t(text[i])));
        parts.back() += "</w>";
        while (true) {
            // Merge the pair whose token has the lowest number. Its other positions merge next, since a pair that a merge creates has a higher one.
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
    tokens.resize(std::min(tokens.size(), PromptLength - 1u));
    tokens.push_back(Close);
    return tokens;
}
} // namespace

bool ImageMask(std::string_view prompt, std::span<const std::byte> image, std::span<float> mask) {
    if (Loaded().empty()) return false;
    return Run([&] {
        auto inputs = TokenRows(PromptTokens(prompt), {int(PromptLength)}, Close);
        inputs.insert(inputs.begin(), ByteImage(image, MaskImageSide));
        return Copied(FunctionOf("image2mask.mlx")(inputs)[0], mask);
    }, MediumCacheBytes);
}
} // namespace ml
