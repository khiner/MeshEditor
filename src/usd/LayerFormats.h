#pragma once

#include "usd/Layer.h"

namespace usd {
// Nest leaves by colon-separated key paths.
struct DictionaryTree {
    std::map<std::string, DictionaryTree> Children{};
    const Value *Leaf{};
};
inline DictionaryTree TreeOf(const std::map<std::string, Value> &entries) {
    DictionaryTree root;
    for (const auto &[path, value] : entries) {
        auto *at = &root;
        for (size_t begin = 0;;) {
            const auto end = path.find(':', begin);
            at = &at->Children[path.substr(begin, end - begin)];
            if (end == std::string::npos) break;
            begin = end + 1;
        }
        at->Leaf = &value;
    }
    return root;
}

// Add a string in double quotes with the escapes of a .usda file.
void AppendQuoted(std::string &out, std::string_view);

// Use crate 0.8.0, 0.9.0 for time codes or 0.10.0 for path expressions.
// Return ordered spans over buffer and layer arrays or an empty result on compression failure.
std::optional<std::vector<std::span<const std::byte>>> CrateRuns(const Layer &, std::vector<std::byte> &buffer);
bool WriteUsdc(const Layer &, const std::filesystem::path &);
bool WriteUsda(const Layer &, const std::filesystem::path &);
// Store USDC first in an uncompressed ZIP with all member data aligned to 64 bytes.
bool WriteUsdz(const Layer &, const std::filesystem::path &, std::span<const std::filesystem::path> files);
} // namespace usd
