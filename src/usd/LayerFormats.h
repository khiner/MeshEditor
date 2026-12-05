#pragma once

#include "usd/Layer.h"

// The file formats of a layer.
namespace usd {
// A dictionary's leaves nested by the keys of their `:` separated paths.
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

// The layer in crate 0.8.0, or the later version a value type needs: 0.9.0 for time codes and 0.10.0 for path expressions.
// The bytes run in order over `buffer` and the layer's own arrays, and there are none where a compression fails.
std::optional<std::vector<std::span<const std::byte>>> CrateRuns(const Layer &, std::vector<std::byte> &buffer);
bool WriteUsdc(const Layer &, const std::filesystem::path &);
bool WriteUsda(const Layer &, const std::filesystem::path &);
// An uncompressed zip whose first member is the layer as a .usdc, followed by the files, each member's data 64-byte aligned.
bool WriteUsdz(const Layer &, const std::filesystem::path &, std::span<const std::filesystem::path> files);
} // namespace usd
