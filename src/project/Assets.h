#pragma once

#include "project/ProjectSchema.h"
#include "project/store/Hash.h"
#include "state/Entity.h"

#include <expected>
#include <filesystem>
#include <optional>
#include <span>

namespace project {
// External files use repository-relative or absolute paths, and generated project files use `asset:/` paths.
struct Assets {
    static constexpr const char *DirectoryName{"assets"}; // Within the project directory.
    std::filesystem::path Directory;
    // A reference is a nonempty relative path.
    static bool IsReference(const std::filesystem::path &);
    std::filesystem::path Resolve(const std::filesystem::path &) const;
    // Reference an absolute path under the asset directory or the repository root, and return any other path unchanged.
    std::filesystem::path Reference(const std::filesystem::path &) const;
    // `hash` is that of the bytes, if it is known.
    std::expected<std::filesystem::path, std::string> Store(std::string_view name, std::span<const std::byte>, const std::optional<store::Hash128> &hash = {});
    // Store a file with the hash of its bytes, without reading it. Fails on another volume or a file system without clones.
    std::expected<std::filesystem::path, std::string> Clone(const std::filesystem::path &, const store::Hash128 &);
};

// Resolve references and return other paths unchanged.
std::filesystem::path ResolveAsset(const state::Registry &, const std::filesystem::path &);
std::filesystem::path AssetReference(const state::Registry &, const std::filesystem::path &);
} // namespace project
