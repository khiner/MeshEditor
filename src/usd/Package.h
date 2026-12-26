#pragma once

#include "File.h"

#include <optional>
#include <string>

namespace usd {
// Return the innermost member path or the original path for unpackaged files.
inline std::string_view InnermostPath(std::string_view resolved_path) {
    const auto open = resolved_path.ends_with(']') ? resolved_path.rfind('[') : std::string_view::npos;
    if (open == std::string_view::npos) return resolved_path;
    const auto inner = resolved_path.substr(open + 1u);
    return inner.substr(0, inner.find(']'));
}

// The file that holds a path, which is the package of a member.
inline std::string PackageOf(const std::string &path) { return path.ends_with(']') ? path.substr(0, path.find('[')) : path; }

namespace detail {
std::optional<File::Mapping> OpenPackageMember(const std::string &path);
} // namespace detail

// Avoid initializing OpenUSD for ordinary files.
inline std::optional<File::Mapping> MapPackageMember(const std::string &path) {
    return path.ends_with(']') ? detail::OpenPackageMember(path) : std::nullopt;
}
inline std::expected<File::Mapping, std::string> MapAsset(const std::string &path) {
    if (auto member = MapPackageMember(path)) return std::move(*member);
    return File::Map(path);
}
} // namespace usd
