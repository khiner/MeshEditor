#pragma once

#include <memory>
#include <optional>
#include <span>
#include <string>

namespace usd {
struct PackageMember {
    std::shared_ptr<const char> Mapping;
    std::span<const std::byte> Bytes;
};

// Return the innermost member path or the original path for unpackaged files.
inline std::string_view InnermostPath(std::string_view resolved_path) {
    const auto open = resolved_path.ends_with(']') ? resolved_path.rfind('[') : std::string_view::npos;
    if (open == std::string_view::npos) return resolved_path;
    const auto inner = resolved_path.substr(open + 1u);
    return inner.substr(0, inner.find(']'));
}

namespace detail {
std::optional<PackageMember> OpenPackageMember(const std::string &path);
} // namespace detail

// Avoid initializing OpenUSD for ordinary files.
inline std::optional<PackageMember> MapPackageMember(const std::string &path) {
    return path.ends_with(']') ? detail::OpenPackageMember(path) : std::nullopt;
}
} // namespace usd
