#pragma once

#include <memory>
#include <optional>
#include <span>
#include <string_view>

namespace usd {
// The bytes of a file stored in a usdz package, mapped from the package file.
struct PackageMember {
    // Unmaps the package file's mapping of `Size` bytes.
    struct Unmap {
        size_t Size;
        void operator()(void *) const;
    };
    std::unique_ptr<void, Unmap> Mapping;
    std::span<const std::byte> Bytes;
};

// The member path of the innermost package in a resolved package path, or the path itself when it holds no member.
inline std::string_view InnermostPath(std::string_view resolved_path) {
    const auto open = resolved_path.ends_with(']') ? resolved_path.rfind('[') : std::string_view::npos;
    if (open == std::string_view::npos) return resolved_path;
    const auto inner = resolved_path.substr(open + 1u);
    return inner.substr(0, inner.find(']'));
}

// Maps the member a resolved package path `<package>.usdz[inner/path]` identifies, through any nested packages.
// Absent when the package or member is missing, compressed, or in a ZIP64 archive.
std::optional<PackageMember> MapPackageMember(std::string_view resolved_path);
} // namespace usd
