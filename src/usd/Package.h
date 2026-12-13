#pragma once

#include <memory>
#include <optional>
#include <span>
#include <string_view>

namespace usd {
struct PackageMember {
    struct Unmap {
        size_t Size;
        void operator()(void *) const;
    };
    std::unique_ptr<void, Unmap> Mapping;
    std::span<const std::byte> Bytes;
};

// Return the innermost member path or the original path for unpackaged files.
inline std::string_view InnermostPath(std::string_view resolved_path) {
    const auto open = resolved_path.ends_with(']') ? resolved_path.rfind('[') : std::string_view::npos;
    if (open == std::string_view::npos) return resolved_path;
    const auto inner = resolved_path.substr(open + 1u);
    return inner.substr(0, inner.find(']'));
}

// Map nested package paths like `<package>.usdz[inner/path]` unless missing, compressed or ZIP64.
std::optional<PackageMember> MapPackageMember(std::string_view resolved_path);
} // namespace usd
