#include "usd/Package.h"

#include <cstdint>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace usd {
namespace {
uint32_t Read16(std::span<const std::byte> bytes, size_t offset) { return uint32_t(bytes[offset]) | uint32_t(bytes[offset + 1]) << 8; }
uint32_t Read32(std::span<const std::byte> bytes, size_t offset) { return Read16(bytes, offset) | Read16(bytes, offset + 2) << 16; }

constexpr uint32_t EndSignature{0x06054b50}, CentralSignature{0x02014b50}, LocalSignature{0x04034b50};
constexpr size_t EndSize{22}, CentralSize{46}, LocalSize{30};

// The stored member named `name` of the ZIP archive in `zip`.
std::optional<std::span<const std::byte>> FindMember(std::span<const std::byte> zip, std::string_view name) {
    if (zip.size() < EndSize) return {};
    // The end record is the last one with its signature, followed by a comment no longer than its length field allows.
    const auto lowest = zip.size() > EndSize + 0xffff ? zip.size() - EndSize - 0xffff : 0;
    auto end = zip.size() - EndSize;
    while (Read32(zip, end) != EndSignature) {
        if (end == lowest) return {};
        --end;
    }
    const auto count = Read16(zip, end + 10);
    auto entry = size_t(Read32(zip, end + 16));
    for (uint32_t i = 0; i < count; ++i) {
        if (entry + CentralSize > zip.size() || Read32(zip, entry) != CentralSignature) return {};
        const auto method = Read16(zip, entry + 10), size = Read32(zip, entry + 20);
        const auto name_size = Read16(zip, entry + 28), extra_size = Read16(zip, entry + 30), comment_size = Read16(zip, entry + 32);
        const auto local = size_t(Read32(zip, entry + 42));
        if (entry + CentralSize + name_size > zip.size()) return {};
        const std::string_view entry_name{reinterpret_cast<const char *>(zip.data() + entry + CentralSize), name_size};
        if (entry_name == name) {
            if (method != 0 || size == 0xffffffff || local == 0xffffffff || local + LocalSize > zip.size() || Read32(zip, local) != LocalSignature) return {};
            const auto data = local + LocalSize + Read16(zip, local + 26) + Read16(zip, local + 28);
            if (data + size > zip.size()) return {};
            return zip.subspan(data, size);
        }
        entry += CentralSize + name_size + extra_size + comment_size;
    }
    return {};
}
} // namespace

void PackageMember::Unmap::operator()(void *mapping) const { munmap(mapping, Size); }

std::optional<PackageMember> MapPackageMember(std::string_view resolved_path) {
    const auto open_bracket = resolved_path.find('[');
    if (open_bracket == std::string_view::npos || !resolved_path.ends_with(']')) return {};
    const std::string package{resolved_path.substr(0, open_bracket)};
    const int fd = open(package.c_str(), O_RDONLY);
    if (fd < 0) return {};
    struct stat status;
    const bool sized = fstat(fd, &status) == 0 && status.st_size > 0;
    void *mapping = sized ? mmap(nullptr, size_t(status.st_size), PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    close(fd);
    if (mapping == MAP_FAILED) return {};
    PackageMember member{{mapping, {size_t(status.st_size)}}, {static_cast<const std::byte *>(mapping), size_t(status.st_size)}};
    // Each `[` opens a member path inside the package before it.
    auto inner = resolved_path.substr(open_bracket + 1, resolved_path.size() - open_bracket - 2);
    while (true) {
        const auto nested = inner.find('[');
        const auto bytes = FindMember(member.Bytes, inner.substr(0, nested));
        if (!bytes) return {};
        member.Bytes = *bytes;
        if (nested == std::string_view::npos) return member;
        if (!inner.ends_with(']')) return {};
        inner = inner.substr(nested + 1, inner.size() - nested - 2);
    }
}
} // namespace usd
