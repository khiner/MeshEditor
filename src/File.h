#pragma once

#include <cstring>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace File {
struct DirectoryLock {
    int Fd{-1};
    DirectoryLock() = default;
    explicit DirectoryLock(const std::filesystem::path &);
    DirectoryLock(DirectoryLock &&) noexcept;
    DirectoryLock &operator=(DirectoryLock &&) noexcept;
    ~DirectoryLock();
    explicit operator bool() const { return Fd >= 0; }
};

struct TemporaryDirectory {
    std::filesystem::path Path;
    explicit TemporaryDirectory(const std::filesystem::path &parent);
    TemporaryDirectory(const TemporaryDirectory &) = delete;
    TemporaryDirectory &operator=(const TemporaryDirectory &) = delete;
    ~TemporaryDirectory();
};

std::expected<std::vector<std::byte>, std::string> Read(const std::filesystem::path &);
std::expected<std::string, std::string> ReadAsString(const std::filesystem::path &);
// The file's first bytes, at most `size` of them.
std::expected<std::vector<std::byte>, std::string> ReadHead(const std::filesystem::path &, size_t size);
// A read-only view of a file's bytes.
struct Mapping {
    std::shared_ptr<const void> Holder;
    std::span<const std::byte> Bytes;
};
std::expected<Mapping, std::string> Map(const std::filesystem::path &);
// Write beside the destination, then replace it only after writing and closing succeed.
std::expected<void, std::string> WriteAtomic(const std::filesystem::path &, const std::function<bool(std::ostream &)> &write);
std::expected<void, std::string> WriteAtomic(const std::filesystem::path &, std::span<const std::byte>);
// `bytes` must hold `count` values.
template<typename T> std::vector<T> Take(std::span<const std::byte> &bytes, size_t count) {
    std::vector<T> values(count);
    std::memcpy(values.data(), bytes.data(), count * sizeof(T));
    bytes = bytes.subspan(count * sizeof(T));
    return values;
}
} // namespace File
