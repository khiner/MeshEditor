#pragma once

#include <span>
#include <vector>

namespace store {
inline constexpr uint32_t RecordsPerPage = 32;

// A presence mask followed by length-prefixed encoded values in slot order.
// Retain scratch storage; length names the initialized prefix of the current page.
void RecordMask(std::vector<std::byte> &, uint32_t mask);
void AppendRecord(std::vector<std::byte> &, size_t &length, std::span<const std::byte>);
inline std::span<const std::byte> EncodeRecordPage(uint32_t mask, std::vector<std::byte> &out, auto &&value) {
    RecordMask(out, mask);
    size_t length = sizeof(mask);
    for (auto bits = mask; bits; bits &= bits - 1u) AppendRecord(out, length, value(uint32_t(std::countr_zero(bits))));
    return std::span{out}.first(length);
}
uint32_t RecordMask(std::span<const std::byte> &);
std::span<const std::byte> TakeRecord(std::span<const std::byte> &);
// Calls record(slot, bytes) on each value of an encoded page in slot order while it returns true.
// Returns whether every call returned true and the page holds exactly its mask's values.
inline bool ForEachRecord(std::span<const std::byte> page, auto &&record) {
    uint32_t mask;
    if (page.size() < sizeof(mask)) return false;
    std::memcpy(&mask, page.data(), sizeof(mask));
    page = page.subspan(sizeof(mask));
    for (auto bits = mask; bits; bits &= bits - 1u) {
        uint32_t size;
        if (page.size() < sizeof(size)) return false;
        std::memcpy(&size, page.data(), sizeof(size));
        page = page.subspan(sizeof(size));
        if (size > page.size() || !record(uint32_t(std::countr_zero(bits)), page.first(size))) return false;
        page = page.subspan(size);
    }
    return page.empty();
}
} // namespace store
