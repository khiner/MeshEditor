#pragma once

#include <span>
#include <vector>

namespace store {
inline constexpr uint32_t RecordsPerPage = 32;

// Encode a presence mask followed by length-prefixed values in slot order.
// Only the first length bytes of reusable storage are initialized.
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
// Visit values in slot order until record(slot, bytes) returns false.
// Return true only if all calls succeed and the values exactly match the mask.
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
