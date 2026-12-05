#include "project/store/Records.h"

#include <cassert>

namespace store {
std::span<const std::byte> Records::Read(uint64_t page) {
    assert(Present(page));
    const auto first = page * RecordsPerPage;
    const auto count = uint32_t(std::min<uint64_t>(RecordsPerPage, Length() - first));
    return EncodeRecordPage(count == RecordsPerPage ? UINT32_MAX : (1u << count) - 1u, PageScratch, [&](uint32_t slot) {
        C->Encode(Values, first + slot, Scratch);
        return std::span{Scratch};
    });
}

bool Records::Decodes(uint64_t page, std::span<const std::byte> bytes) const {
    uint32_t next{};
    return ForEachRecord(bytes, [&](uint32_t slot, std::span<const std::byte> value) { return slot == next++ && C->Decodes(page * RecordsPerPage + slot, value); });
}

void Records::Write(uint64_t first, uint64_t count) {
    if (!count) return;
    assert(!Trie.ExternalWritesForbidden && "record write during track restoration");
    const auto page = first / RecordsPerPage, pages = (first + count - 1) / RecordsPerPage + 1 - page;
    Trie.Capture(page, pages, this, [](void *owner, uint64_t i) -> std::optional<Blob> {
        auto &records = *static_cast<Records *>(owner);
        return records.Present(i) ? std::optional{CopyBlob(records.Read(i))} : std::nullopt;
    });
    Trie.MarkDirty(page, pages);
}

void Records::Settle() {
    for (const auto i : Trie.Dirty()) Trie.Rehash(i, Present(i) ? std::optional{Read(i)} : std::nullopt);
    Trie.ClearDirty();
    Trie.ReturnCaptured(Trie.SlotHashes.size());
}

std::vector<uint32_t> Records::Changed() const {
    auto changed = ChangedRecords;
    std::ranges::sort(changed);
    changed.erase(std::ranges::unique(changed).begin(), changed.end());
    return changed;
}

std::vector<uint32_t> Records::TakeChanged() {
    auto changed = Changed();
    ChangedRecords.clear();
    return changed;
}

void Records::NoteChanged(uint64_t first, std::span<const std::byte> old, std::span<const std::byte> incoming) {
    std::array<std::span<const std::byte>, RecordsPerPage> before{};
    uint32_t held = 0;
    ForEachRecord(old, [&](uint32_t slot, std::span<const std::byte> value) {
        before[slot] = value;
        held |= 1u << slot;
        return true;
    });
    ForEachRecord(incoming, [&](uint32_t slot, std::span<const std::byte> value) {
        if (!(held >> slot & 1u) || !std::ranges::equal(before[slot], value)) ChangedRecords.push_back(uint32_t(first + slot));
        held &= ~(1u << slot);
        return true;
    });
    for (; held; held &= held - 1u) ChangedRecords.push_back(uint32_t(first + std::countr_zero(held)));
}

void Records::Apply(RestorePlan &plan) {
    const auto original = Length();
    for (auto &c : plan.Changes) {
        const auto first = c.Slot * RecordsPerPage;
        const bool present = first < original;
        if ((c.Erase && !present) || (!c.Erase && present && c.MaybeEqual && Unchanged(Read(c.Slot), c.Incoming.View()))) {
            c.Unchanged = true;
            continue;
        }
        if (present) {
            c.Old = CopyBlob(Read(c.Slot));
            c.WasPresent = true;
        }
        if (CollectChanged) NoteChanged(first, present ? c.Old.View() : std::span<const std::byte>{}, c.Erase ? std::span<const std::byte>{} : c.Incoming.View());
        if (c.Erase) {
            for (uint64_t i = first, end = std::min(original, first + RecordsPerPage); i < end; ++i) C->Reset(Values, i);
            continue;
        }
        auto bytes = c.Incoming.View();
        const auto mask = RecordMask(bytes);
        const auto count = uint32_t(std::popcount(mask));
        if (mask != (count == RecordsPerPage ? UINT32_MAX : (1u << count) - 1u)) throw std::invalid_argument("Non-contiguous record page.");
        if (first + count > Length()) C->Resize(Values, first + count);
        for (uint64_t i = first; i < first + count; ++i) C->Decode(Values, i, TakeRecord(bytes));
        if (!bytes.empty()) throw std::invalid_argument("Trailing record page bytes.");
        FreeBlob(c.Incoming);
    }
    C->Resize(Values, plan.Length);
}
} // namespace store
