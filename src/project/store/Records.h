#pragma once

#include "StoredInput.h"
#include "project/store/LiveTrie.h"
#include "project/store/RecordPage.h"

#include <zpp_bits.h>

namespace store {
// Call Write before changing externally owned records and Settle after all writes.
struct Records {
    struct Codec {
        uint64_t (*Count)(const void *);
        void (*Resize)(void *, uint64_t);
        // Replace out on every call because records share scratch storage.
        void (*Encode)(const void *, uint64_t index, std::vector<std::byte> &out);
        void (*Decode)(void *, uint64_t index, std::span<const std::byte>);
        // Whether the bytes decode as the record at the index.
        bool (*Decodes)(uint64_t index, std::span<const std::byte>);
        void (*Reset)(void *, uint64_t index);
    };
    template<typename T> static constexpr Codec VectorCodec{
        [](const void *v) { return uint64_t(static_cast<const std::vector<T> *>(v)->size()); },
        [](void *v, uint64_t n) { static_cast<std::vector<T> *>(v)->resize(n); },
        [](const void *v, uint64_t i, std::vector<std::byte> &out) {
            zpp::bits::out archive{out};
            archive((*static_cast<const std::vector<T> *>(v))[i]).or_throw();
            out.resize(archive.position());
        },
        [](void *v, uint64_t i, std::span<const std::byte> bytes) { zpp::bits::in{bytes}((*static_cast<std::vector<T> *>(v))[i]).or_throw(); },
        [](uint64_t, std::span<const std::byte> bytes) {
            T value{};
            auto in = StoredInput(bytes);
            return zpp::bits::success(in(value)) && in.position() == bytes.size();
        },
        [](void *v, uint64_t i) { (*static_cast<std::vector<T> *>(v))[i] = {}; },
    };

    template<typename T>
    explicit Records(std::vector<T> &values, uint32_t levels = 4) : Records(&values, VectorCodec<T>, levels) {}
    Records(void *values, const Codec &codec, uint32_t levels) : Values(values), C(&codec), Trie(levels, 0, RecordsPerPage) { Trie.MarkDirty(0, Trie.SlotsFor(Length())); }
    Records(const Records &) = delete;
    Records &operator=(const Records &) = delete;

    uint64_t Length() const { return C->Count(Values); }
    bool Present(uint64_t page) const { return page * RecordsPerPage < Length(); }
    // The encoded span remains valid until the next Read.
    std::span<const std::byte> Read(uint64_t page);
    std::span<const std::byte> Encode(const Blob &value) const { return value.View(); }
    // Require contiguous records starting at the page's first slot.
    bool Decodes(uint64_t page, std::span<const std::byte>) const;

    void Write(uint64_t first, uint64_t count);

    void Settle();

    bool Restore(const Version &v) {
        Settle();
        auto plan = Trie.PlanRestore(v);
        Apply(plan);
        return Trie.CommitRestore(std::move(plan));
    }
    void Load(uint64_t length, std::span<const std::pair<uint64_t, Hash128>> changes, const std::unordered_map<Hash128, std::vector<std::byte>, Hash128Hasher> &leaves) {
        Settle();
        auto plan = Trie.PlanLoad(length, changes, leaves);
        Apply(plan);
        Trie.CommitLoad(std::move(plan));
    }

    void *Values;
    const Codec *C;
    std::vector<std::byte> Scratch, PageScratch;
    LiveTrie Trie;

    bool CollectChanged{};
    // Sorted record indices with changed bytes or presence after restore or load.
    std::vector<uint32_t> Changed() const;
    std::vector<uint32_t> TakeChanged();

private:
    std::vector<uint32_t> ChangedRecords;
    // Compare encoded pages for changes in record data or presence starting at first.
    void NoteChanged(uint64_t first, std::span<const std::byte> old, std::span<const std::byte> incoming);
    void Apply(RestorePlan &plan);
};
} // namespace store
