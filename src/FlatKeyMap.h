#pragma once

#include "Parallel.h"

#include <atomic>
#include <bit>
#include <numeric>

// Reset fixes the key width.
// Mark consumed entries Taken to exclude them from later probes.
struct FlatKeyMap {
    static constexpr uint32_t Taken{std::numeric_limits<uint32_t>::max()}, Free{Taken};

    void Reset(uint32_t key_words, uint32_t expected_keys) {
        KeyWords = key_words;
        Keys.clear();
        Values.clear();
        Keys.reserve(size_t(expected_keys) * key_words);
        Values.reserve(expected_keys);
        Table.assign(std::bit_ceil(std::max<size_t>(size_t(expected_keys) * 2u, 64u)), Free);
        Mask = Table.size() - 1u;
    }

    // Replace the contents with distinct keys valued by their index, which `table` holds as Entered places them.
    void Assign(std::vector<uint32_t> keys, std::vector<uint32_t> table) {
        Keys = std::move(keys);
        Values.resize(Keys.size() / KeyWords);
        std::iota(Values.begin(), Values.end(), 0u);
        Table = std::move(table);
        Mask = Table.size() - 1u;
    }

    // Place `count` elements in a new table concurrently. Elements with equal keys share the entry, which holds the least of them.
    // `key_of(element)` returns an array of at least KeyWords words, and `placed(element, entry)` receives the entry's index.
    std::vector<uint32_t> Entered(size_t entries, uint32_t count, auto &&key_of, auto &&placed) const {
        constexpr uint32_t BlockElements{16u * 1024u};
        std::vector<uint32_t> table(entries, Free);
        ParallelRanges(count, (count + BlockElements - 1u) / BlockElements, [&](size_t first, size_t last) {
            for (auto element = uint32_t(first); element < last; ++element) {
                const auto key = key_of(element);
                for (size_t at = Hash(key.data());; ++at) {
                    at &= entries - 1u;
                    const std::atomic_ref entry{table[at]};
                    uint32_t held = entry.load(std::memory_order_relaxed);
                    if (held != Free || !entry.compare_exchange_strong(held, element, std::memory_order_relaxed)) {
                        if (key_of(held) != key) continue;
                        while (held > element && !entry.compare_exchange_weak(held, element, std::memory_order_relaxed)) {}
                    }
                    placed(element, uint32_t(at));
                    break;
                }
            }
        });
        return table;
    }

    uint32_t *Find(const uint32_t *key) {
        for (auto i = Hash(key) & Mask; Table[i] != Free; i = (i + 1u) & Mask) {
            if (const uint32_t slot = Table[i]; Values[slot] != Taken && Equal(slot, key)) return &Values[slot];
        }
        return nullptr;
    }

    void Insert(const uint32_t *key, uint32_t value) {
        if ((Values.size() + 1u) * 2u > Table.size()) Grow();
        Keys.insert(Keys.end(), key, key + KeyWords);
        Values.push_back(value);
        Place(uint32_t(Values.size() - 1u));
    }

    size_t Hash(const uint32_t *key) const {
        uint64_t h = 0xcbf29ce484222325ull;
        for (uint32_t w = 0; w < KeyWords; ++w) h = (h ^ key[w]) * 0x100000001b3ull;
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        return size_t(h);
    }

private:
    void Place(uint32_t slot) {
        auto i = Hash(&Keys[size_t(slot) * KeyWords]) & Mask;
        while (Table[i] != Free) i = (i + 1u) & Mask;
        Table[i] = slot;
    }
    void Grow() {
        Table.assign(Table.size() * 2u, Free);
        Mask = Table.size() - 1u;
        for (uint32_t slot = 0; slot < Values.size(); ++slot) Place(slot);
    }
    bool Equal(uint32_t slot, const uint32_t *key) const {
        return std::ranges::equal(std::span{key, KeyWords}, std::span{Keys}.subspan(size_t(slot) * KeyWords, KeyWords));
    }

    std::vector<uint32_t> Table, Keys, Values;
    size_t Mask{};
    uint32_t KeyWords{};
};
