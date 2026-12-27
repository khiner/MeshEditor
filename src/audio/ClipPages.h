#pragma once

#include "audio/AudioClip.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <span>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

// Each revision owns an unnamed native-rate PCM file. One worker fills fixed slots.
// A reader either pins a complete slot or requests it and returns immediately.
// Offline readers may wait. Neither the worker nor the callback owns the media lifetime.
struct ClipPages {
    static constexpr uint32_t Block = 8192;
    static constexpr size_t Budget = 8u << 20;
    static constexpr int Missing = -1, Requested = -2, Failed = -3;
    struct Slot {
        std::atomic<int> Readers{}; // -1 while the worker replaces this page
        std::atomic<bool> Used{};
        int Page{Missing};
        std::vector<float> Data;
    };

    struct Pin {
        Slot *Held{};
        Pin() = default;
        Pin(const Pin &) = delete;
        Pin &operator=(const Pin &) = delete;
        ~Pin() { Release(); }
        void Release() {
            if (Held) Held->Readers.fetch_sub(1, std::memory_order_release);
            Held = nullptr;
        }
    };

    std::unique_ptr<FILE, decltype(&std::fclose)> File{std::tmpfile(), std::fclose};
    const uint32_t Channels;
    uint64_t Frames{};
    struct Page {
        std::atomic<int> Slot{Missing};
        int Next{Missing};
    };
    std::vector<Page> Index;
    std::vector<Slot> Slots;
    size_t Next{};
    std::atomic<int> Pending{Missing};
    std::jthread Worker;

    explicit ClipPages(uint32_t channels) : Channels(channels) {
        if (File) fcntl(fileno(File.get()), F_NOCACHE, 1);
    }
    ~ClipPages() {
        Worker.request_stop();
        Pending.store(Failed);
        Pending.notify_one();
    }

    bool Append(std::span<const float> frames) {
        if (!File || std::fwrite(frames.data(), sizeof(float), frames.size(), File.get()) != frames.size()) return false;
        Frames += frames.size() / Channels;
        return true;
    }

    bool Start() {
        if (!Frames || std::fflush(File.get())) return false;
        Index = std::vector<Page>((Frames + Block - 1) / Block);
        const auto bytes = sizeof(float) * Block * Channels;
        Slots = std::vector<Slot>(std::min(Index.size(), std::max<size_t>(4, Budget / bytes)));
        for (auto &slot : Slots) slot.Data.resize(Block * Channels);
        Load(0);
        if (Index[0].Slot.load() == Failed) return false;
        Worker = std::jthread([this](std::stop_token stop) {
            while (!stop.stop_requested()) {
                Pending.wait(Missing);
                auto page = Pending.exchange(Missing);
                while (page >= 0 && !stop.stop_requested()) {
                    const auto next = Index[page].Next;
                    Load(page);
                    page = next;
                }
            }
        });
        return true;
    }

    // Only the thread that claims a missing page can link it into the worker's queue.
    void Request(int page) {
        auto &entry = Index[page];
        int expected = Missing;
        if (entry.Slot.load() != Missing || !entry.Slot.compare_exchange_strong(expected, Requested)) return;
        auto head = Pending.load();
        do {
            entry.Next = head;
        } while (!Pending.compare_exchange_weak(head, page));
        if (head == Missing) Pending.notify_one();
    }

    void Load(int page) {
        for (;;) {
            const auto i = Next++ % Slots.size();
            auto &slot = Slots[i];
            if (slot.Used.exchange(false)) continue;
            int available = 0;
            if (!slot.Readers.compare_exchange_strong(available, -1)) continue;
            if (slot.Page >= 0) Index[slot.Page].Slot.store(Missing);
            const auto first = uint64_t(page) * Block;
            const auto size = std::min<uint64_t>(Block, Frames - first) * Channels * sizeof(float);
            const auto offset = off_t(first * Channels * sizeof(float));
            const bool ok = pread(fileno(File.get()), slot.Data.data(), size, offset) == ssize_t(size);
            slot.Page = ok ? page : Missing;
            slot.Readers.store(0, std::memory_order_release);
            Index[page].Slot.store(ok ? int(i) : Failed);
            Index[page].Slot.notify_all();
            return;
        }
    }

    const float *Read(Pin &pin, uint64_t frame, bool wait) {
        const int page = int(frame / Block);
        const auto offset = (frame % Block) * Channels;
        if (pin.Held && pin.Held->Page == page) return pin.Held->Data.data() + offset;
        pin.Release();
        auto &entry = Index[page].Slot;
        do {
            const int i = entry.load();
            if (i == Failed) return nullptr;
            if (i < 0) {
                Request(page);
                if (wait) entry.wait(Requested);
                continue;
            }
            auto &slot = Slots[i];
            int readers = slot.Readers.load();
            // Another reader pinning the same resident page is not a cache miss.
            while (readers >= 0 && !slot.Readers.compare_exchange_weak(readers, readers + 1)) {}
            if (readers < 0) continue;
            pin.Held = &slot;
            if (slot.Page == page) {
                slot.Used.store(true, std::memory_order_relaxed);
                return slot.Data.data() + offset;
            }
            pin.Release();
        } while (wait);
        return nullptr;
    }
};

// Borrow one source for a render block. The cursor remains in native frames between blocks.
struct ClipReader {
    ClipRange Range;
    const float *Samples{};
    uint32_t Channels{1};
    double Step{};
    bool Loop{}, Mono{}, Wait{};
    ClipPages *Pages{};
    uint64_t Available{UINT64_MAX};
    ClipPages::Pin Pin;

    static ClipReader Of(const ClipView &, uint32_t rate, bool loop, bool mono, bool wait = false);
    bool Read(double &position, float &left, float &right);
};
