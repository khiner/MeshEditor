#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>

// The main thread publishes a value for the audio thread, and frees the old value only when ReaderSeq advances.
template<typename T> struct SeqPublished {
    SeqPublished() : Live{std::make_unique<T>()}, Published{Live.get()} {}

    std::unique_ptr<T> Live; // Main-thread owner of the published value
    std::atomic<T *> Published; // The audio thread loads this once per callback
    std::atomic<uint64_t> ReaderSeq{0}; // Audio-thread generation, odd while a callback reads

    void Install(std::unique_ptr<T> next) {
        const auto old = std::move(Live);
        Live = std::move(next);
        Published.store(Live.get(), std::memory_order_seq_cst);
        // Wait out a callback still reading `old`.
        if (const auto seq = ReaderSeq.load(std::memory_order_seq_cst); seq & 1u) {
            while (ReaderSeq.load(std::memory_order_seq_cst) == seq) std::this_thread::yield();
        }
    }

    struct Reader {
        explicit Reader(SeqPublished &p) : Seq{p.ReaderSeq} {
            Seq.fetch_add(1u, std::memory_order_seq_cst);
            Value = p.Published.load(std::memory_order_seq_cst);
        }
        ~Reader() { Seq.fetch_add(1u, std::memory_order_release); }

        std::atomic<uint64_t> &Seq;
        T *Value;
    };
};
