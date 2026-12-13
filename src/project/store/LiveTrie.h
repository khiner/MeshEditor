#pragma once

#include "project/store/Blob.h"
#include "project/store/Manifest.h"

#include <span>
#include <unordered_map>
#include <vector>

// Capture slots before mutation and rehash after CPU and GPU writes complete.
// Pinned versions share trie nodes and copies of changed values.
namespace store {

enum class NodeKind : uint8_t {
    Interior,
    Aliased, // Matches live data across the entire subtree
    Owned,
    Absent,
};
struct Node {
    uint32_t Refs;
    NodeKind Kind;
    bool Default{}; // Owned zero-default pages, recorded when the value is captured.
    Blob Value; // Owned only
    Node **Children; // Interior only
    Hash128 Hash; // Content hash of owned values only
};

// Release each pinned version through its LiveTrie.
struct Version {
    Node *Root{};
    Stamp S{};
};

struct SlotChange {
    uint64_t Slot{};
    // Consume Incoming only when applying a change.
    Blob Incoming{};
    bool Erase{};
    bool MaybeEqual{}; // Compare bytes before replacing values with matching hashes.
    bool Default{}; // Incoming hashes as a default page.
    // The owner fills these while applying.
    Blob Old{}; // The displaced live value when WasPresent and not Unchanged.
    bool WasPresent{};
    bool Unchanged{}; // Incoming matches live data or the slot was already absent.
};
struct RestorePlan {
    uint64_t Length{};
    std::vector<SlotChange> Changes;
    Node *Target{}; // The version root, or null for a load.
    Hash128 Hash{};
};

// One owned value or Count consecutive slots sharing live data.
struct MaterializedRun {
    uint64_t Slot{}, Count{};
    const Blob *Owned{};
};

inline bool Unchanged(std::span<const std::byte> current, std::span<const std::byte> incoming) {
    return current.size() == incoming.size() && (current.empty() || std::memcmp(current.data(), incoming.data(), current.size()) == 0);
}

// Process-wide memory for trie nodes and child arrays.
uint64_t SharedNodeBytes();

struct TrieStats {
    uint64_t Nodes{}, AliasedNodes{}, OwnedSlots{}, OwnedBytes{};
};

struct LiveTrie {
    // Capacity is Fanout^levels slots.
    // page_bytes is the size of zero-default byte pages, or zero for records.
    LiveTrie(uint32_t levels, uint32_t page_bytes = 0, uint32_t records_per_slot = 1);
    ~LiveTrie();
    LiveTrie(const LiveTrie &) = delete;
    LiveTrie &operator=(const LiveTrie &) = delete;

    // Supply whole live pages to capture aliases in [first, first + count) and mark them dirty.
    void Write(uint64_t first, uint64_t count, std::span<const std::byte> contents);
    // Return true if a pinned version still aliases the slot.
    bool Uncaptured(uint64_t slot) const;
    // Capture the live value or pass nullopt for an absent slot.
    void Capture(uint64_t slot, std::optional<Blob>);
    // Fetch only leaves that pinned versions still alias, traversing the range once.
    using CaptureFn = std::optional<Blob> (*)(void *, uint64_t);
    void Capture(uint64_t first, uint64_t count, void *owner, CaptureFn);
    void MarkDirty(uint64_t first, uint64_t count);
    bool IsDirty(uint64_t slot) const { return slot < SlotHashes.size() && SlotHashes[slot].Dirty; }

    // Rehash each listed slot before ClearDirty.
    std::span<const uint64_t> Dirty() const { return DirtySlots; }
    // Pass nullopt for an absent slot.
    void Rehash(uint64_t slot, std::optional<std::span<const std::byte>> bytes);
    void ClearDirty() { DirtySlots.clear(); }
    // Rehash dirty pages from live storage.
    void SettleFlat(std::span<const std::byte> contents);
    // With current hashes, restore live aliases below the slot limit for captured values whose hashes match the originals.
    void ReturnCaptured(uint64_t slots);

    // Require current hashes.
    Stamp CurrentStamp(uint64_t length) const;
    Version Pin(uint64_t length);
    void Release(Version &);

    // Require current hashes and apply the planned changes before CommitRestore, with no intervening trie operations.
    RestorePlan PlanRestore(const Version &);
    // Swap displaced values into the version's nodes, rehash changed slots, and return whether the hash matches the recorded stamp.
    bool CommitRestore(RestorePlan &&);
    // Apply validated changes before CommitLoad, erasing slots with zero hashes.
    RestorePlan PlanLoad(uint64_t length, std::span<const std::pair<uint64_t, Hash128>> changes, const std::unordered_map<Hash128, std::vector<std::byte>, Hash128Hasher> &leaves);
    // Capture displaced values for pinned versions and mark loaded slots dirty.
    void CommitLoad(RestorePlan &&);

    // Present runs of a version in slot order, bounded by its length.
    std::vector<MaterializedRun> Materialize(const Version &) const;
    // Return the live manifest root given current hashes.
    Hash128 ManifestRoot(uint64_t length);
    // Requires current slot hashes and child-level hashes.
    ManifestChildren ChildrenAt(uint32_t level, uint64_t index, uint64_t length) const;
    uint64_t SlotsFor(uint64_t length) const { return (length + SlotStride - 1) / SlotStride; }

    // With CollectChanged enabled, clear ChangedSlots after consuming the indices appended by restore and load.
    bool CollectChanged{};
    std::vector<uint64_t> ChangedSlots;
    std::vector<uint64_t> TakeChanged() { return std::exchange(ChangedSlots, {}); }

    const TrieStats &Stats() const { return S; }
    // Compare current hashes with the hashes of live non-default slots, given in slot order.
    bool CheckHashes(std::string &why, std::span<const std::pair<uint64_t, Hash128>> live) const;

    enum class SlotState : uint8_t { Unhashed,
                                     Value,
                                     Default };
    struct SlotHash {
        Hash128 H{};
        SlotState State{};
        bool Dirty{};
        uint32_t Epoch{}; // The CaptureEpoch of the slot's last single-slot capture.
    };

    const uint32_t Levels, PageBytes, SlotStride;
    const Hash128 DefaultPageHash;

    TrieStats S;
    Node *Root;
    // Pinning or restoring a shared root advances the epoch.
    // A single-slot capture retains a unique path to the alias throughout that epoch.
    uint32_t CaptureEpoch{1};
    // Keep a reference per captured slot until unchanged hashes allow live aliasing again.
    std::vector<std::pair<uint64_t, Node *>> Captured;

    std::vector<SlotHash> SlotHashes; // grown to the highest touched slot
    std::vector<uint64_t> DirtySlots;
    struct ManifestNode {
        Hash128 Hash{};
        bool Dirty{};
    };
    struct ManifestLevel {
        std::vector<ManifestNode> Nodes;
        std::vector<uint64_t> Dirty;
    };
    std::vector<ManifestLevel> Manifest;
    uint64_t ManifestSlots{};
    uint64_t Lane0{}, Lane1{}; // Wrapping sums of Term::L0 and Term::L1 over non-default slots.

    bool Busy{}; // Set between a plan and its commit.
    bool ExternalWritesForbidden{}; // Owners assert against writes during track restoration.
};
} // namespace store
