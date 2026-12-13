#pragma once

#include "metal/MetalSchema.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

#include <Foundation/NSSharedPtr.hpp>

namespace NS {
class String;
} // namespace NS
namespace MTL {
class Allocation;
class Device;
class ResidencySet;
class Buffer;
class Texture;
class Heap;
class Event;
class SharedEvent;
class Drawable;
} // namespace MTL

namespace MTL4 {
class CommandQueue;
class CommandAllocator;
class CommandBuffer;
class ArgumentTable;
} // namespace MTL4

namespace mtl {
struct PhysicalPagePool;
struct PhysicalPage;
struct SparseBuffer;
struct Context;
struct Command;
NS::SharedPtr<NS::String> Str(std::string_view);

// Exclude memoryless resources from residency as Metal requires.
template<typename T> struct Resident {
    Resident();
    Resident(const Context &, NS::SharedPtr<T>);
    Resident(const Resident &) = delete;
    Resident &operator=(const Resident &) = delete;
    Resident(Resident &&) noexcept;
    Resident &operator=(Resident &&) noexcept;
    ~Resident();

    T *get() const { return Handle.get(); }
    T *operator->() const { return Handle.get(); }
    explicit operator bool() const { return bool(Handle); }

    NS::SharedPtr<T> Handle;
    const Context *Ctx{};
};

struct ResidentBuffer : Resident<MTL::Buffer> {
    ResidentBuffer() = default;
    ResidentBuffer(const Context &, uint64_t bytes);

    MTL::Buffer *operator*() const { return get(); }
    uint64_t Address() const;
    uint64_t Length() const;
    std::span<std::byte> Contents() const;
};

struct Completion {
    double GpuStartTime{}, GpuEndTime{};
    std::string Error; // Empty when the command ran without a GPU error
};

// Include driver allocations in process graphics memory.
uint64_t GraphicsFootprintBytes();

// Run commands on one queue and sparse mappings on a second queue without a residency set.
// Sparse updates can proceed without wiring additional memory.
// Signal serials in commit order to guarantee completion of earlier commits.
// Wait for all committed commands before updating mappings or residency.
// Publish mapping updates synchronously.
// Unmap retired addresses on the next update and release them on the following update after any declared uses.
// Return pages only after unmapping to prevent simultaneous mappings at two addresses.
struct Context {
    Context();
    ~Context();
    Context(const Context &) = delete;
    Context &operator=(const Context &) = delete;
    Context(Context &&) = delete;
    Context &operator=(Context &&) = delete;

    Command Begin() const;
    // Commit residency before the command and return its completion serial.
    uint64_t Commit(Command &&) const;
    Completion Run(Command &&) const;
    uint64_t LatestSerial() const { return CommitSerial; }
    bool Completed(uint64_t serial) const;
    // Returns once the queue completes the serial, with Metal's feedback for the commit it identifies.
    Completion Wait(uint64_t serial) const;
    void WaitIdle() const;
    // Return command errors since the last call and collapse consecutive duplicates.
    std::vector<std::string> TakeFailures() const;
    // A command or mapping wait throws once its queue has completed nothing for `WaitTimeoutMs`.
    // During teardown, report stalls and continue waiting to protect resources still in use.
    struct TeardownScope {
        explicit TeardownScope(const Context &);
        ~TeardownScope();
        TeardownScope(const TeardownScope &) = delete;
        TeardownScope &operator=(const TeardownScope &) = delete;

        const Context &Ctx;
        bool Outer;
    };

    void AddResident(MTL::Allocation *) const;
    void RemoveResident(MTL::Allocation *) const;
    // Commit residency changes and apply all unmaps together with pending maps.
    void CommitResidency() const;
    void DrainMappings() const;
    // At frame boundaries, apply unmaps above keep_bytes and before trimming excess empty slabs.
    void TrimPageCache(uint64_t keep_bytes = 32u << 20) const;
    NS::SharedPtr<MTL::Buffer> ReserveSparseAddresses(uint64_t bytes) const;
    // Unmap (first page, page count) ranges on the next update and reclaim pages afterward.
    // On the following update release addresses except reusable clone addresses spanning clone_of's resident pages.
    void RetireSparseAddresses(NS::SharedPtr<MTL::Buffer>, std::vector<std::pair<uint64_t, uint64_t>> mapped, std::vector<std::shared_ptr<PhysicalPage>> pages, std::weak_ptr<SparseBuffer> clone_of = {}) const;
    PhysicalPagePool &Pages() const;
    // Map physical pages on the next CommitResidency after outstanding commands complete.
    void MapBufferPages(MTL::Buffer *, MTL::Heap *, uint64_t first, uint64_t count, uint64_t heap_first) const;

    NS::SharedPtr<MTL::Device> Device;
    NS::SharedPtr<MTL4::CommandQueue> Queue;
    NS::SharedPtr<MTL::ResidencySet> Residency;
    uint64_t WaitTimeoutMs{30000u};

private:
    friend struct Command;
    struct MappingCommand;
    // Reuse command resources only after completion.
    struct CommandSlot {
        NS::SharedPtr<MTL4::CommandAllocator> Allocator;
        NS::SharedPtr<MTL4::CommandBuffer> Buffer;
        NS::SharedPtr<MTL4::ArgumentTable> Arguments, FragmentArguments;
        std::vector<ResidentBuffer> Uploads;
        uint32_t Chunk{};
        uint64_t Used{};
        uint64_t Serial{};
        std::vector<std::pair<NS::SharedPtr<MTL::Event>, uint64_t>> Waits, Signals;
        NS::SharedPtr<MTL::Drawable> Presented;
        std::vector<std::shared_ptr<const void>> Kept;
    };
    void UpdateMappings(const std::vector<MappingCommand> &) const;
    void UpdatePendingMappings() const;
    void Await(MTL::SharedEvent &, uint64_t value, const char *failure) const;
    mutable bool TearingDown{false};
    mutable std::shared_ptr<PhysicalPagePool> PagePool;
    mutable bool ResidencyDirty{false};
    mutable std::unordered_map<MTL::Allocation *, NS::SharedPtr<MTL::Allocation>> PendingResidentRemovals;
    NS::SharedPtr<MTL4::CommandQueue> MappingQueue;
    NS::SharedPtr<MTL::SharedEvent> MappingEvent, CompletionEvent;
    struct Mapping {
        NS::SharedPtr<MTL::Buffer> Destination;
        NS::SharedPtr<MTL::Heap> Heap;
        uint64_t First{}, Count{}, HeapFirst{};
    };
    struct Retired {
        NS::SharedPtr<MTL::Buffer> Addresses;
        std::vector<std::pair<uint64_t, uint64_t>> Mapped;
        std::vector<std::shared_ptr<PhysicalPage>> Pages;
        std::weak_ptr<SparseBuffer> CloneOf;
    };
    mutable std::vector<Mapping> PendingMappings;
    mutable std::vector<Retired> PendingRetired;
    // Retain unmapped addresses through completion of commands encoded before unmapping.
    mutable std::vector<NS::SharedPtr<MTL::Buffer>> UnmappedAddresses;
    mutable uint64_t MappingSerial{}, CommitSerial{};
    mutable std::vector<std::unique_ptr<CommandSlot>> Slots;
    mutable std::vector<uint32_t> FreeSlots, InFlightSlots;
    // Metal completion threads update the serial's ring entry and append errors to failures.
    // Handlers share ring ownership for reports after context destruction.
    static constexpr uint32_t FeedbackRing{256u};
    struct Feedback {
        uint64_t Serial{};
        Completion Result;
    };
    struct FeedbackRingState {
        std::mutex Mutex;
        std::condition_variable Ready;
        std::array<Feedback, FeedbackRing> Entries;
        std::vector<std::string> Failures;
        std::atomic<bool> Failed{false};
    };
    std::shared_ptr<FeedbackRingState> Feedbacks{std::make_shared<FeedbackRingState>()};
};
} // namespace mtl
