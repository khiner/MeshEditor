#pragma once

#include <chrono>

#include "metal/Bindless.h"

namespace store {
struct History;
struct Pages;
} // namespace store

// Use element bytes for containers and spans and object bytes for other values.
template<typename T>
constexpr std::span<const std::byte> BytesOf(const std::vector<T> &v) { return std::as_bytes(std::span{v}); }
template<typename T, uint32_t N>
constexpr std::span<const std::byte> BytesOf(const std::array<T, N> &v) { return std::as_bytes(std::span{v}); }
template<typename T, size_t N>
constexpr std::span<const std::byte> BytesOf(std::span<T, N> v) { return std::as_bytes(v); }
constexpr std::span<const std::byte> BytesOf(const auto &v) { return {reinterpret_cast<const std::byte *>(&v), sizeof(v)}; }

namespace mtl {
struct SparseBuffer;
// Canonical storage has stable CPU views and versioned physical pages.
// Workspace growth preserves used bytes and zeroes the rest without history or cloning.
// Reserve before encoding consumers because growth invalidates CPU spans and direct GPU bindings.
enum class BufferLifetime { Canonical,
                            Workspace };
// History page size for GPU writes and their footprints
inline constexpr uint64_t HistoryPageBytes = 16u << 10;
// History page size for small CPU-only writes
inline constexpr uint64_t HostValuePageBytes = 512u;
// Commit GPU consumers before retiring owners to retain slots, mappings and pages through completion.
struct BufferContext {
    BufferContext(const Context &, BindlessSet &);
    ~BufferContext();
    BufferContext(const BufferContext &) = delete;
    BufferContext(BufferContext &&) = delete;

    // Fence new retirements at the latest commit and release completed batches.
    // Reclaim on chain submit, frame completion and scene reset to avoid allocation stalls.
    void ReclaimRetiredBuffers(bool wait = false);
    // Fence retirements since the last reclaim at commit serial.
    void FenceRetiredBuffers(uint64_t serial);
    // Release retired buffers from first onward only after all readers complete.
    void ReleaseRetiredBuffers(size_t first = 0u);
    // Reclaim retired slots only when the table is full.
    uint32_t AllocateSlot();
    // Return at least bytes of workspace with prefix followed by zeros.
    ResidentBuffer AcquireWorkspace(uint64_t bytes, std::span<const std::byte> prefix);

    std::string DebugHeapUsage() const;

    const Context &Ctx;
    BindlessSet &Slots;
    // Record written bytes for clearing on reuse.
    struct UsedWorkspace {
        ResidentBuffer Buffer;
        uint64_t Used{};
    };
    struct RetiredBuffer {
        std::shared_ptr<SparseBuffer> Storage;
        uint32_t Slot{InvalidSlot};
        UsedWorkspace Workspace;
    };
    std::vector<RetiredBuffer> Retired;
    struct RetirementBatch {
        std::vector<RetiredBuffer> Buffers;
        uint64_t Serial;
    };
    std::deque<RetirementBatch> Retirements;

private:
    // Workspace cache limits while in use and after WorkspaceIdleTime without an acquire
    // Operations on large meshes acquire hundreds of megabytes per round, and a new workspace pays for each page's first write.
    static constexpr uint64_t WorkspaceCacheBytes{uint64_t{1u} << 30u}, IdleWorkspaceCacheBytes{uint64_t{128u} << 20u};
    static constexpr std::chrono::seconds WorkspaceIdleTime{2};
    void RecycleWorkspace(UsedWorkspace);
    void Release(std::span<RetiredBuffer>);
    std::array<std::vector<UsedWorkspace>, 64> WorkspaceCache;
    uint64_t CachedWorkspaceBytes{};
    std::chrono::steady_clock::time_point LastWorkspace{};
};

struct Buffer;
// Increasing unique resident history pages of one canonical buffer.
struct BufferFootprint {
    const Buffer *Source;
    std::span<const uint32_t> Pages;
};
// Return a read-only CPU copy of each footprint at its original page offsets.
// Unmapped pages read as zero and clones have no CPU view.
// Read only copied footprint bytes.
// Submit readers before destroying a clone to retain its slot and pages through completion.
std::vector<Buffer> CloneFootprints(BufferContext &, std::span<const BufferFootprint>);

struct NoSlot {};

struct Buffer {
    Buffer(BufferContext &, uint64_t size, BufferLifetime = BufferLifetime::Canonical);
    Buffer(BufferContext &, std::span<const std::byte>, BufferLifetime = BufferLifetime::Canonical);
    // Bind buffers without slots directly by index.
    Buffer(BufferContext &, uint64_t size, NoSlot);

    Buffer(const Buffer &) = delete;
    Buffer(Buffer &&) noexcept;
    Buffer &operator=(const Buffer &) = delete;
    Buffer &operator=(Buffer &&) noexcept;
    ~Buffer();

    void Update(std::span<const std::byte>, uint64_t offset = 0);
    void Reserve(uint64_t);
    void SetUsedSize(uint64_t);
    void CaptureWrite(uint64_t offset, uint64_t size) const;
    // History pages are increasing and unique, and element indices may be unordered or repeated.
    void CaptureWritePages(std::span<const uint32_t> pages) const;
    void CaptureWriteElements(std::span<const uint32_t> elements, uint32_t stride) const;
    void CaptureWriteRanges(std::span<const Range> ranges, uint32_t stride) const;
    void Track(store::History &, std::string name, uint64_t page_bytes);
    // Retire replaced workspaces after the last direct binding.
    void RetirePreviousWorkspaces();
    store::Pages *History() const { return Tracked.get(); }

    MTL::Buffer *operator*() const;
    std::span<std::byte> Contents() const;
    void Move(uint64_t from, uint64_t to, uint64_t size) const;
    std::span<std::byte> GetMutableRange(uint64_t offset, uint64_t size) const;
    template<typename T> std::span<T> SetCount(uint32_t count) {
        const auto size = uint64_t(count) * sizeof(T);
        SetUsedSize(size);
        if (count == 0) return {};
        return {reinterpret_cast<T *>(GetMutableRange(0, size).data()), count};
    }
    template<typename T> uint32_t Count() const { return uint32_t(UsedSize / sizeof(T)); }
    template<typename T> uint32_t Append(const T &value) {
        const auto index = Count<T>();
        Update(BytesOf(value), uint64_t(index) * sizeof(T));
        return index;
    }
    template<typename T> std::span<const T> GetSpan(Range range) const {
        if (range.Count == 0) return {};
        return {reinterpret_cast<const T *>(Contents().data()) + range.Offset, range.Count};
    }
    template<typename T> std::span<const T> GetSpan() const { return GetSpan<T>({0, Count<T>()}); }
    template<typename T> std::span<T> GetMutableSpan(Range range) const {
        if (range.Count == 0) return {};
        return {reinterpret_cast<T *>(GetMutableRange(uint64_t(range.Offset) * sizeof(T), uint64_t(range.Count) * sizeof(T)).data()), range.Count};
    }
    template<typename T> std::span<T> GetMutableSpan() const { return GetMutableSpan<T>({0, Count<T>()}); }

    BufferContext &Ctx;
    uint32_t Slot{InvalidSlot};
    uint64_t UsedSize{0};

private:
    friend std::vector<Buffer> CloneFootprints(BufferContext &, std::span<const BufferFootprint>);
    std::shared_ptr<SparseBuffer> Storage;
    ResidentBuffer Workspace;
    // The largest used size the workspace has had: the bytes to clear when it is recycled.
    uint64_t WorkspaceUsed{0};
    std::vector<BufferContext::UsedWorkspace> PreviousWorkspaces;
    BufferLifetime Lifetime{BufferLifetime::Canonical};
    std::unique_ptr<store::Pages> Tracked;
    void BindTracked();
    void Retire();
    void UpdateSlot();
};

} // namespace mtl
