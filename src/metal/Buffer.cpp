#include "metal/Buffer.h"
#include "Parallel.h"
#include "Profile.h"
#include "metal/AutoreleaseScope.h"

#include "metal/MetalCpp.h"
#include "metal/SparseBuffer.h"
#include "project/store/History.h"
#include "project/store/Pages.h"

#include <format>
#include <ranges>

namespace mtl {
namespace {
void CopyBytes(std::byte *destination, const std::byte *source, uint64_t bytes) {
    constexpr uint64_t Chunk = 4u << 20;
    ParallelFor(uint32_t((bytes + Chunk - 1u) / Chunk), [&](uint32_t i) {
        const auto first = uint64_t(i) * Chunk, count = std::min(Chunk, bytes - first);
        if (source) std::memcpy(destination + first, source + first, count);
        else std::memset(destination + first, 0, count);
    });
}
} // namespace

BufferContext::BufferContext(const Context &ctx, BindlessSet &slots) : Ctx(ctx), Slots(slots) {}
BufferContext::~BufferContext() {
    const AutoreleaseScope pool;
    const Context::TeardownScope teardown{Ctx};
    ReclaimRetiredBuffers(true);
    AutoreleaseScope::Release(WorkspaceCache, Retirements, Retired);
}

ResidentBuffer BufferContext::AcquireWorkspace(uint64_t bytes, std::span<const std::byte> prefix) {
    if (bytes > std::bit_floor(uint64_t(Ctx.Device->maxBufferLength()))) throw std::length_error("Metal workspace address space exhausted.");
    const auto capacity = std::bit_ceil(std::max(bytes, uint64_t{16u << 10}));
    if (!capacity || capacity > Ctx.Device->maxBufferLength()) throw std::length_error("Metal workspace address space exhausted.");
    LastWorkspace = std::chrono::steady_clock::now();
    UsedWorkspace workspace;
    // A cached workspace of up to eight times the capacity serves the request, so a small chain does not hold the largest one.
    auto bin = size_t(std::countr_zero(capacity));
    for (const auto last = std::min(bin + 3u, WorkspaceCache.size() - 1u); WorkspaceCache[bin].empty() && bin < last;) ++bin;
    if (auto &cached = WorkspaceCache[bin]; !cached.empty()) {
        workspace = std::move(cached.back());
        cached.pop_back();
        CachedWorkspaceBytes -= workspace.Buffer.Length();
    } else {
        // New Metal buffers start zeroed.
        workspace.Buffer = ResidentBuffer{Ctx, capacity};
    }
    auto *contents = workspace.Buffer.Contents().data();
    CopyBytes(contents, prefix.data(), prefix.size());
    // Clear recycled bytes beyond the prefix after GPU users finish.
    if (workspace.Used > prefix.size()) CopyBytes(contents + prefix.size(), nullptr, workspace.Used - prefix.size());
    return std::move(workspace.Buffer);
}

void BufferContext::RecycleWorkspace(UsedWorkspace workspace) {
    const auto bytes = workspace.Buffer.Length();
    if (bytes > WorkspaceCacheBytes - CachedWorkspaceBytes) return;
    WorkspaceCache[std::countr_zero(bytes)].push_back(std::move(workspace));
    CachedWorkspaceBytes += bytes;
}
void BufferContext::Release(std::span<RetiredBuffer> buffers) {
    for (auto &buffer : buffers) {
        if (buffer.Slot != InvalidSlot) Slots.Release({SlotType::Buffer, buffer.Slot});
        if (buffer.Workspace.Buffer) RecycleWorkspace(std::move(buffer.Workspace));
    }
}

void BufferContext::ReclaimRetiredBuffers(bool wait) {
    const AutoreleaseScope pool;
    bool released = false;
    if (!Retired.empty()) {
        // Commit pending maps after the last render submission and before fencing referenced storage and slots.
        Ctx.CommitResidency();
        FenceRetiredBuffers(Ctx.LatestSerial());
    }
    while (!Retirements.empty()) {
        auto &batch = Retirements.front();
        if (wait) (void)Ctx.Wait(batch.Serial);
        if (!Ctx.Completed(batch.Serial)) break;
        Release(batch.Buffers);
        Retirements.pop_front();
        released = true;
    }
    if (CachedWorkspaceBytes > IdleWorkspaceCacheBytes && std::chrono::steady_clock::now() - LastWorkspace >= WorkspaceIdleTime) {
        for (auto &bin : WorkspaceCache | std::views::reverse) {
            while (!bin.empty() && CachedWorkspaceBytes > IdleWorkspaceCacheBytes) {
                CachedWorkspaceBytes -= bin.back().Buffer.Length();
                bin.pop_back();
            }
        }
        released = true;
    }
    if (released) Ctx.CommitResidency();
    if (wait) Ctx.DrainMappings();
}

void BufferContext::FenceRetiredBuffers(uint64_t serial) {
    if (!Retired.empty()) Retirements.push_back({std::exchange(Retired, {}), serial});
}

void BufferContext::ReleaseRetiredBuffers(size_t first) {
    if (Retired.size() <= first) return;
    const AutoreleaseScope pool;
    // The next residency commit drops recycled workspaces that leave the cache.
    Release(std::span{Retired}.subspan(first));
    Retired.resize(first);
}

uint32_t BufferContext::AllocateSlot() {
    const auto slot = Slots.TryAllocate(SlotType::Buffer);
    if (slot != InvalidSlot) return slot;
    if (!Retirements.empty() || !Retired.empty()) ReclaimRetiredBuffers(true);
    return Slots.Allocate(SlotType::Buffer);
}

std::string BufferContext::DebugHeapUsage() const {
    const AutoreleaseScope pool;
    static constexpr std::array<std::string_view, 6> Suffixes{"B", "KB", "MB", "GB", "TB", "PB"};
    const auto format_bytes = [](uint64_t bytes) {
        auto value = float(bytes);
        size_t pow = 0;
        for (; value >= 1024.f && pow + 1 < Suffixes.size(); ++pow) value /= 1024.f;
        return std::format("{:.2f} {}", value, Suffixes[pow]);
    };
    return std::format(
        "Graphics memory:\n\tAllocated by the app: {}\n\tTotal, including the driver's: {}\n\tRecommended maximum: {}\n",
        format_bytes(Ctx.Device->currentAllocatedSize()), format_bytes(GraphicsFootprintBytes()), format_bytes(Ctx.Device->recommendedMaxWorkingSetSize())
    );
}

Buffer::Buffer(BufferContext &ctx, uint64_t size, BufferLifetime lifetime)
    : Ctx(ctx), Slot(ctx.AllocateSlot()), Lifetime(lifetime) {
    Reserve(size);
}

Buffer::Buffer(BufferContext &ctx, std::span<const std::byte> data, BufferLifetime lifetime)
    : Buffer(ctx, data.size(), lifetime) { Update(data); }

Buffer::Buffer(BufferContext &ctx, uint64_t size, NoSlot) : Ctx(ctx) { Reserve(size); }

Buffer::Buffer(Buffer &&other) noexcept
    : Ctx(other.Ctx), Slot(other.Slot), UsedSize(other.UsedSize),
      Storage(std::move(other.Storage)), Workspace(std::move(other.Workspace)), WorkspaceUsed(other.WorkspaceUsed), PreviousWorkspaces(std::move(other.PreviousWorkspaces)), Lifetime(other.Lifetime), Tracked(std::move(other.Tracked)) {
    BindTracked();
    other.Slot = InvalidSlot;
}

Buffer &Buffer::operator=(Buffer &&other) noexcept {
    if (this != &other) {
        Retire();
        if (Slot != InvalidSlot) Ctx.Slots.Release({SlotType::Buffer, Slot});
        Slot = other.Slot;
        UsedSize = other.UsedSize;
        Storage = std::move(other.Storage);
        Workspace = std::move(other.Workspace);
        WorkspaceUsed = other.WorkspaceUsed;
        PreviousWorkspaces = std::move(other.PreviousWorkspaces);
        Lifetime = other.Lifetime;
        Tracked = std::move(other.Tracked);
        BindTracked();
        other.Slot = InvalidSlot;
    }
    return *this;
}

void Buffer::BindTracked() {
    if (!Tracked) return;
    Tracked->Backing = this;
    Tracked->Len = &UsedSize;
}

Buffer::~Buffer() {
    Retire();
    if (Slot != InvalidSlot) Ctx.Slots.Release({SlotType::Buffer, Slot});
}

void Buffer::RetirePreviousWorkspaces() {
    for (auto &previous : PreviousWorkspaces) Ctx.Retired.push_back({.Workspace = std::move(previous)});
    PreviousWorkspaces.clear();
}

void Buffer::Retire() {
    RetirePreviousWorkspaces();
    if (Workspace) {
        Ctx.Retired.push_back({.Slot = Slot, .Workspace = {std::move(Workspace), std::max(WorkspaceUsed, UsedSize)}});
        Slot = InvalidSlot;
    }
    if (Storage) {
        Ctx.Retired.push_back({std::move(Storage), Slot});
        Slot = InvalidSlot;
    }
}

void Buffer::UpdateSlot() {
    if (Slot == InvalidSlot) return;
    Ctx.Slots.SetBuffer(Slot, **this);
}

MTL::Buffer *Buffer::operator*() const { return Workspace ? *Workspace : Storage ? Storage->Gpu.get() :
                                                                                   nullptr; }

std::span<std::byte> Buffer::Contents() const {
    return Workspace ? Workspace.Contents() : Storage ? Storage->Contents() :
                                                        std::span<std::byte>{};
}

void Buffer::Move(uint64_t from, uint64_t to, uint64_t size) const {
    if (!Storage && !Workspace) return;
    const auto allocated = Contents().size();
    if (size == 0 || from + size > allocated || to + size > allocated) return;
    CaptureWrite(to, size);
    auto *mapped = Contents().data();
    std::memmove(mapped + to, mapped + from, size);
}

std::span<std::byte> Buffer::GetMutableRange(uint64_t offset, uint64_t size) const {
    if (!Storage && !Workspace) return {};
    CaptureWrite(offset, size);
    return Contents().subspan(offset, size);
}

void Buffer::Reserve(uint64_t required_size) {
    if (required_size <= Contents().size()) return;
    if (Lifetime == BufferLifetime::Workspace) {
        const profile::CpuScope scope{"WorkspaceGrow"};
        const AutoreleaseScope pool;
        auto next = Ctx.AcquireWorkspace(required_size, Contents().first(UsedSize));
        // Retain old allocations until completion of any commands with direct bindings from before growth.
        if (Workspace) PreviousWorkspaces.push_back({std::move(Workspace), std::max(WorkspaceUsed, UsedSize)});
        Workspace = std::move(next);
        WorkspaceUsed = UsedSize;
        UpdateSlot();
        return;
    }
    const auto *previous = **this;
    if (!Storage) Storage = std::make_shared<SparseBuffer>(Ctx.Ctx, required_size);
    try {
        Storage->Reserve(required_size);
    } catch (...) {
        // Update the bindless entry even on allocation failure because growth may already have changed the GPU address.
        if (previous != **this) UpdateSlot();
        throw;
    }
    if (previous != **this) UpdateSlot();
    if (Tracked) Tracked->Storage = Contents();
}

void Buffer::Update(std::span<const std::byte> data, uint64_t offset) {
    if (data.empty()) return;
    const auto required_size = offset + data.size();
    CaptureWrite(offset, data.size());
    SetUsedSize(std::max(UsedSize, required_size));
    std::memcpy(Contents().data() + offset, data.data(), data.size());
}

void Buffer::CaptureWrite(uint64_t offset, uint64_t size) const {
    if (!Tracked) return;
    const profile::CpuScope scope{"HistoryCapturePages"};
    Tracked->Write(offset, size);
}

void Buffer::CaptureWritePages(std::span<const uint32_t> pages) const {
    if (pages.empty()) return;
    for (size_t i = 0u; i < pages.size(); ++i) {
        if (uint64_t(pages[i]) >= Contents().size() / HistoryPageBytes || (i && pages[i] <= pages[i - 1u])) {
            throw std::out_of_range("Write pages must be ordered, unique, and resident.");
        }
    }
    if (!Tracked) return;
    const profile::CpuScope scope{"HistoryCapturePages"};
    ForEachIndexRun(pages, [&](size_t first, size_t count) {
        Tracked->Write(uint64_t(pages[first]) * HistoryPageBytes, uint64_t(count) * HistoryPageBytes);
    });
}

void Buffer::CaptureWriteElements(std::span<const uint32_t> elements, uint32_t stride) const {
    if (elements.empty() || !stride || !Tracked) return;
    std::vector<uint32_t> sorted;
    if (!std::ranges::is_sorted(elements)) {
        sorted.assign(elements.begin(), elements.end());
        std::ranges::sort(sorted);
        elements = sorted;
    }
    std::vector<uint32_t> pages;
    pages.reserve(elements.size());
    for (size_t i = 0; i < elements.size(); ++i) {
        const auto element = elements[i];
        if (i && element == elements[i - 1u]) continue;
        const auto first = uint64_t(element) * stride, end = first + stride;
        if (!Storage || end > Storage->ResidentBytes) throw std::out_of_range("Write elements must be resident.");
        for (auto page = first / HistoryPageBytes; page <= (end - 1u) / HistoryPageBytes; ++page) {
            if (pages.empty() || pages.back() != page) pages.push_back(uint32_t(page));
        }
    }
    CaptureWritePages(pages);
}

void Buffer::CaptureWriteRanges(std::span<const Range> ranges, uint32_t stride) const {
    if (ranges.empty() || !stride || !Tracked) return;
    std::vector<uint32_t> pages;
    for (const auto range : ranges) {
        if (!range.Count) continue;
        const auto first = uint64_t(range.Offset) * stride;
        const auto end = (uint64_t(range.Offset) + range.Count) * stride;
        if (!Storage || end > Storage->ResidentBytes) throw std::out_of_range("Write ranges must be resident.");
        for (auto page = first / HistoryPageBytes; page <= (end - 1u) / HistoryPageBytes; ++page) {
            if (pages.empty() || pages.back() != page) pages.push_back(uint32_t(page));
        }
    }
    if (!std::ranges::is_sorted(pages)) std::ranges::sort(pages);
    pages.erase(std::ranges::unique(pages).begin(), pages.end());
    CaptureWritePages(pages);
}

void Buffer::SetUsedSize(uint64_t size) {
    if (!size) {
        for (auto &previous : PreviousWorkspaces) Ctx.Retired.push_back({.Workspace = std::move(previous)});
        PreviousWorkspaces.clear();
    }
    Reserve(size);
    if (Tracked && size != UsedSize) {
        const auto first = std::min(size, UsedSize);
        const auto count = std::max(size, UsedSize) - first;
        CaptureWrite(first, count);
        if (size < UsedSize) std::memset(Contents().data() + size, 0, count);
    }
    UsedSize = size;
    WorkspaceUsed = std::max(WorkspaceUsed, size);
}

void Buffer::Track(store::History &history, std::string name, uint64_t page_bytes) {
    if (Lifetime == BufferLifetime::Workspace) throw std::logic_error("A compute workspace cannot own document history.");
    Tracked = std::make_unique<store::Pages>(uint32_t(page_bytes), 5, this, [](void *backing, uint64_t bytes) {
        auto &buffer = *static_cast<Buffer *>(backing);
        buffer.Reserve(bytes);
        return buffer.Contents(); }, UsedSize);
    Tracked->Storage = Contents();
    Tracked->Grow(UsedSize);
    if (const auto bytes = Contents(); bytes.size() > UsedSize) std::ranges::fill(bytes.subspan(UsedSize), std::byte{});
    Tracked->Trie.CollectChanged = true;
    history.Track(*Tracked, std::move(name), 0);
    Tracked->Trie.MarkDirty(0, Tracked->Trie.SlotsFor(UsedSize));
}

std::vector<Buffer> CloneFootprints(BufferContext &ctx, std::span<const BufferFootprint> footprints) {
    const profile::CpuScope scope{"CloneFootprints"};
    constexpr uint64_t HistoryPagesPerPhysical = PhysicalPageBytes / HistoryPageBytes;
    std::vector<Buffer> clones;
    std::vector<std::vector<uint32_t>> physical(footprints.size());
    uint64_t count = 0u;
    for (size_t f = 0u; f < footprints.size(); ++f) {
        const auto &[source, pages] = footprints[f];
        if (!source->Storage || source->Lifetime != BufferLifetime::Canonical) throw std::logic_error("Only canonical storage has page clones.");
        const auto resident = source->Storage->ResidentBytes / HistoryPageBytes;
        if (pages.empty()) throw std::invalid_argument("A page clone needs a footprint.");
        for (size_t i = 0u; i < pages.size(); ++i) {
            if (pages[i] >= resident || (i && pages[i] <= pages[i - 1u])) throw std::invalid_argument("Clone pages must be increasing, unique, and resident.");
        }
        for (const auto page : pages) {
            if (const auto at = uint32_t(page / HistoryPagesPerPhysical); physical[f].empty() || physical[f].back() != at) physical[f].push_back(at);
        }
        count += physical[f].size();
    }
    if (!count) return clones;
    const auto copies = ctx.Ctx.Pages().Allocate(uint32_t(count), false);
    clones.reserve(footprints.size());
    std::vector<std::pair<std::byte *, const std::byte *>> copied;
    for (size_t f = 0u, first = 0u; f < footprints.size(); ++f) {
        const auto &[source, pages] = footprints[f];
        const auto *bytes = source->Contents().data();
        for (size_t i = 0u, p = 0u; i < pages.size(); ++i) {
            while (physical[f][p] != pages[i] / HistoryPagesPerPhysical) ++p;
            const auto offset = pages[i] % HistoryPagesPerPhysical * HistoryPageBytes;
            copied.emplace_back(copies[first + p]->Contents().data() + offset, bytes + uint64_t(pages[i]) * HistoryPageBytes);
        }
        auto &clone = clones.emplace_back(ctx, 0u);
        clone.Storage = std::make_shared<SparseBuffer>(source->Storage, physical[f], std::span{copies}.subspan(first, physical[f].size()));
        clone.UpdateSlot();
        first += physical[f].size();
    }
    ParallelRanges(copied.size(), uint32_t(copied.size() * HistoryPageBytes / (4u << 20) + 1u), [&](size_t first, size_t last) {
        for (size_t i = first; i < last; ++i) std::memcpy(copied[i].first, copied[i].second, HistoryPageBytes);
    });
    return clones;
}
} // namespace mtl
