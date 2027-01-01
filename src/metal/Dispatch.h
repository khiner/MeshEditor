#pragma once

#include "metal/AutoreleaseScope.h"
#include "metal/BufferArena.h"
#include "metal/Command.h"

#include <ranges>

namespace mtl {
struct ComputePipeline;
template<typename P> struct Driver;
using ComputeDriver = Driver<ComputePipeline>;

struct JobTable {
    JobTablePushConstants Constants;
    uint32_t Groups;
};

// Ordered passes can read buffer writes from earlier passes.
// Submit commits the shared command and waits once.
// Scratch word zero reports ownership or topology violations.
struct ComputeChain {
    // Reserve scratch_words up front to avoid growth while recording.
    explicit ComputeChain(BufferContext &, uint64_t scratch_words = 1u);
    // Destroying a chain with unsubmitted passes aborts, except during exception unwinding, which drops them.
    ~ComputeChain();
    ComputeChain(const ComputeChain &) = delete;
    ComputeChain &operator=(const ComputeChain &) = delete;

    // Groups and Threads bind the pipeline, bindless table and push constants.
    void Groups(const ComputePipeline &pipeline, const auto &pc, uint32_t groups, uint32_t width = 256u, uint32_t depth = 1u) {
        Record({.Pipeline = &pipeline, .Constants = BytesOf(pc), .Count = groups, .Depth = depth, .Width = width});
    }
    void Threads(const ComputePipeline &pipeline, const auto &pc, uint32_t threads, uint32_t width = 256u) {
        Record({.Pipeline = &pipeline, .Constants = BytesOf(pc), .Count = threads, .Width = width, .Threads = true});
    }
    // Driver dispatches also bind the program table.
    void Threads(const ComputeDriver &driver, const auto &pc, uint32_t threads, uint32_t width = 256u) {
        Record({.Driver = &driver, .Constants = BytesOf(pc), .Count = threads, .Width = width, .Threads = true});
    }
    // Bind jobs directly from scratch and dispatch tiles of width threads across depth layers.
    void Jobs(const ComputePipeline &pipeline, const JobTable &table, uint32_t width, uint32_t depth = 1u) {
        Record({.Pipeline = &pipeline, .Constants = BytesOf(table.Constants), .Jobs = table.Constants.Jobs.Offset, .Count = table.Groups, .Depth = depth, .Width = width});
    }
    void Jobs(const ComputeDriver &driver, const JobTable &table, uint32_t width) {
        Record({.Driver = &driver, .Constants = BytesOf(table.Constants), .Jobs = table.Constants.Jobs.Offset, .Count = table.Groups, .Width = width});
    }
    void IndirectJobs(const ComputePipeline &pipeline, const JobTable &table, uint32_t arguments, uint32_t width) {
        Record({.Pipeline = &pipeline, .Constants = BytesOf(table.Constants), .Jobs = table.Constants.Jobs.Offset, .Width = width, .Arguments = &Scratch.Buffer, .ArgumentsOffset = uint64_t(arguments) * sizeof(uint32_t)});
    }
    // Read three threadgroup counts at byte offset in arguments.
    // Retain directly bound argument storage through commit.
    void Indirect(const ComputePipeline &pipeline, const auto &pc, const Buffer &arguments, uint64_t offset, uint32_t width = 256u) {
        Record({.Pipeline = &pipeline, .Constants = BytesOf(pc), .Width = width, .Arguments = &arguments, .ArgumentsOffset = offset});
    }
    // Use the encoder with the bindless table already bound.
    // End each pass with ComputeBarrier or use the shared barrier inside Concurrent.
    // Use the encoder only inside the callback and leave submission and encoder lifetime to the chain.
    // Capture lane locals by value for deferred recording.
    template<typename Fn> void Encode(Fn &&fn) {
        if (OpenLane) {
            LaneSteps[*OpenLane].push_back({.Record = [this, fn = std::decay_t<Fn>{fn}] mutable { Encode(fn); }});
            return;
        }
        RecordLanes();
        const AutoreleaseScope pool;
        std::forward<Fn>(fn)(Encoder());
        DeferredBarrier = DeferredBarrier || Deferring;
    }
    // Record pending lanes before any outside pass or submit.
    // Record matching steps across lanes without intervening barriers after all lanes complete the preceding step.
    // Use disjoint resources across pending lanes and defer submission and result reads until outside the lane.
    // Resume the enclosing lane after recording a nested lane.
    void Lane(auto &&record) {
        const auto outer = std::exchange(OpenLane, uint32_t(LaneSteps.size()));
        LaneSteps.emplace_back();
        record();
        OpenLane = outer;
    }
    // Append to the pending lane for `key` or start one.
    void Lane(uint32_t key, auto &&record) {
        const auto [lane, added] = KeyedLanes.try_emplace(key, uint32_t(LaneSteps.size()));
        if (added) LaneSteps.emplace_back();
        const auto outer = std::exchange(OpenLane, lane->second);
        record();
        OpenLane = outer;
    }
    // Append future passes for an unused `key` to the pending lane for `with`.
    void JoinLane(uint32_t key, uint32_t with) {
        const auto lane = KeyedLanes.find(with)->second;
        KeyedLanes.emplace(key, lane);
    }
    // Combine values of one kind across lanes at the same step in gather order or record immediately outside a lane.
    // Limit scratch for this contribution to `words` words.
    template<typename T> void Gather(const void *kind, std::vector<T> values, uint64_t words, std::type_identity_t<std::function<void(std::vector<T>)>> record) {
        if (!OpenLane) return record(std::move(values));
        LaneSteps[*OpenLane].push_back({.Kind = kind, .Values = std::make_shared<std::vector<T>>(std::move(values)), .Gathered = [record = std::move(record)](std::span<const std::shared_ptr<void>> lanes) {
                                            std::vector<T> gathered;
                                            for (const auto &values : lanes) {
                                                for (auto &value : *std::static_pointer_cast<std::vector<T>>(values)) gathered.push_back(std::move(value));
                                            }
                                            record(std::move(gathered));
                                        }});
        Gathered += words;
    }
    uint64_t GatheredWords() const { return Gathered; }
    // Share a single trailing barrier across passes with independent writes.
    // Other passes in the group must neither read nor write these outputs.
    template<typename Fn> void Concurrent(Fn &&fn) {
        if (!OpenLane) RecordLanes();
        const bool outer = std::exchange(Deferring, true);
        std::forward<Fn>(fn)();
        Deferring = outer;
        if (!outer) Barrier();
    }
    void RecordLanes();
    // Wait for submitted work, reclaim retired buffers and throw on a failed pass or a nonzero error word.
    // Run only completions when there are no passes.
    // GPU-only consumers may run on this queue between Commit and Complete.
    // Keep the chain and its inputs alive, and do not record into it before Complete.
    void Commit();
    void Complete();
    void Submit() {
        Commit();
        Complete();
    }
    // Release scratch only after submission and the last host read.
    void ReleaseScratch();
    // Submit identifier unique across chains
    uint64_t Submission() const { return SubmissionSerial; }
    // Retain the buffer through the next submit.
    void Retain(Buffer &&);
    // Run `fn` on the host after successful completion of earlier passes at the next submit.
    void AfterSubmit(std::function<void()> fn);
    // Submit until all callbacks and passes finish, including work added by callbacks.
    void Drain();

    // Align scratch copies to a multiple of four bytes.
    SlotOffset Upload(std::span<const std::byte> bytes, uint32_t alignment = 4u) {
        const auto words = alignment / 4u;
        const auto range = Scratch.Allocate(uint32_t((bytes.size() + 3u) / 4u) + words - 1u);
        const auto offset = (range.Offset + words - 1u) / words * words;
        Scratch.Buffer.Update(bytes, uint64_t(offset) * 4u);
        return {Scratch.Buffer.Slot, offset};
    }

    BufferContext &Buffers;
    BufferArena<uint32_t> Scratch;

private:
    ComputeEncoder Encoder();
    void Barrier();
    void EndEncoding();
    // Bind scratch jobs at word Jobs.
    // Dispatch Count threads or groups of Width threads in Depth layers, or read three counts at ArgumentsOffset bytes into Arguments.
    struct Pass {
        const ComputePipeline *Pipeline{};
        const ComputeDriver *Driver{};
        std::span<const std::byte> Constants;
        std::optional<uint32_t> Jobs{};
        uint32_t Count{}, Depth{1u}, Width{};
        bool Threads{};
        const Buffer *Arguments{};
        uint64_t ArgumentsOffset{};
    };
    // Copy push constants when queuing in a lane and flush pending lanes before an outside pass.
    void Record(const Pass &);

    std::optional<Command> Recording;
    NS::SharedPtr<MTL4::ComputeCommandEncoder> Encoding;
    uint64_t SubmissionSerial, InFlight{};
    bool Committed{false};
    bool Deferring{false}, DeferredBarrier{false};
    std::vector<Buffer> Retained;
    std::vector<std::function<void()>> Completions;
    struct LaneStep {
        std::function<void()> Record{};
        const void *Kind{};
        std::shared_ptr<void> Values{};
        std::function<void(std::span<const std::shared_ptr<void>>)> Gathered{};
    };
    std::vector<std::vector<LaneStep>> LaneSteps;
    std::unordered_map<uint32_t, uint32_t> KeyedLanes;
    std::optional<uint32_t> OpenLane;
    uint64_t Gathered{};
};

// Call record with a private chain and a continuation and return the continuation argument after draining the chain.
template<typename T> T Drained(BufferContext &buffers, auto &&record) {
    ComputeChain chain{buffers};
    T value{};
    record(chain, [&value](T read) { value = std::move(read); });
    chain.Drain();
    return value;
}

// Reuse one job array across passes with different tile counts.
inline JobTable JobTiles(ComputeChain &chain, SlotOffset jobs, std::span<const uint32_t> tiles) {
    const auto range = chain.Scratch.Allocate(uint32_t(tiles.size()) + 1);
    auto firsts = chain.Scratch.GetMutable(range);
    firsts[0] = uint32_t(tiles.size());
    uint64_t total = 0;
    for (auto [i, count] : std::views::enumerate(tiles)) {
        firsts[i + 1] = uint32_t(total);
        total += count;
    }
    if (total > UINT32_MAX) throw std::length_error("Too many compute job tiles");
    return {{.Jobs = jobs, .Tiles = {chain.Scratch.Buffer.Slot, range.Offset}}, uint32_t(total)};
}

template<typename Job> JobTable UploadJobTable(ComputeChain &chain, std::span<const Job> jobs, std::span<const uint32_t> tiles) {
    if (std::ranges::none_of(tiles, std::identity{})) return {};
    return JobTiles(chain, chain.Upload(std::as_bytes(jobs), alignof(Job)), tiles);
}

// Gather jobs in order across lanes of the same kind and step or record immediately outside a lane.
// Allocate tiles[i] threadgroups per job and skip empty tables.
// Capture lane locals by value for deferred recording.
void GatherJobs(ComputeChain &chain, const void *kind, auto jobs, std::span<const uint32_t> tiles, auto record) {
    using Job = std::ranges::range_value_t<decltype(jobs)>;
    struct Tiled {
        uint32_t Tiles;
        Job Value;
    };
    std::vector<Tiled> entries;
    for (size_t i = 0u; i < jobs.size(); ++i) entries.push_back({tiles[i], jobs[i]});
    // Budget a record and first tile per job plus table count and alignment.
    chain.Gather(kind, std::move(entries), jobs.size() * (sizeof(Job) / sizeof(uint32_t) + 1u) + alignof(Job) / sizeof(uint32_t), [&chain, record = std::move(record)](std::vector<Tiled> gathered) {
        const auto values = gathered | std::views::transform(&Tiled::Value) | std::ranges::to<std::vector>();
        const auto counts = gathered | std::views::transform(&Tiled::Tiles) | std::ranges::to<std::vector>();
        if (const auto table = UploadJobTable(chain, std::span{values}, counts); table.Groups) record(table, std::span{values});
    });
}
void GatherPass(ComputeChain &chain, const ComputePipeline &pipeline, auto jobs, std::span<const uint32_t> tiles, uint32_t width, uint32_t depth = 1u) {
    GatherJobs(chain, &pipeline, jobs, tiles, [&chain, &pipeline, width, depth](const JobTable &table, auto) { chain.Jobs(pipeline, table, width, depth); });
}
// Use tiles of JobTileThreads threads per job.
void GatherPass(ComputeChain &chain, const ComputePipeline &pipeline, auto jobs, auto &&threads_of)
    requires std::invocable<decltype(threads_of), std::ranges::range_reference_t<decltype(jobs)>>
{
    const auto tiles = jobs | std::views::transform([&](const auto &job) { return uint32_t((uint64_t(std::invoke(threads_of, job)) + JobTileThreads - 1u) / JobTileThreads); }) | std::ranges::to<std::vector>();
    GatherPass(chain, pipeline, jobs, tiles, JobTileThreads);
}
void GatherPass(ComputeChain &chain, const ComputePipeline &pipeline, const auto &job, uint32_t threads, uint32_t width = JobTileThreads, uint32_t depth = 1u) {
    GatherPass(chain, pipeline, std::span{&job, 1u}, std::array{uint32_t((uint64_t(threads) + width - 1u) / width)}, width, depth);
}
void GatherPass(ComputeChain &chain, const ComputeDriver &driver, const auto &job, uint32_t threads, uint32_t width = JobTileThreads) {
    GatherJobs(chain, &driver, std::span{&job, 1u}, std::array{uint32_t((uint64_t(threads) + width - 1u) / width)}, [&chain, &driver, width](const JobTable &table, auto) { chain.Jobs(driver, table, width); });
}
} // namespace mtl
