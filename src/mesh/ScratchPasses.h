#pragma once
#include "gpu/Collider.h"
#include "gpu/ScratchPassJob.h"
#include "mesh/MeshPipelines.h"
#include "mesh/ScratchChunks.h"
#include "metal/Dispatch.h"

#include <bit>

// Preserve float order under unsigned comparison as in the kernels.
inline float OrderedFloat(uint32_t bits) { return std::bit_cast<float>((bits & 0x80000000u) ? bits & 0x7fffffffu : ~bits); }
// Use 32-bit GPU offsets into chain scratch.
Range TakeScratch(mtl::ComputeChain &, uint64_t words);
void FillScratch(mtl::ComputeChain &, const MeshPipelines &, std::span<const ScratchFillRun>);
// Scan each range in place and write the sum to its terminator.
void ScanScratch(mtl::ComputeChain &, const MeshPipelines &, std::span<const Range> runs);
template<typename T> std::vector<T> ReadScratch(const mtl::ComputeChain &chain, uint32_t offset, size_t count) {
    const auto words = chain.Scratch.Get({offset, uint32_t(count * sizeof(T) / sizeof(uint32_t))});
    std::vector<T> values(count);
    std::memcpy(values.data(), words.data(), sizeof(T) * count);
    return values;
}
// Clear `changed` before each round in lane `key` and call `then` after a round leaves it zero.
inline void RecordUntilUnchanged(mtl::ComputeChain &chain, uint32_t key, uint32_t changed, std::function<void()> record, std::function<void()> then) {
    chain.Scratch.GetMutable({changed, 1u})[0] = 0u;
    chain.Lane(key, record);
    chain.AfterSubmit([&chain, key, changed, record = std::move(record), then = std::move(then)] mutable {
        if (chain.Scratch.Get({changed, 1u})[0]) return RecordUntilUnchanged(chain, key, changed, std::move(record), std::move(then));
        then();
    });
}

ColliderRuns AllocateCollider(auto &&alloc, uint32_t leaves) {
    const uint64_t blocks = TileCount(leaves, TileElements), internal = std::max(leaves, 2u) - 1u;
    return {
        .Leaves = leaves,
        .Keys = alloc(leaves),
        .Order = alloc(leaves),
        .Temporary = alloc(leaves),
        .Histogram = alloc(16u * blocks),
        .Totals = alloc(16u),
        .NodeBoxes = alloc(6u * (2ull * leaves - 1u)),
        .NodeParents = alloc(2ull * leaves - 1u),
        .Children = alloc(2u * internal),
        .Counters = alloc(internal),
    };
}
// Runs is the first scratch word for Leaves boxes.
struct ColliderBuild {
    uint32_t Runs, Leaves;
};
void RecordColliderBuild(mtl::ComputeChain &, const MeshPipelines &, std::span<const ColliderBuild>);

// Append a terminator to the length and flag arrays after one word per element.
struct LoopList {
    uint32_t Length, Lengths, Flags;
};
// Batch matching lane jobs or execute immediately outside a lane.
// Use `tiles` threadgroups per job and one pointer-jumping round per doubling of the longest list.
// Include the terminator when counting `list(job)` elements before scanning lengths and flags in place.
template<typename Job> void GatherLoopRanks(mtl::ComputeChain &chain, const MeshPipelines &pipelines, std::array<MeshPass, 4> passes, const Job &job, uint32_t tiles, auto list) {
    mtl::GatherJobs(chain, &pipelines[passes[0]], std::span{&job, 1u}, std::array{tiles}, [&chain, &pipelines, passes, list](const mtl::JobTable &blocks, std::span<const Job> jobs) {
        uint32_t longest = 0u;
        std::vector<uint32_t> count_tiles;
        std::vector<Range> scans;
        for (const auto &gathered : jobs) {
            const LoopList lists = list(gathered);
            longest = std::max(longest, lists.Length);
            count_tiles.push_back(TileCount(uint64_t(lists.Length) + 1u, JobTileThreads));
            scans.insert(scans.end(), {Range{lists.Lengths, lists.Length + 1u}, Range{lists.Flags, lists.Length + 1u}});
        }
        mtl::GatherJobs(chain, &pipelines[passes[3]], jobs, count_tiles, [&](const mtl::JobTable &counts, auto) {
            const auto record = [&](MeshPass pass, uint32_t parameter) {
                auto table = pass == passes[3] ? counts : blocks;
                table.Constants.Parameter = parameter;
                chain.Jobs(pipelines[pass], table, JobTileThreads);
            };
            const uint32_t rounds = uint32_t(std::bit_width(longest)) + 1u, parity = rounds & 1u;
            for (uint32_t round = 0u; round < rounds; ++round) record(passes[0], round);
            record(passes[1], parity);
            for (uint32_t round = 0u; round < rounds; ++round) record(passes[2], round);
            record(passes[3], parity);
            ScanScratch(chain, pipelines, scans);
        });
    });
}

struct PointEdit;
void SortPoints(mtl::ComputeChain &, const MeshPipelines &, std::span<const PointEdit>);
