#pragma once

#include "gpu/MeshCloneJob.h"

#include <span>
#include <vector>

struct MeshPipelines;
namespace mtl {
struct Buffer;
struct ComputeChain;
} // namespace mtl
namespace state {
struct Registry;
} // namespace state

// Coalesce contiguous copies and compatible shifts into one dispatch per buffer and operation kind.
struct CloneCopies {
    void Copy(mtl::Buffer &, const ByteCopy &);
    void Offset(mtl::Buffer &, const HandleOffset &);
    // Copy before shifting references and retain tables through submission.
    void Encode(mtl::ComputeChain &, const MeshPipelines &);

    template<typename Job> struct Runs {
        std::vector<mtl::Buffer *> Buffers;
        std::vector<std::vector<Job>> Jobs;
        void Add(mtl::Buffer &, const Job &);
    };

private:
    Runs<ByteCopy> Copies;
    Runs<HandleOffset> Offsets;
};

// Copy canonical data in list order and omit render data.
std::vector<uint32_t> CloneRecords(state::Registry &, std::span<const uint32_t> ids);
// Rebuild clone selection indexes after submission.
std::vector<uint32_t> RecordClones(state::Registry &, mtl::ComputeChain &, std::span<const uint32_t> ids);
uint32_t CloneRecord(state::Registry &, uint32_t id);
