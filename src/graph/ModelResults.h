#pragma once

#include "File.h"
#include "Job.h"
#include "ProcessEvents.h"
#include "graph/GraphSchema.h"
#include "ml/Models.h"
#include "state/Entity.h"

#include <concepts>
#include <set>
#include <variant>

struct Affine;
struct Mesh;

namespace graph {
// Inner is a key of HeldResults.
struct ResultHolder {
    ResultHolder(state::Entity node = state::Null, uint32_t inner = 0u) : Node{node}, Inner{inner} {}
    state::Entity Node;
    uint32_t Inner;
    bool operator==(const ResultHolder &) const = default;
};
// A result is a file in ml::ResultsFolder() named by the hash of its inputs, so any document on the machine reuses it without the model.
// A node's cook, or the audio graph's settle, requests the result for the current inputs and reads only the one a posted action stored on the node.
// A restore drops all requests, and node requests start only once a step is committed or a project opened, so replay computes nothing.
struct ModelResults {
    struct Request {
        std::filesystem::path Result;
        std::function<bool(const std::filesystem::path &)> Compute; // Moved out when the computation starts
        ResultHolder Holder{};
        // For a command's request
        std::function<bool(const state::Registry &)> Takes{};
        std::function<void(std::filesystem::path asset)> Post{};
        std::string Failure{};
    };
    struct Running {
        std::filesystem::path Result;
        ResultHolder Holder;
        Job<bool, std::monostate> Work;
    };
    std::vector<Running> Jobs;
    std::vector<std::filesystem::path> Failed; // Not recomputed until the node retries or the command is chosen again
    std::vector<Request> Requests;
    bool Committed{};
    // Requests were dropped or not made since the last InvalidateMissingResults, and Lost names their known nodes, which may hold earlier results.
    bool Missed{};
    std::set<state::Entity> Lost;
};
inline void DropRequests(ModelResults &results) {
    for (const auto &request : results.Requests) {
        if (!request.Post) results.Lost.insert(request.Holder.Node);
    }
    results.Requests.clear();
    results.Committed = false;
    results.Missed = true;
}
inline void Reset(ModelResults &results, state::Registry &) {
    DropRequests(results);
    results.Lost.clear();
}

std::filesystem::path ModelResultName(std::string_view node, std::string_view inputs, std::string_view extension);
std::string IdentityOf(const auto &...parts) {
    std::string identity;
    const auto append = [&](const auto &part) {
        if constexpr (std::convertible_to<decltype(part), std::string_view>) identity += std::string_view{part};
        else if constexpr (std::same_as<std::remove_cvref_t<decltype(part)>, ml::FacedMesh>) identity += IdentityOf(part.Positions, part.Sizes, part.Corners, part.Uvs);
        else identity.append(reinterpret_cast<const char *>(std::data(part)), std::size(part) * sizeof(*std::data(part)));
    };
    (append(parts), ...);
    return identity;
}
bool WriteValues(const std::filesystem::path &file, const auto &values) { return File::WriteAtomic(file, std::as_bytes(std::span{values})).has_value(); }

// `node` is `text2text` or `image2text`.
ModelResults::Request AnswerRequest(std::string node, std::string prompt, int32_t seed, std::vector<std::byte> picture = {}, mtl::Extent2D size = {});

// An empty path while the result is pending, and nullopt when the model is not installed or the result failed.
std::optional<std::filesystem::path> HeldModelResult(state::Registry &, ResultHolder, ModelResults::Request, std::string_view model);
void DropModelRequest(state::Registry &, ResultHolder);
std::filesystem::path HeldResultFile(const state::Registry &, ResultHolder);

std::vector<float> PositionsOf(const Mesh &);
void TransformPositions(const Affine &, std::span<float> positions);
// Each face starts at its first halfedge.
ml::FacedMesh FacedMeshOf(const Mesh &, bool uvs = false);

bool CanRig(const state::Registry &, state::Entity object);
bool CanSkin(const state::Registry &, state::Entity object, state::Entity armature);
// Skin to the armature if given.
bool RequestRig(state::Registry &, state::Entity object, state::Entity armature = state::Null);
bool CanPaint(const state::Registry &, state::Entity object);

// A motion animates the joints of File, which are those of the armature's skin at SkinSlot.
struct MotionRig {
    state::Entity Armature;
    uint32_t SkinSlot;
    std::filesystem::path File;
    bool operator==(const MotionRig &) const = default;
};
// The rig that a mesh bound to the armature holds, of the lowest skin slot with one.
std::optional<MotionRig> MotionRigOf(const state::Registry &, state::Entity object);
bool RequestMotion(state::Registry &, state::Entity object, std::string prompt, float seconds, uint32_t seed);

bool TakesModelResult(const state::Registry &, state::Entity node);
// An edit may delete or change the node or object after its result is requested or posted.
bool TakesModelResult(const state::Registry &, ResultHolder);
bool TakesRig(const state::Registry &, state::Entity object);
bool TakesSkin(const state::Registry &, state::Entity object, state::Entity armature);
bool TakesMotion(const state::Registry &, state::Entity armature, uint32_t skin);
ResultHolder HolderOf(const CookPlan &, uint32_t node);
// Of the occurrence at a path
ResultHolder HolderOf(const state::Registry &, std::span<const state::Entity> path);
// Let node requests start, and invalidate the nodes a restore left without a result or a request, or every model node of an opened project.
// Return whether any is invalidated.
bool InvalidateMissingResults(state::Registry &, bool opened);
// For any node or command by default
bool ComputingModelResults(const state::Registry &, state::Entity node = state::Null);
// Only a frame pass starts computations and posts actions.
void PollModelResults(state::Registry &, EventPass);
} // namespace graph
