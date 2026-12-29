#pragma once

#include "Field.h"
#include "File.h"
#include "Job.h"
#include "ProcessEvents.h"
#include "graph/GraphSchema.h"
#include "mesh/MeshCreate.h"
#include "ml/Scene.h"
#include "numeric/Angles.h"
#include "project/store/Hash.h"
#include "state/Entity.h"

#include <concepts>
#include <map>
#include <set>
#include <variant>

struct Affine;
struct Mesh;

template<> inline constexpr field::SpecTable<ml::FaceStyle> Specs<ml::FaceStyle>{
    {&ml::FaceStyle::Identity, {.Help = "The performer whose way of speaking the face follows"}},
    {&ml::FaceStyle::Emotion, {.Help = "The mood of the whole animation. The model does not read it from the voice."}},
    {&ml::FaceStyle::EmotionStrength, {.Min = 0, .Max = 1, .Help = "How far the emotion shows. Neutral has no strength."}},
    {&ml::FaceStyle::Strength, {.Min = 0, .Max = 2, .Help = "Scales the motion of the face and tongue"}},
};
template<> inline constexpr field::SpecTable<ml::VideoMotion> Specs<ml::VideoMotion>{
    {&ml::VideoMotion::Start, {.Min = 0, .Speed = .1f, .Digits = 1, .Unit = FieldUnit::Seconds, .Help = "Where in the video the motion starts"}},
    {&ml::VideoMotion::Seconds, {.Min = ml::MinVideoMotionSeconds, .Max = ml::MaxVideoMotionSeconds, .Digits = 1, .Unit = FieldUnit::Seconds, .Label = "Length", .Help = "How much of the video to read. The motion ends where the video does."}},
    {&ml::VideoMotion::FieldOfView, {.Min = numeric::Radians(10.f), .Max = numeric::Radians(150.f), .Unit = FieldUnit::Radians, .Help = "Of the video's camera, across the picture's diagonal. The default is what the model assumes for an unknown camera. A wider lens needs a larger angle: about 80° for a phone's main camera that records its whole picture."}},
    {&ml::VideoMotion::LevelGround, {.Help = "Keep the person on a floor of one height. Without it the height is the model's estimate, which drifts: use that for stairs, or for a person who gets onto something."}},
};

namespace graph {
struct HeardSound;
// The geometry a node makes from its result's file
struct ResultGeometry {
    MeshSource Source;
    std::vector<ml::ImageCamera> Cameras;
};
// A result is a file in ml::ResultsFolder() named by the hash of its inputs, so any document on the machine reuses it without the model.
// A cook or the audio graph's settle requests a result, and reads only the one a posted action stored for the occurrence.
// A restore drops all requests, and node requests start only once a step is committed or a project opened, so replay computes nothing.
struct ModelResults {
    struct Request {
        std::filesystem::path Result;
        std::function<bool(const std::filesystem::path &)> Compute; // Moved out when the computation starts
        std::vector<state::Entity> Holder{}; // The node's occurrence, or the object of a command
        // For a command's request
        std::function<bool(const state::Registry &)> Takes{};
        std::function<void(std::filesystem::path asset)> Post{};
        std::string Failure{};
        // Runs in the computation, so that the cook that takes the result does not wait for it.
        std::function<std::optional<ResultGeometry>(const std::filesystem::path &)> Read{};
    };
    struct Computed {
        store::Hash128 Hash;
        std::optional<ResultGeometry> Geometry{};
        std::string CopyError{};
    };
    struct Running {
        std::filesystem::path Result;
        std::vector<state::Entity> Holder;
        Job<std::optional<Computed>, std::monostate> Work;
    };
    std::vector<Running> Jobs;
    std::map<std::filesystem::path, Computed> Results; // By Request::Result, until posted
    std::map<std::filesystem::path, ResultGeometry> Posted; // By the asset's file, until the posted step is cooked
    std::vector<std::filesystem::path> Failed; // Not recomputed until the node retries or the command is chosen again
    std::vector<Request> Requests;
    bool Committed{};
    // Requests or posted results were dropped, or requests not made, since the last InvalidateMissingResults, and Lost names their known nodes, which may hold earlier results.
    bool Missed{};
    std::set<std::vector<state::Entity>> Lost;
};
inline void DropRequests(ModelResults &results) {
    for (const auto &request : results.Requests) {
        if (!request.Post) results.Lost.insert(request.Holder);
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
std::optional<std::filesystem::path> HeldModelResult(state::Registry &, std::span<const state::Entity> path, ModelResults::Request, std::string_view model);
// The request's `Read` of the held result, which is ready for the first cook after the computation
std::optional<ResultGeometry> TakeResultGeometry(state::Registry &, const std::filesystem::path &held);
void DropModelRequest(state::Registry &, std::span<const state::Entity> path);
std::filesystem::path HeldResultFile(const state::Registry &, std::span<const state::Entity> path);

std::vector<float> PositionsOf(const Mesh &);
void TransformPositions(const Affine &, std::span<float> positions);
// Each face starts at its first halfedge.
ml::FacedMesh FacedMeshOf(const Mesh &, bool uvs = false);

bool CanRig(const state::Registry &, state::Entity object);
bool CanSkin(const state::Registry &, state::Entity object, state::Entity armature);
// Skin to the armature if given.
bool RequestRig(state::Registry &, state::Entity object, state::Entity armature = state::Null);
bool CanPaint(const state::Registry &, state::Entity object);

// Each bone's parent and rest matrix, as ml::WriteMotion reads them
std::pair<std::vector<int32_t>, std::vector<numeric::mat4>> SkeletonOf(const state::Registry &, state::Entity armature);
// An armature with bones, or a mesh bound to one. `model` is `text2motion` or `video2motion`.
bool CanAnimate(const state::Registry &, state::Entity object, std::string_view model);
bool RequestMotion(state::Registry &, state::Entity object, std::string prompt, float seconds, uint32_t seed);
bool RequestVideoMotion(state::Registry &, state::Entity object, std::filesystem::path video, const ml::VideoMotion &);
// The objects with a morph target that the face model moves
std::vector<state::Entity> FacesIn(const state::Registry &, std::span<const state::Entity> objects);
// `name` becomes the animation's.
bool RequestFace(state::Registry &, std::span<const state::Entity> objects, HeardSound, const ml::FaceStyle &, std::string name);

// Generate an image with the layout of a view's depth map, as NormalizeNearness writes it, and add it to the document.
bool RequestViewImage(state::Registry &, std::span<const float> nearness, mtl::Extent2D extent, std::string prompt, uint32_t seed);

bool TakesModelResult(const state::Registry &, state::Entity node);
// An edit may delete or change the node or object after its result is requested or posted.
bool TakesModelResult(const state::Registry &, std::span<const state::Entity> path);
bool TakesRig(const state::Registry &, state::Entity object);
bool TakesSkin(const state::Registry &, state::Entity object, state::Entity armature);
bool TakesMotion(const state::Registry &, state::Entity armature);
// Let node requests start, and invalidate the nodes a restore left without a result or a request, or every model node of an opened project.
// Return whether any is invalidated.
bool InvalidateMissingResults(state::Registry &, bool opened);
// For the occurrences at and inside the path, or for any node or command by default
bool ComputingModelResults(const state::Registry &, std::span<const state::Entity> path = {});
// Only a frame pass starts computations and posts actions.
void PollModelResults(state::Registry &, EventPass);
} // namespace graph
