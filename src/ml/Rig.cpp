#include "ml/Geometry.h"
#include "ml/Models.h"

#include "File.h"
#include "mesh/TriangulatedFaces.h"

#include <format>
#include <mutex>
#include <print>
#include <ranges>
#include <sstream>

namespace ml {
namespace {
// Functions and structures from the rigging library's skintokens.h and the motion library's kimodo_capi.h. A null options pointer means the defaults.
constexpr int Ok{0}, NoFit{0};
struct RigLibrary {
    int (*LoadModel)(const char *bundle, const void *options, void **model, char *error, size_t capacity);
    void (*FreeModel)(void *model);
    int (*RigFile)(void *model, const char *mesh, const char *output, const void *options, int *learned, char *error, size_t capacity);
    int (*SkinFiles)(void *model, const char *mesh, const char *skeleton, const char *output, int fit, const void *options, int *learned, char *error, size_t capacity);
    int (*Retarget)(const char *rigged, const char *motion, const char *output, const void *match, const void *options, char *error, size_t capacity);
};
struct MotionGeneration {
    uint32_t Size;
    uint64_t Seed;
    uint32_t Frames, Steps;
    float TextWeight, ConstraintWeight;
};
struct MotionLibrary {
    void *(*LoadModel)(const char *motion, const char *text, const char *adapter, const void *options, char *error, int capacity);
    void (*FreeModel)(void *model);
    void *(*Generate)(void *model, const char *prompt, const MotionGeneration *, char *error, int capacity);
    void (*FreeMotion)(void *motion);
    int (*Frames)(const void *motion);
    int (*Joints)(const void *motion);
    const float *(*Rotations)(const void *motion);
    const float *(*RootPositions)(const void *motion);
};

std::filesystem::path RigFolder() { return ModelsFolder() / "mesh2rig.skintokens"; }
const std::optional<RigLibrary> &LoadedRigLibrary() {
    static const auto library = LoadLibrary<RigLibrary>(RigFolder() / "libskintokens.dylib", {"st_model_load", "st_model_free", "st_rig_file", "st_skin_files", "st_retarget_soma30_glb_files"});
    return library;
}
// One model at a time
std::mutex Lock;

struct Joint {
    std::string Name;
    int32_t Parent{}; // -1 for a root
    std::array<float, 3> Offset{}; // From the parent
};
// The members of a glTF file's JSON, of which these files have only what the rigging library reads
std::string SkeletonMembers(std::span<const Joint> skeleton) {
    const auto joints = std::views::iota(size_t{0u}, skeleton.size());
    std::vector<std::string> nodes;
    for (const auto joint : joints) {
        const auto children = joints | std::views::filter([&](size_t child) { return skeleton[child].Parent == int32_t(joint); }) | std::ranges::to<std::vector>();
        nodes.push_back(std::format(R"({{"name":"{}","translation":{},"children":{}}})", skeleton[joint].Name, skeleton[joint].Offset, children));
    }
    return std::format(R"("nodes":{::s},"skins":[{{"joints":{}}}])", nodes, joints);
}
// File format: one joint per line, as name, parent and offset.
std::vector<Joint> ReadSkeleton(const std::filesystem::path &file) {
    std::istringstream lines{File::ReadAsString(file).value_or("")};
    std::vector<Joint> skeleton;
    for (Joint joint; lines >> joint.Name >> joint.Parent >> joint.Offset[0] >> joint.Offset[1] >> joint.Offset[2]; skeleton.push_back(joint)) {
        if (joint.Parent >= int32_t(skeleton.size())) return {};
    }
    return skeleton;
}
bool Failed(const char *what, const char *error) {
    std::println(stderr, "{}: {}", what, error);
    return false;
}
} // namespace

bool RigMesh(const FacedMesh &mesh, std::span<const int32_t> parents, std::span<const float> joints, const std::filesystem::path &rigged) {
    const bool rigs = parents.empty();
    if (joints.size() != parents.size() * 3u) return false;
    std::vector<Joint> given;
    for (size_t joint = 0u; joint < parents.size(); ++joint) {
        const auto offset = Points(joints)[joint] - (parents[joint] >= 0 ? Points(joints)[size_t(parents[joint])] : vec3{});
        given.push_back({std::to_string(joint), parents[joint], {offset.x, offset.y, offset.z}});
    }
    const auto triangles = TriangulatedVertices(mesh.Positions, mesh.Sizes, mesh.Corners);
    const File::TemporaryDirectory scratch{std::filesystem::absolute(rigged).parent_path()};
    const auto shape = scratch.Path / "mesh.glb", skeleton = scratch.Path / "skeleton.glb";
    if (triangles.empty() || scratch.Path.empty()) return false;
    // The library computes its own normals.
    const auto members = std::format(
        R"("meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}],)"
        R"("accessors":[{{"bufferView":0,"componentType":5126,"count":{},"type":"VEC3"}},{{"bufferView":1,"componentType":5125,"count":{},"type":"SCALAR"}}])",
        mesh.Positions.size() / 3u, triangles.size()
    );
    if (!WriteGlb(shape, members, std::array{std::as_bytes(std::span{mesh.Positions}), std::as_bytes(std::span{triangles})}) || (!rigs && !WriteGlb(skeleton, SkeletonMembers(given), {}))) return false;
    const std::scoped_lock lock{Lock};
    const auto &library = LoadedRigLibrary();
    if (!library) return false;
    // Load the model for each run: 0.02 s, and no memory is held between runs.
    void *model{};
    char error[512]{};
    const auto run = [&] {
        if (rigs) return library->RigFile(model, shape.c_str(), rigged.c_str(), nullptr, nullptr, error, sizeof error);
        return library->SkinFiles(model, shape.c_str(), skeleton.c_str(), rigged.c_str(), NoFit, nullptr, nullptr, error, sizeof error);
    };
    const bool made = library->LoadModel(RigFolder().c_str(), nullptr, &model, error, sizeof error) == Ok && model && run() == Ok;
    if (model) library->FreeModel(model);
    return made || Failed(rigs ? "The rigging library made no rig" : "The rigging library made no weights for the skeleton", error);
}

bool WriteMotion(std::string_view prompt, float seconds, uint64_t seed, const std::filesystem::path &file, const std::filesystem::path &rig) {
    const std::scoped_lock lock{Lock};
    const auto folder = ModelsFolder() / "text2motion.kimodo";
    static const auto library = LoadLibrary<MotionLibrary>(folder / "libkimodo.dylib", {"kimodo_model_load", "kimodo_model_free", "kimodo_generate", "kimodo_motion_free", "kimodo_motion_frames", "kimodo_motion_joints", "kimodo_motion_local_rotations_xyzw", "kimodo_motion_root_positions"});
    const auto skeleton = ReadSkeleton(folder / "soma30.skeleton");
    const size_t joints = skeleton.size();
    const File::TemporaryDirectory scratch{std::filesystem::absolute(file).parent_path()};
    if (!library || joints == 0u || prompt.empty() || scratch.Path.empty()) return false;
    // Load the model for each motion: 0.07 s, and no memory is held between motions.
    char error[512]{};
    const std::unique_ptr<void, void (*)(void *)> model{library->LoadModel((folder / "motion.gguf").c_str(), (folder / "text.gguf").c_str(), nullptr, nullptr, error, sizeof error), library->FreeModel};
    if (!model) return Failed("The motion model does not load", error);
    // The steps and weights of the library's own demo
    const MotionGeneration generation{
        .Size = sizeof(MotionGeneration),
        .Seed = seed,
        .Frames = uint32_t(std::lround(std::clamp(seconds, MinMotionSeconds, MaxMotionSeconds) * MotionRate)),
        .Steps = 100u,
        .TextWeight = 2.f,
        .ConstraintWeight = 2.f,
    };
    const std::unique_ptr<void, void (*)(void *)> motion{library->Generate(model.get(), std::string{prompt}.c_str(), &generation, error, sizeof error), library->FreeMotion};
    if (!motion) return Failed("The motion model failed", error);
    const auto frames = size_t(std::max(library->Frames(motion.get()), 0));
    if (library->Joints(motion.get()) != int(joints) || frames < 2u) return false;

    // Buffer views: the times, the root positions, then the rotations by joint, which the library returns by frame.
    std::vector<float> times(frames);
    for (size_t frame = 0u; frame < frames; ++frame) times[frame] = float(frame) / MotionRate;
    const std::span rotations{reinterpret_cast<const std::array<float, 4> *>(library->Rotations(motion.get())), frames * joints};
    std::vector<std::array<float, 4>> tracks;
    std::vector<std::string> accessors, samplers, channels;
    for (size_t joint = 0u; joint < joints; ++joint) {
        for (size_t frame = 0u; frame < frames; ++frame) tracks.push_back(rotations[frame * joints + joint]);
        accessors.push_back(std::format(R"({{"bufferView":2,"byteOffset":{},"componentType":5126,"count":{},"type":"VEC4"}})", joint * frames * sizeof tracks[0], frames));
        samplers.push_back(std::format(R"({{"input":0,"output":{}}})", joint + 2u));
        channels.push_back(std::format(R"({{"sampler":{},"target":{{"node":{},"path":"rotation"}}}})", joint + 1u, joint));
    }
    const auto members = std::format(
        R"({},"accessors":[{{"bufferView":0,"componentType":5126,"count":{},"type":"SCALAR"}},{{"bufferView":1,"componentType":5126,"count":{},"type":"VEC3"}},{:n:s}],)"
        R"("animations":[{{"samplers":[{{"input":0,"output":1}},{:n:s}],"channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}},{:n:s}]}}])",
        SkeletonMembers(skeleton), frames, frames, accessors, samplers, channels
    );
    const auto generated = scratch.Path / "motion.glb";
    if (!WriteGlb(generated, members, std::array{std::as_bytes(std::span{times}), std::as_bytes(std::span{library->RootPositions(motion.get()), frames * 3u}), std::as_bytes(std::span{tracks})})) return false;
    const auto &rigging = LoadedRigLibrary();
    return (rigging && rigging->Retarget(rig.c_str(), generated.c_str(), file.c_str(), nullptr, nullptr, error, sizeof error) == Ok) || Failed("The rigging library put no motion on the rig", error);
}
} // namespace ml
