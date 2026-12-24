#include "ml/Geometry.h"
#include "ml/Models.h"
#include "ml/Retarget.h"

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

// One model at a time
std::mutex Lock;

// The members of a glTF file's JSON, of which these files have only what the rigging library reads
std::string SkeletonMembers(std::span<const Joint> skeleton) {
    const auto joints = std::views::iota(size_t{0u}, skeleton.size());
    std::vector<std::string> nodes;
    for (const auto joint : joints) {
        const auto children = joints | std::views::filter([&](size_t child) { return skeleton[child].Parent == int32_t(joint); }) | std::ranges::to<std::vector>();
        nodes.push_back(std::format(R"({{"name":"{}","translation":{},"children":{}}})", skeleton[joint].Name, Floats({&skeleton[joint].Offset, 1u}), children));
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
        given.push_back({std::to_string(joint), parents[joint], Points(joints)[joint] - (parents[joint] >= 0 ? Points(joints)[size_t(parents[joint])] : vec3{})});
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
    const auto folder = ModelsFolder() / "mesh2rig.skintokens";
    static const auto library = LoadLibrary<RigLibrary>(folder / "libskintokens.dylib", {"st_model_load", "st_model_free", "st_rig_file", "st_skin_files"});
    if (!library) return false;
    // Load the model for each run: 0.02 s, and no memory is held between runs.
    void *model{};
    char error[512]{};
    const auto run = [&] {
        if (rigs) return library->RigFile(model, shape.c_str(), rigged.c_str(), nullptr, nullptr, error, sizeof error);
        return library->SkinFiles(model, shape.c_str(), skeleton.c_str(), rigged.c_str(), NoFit, nullptr, nullptr, error, sizeof error);
    };
    const bool made = library->LoadModel(folder.c_str(), nullptr, &model, error, sizeof error) == Ok && model && run() == Ok;
    if (model) library->FreeModel(model);
    return made || Failed(rigs ? "The rigging library could not rig the mesh" : "The rigging library could not bind the mesh to the skeleton", error);
}

bool WriteMotion(std::string_view prompt, float seconds, uint64_t seed, std::span<const int32_t> parents, std::span<const mat4> rest, const std::filesystem::path &file) {
    const std::scoped_lock lock{Lock};
    const auto folder = ModelsFolder() / "text2motion.kimodo";
    static const auto library = LoadLibrary<MotionLibrary>(folder / "libkimodo.dylib", {"kimodo_model_load", "kimodo_model_free", "kimodo_generate", "kimodo_motion_free", "kimodo_motion_frames", "kimodo_motion_joints", "kimodo_motion_local_rotations_xyzw", "kimodo_motion_root_positions"});
    const auto skeleton = ReadSkeleton(folder / "soma30.skeleton");
    if (!library || skeleton.empty() || prompt.empty()) return false;
    char error[512]{};
    // Without keys, to fail before the model runs
    if (!Retarget(skeleton, {}, {}, parents, rest)) return Failed("The motion model cannot animate the armature", "its bones do not have a human's layout");
    // Load the model per motion: 0.07 s, and it holds memory only while a motion runs.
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
    const std::unique_ptr<void, void (*)(void *)> generated{library->Generate(model.get(), std::string{prompt}.c_str(), &generation, error, sizeof error), library->FreeMotion};
    if (!generated) return Failed("The motion model failed", error);
    const auto keys = size_t(std::max(library->Frames(generated.get()), 0)), joints = skeleton.size();
    if (library->Joints(generated.get()) != int(joints) || keys < 2u) return false;
    // The library returns rotations as x, y, z, w, by key then joint.
    const auto motion = Retarget(skeleton, {reinterpret_cast<const quat *>(library->Rotations(generated.get())), keys * joints}, {reinterpret_cast<const vec3 *>(library->RootPositions(generated.get())), keys}, parents, rest);
    if (!motion) return false;
    const uint32_t counts[]{uint32_t(motion->Bones.size()), uint32_t(keys)};
    return WriteRuns(file, std::array{std::as_bytes(std::span<const uint32_t>{counts}), std::as_bytes(std::span{motion->Bones}), std::as_bytes(std::span{motion->Rotations}), std::as_bytes(std::span{motion->Positions})});
}
} // namespace ml
