// Round-trip limits (tests/RoundtripTest.cpp)
// Export KHR_mesh_quantization attributes as FLOAT and EXT_meshopt_compression buffers as uncompressed data.
// EXT_mesh_gpu_instancing retains only TRS and KHR_animation_pointer requires a supported target.
// KHR_draco_mesh_compression requires an uncompressed alternative.

#pragma once

#include "gltf/SourceAssets.h"
#include "gpu/MaterialPattern.h"

#include <expected>
#include <filesystem>
#include <span>

namespace fastgltf {
class Asset;
} // namespace fastgltf
namespace ml {
struct MaterialImages;
struct Motion;
struct Rig;
} // namespace ml
namespace graph {
struct BakedMaterial;
} // namespace graph
// Distinguishes topology entities that share a source mesh.
enum class MeshKind : uint8_t {
    Triangles,
    Lines,
    Points
};

// Imported objects, stubs and bones preserve source order and hierarchy independently of runtime parents.
// Armatures use an empty Index.
struct GltfNode {
    std::optional<uint32_t> Index, Parent, Sibling, Camera, Light;
    // Retains a source matrix while runtime state uses TRS.
    std::optional<mat4> Matrix;
    // Store names only when runtime names differ.
    std::string Name, CameraName, LightName;
    // Omit synthesized names on save.
    bool EmptyName{};
};

// Source order of a scene, physics material, collision filter, or joint description.
struct SourceIndex {
    uint32_t Value{};
};

// Retains per-primitive source layout after CreateMesh flattens primitives.
struct MeshSourceLayout {
    std::vector<uint32_t> AttributeFlags;
    std::vector<uint8_t> HasSourceIndices;
    // Target-major tangent deltas omitted from MorphTargetVertex.
    std::vector<vec3> MorphTangentDeltas;
    uint32_t Index{};
    MeshKind Kind{MeshKind::Triangles};
    std::string Name;
};

namespace gltf {
// A source layout's flags record each TEXCOORD set below 29 after the fixed attributes.
constexpr uint32_t TexcoordBit(uint32_t set) { return set < 29u ? 8u << set : 0u; }
struct LoadError {
    std::string Message;
    bool UnsupportedExtensions{false};
};

struct LoadResult {
    state::Entity FirstCameraObject{state::Null};
    bool ImportedAnimation{false};
};

enum class BakeStorage { None,
                         Uniform,
                         Texture };
BakeStorage StorageOf(PbrInput);
// Return a conflict if another input needs its own texture in a shared computed slot.
std::optional<std::string> BakeConflict(const state::Registry &, state::Entity material, std::span<const PbrInput> computed);

struct SaveOptions {
    // Reuse materials and textures across meshes with identical baked inputs.
    std::span<const graph::BakedMaterial> Baked{};
    std::vector<std::string> *Warnings{};
};

// A failed load preserves the scene.
// The default roots join the current scene and other scenes remain separate.
std::expected<LoadResult, LoadError> LoadGltf(const std::filesystem::path &, state::Registry &);
std::expected<void, std::string> SaveGltf(const std::filesystem::path &, state::Registry &, SaveOptions = {});

// Parses with import extensions, loads external buffers, and decodes meshopt buffer views.
std::expected<fastgltf::Asset, LoadError> ParseGltfAsset(const std::filesystem::path &);

// None when the first material lacks an embedded base color or metallic-roughness image.
std::optional<ml::MaterialImages> ReadMaterialImages(const std::filesystem::path &);
// From the first skin and the first mesh, as the rigging library writes them.
std::optional<ml::Rig> ReadRig(const std::filesystem::path &);
// From the first animation on the joints of the first skin.
std::optional<ml::Motion> ReadMotion(const std::filesystem::path &);

// Return source scenes first in source order with ties by entity index.
std::vector<state::Entity> OrderedScenes(const state::Registry &);

// UI categories use fastgltf::Category bits.
constexpr uint32_t ExtrasCameras = 1u << 7, ExtrasMeshes = 1u << 9, ExtrasNodes = 1u << 11, ExtrasLights = 1u << 18;
std::optional<std::string_view> GetExtras(const SourceAssets &, uint32_t category, uint32_t source_index);
} // namespace gltf
