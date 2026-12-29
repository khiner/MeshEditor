#include "File.h"
#include "MeshWalk.h"
#include "Paths.h"
#include "RunSuites.h"
#include "TestGpu.h"
#include "TestPaths.h"
#include "action/Errors.h"
#include "audio/ModalModelFile.h"
#include "audio/RealImpact.h"
#include "editor/Engine.h"
#include "npy.h"
#include "project/Assets.h"
#include "project/ProjectActions.h"
#include <barrier>
#include <future>
#ifdef SURFACE_AUDIO
#include "audio/surface/SurfaceAudio.h"
#endif
#include "armature/Armature.h"
#include "armature/ArmatureComponents.h"
#include "audio/AudioSystem.h"
#include "gltf/AnimationPointers.h"
#include "gltf/GltfScene.h"
#include "graph/Graph.h"
#include "graph/MaterialGraphs.h"
#include "mesh/MeshComponents.h"
#include "render/GpuBuffers.h"
#include "render/MaterialComponents.h"
#include "render/MaterialTextureSchema.h"
#include "render/ObjectGeometry.h"
#include "render/Textures.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "snapshot/SnapshotRegistration.h"
#include "usd/Geom.h"
#include "usd/Kept.h"
#include "usd/Package.h"

#include "numeric/FastGltf.h"
#include <simdjson.h>

namespace {
namespace fs = std::filesystem;

std::vector<fs::path> CollectGltfSamples(const fs::path &root) {
    std::vector<fs::path> out;
    if (!fs::exists(root)) return out;
    for (const auto &entry : fs::directory_iterator{root}) {
        if (!entry.is_directory()) continue;
        std::vector<fs::path> search_dirs;
        for (const auto &sub : fs::directory_iterator{entry.path()}) {
            if (sub.is_directory() && sub.path().filename().string().starts_with("glTF")) {
                search_dirs.emplace_back(sub.path());
            }
        }
        if (search_dirs.empty()) search_dirs.emplace_back(entry.path());
        for (const auto &search : search_dirs) {
            for (const auto &child : fs::directory_iterator{search}) {
                if (child.is_regular_file() && child.path().extension() == ".gltf") {
                    out.emplace_back(child.path());
                }
            }
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

// Copy sibling files with the asset to isolate edits to external references.
fs::path StageSample(const fs::path &sample_gltf, const fs::path &dir) {
    fs::create_directories(dir);
    for (const auto &entry : fs::directory_iterator{sample_gltf.parent_path()}) {
        fs::copy_file(entry.path(), dir / entry.path().filename(), fs::copy_options::overwrite_existing);
    }
    return dir / sample_gltf.filename();
}

constexpr std::string_view GltfAndCrate[]{".gltf", ".usdc"};
constexpr std::string_view EveryFormat[]{".gltf", ".usda", ".usdc", ".usdz"};
constexpr std::string_view UsdFormats[]{".usda", ".usdc", ".usdz"};

struct SampleRoot {
    std::string_view Path;
    std::span<const std::string_view> Formats;
};
constexpr SampleRoot SampleRoots[]{
    {"external/glTF-Sample-Assets/Models", GltfAndCrate},
    {"external/glTF_Physics/samples", GltfAndCrate},
    {"tests/fixtures", EveryFormat},
    {"glTF_PhysicalAudio", EveryFormat},
};

fs::path SamplePath(std::string_view relative_to_repo_root) { return fs::path{MESHEDITOR_SOURCE_DIR} / relative_to_repo_root; }

// Exact patterns match one JSON path, while subtree patterns include descendants.
struct Exception {
    std::string_view Pattern;
    std::string_view Why;
};

constexpr Exception SubtreeExceptions[]{
    {"buffers", "re-packed into a single buffer on export"},
    {"bufferViews", "bufferView layout and order depend on our emission order"},
    {"accessors", "accessor order depends on our emission choices; position-indexed JSON compare can't tell semantically equivalent accessors apart (semantic shape is verified indirectly via mesh/primitive/animation references)"},

    {"extensionsUsed", "extensionsUsed is computed from what we re-emit; membership/order diverges when extension data isn't fully re-emitted"},
    {"extensions.KHR_xmp_json_ld", "not imported"},
    {"extensions.KHR_xmp", "not imported"},
    {"materials[*].extensions.KHR_materials_scatter", "not imported"},
    {"materials[*].extensions.KHR_materials_retroreflection", "not imported"},

    {"animations[*].channels", "channels are re-emitted in scene entity order, so their positions and sampler indices differ from the source"},
    {"animations[*].samplers", "samplers follow the re-emitted channel order"},

    {"extensions.KHR_lights_punctual.lights", "per-node SceneLight components aren't deduped on save"},
    {"extensions.KHR_audio_rigid_bodies", "acoustic surfaces and modal models are re-emitted in scene entity order, with their defaults written"},
    {"nodes[*].extensions.KHR_audio_rigid_bodies", "a node's surface and model indices follow the re-emitted order, and its default gain is written"},
};

constexpr Exception ExactExceptions[]{
    {"scene", "default scene index 0 omitted"},
    {"meshes[*].primitives[*].attributes._MESHEDITOR_SHARPNESS", "MeshEditor's shading of a mesh of triangles"},
    {"meshes[*].primitives[*].attributes._MESHEDITOR_NORMAL_OFFSET", "MeshEditor's custom normals of a mesh of triangles"},
    {"animations", "empty animations array omitted"},
    {"samplers[*].wrapS", "default 10497 (REPEAT) omitted"},
    {"samplers[*].wrapT", "default 10497 (REPEAT) omitted"},
    {"animations[*].samplers[*].interpolation", "default 'LINEAR' omitted"},
    {"materials[*].emissiveFactor", "default [0,0,0] omitted"},
    {"materials[*].alphaMode", "default 'OPAQUE' omitted"},
    {"materials[*].alphaCutoff", "default 0.5 omitted (emitted by source when alphaMode is MASK)"},
    {"materials[*].doubleSided", "default false omitted"},
    {"materials[*].pbrMetallicRoughness.baseColorFactor", "default [1,1,1,1] omitted"},
    {"materials[*].pbrMetallicRoughness.metallicFactor", "default 1.0 omitted"},
    {"materials[*].pbrMetallicRoughness.roughnessFactor", "default 1.0 omitted"},
    {"materials[*].pbrMetallicRoughness.baseColorTexture.texCoord", "default 0 omitted"},
    {"materials[*].pbrMetallicRoughness.metallicRoughnessTexture.texCoord", "default 0 omitted"},
    {"materials[*].normalTexture.texCoord", "default 0 omitted"},
    {"materials[*].occlusionTexture.texCoord", "default 0 omitted"},
    {"materials[*].emissiveTexture.texCoord", "default 0 omitted"},
    {"materials[*].extensions.KHR_materials_volume.thicknessTexture.texCoord", "default 0 omitted"},
    {"materials[*].extensions.KHR_materials_clearcoat.clearcoatTexture.texCoord", "default 0 omitted"},
    {"materials[*].extensions.KHR_materials_iridescence.iridescenceThicknessMaximum", "default 400 omitted"},
    {"materials[*].pbrMetallicRoughness.baseColorTexture.extensions.KHR_texture_transform.offset", "default [0,0] offset omitted"},
    {"materials[*].pbrMetallicRoughness.metallicRoughnessTexture.extensions.KHR_texture_transform.offset", "default [0,0] offset omitted"},
    {"materials[*].pbrMetallicRoughness.metallicRoughnessTexture.extensions.KHR_texture_transform.scale", "default [1,1] scale omitted"},
    {"materials[*].pbrMetallicRoughness.metallicRoughnessTexture.extensions.KHR_texture_transform.rotation", "default 0 rotation omitted"},
    {"materials[*].normalTexture.extensions.KHR_texture_transform.offset", "default [0,0] offset omitted"},
    {"materials[*].normalTexture.extensions.KHR_texture_transform.rotation", "default 0 rotation omitted"},
    {"materials[*].occlusionTexture.extensions.KHR_texture_transform.offset", "default [0,0] offset omitted"},
    {"materials[*].occlusionTexture.extensions.KHR_texture_transform.scale", "default [1,1] scale omitted"},
    {"materials[*].occlusionTexture.extensions.KHR_texture_transform.rotation", "default 0 rotation omitted"},
    {"materials[*].extensions.KHR_materials_volume.thicknessTexture.extensions.KHR_texture_transform.offset", "default [0,0] offset omitted"},
    {"materials[*].extensions.KHR_materials_diffuse_transmission.diffuseTransmissionColorFactor", "default [1,1,1] omitted"},
    {"materials[*].extensions.KHR_materials_anisotropy.anisotropyRotation", "default 0.0 omitted"},
    {"materials[*].extensions.KHR_materials_anisotropy.anisotropyStrength", "default 0.0 omitted"},
    {"materials[*].extensions.KHR_materials_specular.specularFactor", "default 1.0 omitted"},
    {"materials[*].extensions.KHR_materials_specular.specularColorFactor", "default [1,1,1] omitted"},
    {"materials[*].extensions.KHR_materials_sheen.sheenColorFactor", "default [0,0,0] omitted"},
    {"materials[*].extensions.KHR_materials_sheen.sheenRoughnessFactor", "default 0.0 omitted"},
    {"materials[*].extensions.KHR_materials_clearcoat.clearcoatFactor", "default 0.0 omitted"},
    {"materials[*].extensions.KHR_materials_clearcoat.clearcoatRoughnessFactor", "default 0.0 omitted"},
    {"materials[*].extensions.KHR_materials_transmission.transmissionFactor", "default 0.0 omitted"},
    {"materials[*].extensions.KHR_materials_iridescence.iridescenceFactor", "default 0.0 omitted"},
    {"materials[*].extensions.KHR_materials_iridescence.iridescenceIor", "default 1.3 omitted"},
    {"materials[*].extensions.KHR_materials_volume.thicknessFactor", "default 0.0 omitted"},
    {"materials[*].extensions.KHR_materials_volume.attenuationColor", "default [1,1,1] omitted"},
    {"materials[*].extensions.KHR_materials_volume.attenuationDistance", "default infinity omitted"},
    {"extensions.KHR_lights_punctual.lights[*].color", "default [1,1,1] omitted"},
    {"extensions.KHR_lights_punctual.lights[*].intensity", "default 1.0 omitted"},
    {"extensions.EXT_lights_image_based.lights[*].intensity", "default 1.0 omitted"},
    {"nodes[*].extensions.KHR_physics_rigid_bodies.collider.geometry.convexHull", "default false omitted"},
    {"nodes[*].extensions.KHR_physics_rigid_bodies.motion.centerOfMass", "default [0,0,0] omitted"},
    {"nodes[*].extensions.KHR_physics_rigid_bodies.motion.inertiaOrientation", "default [0,0,0,1] written"},
    {"images[*].mimeType", "omitted for an image written as a file, whose extension gives its type"},
    {"nodes[*].extensions.KHR_node_visibility", "default true omitted unless targeted by animation"},
    {"meshes[*].primitives[*].mode", "default 4 (triangles) omitted"},
    {"meshes[*].primitives[*].extensions.KHR_gaussian_splatting.projection", "default 'perspective' omitted"},
    {"meshes[*].primitives[*].extensions.KHR_gaussian_splatting.sortingMethod", "default 'cameraDistance' omitted"},
    {"nodes[*].translation", "default [0,0,0] omitted"},
    {"nodes[*].rotation", "default [0,0,0,1] omitted"},
    {"nodes[*].scale", "default [1,1,1] omitted"},
    {"asset.copyright", "empty source copyright string omitted by fastgltf's writer"},
    {"asset.generator", "fastgltf's writer names itself when the source asset held no generator"},
    {"extensions", "empty root-level extensions block omitted by fastgltf's writer (source emits `\"extensions\":{}`)"},
    {"materials[*].extensions", "empty material-level extensions block omitted"},
    {"nodes[*].extensions", "empty per-node extensions block omitted"},

    {"materials[*].normalTexture.scale", "fastgltf always emits scale on NormalTextureInfo"},
    {"materials[*].occlusionTexture.strength", "fastgltf always emits strength on OcclusionTextureInfo"},
    {"materials[*].extensions.KHR_materials_clearcoat.clearcoatNormalTexture.scale", "fastgltf always emits scale on NormalTextureInfo"},
    {"extensions.KHR_physics_rigid_bodies.physicsMaterials[*].frictionCombine", "always-emitted even when equal to default 'average'"},
    {"extensions.KHR_physics_rigid_bodies.physicsMaterials[*].restitutionCombine", "always-emitted even when equal to default 'average'"},
    {"extensions.KHR_physics_rigid_bodies.physicsJoints[*].limits[*].damping", "always-emitted even when 0.0"},
    {"extensions.KHR_physics_rigid_bodies.physicsJoints[*].drives[*].maxForce", "always-emitted even when float::max ('no limit')"},
    {"materials[*].pbrMetallicRoughness", "emitted even for extension-only / specular-glossiness materials"},

    {"images[*].bufferView", "bufferView index depends on emission order"},
    {"meshes[*].primitives[*].indices", "strip/fan/loop primitive modes are unfolded to list mode on save; source Points with indices lose them"},

    {"meshes[*].extensions", "mesh-level extensions (e.g. KHR_xmp_json_ld) not re-emitted"},
    {"scenes[*].extensions", "scene-level extensions not re-emitted"},
    {"nodes[*].extensions.KHR_lights_punctual.light", "renumbered to match the un-deduped lights table"},
};

template<typename C> state::Entity NodeWith(state::Registry &r) {
    for (auto e : r.view<const C>()) return e;
    return state::Null;
}

std::string NormalizePath(std::string_view path) {
    std::string out;
    out.reserve(path.size());
    for (size_t i = 0; i < path.size();) {
        if (path[i] == '[') {
            const auto end = path.find(']', i);
            if (end == std::string_view::npos) {
                out.append(path.substr(i));
                break;
            }
            out.append("[*]");
            i = end + 1;
        } else {
            out.push_back(path[i++]);
        }
    }
    return out;
}

bool SubtreeMatches(std::string_view normalized_path, std::string_view pattern) {
    if (!normalized_path.starts_with(pattern)) return false;
    if (normalized_path.size() == pattern.size()) return true;
    const char next = normalized_path[pattern.size()];
    return next == '.' || next == '[';
}

bool IsExpectedDivergence(std::string_view path) {
    const auto norm = NormalizePath(path);
    return std::ranges::any_of(ExactExceptions, [norm](const auto &ex) { return norm == ex.Pattern; }) ||
        std::ranges::any_of(SubtreeExceptions, [norm](const auto &ex) { return SubtreeMatches(norm, ex.Pattern); });
}

struct Diff {
    std::string Path, Message;
};

// Numbers match within the error of JSON conversion and of source values truncated to three or four significant digits.
constexpr double AbsEps = 1e-6;
constexpr double RelEps = 1e-3;

bool NumberEq(double a, double b) {
    if (a == b) return true;
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) == std::isnan(b);
    const double diff = std::abs(a - b), scale = std::max({1.0, std::abs(a), std::abs(b)});
    return diff <= AbsEps || diff <= RelEps * scale;
}

template<typename V> bool VecEq(const V &a, const V &b) {
    for (size_t i = 0; i < V::ComponentCount; ++i) {
        if (!NumberEq(a[i], b[i])) return false;
    }
    return true;
}

using ElType = simdjson::dom::element_type;

bool IsNumber(ElType t) {
    return t == ElType::INT64 || t == ElType::UINT64 || t == ElType::DOUBLE;
}

double AsNumber(simdjson::dom::element e) {
    switch (e.type()) {
        case ElType::INT64: return double(int64_t(e));
        case ElType::UINT64: return double(uint64_t(e));
        case ElType::DOUBLE: return double(e);
        default: return std::nan("");
    }
}

std::string_view TypeName(ElType t) {
    switch (t) {
        case ElType::OBJECT: return "object";
        case ElType::ARRAY: return "array";
        case ElType::STRING: return "string";
        case ElType::INT64: return "int64";
        case ElType::UINT64: return "uint64";
        case ElType::DOUBLE: return "double";
        case ElType::BOOL: return "bool";
        case ElType::BIGINT: return "bigint";
        case ElType::NULL_VALUE: return "null";
    }
    return "?";
}

std::string JoinKey(std::string_view path, std::string_view key) { return path.empty() ? std::string{key} : std::format("{}.{}", path, key); }
std::string JoinIndex(std::string_view path, size_t i) { return std::format("{}[{}]", path, i); }

// Compare accessor data independently of emission order.
bool MatchesAnyChildOf(std::string_view norm, std::string_view prefix) {
    if (!norm.starts_with(prefix)) return false;
    const auto rest = norm.substr(prefix.size());
    return !rest.empty() && !rest.contains('.') && !rest.contains('[');
}

bool IsMeshGeometryRefPath(std::string_view norm) {
    return norm == "meshes[*].primitives[*].indices" ||
        MatchesAnyChildOf(norm, "meshes[*].primitives[*].attributes.") ||
        MatchesAnyChildOf(norm, "meshes[*].primitives[*].targets[*].");
}

bool IsShapeAccessorRefPath(std::string_view norm) {
    constexpr std::string_view ModalModel{"extensions.KHR_audio_rigid_bodies.modalModels[*]."};
    return norm == "skins[*].inverseBindMatrices" ||
        norm == "animations[*].samplers[*].input" ||
        norm == "animations[*].samplers[*].output" ||
        MatchesAnyChildOf(norm, "nodes[*].extensions.EXT_mesh_gpu_instancing.attributes.") ||
        (norm.starts_with(ModalModel) && std::ranges::contains(std::array<std::string_view, 5>{"frequencies", "decayRates", "positions", "shapes", "indices"}, norm.substr(ModalModel.size()))) ||
        norm == "extensions.KHR_audio_rigid_bodies.acousticSurfaces[*].profile";
}

std::optional<simdjson::dom::element> ResolveAccessor(simdjson::dom::element root, size_t index) {
    simdjson::dom::array accessors;
    if (root["accessors"].get_array().get(accessors) != simdjson::SUCCESS) return std::nullopt;
    if (index >= accessors.size()) return std::nullopt;
    return accessors.at(index);
}

// Indices widen to uint32, joints narrow to uint16, and quantized attributes decode to float.
void CompareAccessorShape(simdjson::dom::element src, simdjson::dom::element out, std::string_view ref_path, std::vector<Diff> &diffs) {
    std::string_view src_type, out_type;
    const bool src_has_type = src["type"].get_string().get(src_type) == simdjson::SUCCESS;
    const bool out_has_type = out["type"].get_string().get(out_type) == simdjson::SUCCESS;
    if (src_has_type && out_has_type && src_type != out_type) {
        diffs.emplace_back(std::string(ref_path), std::format("accessor type \"{}\" vs \"{}\"", src_type, out_type));
    }

    uint64_t src_cnt = 0, out_cnt = 0;
    const bool src_has_cnt = src["count"].get_uint64().get(src_cnt) == simdjson::SUCCESS;
    const bool out_has_cnt = out["count"].get_uint64().get(out_cnt) == simdjson::SUCCESS;
    if (src_has_cnt && out_has_cnt && src_cnt != out_cnt) {
        diffs.emplace_back(std::string(ref_path), std::format("accessor count {} vs {}", src_cnt, out_cnt));
    }
}

template<typename T>
std::vector<T> DecodeAccessor(const fastgltf::Asset &asset, size_t accessor_index) {
    const auto &accessor = asset.accessors[accessor_index];
    std::vector<T> out(accessor.count);
    fastgltf::copyFromAccessor<T>(asset, accessor, out.data());
    return out;
}

bool IsTrianglePrimitive(fastgltf::PrimitiveType t) {
    return t == fastgltf::PrimitiveType::Triangles || t == fastgltf::PrimitiveType::TriangleStrip || t == fastgltf::PrimitiveType::TriangleFan;
}

// Expand strips and fans in importer triangulation order.
std::vector<uint32_t> CornerIndices(const fastgltf::Asset &asset, const fastgltf::Primitive &prim, size_t vertex_count) {
    std::vector<uint32_t> indices;
    if (prim.indicesAccessor) {
        indices = DecodeAccessor<uint32_t>(asset, *prim.indicesAccessor);
    } else {
        indices.resize(vertex_count);
        std::iota(indices.begin(), indices.end(), 0u);
    }
    std::vector<uint32_t> corners;
    if (indices.size() < 3) return corners;
    if (prim.type == fastgltf::PrimitiveType::TriangleStrip) {
        for (uint32_t i = 0; i + 2 < indices.size(); ++i) {
            if (i % 2 == 0) corners.insert(corners.end(), {indices[i], indices[i + 1], indices[i + 2]});
            else corners.insert(corners.end(), {indices[i + 1], indices[i], indices[i + 2]});
        }
    } else if (prim.type == fastgltf::PrimitiveType::TriangleFan) {
        for (uint32_t i = 1; i + 1 < indices.size(); ++i) corners.insert(corners.end(), {indices[0], indices[i], indices[i + 1]});
    } else {
        for (uint32_t i = 0; i + 2 < indices.size(); i += 3) corners.insert(corners.end(), {indices[i], indices[i + 1], indices[i + 2]});
    }
    return corners;
}

// Allow rounding when export recomputes flat normals from positions.
bool DirectionEq(vec3 a, vec3 b) {
    const auto la = numeric::Length(a), lb = numeric::Length(b);
    if (la < 1e-6f || lb < 1e-6f) return VecEq(a, b);
    constexpr float CosTol = 0.999998f; // ~2 milliradians
    return numeric::Dot(a / la, b / lb) >= CosTol;
}

// Sort nonzero influences across all JOINTS and WEIGHTS sets by joint.
std::vector<std::vector<std::pair<uint32_t, float>>> Influences(const fastgltf::Asset &asset, const fastgltf::Primitive &primitive) {
    std::vector<std::vector<std::pair<uint32_t, float>>> out;
    for (uint32_t set = 0;; ++set) {
        const auto j = primitive.findAttribute(std::format("JOINTS_{}", set)), w = primitive.findAttribute(std::format("WEIGHTS_{}", set));
        if (j == primitive.attributes.end() || w == primitive.attributes.end()) break;
        const auto joints = DecodeAccessor<uvec4>(asset, j->accessorIndex);
        const auto weights = DecodeAccessor<vec4>(asset, w->accessorIndex);
        out.resize(std::max(out.size(), std::min(joints.size(), weights.size())));
        for (size_t v = 0; v < out.size() && v < joints.size() && v < weights.size(); ++v) {
            for (uint32_t k = 0; k < 4; ++k) {
                if (weights[v][k] > 1e-6f) out[v].emplace_back(joints[v][k], weights[v][k]);
            }
        }
    }
    for (auto &influences : out) std::ranges::sort(influences);
    return out;
}

bool InfluencesEq(const std::vector<std::pair<uint32_t, float>> &a, const std::vector<std::pair<uint32_t, float>> &b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].first != b[i].first || !NumberEq(a[i].second, b[i].second)) return false;
    }
    return true;
}

template<typename T>
void CompareCornerValues(
    const std::vector<T> &a, const std::vector<T> &b,
    std::span<const uint32_t> corners_a, std::span<const uint32_t> corners_b,
    std::string_view path, auto &&eq, std::vector<Diff> &out
) {
    for (size_t k = 0; k < corners_a.size(); ++k) {
        const auto ia = corners_a[k], ib = corners_b[k];
        if (ia >= a.size() || ib >= b.size()) {
            out.emplace_back(std::string{path}, std::format("corner {} references out-of-range vertex", k));
            return;
        }
        if (!eq(a[ia], b[ib])) {
            out.emplace_back(std::string{path}, std::format("value diverged at corner {}", k));
            return;
        }
    }
}

// COLOR_n decodes to vec4, and the importer pads VEC3 with w = 1.
std::vector<vec4> DecodeColorAccessor(const fastgltf::Asset &asset, size_t accessor_index) {
    if (asset.accessors[accessor_index].type == fastgltf::AccessorType::Vec3) {
        const auto rgb = DecodeAccessor<vec3>(asset, accessor_index);
        std::vector<vec4> out;
        out.reserve(rgb.size());
        for (const auto &c : rgb) out.emplace_back(c, 1.f);
        return out;
    }
    return DecodeAccessor<vec4>(asset, accessor_index);
}

std::vector<vec4> DecodeCustomAccessor(const fastgltf::Asset &asset, size_t accessor_index) {
    const auto pad = [](const auto &values, auto &&widen) {
        std::vector<vec4> out;
        out.reserve(values.size());
        for (const auto &value : values) out.push_back(widen(value));
        return out;
    };
    switch (asset.accessors[accessor_index].type) {
        case fastgltf::AccessorType::Scalar: return pad(DecodeAccessor<float>(asset, accessor_index), [](float v) { return vec4{v, 0.f, 0.f, 0.f}; });
        case fastgltf::AccessorType::Vec2: return pad(DecodeAccessor<vec2>(asset, accessor_index), [](vec2 v) { return vec4{v.x, v.y, 0.f, 0.f}; });
        case fastgltf::AccessorType::Vec3: return pad(DecodeAccessor<vec3>(asset, accessor_index), [](vec3 v) { return vec4{v, 0.f}; });
        case fastgltf::AccessorType::Vec4: return DecodeAccessor<vec4>(asset, accessor_index);
        default: return {};
    }
}

void CompareGeometryAttr(
    const fastgltf::Asset &a, const fastgltf::Asset &b,
    size_t acc_a, size_t acc_b, std::string_view name, bool morph_delta,
    std::span<const uint32_t> corners_a, std::span<const uint32_t> corners_b,
    std::string_view path, std::vector<Diff> &out
) {
    const auto compare = [&](auto &&decode, auto &&eq) {
        CompareCornerValues(decode(a, acc_a), decode(b, acc_b), corners_a, corners_b, path, eq, out);
    };
    if (morph_delta) {
        // POSITION, NORMAL and TANGENT target deltas are all VEC3 and pass through import untouched.
        if (name == "POSITION" || name == "NORMAL" || name == "TANGENT") compare(DecodeAccessor<vec3>, VecEq<vec3>);
    } else if (name == "POSITION") {
        compare(DecodeAccessor<vec3>, VecEq<vec3>);
    } else if (name == "NORMAL") {
        compare(DecodeAccessor<vec3>, DirectionEq);
    } else if (name == "TANGENT") {
        compare(DecodeAccessor<vec4>, [](vec4 x, vec4 y) { return DirectionEq(vec3{x}, vec3{y}) && NumberEq(x.w, y.w); });
    } else if (name.starts_with("COLOR_")) {
        compare(DecodeColorAccessor, VecEq<vec4>);
    } else if (name.starts_with("TEXCOORD_")) {
        compare(DecodeAccessor<vec2>, VecEq<vec2>);
    } else if (name.starts_with('_')) {
        compare(DecodeCustomAccessor, VecEq<vec4>);
    }
}

void ComparePrimitiveGeometry(
    const fastgltf::Asset &a, const fastgltf::Asset &b,
    const fastgltf::Primitive &pa, const fastgltf::Primitive &pb,
    std::string_view path, std::vector<Diff> &out
) {
    if (!IsTrianglePrimitive(pa.type) || !IsTrianglePrimitive(pb.type)) return;
    const auto pos_a = pa.findAttribute("POSITION");
    const auto pos_b = pb.findAttribute("POSITION");
    if (pos_a == pa.attributes.end() || pos_b == pb.attributes.end()) return;

    const auto corners_a = CornerIndices(a, pa, a.accessors[pos_a->accessorIndex].count);
    const auto corners_b = CornerIndices(b, pb, b.accessors[pos_b->accessorIndex].count);
    if (corners_a.size() != corners_b.size()) {
        out.emplace_back(std::string{path}, std::format("corner count {} vs {}", corners_a.size(), corners_b.size()));
        return;
    }
    if (corners_a.empty()) return;

    for (const auto &attr : pa.attributes) {
        const std::string_view name{attr.name};
        const auto battr = pb.findAttribute(name);
        if (battr == pb.attributes.end()) continue;
        CompareGeometryAttr(a, b, attr.accessorIndex, battr->accessorIndex, name, false, corners_a, corners_b, std::format("{}.attributes.{}", path, name), out);
    }

    if (pa.findAttribute("JOINTS_0") != pa.attributes.end() && pb.findAttribute("JOINTS_0") != pb.attributes.end()) {
        CompareCornerValues(Influences(a, pa), Influences(b, pb), corners_a, corners_b, std::format("{}.attributes.JOINTS", path), InfluencesEq, out);
    }

    const auto target_count = std::min(pa.targets.size(), pb.targets.size());
    for (size_t t = 0; t < target_count; ++t) {
        for (const auto &attr : pa.targets[t]) {
            const std::string_view name{attr.name};
            const auto battr = pb.findTargetAttribute(t, name);
            if (battr == pb.targets[t].end()) continue;
            CompareGeometryAttr(a, b, attr.accessorIndex, battr->accessorIndex, name, true, corners_a, corners_b, std::format("{}.targets[{}].{}", path, t, name), out);
        }
    }
}

void CompareMeshGeometry(const fastgltf::Asset &a, const fastgltf::Asset &b, std::vector<Diff> &out) {
    const auto mesh_count = std::min(a.meshes.size(), b.meshes.size());
    for (size_t mi = 0; mi < mesh_count; ++mi) {
        const auto prim_count = std::min(a.meshes[mi].primitives.size(), b.meshes[mi].primitives.size());
        for (size_t pi = 0; pi < prim_count; ++pi) {
            ComparePrimitiveGeometry(
                a, b, a.meshes[mi].primitives[pi], b.meshes[mi].primitives[pi],
                std::format("meshes[{}].primitives[{}]", mi, pi), out
            );
        }
    }
}

std::optional<std::vector<double>> NumberArray(simdjson::dom::array arr) {
    std::vector<double> out;
    for (auto e : arr) {
        if (!IsNumber(e.type())) return std::nullopt;
        out.emplace_back(AsNumber(e));
    }
    return out;
}

// q and -q match, since matrix decomposition does not preserve quaternion sign.
bool QuaternionsEqual(simdjson::dom::array a, simdjson::dom::array b) {
    const auto va = NumberArray(a), vb = NumberArray(b);
    if (!va || !vb || va->size() != 4 || vb->size() != 4) return false;
    const auto eq_signed = [&](double sign) {
        for (size_t i = 0; i < 4; ++i) {
            if (!NumberEq((*va)[i], sign * (*vb)[i])) return false;
        }
        return true;
    };
    return eq_signed(1.0) || eq_signed(-1.0);
}

// glTF `scene.nodes` is an unordered set, so the root indices compare as a multiset.
bool SameNumberMultiset(simdjson::dom::array a, simdjson::dom::array b) {
    auto va = NumberArray(a), vb = NumberArray(b);
    if (!va || !vb || va->size() != vb->size()) return false;
    std::ranges::sort(*va);
    std::ranges::sort(*vb);
    return va == vb;
}

void CompareJson(simdjson::dom::element a, simdjson::dom::element b, std::string_view path, std::vector<Diff> &out, simdjson::dom::element root_a, simdjson::dom::element root_b) {
    const auto ta = a.type(), tb = b.type();
    if (IsNumber(ta) && IsNumber(tb)) {
        const auto norm = NormalizePath(path);
        if (IsMeshGeometryRefPath(norm)) return;
        if (IsShapeAccessorRefPath(norm)) {
            const auto src_acc = ResolveAccessor(root_a, size_t(AsNumber(a)));
            const auto out_acc = ResolveAccessor(root_b, size_t(AsNumber(b)));
            if (!src_acc || !out_acc) out.emplace_back(std::string(path), "accessor reference out of range");
            else CompareAccessorShape(*src_acc, *out_acc, path, out);
            return;
        }
        if (!NumberEq(AsNumber(a), AsNumber(b))) out.emplace_back(std::string(path), std::format("number {} vs {}", AsNumber(a), AsNumber(b)));
        return;
    }
    if (ta != tb) {
        out.emplace_back(std::string(path), std::format("type {} vs {}", TypeName(ta), TypeName(tb)));
        return;
    }
    if (ta == ElType::ARRAY && NormalizePath(path) == "nodes[*].rotation") {
        if (!QuaternionsEqual(a, b)) out.emplace_back(std::string(path), "quaternion mismatch");
        return;
    }
    if (ta == ElType::ARRAY && NormalizePath(path) == "scenes[*].nodes") {
        if (!SameNumberMultiset(a, b)) out.emplace_back(std::string(path), "scene root set mismatch");
        return;
    }
    switch (ta) {
        case ElType::OBJECT: {
            std::vector<std::pair<std::string_view, simdjson::dom::element>> va, vb;
            for (auto kv : simdjson::dom::object(a)) va.emplace_back(kv.key, kv.value);
            for (auto kv : simdjson::dom::object(b)) vb.emplace_back(kv.key, kv.value);
            const auto cmp = [](const auto &x, const auto &y) { return x.first < y.first; };
            std::sort(va.begin(), va.end(), cmp);
            std::sort(vb.begin(), vb.end(), cmp);
            size_t i = 0, j = 0;
            while (i < va.size() || j < vb.size()) {
                if (j >= vb.size() || (i < va.size() && va[i].first < vb[j].first)) {
                    out.emplace_back(JoinKey(path, va[i].first), "present in source only");
                    ++i;
                } else if (i >= va.size() || vb[j].first < va[i].first) {
                    out.emplace_back(JoinKey(path, vb[j].first), "present in roundtripped only");
                    ++j;
                } else {
                    CompareJson(va[i].second, vb[j].second, JoinKey(path, va[i].first), out, root_a, root_b);
                    ++i;
                    ++j;
                }
            }
            break;
        }
        case ElType::ARRAY: {
            simdjson::dom::array aa = a, bb = b;
            const auto asz = aa.size(), bsz = bb.size();
            if (asz != bsz) out.emplace_back(std::string(path), std::format("array size {} vs {}", asz, bsz));
            size_t i = 0;
            auto ia = aa.begin(), ib = bb.begin();
            while (ia != aa.end() && ib != bb.end()) {
                CompareJson(*ia, *ib, JoinIndex(path, i), out, root_a, root_b);
                ++ia;
                ++ib;
                ++i;
            }
            break;
        }
        case ElType::STRING: {
            const std::string_view sa = a, sb = b;
            if (sa != sb) out.emplace_back(std::string(path), std::format("string \"{}\" vs \"{}\"", sa, sb));
            break;
        }
        case ElType::BOOL: {
            const bool va = a, vb = b;
            if (va != vb) out.emplace_back(std::string(path), std::format("bool {} vs {}", va, vb));
            break;
        }
        case ElType::NULL_VALUE:
            break;
        default:
            break;
    }
}

size_t CompareGltfJson(const fs::path &a_path, const fs::path &b_path, std::string_view sample_name) {
    using namespace boost::ut;
    simdjson::dom::parser pa, pb;
    simdjson::dom::element ea, eb;
    const auto err_a = pa.load(a_path.string()).get(ea);
    const auto err_b = pb.load(b_path.string()).get(eb);
    expect(err_a == simdjson::SUCCESS) << "Parse A: " << simdjson::error_message(err_a);
    expect(err_b == simdjson::SUCCESS) << "Parse B: " << simdjson::error_message(err_b);
    if (err_a != simdjson::SUCCESS || err_b != simdjson::SUCCESS) return 0;

    std::vector<Diff> all_diffs;
    CompareJson(ea, eb, "", all_diffs, ea, eb);

    {
        const auto asset_a = gltf::ParseGltfAsset(a_path);
        const auto asset_b = gltf::ParseGltfAsset(b_path);
        if (asset_a && asset_b) {
            CompareMeshGeometry(*asset_a, *asset_b, all_diffs);
            // Material tracks on the same field with identical interpolation and key data are one editable channel.
            const auto channel_count = [&](const fastgltf::Animation &animation) {
                std::map<std::string_view, const fastgltf::AnimationSampler *> material_tracks;
                const auto same_accessor = [&](size_t x, size_t y) -> bool {
                    if (x == y) return true;
                    if (asset_a->accessors[x].type != asset_a->accessors[y].type) return false;
                    return std::ranges::equal(DecodeCustomAccessor(*asset_a, x), DecodeCustomAccessor(*asset_a, y));
                };
                size_t count = 0u;
                for (const auto &channel : animation.channels) {
                    const auto parsed = channel.path == fastgltf::AnimationPath::Pointer ? gltf::ParsePointer(channel.pointer) : std::nullopt;
                    if (parsed && parsed->Row->Space == gltf::PointerSpace::Material) {
                        const auto &track = animation.samplers[channel.samplerIndex];
                        const auto *previous = std::exchange(material_tracks[channel.pointer], &track);
                        if (previous != nullptr) {
                            if (track.interpolation == previous->interpolation && same_accessor(track.inputAccessor, previous->inputAccessor) && same_accessor(track.outputAccessor, previous->outputAccessor)) continue;
                        }
                    }
                    ++count;
                }
                return count;
            };
            if (asset_a->animations.size() == asset_b->animations.size()) {
                for (size_t i = 0; i < asset_a->animations.size(); ++i) {
                    const auto count_a = channel_count(asset_a->animations[i]), count_b = asset_b->animations[i].channels.size();
                    if (count_a != count_b) all_diffs.emplace_back(std::format("animationChannelCounts[{}]", i), std::format("{} vs {}", count_a, count_b));
                }
            }
            // External image URIs are relative to each exported document, so compare the referenced files.
            for (size_t i = 0; i < std::min(asset_a->images.size(), asset_b->images.size()); ++i) {
                const auto *uri_a = std::get_if<fastgltf::sources::URI>(&asset_a->images[i].data);
                const auto *uri_b = std::get_if<fastgltf::sources::URI>(&asset_b->images[i].data);
                if (!uri_a || !uri_b || !uri_a->uri->isLocalPath() || !uri_b->uri->isLocalPath()) continue;
                const auto ref_path = std::format("images[{}].uri", i);
                std::erase_if(all_diffs, [&](const auto &diff) { return diff.Path == ref_path; });
                const auto file_a = fs::weakly_canonical((fs::absolute(a_path).parent_path() / uri_a->uri->fspath()).lexically_normal());
                const auto file_b = fs::weakly_canonical((fs::absolute(b_path).parent_path() / uri_b->uri->fspath()).lexically_normal());
                if (file_a != file_b) all_diffs.emplace_back(ref_path, std::format("referenced file '{}' vs '{}'", file_a.string(), file_b.string()));
            }
        } else all_diffs.emplace_back("meshes", std::format("geometry parse failed: {}", !asset_a ? asset_a.error().Message : asset_b.error().Message));
    }

    std::vector<Diff> unexpected;
    size_t expected = 0;
    for (auto &d : all_diffs) {
        if (IsExpectedDivergence(d.Path)) ++expected;
        else unexpected.emplace_back(std::move(d));
    }
    if (!unexpected.empty()) {
        constexpr size_t MaxReport = 20;
        std::println(stderr, "  {} unexpected JSON diff(s) in {} ({} expected-divergence diff(s) filtered):", unexpected.size(), sample_name, expected);
        for (size_t i = 0; i < unexpected.size() && i < MaxReport; ++i) std::println(stderr, "    {}: {}", unexpected[i].Path, unexpected[i].Message);
        if (unexpected.size() > MaxReport) std::println(stderr, "    ... and {} more", unexpected.size() - MaxReport);
    }
    return unexpected.size();
}

void ForEachEntity(const state::Table &t, auto &&fn) {
    for (uint32_t p = 0; p < t.pages(); ++p)
        for (auto m = t.mask(p); m; m &= m - 1) fn(t.entity(p, std::countr_zero(m)));
}

void CompareRegistries(std::string_view name, state::Registry &a, state::Registry &b) {
    for (state::TypeId id = 0; id < state::SchemaSize; ++id) {
        const auto &source = a.Tables[id], &restored = b.Tables[id];
        if (source.empty() && restored.empty()) continue;
        size_t missing = 0, different = 0;
        ForEachEntity(source, [&](state::Entity e) {
            if (!restored.contains(e)) ++missing;
            else if (!snapshot::ComponentValuesEqual(id, source.value(e), restored.value(e)).value_or(true)) ++different;
        });
        const auto extra = restored.size() - (source.size() - missing);
        boost::ut::expect(!missing && !extra && !different)
            << name << (source.empty() ? restored.Name : source.Name) << "missing" << missing << "extra" << extra << "different" << different;
    }
}

const ModalModelData SampleModal{
    .Modes = {
        {
            .Freqs = {110.f, 275.5f},
            .T60s = {1.5f, 0.8f},
            .Shapes = {{{0.1f, 0.2f, -0.3f}, {0.02f, -0.11f, 0.4f}}, {{-0.2f, 0.15f, 0.25f}, {0.3f, 0.1f, -0.2f}}, {{0.05f, -0.3f, 0.12f}, {-0.4f, 0.22f, 0.07f}}},
            .Positions = {{0.f, 0.f, 0.f}, {0.4f, -0.2f, 0.1f}, {-0.1f, 0.5f, 0.3f}},
            .OriginalFundamentalFreq = 0.f,
        },
        {0, 1, 2},
        {0, 1, 2},
    },
    .Mass = {2.5, {0.1f, 0.2f, 0.3f}, {0.4f, 0.5f, 0.6f}, {1.f, 0.f, 0.f, 0.f}},
    .Tets = {{{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}}, {0, 1}},
    .Summary = {
        {
            .Eigenvalues = {4.7e5, 3.0e6},
            .Shapes = {{{0.1f, 0.2f, -0.3f}, {0.02f, -0.11f, 0.4f}}, {{-0.2f, 0.15f, 0.25f}, {0.3f, 0.1f, -0.2f}}, {{0.05f, -0.3f, 0.12f}, {-0.4f, 0.22f, 0.07f}}},
            .SolvedMaterial = materials::acoustic::Ceramic.Properties,
        },
        1,
        2,
        {0, 1, 2},
    },
};

struct SceneFixture : Engine {
    SceneFixture() : Engine{*TestGpu, false} {}
    void Check(bool ok) {
        boost::ut::expect(ok);
        if (ok) return;
        for (const auto &message : R.Resources.get<action::Errors>().Messages) std::println(stderr, "  project: {}", message);
        if (const auto error = P->History.TakeIntegrityError(); !error.empty()) std::println(stderr, "  history: {}", error);
    }
    std::vector<std::byte> SaveTo(const std::filesystem::path &dir) {
        Check(P->Begin(dir));
        Check(P->Save());
        auto image = P->History.MaterializeLive();
        Check(P->Close());
        return image;
    }
    std::vector<std::byte> LoadFrom(const std::filesystem::path &dir, std::span<const std::byte> workspace = {}) {
        Check(P->Open(dir));
        if (!workspace.empty()) snapshot::ApplyWorkspace(R, workspace);
        return P->History.MaterializeLive();
    }
};

bool Load(const fs::path &path, SceneFixture &fx) {
    const auto load = gltf::LoadGltf(path, fx.R);
    boost::ut::expect(load.has_value()) << "load failed:" << path.string() << (load ? "" : load.error().Message);
    return load.has_value();
}

bool Save(const fs::path &path, SceneFixture &fx) {
    const auto save = gltf::SaveGltf(path, fx.R);
    boost::ut::expect(save.has_value()) << "save failed:" << path.string() << (save ? "" : save.error());
    return save.has_value();
}

// Load into a fresh project document under dir and return whether loading succeeded.
bool LoadFile(SceneFixture &f, const fs::path &path, const fs::path &dir) {
    if (!f.P->Close() || !f.P->New(dir, true)) return false;
    ProcessComponentEvents(f.R);
    auto &messages = f.R.Resources.get<action::Errors>().Messages;
    messages.clear();
    action::io::Apply(f.R, action::io::Load{path});
    ProcessComponentEvents(f.R);
    return messages.empty();
}

struct Correspondence {
    std::map<state::Entity, state::Entity> Of, Back;
    std::vector<std::pair<state::Entity, state::Entity>> Unvisited;
    // Establish a new correspondence only when both entities are unmatched.
    bool Match(state::Entity a, state::Entity b) {
        if (a == state::Null || b == state::Null) return a == b;
        const auto of = Of.find(a);
        const auto back = Back.find(b);
        if (of != Of.end() || back != Back.end()) return of != Of.end() && of->second == b;
        Of.emplace(a, b);
        Back.emplace(b, a);
        Unvisited.emplace_back(a, b);
        return true;
    }
    bool Agrees(state::Entity a, state::Entity b) const {
        if (a == state::Null || b == state::Null) return a == b;
        const auto of = Of.find(a);
        return of != Of.end() ? of->second == b : !Back.contains(b);
    }
};

// Index only unique paths through named parents.
std::map<std::string, state::Entity> NamePaths(const state::Registry &r) {
    std::map<std::string, std::vector<state::Entity>> paths;
    for (const auto e : r.view<const Name>()) {
        std::string path = r.get<const Name>(e).Value;
        for (auto parent = ParentOrNull(r, e); parent != state::Null; parent = ParentOrNull(r, parent)) path = GetName(r, parent) + "/" + path;
        paths[path].push_back(e);
    }
    std::map<std::string, state::Entity> unique;
    for (const auto &[path, entities] : paths) {
        if (entities.size() == 1u) unique.emplace(path, entities.front());
    }
    return unique;
}

// Compare mesh contents by vertex ordinal including topology, materials, shading, corner attributes, loose edges and edge attributes.
// Include joint weights, morph deltas and default target weights.
struct MeshContent {
    std::vector<vec3> Positions;
    std::vector<std::vector<uint32_t>> Faces;
    std::vector<uint8_t> Flat, Sharp;
    std::vector<uint32_t> Primitives;
    std::vector<vec2> Offsets;
    std::vector<std::tuple<std::string, AttributeDomain, std::vector<uint8_t>>> Attributes;
    std::vector<std::pair<std::array<uint32_t, 2>, std::vector<uint8_t>>> LooseEdges;
    std::vector<uvec4> Joints;
    std::vector<vec4> Weights;
    std::vector<vec3> MorphDeltas; // Each target's position and normal delta
    std::vector<float> MorphWeights;
    std::vector<uint32_t> PointData;
    bool operator==(const MeshContent &) const = default;
};
MeshContent ContentOf(const state::Registry &r, uint32_t store_id) {
    MeshContent m;
    if (store_id == InvalidOffset) return m;
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &arenas = meshes.Arenas();
    const auto &record = meshes.Get(store_id);
    const Mesh mesh{meshes, store_id};
    const auto &c = mesh.GetConnectivity();
    const auto corner_vertices = meshes.GetHandleValues(store_id, MeshStore::ElementDomain::Halfedge, arenas.FaceCorners);
    const auto ordinal = [&](uint32_t corner) { return mesh.VertexOrdinal(Mesh::VH{corner_vertices[corner]}); };
    for (const auto v : mesh.vertices()) m.Positions.push_back(test::Position(mesh, v));
    const auto primitives = arenas.PrimitiveMaterials.Get(record.PrimitiveMaterials);
    const auto face_primitives = meshes.FacePrimitives(store_id);
    const auto custom_normals = meshes.CustomNormals(store_id);
    for (const auto f : mesh.faces()) {
        auto &face = m.Faces.emplace_back();
        m.Flat.push_back(meshes.SharpFaces(store_id).GetOr(*f));
        const uint32_t primitive = face_primitives.GetOr(*f);
        m.Primitives.push_back(primitive < primitives.size() ? primitives[primitive] : InvalidSlot);
        const auto range = c.FaceRange(*f);
        for (auto corner = range.x; corner < range.y; ++corner) {
            face.push_back(ordinal(corner));
            m.Sharp.push_back(meshes.SharpEdges(store_id).GetOr(*c.Edge(he::HH{corner})));
            m.Offsets.push_back(custom_normals.GetOr(corner, DerivedNormalOffset));
        }
    }
    meshes.ForEachNamedAttribute(store_id, [&](uint32_t attribute, const NamedAttribute &entry) {
        // Hidden attributes shape splats and are derived on meshes.
        if (entry.NameView().starts_with('.') && mesh.FaceCount()) return;
        auto &[name, domain, bytes] = m.Attributes.emplace_back(std::string{entry.NameView()}, entry.Domain, std::vector<uint8_t>{});
        WithAttributeScalar(entry.Type, [&]<AttributeScalar T>() {
            const auto values = meshes.AttributeView<T>(attribute);
            const auto append = [&](T value) { bytes.insert(bytes.end(), reinterpret_cast<const uint8_t *>(&value), reinterpret_cast<const uint8_t *>(&value) + sizeof(T)); };
            if (!mesh.FaceCount() && domain == AttributeDomain::Vertex)
                for (const auto v : mesh.vertices()) append(values[*v]);
            for (const auto f : mesh.faces()) {
                const auto range = c.FaceRange(*f);
                for (auto corner = range.x; corner < range.y; ++corner) {
                    const auto element = domain == AttributeDomain::Vertex ? corner_vertices[corner] : domain == AttributeDomain::Face ? *f :
                        domain == AttributeDomain::Edge                                                                                ? *c.Edge(he::HH{corner}) :
                                                                                                                                         corner;
                    append(values[element]);
                }
            }
        });
    });
    std::ranges::sort(m.Attributes);
    for (const auto edge : mesh.edges()) {
        const auto halfedge = c.EdgeHalfedge(*edge);
        if (!mesh.FaceCount() || c.FaceOf(halfedge)) continue;
        auto &bytes = m.LooseEdges.emplace_back(std::array{ordinal(*c.Opposite(halfedge)), ordinal(*halfedge)}, std::vector<uint8_t>{}).second;
        meshes.ForEachNamedAttribute(store_id, [&](uint32_t attribute, const NamedAttribute &entry) {
            if (entry.Domain != AttributeDomain::Edge || entry.NameView().starts_with('.')) return;
            WithAttributeScalar(entry.Type, [&]<AttributeScalar T>() {
                const T value = meshes.AttributeView<T>(attribute)[*edge];
                bytes.insert(bytes.end(), reinterpret_cast<const uint8_t *>(&value), reinterpret_cast<const uint8_t *>(&value) + sizeof(T));
            });
        });
    }
    for (const auto v : mesh.vertices()) {
        for (uint32_t g = 0; g < record.SkinGroups; ++g) {
            const auto &deform = arenas.Skin.Get(record.Skin, *v, g, record.SkinGroups);
            m.Joints.push_back(deform.Joints);
            m.Weights.push_back(deform.Weights);
        }
        if (!record.MorphTargetCount) continue;
        for (uint32_t t = 0; t < record.MorphTargetCount; ++t) {
            const auto &delta = arenas.Morph.Get(record.Morph, *v, t, record.MorphTargetCount);
            m.MorphDeltas.insert(m.MorphDeltas.end(), {delta.PositionDelta, delta.NormalDelta});
        }
    }
    if (record.MorphTargetCount) m.MorphWeights = record.DefaultMorphWeights;
    // Points and lines gain point data only on a USD load.
    if (meshes.HasSplats(store_id)) m.PointData.assign_range(arenas.PointData.Get(record.PointData));
    return m;
}

// Compare skin joints by bone, ignoring glTF indices and skin names as import provenance.
// Default missing inverse bind matrices to identity.
using ArmatureValue = std::tuple<uint32_t, BoneId, std::vector<std::tuple<BoneId, BoneId, std::string, Transform>>, std::vector<std::pair<std::vector<BoneId>, std::vector<mat4>>>>;
ArmatureValue ArmatureValues(const Armature &armature) {
    ArmatureValue value{armature.Version, armature.NextBoneId, {}, {}};
    for (const auto &bone : armature.Bones) std::get<2>(value).emplace_back(bone.Id, bone.ParentBoneId, bone.Name, bone.RestLocal);
    for (const auto &skin : armature.Skins) {
        auto &[bones, inverse_binds] = std::get<3>(value).emplace_back(std::vector<BoneId>{}, skin.InverseBindMatrices.empty() ? std::vector<mat4>(skin.OrderedJointNodeIndices.size(), I4) : skin.InverseBindMatrices);
        for (const auto joint : skin.OrderedJointNodeIndices) {
            const auto bone = std::ranges::find(armature.Bones, std::optional{joint}, &ArmatureBone::JointNodeIndex);
            bones.push_back(bone == armature.Bones.end() ? BoneId{} : bone->Id);
        }
    }
    return value;
}

const std::map<std::string_view, std::string_view> NotCompared{
    {"GltfNode", "import provenance: a glTF document's node"},
    {"MeshSourceLayout", "import provenance: a glTF mesh's primitive layout"},
    {"Path", "import provenance: the file an entity loaded from"},
    {"SourceIndex", "import provenance: a glTF document's order"},
    {"gltf::ImageSourceMeta", "import provenance: how a glTF document stored an image"},
    {"gltf::MaterialSourceMeta", "import provenance: a glTF material's source data"},
    {"gltf::SourceAssets", "import provenance: a glTF document's asset, samplers and textures"},
    {"graph::CacheLink", "external source file, composition and sample schedule change when baking USD"},
    {"usd::KeptPrims", "import provenance: a stage's prims and properties"},
    {"usd::PrimPath", "import provenance: a stage's prim path"},
};

// Report persistent component differences by name.
// Match entities by document, unique name paths and material order, then references and finally unique values.
// Compare source and evaluated mesh contents, decoded sound frames and material values with remapped image slots under component float tolerances.
std::map<std::string, std::vector<std::string>> DocumentDifferences(state::Registry &a, state::Registry &b) {
    // Source snapshots hash the entire store. Compare the actual cage independently of the displayed result.
    const auto cages = [](state::Registry &r) {
        std::map<state::Entity, MeshContent> result;
        ReadSurfaceInputs(r, [&](const SurfaceInputs &records) {
            for (const auto &[mesh, id] : records) result.emplace(mesh, ContentOf(r, id));
        });
        return result;
    };
    const auto ca = cages(a), cb = cages(b);
    Correspondence c;
    c.Match(state::Document, state::Document);
    const auto paths_a = NamePaths(a), paths_b = NamePaths(b);
    for (const auto &[path, e] : paths_a) {
        if (const auto found = paths_b.find(path); found != paths_b.end()) c.Match(e, found->second);
    }
    std::map<std::string, state::Entity> outputs;
    for (auto [e, out] : b.view<const OutputDefinition>().each()) outputs.emplace(out.Path, e);
    for (auto [e, out] : a.view<const OutputDefinition>().each())
        if (auto it = outputs.find(out.Path); it != outputs.end()) c.Match(e, it->second);
    const auto materials_a = MaterialsByIndex(a), materials_b = MaterialsByIndex(b);
    for (const auto &[ea, eb] : std::views::zip(materials_a, materials_b)) c.Match(ea, eb);
    const auto &table = snapshot::SnapshotTable();
    std::vector<state::TypeId> types;
    for (const auto id : snapshot::TypesOf(snapshot::Role::Persistent)) {
        if (!NotCompared.contains(table[id].Name)) types.push_back(id);
    }
    const auto match = [&](state::Entity x, state::Entity y) { return c.Match(x, y); };
    const auto agrees = [&](state::Entity x, state::Entity y) { return c.Agrees(x, y); };
    const auto propagate = [&] {
        while (!c.Unvisited.empty()) {
            const auto [ea, eb] = c.Unvisited.back();
            c.Unvisited.pop_back();
            for (const auto id : types) {
                if (a.Tables[id].contains(ea) && b.Tables[id].contains(eb)) table[id].EqualThrough(a.Tables[id].value(ea), b.Tables[id].value(eb), match);
            }
        }
    };
    propagate();
    // Match images by corresponding texture reads on paired materials.
    const auto records_a = a.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>(), records_b = b.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>();
    std::map<uint32_t, state::Entity> image_a, image_b;
    for (const auto [e, image] : a.view<const Image>().each()) image_a.emplace(image.Slot, e);
    for (const auto [e, image] : b.view<const Image>().each()) image_b.emplace(image.Slot, e);
    std::map<uint32_t, uint32_t> slot_of; // Slot mapping from a to b for matched materials
    for (const auto &[ea, eb] : std::views::zip(materials_a, materials_b)) {
        if (ea == state::Null || eb == state::Null) continue;
        std::vector<uint32_t> slots_b;
        ForEachTexture(records_b[b.get<const Material>(eb).Index], [&](const TextureInfo &texture) { slots_b.push_back(texture.Slot); });
        size_t k = 0;
        ForEachTexture(records_a[a.get<const Material>(ea).Index], [&](const TextureInfo &texture) {
            const auto slot = slots_b[k++];
            if (texture.Slot == InvalidSlot || slot == InvalidSlot) return;
            slot_of.emplace(texture.Slot, slot);
            if (image_a.contains(texture.Slot) && image_b.contains(slot)) c.Match(image_a.at(texture.Slot), image_b.at(slot));
        });
    }
    propagate();
    // Compare image type and bytes regardless of storage and compare names when both images embed their bytes.
    const auto equal_images = [&](state::Entity ea, state::Entity eb) {
        const auto bytes = [](const state::Registry &r, const Image &image) {
            if (const auto *held = std::get_if<std::vector<std::byte>>(&image.Source)) return *held;
            const auto read = File::Read(project::ResolveAsset(r, std::get<std::string>(image.Source)));
            return read ? std::vector<std::byte>{std::as_bytes(std::span{*read}).begin(), std::as_bytes(std::span{*read}).end()} : std::vector<std::byte>{};
        };
        const auto &ia = a.get<const Image>(ea), &ib = b.get<const Image>(eb);
        const bool held = std::holds_alternative<std::vector<std::byte>>(ia.Source) && std::holds_alternative<std::vector<std::byte>>(ib.Source);
        return ia.Tile == ib.Tile && bytes(a, ia) == bytes(b, ib) && ia.MimeType == ib.MimeType && (!held || ia.Name == ib.Name);
    };
    // Require unique equal values for entities unreachable through matched references.
    const auto equal_values = [&](state::Entity ea, state::Entity eb) {
        return std::ranges::all_of(types, [&](state::TypeId id) {
            const auto &ta = a.Tables[id], &tb = b.Tables[id];
            if (ta.contains(ea) != tb.contains(eb)) return false;
            if (ta.contains(ea) && table[id].Name == "Image") return equal_images(ea, eb);
            return !ta.contains(ea) || table[id].EqualThrough(ta.value(ea), tb.value(eb), agrees);
        });
    };
    for (uint32_t i = 0; i < a.EntityCapacity(); ++i) {
        const auto ea = a.EntityAt(i);
        if (!a.valid(ea) || c.Of.contains(ea)) continue;
        std::optional<state::Entity> only;
        bool several = false;
        for (uint32_t j = 0; j < b.EntityCapacity() && !several; ++j) {
            const auto eb = b.EntityAt(j);
            if (!b.valid(eb) || c.Back.contains(eb) || !equal_values(ea, eb)) continue;
            several = only.has_value();
            only = eb;
        }
        if (only && !several) {
            c.Match(ea, *only);
            propagate();
        }
    }
    const auto near = [](auto ours, const auto &theirs) {
        snapshot::detail::SnapNear(ours, theirs);
        return ours == theirs;
    };
    std::map<std::string, std::vector<std::string>> differences;
    const auto differ = [&](std::string_view component, std::string text) { differences[std::string{component}].push_back(std::move(text)); };
    for (const auto id : types) {
        const auto &ta = a.Tables[id], &tb = b.Tables[id];
        const auto name = table[id].Name;
        ForEachEntity(ta, [&](state::Entity ea) {
            const auto of = c.Of.find(ea);
            if (of == c.Of.end()) return differ(name, std::format("{} has no match", GetName(a, ea)));
            const auto eb = of->second;
            if (!tb.contains(eb)) return differ(name, std::format("{} lacks it in the load", GetName(a, ea)));
            if (name == "Image") {
                const auto slot = slot_of.find(a.get<const Image>(ea).Slot);
                if (!equal_images(ea, eb) || (slot != slot_of.end() && slot->second != b.get<const Image>(eb).Slot)) differ(name, std::format("{} differs", a.get<const Image>(ea).Name));
                return;
            }
            const bool same = [&] {
                if (name == "usd::ValueClips") {
                    // The stage and package paths change. Compare source contents and the two schedules in seconds.
                    const auto normalized = [](const state::Registry &r, state::Entity e) {
                        const auto &binding = r.get<const usd::ValueClips>(e);
                        auto sets = binding.Sets;
                        const auto content = [&](std::string &asset) {
                            const auto path = project::ResolveAsset(r, asset);
                            const auto held = usd::MapAsset(path.string()).value();
                            asset.assign(reinterpret_cast<const char *>(held.Bytes.data()), held.Bytes.size());
                        };
                        for (auto &set : sets) {
                            set.ForEachAsset(content);
                            for (auto *points : {&set.Active, &set.Times})
                                for (auto &p : *points) p[0] = (p[0] - binding.Origin) / binding.Rate;
                        }
                        std::map<std::string, std::string> fields;
                        for (const auto &[path, field] : binding.Fields) fields.emplace(path, field.Type);
                        return std::pair{std::move(sets), std::move(fields)};
                    };
                    return normalized(a, ea) == normalized(b, eb);
                }
                if (name == "Udim") {
                    auto set = a.get<const Udim>(ea);
                    const auto &other = b.get<const Udim>(eb);
                    // Packaged sets keep their tile numbers and images but have no external pattern.
                    if (other.Pattern.empty()) set.Pattern.clear();
                    return table[id].EqualThrough(&set, &other, agrees);
                }
                if (name == "OutputDefinition") {
                    // A USDZ pass points into the package. Compare the job bytes before comparing its other fields.
                    auto output = a.get<const OutputDefinition>(ea);
                    const auto &other = b.get<const OutputDefinition>(eb);
                    if (output.File && other.File && output.File != other.File) {
                        const auto source = usd::MapAsset(project::ResolveAsset(a, *output.File).string());
                        const auto saved = usd::MapAsset(project::ResolveAsset(b, *other.File).string());
                        if (!source || !saved || !std::ranges::equal(source->Bytes, saved->Bytes)) return false;
                        output.File = other.File;
                    }
                    return table[id].EqualThrough(&output, &other, agrees);
                }
                if (name == "AudioEmitter") {
                    // USDZ embeds external audio. Compare its bytes and the entire playback record.
                    auto emitter = a.get<const AudioEmitter>(ea);
                    const auto &other = b.get<const AudioEmitter>(eb);
                    if (emitter.Clip.File != other.Clip.File) {
                        const auto source = usd::MapAsset(project::ResolveAsset(a, emitter.Clip.File).string());
                        const auto saved = usd::MapAsset(project::ResolveAsset(b, other.Clip.File).string());
                        if (!source || !saved || !std::ranges::equal(source->Bytes, saved->Bytes)) return false;
                        emitter.Clip.File = other.Clip.File;
                    }
                    return table[id].EqualThrough(&emitter, &other, agrees);
                }
                if (name == "VertexSamples") {
                    const auto frames = [](const state::Registry &r, const VertexSamples &samples) {
                        std::map<uint32_t, std::tuple<ClipRange, float, std::vector<float>>> by_vertex;
                        for (const auto &[vertex, clip] : samples.Clips)
                            by_vertex.try_emplace(vertex, clip.Range, clip.Level, LoadClipMedia(project::ResolveAsset(r, clip.File), DeviceSampleRate(r)).Read({}, true));
                        return by_vertex;
                    };
                    return frames(a, a.get<const VertexSamples>(ea)) == frames(b, b.get<const VertexSamples>(eb));
                }
                if (name == "AudioEmitter") {
                    // A package holds its own copy of the sound file.
                    auto sound = a.get<const AudioEmitter>(ea);
                    const auto &other = b.get<const AudioEmitter>(eb);
                    const auto frames = [](const state::Registry &r, const SampleClip &clip) { return LoadClipMedia(project::ResolveAsset(r, clip.File)).Read({}, true); };
                    if (frames(a, sound.Clip) != frames(b, other.Clip)) return false;
                    sound.Clip.File = other.Clip.File;
                    return sound == other;
                }
                if (name == "CameraOptics") {
                    // USD encodes a physical aperture even for cameras authored in angular units.
                    auto camera = a.get<const CameraOptics>(ea);
                    const auto &other = b.get<const CameraOptics>(eb);
                    if (camera.Angular && !other.Angular) {
                        camera.Lens = camera.FocalLength();
                        camera.Horizontal *= camera.HalfHeight;
                        camera.Angular = false;
                    }
                    return table[id].EqualThrough(&camera, &other, agrees);
                }
                if (name == "Armature") return near(ArmatureValues(a.get<const Armature>(ea)), ArmatureValues(b.get<const Armature>(eb)));
                if (name == "graph::NodeResult" && a.all_of<graph::Source>(ea)) {
                    const auto x = ca.find(a.get<const graph::GraphNode>(ea).Graph), y = cb.find(b.get<const graph::GraphNode>(eb).Graph);
                    if (x != ca.end() && y != cb.end()) {
                        auto ma = a.get<const graph::NodeResult>(ea);
                        const auto &mb = b.get<const graph::NodeResult>(eb);
                        ma.State = mb.State;
                        return near(x->second, y->second) && table[id].EqualThrough(&ma, &mb, agrees);
                    }
                }
                if (name == "graph::SourceState") return near(ContentOf(a, a.get<const graph::SourceState>(ea).StoreId), ContentOf(b, b.get<const graph::SourceState>(eb).StoreId));
                if (name == "EvaluatedMesh") {
                    const auto &ma = a.get<const EvaluatedMesh>(ea), &mb = b.get<const EvaluatedMesh>(eb);
                    auto held = ma;
                    held.StoreId = mb.StoreId;
                    return near(ContentOf(a, ma.StoreId), ContentOf(b, mb.StoreId)) && table[id].EqualThrough(&held, &mb, agrees);
                }
                return table[id].EqualThrough(ta.value(ea), tb.value(eb), agrees);
            }();
            if (!same) differ(name, std::format("{} differs", GetName(a, ea)));
            if (name == "Material") {
                // Remap texture reads to slots in b before comparing.
                auto record = records_a[a.get<const Material>(ea).Index];
                ForEachTexture(record, [&](const TextureInfo &texture) {
                    if (const auto slot = slot_of.find(texture.Slot); slot != slot_of.end()) const_cast<TextureInfo &>(texture).Slot = slot->second;
                });
                const auto &theirs = records_b[b.get<const Material>(eb).Index];
                snapshot::detail::SnapNear(record, theirs);
                if (std::memcmp(&record, &theirs, sizeof(PBRMaterial)) != 0) differ("Material record", std::format("{} differs", a.get<const Material>(ea).Name));
            }
        });
        ForEachEntity(tb, [&](state::Entity eb) {
            if (const auto back = c.Back.find(eb); back == c.Back.end() || !ta.contains(back->second)) differ(name, std::format("{} only in the load", GetName(b, eb)));
        });
    }
    return differences;
}

// Compare set path, family, element type and sorted elements with ordered endpoint pairs for edges.
std::set<std::tuple<std::string, std::string, std::string, std::vector<int32_t>>> ElementSets(const usd::Stage &stage) {
    std::set<std::tuple<std::string, std::string, std::string, std::vector<int32_t>>> sets;
    for (const auto prim : usd::Descendants(usd::Root(stage))) {
        if (usd::TypeName(prim) != "GeomSubset" || !usd::IsElementSet(prim)) continue;
        const auto element = usd::TokenOf(prim, "elementType", "face");
        std::vector<int32_t> elements;
        if (const auto indices = usd::GetArray<int32_t>(prim, "indices")) elements.assign(indices->Elements.begin(), indices->Elements.end());
        if (element == "edge") {
            std::vector<std::pair<int32_t, int32_t>> ends;
            for (size_t k = 0; k + 1u < elements.size(); k += 2u) ends.push_back(std::minmax(elements[k], elements[k + 1u]));
            std::ranges::sort(ends);
            elements.clear();
            for (const auto &[a, b] : ends) elements.append_range(std::array{a, b});
        } else {
            std::ranges::sort(elements);
        }
        sets.emplace(usd::Path(prim), usd::TokenOf(prim, "familyName"), element, std::move(elements));
    }
    return sets;
}

// Compare reloaded documents using the first save as baseline for approximate exports or stages outside meters, kilograms and Y-up.
// The source and loaded fixtures may exchange roles.
void ExpectSameDocument(const fs::path &file, std::string_view format, const fs::path &dir, std::unique_ptr<SceneFixture> &source, std::unique_ptr<SceneFixture> &loaded) {
    using namespace boost::ut;
    fs::create_directories(dir);
    // Preserve the filename because it determines the animation name on stage import.
    auto out = dir / fs::path{file.stem()}.replace_extension(format);
    // Return whether saving reported approximate content.
    const auto save = [&](SceneFixture &f) {
        auto &messages = f.R.Resources.get<action::Errors>().Messages;
        messages.clear();
        if (format == ".gltf") action::io::Apply(f.R, action::io::SaveGltf{.Path = out});
        else action::io::Apply(f.R, action::io::SaveUsd{.Path = out});
        expect(std::ranges::none_of(messages, [](const std::string &m) { return m.starts_with("Error"); })) << file.string() << format;
        return !messages.empty();
    };
    // Keep imported assets in the corresponding project directory.
    uint32_t projects = 0;
    const auto project = [&] { return dir / std::format("{}.{}.project", format.substr(1), projects++); };
    expect(fatal(LoadFile(*source, file, project()))) << file.string();
    const bool approximate = save(*source);
    if (format == ".gltf") {
        const auto unexpected = CompareGltfJson(file, out, file.stem().string());
        expect(unexpected == 0) << file.string() << unexpected << "unexpected JSON differences";
    }
    expect(fatal(LoadFile(*loaded, out, project()))) << file.string() << format;
    const auto stage = file.extension() == ".gltf" ? std::nullopt : usd::Open(file, false);
    if (approximate || (stage && (usd::UpAxis(*stage) != "Y" || usd::MetersPerUnit(*stage) != 1.0 || usd::KilogramsPerUnit(*stage) != 1.0))) {
        // The first export can now be the live source of an animation.
        out = dir / "resaved" / out.filename();
        fs::create_directories(out.parent_path());
        save(*loaded);
        std::swap(source, loaded);
        expect(fatal(LoadFile(*loaded, out, project()))) << file.string() << format;
    }
    const auto differences = DocumentDifferences(source->R, loaded->R);
    for (const auto &[component, found] : differences) std::println(stderr, "  {} {}: {}: {}", file.string(), format, component, found.front());
    expect(differences.empty()) << file.string() << format;
    if (stage.has_value() && !format.ends_with("gltf")) {
        const auto exported = usd::Open(out, false);
        expect(fatal(exported.has_value()));
        const bool same_sets = ElementSets(*exported) == ElementSets(*stage);
        expect(same_sets) << file.string() << format << "element sets";
    }
    if (file.filename() == "materials.usda") {
        const auto exported = usd::Open(out, false);
        expect(fatal(exported.has_value()));
        const auto shade_metadata = [](const usd::Stage &stage) {
            std::set<std::tuple<std::string, std::string, std::string>> result;
            for (const auto prim : usd::Descendants(usd::Root(stage))) {
                const auto data = usd::Metadata(prim, "customData");
                if (!data) continue;
                for (const auto &[key, value] : data->Entries) {
                    if (value.Texts.size() == 1u && (key == "purpose" || key.ends_with("Origin"))) result.emplace(usd::TypeName(prim), key, value.Texts.front());
                }
            }
            return result;
        };
        const auto original = shade_metadata(*stage);
        expect(original.size() == 4u);
        expect(shade_metadata(*exported) == original);
    }
}

state::Entity FirstMeshNode(state::Registry &r) {
    for (auto e : r.view<const ObjectGeometry, const GltfNode>()) {
        if (HasMesh(r, r.get<const ObjectGeometry>(e).Entity)) return e;
    }
    return state::Null;
}

// Collapse an object with its descendants and add an instance of the subgraph at x = 5.
void InstanceCollapsed(state::Registry &r, state::Entity root) {
    auto items = graph::GraphItems(r, FrameScene(r));
    std::erase_if(items, [&, closure = ObjectClosure(r, root)](state::Entity e) { return !std::ranges::binary_search(closure, e); });
    action::nodes::Apply(r, action::nodes::Action{action::nodes::Collapse{FrameScene(r), std::move(items)}});
    AddInstance(r, {.Base = {*r.view<const graph::SubgraphItems>().begin()}}, {.Transform = {.P = {5, 0, 0}}});
    ProcessComponentEvents(r);
}

std::unique_ptr<SceneFixture> RoundtripEdited(const fs::path &sample, const fs::path &out_path, auto &&edit) {
    using namespace boost::ut;
    SceneFixture fx;
    if (!Load(sample, fx)) return nullptr;
    edit(fx);
    ProcessComponentEvents(fx.R); // Update world transforms before saving.
    if (!Save(out_path, fx)) return nullptr;
    auto reloaded = std::make_unique<SceneFixture>();
    if (!Load(out_path, *reloaded)) return nullptr;
    return reloaded;
}

void CheckCustomAttributes(state::Registry &r) {
    using namespace boost::ut;
    const auto node = FirstMeshNode(r);
    expect(fatal(node != state::Null));
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto id = *DrawnStoreId(r, r.get<const ObjectGeometry>(node).Entity);
    const Mesh mesh{meshes, id};
    expect(mesh.VertexCount() == 4u);
    const auto find = [&](std::string_view name, AttributeDomain domain, AttributeType type) {
        const auto attribute = meshes.FindAttribute(id, name);
        expect(fatal(attribute != InvalidOffset)) << name;
        expect(meshes.GetAttribute(attribute).Domain == domain) << name;
        expect(meshes.GetAttribute(attribute).Type == type) << name;
        return attribute;
    };
    const auto temperature = meshes.AttributeView<float>(find("_TEMPERATURE", AttributeDomain::Vertex, AttributeType::Float));
    const auto custom = meshes.AttributeView<vec3>(find("_CUSTOM", AttributeDomain::Vertex, AttributeType::Vec3));
    const auto ids = meshes.AttributeView<int32_t>(find("_ID", AttributeDomain::Vertex, AttributeType::Int));
    for (const auto v : mesh.vertices()) {
        const auto p = test::Position(mesh, v);
        const auto expected = 1.f + p.x + 2.f * p.y;
        expect(temperature[*v] == expected);
        expect(custom[*v] == vec3{p.x + 1.f, 2.f * p.y, -3.f});
        expect(ids[*v] == 40007 + int32_t(expected));
    }
    const auto signed_seam = meshes.AttributeView<int32_t>(find("_SIGNED_SEAM", AttributeDomain::Corner, AttributeType::Int));
    const auto seam = meshes.AttributeView<vec2>(find("_SEAM", AttributeDomain::Corner, AttributeType::Vec2));
    std::vector<int32_t> signed_values;
    std::vector<std::pair<float, float>> seams;
    for (const auto face : mesh.faces()) {
        for (const auto corner : test::FaceHalfedges(mesh, face)) {
            signed_values.push_back(signed_seam[*corner]);
            seams.emplace_back(seam[*corner].x, seam[*corner].y);
        }
    }
    std::ranges::sort(signed_values);
    expect(signed_values == std::vector<int32_t>{INT16_MIN, -2, -1, 0, 1, INT16_MAX});
    std::ranges::sort(seams);
    expect(seams == std::vector<std::pair<float, float>>{{0, 0}, {0, 1}, {1, 0}, {1, 1}, {5, 5}, {6, 6}});
}

// Snapshot affected counts to check that failed loads changed none.
struct SceneCounts {
    size_t Entities, MeshHandles, Textures, Materials, MaterialNames, Images, Environments;
    uint64_t VertexBytes;
    bool SourceAssets;
    bool operator==(const SceneCounts &) const = default;
};
SceneCounts CountScene(SceneFixture &f) {
    auto &c = f.R.Resources;
    return {
        .Entities = f.R.storage<state::Entity>().size(),
        .MeshHandles = f.R.storage<MeshHandle>().size(),
        .Textures = c.get<TextureStore>().Textures.size(),
        .Materials = c.get<MaterialRecords>().Count<PBRMaterial>(),
        .MaterialNames = f.R.storage<Material>().size(),
        .Images = f.R.storage<Image>().size(),
        .Environments = c.get<EnvironmentStore>().Imported.size(),
        .VertexBytes = c.get<MeshStore>().Arenas().Vertices.Buffer.UsedSize,
        .SourceAssets = f.R.all_of<gltf::SourceAssets>(state::Document),
    };
}

state::Entity ObjectNamed(const state::Registry &r, std::string_view name) {
    for (const auto [e, n, kind] : r.view<const Name, const ObjectKind>().each())
        if (n.Value == name) return e;
    return state::Null;
}

// A mesh on a joint and the nodes below a joint follow the joint at rest and posed.
void CheckJointChildren(state::Registry &r) {
    using namespace boost::ut;
    const auto held = ObjectNamed(r, "HeldMesh"), tip = ObjectNamed(r, "Tip"), carried = ObjectNamed(r, "Carried");
    expect(fatal(held != state::Null && tip != state::Null && carried != state::Null));
    const auto world_at = [&](double seconds, state::Entity e) {
        action::timeline::Apply(r, action::timeline::SetFrame{1. + seconds * r.get<const TimelineRange>(state::Document).Fps});
        ProcessComponentEvents(r);
        return *WorldTransformOf(r, e);
    };
    expect(VecEq(world_at(0, held).P, vec3{1.25f, 0, -1.5f}));
    expect(VecEq(world_at(0, tip).P, vec3{1, 0, -1}));
    expect(VecEq(world_at(0, carried).P, vec3{0.5f, 0, 3}));
    expect(VecEq(world_at(1, held).P, vec3{0, 0.5f, -1.25f}));
    expect(VecEq(world_at(1, tip).Linear[0], vec3{0, 0, -1}));
}

struct FixtureCheck {
    std::string_view Name;
    void (*Check)(state::Registry &);
};

const FixtureCheck FixtureChecks[]{
    // Preserve custom attributes per corner when welded values disagree and per vertex otherwise.
    {"CustomAttributes", CheckCustomAttributes},
    // The comparator matches the reloaded document with the loaded one, and neither with the source hierarchy.
    {"JointChildren", CheckJointChildren},
    // Check the second scene explicitly because the comparator ignores the default scene index.
    {"MultiScene", [](state::Registry &r) {
         using namespace boost::ut;
         const auto scene = FrameScene(r);
         expect(fatal(scene != state::Null));
         expect(r.get<const Name>(scene).Value == "Night");
     }},
    // Check decoded values against the authored fixture because the JSON comparison skips accessor contents.
    {"KHR_audio_rigid_bodies", [](state::Registry &r) {
         using namespace boost::ut;
         const auto bell = NodeWith<ModalModes>(r);
         expect(fatal(bell != state::Null));
         const auto &m = r.get<const ModalModes>(bell);
         expect(m.Freqs.size() == 1u && NumberEq(m.Freqs[0], 220.0));
         // A decay rate of 2 per second is the T60 ln(1000) / 2.
         expect(m.T60s.size() == 1u && NumberEq(m.T60s[0], 6.907755278982137 / 2.0));
         expect(m.Positions.size() == 1u && VecEq(m.Positions[0], vec3{1.5f, -0.5f, 0.25f}));
         expect(m.Shapes.size() == 1u && m.Shapes[0].size() == 1u && VecEq(m.Shapes[0][0], vec3{0.3f, 0.4f, -0.6f}));
     }},
    // File shapes use mode-major order and transposition swaps the two checked shapes.
    {"AudioModal", [](state::Registry &r) {
         using namespace boost::ut;
         const auto node = NodeWith<ModalModes>(r);
         expect(fatal(node != state::Null));
         const auto &m = r.get<const ModalModes>(node);
         expect(m.Vertices.size() == m.Positions.size());
         expect(fatal(m.Shapes.size() == 3u && m.Shapes[0].size() == 3u));
         expect(VecEq(m.Shapes[0][2], vec3{-0.05f, 0.06f, 0.07f}) && VecEq(m.Shapes[2][0], vec3{0.05f, -0.3f, 0.12f}));
     }},
    // The measured profile is accessor content, which the comparator skips.
    {"AudioSurface", [](state::Registry &r) {
         using namespace boost::ut;
         const auto node = NodeWith<ContactSurface>(r);
         expect(fatal(node != state::Null));
         expect(std::ranges::equal(r.get<const ContactSurface>(node).Profile, std::array{0.f, 1e-6f, -1e-6f, 0.5e-6f}));
#ifdef SURFACE_AUDIO
         const auto mesh_entity = r.get<const ObjectGeometry>(node).Entity;
         UpdateSurfaceRelief(r, node, mesh_entity, true);
         const auto *relief = r.try_get<const SurfaceRelief>(node);
         expect(fatal(relief != nullptr)) << "no mesoscale relief derived from the normal map";
         expect(relief->Track->Spacing > 1e-3f && relief->Track->Spacing < 1e-2f) << "texel size";
         const auto spacing = relief->Track->Spacing, rms = relief->Track->Rms;
         for (auto e : r.view<const ObjectGeometry>()) {
             if (r.get<const ObjectGeometry>(e).Entity == mesh_entity) r.patch<Transform>(e, [](Transform &t) { t.S = vec3{3.f}; });
         }
         ProcessComponentEvents(r);
         UpdateSurfaceRelief(r, node, mesh_entity, true);
         const auto *rescaled = r.try_get<const SurfaceRelief>(node);
         expect(fatal(rescaled != nullptr)) << "relief lost when the node was resized";
         expect(NumberEq(rescaled->Track->Spacing, spacing)) << "node scale leaked into the track spacing";
         expect(NumberEq(rescaled->Track->Rms, rms)) << "node scale leaked into the track height";
#endif
     }},
#ifdef SURFACE_AUDIO
    // Use a real tangent-space normal map to check material relief on surfaces without their own map.
    {"AudioSurfaceInherited", [](state::Registry &r) {
         using namespace boost::ut;
         const auto node = NodeWith<ContactSurface>(r);
         expect(fatal(node != state::Null));
         const auto mesh_entity = r.get<const ObjectGeometry>(node).Entity;
         const auto inherited = MeshMaterialNormalMap(r, mesh_entity);
         const auto &textures = r.get<const gltf::SourceAssets>(state::Document).Textures;
         expect(fatal(inherited.has_value() && textures.size() > 2 && !textures[2].Images.empty())) << "material normal map not resolved";
         expect(inherited->ImageEntity == textures[2].Images.front()) << "wrong material normal map";
         UpdateSurfaceRelief(r, node, mesh_entity, true);
         const auto *relief = r.try_get<const SurfaceRelief>(node);
         expect(fatal(relief != nullptr)) << "no relief derived from the material's normal map";
         expect(relief->Track->Spacing > 0.f) << "texel size";
         expect(relief->Track->Rms > 0.f) << "relief has no height";
         expect(relief->Track->Heights.size() == relief->Track->Sum.size() - 1) << "relief track integral";
     }},
#endif
};

constexpr std::pair<std::string_view, std::string_view> InvalidFixtureErrors[]{
    {"JointsWithoutWeights", "JOINTS_0 without WEIGHTS_0"},
    {"UnreachableArmatureRoot", "armature root node"},
};
} // namespace

int main(int argc, const char **argv) {
    using namespace boost::ut;

    if (argc > 1) cfg<override> = {.filter = argv[1]};

    Paths::Init(MESHEDITOR_BUILD_DIR, MESHEDITOR_BUILD_DIR);
    mtl::Gpu gpu;
    TestGpu = &gpu;

    const TestDir roundtrip_dir{"MeshEditor-roundtrip"};
    const auto &tmp_root = roundtrip_dir.Path;
    Paths::SetProject(tmp_root);
    std::vector<std::pair<fs::path, std::span<const std::string_view>>> samples;
    for (const auto &root : SampleRoots) {
        for (auto &sample : CollectGltfSamples(SamplePath(root.Path))) samples.emplace_back(std::move(sample), root.Formats);
    }

    "hierarchy_skin_export"_test = [&] {
        size_t original_skins = 0;
        const auto restored = RoundtripEdited(SamplePath("external/glTF-Sample-Assets/Models/RiggedSimple/glTF/RiggedSimple.gltf"), tmp_root / "HierarchyRig.gltf", [&](SceneFixture &source) {
            ProcessComponentEvents(source.R);
            auto root = *source.R.view<const ArmatureObject>().begin();
            while (ParentOrNull(source.R, root) != state::Null) root = ParentOrNull(source.R, root);
            original_skins = source.R.view<const ArmatureModifier>().size();
            InstanceCollapsed(source.R, root);
            expect(source.R.view<const ArmatureModifier>().size() == original_skins * 2);
        });
        expect(fatal(restored != nullptr));
        ProcessComponentEvents(restored->R);
        expect(restored->R.view<const ArmatureModifier>().size() == original_skins * 2);
        std::vector<state::Entity> armatures;
        for (const auto [_, skin] : restored->R.view<const ArmatureModifier>().each()) {
            armatures.push_back(skin.ArmatureObjectEntity);
            expect(restored->R.all_of<ArmatureObject, ArmaturePoseState>(skin.ArmatureObjectEntity));
        }
        std::ranges::sort(armatures);
        armatures.erase(std::ranges::unique(armatures).begin(), armatures.end());
        expect(armatures.size() == 2u);
    };

    "mesh moved off its joint"_test = [&] {
        const auto moved = RoundtripEdited(SamplePath("tests/fixtures/JointChildren/JointChildren.gltf"), tmp_root / "JointChildrenMoved.gltf", [](SceneFixture &source) {
            source.R.patch<Transform>(ObjectNamed(source.R, "Tip"), [](Transform &t) { t.P = {0, 0, 2}; });
        });
        expect(fatal(moved != nullptr));
        ProcessComponentEvents(moved->R);
        const auto tip = ObjectNamed(moved->R, "Tip");
        expect(fatal(tip != state::Null));
        expect(moved->R.all_of<BoneIndex>(ParentOrNull(moved->R, tip)));
        expect(VecEq(WorldTransformOf(moved->R, tip)->P, vec3{1, 2, -1}));
    };

    "duplicated joint children"_test = [&] {
        SceneFixture f;
        expect(fatal(LoadFile(f, SamplePath("tests/fixtures/JointChildren/JointChildren.gltf"), tmp_root / "DuplicatedJointChildren.project")));
        const auto armature_of = [&](state::Entity e) { return ParentObject(f.R, ParentOrNull(f.R, e)); };
        const auto held = ObjectNamed(f.R, "HeldMesh");
        action::selection::Apply(f.R, action::selection::SelectAll{});
        action::object::Apply(f.R, action::object::Duplicate{});
        ProcessComponentEvents(f.R);
        const auto copy = ObjectNamed(f.R, "HeldMesh_1");
        expect(fatal(copy != state::Null));
        expect(f.R.all_of<ArmatureObject>(armature_of(copy)) && armature_of(copy) != armature_of(held));
        expect(VecEq(WorldTransformOf(f.R, copy)->P, WorldTransformOf(f.R, held)->P));
    };

    "instanced joint children"_test = [&] {
        for (const std::string_view format : GltfAndCrate) {
            SceneFixture source, restored;
            const auto dir = tmp_root / std::format("InstancedJointChildren{}", format);
            expect(fatal(LoadFile(source, SamplePath("tests/fixtures/JointChildren/JointChildren.gltf"), dir / "source.project")));
            InstanceCollapsed(source.R, ObjectNamed(source.R, "Rig"));
            const auto out = dir / fs::path{"Instanced"}.replace_extension(format);
            if (format == ".gltf") action::io::Apply(source.R, action::io::SaveGltf{.Path = out});
            else action::io::Apply(source.R, action::io::SaveUsd{.Path = out});
            expect(fatal(LoadFile(restored, out, dir / "restored.project"))) << format;
            std::vector<float> held;
            for (const auto [e, name, kind] : restored.R.view<const Name, const ObjectKind>().each()) {
                if (!name.Value.starts_with("HeldMesh")) continue;
                const auto world = *WorldTransformOf(restored.R, e);
                expect(NumberEq(world.P.y, 0) && NumberEq(world.P.z, -1.5)) << format << world.P.y << world.P.z;
                held.push_back(world.P.x);
            }
            std::ranges::sort(held);
            expect(restored.R.view<const ArmatureModifier>().size() == source.R.view<const ArmatureModifier>().size()) << format;
            expect(fatal(held.size() == 2u)) << format << held.size();
            expect(NumberEq(held[0], 1.25) && NumberEq(held[1], 6.25)) << format << held[0] << held[1];
        }
    };

    // A modal result round-trips exactly, and identical content reuses its content-addressed file.
    "modal model file round trip"_test = [] {
        project::Assets assets{.Directory = Paths::Project()};
        const auto stored = SaveModalModelFile(assets, SampleModal);
        expect(bool(stored));
        if (!stored) return;
        const auto loaded = LoadModalModelFile(assets.Resolve(*stored));
        expect(bool(loaded));
        if (!loaded) return;
        expect(*loaded == SampleModal);
        expect(SaveModalModelFile(assets, SampleModal) == stored);
        auto changed = SampleModal;
        changed.Modes.Freqs[0] += 1.f;
        std::barrier gate{4};
        std::array<std::future<std::expected<std::filesystem::path, std::string>>, 4> writes;
        for (auto &write : writes) write = std::async(std::launch::async, [&, destination = assets]() mutable {
                                       gate.arrive_and_wait();
                                       return SaveModalModelFile(destination, changed);
                                   });
        for (auto &write : writes) {
            const auto result = write.get();
            expect(bool(result));
            if (result) expect(LoadModalModelFile(assets.Resolve(*result)) == changed);
        }
    };

    // Compare registries for Derived components outside the persistent image.
    SceneFixture fx;
    SceneFixture restore_fx;
    // Reuse two engines across documents as queue workers do.
    auto source = std::make_unique<SceneFixture>(), loaded = std::make_unique<SceneFixture>();
    size_t sample_index = 0;
    for (const auto &[src, formats] : samples) {
        const auto sample_name = src.stem().string();
        // Number directories to distinguish variants with identical stems.
        const auto dir = tmp_root / std::format("{}_{}.project", sample_name, sample_index);
        const auto documents = tmp_root / std::format("{}_{}.documents", sample_name, sample_index++);

        boost::ut::test(sample_name) = [&] {
            ProcessComponentEvents(fx.R);
            fx.P->ClearDocument();

            const auto load = gltf::LoadGltf(src, fx.R);
            // Skip both round trips only for unsupported extensions.
            if (!load) {
                expect(load.error().UnsupportedExtensions) << load.error().Message;
                return;
            }
            ProcessComponentEvents(fx.R); // Update skin poses before saving.
            // Require one texture per image referenced by a material or op and none for unused images.
            std::set<state::Entity> read;
            const auto records = fx.R.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>();
            for (const auto [_, material] : fx.R.view<const Material>().each()) {
                ForEachTexture(records[material.Index], [&](const TextureInfo &texture) {
                    if (const auto image = ImageAt(fx.R, texture.Slot); image != state::Null) read.insert(image);
                });
            }
            for (const auto [_, op] : fx.R.view<const graph::Op>().each()) {
                for (const auto &image : op.Images | std::views::values) read.insert(image.ImageEntity);
            }
            const auto &textures = fx.R.Resources.get<const TextureStore>().Textures;
            expect(textures.size() == read.size() && std::ranges::all_of(textures, [&](const TextureEntry &t) { return read.contains(t.ImageEntity); })) << sample_name << "uploads" << textures.size() << "textures for" << read.size() << "images read";

            ProcessComponentEvents(restore_fx.R);
            restore_fx.P->ClearDocument();
            const auto before = fx.SaveTo(dir);
            expect(before.size() > sizeof(uint64_t));
            const auto after = restore_fx.LoadFrom(dir, snapshot::SerializeWorkspace(fx.R));
            ProcessComponentEvents(restore_fx.R);
            expect(after == before) << sample_name << "persistent image diverged at byte" << std::ranges::mismatch(before, after).in1 - before.begin() << "of" << before.size() << "/" << after.size();
            CompareRegistries(sample_name, fx.R, restore_fx.R);
            for (const auto format : formats) {
                ExpectSameDocument(src, format, documents, source, loaded);
                if (format != ".gltf") continue;
                const auto check = std::ranges::find(FixtureChecks, sample_name, &FixtureCheck::Name);
                if (check == std::ranges::end(FixtureChecks)) continue;
                check->Check(fx.R);
                check->Check(loaded->R);
            }
        };
    }

    for (const auto &stage : UsdDocumentStages(SamplePath(""))) {
        // Dots indicate nested test names in filters.
        const auto relative = fs::relative(stage, SamplePath(""));
        auto name = std::format("usd {}", relative.string());
        std::ranges::replace(name, '.', '_');
        boost::ut::test(name) = [&tmp_root, &source, &loaded, stage, relative] {
            for (const auto format : UsdFormats) ExpectSameDocument(stage, format, tmp_root / relative, source, loaded);
            if (stage.filename() == "materials.usda") {
                SceneFixture materials;
                expect(fatal(LoadFile(materials, stage, tmp_root / "dispersion.project")));
                const auto out = tmp_root / "materials.gltf";
                expect(fatal(gltf::SaveGltf(out, materials.R).has_value()));
                const auto asset = gltf::ParseGltfAsset(out);
                expect(fatal(asset.has_value()));
                const auto material = std::ranges::find_if(asset->materials, [](const auto &m) { return m.name == "OpenPbr"; });
                expect(fatal(material != asset->materials.end()));
                expect(material->dispersion.value_or(0.f) == 10000000.f);
            }
        };
    }

    "invalid fixtures leave the scene untouched"_test = [&] {
        const auto invalid = CollectGltfSamples(SamplePath("tests/fixtures/invalid"));
        expect(invalid.size() == std::size(InvalidFixtureErrors));
        SceneFixture fx;
        const auto before = CountScene(fx);
        for (const auto &path : invalid) {
            const auto name = path.stem().string();
            const auto load = gltf::LoadGltf(path, fx.R);
            expect(fatal(!load.has_value())) << name << " loaded";
            const auto expected_error = std::ranges::find(InvalidFixtureErrors, name, &std::pair<std::string_view, std::string_view>::first);
            expect(expected_error != std::ranges::end(InvalidFixtureErrors) && !load.error().UnsupportedExtensions && load.error().Message.contains(expected_error->second)) << name << " error: " << load.error().Message;
            const auto after = CountScene(fx);
            expect(after == before) << name << " changed the scene or a store: entities " << before.Entities << " -> " << after.Entities << ", materials " << before.Materials << " -> " << after.Materials;
        }
    };

    "RealImpact files that do not parse are errors"_test = [] {
        const TestDir dir{"MeshEditor-realimpact-files"};
        const std::vector<float> frames(RealImpact::NumListenerPoints * RealImpact::NumImpactVertices, 1.f);
        const auto header = npy::encode_header(std::array{uint32_t(frames.size()), 1u});
        const auto loads = [&](const std::string &text) {
            WriteFile(dir.Path / "recordings.npy", text, std::as_bytes(std::span{frames}));
            return RealImpact::LoadSamples(state::Registry{}, dir.Path / "recordings.npy", 0).has_value();
        };
        // Each text is as long as the header's shape, or replaces padding too.
        const std::string shape{", 1, ), }"};
        const auto reshaped = [&](std::string_view text) { return std::string{header}.replace(header.find(shape), text.size(), text); };
        expect(loads(header)) << "a shape that ends with a comma";
        expect(loads(reshaped(", 1), }  ")));
        expect(!loads(reshaped(", x), }  ")));
        expect(!loads(reshaped(", 2), }  "))) << "more frames than the file holds";
        expect(!loads(reshaped(", 2305843009213693952), }  "))) << "more values than a size counts";
        expect(!loads(std::string{"\x93NUMPY\1\0\0\0", 10})) << "an empty header";

        const auto listeners = [&](uint32_t count, uint32_t stored) {
            auto longs = npy::encode_header(std::array{count});
            longs.replace(longs.find("<f4"), 3u, "<i8");
            const std::vector<long> values(stored);
            for (const auto *name : {"micID.npy", "angle.npy", "distance.npy"}) WriteFile(dir.Path / name, longs, std::as_bytes(std::span{values}));
            return [&] { (void)RealImpact::LoadListenerPoints(dir.Path); };
        };
        expect(nothrow(listeners(RealImpact::NumListenerPoints, RealImpact::NumListenerPoints)));
        expect(throws(listeners(RealImpact::NumListenerPoints, 10u))) << "fewer values than the shape";
        expect(throws(listeners(10u, 10u))) << "fewer values than listener points";
    };

    const auto edit_root = tmp_root / "edits";
    fs::create_directories(edit_root);

    // Export area light nodes without a light and preserve all other node bindings.
    if (const fs::path lamp = SamplePath("external/glTF-Sample-Assets/Models/LightsPunctualLamp/glTF/LightsPunctualLamp.gltf"); fs::exists(lamp)) {
        boost::ut::test("area_light_exports_as_node") = [&] {
            const auto intensities = [](const state::Registry &r) {
                std::map<std::string, float> by_name;
                for (const auto [e, light] : r.view<const SceneLight>().each()) {
                    if (!IsAreaLight(light.Type)) by_name.emplace(GetName(r, e), light.Intensity);
                }
                return by_name;
            };
            std::map<std::string, float> punctual;
            size_t nodes = 0;
            const auto reloaded = RoundtripEdited(lamp, edit_root / "LightsPunctualLamp-area.gltf", [&](SceneFixture &fx) {
                nodes = fx.R.view<const GltfNode>().size();
                for (const auto [e, node] : fx.R.view<const GltfNode>().each()) {
                    if (node.Light == 1u) fx.R.edit<SceneLight>(e).Type = LightType::Rectangle;
                }
                punctual = intensities(fx.R);
            });
            if (!reloaded) return;
            expect(punctual.size() == 4u);
            expect(intensities(reloaded->R) == punctual);
            expect(reloaded->R.view<const SceneLight>().size() == punctual.size());
            expect(reloaded->R.view<const GltfNode>().size() == nodes);
        };
    }

    // External images still require the referenced file after GPU upload, except in a binary file, which embeds them.
    const fs::path box_external = SamplePath("external/glTF-Sample-Assets/Models/BoxTextured/glTF/BoxTextured.gltf");
    if (fs::exists(box_external)) {
        boost::ut::test("external_image_sources") = [&] {
            const auto stage_dir = edit_root / "BoxTextured external";
            const auto staged_gltf = StageSample(box_external, stage_dir);
            const auto staged_png = stage_dir / "CesiumLogoFlat.png";
            expect(fs::exists(staged_png)) << "fixture missing PNG";
            SceneFixture fx;
            if (!Load(staged_gltf, fx)) return;
            const auto only_image = [](const state::Registry &r) {
                const auto images = r.view<const Image>();
                return images.size() == 1u ? &r.get<const Image>(*images.begin()) : nullptr;
            };
            const auto source_file = [&](const state::Registry &r) -> std::optional<fs::path> {
                const auto *image = only_image(r);
                const auto *file = image ? std::get_if<std::string>(&image->Source) : nullptr;
                return file ? std::optional{project::ResolveAsset(r, *file)} : std::nullopt;
            };
            expect(source_file(fx.R) == staged_png) << "external image lost its file";
            ProcessComponentEvents(fx.R); // Update world transforms before saving.
            const auto relocated_path = edit_root / "relocated" / "BoxTextured.gltf";
            fs::create_directories(relocated_path.parent_path());
            if (!Save(relocated_path, fx)) return;
            SceneFixture relocated;
            if (!Load(relocated_path, relocated)) return;
            expect(source_file(relocated.R) == staged_png) << "relocated URI references another file";
            const auto binary_path = edit_root / "relocated" / "BoxTextured.glb";
            const auto png = File::Read(staged_png);
            if (!Save(binary_path, fx) || !expect(png.has_value())) return;
            ProcessComponentEvents(fx.R);
            const auto &textures = fx.R.Resources.get<TextureStore>().Textures;
            expect(textures.size() == 1u && textures.front().Texture) << "image was not uploaded";
            fs::rename(staged_png, stage_dir / "CesiumLogoFlat.png.moved");
            const auto saved = gltf::SaveGltf(stage_dir / "BoxTextured-missing.gltf", fx.R);
            expect(!saved.has_value()) << "missing external image exported";
            if (!saved) expect(saved.error().contains(staged_png.string())) << saved.error();
            SceneFixture binary;
            if (!Load(binary_path, binary)) return;
            const auto *image = only_image(binary.R);
            const auto *embedded = image ? std::get_if<std::vector<std::byte>>(&image->Source) : nullptr;
            expect(embedded && *embedded == *png && image->MimeType == MimeType::PNG) << "binary export lost its image";
        };
    }

    return RunSuites();
}
