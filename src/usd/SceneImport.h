#pragma once

#include "gpu/PBRMaterial.h"
#include "state/Entity.h"

#include <array>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

struct MeshStore;
struct MeshSource;

namespace usd {
struct Subdivision;
struct SceneMesh;
struct PointInstancer;
struct InstancerPoints;

// Use the same vertex and primvar layout on import and subsequent samples.
void AssignUVs(const SceneMesh &, std::span<std::string, 4> names);
MeshSource TakeMeshSource(SceneMesh &, std::span<std::string, 4> names);
MeshSource InstanceSource(const PointInstancer &, const InstancerPoints &);

// Use vertex ordinals for crease_edge endpoints.
void WriteEdgeCreases(MeshStore &, uint32_t store_id, const Subdivision &);

// Keep silhouette error below a pixel for shapes filling the viewport.
inline constexpr uint32_t ShapeSegments{96};

// Use UsdPreviewSurface defaults with display color as diffuse color and display opacity as opacity.
inline PBRMaterial DisplayColorRecord(PBRMaterial record, vec4 color, MaterialAlphaMode alpha_mode, uint32_t double_sided) {
    record.BaseColorFactor = color, record.MetallicFactor = 0, record.RoughnessFactor = 0.5f, record.AlphaMode = alpha_mode, record.DoubleSided = double_sided;
    return record;
}

inline constexpr std::array<std::string_view, 4> StageExtensions{".usd", ".usda", ".usdc", ".usdz"};

// Return the first camera outside prototypes or Null and report changes and omissions as action warnings.
// Validate the full stage before modifying the document to preserve it on failure.
std::expected<state::Entity, std::string> LoadStage(state::Registry &, const std::filesystem::path &);
// Prefer retained prim paths over names derived from the parent path and object name.
std::string PrimPathOf(const state::Registry &, state::Entity object);
enum class VariantKind { Subgraph,
                         Material,
                         Composed };
// Prim identifies a set on the source stage. PrimPath identifies the target in the editor.
struct ObjectVariantSet {
    state::Entity Owner;
    std::string Prim, PrimPath, Name, Selection;
    std::vector<std::string> Variants;
    VariantKind Kind;
    std::string SourceSelection{};
    std::string Instance{}; // Enclosing native instance path for choices on a proxy.
};
// Use the same choices for the inspector, capture and stage composition.
std::vector<ObjectVariantSet> ObjectVariantSets(const state::Registry &, state::Entity owner);
std::vector<ObjectVariantSet> ObjectVariantSets(const state::Registry &);
// Return the other selections from this file followed by the choice to vary.
struct VariantChoice;
std::vector<VariantChoice> SourceSelections(const state::Registry &, std::span<const ObjectVariantSet>, const ObjectVariantSet &target);
// Reopen the stage with current selections and the requested variant, clearing the set for an empty variant.
// Return the resulting owner or Null when the selection removed it. Convert binding-only sets in place except on instances.
// Otherwise replace the subtree at the object or outermost enclosing SkelRoot and remap external references by prim path.
std::expected<state::Entity, std::string> SelectVariant(state::Registry &, state::Entity object, const std::string &prim, const std::string &set, const std::string &variant);
} // namespace usd
