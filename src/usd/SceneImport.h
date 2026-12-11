#pragma once

#include "gpu/PBRMaterial.h"
#include "state/Entity.h"

#include <array>
#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

struct MeshStore;

namespace usd {
struct Subdivision;

// Writes each crease edge's sharpness to the record's `crease_edge` attribute, whose vertices are the record's vertex ordinals.
void WriteEdgeCreases(MeshStore &, uint32_t store_id, const Subdivision &);

// The segments around the axis of the mesh a curved shape loads as, which keep its silhouette within a fraction of a pixel when it fills the view.
inline constexpr uint32_t ShapeSegments{96};

// The record of the material a load generates for a gprim's display color: the base record with UsdPreviewSurface's fallbacks, the display color as its diffuse color and the display opacity as its opacity.
inline PBRMaterial DisplayColorRecord(PBRMaterial record, vec4 color, MaterialAlphaMode alpha_mode, uint32_t double_sided) {
    record.BaseColorFactor = color, record.MetallicFactor = 0, record.RoughnessFactor = 0.5f, record.AlphaMode = alpha_mode, record.DoubleSided = double_sided;
    return record;
}

// The file extensions of the stages LoadStage reads.
inline constexpr std::array<std::string_view, 4> StageExtensions{".usd", ".usda", ".usdc", ".usdz"};

// Adds a USD stage's prims, materials and lights to the document, and returns the first camera object outside prototypes, or Null.
// Reads and validates the whole stage before the first document write, so a failed load leaves the document unchanged.
// Reports what the load leaves out or changes as action warnings.
std::expected<state::Entity, std::string> LoadStage(state::Registry &, const std::filesystem::path &);
// The path of the prim the object exports as: the path it loaded from when it keeps one, else its parent's path and its name as a prim name.
std::string PrimPathOf(const state::Registry &, state::Entity object);
// A variant set on an object, which a SelectVariant action of the owner switches with the set's USD prim, or with no prim for a material variant set.
struct ObjectVariantSet {
    state::Entity Owner;
    std::string Prim, PrimPath, Name, Selection; // PrimPath is the set's prim's path, which for a material variant set is its owner's
    std::vector<std::string> Variants;
};
// The material variant sets of objects, and the sets of the USD prims objects load from outside native prototypes.
std::vector<ObjectVariantSet> ObjectVariantSets(const state::Registry &);
// Selects the variant of the set of the prim the object keeps, or none for an empty variant, by reading the object's prims again from its stage's file with the document's selections.
// A set whose variants differ only in material bindings becomes a material variant set of its prim's object, which stays, unless the object is an instance.
// Otherwise the read replaces the object and its descendants, or those of the outermost SkelRoot object above it, and references to them from elsewhere move to the objects of the same prims.
std::expected<void, std::string> SelectVariant(state::Registry &, state::Entity object, const std::string &prim, const std::string &set, const std::string &variant);
} // namespace usd
