#pragma once

#include "gpu/PBRMaterial.h"
#include "state/Entity.h"

#include <array>
#include <expected>
#include <filesystem>
#include <string>
#include <string_view>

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
} // namespace usd
