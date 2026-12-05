#pragma once

#include "Field.h"
#include "render/RenderSchema.h"
#include "state/Entity.h"

#include <span>
#include <string>
#include <vector>

struct PBRMaterial;

// A material node: the index of its record in the material buffer, and its name.
// Index 0 is the default record, which draws a primitive without a material and has no node.
struct Material {
    uint32_t Index;
    std::string Name;
};
// The shape a material's preview draws it on, by the name Blender's preview scene gives it.
enum class PreviewShape : uint8_t {
    Flat,
    Sphere,
    Cube,
    ShaderBall,
    Cloth,
    Fluid,
};
// How a material's preview shows it.
struct MaterialPreview {
    PreviewShape Shape{PreviewShape::Sphere};
    bool World{false}; // Light the preview with the shown scene's image light.

    bool operator==(const MaterialPreview &) const = default;
};
template<> inline constexpr field::SpecTable<MaterialPreview> Specs<MaterialPreview>{
    {&MaterialPreview::Shape, {.Help = "Object the preview draws the material on"}},
    {&MaterialPreview::World, {.Help = "Light the preview with the image light of the active viewport's scene"}},
};
// Each material's entity by record index, with Null at the default record and at free indices.
std::vector<state::Entity> MaterialsByIndex(const state::Registry &);
state::Entity MaterialAt(const state::Registry &, uint32_t index);
// The material's record index, or the default record for no material or a deleted one.
uint32_t MaterialIndexOf(const state::Registry &, state::Entity material);
// Creates a material whose record takes the lowest free index.
state::Entity AddMaterial(state::Registry &, const PBRMaterial &, std::string name);

// A material assignment the next event pass writes to the mesh's primitive materials, where no material is the default record.
struct MeshMaterialAssignment {
    uint32_t PrimitiveIndex;
    state::Entity Material;
};
struct MeshMaterialSlotSelection {
    uint32_t PrimitiveIndex{0};
};

// The material the mesh entity's selected slot shows: its pending assignment, else the mesh's primitive material, where null is no material.
std::optional<state::Entity> DisplayedMaterial(const state::Registry &, state::Entity mesh_entity);

// Presence indicates declared material variants.
// An empty Active value selects each primitive's default material.
struct MaterialVariants {
    std::vector<std::string> Names;
    std::optional<uint32_t> Active;
};
// A mesh's material per primitive for each variant, on a mesh that maps some primitive's material for some variant.
struct MaterialVariantMappings {
    // Materials used without a matching active variant override.
    std::vector<state::Entity> DefaultMaterials;
    // Primitive-major optional material overrides indexed by variant.
    std::vector<std::vector<std::optional<state::Entity>>> Mappings;
};

// Per-mesh-entity: bitmask of PbrFeature bits that are explicitly enabled for that mesh.
// Scene-wide mask = OR of all PbrMeshFeatures + SceneLights bit from "Use Scene Lights".
struct PbrMeshFeatures {
    uint32_t Mask{0};
};
// The PbrFeature bits of the lobes the values and textures of the material records at the indices make live.
uint32_t PbrFeaturesOf(std::span<const PBRMaterial> materials, std::span<const uint32_t> material_indices);
