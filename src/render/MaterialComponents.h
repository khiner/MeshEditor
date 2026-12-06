#pragma once

#include "Field.h"
#include "render/RenderSchema.h"
#include "state/Entity.h"

#include <map>
#include <span>
#include <string>
#include <vector>

#include "gpu/PBRMaterial.h"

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
// The primvar name of each texture coordinate set the material reads, by set index.
struct MaterialUvSets {
    std::vector<std::string> Names;
};
// The primvar name of a coordinate set index where a material holds none: "st" for the first set, and "st<index>" for the others.
std::string UvSetName(uint32_t index);
// A surface input of a material's source shader that neither its record nor its graph computes, with its source: a value's words in file order or its text, or the path of the output it connects to.
struct SourceInput {
    std::string Name, Type; // The MaterialX input name and type
    std::vector<uint32_t> Words;
    std::string Text;
    bool Connected;
    bool operator==(const SourceInput &) const = default;
};
// The source shader of a material built from a shading network, by its MaterialX declaration, and its inputs the material does not compute, by name.
// The material's displacement, kept as an input named displacement, is no input of the shader, which is empty where it is the only input.
struct MaterialSource {
    std::string Shader;
    std::vector<SourceInput> Inputs;
    bool operator==(const MaterialSource &) const = default;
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

// A material opinion addresses one slot of a placed object or a source object of an instance.
enum class BindingPurpose : uint8_t { All,
                                      Full,
                                      Preview };
struct MaterialBindingSlot {
    state::Entity Object;
    uint32_t Slot;
    BindingPurpose Purpose{BindingPurpose::All};
    auto operator<=>(const MaterialBindingSlot &) const = default;
};
using MaterialBindings = std::map<MaterialBindingSlot, state::Entity>;

struct MaterialVariantSet {
    std::string Name, Selection;
    std::map<std::string, MaterialBindings, std::less<>> Variants;
};
// A placed object owns its base binding overrides and independently selected sets.
struct ObjectMaterialVariants {
    MaterialBindings Base;
    std::vector<MaterialVariantSet> Sets; // Strongest first
};

// All authored opinions, including unselected finishes that may need geometry attributes.
template<class Visit>
void ForEachMaterialBinding(const ObjectMaterialVariants &materials, Visit visit) {
    const auto apply = [&](const MaterialBindings &bindings) {
        for (const auto &[slot, material] : bindings) visit(slot, material);
    };
    apply(materials.Base);
    for (const auto &set : materials.Sets) {
        for (const auto &[_, bindings] : set.Variants) apply(bindings);
    }
}

// A record in glTF's model, and the inputs of the OpenPbr record it came from that glTF holds only approximately or not at all, by their open_pbr_surface names.
struct GltfModel {
    PBRMaterial Record;
    std::vector<std::string> Lost;
};
// The record a glTF material holds of a record: a glTF record as it is, and an OpenPbr record through the reverse of MaterialX's translation to OpenPBR.
GltfModel GltfModelOf(const PBRMaterial &);

// The PbrFeature bits of the lobes the record's values and textures make live.
uint32_t PbrFeaturesOf(const PBRMaterial &);
