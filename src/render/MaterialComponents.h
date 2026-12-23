#pragma once

#include "render/RenderSchema.h"
#include "scene/VariantSet.h"

#include <vector>

#include "gpu/PBRMaterial.h"

inline bool HasDisplacementValue(const PBRMaterial &m) { return m.Displacement != 0.f || m.DisplacementUV != vec2{}; }

// Index 0 is the default record for primitives without a material and has no node.
struct Material {
    uint32_t Index;
    std::string Name;
};
// Use Blender preview scene names for preview shapes.
enum class PreviewShape : uint8_t {
    Flat,
    Sphere,
    Cube,
    ShaderBall,
    Cloth,
    Fluid,
};
struct MaterialPreview {
    PreviewShape Shape{PreviewShape::Sphere};
    bool World{false};

    bool operator==(const MaterialPreview &) const = default;
};
template<> inline constexpr field::SpecTable<MaterialPreview> Specs<MaterialPreview>{
    {&MaterialPreview::Shape, {.Help = "Object the preview draws the material on"}},
    {&MaterialPreview::World, {.Help = "Add the active scene's image light and visible dome lights to the preview lighting"}},
};
// The document's names of the texture coordinates textures read, indexed by TextureInfo::TexCoord.
// Names are only appended.
struct TextureUvs {
    std::vector<std::string> Names;
};
// A document without the component lists the first two generated names.
std::vector<std::string> TextureUvNames(const state::Registry &);
uint32_t InternTextureUv(state::Registry &, std::string_view name);
// Preserve unevaluated surface inputs as value words in file order, text or a connected output path.
struct SourceInput {
    std::string Name, Type; // The MaterialX input name and type
    std::vector<uint32_t> Words;
    std::string Text;
    bool Connected;
    bool operator==(const SourceInput &) const = default;
};
// Preserve the MaterialX shader declaration and unevaluated inputs by name.
struct MaterialSource {
    std::string Shader;
    std::vector<SourceInput> Inputs;
    bool operator==(const MaterialSource &) const = default;
};

// Null denotes the default record or a free index.
std::vector<state::Entity> MaterialsByIndex(const state::Registry &);
state::Entity MaterialAt(const state::Registry &, uint32_t index);
// Use the default record for missing or deleted materials.
uint32_t MaterialIndexOf(const state::Registry &, state::Entity material);
// Creates a material whose record takes the lowest free index.
state::Entity AddMaterial(state::Registry &, const PBRMaterial &, std::string name);

// Apply pending assignments in the first event pass in which the mesh draws the primitive, using the default record for missing materials.
struct MeshMaterialAssignment {
    uint32_t PrimitiveIndex;
    state::Entity Material;
};
struct MeshMaterialSlotSelection {
    uint32_t PrimitiveIndex{0};
};

// Prefer a pending assignment over the selected primitive's material and return null for no material.
std::optional<state::Entity> DisplayedMaterial(const state::Registry &, state::Entity mesh_entity);

// Only meshes with declared material variants have this component.
// An empty Active value selects each primitive's default material.
struct MaterialVariants {
    std::vector<std::string> Names;
    std::optional<uint32_t> Active;
};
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

using MaterialVariantSet = VariantSet<MaterialBindings>;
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

// Store OpenPbr inputs with approximate or missing glTF equivalents by open_pbr_surface name.
struct GltfModel {
    PBRMaterial Record;
    std::vector<std::string> Lost;
};
// Preserve glTF records and convert OpenPbr by reversing MaterialX's glTF translation.
GltfModel GltfModelOf(const PBRMaterial &);

namespace mx {
struct Declaration;
struct Port;
} // namespace mx
enum class PbrInput : uint32_t;
const mx::Declaration &SurfaceDeclaration(SurfaceModel);
const mx::Port *SurfacePort(SurfaceModel, PbrInput);
std::string_view SurfaceInputName(PbrInput, SurfaceModel);
uint64_t PbrFeaturesOf(const PBRMaterial &, uint64_t connections);
