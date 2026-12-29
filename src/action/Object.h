#pragma once

#include "gpu/Element.h"
#include "gpu/PBRMaterial.h"

#include "CameraTypes.h"
#include "action/Core.h"
#include "mesh/PrimitiveType.h"
#include "object/ObjectCreateInfo.h"
#include "render/LightComponents.h"
#include "viewport/ViewportInteractionState.h"
#include "volume/FogVoxels.h"

#include <filesystem>
#include <span>

namespace graph {
enum class ShadeMode : uint8_t;
} // namespace graph

namespace action::object {
struct SetMeshLight {
    bool Enabled;
    Target Target{OnActive{}};
};
struct SetLightType {
    LightType Type;
    Target Target{OnActive{}};
};
// Preserve view size at the distance to the origin when switching projection.
struct SetProjection {
    bool Orthographic;
    Target Target{OnActive{}};
};
struct EditPlanes {
    state::Entity Camera;
    enum Kind : uint8_t { Set,
                          Add,
                          Remove,
                          ToggleKey } Operation;
    uint32_t Index{};
    numeric::vec4 Value{};
};
struct AddOutput {
    std::string Parent;
    OutputKind Kind{};
    OutputChannel Channel{};
    state::Entity Copy{state::Null};
};
struct EditOutput {
    std::string Path;
    std::unique_ptr<OutputDefinition> Value; // Null deletes an unreferenced definition.
};
struct SetActiveOutput {
    std::string Path;
};
struct Delete {
    bool VisibleOnly{};
};
struct Duplicate {
    bool VisibleOnly{};
};
struct DuplicateLinked {
    bool VisibleOnly{};
};
// Place an instancing Empty at the current scene's origin.
struct Instantiate {
    state::Entity Subgraph;
};
struct SetVisible {
    bool Visible;
    Target Target{OnSelected{}};
};
// In angle mode, mark edges sharp above the dihedral threshold in radians.
struct ShadeSelected {
    graph::ShadeMode Mode;
    float Angle{};
};
// Vertex selections apply to every edge touching a selected vertex.
struct SetSelectedSharp {
    Element Element;
    bool Sharp;
};
struct ParentToActive {};
struct RequestRig {};
struct RequestSkin {};
struct ClearParent {
    Target Target{OnSelected{}};
};
struct SetParent {
    state::Entity Entity, Parent;
};
// Path is a glTF binary file with a skinned mesh.
struct ApplyRig {
    state::Entity Object;
    std::filesystem::path Path;
};
// Path is a glTF binary file with a skinned mesh, whose joints are named by the armature's bone indices.
// Bind is the transform from mesh space to armature space at the object's prior placement.
struct ApplySkin {
    state::Entity Object, Armature;
    std::filesystem::path Path;
    std::unique_ptr<Affine> Bind;
};
// Adds an Unwrap node first when the mesh lacks texture coordinates.
struct PaintFromImage {
    state::Entity Object;
    std::filesystem::path Path;
};
struct AddEmpty {
    std::unique_ptr<ObjectCreateInfo> Info;
    bool Sound{};
};
struct AddArmature {
    std::unique_ptr<ObjectCreateInfo> Info;
};
struct AddCamera {
    std::unique_ptr<ObjectCreateInfo> Info;
};
struct AddLight {
    std::unique_ptr<ObjectCreateInfo> Info;
    LightType Type{LightType::Point};
};
struct AddMeshPrimitive {
    PrimitiveParameters Parameters;
    std::unique_ptr<MeshObjectCreateInfo> Info;
};
struct AddVolumeBox {
    std::unique_ptr<MeshObjectCreateInfo> Info;
};
struct ImportMesh {
    std::filesystem::path Path;
    std::unique_ptr<MeshObjectCreateInfo> Info;
};
// Interpret Offset in bytes within the material buffer record.
template<typename T>
struct UpdateMaterial {
    state::Entity Material;
    uint16_t Offset;
    T Value;
};
// Set a texture's coordinates by name. Offset addresses its TexCoord field.
struct SetTextureUv {
    state::Entity Material;
    uint16_t Offset;
    std::string Name;
};
template<typename T> inline constexpr bool IsUpdateMaterial = false;
template<typename T> inline constexpr bool IsUpdateMaterial<UpdateMaterial<T>> = true;
// Targets the mesh entity.
struct SetMaterialSlotSelection {
    uint32_t PrimitiveIndex;
    Target Target{OnActive{}};
};
// A null material restores the default slot on the mesh entity.
struct SetMaterialAssignment {
    uint32_t PrimitiveIndex;
    state::Entity Material;
    Target Target{OnActive{}};
};

// Activate the added material or assign it to a specified primitive slot without changing selection.
struct AddMaterial {
    std::optional<uint32_t> PrimitiveIndex{};
    Target Target{OnActive{}};
};
struct AddImage {
    std::filesystem::path Path;
    state::Entity Replace{state::Null};
    bool Sequence{}, Tiled{};
    std::unique_ptr<std::string> Name{std::make_unique<std::string>()}; // Empty for the file's name. A null pointer does not encode.
};
struct SetUdim {
    std::filesystem::path Path;
    state::Entity Set{state::Null};
    uint32_t Tile{}; // Zero discovers the set from one tile.
};

using Action = std::variant<
    Delete, Duplicate, DuplicateLinked, Instantiate, SetVisible, ShadeSelected,
    SetSelectedSharp,
    ParentToActive, ClearParent, SetParent, RequestRig, RequestSkin, ApplyRig, PaintFromImage, ApplySkin,
    AddEmpty, AddArmature, AddCamera, AddLight, AddMeshPrimitive, AddVolumeBox, ImportMesh,
    SetMaterialSlotSelection, SetMaterialAssignment,
    AddMaterial, AddImage, SetUdim,
    UpdateMaterial<float>, UpdateMaterial<vec2>, UpdateMaterial<vec3>, UpdateMaterial<vec4>, UpdateMaterial<uint16_t>, UpdateMaterial<uint32_t>, UpdateMaterial<MaterialAlphaMode>, UpdateMaterial<ThicknessShape>, UpdateMaterial<SurfaceModel>, UpdateMaterial<ColorChannel>, SetTextureUv,
    SetMeshLight, SetLightType, SetProjection, EditPlanes, AddOutput, EditOutput, SetActiveOutput, PatchFields<FogVoxels, float>>;

void Apply(state::Registry &, const Action &);
// Copy both geometry graph and drawn record.
state::Entity CopyGeometry(state::Registry &, state::Entity geometry);
// Null for placed entities, sub-elements and bones.
state::Entity GraphMeshOf(const state::Registry &, state::Entity object);
// Assign a material made from the file `painted`, and delete the one made from the node's previous file `before`, if any.
void GivePaintedTextures(state::Registry &, std::span<const state::Entity> meshes, const std::filesystem::path &painted, const std::filesystem::path &before);
} // namespace action::object
namespace action {
void Append(Destination, object::Action);
}
