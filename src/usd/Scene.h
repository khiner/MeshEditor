#pragma once

#include "CameraTypes.h"
#include "gpu/Transform.h"
#include "gpu/Types.h"
#include "mesh/MeshAttributes.h"
#include "mesh/MeshData.h"
#include "mesh/Subdivision.h"
#include "render/LightComponents.h"
#include "usd/Audio.h"
#include "usd/Geom.h"
#include "usd/Kept.h"
#include "usd/Physics.h"
#include "usd/Skel.h"
#include "usd/Variants.h"

#include <expected>
#include <variant>

// A USD stage read into the meters and Y up of MeshEditor's scene, before any document write.
// With C the stage's scale (`metersPerUnit`) times its up-axis rotation, each local transform M is C M C⁻¹ and each point is C p.
namespace usd {
using numeric::vec2, numeric::vec3, numeric::vec4;

inline constexpr uint32_t NoIndex{~0u};

// The material slot of a mesh's faces or a shape: the bound Material prim, none for an unbound gprim, and its sides.
struct MaterialSlot {
    ShadingOpinions Opinions;
    bool DoubleSided;
    // The constant displayColor and displayOpacity of an unbound gprim, which its generated material takes, or the primvar fallback.
    vec4 DisplayColor{DisplayColorFallback};
    bool Translucent{false}; // An unbound gprim's vertex opacity is below one somewhere
};

inline const std::string &AllMaterialPath(const MaterialSlot &slot) {
    static const std::string empty;
    return slot.Opinions[0] ? *slot.Opinions[0] : empty;
}
inline const std::string &FullMaterialPath(const MaterialSlot &slot) {
    const auto &full = slot.Opinions[1];
    return full && !full->empty() ? *full : AllMaterialPath(slot);
}

// A two-component primvar a bound material can read as a texture coordinate set, in its domain, with v unflipped.
struct Texcoords {
    std::string Name;
    bool Role{false}; // Typed as texture coordinates
    SourceValues<vec2> Values;
    std::vector<float> FlippedV; // 1 - v of each value, rounded once from the stored v
};

enum class MeshKind : uint8_t {
    Polygons,
    Lines,
    Points,
};
struct Subdivision {
    SubdivisionRules Rules;
    std::vector<std::array<uint32_t, 2>> CreaseEdges; // Vertex pairs
    std::vector<float> CreaseSharpness; // By crease edge
    uint32_t Levels{}; // The levels the mesh's Subdivision Surface refines by
};
// A Mesh, BasisCurves or Points gprim converted to MeshEditor's frame, winding and domains.
struct SceneMesh {
    std::string Path; // The gprim's
    MeshData Data;
    MeshAttributes Attrs; // Normals, Colors0 and named attributes, with texture coordinate sets in Texcoords
    std::vector<Texcoords> Texcoords;
    std::vector<uint32_t> FaceSlots; // Slot by face, empty with one slot
    std::vector<MaterialSlot> Slots;
    std::vector<std::string> SubsetNames; // Binding sites after slot zero, which is the gprim itself
    std::optional<Subdivision> Subdivision;
    uint32_t Skin{NoIndex}, BlendShapes{NoIndex}; // In the scene's animation
    MeshKind Kind{MeshKind::Polygons};
    bool Faceted{false}; // Polygons without authored normals shade flat
};

enum class ShapeType : uint8_t {
    Cube,
    Sphere,
    Cylinder,
    Cone,
    Capsule,
    Plane,
};
// A UsdGeom intrinsic shape, along the axis of its prim.
struct Shape {
    ShapeType Type;
    float Size{}, Radius{}, Height{}, Width{}, Length{}; // In meters
    std::optional<float> TopRadius{}; // A Cylinder_1 or Capsule_1 radius at the axis's positive end, in meters
    // The prim-space direction of the generator's X, Y and Z axes, whose Y is the shape's axis.
    std::array<vec3, 3> Orientation{vec3{1, 0, 0}, vec3{0, 1, 0}, vec3{0, 0, 1}};
    MaterialSlot Slot;
};

// A light's link collection over the scene's nodes.
// A node is in it by the rule of the nearest of itself and its ancestors that has one, or by IncludeRoot when none has.
struct Link {
    bool IncludeRoot{true};
    std::vector<std::pair<uint32_t, bool>> Rules; // By node, whether the node and its descendants without a nearer rule are in the collection

    bool operator==(const Link &) const = default;
};
// A UsdLux light in MeshEditor's units, with its link collections.
struct Light {
    SceneLight Value;
    Link LightLink, ShadowLink; // The nodes it illuminates and the nodes that cast its shadows
};
// A DomeLight: its latlong texture file, else a constant color, scaled by its intensity.
struct Dome {
    std::string File; // Resolved
    std::string ColorSpace; // The texture's source encoding
    HeldImage Image;
    vec3 Color;
    float Intensity;
    mat3 Environment; // Takes a world direction to the direction MeshEditor's equirectangular lookup reads the texture at
    Link ShadowLink; // The nodes that block its light
    KeptPrims Kept;
};

// A native instance of a prototype.
struct Instance {
    uint32_t Prototype;
};
// A point instancer's placements of one prototype, in the instancer's space.
struct InstancerPoints {
    uint32_t Prototype;
    std::vector<vec3> Positions, Scales;
    std::vector<vec4> Rotations; // Unit quaternions as x, y, z, w
};
struct PointInstancer {
    std::vector<InstancerPoints> Points; // By prototype with any visible instance
};

// A Skeleton prim.
struct Skeleton {
    uint32_t Index; // In the scene animation's skeletons
};

using NodeContent = std::variant<std::monostate, uint32_t /*SceneMesh index*/, Shape, CameraLens, Light, Instance, PointInstancer, Skeleton>;

// A prim the scene holds.
struct SceneNode {
    std::string Path, Name;
    uint32_t Parent{NoIndex};
    uint32_t Prototype{NoIndex}; // The prototype it belongs to, or none in the scene
    mat4 Transform; // Local, in its parent's space
    std::optional<::Transform> Ops; // The local transform read from its operations' values, which the object takes in place of the matrix's decomposition
    bool Invisible{false}; // Authored invisible, which hides its descendants too
    bool Dropped{false}; // A skeleton that only carries blend shape weights, or an ancestor of a read's root, which loads as no object
    NodeContent Content;
    std::string GprimPath; // A mesh prim path when a mesh is part of its parent node
    std::vector<MaterialSlot> SharedSlots;
    std::string GeometrySource;
    KeptPrims Kept{}; // Of the prim and the prims its node holds
};

// The prims a native instance or a point instancer copies, whose nodes are the roots of one scene subgraph.
struct ScenePrototype {
    std::string Path, Name, InstancePath;
    std::vector<uint32_t> Roots;
};

struct Scene {
    std::vector<SceneNode> Nodes; // Parents before children
    std::vector<SceneMesh> Meshes;
    std::vector<ScenePrototype> Prototypes;
    std::optional<Dome> DomeLight;
    SceneAnimation Animation;
    ScenePhysics Physics;
    std::vector<SceneSound> Sounds;
    SceneVariants Variants;
    std::vector<std::string> Problems; // What the import leaves out or changes, one line each
};

inline std::span<const MaterialSlot> MaterialSlotsOf(const Scene &scene, const SceneNode &node) {
    if (!node.SharedSlots.empty()) return node.SharedSlots;
    if (const auto *shape = std::get_if<Shape>(&node.Content)) return {&shape->Slot, 1u};
    if (const auto *mesh = std::get_if<uint32_t>(&node.Content)) return scene.Meshes[*mesh].Slots;
    return {};
}

// The scene of a stage, reading arrays on the calling thread, the stage's, and converting them on workers.
// A read below a root reads the prims at and below it, with each ancestor a dropped node that parents the root's node.
// Fails when the stage holds nothing to import.
std::expected<Scene, std::string> ReadScene(const Stage &, std::string_view root = {});
} // namespace usd
