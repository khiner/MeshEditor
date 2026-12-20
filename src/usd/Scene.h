#pragma once

#include "CameraTypes.h"
#include "gpu/Transform.h"
#include "gpu/Types.h"
#include "gpu/Vertex.h"
#include "mesh/MeshAttributes.h"
#include "mesh/MeshData.h"
#include "mesh/Subdivision.h"
#include "render/LightComponents.h"
#include "scene/TransformStack.h"
#include "scene/VariantSet.h"
#include "usd/Audio.h"
#include "usd/Geom.h"
#include "usd/Kept.h"
#include "usd/Physics.h"
#include "usd/Skel.h"
#include "usd/Variants.h"

#include <expected>
#include <variant>

// For meter scale and Y-up rotation combined as C, import transforms as C M C⁻¹ and points as C p.
namespace usd {
using numeric::vec2, numeric::vec3, numeric::vec4;

inline constexpr uint32_t NoIndex{~0u};

inline constexpr uint8_t ReadDisplayColor = 1, ReadDisplayOpacity = 2;
struct MaterialSlot {
    ShadingOpinions Opinions;
    bool DoubleSided;
    // Use constant displayColor and displayOpacity or fallback values for generated materials.
    vec4 DisplayColor{DisplayColorFallback};
    uint8_t InstanceReads{};
    bool Translucent{false}; // At least one vertex of an unbound gprim has opacity below one.

    auto DisplayKey() const { return std::tuple{std::array{DisplayColor.x, DisplayColor.y, DisplayColor.z, DisplayColor.w}, DoubleSided, Translucent, InstanceReads}; }
};

inline const std::string &AllMaterialPath(const MaterialSlot &slot) {
    static const std::string empty;
    return slot.Opinions[0] ? *slot.Opinions[0] : empty;
}
inline const std::string &FullMaterialPath(const MaterialSlot &slot) {
    const auto &full = slot.Opinions[1];
    return full && !full->empty() ? *full : AllMaterialPath(slot);
}

// Preserve each two-component primvar's domain and original V.
struct Texcoords {
    std::string Name;
    bool Role{false}; // Typed as texture coordinates
    SourceValues<vec2> Values;
    std::vector<uint32_t> Indices;
    SurfaceInterpolation Interpolation{};
    std::vector<float> FlippedV; // 1 - v of each value, rounded once from the stored v
};

enum class MeshKind : uint8_t {
    Polygons,
    Curves,
    Points,
};
struct Subdivision {
    SubdivisionRules Rules;
    uint32_t Levels{7}, RenderLevels{7};
    bool Limit{true}, EditCage{true}, AnimatedRules{};
};
struct GeometrySamples {
    std::string Prim;
    std::vector<double> Times;
    bool PointsOnly{true}, WidthsOnly{true};
};
struct SceneMesh {
    GeometrySamples Samples{};
    std::string Path;
    MeshData Data;
    MeshAttributes Attrs;
    std::vector<Texcoords> Texcoords;
    std::vector<uint32_t> FaceSlots; // Slot by face, empty with one slot
    std::vector<MaterialSlot> Slots;
    std::vector<std::string> SubsetNames; // Subset bindings follow slot zero for the gprim.
    std::optional<Subdivision> Subdivision;
    uint32_t Skin{NoIndex}, BlendShapes{NoIndex}; // In the scene's animation
    MeshKind Kind{MeshKind::Polygons};
    bool Faceted{false}; // Polygons without authored normals shade flat
};

inline constexpr std::array ShapeTypes{"Cube", "Sphere", "Cylinder", "Cone", "Capsule", "Plane", "Cylinder_1", "Capsule_1"};
std::optional<CustomAttribute> ShapeAttribute(const Primvar &);
enum class ShapeType : uint8_t {
    Cube,
    Sphere,
    Cylinder,
    Cone,
    Capsule,
    Plane,
};
struct Shape {
    ShapeType Type;
    float Size{}, Radius{}, Height{}, Width{}, Length{}; // In meters
    std::optional<float> TopRadius{}; // A Cylinder_1 or Capsule_1 radius at the axis's positive end, in meters
    // Generator basis in prim space with Y along the shape axis.
    std::array<vec3, 3> Orientation{vec3{1, 0, 0}, vec3{0, 1, 0}, vec3{0, 0, 1}};
    MaterialSlot Slot;
    std::vector<CustomAttribute> Attributes;
};

// Use the nearest node or ancestor rule for light links and IncludeRoot otherwise.
using Link = LightCollection<uint32_t>;
struct Light {
    SceneLight Value;
    Link LightLink, ShadowLink;
    std::vector<std::string> Images, Profiles;
    std::string ColorSpace;
    HeldImage Image;
};
// Use the dome's latlong texture or constant color scaled by intensity.
struct Dome {
    std::string File; // Resolved
    std::string ColorSpace; // The texture's source encoding
    HeldImage Image;
    vec3 Color;
    float Intensity;
    mat3 Environment; // World to equirectangular lookup direction
    KeptPrims Kept;
};

using InstanceSet = VariantSet<uint32_t>;
struct Instance {
    uint32_t Prototype;
    std::vector<InstanceSet> Sets{};
};
// A point instancer's placements of one prototype, in the instancer's space.
struct InstancerPoints {
    uint32_t Slot{};
    std::vector<uint32_t> Rows{};
    uint32_t Prototype;
};
struct PointInstancer {
    GeometrySamples Samples{};
    struct Placement {
        ::Transform Pose;
        int32_t Slot;
        int64_t Id{}; // Source row number when the instancer has no authored IDs
    };
    std::vector<Placement> Placements;
    std::vector<CustomAttribute> Attributes; // Indexed in source order before masking and grouping
    bool HasIds{};
    std::vector<int64_t> Invisible, Inactive;
    std::vector<InstancerPoints> Points; // One group per prototype, including empty groups
};

struct Skeleton {
    uint32_t Index; // In the scene animation's skeletons
};

struct SceneCamera {
    CameraOptics Optics;
    std::optional<CameraPlanes> Planes;
};
using NodeContent = std::variant<std::monostate, uint32_t /*SceneMesh index*/, Shape, SceneCamera, Light, Instance, PointInstancer, Skeleton>;

struct SceneNode {
    std::string Path, Name;
    uint32_t Parent{NoIndex};
    uint32_t Prototype{NoIndex}; // NoIndex outside prototypes
    mat4 Transform; // Local, in its parent's space
    bool Invisible{false}; // Hide descendants too.
    bool Dropped{false}; // Skip imported ancestors and weight-only skeletons during object creation.
    NodeContent Content;
    LocalTransformData Local;
    std::vector<AnimationChannel> Tracks;
    std::string GprimPath; // A mesh prim path when a mesh is part of its parent node
    std::vector<MaterialSlot> SharedSlots;
    std::string GeometrySource;
    KeptPrims Kept{}; // Unmapped data for all prims on this node
};

// Prototype roots form one scene subgraph for native and point instances.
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
    std::vector<std::string> Problems; // One entry per omission or conversion
};

template<typename Slot = const MaterialSlot> std::span<Slot> MaterialSlotsOf(auto &scene, auto &node) {
    if (!node.SharedSlots.empty()) return node.SharedSlots;
    if (auto *shape = std::get_if<Shape>(&node.Content)) return {&shape->Slot, 1u};
    if (const auto *mesh = std::get_if<uint32_t>(&node.Content)) return scene.Meshes[*mesh].Slots;
    return {};
}

bool SamplePoints(const Stage &, std::string_view path, Time, bool motion, std::span<Vertex>, Time base = {});
std::expected<SceneMesh, std::string> SampleMesh(const Stage &, std::string_view path, double time, bool motion, Time base = {});
bool UsesOrientationsf(Prim);
void PartitionInstances(PointInstancer &);
std::expected<PointInstancer, std::string> SampleInstances(const Stage &, std::string_view path, double time, bool motion, Time base = {});
// Call on the stage thread to import a subtree with ancestor nodes marked dropped.
// Fail if the stage contains nothing to import.
std::expected<Scene, std::string> ReadScene(const Stage &, std::string_view root = {});
} // namespace usd
