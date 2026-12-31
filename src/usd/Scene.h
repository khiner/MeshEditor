#pragma once

#include "CameraTypes.h"
#include "gpu/Vertex.h"
#include "mesh/MeshAttributes.h"
#include "mesh/MeshData.h"
#include "mesh/PrimitiveType.h"
#include "mesh/Splats.h"
#include "mesh/Subdivision.h"
#include "render/LightComponents.h"
#include "scene/VariantSet.h"
#include "usd/Audio.h"
#include "usd/Physics.h"
#include "usd/Skel.h"
#include "usd/Variants.h"
#include "volume/VoxelGrid.h"

// For meter scale and Y-up rotation combined as C, import transforms as C M C⁻¹ and points as C p.
namespace usd {
using numeric::vec2, numeric::vec3, numeric::vec4;

using numeric::Matrix4;

inline constexpr uint32_t NoIndex{~0u};

struct MaterialSlot {
    ShadingOpinions Opinions;
    bool DoubleSided;
    // Use constant displayColor and displayOpacity or fallback values for generated materials.
    vec4 DisplayColor{DisplayColorFallback};
    uint8_t InstanceReads{};
    uint8_t HeldDisplay{}; // The primvars that a bound gprim keeps
    bool Translucent{false}; // At least one vertex of an unbound gprim has opacity below one.
    // Of a volume, and whether it has an emission field.
    bool Volume{false}, Emission{false};

    auto DisplayKey(bool unbound = true) const { return std::tuple{unbound, std::array{DisplayColor.x, DisplayColor.y, DisplayColor.z, DisplayColor.w}, DoubleSided, Translucent, HeldDisplay, InstanceReads, Volume, Emission}; }
};

inline const std::string &AllMaterialPath(const MaterialSlot &slot) {
    static const std::string empty;
    return slot.Opinions[0] ? *slot.Opinions[0] : empty;
}
inline const std::string &FullMaterialPath(const MaterialSlot &slot) {
    const auto &full = slot.Opinions[1];
    return full && !full->empty() ? *full : AllMaterialPath(slot);
}

enum class MeshKind : uint8_t {
    Polygons,
    Curves,
    Points,
    Splats,
    Volume,
};
struct Subdivision {
    SubdivisionRules Rules;
    uint32_t Levels{7}, RenderLevels{7};
    bool Limit{true}, EditCage{true}, AnimatedRules{};
};
struct GeometrySamples {
    std::string Prim;
    std::vector<double> Times;
    bool PointsOnly{true}, WidthsOnly{true}, ClipsOnly{true}, HasClips{};
};
struct SceneMesh {
    GeometrySamples Samples{};
    std::string Path;
    MeshData Data;
    MeshAttributes Attrs;
    std::optional<SplatSource> Splats; // In place of Data, with every attribute
    std::vector<uint32_t> FaceSlots; // Slot by face, empty with one slot
    std::vector<MaterialSlot> Slots;
    std::vector<std::string> SubsetNames; // Subset bindings follow slot zero for the gprim.
    std::optional<Subdivision> Subdivision;
    uint32_t Skin{NoIndex}, BlendShapes{NoIndex}; // In the scene's animation
    MeshKind Kind{MeshKind::Polygons};
    std::vector<VoxelGrid> Fields; // Without contents
    std::set<std::string> FieldFiles; // At every time sample
    bool Faceted{false}; // Polygons without authored normals shade flat
};

inline constexpr std::string_view SurfletKernel{"ParticleFieldKernelGaussianSurfletAPI"};
inline constexpr std::string_view SplatNames[]{"positions", "positionsh", "orientations", "orientationsh", "scales", "scalesh", "opacities", "opacitiesh", "radiance:sphericalHarmonicsDegree", "radiance:sphericalHarmonicsCoefficients", "radiance:sphericalHarmonicsCoefficientsh", "sortingModeHint"};
bool IsSplatCloud(Prim); // Whether the prim is a particle field of Gaussians
// Read a cloud's splats in meters with Y up, or nothing without positions.
std::optional<SplatSource> ReadSplats(Prim, const Conversion &, Time, const std::function<void(std::string)> &problem);

inline constexpr std::array ShapeTypes{"Cube", "Sphere", "Cylinder", "Cone", "Capsule", "Plane", "Cylinder_1", "Capsule_1"};
std::optional<CustomAttribute> ShapeAttribute(const Primvar &);
struct Shape {
    PrimitiveParameters Parameters;
    // Generator basis in prim space with Y along the shape axis.
    std::array<vec3, 3> Orientation{vec3{1, 0, 0}, vec3{0, 1, 0}, vec3{0, 0, 1}};
    MaterialSlot Slot;
    std::vector<AnimationChannel> Tracks;
    std::vector<CustomAttribute> Attributes;
};

struct Light {
    SceneLight Value;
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
using NodeContent = std::variant<std::monostate, uint32_t /*SceneMesh index*/, Shape, SceneCamera, Instance, PointInstancer, Skeleton>;

struct SceneNode {
    std::string Path, Name;
    uint32_t Parent{NoIndex};
    uint32_t ParentJoint{NoIndex}; // The joint of the parent node's skeleton that holds this node
    uint32_t Prototype{NoIndex}; // NoIndex outside prototypes
    mat4 Transform; // Local, in its parent's space
    std::optional<bool> Visible; // Authored inherited and an absent opinion are distinct.
    float FogVoxelSize{}; // Zero if unauthored
    bool Dropped{false}; // Skip imported ancestors and weight-only skeletons during object creation.
    NodeContent Content;
    uint32_t LightIndex{NoIndex}; // A Mesh can also be a light.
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
    std::vector<Light> Lights;
    std::map<std::string, std::vector<SiteBinding>> Bindings;
    std::map<std::string, KeptPrim> Outputs;
    std::map<std::string, CollectionFields> Collections; // Collection property path to ordered inputs
    const Light *LightOf(const SceneNode &node) const { return node.LightIndex == NoIndex ? nullptr : &Lights[node.LightIndex]; }
    std::vector<ScenePrototype> Prototypes;
    std::optional<Dome> DomeLight;
    SceneAnimation Animation;
    std::map<uint32_t, ValueClips> Clips;
    struct ClipTrack {
        uint32_t Node;
        ChannelTarget Target;
    };
    std::multimap<std::string, ClipTrack> ClipTracks;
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
std::expected<Scene, std::string> ReadScene(const Stage &, std::string_view root = {}, std::optional<double> origin = {});
} // namespace usd
