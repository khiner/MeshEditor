#pragma once

#include "gpu/Types.h"
#include "usd/Stage.h"

#include <array>
#include <map>
#include <span>
#include <variant>

// UsdGeom, UsdShade and UsdSkel rules, read through a stage with no schema knowledge.
// A prim's chain is the prim with its ancestors below the pseudo-root, the root first and the prim last.
// The rules that read the properties of every chain prim take each prim's property names, or read them when given none.
namespace usd {
using ChainNames = std::span<const std::vector<std::string> *const>;

// The purpose of the chain's last prim: its own authored purpose, else the nearest ancestor's, else `default`.
std::string ComputedPurpose(std::span<const Prim> chain);

enum class MaterialPurpose : uint8_t {
    All,
    Full,
    Preview,
    Physics,
};
inline constexpr std::array<std::string_view, 4> MaterialRelationships{"material:binding", "material:binding:full", "material:binding:preview", "material:binding:physics"};
// The Material prim bound to the chain's last prim for the purpose, else the one bound for all purposes.
// A binding of an ancestor is weaker than a descendant's unless the ancestor's binding is stronger than descendants.
// At each prim, a direct binding is weaker than a collection binding that includes the prim.
std::optional<Prim> BoundMaterial(std::span<const Prim> chain, MaterialPurpose, ChainNames = {});
// The Material prim bound to the prim at the path, through the chain of it and its ancestors the stage holds, absent when the stage holds none of them.
std::optional<Prim> BoundMaterial(const Stage &, std::string_view path, MaterialPurpose);

inline constexpr std::array ShadingPurposes{MaterialPurpose::All, MaterialPurpose::Full, MaterialPurpose::Preview};
using ShadingOpinions = std::array<std::optional<std::string>, ShadingPurposes.size()>;
// The resolved binding for each shading purpose, including an authored empty relationship.
ShadingOpinions MaterialOpinions(std::span<const Prim>, ChainNames = {});
ShadingOpinions MaterialOpinions(const Stage &, std::string_view path);

enum class Expansion : uint8_t {
    Exclude,
    ExplicitOnly,
    ExpandPrims,
    ExpandPrimsAndProperties,
};
// The rule of each path a collection names, merging the collections it includes, and the path expressions of those that name none.
struct Membership {
    std::map<std::string, Expansion, std::less<>> Rules;
    std::vector<std::string> Expressions;
};
// Whether the collection `<prim>.collection:<name>` includes the prim path.
bool CollectionIncludes(const Stage &, std::string_view collection, std::string_view path);
// The membership of a light's link collection, `lightLink` or `shadowLink`, which the light holds built in and which includes the root unless it authors otherwise.
Membership LightLinkMembership(const Stage &, std::string_view light_path, std::string_view name);
// Whether the membership includes the prim path.
bool Includes(const Membership &, std::string_view path);

// A primvar of a gprim: one of its own, or a constant one an ancestor authors.
struct Primvar {
    std::string Name, Interpolation;
    Attribute Value;
    std::optional<Attribute> Indices;
    uint32_t ElementSize;
    Prim Owner;
};
// The primvars of the chain's last prim, sorted by name.
std::vector<Primvar> PrimvarsOf(std::span<const Prim> chain, ChainNames = {});

// A skinned prim of a skeleton binding, with the skeleton's joint index of each of its joints when it orders them otherwise.
struct SkinTarget {
    Prim Target;
    std::string Path; // The target's path, which is a proxy path below an instance
    Matrix4d GeomBind;
    std::optional<std::vector<std::string>> Joints;
    std::vector<int32_t> JointMap; // Skeleton joint of each of the target's joints, empty when they match
};
// A skeleton with the boundable prims below a SkelRoot that bind it.
struct SkeletonBinding {
    Prim Skeleton;
    std::string Path; // The path the bindings name, which is a proxy path below an instance
    std::vector<std::string> Joints;
    std::vector<SkinTarget> Targets;
};
// The skeleton bindings of the active defined prims below the chain's SkelRoot, through instances, in the order a prim below first binds each skeleton.
std::vector<SkeletonBinding> SkeletonBindings(std::span<const Prim> root_chain);

// The tokens of each SubdivisionScheme, BoundaryInterpolation, FaceVaryingInterpolation and TriangleSubdivision, which a mesh's subdivision attributes hold.
inline constexpr std::array<std::string_view, 2> SubdivisionSchemeTokens{"catmullClark", "bilinear"};
inline constexpr std::array<std::string_view, 3> BoundaryTokens{"none", "edgeOnly", "edgeAndCorner"};
inline constexpr std::array<std::string_view, 6> FaceVaryingTokens{"none", "cornersOnly", "cornersPlus1", "cornersPlus2", "boundaries", "all"};
inline constexpr std::array<std::string_view, 2> TriangleSubdivisionTokens{"catmullClark", "smooth"};

// The display color and opacity of a gprim that authors neither, as Hydra draws it.
inline constexpr vec4 DisplayColorFallback{0.5f, 0.5f, 0.5f, 1.f};
// UsdGeomCamera's fallback focal length, apertures and far clipping distance, and the aperture of an orthographic camera per scene unit of its half extent.
inline constexpr double CameraFocalLength{50}, CameraHorizontalAperture{20.955}, CameraVerticalAperture{15.2908}, CameraFarClip{1e6}, OrthographicAperturePerUnit{20};

// A uniform or default-time token value, or the fallback.
std::string TokenOf(Prim, std::string_view attribute, std::string_view fallback = {});
// The token value of an attribute that a layer authors.
std::optional<std::string> AuthoredToken(Prim, std::string_view attribute);
// Whether the GeomSubset is a face, point or edge set of a family other than materialBind, which a mesh holds as a Bool attribute of the subset's name.
bool IsElementSet(Prim subset);

// A property of a prim, by its full name such as `inputs:file`.
struct Property {
    Prim Owner;
    std::string Name;
};
// An output of a shader prim.
struct ShaderOutput : Property {};
// What produces an input's value: none, the input itself or an interface input it connects through, whose authored value it takes, or a shader output.
using InputSource = std::variant<std::monostate, Property, ShaderOutput>;
// The source of an input or output, following its connection through node graph outputs and interface inputs as UsdShade's value-producing attributes do.
// Of several connections, the first that reaches a source gives it, and an input or an attribute in MeshEditor's namespace whose connections reach none produces its own authored value or time samples.
InputSource SourceOf(Prim, std::string_view property);
// The shader output a material's surface reads: through the `mtlx` render context's surface output when it connects, and else the universal one.
std::optional<ShaderOutput> SurfaceOf(Prim material);
// The color space of a prim's attribute as UsdColorSpaceAPI resolves it, by its Color Interop Forum name.
// The attribute's own `colorSpace` metadata gives it, else the `colorSpace:name` of the nearest of the prim and its ancestors that applies the API and authors one, else it is empty, which is linear Rec. 709.
std::string ColorSpaceOf(Prim, Attribute);
// What MeshEditor's attributes of a prim hold for the image of a file the prim reads, each attribute named by the prefix and its own name.
struct HeldImage {
    std::optional<std::string> Name; // The image's name, where it differs from the name of its file
    bool Embedded{}; // The document holds the image's bytes
};
HeldImage HeldImageOf(Prim, std::string_view prefix = {});
} // namespace usd
