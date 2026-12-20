#pragma once

#include "gpu/Types.h"
#include "usd/Stage.h"

#include <array>
#include <map>
#include <span>
#include <variant>

// Pass prim chains from the first prim below the pseudo-root to the target, with optional property names per prim.
namespace usd {
using ChainNames = std::span<const std::vector<std::string> *const>;

// Return the nearest authored purpose along the chain or default.
std::string ComputedPurpose(std::span<const Prim> chain);

enum class MaterialPurpose : uint8_t {
    All,
    Full,
    Preview,
    Physics,
};
inline constexpr std::array<std::string_view, 4> MaterialRelationships{"material:binding", "material:binding:full", "material:binding:preview", "material:binding:physics"};
// Prefer purpose-specific bindings to all-purpose bindings and collection bindings to direct ones at the same prim.
// Descendants override ancestors unless an ancestor explicitly overrides descendants.
std::optional<Prim> BoundMaterial(std::span<const Prim> chain, MaterialPurpose, ChainNames = {});
// Return no binding when the stage contains neither the prim nor an ancestor.
std::optional<Prim> BoundMaterial(const Stage &, std::string_view path, MaterialPurpose);

inline constexpr std::array ShadingPurposes{MaterialPurpose::All, MaterialPurpose::Full, MaterialPurpose::Preview};
using ShadingOpinions = std::array<std::optional<std::string>, ShadingPurposes.size()>;
// Include authored empty relationships per shading purpose.
ShadingOpinions MaterialOpinions(std::span<const Prim>, ChainNames = {});
ShadingOpinions MaterialOpinions(const Stage &, std::string_view path);

enum class Expansion : uint8_t {
    Exclude,
    ExplicitOnly,
    ExpandPrims,
    ExpandPrimsAndProperties,
};
// Merge nested collection rules and retain path expressions for collections without named paths.
struct Membership {
    const Stage *Owner{};
    std::string PrimPath;
    bool ExplicitOnly{};
    mutable std::string Unsupported;
    std::map<std::string, Expansion, std::less<>> Rules;
    std::vector<std::string> Expressions;
};
bool CollectionIncludes(const Stage &, std::string_view collection, std::string_view path);
// LightLink and shadowLink include the root by default.
Membership LightLinkMembership(const Stage &, std::string_view light_path, std::string_view name);
bool Includes(const Membership &, std::string_view path);

// Only constant primvars can be inherited.
struct Primvar {
    std::string Name, Interpolation;
    Attribute Value;
    std::optional<Attribute> Indices;
    uint32_t ElementSize;
    Prim Owner;
};
std::optional<Primvar> PrimvarOf(Prim, std::string_view property, bool inherited = false);
std::vector<Prim> PrimChain(const Stage &, std::string_view path);
// Sort primvars by name.
std::vector<Primvar> PrimvarsOf(std::span<const Prim> chain, ChainNames = {});

// Map each target joint to its skeleton index when the orders differ.
struct SkinTarget {
    Prim Target;
    std::string Path; // Use proxy paths below instances.
    Matrix4d GeomBind;
    std::vector<Primvar> SkinPrimvars;
    std::optional<std::vector<std::string>> Joints;
    std::vector<int32_t> JointMap; // Target-to-skeleton joint indices or empty for matching orders.
};
struct SkeletonBinding {
    Prim Skeleton;
    std::string Path;
    std::vector<std::string> Joints;
    std::vector<SkinTarget> Targets;
};
// Return bindings in first-use order across active, defined prims and instance proxies below SkelRoot.
std::vector<SkeletonBinding> SkeletonBindings(std::span<const Prim> root_chain);

inline constexpr std::array<std::string_view, 3> SubdivisionSchemeTokens{"catmullClark", "bilinear", "loop"};
inline constexpr std::array<std::string_view, 3> BoundaryTokens{"none", "edgeOnly", "edgeAndCorner"};
inline constexpr std::array<std::string_view, 6> FaceVaryingTokens{"none", "cornersOnly", "cornersPlus1", "cornersPlus2", "boundaries", "all"};
inline constexpr std::array<std::string_view, 2> TriangleSubdivisionTokens{"catmullClark", "smooth"};

// Hydra defaults for unauthored display color and opacity.
inline constexpr vec4 DisplayColorFallback{0.5f, 0.5f, 0.5f, 1.f};
// UsdGeomCamera defaults and orthographic aperture per unit of half extent.
inline constexpr double CameraFocalLength{50}, CameraHorizontalAperture{20.955}, CameraVerticalAperture{15.2908}, CameraFarClip{1e6}, OrthographicAperturePerUnit{20};

std::string TokenOf(Prim, std::string_view attribute, std::string_view fallback = {});
std::optional<std::string> AuthoredToken(Prim, std::string_view attribute);
// Map non-materialBind face, point and edge sets to named Bool attributes.
bool IsElementSet(Prim subset);

// Use fully qualified names such as inputs:file.
struct Property {
    Prim Owner;
    std::string Name;
};
struct ShaderOutput : Property {};
using InputSource = std::variant<std::monostate, Property, ShaderOutput>;
// Follow graph outputs and interface inputs to the first connected source.
// Unresolved inputs and mesheditor: attributes use their own authored values or samples.
InputSource SourceOf(Prim, std::string_view property);
// Prefer connected mtlx surface output over universal output.
std::optional<ShaderOutput> SurfaceOf(Prim material);
// Return the attribute colorSpace or nearest colorSpace:name authored through UsdColorSpaceAPI in Color Interop Forum notation.
// Empty means linear Rec. 709.
std::string ColorSpaceOf(Prim, Attribute);
// Prefix each custom image attribute with the supplied prefix.
struct HeldImage {
    std::optional<std::string> Name; // Store only names differing from the filename.
    bool Embedded{}; // Embedded image bytes
};
HeldImage HeldImageOf(Prim, std::string_view prefix = {});
} // namespace usd
