#pragma once

#include "gpu/Types.h"
#include "usd/Stage.h"

// Pass prim chains from the first prim below the pseudo-root to the target, with optional property names per prim.
namespace usd {
using ChainNames = std::span<const std::vector<std::string> *const>;

// Return the nearest authored purpose along the chain or default.
std::string ComputedPurpose(std::span<const Prim> chain);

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
// The vectorDataRoleHint of each vdb::VectorType. Reading takes the first type of a role.
inline constexpr std::array<std::string_view, 6> VectorRoleTokens{"None", "Color", "Normal", "Normal", "Vector", "Point"};

// Hydra defaults for unauthored display color and opacity.
inline constexpr vec4 DisplayColorFallback{0.5f, 0.5f, 0.5f, 1.f};
// Sets of display primvars.
inline constexpr uint8_t DisplayColorBit = 1, DisplayOpacityBit = 2;
// UsdGeomCamera defaults and orthographic aperture per unit of half extent.
inline constexpr double CameraFocalLength{50}, CameraHorizontalAperture{20.955}, CameraVerticalAperture{15.2908}, CameraFarClip{1e6}, OrthographicAperturePerUnit{20};

std::string TokenOf(Prim, std::string_view attribute, std::string_view fallback = {});
std::optional<std::string> AuthoredToken(Prim, std::string_view attribute);
// Map non-materialBind face, point and edge sets to named Bool attributes.
bool IsElementSet(Prim subset);

// Prefer connected mtlx surface output over universal output.
std::optional<ShaderOutput> SurfaceOf(Prim material);
// Prefix each custom image attribute with the supplied prefix.
struct HeldImage {
    std::optional<std::string> Name; // Store only names differing from the filename.
    bool Embedded{}; // Embedded image bytes
};
HeldImage HeldImageOf(Prim, std::string_view prefix = {});
} // namespace usd
