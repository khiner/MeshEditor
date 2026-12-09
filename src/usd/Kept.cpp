#include "usd/Kept.h"
#include "usd/Geom.h"
#include "usd/Physics.h"

#include <algorithm>
#include <array>

namespace usd {
namespace {
// Prim metadata that composition consumes or that the load maps.
constexpr std::array<std::string_view, 15> MappedPrimFields{"specifier", "typeName", "apiSchemas", "references", "payload", "inherits", "specializes", "variantSetNames", "variantSelection", "variants", "clips", "clipSets", "instanceable", "active", "displayName"};
// Property metadata held in a kept property's own fields.
constexpr std::array<std::string_view, 8> PropertyFields{"typeName", "custom", "variability", "default", "timeSamples", "connectionPaths", "targetPaths", "spline"};

using Names = std::span<const std::string_view>;
constexpr std::array<std::string_view, 7> GprimNames{"doubleSided", "orientation", "extent", "primvars:displayColor", "primvars:displayColor:indices", "primvars:displayOpacity", "primvars:displayOpacity:indices"};
constexpr std::array<std::string_view, 15> MeshNames{"points", "normals", "faceVertexCounts", "faceVertexIndices", "subdivisionScheme", "interpolateBoundary", "faceVaryingLinearInterpolation", "triangleSubdivisionRule", "holeIndices", "cornerIndices", "cornerSharpnesses", "creaseIndices", "creaseLengths", "creaseSharpnesses", "subsetFamily:materialBind:familyType"};
constexpr std::array<std::string_view, 6> CurveNames{"points", "normals", "curveVertexCounts", "type", "wrap", "basis"};
constexpr std::array<std::string_view, 2> PointNames{"points", "normals"};
constexpr std::array<std::string_view, 1> CubeNames{"size"};
constexpr std::array<std::string_view, 1> SphereNames{"radius"};
constexpr std::array<std::string_view, 3> AxialNames{"radius", "height", "axis"};
constexpr std::array<std::string_view, 4> TwoRadiiNames{"radiusTop", "radiusBottom", "height", "axis"};
constexpr std::array<std::string_view, 3> PlaneNames{"width", "length", "axis"};
constexpr std::array<std::string_view, 5> CameraNames{"projection", "focalLength", "horizontalAperture", "verticalAperture", "clippingRange"};
constexpr std::array<std::string_view, 7> LightNames{"inputs:intensity", "inputs:exposure", "inputs:color", "inputs:enableColorTemperature", "inputs:colorTemperature", "inputs:normalize", "inputs:shadow:enable"};
constexpr std::array<std::string_view, 1> DistantNames{"inputs:angle"};
constexpr std::array<std::string_view, 4> SphereLightNames{"inputs:radius", "treatAsPoint", "inputs:shaping:cone:angle", "inputs:shaping:cone:softness"};
constexpr std::array<std::string_view, 2> RectNames{"inputs:width", "inputs:height"};
constexpr std::array<std::string_view, 1> DiskNames{"inputs:radius"};
constexpr std::array<std::string_view, 2> CylinderLightNames{"inputs:length", "inputs:radius"};
constexpr std::array<std::string_view, 3> DomeNames{"inputs:texture:file", "inputs:texture:format", "poleAxis"};
constexpr std::array<std::string_view, 9> InstancerNames{"extent", "prototypes", "protoIndices", "positions", "scales", "orientations", "orientationsf", "ids", "invisibleIds"};
constexpr std::array<std::string_view, 3> SubsetNames{"indices", "elementType", "familyName"};
constexpr std::array<std::string_view, 2> ElementSetNames{"indices", "elementType"};
constexpr std::array<std::string_view, 5> BodyNames{"physics:rigidBodyEnabled", "physics:kinematicEnabled", "physics:startsAsleep", "physics:velocity", "physics:angularVelocity"};
constexpr std::array<std::string_view, 5> MassNames{"physics:mass", "physics:density", "physics:centerOfMass", "physics:diagonalInertia", "physics:principalAxes"};
constexpr std::array<std::string_view, 1> CollisionNames{"physics:collisionEnabled"};
constexpr std::array<std::string_view, 1> FilteredPairsNames{"physics:filteredPairs"};
constexpr std::array<std::string_view, 1> MeshCollisionNames{"physics:approximation"};
constexpr std::array<std::string_view, 15> JointNames{"physics:body0", "physics:body1", "physics:localPos0", "physics:localPos1", "physics:localRot0", "physics:localRot1", "physics:jointEnabled", "physics:collisionEnabled", "physics:axis", "physics:lowerLimit", "physics:upperLimit", "physics:coneAngle0Limit", "physics:coneAngle1Limit", "physics:minDistance", "physics:maxDistance"};
constexpr std::array<std::string_view, 2> PhysicsSceneNames{"physics:gravityDirection", "physics:gravityMagnitude"};
constexpr std::array<std::string_view, 3> GroupNames{"physics:filteredGroups", "physics:mergeGroup", "physics:invertFilteredGroups"};
constexpr std::array<std::string_view, 3> SkeletonNames{"joints", "bindTransforms", "restTransforms"};
constexpr std::array<std::string_view, 6> SkelAnimationNames{"joints", "translations", "rotations", "scales", "blendShapes", "blendShapeWeights"};
constexpr std::array<std::string_view, 3> BlendShapeNames{"offsets", "normalOffsets", "pointIndices"};
constexpr std::array<std::string_view, 9> SkelBindingNames{"skel:skeleton", "skel:animationSource", "skel:joints", "skel:blendShapes", "skel:blendShapeTargets", "primvars:skel:jointIndices", "primvars:skel:jointWeights", "primvars:skel:geomBindTransform", "primvars:skel:skinningMethod"};
// The property names each prim type maps beyond its API schemas' and a gprim's.
constexpr std::array<std::pair<std::string_view, Names>, 25> TypeNames{{{"Mesh", MeshNames}, {"BasisCurves", CurveNames}, {"Points", PointNames}, {"Cube", CubeNames}, {"Sphere", SphereNames}, {"Cylinder", AxialNames}, {"Cone", AxialNames}, {"Capsule", AxialNames}, {"Cylinder_1", TwoRadiiNames}, {"Capsule_1", TwoRadiiNames}, {"Plane", PlaneNames}, {"Camera", CameraNames}, {"DistantLight", DistantNames}, {"SphereLight", SphereLightNames}, {"RectLight", RectNames}, {"DiskLight", DiskNames}, {"CylinderLight", CylinderLightNames}, {"DomeLight", DomeNames}, {"DomeLight_1", DomeNames}, {"PointInstancer", InstancerNames}, {"Skeleton", SkeletonNames}, {"SkelAnimation", SkelAnimationNames}, {"BlendShape", BlendShapeNames}, {"PhysicsScene", PhysicsSceneNames}, {"PhysicsCollisionGroup", GroupNames}}};
constexpr std::array<std::string_view, 8> InterpretedApis{"MaterialBindingAPI", "ShapingAPI", "SkelBindingAPI", "PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysicsFilteredPairsAPI"};

// The property names a prim's type and API schemas map.
struct Mapping {
    std::string Type;
    std::vector<std::string> Apis, Ops;
    std::vector<Names> Lists;
    bool All{false}, Imageable{false}, Primvars{false}, Group{false}, Light{false}, Dome{false};
    Prim Owner;

    bool Has(std::string_view api) const { return std::ranges::contains(Apis, api); }
    bool Maps(std::string_view name) const {
        if (All || name.starts_with("material:binding") || name.starts_with(MeshEditorNamespace)) return true;
        if (Imageable && (name == "visibility" || name == "extentsHint")) return true;
        if (name == "xformOpOrder" || std::ranges::contains(Ops, name)) return true;
        if (std::ranges::any_of(Lists, [&](Names names) { return std::ranges::contains(names, name); })) return true;
        if (IsPhysicsJoint(Type) && (name.starts_with("limit:") || name.starts_with("drive:"))) return true;
        if (Group && name.starts_with("collection:colliders:")) return true;
        // A dome's light link is kept, since its light reaches every surface.
        if ((Light || Dome) && name.starts_with("collection:shadowLink:")) return true;
        if (Light && name.starts_with("collection:lightLink:")) return true;
        // Numeric primvars become the attributes of a point-based gprim or of the gprims below that inherit them, and string and token primvars are kept.
        if (Primvars && name.starts_with("primvars:")) {
            const auto value_name = name.ends_with(":indices") ? name.substr(0, name.size() - 8u) : name;
            const auto attribute = AttributeOf(Owner, value_name);
            if (!attribute) return false;
            const auto storage = TypeOf(*attribute).Type;
            return storage != UsdStorageString && storage != UsdStorageToken;
        }
        return false;
    }
};

Mapping MappingOf(Prim prim) {
    Mapping m{.Type = TypeName(prim), .Apis = ApiSchemas(prim), .Owner = prim};
    const auto &type = m.Type;
    if (type == "Material" || type == "Shader" || type == "NodeGraph") {
        m.All = true;
        return m;
    }
    m.Imageable = IsSchema(prim, "Imageable");
    const bool gprim = IsSchema(prim, "Gprim");
    m.Primvars = m.Imageable && (!gprim || IsSchema(prim, "PointBased"));
    if (const auto order = AttributeOf(prim, "xformOpOrder")) {
        if (auto ops = GetArray<Token>(*order)) {
            for (auto &op : *ops) m.Ops.push_back(std::move(op.Text));
        }
    }
    const auto add = [&](Names names) { m.Lists.push_back(names); };
    if (gprim) add(GprimNames);
    const auto found = std::ranges::find(TypeNames, type, &std::pair<std::string_view, Names>::first);
    if (found != TypeNames.end()) add(found->second);
    else if (type == "GeomSubset" && TokenOf(prim, "familyName") == "materialBind") add(SubsetNames);
    else if (type == "GeomSubset" && IsElementSet(prim)) add(ElementSetNames);
    else if (IsPhysicsJoint(type)) add(JointNames);
    m.Dome = type == "DomeLight" || type == "DomeLight_1";
    m.Light = found != TypeNames.end() && type.ends_with("Light") && !m.Dome;
    if (m.Light || m.Dome) add(LightNames);
    m.Group = type == "PhysicsCollisionGroup";
    if (m.Has("SkelBindingAPI")) add(SkelBindingNames);
    if (m.Has("PhysicsRigidBodyAPI")) add(BodyNames);
    if (m.Has("PhysicsMassAPI")) add(MassNames);
    if (m.Has("PhysicsCollisionAPI") && gprim) add(CollisionNames);
    if (m.Has("PhysicsMeshCollisionAPI") && type == "Mesh") add(MeshCollisionNames);
    if (m.Has("PhysicsFilteredPairsAPI")) add(FilteredPairsNames);
    return m;
}

// The value as authored, with each asset path that resolves replaced by the path it resolves to, which resolves from any layer.
Value Anchored(Value value) {
    for (size_t i = 0; i < value.Resolved.size() && i < value.Texts.size(); ++i) {
        if (!value.Resolved[i].empty()) value.Texts[i] = std::move(value.Resolved[i]);
    }
    value.Resolved.clear();
    for (auto &[key, entry] : value.Entries) entry = Anchored(std::move(entry));
    return value;
}

std::map<std::string, Value> MetadataOf(const auto &object, std::span<const std::string_view> mapped) {
    std::map<std::string, Value> metadata;
    for (auto &key : MetadataKeys(object)) {
        if (std::ranges::contains(mapped, key)) continue;
        if (auto value = Metadata(object, key)) metadata.emplace(std::move(key), Anchored(std::move(*value)));
    }
    return metadata;
}
} // namespace

bool Mapped(Prim prim, std::string_view property) { return MappingOf(prim).Maps(property); }

KeptPrim Keep(Prim prim, std::span<const std::string> property_names, bool unread) {
    auto mapping = MappingOf(prim);
    if (unread) {
        mapping.Primvars = false;
        std::erase_if(mapping.Lists, [](Names names) { return names.data() == GprimNames.data() || names.data() == MeshNames.data() || names.data() == CurveNames.data() || names.data() == PointNames.data() || names.data() == InstancerNames.data(); });
    }
    KeptPrim kept{.Type = mapping.Type};
    for (const auto &api : mapping.Apis) {
        const bool interpreted = std::ranges::contains(InterpretedApis, api) || api.starts_with("PhysicsLimitAPI:") || api.starts_with("PhysicsDriveAPI:");
        if (!interpreted) kept.ApiSchemas.push_back(api);
    }
    kept.Metadata = MetadataOf(prim, MappedPrimFields);
    // A point instancer's load leaves out the instances `inactiveIds` deactivates.
    if (mapping.Type == "PointInstancer") kept.Metadata.erase("inactiveIds");
    for (const auto &name : property_names) {
        if (mapping.Maps(name)) continue;
        if (const auto attribute = AttributeOf(prim, name)) {
            if (!IsAuthored(*attribute)) continue;
            KeptProperty property{.TypeName = TypeName(*attribute), .Custom = IsCustom(*attribute), .Uniform = IsUniform(*attribute)};
            if (auto value = GetValue(*attribute)) property.Default = Anchored(std::move(*value));
            for (const auto time : TimeSamples(*attribute)) {
                if (auto value = GetValue(*attribute, time)) property.Samples.emplace(time, Anchored(std::move(*value)));
            }
            property.Targets = Connections(*attribute);
            property.Metadata = MetadataOf(*attribute, PropertyFields);
            kept.Properties.emplace(name, std::move(property));
        } else if (const auto relationship = RelationshipOf(prim, name)) {
            if (!IsAuthored(*relationship)) continue;
            KeptProperty property{.Custom = IsCustom(*relationship), .Targets = Targets(*relationship)};
            property.Metadata = MetadataOf(*relationship, PropertyFields);
            kept.Properties.emplace(name, std::move(property));
        }
    }
    return kept;
}

bool HoldsData(const KeptPrim &kept) { return !kept.ApiSchemas.empty() || !kept.Metadata.empty() || !kept.Properties.empty() || !kept.VariantSets.empty(); }

std::string PrimName(std::string_view name) {
    std::string out;
    out.reserve(name.size() + 1u);
    for (const char c : name) out.push_back((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ? c : '_');
    if (out.empty() || (out[0] >= '0' && out[0] <= '9')) out.insert(out.begin(), '_');
    return out;
}
} // namespace usd
