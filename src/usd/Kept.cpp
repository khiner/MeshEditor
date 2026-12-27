#include "usd/Kept.h"
#include "usd/Scene.h"

namespace usd {
ValueClips ReadClips(Prim prim, ClipSets sets, const StageTime &time, bool converted) {
    ValueClips clips{.Prim = Path(prim), .Origin = time.Start, .Rate = time.TimeCodesPerSecond, .Sets = std::move(sets), .Converted = converted};
    for (auto &[path, type] : ClipFieldsOf(prim)) clips.Fields.try_emplace(std::move(path), std::move(type));
    return clips;
}

namespace {
constexpr std::string_view MappedPrimFields[]{"specifier", "typeName", "apiSchemas", "references", "payload", "inherits", "specializes", "variantSetNames", "variantSelection", "variants", "clips", "clipSets", "instanceable", "active", "displayName"};
constexpr std::string_view PropertyFields[]{"typeName", "custom", "variability", "default", "timeSamples", "connectionPaths", "targetPaths", "spline"};

using Names = std::span<const std::string_view>;
constexpr std::string_view GprimNames[]{"doubleSided", "orientation", "extent", "primvars:displayColor", "primvars:displayColor:indices", "primvars:displayOpacity", "primvars:displayOpacity:indices"};
constexpr std::string_view MeshNames[]{"points", "normals", "faceVertexCounts", "faceVertexIndices", "subdivisionScheme", "interpolateBoundary", "faceVaryingLinearInterpolation", "triangleSubdivisionRule", "holeIndices", "cornerIndices", "cornerSharpnesses", "creaseIndices", "creaseLengths", "creaseSharpnesses", "subsetFamily:materialBind:familyType"};
constexpr std::string_view CurveNames[]{"points", "widths", "tangents", "normals", "curveVertexCounts", "type", "wrap", "basis"};
constexpr std::string_view PointNames[]{"points", "widths", "ids", "normals"};
constexpr std::string_view CubeNames[]{"size"};
constexpr std::string_view SphereNames[]{"radius"};
constexpr std::string_view AxialNames[]{"radius", "height", "axis"};
constexpr std::string_view TwoRadiiNames[]{"radiusTop", "radiusBottom", "height", "axis"};
constexpr std::string_view PlaneNames[]{"width", "length", "axis"};
constexpr std::string_view AudioNames[]{"filePath", "auralMode", "playbackMode", "startTime", "endTime", "mediaOffset", "gain"};
constexpr std::string_view CameraNames[]{"projection", "focalLength", "horizontalAperture", "verticalAperture", "clippingRange", "clippingPlanes", "horizontalApertureOffset", "verticalApertureOffset", "fStop", "focusDistance", "shutter:open", "shutter:close", "exposure", "exposure:iso", "exposure:time", "exposure:fStop", "exposure:responsivity"};
constexpr std::string_view LightNames[]{"inputs:intensity", "inputs:exposure", "inputs:color", "inputs:enableColorTemperature", "inputs:colorTemperature", "inputs:normalize", "inputs:diffuse", "inputs:specular", "inputs:shadow:enable", "inputs:shadow:color", "inputs:shadow:distance", "inputs:shadow:falloff", "inputs:shadow:falloffGamma", "inputs:shaping:cone:angle", "inputs:shaping:cone:softness", "inputs:shaping:focus", "inputs:shaping:focusTint", "inputs:shaping:ies:file", "inputs:shaping:ies:angleScale", "inputs:shaping:ies:normalize"};
constexpr std::string_view DistantNames[]{"inputs:angle"};
constexpr std::string_view SphereLightNames[]{"inputs:radius", "treatAsPoint"};
constexpr std::string_view RectNames[]{"inputs:width", "inputs:height", "inputs:texture:file"};
constexpr std::string_view DiskNames[]{"inputs:radius"};
constexpr std::string_view CylinderLightNames[]{"inputs:length", "inputs:radius", "treatAsLine"};
constexpr std::string_view DomeNames[]{"inputs:texture:file", "inputs:texture:format", "poleAxis"};
constexpr std::string_view InstancerNames[]{"extent", "prototypes", "protoIndices", "positions", "scales", "orientations", "orientationsf", "ids", "invisibleIds"};
constexpr std::string_view SubsetNames[]{"indices", "elementType", "familyName"};
constexpr std::string_view ElementSetNames[]{"indices", "elementType"};
constexpr std::string_view BodyNames[]{"physics:rigidBodyEnabled", "physics:kinematicEnabled", "physics:startsAsleep", "physics:velocity", "physics:angularVelocity"};
constexpr std::string_view MassNames[]{"physics:mass", "physics:density", "physics:centerOfMass", "physics:diagonalInertia", "physics:principalAxes"};
constexpr std::string_view CollisionNames[]{"physics:collisionEnabled"};
constexpr std::string_view FilteredPairsNames[]{"physics:filteredPairs"};
constexpr std::string_view MeshCollisionNames[]{"physics:approximation"};
constexpr std::string_view JointNames[]{"physics:body0", "physics:body1", "physics:localPos0", "physics:localPos1", "physics:localRot0", "physics:localRot1", "physics:jointEnabled", "physics:collisionEnabled", "physics:breakForce", "physics:breakTorque", "physics:axis", "physics:lowerLimit", "physics:upperLimit", "physics:coneAngle0Limit", "physics:coneAngle1Limit", "physics:minDistance", "physics:maxDistance"};
constexpr std::string_view PhysicsSceneNames[]{"physics:gravityDirection", "physics:gravityMagnitude"};
constexpr std::string_view GroupNames[]{"physics:filteredGroups", "physics:mergeGroup", "physics:invertFilteredGroups"};
constexpr std::string_view ExtentNames[]{"extent"};
constexpr std::string_view FieldNames[]{"filePath", "fieldName", "fieldIndex", "vectorDataRoleHint"};
constexpr std::string_view SkeletonNames[]{"joints", "bindTransforms", "restTransforms"};
constexpr std::string_view SkelAnimationNames[]{"joints", "translations", "rotations", "scales", "blendShapes", "blendShapeWeights"};
constexpr std::string_view BlendShapeNames[]{"offsets", "normalOffsets", "pointIndices"};
constexpr std::string_view SkelBindingNames[]{"skel:skeleton", "skel:animationSource", "skel:joints", "skel:blendShapes", "skel:blendShapeTargets", "primvars:skel:jointIndices", "primvars:skel:jointWeights", "primvars:skel:geomBindTransform", "primvars:skel:skinningMethod"};
constexpr std::pair<std::string_view, Names> TypeNames[]{{"SpatialAudio", AudioNames}, {"Mesh", MeshNames}, {"BasisCurves", CurveNames}, {"HermiteCurves", CurveNames}, {"Points", PointNames}, {"Cube", CubeNames}, {"Sphere", SphereNames}, {"Cylinder", AxialNames}, {"Cone", AxialNames}, {"Capsule", AxialNames}, {"Cylinder_1", TwoRadiiNames}, {"Capsule_1", TwoRadiiNames}, {"Plane", PlaneNames}, {"Camera", CameraNames}, {"DistantLight", DistantNames}, {"SphereLight", SphereLightNames}, {"RectLight", RectNames}, {"DiskLight", DiskNames}, {"CylinderLight", CylinderLightNames}, {"DomeLight", DomeNames}, {"DomeLight_1", DomeNames}, {"PointInstancer", InstancerNames}, {"Volume", ExtentNames}, {"OpenVDBAsset", FieldNames}, {"Skeleton", SkeletonNames}, {"SkelAnimation", SkelAnimationNames}, {"BlendShape", BlendShapeNames}, {"PhysicsScene", PhysicsSceneNames}, {"PhysicsCollisionGroup", GroupNames}};
constexpr std::string_view InterpretedApis[]{"MaterialBindingAPI", "ShapingAPI", "ShadowAPI", "SkelBindingAPI", "PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysicsFilteredPairsAPI"};

struct Mapping {
    std::string Type;
    std::vector<std::string> Apis, Ops;
    std::vector<Names> Lists;
    bool All{false}, Imageable{false}, Primvars{false}, Group{false}, Light{false}, Splats{false};
    Prim Owner;

    bool Has(std::string_view api) const { return std::ranges::contains(Apis, api); }
    bool Maps(std::string_view name) const {
        if (All || name.starts_with("material:binding") || name.starts_with(MeshEditorNamespace)) return true;
        if ((Type == "Mesh" || Type == "Points" || Type == "BasisCurves" || Type == "HermiteCurves" || Type == "PointInstancer") && (name == "velocities" || name == "accelerations" || name == "angularVelocities")) {
            for (const auto stream : {"points", "positions", "velocities", "accelerations", "angularVelocities"})
                if (const auto a = AttributeOf(Owner, stream); a && !TimeSamples(*a).empty()) return true;
        }
        if (Type == "Volume" && name.starts_with("field:")) {
            const auto field = RelationshipOf(Owner, name).and_then(FieldTarget).and_then([&](const auto &path) { return PrimAt(*Owner.Owner, path); });
            return field && TypeName(*field) == "OpenVDBAsset";
        }
        if (Type == "BlendShape" && name.starts_with("inbetweens:")) return true;
        if (Imageable && (name == "visibility" || name == "extentsHint")) return true;
        // A cloud sorts by one of two distances, and its harmonics replace the display primvars.
        if (Splats && ((name == "sortingModeHint" && TokenOf(Owner, name) == "rayHitDistance") || (name.starts_with("primvars:") && std::ranges::contains(GprimNames, name)))) return false;
        if (name == "xformOpOrder" || std::ranges::contains(Ops, name)) return true;
        if (std::ranges::any_of(Lists, [&](Names names) { return std::ranges::contains(names, name); })) return true;
        if (IsPhysicsJoint(Type) && (name.starts_with("limit:") || name.starts_with("drive:"))) return true;
        if (Group && name.starts_with("collection:colliders:")) return true;
        if (Light && name.starts_with("collection:shadowLink:")) return true;
        if (Light && name.starts_with("collection:lightLink:")) return true;
        // Parametric shapes accept static constants. Keep other shape properties in the layer.
        if (Primvars && name.starts_with("primvars:")) {
            const auto value_name = name.ends_with(":indices") ? name.substr(0, name.size() - 8u) : name;
            if (std::ranges::contains(ShapeTypes, Type)) {
                const auto pv = PrimvarOf(Owner, value_name);
                return pv && ShapeAttribute(*pv).has_value();
            }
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
    m.Splats = IsSplatCloud(prim);
    m.Primvars = m.Imageable && (!gprim || m.Splats || IsSchema(prim, "PointBased") || std::ranges::contains(ShapeTypes, type));
    if (const auto ops = GetArray<Token>(prim, "xformOpOrder"))
        for (const auto &op : EffectiveOrder(*ops)) m.Ops.emplace_back(OpProperty(op));
    const auto add = [&](Names names) { m.Lists.push_back(names); };
    if (m.Splats) add(ExtentNames), add(SplatNames);
    else if (gprim) add(GprimNames);
    const auto found = std::ranges::find(TypeNames, type, &std::pair<std::string_view, Names>::first);
    if (found != std::ranges::end(TypeNames)) add(found->second);
    else if (type == "GeomSubset" && TokenOf(prim, "familyName") == "materialBind") add(SubsetNames);
    else if (type == "GeomSubset" && IsElementSet(prim)) add(ElementSetNames);
    else if (IsPhysicsJoint(type)) add(JointNames);
    m.Light = found != std::ranges::end(TypeNames) && (type.ends_with("Light") || type == "DomeLight_1");
    if (m.Light) add(LightNames);
    m.Group = type == "PhysicsCollisionGroup";
    if (m.Has("SkelBindingAPI")) add(SkelBindingNames);
    if (m.Has("PhysicsRigidBodyAPI")) add(BodyNames);
    if (m.Has("PhysicsMassAPI")) add(MassNames);
    if (m.Has("PhysicsCollisionAPI") && gprim) add(CollisionNames);
    if (m.Has("PhysicsMeshCollisionAPI") && type == "Mesh") add(MeshCollisionNames);
    if (m.Has("PhysicsFilteredPairsAPI")) add(FilteredPairsNames);
    return m;
}

// Resolve asset paths before moving values between layers.
Value Anchored(Value value) {
    for (size_t i = 0; i < value.Resolved.size() && i < value.Texts.size(); ++i) {
        if (!value.Resolved[i].empty()) value.Texts[i] = std::move(value.Resolved[i]);
    }
    value.Resolved.clear();
    for (auto &[key, entry] : value.Entries) entry = Anchored(std::move(entry));
    return value;
}

std::map<std::string, Value> MetadataOf(const auto &object, std::span<const std::string_view> mapped) {
    auto metadata = AuthoredMetadata(object, mapped);
    std::erase_if(metadata, [](const auto &entry) { return entry.second.Type == UsdStorageUnsupported; });
    for (auto &[_, value] : metadata) value = Anchored(std::move(value));
    return metadata;
}
void ReadProperties(Prim prim, std::span<const std::string> property_names, KeptPrim &kept, auto skip) {
    for (const auto &name : property_names) {
        if (skip(name)) continue;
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
}
} // namespace

KeptPrim ComposedPrim(Prim prim) {
    KeptPrim kept{.Type = TypeName(prim), .ApiSchemas = ApiSchemas(prim), .Metadata = MetadataOf(prim, MappedPrimFields)};
    ReadProperties(prim, PropertyNames(prim), kept, [](const auto &) { return false; });
    return kept;
}

bool Mapped(Prim prim, std::string_view property) { return MappingOf(prim).Maps(property); }

KeptPrim Keep(Prim prim, std::span<const std::string> property_names, bool unread) {
    auto mapping = MappingOf(prim);
    if (unread) {
        mapping.Primvars = false;
        std::erase_if(mapping.Lists, [](Names names) { return names.data() == GprimNames || names.data() == MeshNames || names.data() == CurveNames || names.data() == PointNames || names.data() == InstancerNames || names.data() == ExtentNames || names.data() == SplatNames; });
    }
    KeptPrim kept{.Type = mapping.Type};
    for (const auto &api : mapping.Apis) {
        const bool interpreted = std::ranges::contains(InterpretedApis, api) || (mapping.Splats && !unread && api.starts_with("ParticleField")) || api.starts_with("PhysicsLimitAPI:") || api.starts_with("PhysicsDriveAPI:");
        if (!interpreted) kept.ApiSchemas.push_back(api);
    }
    kept.Metadata = MetadataOf(prim, MappedPrimFields);
    // Skip instances listed in inactiveIds.
    if (mapping.Type == "PointInstancer") kept.Metadata.erase("inactiveIds");
    ReadProperties(prim, property_names, kept, [&](const std::string &name) {
        if (unread && (name == "velocities" || name == "accelerations" || name == "angularVelocities")) return false;
        if (!mapping.Maps(name)) return false;
        // Only the relationship survives here. Editable light fields own the values and samples.
        if (mapping.Light && name.starts_with("inputs:")) {
            if (auto attr = AttributeOf(prim, name); attr && IsAuthored(*attr)) {
                auto targets = Connections(*attr);
                if (!targets.empty()) kept.Properties.emplace(name, KeptProperty{.TypeName = TypeName(*attr), .Targets = std::move(targets)});
            }
        }
        return true;
    });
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
std::string PropertyName(std::string_view name) { return ValidPropertyName(name) ? std::string{name} : PrimName(name); }
} // namespace usd
