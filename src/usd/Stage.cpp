#include "usd/Stage.h"
#include "usd/Package.h"

#include <charconv>
#include <deque>
#include <pxr/base/arch/regex.h>
#include <pxr/base/ts/binary.h>
#include <pxr/usd/kind/registry.h>
#include <pxr/usd/sdf/fileIO_Common.h>
#include <pxr/usd/sdf/pathExpressionEval.h>
#include <pxr/usd/usd/collectionAPI.h>
#include <unordered_map>

#include <pxr/base/gf/matrix2d.h>
#include <pxr/base/gf/matrix3d.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/quatd.h>
#include <pxr/base/gf/quatf.h>
#include <pxr/base/gf/quath.h>
#include <pxr/base/tf/errorMark.h>
#include <pxr/usd/ar/asset.h>
#include <pxr/usd/ar/packageUtils.h>
#include <pxr/usd/ar/resolver.h>
#include <pxr/usd/ar/resolverContextBinder.h>
#include <pxr/usd/ar/resolverScopedCache.h>
#include <pxr/usd/pcp/layerStack.h>
#include <pxr/usd/sdf/layerUtils.h>
#include <pxr/usd/sdf/primSpec.h>
#include <pxr/usd/usd/attributeQuery.h>
#include <pxr/usd/usd/clipSetDefinition.h>
#include <pxr/usd/usd/colorSpaceAPI.h>
#include <pxr/usd/usd/primDefinition.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/primTypeInfo.h>
#include <pxr/usd/usd/variantSets.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/xformable.h>
#include <pxr/usd/usdPhysics/metrics.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/utils.h>

namespace usd {
using namespace pxr;

using Site = std::pair<SdfLayerHandle, SdfPath>;
struct BindingCaches {
    // OpenUSD keys bindings by path alone, but builds each entry for one purpose.
    UsdShadeMaterialBindingAPI::BindingsCache Bindings[MaterialRelationships.size()];
    UsdShadeMaterialBindingAPI::CollectionQueryCache Collections;
};
struct StageData {
    UsdStageRefPtr Source;
    std::deque<UsdPrim> Prims{Source->GetPseudoRoot()};
    std::deque<UsdAttribute> Attributes;
    std::deque<UsdRelationship> Relationships;
    std::map<SdfLayerHandle, SdfLayerHandleVector> Layers;
    std::map<Site, SdfReferenceVector> References;
    std::unique_ptr<BindingCaches> Bindings;
    // Only playback stages reuse resolved value sources between reads.
    std::optional<std::unordered_map<UsdAttribute, UsdAttributeQuery, TfHash>> Queries;

    void ClearHandles() {
        Prims.resize(1);
        Attributes.clear();
        Relationships.clear();
    }
    void Invalidate() {
        Layers.clear();
        References.clear();
        Queries.reset();
        Bindings.reset();
    }
};
void StageDeleter::operator()(StageData *stage) { delete stage; }

namespace {
const UsdPrim &Native(Prim prim) { return prim.Owner->Handle->Prims[prim.Index]; }
const UsdAttribute &Native(Attribute attr) { return attr.Owner->Handle->Attributes[attr.Index]; }
const UsdRelationship &Native(Relationship rel) { return rel.Owner->Handle->Relationships[rel.Index]; }
const UsdObject &Native(const Stage &stage, UsdObjectKind kind, int32_t index) {
    if (kind == UsdObjectKindPrim) return stage.Handle->Prims[index];
    if (kind == UsdObjectKindAttribute) return stage.Handle->Attributes[index];
    return stage.Handle->Relationships[index];
}

template<class T> std::optional<T> Append(const Stage &stage, auto &table, auto value) {
    if (!value) return {};
    table.push_back(std::move(value));
    return T{&stage, int32_t(table.size() - 1)};
}

TfToken Name(std::string_view text) { return TfToken(std::string(text)); }
UsdTimeCode Code(Time time) { return time ? UsdTimeCode(*time) : UsdTimeCode::Default(); }
std::vector<std::string> Strings(const auto &values) {
    std::vector<std::string> result;
    result.reserve(values.size());
    for (const auto &v : values) result.push_back(v.GetString());
    return result;
}

// OpenUSD scales layer offsets by the ratio of the two rates. A zero or non-finite
// rate can crash GetTimeSamples on the composed attribute.
bool ValidRates(const UsdStageRefPtr &stage) {
    for (const auto &layer : stage->GetUsedLayers(false)) {
        const auto rate = layer->GetTimeCodesPerSecond();
        if (!std::isfinite(rate) || rate == 0) return false;
    }
    return true;
}

std::optional<Stage> Wrap(UsdStageRefPtr source) {
    if (!source || !ValidRates(source)) return {};
    Stage stage;
    stage.Handle.reset(new StageData{std::move(source)});
    return stage;
}
} // namespace

std::optional<Stage> Open(const std::filesystem::path &path, bool load_payloads, std::span<const VariantChoice> selections) {
    const auto policy = load_payloads ? UsdStage::LoadAll : UsdStage::LoadNone;
    if (selections.empty()) return Wrap(UsdStage::Open(path.native(), policy));
    auto root = SdfLayer::FindOrOpen(path.native());
    if (!root) return {};
    auto session = SdfLayer::CreateAnonymous();
    for (const auto &[prim, set, variant, instance] : selections) {
        const SdfPath at{prim};
        auto spec = SdfCreatePrimInLayer(session, at);
        if (!spec) return {};
        // Instance proxies cannot own overrides. Expand just the ancestors of this choice.
        if (!instance.empty()) {
            const SdfPath enclosing{instance};
            for (auto parent = at.GetParentPath(); parent.HasPrefix(enclosing); parent = parent.GetParentPath())
                SdfCreatePrimInLayer(session, parent)->SetInstanceable(false);
        }
        if (variant.empty()) spec->BlockVariantSelection(set);
        else spec->SetVariantSelection(set, variant);
    }
    auto stage = Wrap(UsdStage::Open(root, session, policy));
    if (stage)
        for (const auto &choice : selections)
            if (!choice.Instance.empty()) stage->ExpandedInstances.push_back(choice.Instance);
    return stage;
}

std::optional<Stage> OpenText(const std::string &text) {
    auto layer = SdfLayer::CreateAnonymous(".usda");
    if (!layer->ImportFromString(text)) return {};
    return Wrap(UsdStage::Open(layer));
}

std::optional<Stage> OpenOver(const Stage &stage, std::span<const Prim> prims) {
    auto layer = SdfLayer::CreateAnonymous();
    layer->SetSubLayerPaths({stage.Handle->Source->GetRootLayer()->GetIdentifier()});
    for (auto prim : prims) {
        auto &at = Native(prim);
        SdfCreatePrimInLayer(layer, at.GetPath());
        for (auto parent = at.GetParent(); parent; parent = parent.GetParent())
            if (parent.IsInstance()) SdfCreatePrimInLayer(layer, parent.GetPath())->SetInstanceable(false);
    }
    return Wrap(UsdStage::Open(layer));
}

std::string UpAxis(const Stage &stage) { return UsdGeomGetStageUpAxis(stage.Handle->Source).GetString(); }
double MetersPerUnit(const Stage &stage) { return UsdGeomGetStageMetersPerUnit(stage.Handle->Source); }
double KilogramsPerUnit(const Stage &stage) { return UsdPhysicsGetStageKilogramsPerUnit(stage.Handle->Source); }
double TimeCodesPerSecond(const Stage &stage) { return stage.Handle->Source->GetTimeCodesPerSecond(); }
std::array<double, 2> TimeCodeRange(const Stage &stage) {
    auto root = stage.Handle->Source->GetRootLayer();
    return {root->GetStartTimeCode(), root->GetEndTimeCode()};
}

StageTime TimeOf(const Stage &stage) {
    const auto root = stage.Handle->Source->GetRootLayer();
    const bool start = root->HasStartTimeCode(), end = root->HasEndTimeCode();
    auto range = TimeCodeRange(stage);
    // Layer-local times omit composed clips and reference offsets.
    if (!start || !end) {
        if (!start) range[0] = INFINITY;
        if (!end) range[1] = -INFINITY;
        std::vector<double> times;
        for (auto prim : stage.Handle->Source->TraverseAll())
            for (const auto &a : prim.GetAuthoredAttributes())
                if (a.HasSpline()) {
                    const auto span = a.GetSpline().GetKnots().GetTimeSpan();
                    if (!span.IsEmpty()) {
                        if (!start) range[0] = std::min(range[0], span.GetMin());
                        if (!end) range[1] = std::max(range[1], span.GetMax());
                    }
                } else if (a.GetTimeSamples(&times) && !times.empty()) {
                    if (!start) range[0] = std::min(range[0], times.front());
                    if (!end) range[1] = std::max(range[1], times.back());
                }
    }
    if (start && !end && range[1] < range[0]) range[1] = range[0];
    if (end && !start && range[0] > range[1]) range[0] = range[1];
    const bool valid = range[0] <= range[1];
    const double tcps = TimeCodesPerSecond(stage), fps = stage.Handle->Source->GetFramesPerSecond();
    return {valid ? range[0] : 0, valid ? range[1] : 0, tcps > 0 ? tcps : 24, fps > 0 ? fps : 24, valid};
}

std::optional<Prim> DefaultPrim(const Stage &stage) { return Append<Prim>(stage, stage.Handle->Prims, stage.Handle->Source->GetDefaultPrim()); }
std::optional<Prim> PrimAt(const Stage &stage, std::string_view path) {
    if (path.empty()) return {};
    return Append<Prim>(stage, stage.Handle->Prims, stage.Handle->Source->GetPrimAtPath(SdfPath(std::string(path))));
}
std::pair<int32_t, int32_t> AppendPrims(Prim prim, bool recursive) {
    auto &prims = prim.Owner->Handle->Prims;
    const auto first = int32_t(prims.size());
    if (recursive)
        for (auto p : Native(prim).GetAllDescendants()) prims.push_back(p);
    else
        for (auto p : Native(prim).GetAllChildren()) prims.push_back(p);
    return {first, int32_t(prims.size()) - first};
}
std::string Path(Prim prim) { return Native(prim).GetPath().GetString(); }
std::string PrimIdentifier(Prim prim) { return Native(prim).GetName().GetString(); }
std::string DisplayName(Prim prim) {
    auto name = Native(prim).GetDisplayName();
    return name.empty() && !Native(prim).HasAuthoredDisplayName() ? PrimIdentifier(prim) : name;
}
std::string TypeName(Prim prim) { return Native(prim).GetTypeName().GetString(); }
Specifier SpecifierOf(Prim prim) { return Specifier(Native(prim).GetSpecifier()); }
bool IsActive(Prim prim) { return Native(prim).IsActive(); }
bool IsDefined(Prim prim) { return Native(prim).IsDefined(); }
std::optional<Prim> Prototype(Prim prim) { return Append<Prim>(*prim.Owner, prim.Owner->Handle->Prims, Native(prim).GetPrototype()); }
bool IsSchema(Prim prim, std::string_view schema) { return Native(prim).IsA(Name(schema)); }
bool HasApiSchema(Prim prim, std::string_view schema) { return Native(prim).HasAPI(Name(schema)); }
std::vector<std::string> ApiSchemas(Prim prim) { return Strings(Native(prim).GetPrimTypeInfo().GetAppliedAPISchemas()); }
std::vector<std::string> PropertyNames(Prim prim) { return Strings(Native(prim).GetPropertyNames()); }
std::optional<Attribute> AttributeOf(Prim prim, std::string_view name) {
    return Append<Attribute>(*prim.Owner, prim.Owner->Handle->Attributes, Native(prim).GetAttribute(Name(name)));
}
std::optional<Relationship> RelationshipOf(Prim prim, std::string_view name) {
    return Append<Relationship>(*prim.Owner, prim.Owner->Handle->Relationships, Native(prim).GetRelationship(Name(name)));
}

std::optional<Matrix4d> LocalTransform(Prim prim, Time time) {
    if (!Native(prim).HasAttribute(UsdGeomTokens->xformOpOrder)) return {};
    GfMatrix4d m;
    bool reset;
    if (!UsdGeomXformable(Native(prim)).GetLocalTransformation(&m, &reset, Code(time))) return {};
    Matrix4d result;
    std::memcpy(result.Rows.data(), m.GetArray(), sizeof m);
    return result;
}
bool ResetsTransformStack(Prim prim) { return UsdGeomXformable(Native(prim)).GetResetXformStack(); }

std::string TypeName(Attribute attr) { return Native(attr).GetTypeName().GetAsToken().GetString(); }
bool IsUniform(Attribute attr) { return Native(attr).GetVariability() == SdfVariabilityUniform; }
bool IsCustom(Attribute attr) { return Native(attr).IsCustom(); }
bool IsCustom(Relationship rel) { return Native(rel).IsCustom(); }
bool IsAuthored(Attribute attr) { return Native(attr).IsAuthored(); }
bool IsAuthored(Relationship rel) { return Native(rel).IsAuthored(); }
bool HasDefault(Attribute attr) { return Native(attr).HasAuthoredMetadata(SdfFieldKeys->Default); }
ChannelDefault DefaultOf(Attribute attr) {
    if (Native(attr).GetResolveInfo(UsdTimeCode::Default()).ValueIsBlocked()) return ChannelDefault::Blocked;
    return HasDefault(attr) ? ChannelDefault::Value : ChannelDefault::Missing;
}
double ScalarFallback(Attribute attr) {
    double value{};
    return Native(attr).GetFallbackValue(&value) ? value : 0;
}
bool HasSpline(Attribute attr) { return Native(attr).HasSpline(); }

namespace {
decltype(auto) Query(Attribute attr, auto fn) {
    const auto &a = Native(attr);
    auto &queries = attr.Owner->Handle->Queries;
    if (!queries) return fn(a);
    return fn(queries->try_emplace(a, a).first->second);
}
} // namespace
bool HasTimeSamplesOrSpline(Attribute attr) {
    return Query(attr, [](const auto &a) { return a.GetNumTimeSamples() != 0 || a.HasSpline(); });
}
std::vector<double> TimeSamples(Attribute attr) {
    std::vector<double> times;
    Query(attr, [&](const auto &a) { a.GetTimeSamples(&times); });
    return times;
}
bool Brackets(Attribute attr, double time, double &lower, double &upper) {
    bool has;
    return Query(attr, [&](const auto &a) { return a.GetBracketingTimeSamples(time, &lower, &upper, &has); }) && has;
}
std::vector<std::string> Connections(Attribute attr) {
    SdfPathVector paths;
    Native(attr).GetConnections(&paths);
    return Strings(paths);
}
std::vector<std::string> Targets(Relationship rel) {
    SdfPathVector paths;
    Native(rel).GetTargets(&paths);
    return Strings(paths);
}
bool HasTargets(Relationship rel) { return Native(rel).HasAuthoredTargets(); }
std::vector<std::string> ForwardedTargets(Relationship rel) {
    SdfPathVector paths;
    Native(rel).GetForwardedTargets(&paths);
    return Strings(paths);
}
std::optional<std::string> FieldTarget(Relationship rel) {
    SdfPathVector paths;
    return Native(rel).GetForwardedTargets(&paths) && paths.size() == 1 && paths.front().IsPrimPath() ? std::optional{paths.front().GetString()} : std::nullopt;
}
bool ValidPropertyName(std::string_view name) { return SdfPath::IsValidNamespacedIdentifier(std::string{name}); }
std::optional<std::string> AnchoredAssetPath(Attribute attr, Time time) {
    const auto &a = Native(attr);
    SdfAssetPath asset;
    if (!a.Get(&asset, Code(time)) || asset.GetAssetPath().empty()) return {};
    for (const auto &spec : a.GetPropertyStack(Code(time)))
        if ((time && spec->HasField(SdfFieldKeys->TimeSamples)) || spec->HasDefaultValue()) {
            const auto &path = asset.GetAssetPath();
            auto resolved = SdfComputeAssetPathRelativeToLayer(spec->GetLayer(), path);
            if (resolved == path && !path.starts_with(".") && !path.starts_with("/") && (path.contains("{") || path.contains("<UDIM>")))
                return SdfComputeAssetPathRelativeToLayer(spec->GetLayer(), "./" + path);
            return resolved;
        }
    return {};
}

bool HasPrefix(std::string_view path, std::string_view prefix) {
    if (prefix == "/") return path.starts_with('/');
    return path.starts_with(prefix) && (path.size() == prefix.size() || path[prefix.size()] == '/' || path[prefix.size()] == '.');
}

std::span<const Token> EffectiveOrder(std::span<const Token> ops) {
    for (size_t i = ops.size(); i > 0; --i)
        if (ops[i - 1].Text == "!resetXformStack!") return ops.subspan(i);
    return ops;
}
bool ComposesAsComponents(const Quatd &q) {
    const auto &[x, y, z] = q.Imaginary;
    const double imaginary = x * x + y * y + z * z;
    return std::abs(imaginary + q.Real * q.Real - 1) <= 1e-6 && std::abs(std::acos(std::clamp(q.Real, -1.0, 1.0)) - std::atan2(std::sqrt(imaginary), q.Real)) <= 5e-6;
}

namespace {
bool Read(Attribute attr, Time time, VtValue &value) {
    return Query(attr, [&](const auto &a) { return a.Get(&value, Code(time)); });
}

#define USD_TEXT_TYPES(F)                \
    F(Token, TfToken)                    \
    F(String, std::string)               \
    F(Asset, SdfAssetPath)               \
    F(PathExpression, SdfPathExpression) \
    F(TimeCode, SdfTimeCode)

template<class T> Value Elements(Storage type, bool array, const T *data, size_t count) {
    Value out{type, array};
    if constexpr (std::is_same_v<T, SdfTimeCode>) {
        out.Bytes.resize(count * sizeof(double));
        for (size_t i = 0; i < count; ++i) {
            const double t = data[i].GetValue();
            std::memcpy(out.Bytes.data() + i * sizeof(t), &t, sizeof(t));
        }
    } else if constexpr (std::is_same_v<T, SdfAssetPath>) {
        out.Texts.reserve(count);
        out.Resolved.reserve(count);
        for (const auto &asset : std::span(data, count)) {
            out.Texts.push_back(asset.GetAuthoredPath());
            out.Resolved.push_back(asset.GetResolvedPath());
        }
    } else if constexpr (std::is_same_v<T, TfToken>) out.Texts = Strings(std::span(data, count));
    else if constexpr (std::is_same_v<T, std::string>) out.Texts.assign_range(std::span(data, count));
    else if constexpr (std::is_same_v<T, SdfPathExpression>) {
        for (const auto &expr : std::span(data, count)) out.Texts.push_back(expr.GetText());
    } else out.Bytes.assign_range(std::as_bytes(std::span(data, count)));
    return out;
}

std::optional<Value> Convert(const VtValue &value) {
#define USD_CONVERT(tag, T)                                                                         \
    if (value.IsHolding<T>()) return Elements(UsdStorage##tag, false, &value.UncheckedGet<T>(), 1); \
    if (value.IsHolding<VtArray<T>>()) {                                                            \
        const auto &a = value.UncheckedGet<VtArray<T>>();                                           \
        return Elements(UsdStorage##tag, true, a.cdata(), a.size());                                \
    }
    USD_TEXT_TYPES(USD_CONVERT)
#define USD_FLAT(tag, name, crate, element, scalar, count, T) USD_CONVERT(tag, T)
    USD_STORAGE_TYPES(USD_FLAT, USD_SKIP_STORAGE)
#undef USD_FLAT
#undef USD_CONVERT
    if (value.IsHolding<TfTokenVector>()) return Value{.Type = UsdStorageTokenList, .IsArray = true, .Texts = Strings(value.UncheckedGet<TfTokenVector>())};
    if (value.IsHolding<SdfInt64ListOp>()) {
        auto items = value.UncheckedGet<SdfInt64ListOp>().GetAppliedItems();
        return Elements(UsdStorageInt64, true, items.data(), items.size());
    }
    if (!value.IsHolding<VtDictionary>()) return {};
    Value out{.Type = UsdStorageDictionary};
    auto visit = [&](auto &&self, const VtDictionary &dict, const std::string &prefix) -> void {
        for (const auto &[key, item] : dict) {
            auto path = prefix + key;
            if (item.IsHolding<VtDictionary>()) self(self, item.UncheckedGet<VtDictionary>(), path + ":");
            else out.Entries.emplace(std::move(path), Convert(item).value_or(Value{}));
        }
    };
    visit(visit, value.UncheckedGet<VtDictionary>(), "");
    return out;
}
} // namespace

struct CurveData {
    TsSpline Spline;
};
namespace {
Curve HoldCurve(const TsSpline &s) { return {std::make_shared<CurveData>(s)}; }

template<class F> void KnotType(const TsKnot &k, F fn) {
    if (k.IsHolding<float>()) fn.template operator()<float>();
    else if (k.IsHolding<GfHalf>()) fn.template operator()<GfHalf>();
    else fn.template operator()<double>();
}

Knot ReadKnot(const TsKnot &k) {
    Knot out{.Time = k.GetTime(), .Jump = k.IsDualValued(), .Interpolation = int(k.GetNextInterpolation())};
    KnotType(k, [&]<class T>() {
        T value{}, left{}, in{}, out_slope{};
        k.GetValue(&value);
        k.GetPreValue(&left);
        k.GetPreTanSlope(&in);
        k.GetPostTanSlope(&out_slope);
        out.Value = double(value);
        out.Left = double(left);
        out.In = {k.GetPreTanWidth(), double(in), int(k.GetPreTanAlgorithm())};
        out.Out = {k.GetPostTanWidth(), double(out_slope), int(k.GetPostTanAlgorithm())};
    });
    return out;
}
void WriteKnot(TsKnot &k, const Knot &v) {
    k.SetTime(v.Time);
    k.SetNextInterpolation(TsInterpMode(v.Interpolation));
    k.SetPreTanWidth(v.In.Width);
    k.SetPostTanWidth(v.Out.Width);
    KnotType(k, [&]<class T>() {
        k.SetValue(T(v.Value));
        if (v.Jump) k.SetPreValue(T(v.Left));
        else k.ClearPreValue();
        k.SetPreTanSlope(T(v.In.Slope));
        k.SetPostTanSlope(T(v.Out.Slope));
    });
    k.SetPreTanAlgorithm(TsTangentAlgorithm(v.In.Algorithm));
    k.SetPostTanAlgorithm(TsTangentAlgorithm(v.Out.Algorithm));
}

// Authored inner loops still occur in existing USD assets.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
// Keep the order of operations identical to ordinary keys. A one-ulp shift at a jump selects the other value.
TsSpline ConvertSpline(const TsSpline &s, double factor, TfType type, double width, auto time) {
    TsSpline result(type);
    result.SetCurveType(s.GetCurveType());
    TsKnotMap knots;
    for (const auto &old : s.GetKnots()) {
        auto v = ReadKnot(old);
        v.Time = time(v.Time);
        v.Value *= factor;
        v.Left *= factor;
        for (auto *tangent : {&v.In, &v.Out}) {
            tangent->Width *= width;
            tangent->Slope *= factor / width;
        }
        TsKnot knot(type);
        WriteKnot(knot, v);
        knot.SetCustomData(old.GetCustomData());
        knots.insert(knot);
    }
    result.SetKnots(knots);
    auto pre = s.GetPreExtrapolation(), post = s.GetPostExtrapolation();
    for (auto *end : {&pre, &post}) {
        end->slope *= factor / width;
        if (end->loopBoundaryTime) end->loopBoundaryTime = time(*end->loopBoundaryTime);
    }
    result.SetPreExtrapolation(pre);
    result.SetPostExtrapolation(post);
    if (s.HasLoops() && s.HasInnerLoops()) {
        auto loop = s.GetInnerLoopParams();
        loop.protoStart = time(loop.protoStart);
        loop.protoEnd = time(loop.protoEnd);
        loop.valueOffset *= factor;
        result.SetInnerLoopParams(loop);
    }
    return result;
}
} // namespace

Curve ReadCurve(Attribute attr, double start, double rate, double scale) {
    if (!HasSpline(attr)) return {};
    const auto s = Native(attr).GetSpline();
    if (s.IsEmpty()) return {};
    if (start == 0 && rate == 1 && scale == 1) return HoldCurve(s);
    return HoldCurve(ConvertSpline(s, scale, scale == 1 ? s.GetValueType() : TfType::Find<double>(), 1 / rate, [=](double t) { return (t - start) / rate; }));
}

Curve OutputCurve(const Curve &curve, double start, double rate, double scale, const std::string &type) {
    const auto out = type == "half" ? TfType::Find<GfHalf>() : type == "float" ? TfType::Find<float>() :
                                                                                 TfType::Find<double>();
    return HoldCurve(ConvertSpline(curve.Data->Spline, scale, out, rate, [=](double t) { return start + t * rate; }));
}
bool EqualCurve(const Curve &a, const Curve &b) { return a.Data->Spline == b.Data->Spline; }
bool SampleCurve(const Curve &c, double t, double &value) { return c.Data->Spline.Eval(t, &value); }
// Bound the Bezier control hull, including jumps, repeated regions and sloped ends.
double CurveBound(const Curve &c, double start, double end) {
    const auto &s = c.Data->Spline;
    double limit = 0;
    for (double time : {start, end}) {
        double value;
        if (s.Eval(time, &value)) limit = std::max(limit, std::abs(value));
    }
    const auto hermite = s.GetCurveType() == TsCurveTypeHermite;
    const auto keys = s.HasLoops() ? s.GetKnotsWithLoopsBaked(GfInterval{start, end}) : s.GetKnots();
    std::optional<Knot> previous;
    for (const auto &key : keys) {
        const auto k = ReadKnot(key);
        const auto left = k.Jump ? k.Left : k.Value;
        limit = std::max({limit, std::abs(k.Value), std::abs(left)});
        if (previous && previous->Interpolation == TsInterpCurve) {
            const double width = (k.Time - previous->Time) / 3;
            limit = std::max({limit, std::abs(left - k.In.Slope * (hermite ? width : k.In.Width)), std::abs(previous->Value + previous->Out.Slope * (hermite ? width : previous->Out.Width))});
        }
        previous = k;
    }
    return limit;
}
std::vector<double> CurveTimes(const Curve &c, std::optional<double> loopEnd) {
    const auto &s = c.Data->Spline;
    if (loopEnd && (!s.HasLoops() || *loopEnd <= 0)) return {};
    const auto knots = loopEnd ? s.GetKnotsWithLoopsBaked(GfInterval{0, *loopEnd}) : s.GetKnots();
    std::vector<double> times;
    times.reserve(knots.size());
    for (const auto &k : knots) times.push_back(k.GetTime());
    return times;
}
Knot GetKnot(const Curve &c, double time) {
    TsKnot k;
    if (c.Data->Spline.GetKnot(time, &k)) return ReadKnot(k);
    return {.Time = time};
}
CurveSettings Settings(const Curve &c) {
    const auto &s = c.Data->Spline;
    auto end = [](auto v) { return End{int(v.mode), v.slope, v.loopBoundaryTime}; };
    CurveSettings result{int(s.GetCurveType()), end(s.GetPreExtrapolation()), end(s.GetPostExtrapolation())};
    if (s.HasLoops() && s.HasInnerLoops()) {
        auto p = s.GetInnerLoopParams();
        return {result.Type, result.Before, result.After, p.protoStart, p.protoEnd, p.valueOffset, p.numPreLoops, p.numPostLoops};
    }
    return result;
}
Curve ChangeSettings(const Curve &c, const CurveSettings &v) {
    auto s = c.Data->Spline;
    auto end = [](const End &e) {
        TsExtrapolation x(TsExtrapMode(e.Mode));
        x.slope = e.Slope;
        x.loopBoundaryTime = e.Boundary;
        return x;
    };
    s.SetCurveType(TsCurveType(v.Type));
    s.SetPreExtrapolation(end(v.Before));
    s.SetPostExtrapolation(end(v.After));
    if (s.HasLoops() && s.HasInnerLoops()) s.SetInnerLoopParams({v.Start, v.Stop, v.Pre, v.Post, v.Offset});
    return HoldCurve(s);
}
#pragma clang diagnostic pop
Curve MakeCurve(const std::vector<Knot> &keys) {
    TsSpline s(TfType::Find<double>());
    TsKnotMap knots;
    for (const auto &v : keys) {
        TsKnot k(s.GetValueType());
        WriteKnot(k, v);
        knots.insert(k);
    }
    s.SetKnots(knots);
    if (!keys.empty()) {
        if (keys.front().Interpolation == TsInterpValueBlock) s.SetPreExtrapolation(TsExtrapolation(TsExtrapValueBlock));
        if (keys.back().Interpolation == TsInterpValueBlock) s.SetPostExtrapolation(TsExtrapolation(TsExtrapValueBlock));
    }
    return HoldCurve(s);
}
Curve ChangeKnot(const Curve &c, std::optional<double> old_time, const Knot *v) {
    TsSpline s = c ? c.Data->Spline : TsSpline(TfType::Find<double>());
    TsKnot k(s.GetValueType());
    if (old_time) {
        if (!s.GetKnot(*old_time, &k)) return c;
        if (!v || *old_time != v->Time) s.RemoveKnot(*old_time);
    }
    if (v) {
        WriteKnot(k, *v);
        if (!s.SetKnot(k)) return c;
    }
    return s.IsEmpty() ? Curve{} : HoldCurve(s);
}
Curve KeyCurve(const Curve &c, double t, double value) {
    auto s = c.Data->Spline;
    TsKnot k(s.GetValueType());
    if (!s.GetKnot(t, &k)) {
        if (s.CanBreakdown(t) && s.Breakdown(t)) s.GetKnot(t, &k);
        else {
            if (s.HasLoops() && !s.GetKnots().GetTimeSpan().Contains(t)) return c;
            k.SetTime(t);
            k.SetNextInterpolation(TsInterpLinear);
        }
    }
    KnotType(k, [&]<class T>() { k.SetValue(T(value)); });
    if (!s.SetKnot(k)) return c;
    return HoldCurve(s);
}

uint8_t CurveVersion(const Curve &c) { return Ts_BinaryDataAccess::GetBinaryFormatVersion(c.Data->Spline); }
std::string CurveText(const Curve &c, size_t indent) {
    std::ostringstream stream;
    Sdf_TextOutput output(stream, "curve");
    Sdf_FileIOUtility::WriteSpline(output, indent, c.Data->Spline);
    output.Close();
    return std::move(stream).str();
}
std::vector<uint8_t> CurveBinary(const Curve &c, std::map<double, Value> &data) {
    std::vector<uint8_t> bytes;
    const std::unordered_map<double, VtDictionary> *custom;
    Ts_BinaryDataAccess::GetBinaryData(c.Data->Spline, &bytes, &custom);
    for (const auto &[t, dict] : *custom) data.emplace(t, *Convert(VtValue(dict)));
    return bytes;
}
std::string EncodeCurve(const Curve &c) {
    const auto &s = c.Data->Spline;
    std::vector<uint8_t> bytes;
    const std::unordered_map<double, VtDictionary> *custom;
    Ts_BinaryDataAccess::GetBinaryData(s, &bytes, &custom);
    if (custom->empty()) return {reinterpret_cast<const char *>(bytes.data()), bytes.size()};
    const char *type = s.IsHolding<float>() ? "float" : s.IsHolding<GfHalf>() ? "half" :
                                                                                "double";
    return std::string("#usda 1.4\ndef \"C\" {\n    ") + type + " v.spline = {\n" + CurveText(c, 1) + "    }\n}\n";
}
Curve DecodeCurve(const std::string &bytes) {
    if (bytes.starts_with("#usda")) {
        auto layer = SdfLayer::CreateAnonymous("curve.usda");
        if (!layer->ImportFromString(bytes)) return {};
        auto attr = layer->GetAttributeAtPath(SdfPath("/C.v"));
        return attr ? HoldCurve(attr->GetSpline()) : Curve{};
    }
    return HoldCurve(Ts_BinaryDataAccess::CreateSplineFromBinaryData({bytes.begin(), bytes.end()}, {}));
}

ValueType TypeOf(Attribute attr) {
    const auto type = Native(attr).GetTypeName();
    const auto &value = type.GetScalarType().GetDefaultValue();
#define USD_TYPE(tag, T) \
    if (value.IsHolding<T>()) return {UsdStorage##tag, type.IsArray()};
#define USD_FLAT(tag, name, crate, element, scalar, count, T) USD_TYPE(tag, T)
    USD_STORAGE_TYPES(USD_FLAT, USD_SKIP_STORAGE)
    USD_TEXT_TYPES(USD_TYPE)
#undef USD_FLAT
#undef USD_TYPE
#undef USD_TEXT_TYPES
    return {};
}

bool detail::ReadScalar(Attribute attr, Storage type, Time time, void *out) {
    VtValue value;
    if (!Read(attr, time, value)) return false;
    switch (type) {
#define USD_SCALAR(tag, name, crate, element, scalar, count, T)                        \
    case UsdStorage##tag: {                                                            \
        static_assert(sizeof(T) == sizeof(element) && alignof(T) >= alignof(element)); \
        if (!value.IsHolding<T>()) return false;                                       \
        std::memcpy(out, &value.UncheckedGet<T>(), sizeof(T));                         \
        return true;                                                                   \
    }
        USD_STORAGE_TYPES(USD_SCALAR, USD_SKIP_STORAGE)
#undef USD_SCALAR
        default: return false;
    }
}

std::shared_ptr<const void> detail::ReadArray(Attribute attr, Storage type, Time time, size_t &count) {
    VtValue value;
    if (!Read(attr, time, value)) return {};
    switch (type) {
#define USD_ARRAY(tag, name, crate, element, scalar, width, T)    \
    case UsdStorage##tag: {                                       \
        if (!value.IsHolding<VtArray<T>>()) return {};            \
        auto owner = std::make_shared<VtValue>(std::move(value)); \
        const auto &array = owner->UncheckedGet<VtArray<T>>();    \
        count = array.size();                                     \
        return {std::move(owner), array.cdata()};                 \
    }
        USD_STORAGE_TYPES(USD_ARRAY, USD_SKIP_STORAGE)
#undef USD_ARRAY
        default: return {};
    }
}
std::optional<Value> GetValue(Attribute attr, Time time) {
    VtValue value;
    if (!Read(attr, time, value) || value.GetTypeid() != Native(attr).GetTypeName().GetType().GetTypeid()) return {};
    return Convert(value);
}
std::optional<Value> detail::ReadText(Attribute attr, Storage type, bool array, Time time) {
    const auto declared = TypeOf(attr);
    if (declared.Type != type || declared.IsArray != array) return {};
    return GetValue(attr, time);
}
bool ValuesEqual(Attribute a, Attribute b, Time time) {
    VtValue x, y;
    const bool left = Read(a, time, x), right = Read(b, time, y);
    return left == right && (!left || x == y);
}
std::map<std::string, Value> detail::AuthoredMetadata(const Stage *owner, UsdObjectKind kind, int32_t index, std::span<const std::string_view> excluded) {
    std::map<std::string, Value> result;
    for (const auto &[key, value] : Native(*owner, kind, index).GetAllAuthoredMetadata()) {
        if (!std::ranges::contains(excluded, key.GetString())) result.emplace(key.GetString(), Convert(value).value_or(Value{}));
    }
    return result;
}
std::optional<Value> detail::Metadata(const Stage *owner, UsdObjectKind kind, int32_t index, std::string_view field) {
    const auto &obj = Native(*owner, kind, index);
    auto key = Name(field);
    if (!obj.HasAuthoredMetadata(key)) return {};
    // GetMetadata merges schema defaults into dictionaries. Preserve only authored entries.
    if (key == SdfFieldKeys->CustomData || key == SdfFieldKeys->AssetInfo) {
        const auto all = obj.GetAllAuthoredMetadata();
        const auto it = all.find(key);
        return it == all.end() ? std::nullopt : Convert(it->second);
    }
    VtValue value;
    return obj.GetMetadata(key, &value) ? Convert(value) : std::nullopt;
}

std::optional<File::Mapping> detail::OpenPackageMember(const std::string &path) {
    if (!ArIsPackageRelativePath(path)) return {};
    const auto asset = ArGetResolver().OpenAsset(ArResolvedPath(path));
    if (!asset) return {};
    auto buffer = asset->GetBuffer();
    if (!buffer) return {};
    return File::Mapping{buffer, std::as_bytes(std::span{buffer.get(), asset->GetSize()})};
}

struct CollectionQuery {
    UsdCollectionMembershipQuery Query;
};
Membership MembershipOf(Prim prim, std::string_view name) {
    auto membership = std::make_shared<CollectionQuery>();
    UsdCollectionAPI(Native(prim), Name(name)).ComputeMembershipQuery(&membership->Query);
    return membership;
}

namespace {
using Expr = SdfPathExpression;
size_t ReferenceIndex(const Expr::ExpressionReference &ref) {
    size_t i = SIZE_MAX;
    if (ref.name.starts_with('r')) std::from_chars(ref.name.data() + 1, ref.name.data() + ref.name.size(), i);
    return i;
}

Expr ReferenceSlot(size_t i) {
    Expr::ExpressionReference slot;
    slot.name = "r" + std::to_string(i);
    return Expr::MakeAtom(std::move(slot));
}

void SplitPattern(const Expr &expr, const std::string &owner, CollectionFields &fields) {
    if (!expr.ContainsExpressionReferences()) {
        fields.Expression = expr.GetText();
        return;
    }
    const auto capture = [&](const Expr::ExpressionReference &ref) {
        if (ref == Expr::ExpressionReference::Weaker()) return Expr::Nothing();
        fields.References.push_back((ref.path.IsEmpty() ? owner : ref.path.GetString()) + ".collection:" + ref.name);
        return ReferenceSlot(fields.References.size() - 1);
    };
    fields.Expression = expr.ResolveReferences(capture).GetText();
}
} // namespace

bool ValidCollectionName(std::string_view name) {
    const std::string text{name};
    return name != "_" && SdfPath::IsValidNamespacedIdentifier(text) &&
        !UsdCollectionAPI::IsSchemaPropertyBaseName(TfToken(text.substr(text.rfind(':') + 1)));
}

std::string ParsePattern(std::string_view text, const std::string &owner, CollectionFields &fields) {
    TfErrorMark errors;
    Expr expr{std::string{text}};
    if (!errors.IsClean()) {
        errors.Clear();
        return expr.GetParseError();
    }
    if (!expr.IsAbsolute() || expr.ContainsWeakerExpressionReference()) return "Use absolute paths and explicit collection references.";
    SplitPattern(expr, owner, fields);
    return {};
}

// Sdf can fold away whole subexpressions during substitution. Renumber only the surviving references.
std::vector<size_t> RemovePatternReferences(std::string &expression, std::span<const size_t> slots) {
    const auto prune = [&](const Expr::ExpressionReference &ref) {
        return std::ranges::binary_search(slots, ReferenceIndex(ref)) ? Expr::Nothing() : Expr::MakeAtom(ref);
    };
    std::vector<size_t> kept;
    const auto renumber = [&](const Expr::ExpressionReference &ref) {
        kept.push_back(ReferenceIndex(ref));
        return ReferenceSlot(kept.size() - 1);
    };
    expression = Expr(expression).ResolveReferences(prune).ResolveReferences(renumber).GetText();
    return kept;
}

std::string PrintPattern(const std::string &text, std::span<const std::string> references, const std::string &owner) {
    if (references.empty()) return text;
    const auto restore = [&](const Expr::ExpressionReference &slot) {
        const auto i = ReferenceIndex(slot);
        if (i >= references.size()) return Expr::Nothing();
        const auto &target = references[i];
        Expr::ExpressionReference ref;
        ref.name = CollectionName(target);
        if (ref.name.empty()) return Expr::Nothing();
        if (const auto site = target.substr(0, target.find('.')); site != owner) ref.path = SdfPath(site);
        return Expr::MakeAtom(std::move(ref));
    };
    return Expr(text).ResolveReferences(restore).GetText();
}

std::vector<SiteBinding> SiteBindingsOf(Prim prim) {
    const UsdShadeMaterialBindingAPI api(Native(prim));
    std::vector<SiteBinding> result;
    const TfToken purposes[]{UsdShadeTokens->allPurpose, UsdShadeTokens->full, UsdShadeTokens->preview};
    for (auto purpose : ShadingPurposes) {
        const auto &token = purposes[uint8_t(purpose)];
        const auto add = [&](const auto &candidate, std::string collection) {
            const auto &rel = candidate.GetBindingRel();
            if (!rel || !rel.IsAuthored()) return;
            const bool strong = UsdShadeMaterialBindingAPI::GetMaterialBindingStrength(rel) == UsdShadeTokens->strongerThanDescendants;
            result.push_back({rel.GetName().GetString(), std::move(collection), candidate.GetMaterialPath().GetString(), purpose, strong});
        };
        add(api.GetDirectBinding(token), {});
        for (const auto &binding : api.GetCollectionBindings(token)) add(binding, binding.GetCollectionPath().GetString());
    }
    return result;
}

std::map<std::string, CollectionFields> CollectionsOf(Prim prim) {
    std::map<std::string, CollectionFields> result;
    for (const auto &api : UsdCollectionAPI::GetAllCollections(Native(prim))) {
        const auto name = api.GetName();
        const bool link = name == TfToken("lightLink") || name == TfToken("shadowLink");
        CollectionFields fields;
        fields.DisplayName = api.GetCollectionAttr().GetDisplayName();
        const auto index = [](const UsdAttribute &attr, const auto &tokens) {
            TfToken token;
            if (!attr.Get(&token)) return 0u;
            const auto it = std::ranges::find(tokens, token.GetString());
            return it == std::end(tokens) ? 0u : uint32_t(it - tokens);
        };
        fields.Mode = CollectionMode(index(api.GetModeAttr(), CollectionModes));
        fields.Expand = Expansion(index(api.GetExpansionRuleAttr(), ExpansionRules));
        bool root;
        const auto attr = api.GetIncludeRootAttr();
        if (attr.HasAuthoredValueOpinion() && attr.Get(&root)) fields.IncludeRoot = root;
        SdfPathVector paths;
        if (api.GetIncludesRel().GetTargets(&paths)) fields.Includes = Strings(paths);
        if (api.GetExcludesRel().GetTargets(&paths)) fields.Excludes = Strings(paths);
        Expr expr;
        if (api.GetMembershipExpressionAttr().Get(&expr)) SplitPattern(expr, Path(prim), fields);
        if (link && fields == CollectionFields{} && Native(prim).HasAPI(TfToken("LightAPI"))) continue;
        result.emplace(api.GetCollectionPath().GetString(), std::move(fields));
    }
    return result;
}

static std::vector<std::string> SchemaNames(const PatternSite &site, auto names) {
    TfTokenVector applied;
    for (const auto &api : site.Apis) applied.emplace_back(api);
    const auto &registry = UsdSchemaRegistry::GetInstance();
    const auto type = TfToken(site.Type);
    if (applied.empty()) {
        if (const auto *definition = registry.FindConcretePrimDefinition(type)) return Strings(names(*definition));
    } else if (const auto definition = registry.BuildComposedPrimDefinition(type, applied)) return Strings(names(*definition));
    return {};
}

std::vector<std::string> SchemaProperties(const PatternSite &site) {
    return SchemaNames(site, [](const auto &definition) -> const auto & { return definition.GetPropertyNames(); });
}

struct PatternIndex {
    using Subject = const PatternSite *;
    std::vector<SdfPath> Paths;
    std::unordered_map<SdfPath, PatternSite, SdfPath::Hash> Facts;
    SdfPredicateLibrary<Subject> Library;
    PatternIndex();
    PatternIndex(const PatternIndex &) = delete;
    Subject Lookup(const SdfPath &path) const {
        const auto it = Facts.find(path);
        return it == Facts.end() ? nullptr : &it->second;
    }
};

std::shared_ptr<const PatternIndex> IndexPatternSites(std::vector<PatternSite> sites, bool predicates) {
    auto index = std::make_shared<PatternIndex>();
    index->Paths.reserve(sites.size());
    if (predicates) index->Facts.reserve(sites.size());
    // Compose built-in and explicit APIs once per distinct schema signature, including multiple-apply instances.
    std::map<std::pair<std::string, std::vector<std::string>>, std::vector<std::string>> applied;
    for (auto &site : sites) {
        const auto &path = index->Paths.emplace_back(site.Path);
        if (!predicates) continue;
        if (!site.Type.empty() || !site.Apis.empty()) {
            const auto [it, first] = applied.try_emplace({site.Type, site.Apis});
            if (first) it->second = SchemaNames(site, [](const auto &definition) -> const auto & { return definition.GetAppliedAPISchemas(); });
            site.Apis = it->second;
        }
        index->Facts.emplace(path, std::move(site));
    }
    return index;
}

std::string ValidatePattern(const std::string &text) {
    // Parsing checked the syntax. Only predicates require binding against the supported library.
    if (!text.contains('{')) return {};
    std::vector<uint8_t> unused;
    return MatchPattern(text, {}, {}, unused);
}

// Bind the predicate names once per index. Each expression only binds its arguments.
PatternIndex::PatternIndex() {
    using Result = SdfPredicateFunctionResult;
    // The native namespace contains concrete, defined prims.
    Library.Define("defined", [](Subject site, bool value) { return Result::MakeVarying(site && value); }, {{"isDefined", true}});
    Library.Define("abstract", [](Subject site, bool value) { return Result::MakeVarying(site && !value); }, {{"isAbstract", true}});
    const auto prim = [](Subject site) { return site && !site->Path.contains('.'); };
    // Model hierarchy is contiguous. A component cannot make a model of its children.
    const auto isModel = [this](Subject site, bool group) {
        if (site->Kind.empty()) return false;
        const auto kind = TfToken(site->Kind);
        if (!(group ? KindRegistry::IsGroup(kind) : KindRegistry::IsModel(kind))) return false;
        for (auto path = SdfPath(site->Path).GetParentPath(); !path.IsAbsoluteRootPath() && !path.IsEmpty(); path = path.GetParentPath()) {
            const auto *parent = Lookup(path);
            if (!parent || !KindRegistry::IsGroup(TfToken(parent->Kind))) return false;
        }
        return true;
    };
    Library.Define("model", [prim, isModel](Subject site, bool value) { return Result::MakeVarying(prim(site) && isModel(site, false) == value); }, {{"isModel", true}});
    Library.Define("group", [prim, isModel](Subject site, bool value) { return Result::MakeVarying(prim(site) && isModel(site, true) == value); }, {{"isGroup", true}});
    using Arguments = std::vector<SdfPredicateExpression::FnArg>;
    using Predicate = SdfPredicateLibrary<Subject>::PredicateFunction;
    // Bind the requested names once. USD accepts several alternatives in one predicate call.
    const auto forPrim = [prim](auto match) -> Predicate {
        return [prim, match = std::move(match)](Subject site) { return Result::MakeVarying(prim(site) && match(site)); };
    };
    const auto anyName = [&](const char *token, auto make) {
        Library.DefineBinder(token, [make](const Arguments &args) -> Predicate {
            std::vector<std::string> names;
            std::string instance;
            bool strict = false;
            for (const auto &arg : args) {
                if (arg.argName == "strict") {
                    if (arg.value.IsHolding<bool>()) strict = arg.value.UncheckedGet<bool>();
                    else if (arg.value.IsHolding<int>()) strict = arg.value.UncheckedGet<int>() != 0;
                    else if (arg.value.IsHolding<std::string>()) strict = arg.value.UncheckedGet<std::string>().find_first_of("1yY") == 0;
                } else if (!arg.value.IsHolding<std::string>()) return nullptr;
                else if (arg.argName == "instanceName") instance = arg.value.UncheckedGet<std::string>();
                else if (arg.argName.empty()) names.push_back(arg.value.UncheckedGet<std::string>());
                else return nullptr;
            }
            return names.empty() ? Predicate{} : make(names, strict, instance);
        });
    };
    anyName("specifier", [forPrim](const auto &names, bool, const auto &) -> Predicate {
        for (const auto &name : names)
            if (name != "def" && name != "over" && name != "class") return {};
        return forPrim([defined = std::ranges::contains(names, "def")](Subject) { return defined; });
    });
    anyName("kind", [forPrim](const auto &names, bool strict, const auto &) -> Predicate {
        TfTokenVector kinds;
        for (const auto &name : names)
            if (KindRegistry::HasKind(TfToken(name))) kinds.emplace_back(name);
        if (kinds.empty()) return {};
        return forPrim([kinds = std::move(kinds), strict](Subject site) {
            const auto actual = TfToken(site->Kind);
            return !actual.IsEmpty() && std::ranges::any_of(kinds, [&](const auto &kind) { return strict ? actual == kind : KindRegistry::IsA(actual, kind); });
        });
    });
    anyName("isa", [forPrim](const auto &names, bool strict, const auto &) -> Predicate {
        std::vector<TfType> types;
        for (const auto &name : names)
            if (const auto type = UsdSchemaRegistry::GetTypeFromSchemaTypeName(TfToken(name))) types.push_back(type);
        return forPrim([types = std::move(types), strict](Subject site) {
            const auto actual = UsdSchemaRegistry::GetTypeFromSchemaTypeName(TfToken(site->Type));
            return actual && std::ranges::any_of(types, [&](const auto &type) { return strict ? actual == type : actual.IsA(type); });
        });
    });
    anyName("hasAPI", [forPrim](const auto &names, bool, const auto &instance) -> Predicate {
        return forPrim([names, instance](Subject site) {
            return std::ranges::any_of(site->Apis, [&](std::string_view api) {
                const auto colon = api.find(':');
                return std::ranges::contains(names, api.substr(0, colon)) && (instance.empty() || (colon != api.npos && api.substr(colon + 1) == instance));
            });
        });
    });
    Library.DefineBinder("variant", [forPrim](const Arguments &args) -> Predicate {
        std::vector<std::pair<std::string, ArchRegex>> patterns;
        for (const auto &arg : args) {
            if (arg.argName.empty() || !arg.value.IsHolding<std::string>()) return nullptr;
            auto &pattern = patterns.emplace_back(arg.argName, ArchRegex(arg.value.UncheckedGet<std::string>(), ArchRegex::GLOB));
            if (!pattern.second) return nullptr;
        }
        return forPrim([patterns = std::move(patterns)](Subject site) {
            return std::ranges::all_of(patterns, [&](const auto &p) {
                const auto it = site->Variants.find(p.first);
                return p.second.Match(it == site->Variants.end() ? std::string{} : it->second);
            });
        });
    });
}

std::string MatchPattern(const std::string &text, const std::shared_ptr<const PatternIndex> &index, std::span<const std::span<const uint8_t>> references, std::vector<uint8_t> &matches) {
    using Bits = std::vector<uint8_t>;
    TfErrorMark errors;
    Expr expr(text);
    if (!errors.IsClean()) {
        errors.Clear();
        return expr.GetParseError();
    }
    static const PatternIndex empty;
    const auto &sites = index ? *index : empty;
    const auto &paths = sites.Paths;
    const auto lookup = [&](const SdfPath &path) { return sites.Lookup(path); };
    bool invalid = false;
    auto evaluate = [&](const Expr &part) {
        Bits result(paths.size());
        if (part.IsEmpty()) return result;
        const auto eval = SdfMakePathExpressionEval(part, sites.Library);
        if (eval.IsEmpty()) invalid = true;
        else
            for (size_t i = 0; i < paths.size(); ++i) result[i] = bool(eval.Match(paths[i], lookup));
        return result;
    };
    if (!expr.ContainsExpressionReferences()) matches = evaluate(expr);
    else {
        // Keep references shared. Sdf supplies the parse order and matches each path pattern.
        std::vector<Bits> stack;
        const auto logic = [&](Expr::Op op, int index) {
            if (op == Expr::Complement) {
                if (index == 1)
                    for (auto &x : stack.back()) x ^= 1;
            } else if (index == 2) {
                auto rhs = std::move(stack.back());
                stack.pop_back();
                auto &lhs = stack.back();
                for (size_t i = 0; i < paths.size(); ++i)
                    lhs[i] = op == Expr::Difference ? lhs[i] && !rhs[i] : op == Expr::Intersection ? lhs[i] && rhs[i] :
                                                                                                     lhs[i] || rhs[i];
            }
        };
        const auto reference = [&](const Expr::ExpressionReference &ref) {
            const auto i = ReferenceIndex(ref);
            if (i < references.size() && references[i].size() == paths.size()) stack.emplace_back(references[i].begin(), references[i].end());
            else stack.emplace_back(paths.size());
        };
        const auto atom = [&](const Expr::PathPattern &pattern) { stack.push_back(evaluate(Expr::MakeAtom(pattern))); };
        expr.Walk(logic, reference, atom);
        if (!stack.empty()) matches = std::move(stack.back());
    }
    if (!errors.IsClean() || invalid) {
        errors.Clear();
        return "Invalid USD pattern or unsupported predicate.";
    }
    return {};
}
bool Includes(const Membership &membership, const std::string &path) { return membership->Query.IsPathIncluded(SdfPath(path)); }

namespace {
UsdShadeMaterial ResolveMaterial(Prim prim, MaterialPurpose purpose, UsdRelationship *winner = nullptr) {
    auto &cache = prim.Owner->Handle->Bindings;
    if (!cache) cache = std::make_unique<BindingCaches>();
    static const TfToken purposes[]{UsdShadeTokens->allPurpose, UsdShadeTokens->full, UsdShadeTokens->preview, TfToken("physics")};
    const auto i = uint8_t(purpose);
    return UsdShadeMaterialBindingAPI(Native(prim)).ComputeBoundMaterial(&cache->Bindings[i], &cache->Collections, purposes[i], winner);
}

// Variant edits can remove the target while leaving bindings on its ancestors.
std::optional<Prim> BindingSite(const Stage &stage, std::string_view path) {
    for (SdfPath at{std::string(path)}; at.IsPrimPath(); at = at.GetParentPath())
        if (auto prim = stage.Handle->Source->GetPrimAtPath(at)) return Append<Prim>(stage, stage.Handle->Prims, prim);
    return {};
}

bool AuthoredEmpty(const UsdPrim &prim, MaterialPurpose purpose) {
    const auto name = Name(MaterialRelationships[uint8_t(purpose)]);
    for (auto p = prim; !p.IsPseudoRoot(); p = p.GetParent()) {
        if (auto rel = p.GetRelationship(name)) {
            SdfPathVector targets;
            rel.GetTargets(&targets);
            if (targets.empty() && rel.IsAuthored()) return true;
        }
    }
    return false;
}
} // namespace

std::optional<Prim> BoundMaterial(Prim prim, MaterialPurpose purpose) {
    auto material = ResolveMaterial(prim, purpose);
    return material ? Append<Prim>(*prim.Owner, prim.Owner->Handle->Prims, material.GetPrim()) : std::nullopt;
}
std::optional<Prim> BoundMaterial(const Stage &stage, std::string_view path, MaterialPurpose purpose) {
    const auto prim = BindingSite(stage, path);
    return prim ? BoundMaterial(*prim, purpose) : std::nullopt;
}
ShadingOpinions MaterialOpinions(Prim prim) {
    ShadingOpinions result;
    UsdRelationship all;
    for (const auto purpose : ShadingPurposes) {
        auto &opinion = result[uint8_t(purpose)];
        UsdRelationship winner;
        const auto material = ResolveMaterial(prim, purpose, &winner);
        // A fallback must not become an authored full or preview binding on export.
        if (material && winner != all) opinion = material.GetPath().GetString();
        else if (AuthoredEmpty(Native(prim), purpose)) opinion.emplace();
        if (purpose == MaterialPurpose::All) all = winner;
    }
    return result;
}
ShadingOpinions MaterialOpinions(const Stage &stage, std::string_view path) {
    const auto prim = BindingSite(stage, path);
    return prim ? MaterialOpinions(*prim) : ShadingOpinions{};
}

namespace {
// Return the output of the first node graph with an own node's name along the first connections.
UsdAttribute OwnNodeOutput(UsdShadeConnectionSourceInfo source) {
    const auto name = Name(OwnNodeName);
    for (std::set<SdfPath> visited; source && source.source.IsContainer();) {
        const auto prim = source.source.GetPrim();
        const bool output = source.sourceType == UsdShadeAttributeType::Output;
        const auto attr = output ? source.source.GetOutput(source.sourceName).GetAttr() : source.source.GetInput(source.sourceName).GetAttr();
        if (!attr || !visited.insert(attr.GetPath()).second) return {};
        if (prim.HasAttribute(name)) return output ? attr : UsdAttribute{};
        const auto next = UsdShadeConnectableAPI::GetConnectedSources(attr);
        if (next.empty()) return {};
        source = next.front();
    }
    return {};
}
} // namespace

InputSource SourceOf(Prim prim, std::string_view property) {
    const auto attr = Native(prim).GetAttribute(Name(property));
    if (!attr) return {};
    const bool shader_only = property.starts_with("outputs:");
    // Read the first hop as an attribute so mesheditor: ports can share the same traversal.
    for (const auto &source : UsdShadeConnectableAPI::GetConnectedSources(attr)) {
        UsdShadeAttributeVector values;
        if (const auto own = OwnNodeOutput(source)) {
            values.push_back(own);
        } else if (source.sourceType == UsdShadeAttributeType::Output) {
            auto output = source.source.GetOutput(source.sourceName);
            if (source.source.IsContainer()) values = UsdShadeUtils::GetValueProducingAttributes(output, shader_only);
            else values.push_back(output.GetAttr());
        } else if (source.source.IsContainer()) {
            values = UsdShadeUtils::GetValueProducingAttributes(source.source.GetInput(source.sourceName), shader_only);
        }
        if (values.empty()) continue;
        const auto &value = values.front();
        const auto owner = value.GetPrim() == Native(prim) ? prim : *Append<Prim>(*prim.Owner, prim.Owner->Handle->Prims, value.GetPrim());
        Property result{owner, value.GetName().GetString()};
        if (UsdShadeOutput::IsOutput(value)) return ShaderOutput{std::move(result)};
        return result;
    }
    if (!shader_only && attr.HasAuthoredValue()) return Property{prim, std::string{property}};
    return {};
}

std::string ColorSpaceOf(Attribute attribute) {
    const auto &attr = Native(attribute);
    if (auto space = attr.GetColorSpace(); !space.IsEmpty()) return space.GetString();
    // ComputeColorSpaceName discards inherited names such as sRGB and acescg that MaterialX understands.
    for (auto p = attr.GetPrim(); p; p = p.GetParent()) {
        TfToken space;
        if (p.HasAPI<UsdColorSpaceAPI>() && UsdColorSpaceAPI(p).GetColorSpaceNameAttr().Get(&space) && !space.IsEmpty()) return space.GetString();
    }
    return {};
}

std::vector<std::string> VariantSets(Prim prim) { return Native(prim).GetVariantSets().GetNames(); }
std::vector<std::string> Variants(Prim prim, std::string_view set) { return Native(prim).GetVariantSet(std::string(set)).GetVariantNames(); }
std::optional<std::string> VariantSelection(Prim prim, std::string_view set) {
    auto selection = Native(prim).GetVariantSet(std::string(set)).GetVariantSelection();
    if (selection.empty()) return {};
    return selection;
}
bool SetVariantSelection(Prim prim, std::string_view set, std::string_view variant, std::span<const Token> blocked) {
    auto &stage = *prim.Owner->Handle;
    auto layer = stage.Source->GetRootLayer();
    const auto path = Native(prim).GetPath();
    SdfVariantSelectionMap choices;
    for (auto &item : blocked) choices[item.Text] = "";
    if (!set.empty()) choices[std::string(set)] = variant;
    stage.Invalidate();
    SdfChangeBlock change;
    if (!SdfCreatePrimInLayer(layer, path)) return false;
    if (choices.empty()) layer->EraseField(path, SdfFieldKeys->VariantSelection);
    else layer->SetField(path, SdfFieldKeys->VariantSelection, choices);
    return true;
}

namespace {
SdfReferenceVector References(const SdfLayerHandle &layer, const SdfPath &path) {
    SdfReferenceListOp op;
    layer->HasField(path, SdfFieldKeys->References, &op);
    return op.GetAppliedItems();
}
} // namespace

std::optional<std::string> VariantReference(const Stage &stage, std::string_view owner, std::string_view set, std::string_view variant) {
    auto path = SdfPath(std::string(owner)).AppendVariantSelection(std::string(set), std::string(variant));
    const auto single = [](const auto &items) { return items.size() == 1 && items.front().IsInternal() && !items.front().GetPrimPath().IsEmpty(); };
    for (const auto &layer : stage.Handle->Source->GetLayerStack(false)) {
        auto refs = References(layer, path);
        if (refs.empty()) continue;
        if (!single(refs)) return {};
        auto &source = refs.front().GetPrimPath();
        auto child = References(layer, source.AppendChild(Name(set)));
        return (single(child) ? child.front().GetPrimPath() : source).GetString();
    }
    return {};
}

std::optional<std::string> AuthoredVariantTarget(const Stage &stage, std::string_view owner, std::string_view set, std::string_view variant, std::string_view target, std::string_view relationship) {
    const SdfPath root{std::string(owner)}, prim{std::string(target)};
    if (!prim.HasPrefix(root)) return {};
    auto branch = root.AppendVariantSelection(std::string(set), std::string(variant));
    auto property = prim.ReplacePrefix(root, branch).AppendProperty(Name(relationship));
    for (const auto &layer : stage.Handle->Source->GetLayerStack(false)) {
        SdfPathListOp op;
        if (!layer->HasField(property, SdfFieldKeys->TargetPaths, &op)) continue;
        auto paths = op.GetAppliedItems();
        if (paths.size() > 1) return {};
        return paths.empty() ? std::string{} : paths.front().MakeAbsolutePath(prim).GetString();
    }
    return {};
}

void BeginSample(const Stage &stage, bool held) {
    auto &data = *stage.Handle;
    data.ClearHandles();
    data.Source->SetInterpolationType(held ? UsdInterpolationTypeHeld : UsdInterpolationTypeLinear);
    if (!data.Queries) data.Queries.emplace();
}
bool Reload(Stage &stage) {
    auto &data = *stage.Handle;
    data.ClearHandles();
    data.Invalidate();
    TfErrorMark errors;
    data.Source->Reload();
    return errors.IsClean() && ValidRates(data.Source);
}
namespace {
bool ValidSchedule(const ClipSet &set) {
    if (set.Files.empty() || set.Active.empty()) return false;
    for (const bool timing : {false, true}) {
        const auto &points = set.Points(timing);
        const size_t gap = timing ? 2 : 1; // Only a timing jump can repeat a stage time.
        for (size_t i = 0; i < points.size(); ++i) {
            const auto [t, v] = points[i];
            if (!std::isfinite(t) || !std::isfinite(v) || (i && points[i - 1][0] > t) || (i >= gap && points[i - gap][0] == t)) return false;
            if (!timing && (v != std::floor(v) || v < 0 || v >= set.Files.size())) return false;
        }
    }
    return true;
}

bool PrimPathValid(const std::string &s) {
    return SdfPath::IsValidPathString(s) && SdfPath(s).IsAbsoluteRootOrPrimPath() && s != "/";
}

VtDictionary ClipDictionary(const ClipSets &sets, const UsdPrim &base = {}) {
    VtDictionary result;
    for (const auto &set : sets) {
        const auto points = [](const auto &items) {
            VtVec2dArray values(items.size());
            for (size_t i = 0; i < items.size(); ++i) values[i] = GfVec2d(items[i].data());
            return VtValue(std::move(values));
        };
        VtArray<SdfAssetPath> paths(set.Files.size());
        for (size_t i = 0; i < paths.size(); ++i) paths[i] = SdfAssetPath(set.Files[i]);
        VtDictionary dict;
        dict["primPath"] = set.Prim;
        dict["assetPaths"] = std::move(paths);
        dict["active"] = points(set.Active);
        dict["times"] = points(set.Times);
        dict["interpolateMissingClipValues"] = set.InterpolateMissing;
        if (!set.Manifest.empty()) dict["manifestAssetPath"] = SdfAssetPath(set.Manifest);
        // A relink regenerates the manifest. Mask any weaker dictionary entry in the session only.
        else if (base && base.HasAuthoredMetadataDictKey(UsdTokens->clips, TfToken(set.Name + ":manifestAssetPath"))) dict["manifestAssetPath"] = SdfValueBlock{};
        result[set.Name] = std::move(dict);
    }
    return result;
}
} // namespace

Value ClipMetadata(const ClipSets &sets) { return *Convert(VtValue(ClipDictionary(sets))); }

ClipSets ClipSetsOf(Prim prim) {
    const auto &p = Native(prim);
    if (!p.HasAuthoredMetadata(UsdTokens->clips)) return {};
    // Use the same ordered definitions as UsdClipsAPI::ComputeClipAssetPaths, including
    // template expansion, layer offsets, relocated prim paths and clipSets list editing.
    std::vector<Usd_ClipSetDefinition> defs;
    std::vector<std::string> names;
    Usd_ComputeClipSetDefinitionsForPrimIndex(p.GetPrimIndex(), &defs, &names);
    ArResolverScopedCache cache;
    ClipSets result;
    for (auto &&[d, name] : std::views::zip(defs, names)) {
        if (!d.clipAssetPaths || !d.clipActive || !d.clipPrimPath) continue;
        ClipSet set{.Name = std::move(name), .Prim = *d.clipPrimPath};
        const ArResolverContextBinder binder(d.sourceLayerStack->GetIdentifier().pathResolverContext);
        const auto &layer = d.sourceLayerStack->GetLayers()[d.indexOfLayerWhereAssetPathsFound];
        const auto anchor = [&](const SdfAssetPath &asset) {
            auto path = SdfComputeAssetPathRelativeToLayer(layer, asset.GetAssetPath());
            auto resolved = ArGetResolver().Resolve(path);
            return resolved.empty() ? path : resolved.GetPathString();
        };
        set.Files.reserve(d.clipAssetPaths->size());
        for (const auto &asset : *d.clipAssetPaths) set.Files.push_back(anchor(asset));
        if (d.clipManifestAssetPath) set.Manifest = anchor(*d.clipManifestAssetPath);
        set.InterpolateMissing = d.interpolateMissingClipValues.value_or(false);
        auto read = [&](const auto &entries, auto &dest) {
            dest.reserve(entries.size());
            for (const auto &v : entries) dest.push_back({d.toStageOffset * v[0], v[1]});
            if (!std::ranges::is_sorted(dest, {}, PointTime) && std::ranges::all_of(dest, [](auto v) { return std::isfinite(v[0]); }))
                std::ranges::stable_sort(dest, {}, PointTime);
        };
        read(*d.clipActive, set.Active);
        if (d.clipTimes) read(*d.clipTimes, set.Times);
        if (!ValidSchedule(set)) continue;
        if (set.Times.empty() && !d.toStageOffset.IsIdentity()) {
            const auto time = TimeOf(*prim.Owner);
            for (double t : {time.Start, std::max(time.Start + 1, time.End)})
                set.Times.push_back({t, d.toStageOffset.GetInverse() * t});
        }
        result.push_back(std::move(set));
    }
    return result;
}

std::string ClipProperty(Attribute attr) {
    const auto &a = Native(attr);
    return a.GetResolveInfo().GetSource() == UsdResolveInfoSourceValueClips ? a.GetPath().GetString() : std::string{};
}
ClipFields ClipFieldsOf(Prim prim) {
    ClipFields fields;
    const auto &root = Native(prim);
    const auto prefix = root.GetPath().GetString().size();
    for (auto p : UsdPrimRange(root))
        for (const auto &a : p.GetAttributes())
            if (a.GetResolveInfo().GetSource() == UsdResolveInfoSourceValueClips)
                fields.emplace_back(a.GetPath().GetString().substr(prefix), a.GetTypeName().GetAsToken().GetString());
    return fields;
}

bool SetClips(const Stage &stage, const std::string &path, const ClipSets &sets) {
    auto &source = stage.Handle->Source;
    auto prim = source->GetPrimAtPath(SdfPath(path));
    if (!prim || prim.IsInstanceProxy()) return false;
    std::vector<std::string> order;
    for (const auto &s : sets) {
        if (!ValidSchedule(s) || !SdfPath::IsValidIdentifier(s.Name) || !PrimPathValid(s.Prim)) return false;
        order.push_back(s.Name);
    }
    auto session = source->GetSessionLayer();
    auto metadata = ClipDictionary(sets, prim);
    SdfChangeBlock change;
    auto spec = SdfCreatePrimInLayer(session, prim.GetPath());
    if (!spec) return false;
    spec->SetInfo(UsdTokens->clipSets, VtValue(SdfStringListOp::CreateExplicit(order)));
    spec->SetInfo(UsdTokens->clips, VtValue(std::move(metadata)));
    return true;
}

// Each set may introduce different properties. Reference their declarations together
// below the clip opinions, keeping the destination path stable when the order changes.
std::optional<Stage> ClipStage(const ClipSets &sets, const std::string &prim, double rate) {
    if (!PrimPathValid(prim)) return {};
    auto stage = UsdStage::CreateInMemory();
    stage->SetTimeCodesPerSecond(rate);
    stage->SetFramesPerSecond(rate);
    stage->SetStartTimeCode(1);
    stage->SetEndTimeCode(1);
    std::vector<SdfReference> refs;
    TfToken type;
    for (const auto &set : sets) {
        if (set.Files.empty() || !PrimPathValid(set.Prim)) return {};
        const SdfPath src(set.Prim);
        SdfReference ref(set.Files.front(), src);
        if (std::ranges::contains(refs, ref)) continue;
        auto base = Open(set.Files.front());
        if (!base) return {};
        const auto &source = base->Handle->Source;
        const auto root = source->GetPrimAtPath(src);
        if (!root) return {};
        if (refs.empty()) {
            UsdGeomSetStageMetersPerUnit(stage, UsdGeomStageHasAuthoredMetersPerUnit(source) ? MetersPerUnit(*base) : 1);
            UsdGeomSetStageUpAxis(stage, UsdGeomGetStageUpAxis(source));
        }
        if (type.IsEmpty() || type == TfToken("Xform")) type = root.GetTypeName();
        refs.push_back(std::move(ref));
    }
    if (!stage->DefinePrim(SdfPath(prim), type).GetReferences().SetReferences(refs)) return {};
    return Wrap(stage);
}

std::set<std::string> CacheLayers(const Stage &stage) {
    std::set<std::string> files;
    for (const auto &layer : stage.Handle->Source->GetUsedLayers())
        if (const auto &path = layer->GetRealPath(); !path.empty()) files.insert(ArSplitPackageRelativePathOuter(path).first);
    return files;
}

// Share geometry only through unretimed references. The caller verifies the composed attributes before sharing.
std::string GeometrySource(const Stage &stage, std::string_view path) {
    auto &data = *stage.Handle;
    const auto &source = data.Source;
    const SdfPath placement{std::string(path)};
    const auto prim = source->GetPrimAtPath(placement);
    if (!prim) return {};
    const auto root = source->GetRootLayer();
    const auto layers = [&](const SdfLayerHandle &layer) -> const SdfLayerHandleVector & {
        auto [it, added] = data.Layers.try_emplace(layer);
        auto &list = it->second;
        const auto visit = [&](auto &&self, const SdfLayerHandle &sub) -> void {
            if (!sub || std::ranges::contains(list, sub) || source->IsLayerMuted(sub->GetIdentifier())) return;
            list.push_back(sub);
            for (const std::string &file : sub->GetSubLayerPaths()) self(self, SdfLayer::FindRelativeToLayer(sub, file));
        };
        if (added) visit(visit, layer);
        return list;
    };
    const auto refs = [&](const SdfLayerHandle &layer, const SdfPath &at, bool local) -> const SdfReferenceVector & {
        auto [it, added] = data.References.try_emplace(Site{layer, at});
        auto &list = it->second;
        if (!added) return list;
        list = References(layer, at);
        if (local)
            if (auto owner = source->GetPrimAtPath(at)) {
                for (auto &set : owner.GetVariantSets().GetNames()) {
                    const auto choice = owner.GetVariantSet(set).GetVariantSelection();
                    if (!choice.empty()) list.append_range(References(layer, at.AppendVariantSelection(set, choice)));
                }
            }
        std::erase_if(list, [](const auto &ref) { return !ref.GetLayerOffset().IsIdentity(); });
        return list;
    };
    const auto next = [&](const Site &site) -> Site {
        const auto &[stack, src] = site;
        for (auto at = src; at.IsPrimPath(); at = at.GetParentPath()) {
            for (const auto &layer : layers(stack)) {
                for (const auto &ref : refs(layer, at, stack == root)) {
                    auto child = ref.IsInternal() ? stack : SdfLayer::FindRelativeToLayer(layer, ref.GetAssetPath());
                    if (!child) continue;
                    const auto dest = ref.GetPrimPath().IsEmpty() ? child->GetDefaultPrimAsPath() : ref.GetPrimPath();
                    if (!dest.IsAbsolutePath()) continue;
                    const auto target = src.ReplacePrefix(at, dest);
                    if (child == root) {
                        if (auto p = source->GetPrimAtPath(target); p && p.GetTypeName() == prim.GetTypeName()) return {child, target};
                    } else if (std::ranges::any_of(layers(child), [&](const auto &l) { return l->HasSpec(target); })) return {child, target};
                }
            }
        }
        return site;
    };
    Site site{root, placement};
    std::set<Site> seen{site};
    while (true) {
        auto dest = next(site);
        if (!seen.insert(dest).second) break;
        site = std::move(dest);
    }
    const auto &[layer, target] = site;
    if (layer != root) return layer->GetIdentifier() + ":" + target.GetString();
    return target == placement ? std::string{} : target.GetString();
}
} // namespace usd
