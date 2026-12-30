#pragma once

// Use borrowed handles only on the stage thread and fetched arrays on any thread.

#include "animation/Curve.h"
#include "scene/CollectionData.h"
#include "usd/ClipSet.h"
#include "usd/Storage.h"

#include <filesystem>
#include <map>
#include <ranges>
#include <set>
#include <variant>
#include <vector>

namespace usd {
using Storage = UsdStorage;
using Specifier = UsdSpecifier;
// Empty denotes default time.
using Time = std::optional<double>;

// Element types in OpenUSD's layout.
using Half = _Float16;
template<typename T> struct Quat {
    std::array<T, 3> Imaginary;
    T Real;
    bool operator==(const Quat &) const = default;
};
// A square matrix of doubles in row-major order.
template<size_t N> struct Matrix {
    std::array<double, N * N> Rows;
    bool operator==(const Matrix &) const = default;
};
struct Token {
    std::string Text;
    bool operator==(const Token &) const = default;
};
struct AssetPath {
    std::string Authored, Resolved;
    bool operator==(const AssetPath &) const = default;
};
struct PathExpression {
    std::string Text;
    bool operator==(const PathExpression &) const = default;
};
using Int2 = std::array<int32_t, 2>;
using Int3 = std::array<int32_t, 3>;
using Int4 = std::array<int32_t, 4>;
using Half2 = std::array<Half, 2>;
using Half3 = std::array<Half, 3>;
using Half4 = std::array<Half, 4>;
using Float2 = std::array<float, 2>;
using Float3 = std::array<float, 3>;
using Float4 = std::array<float, 4>;
using Double2 = std::array<double, 2>;
using Double3 = std::array<double, 3>;
using Double4 = std::array<double, 4>;
using Quath = Quat<Half>;
using Quatf = Quat<float>;
using Quatd = Quat<double>;
using Matrix2d = Matrix<2>;
using Matrix3d = Matrix<3>;
using Matrix4d = Matrix<4>;

template<typename T> constexpr Storage StorageOf = UsdStorageUnsupported;
#define USD_ELEMENT(tag, name, crate, type, ...)                           \
    template<> inline constexpr Storage StorageOf<type> = UsdStorage##tag; \
    static_assert(UsdStorageSize(UsdStorage##tag) == sizeof(type));
USD_STORAGE_TYPES(USD_ELEMENT, USD_SKIP_STORAGE)
#undef USD_ELEMENT
template<> inline constexpr Storage StorageOf<std::string> = UsdStorageString;
template<> inline constexpr Storage StorageOf<Token> = UsdStorageToken;
template<> inline constexpr Storage StorageOf<AssetPath> = UsdStorageAsset;
template<> inline constexpr Storage StorageOf<PathExpression> = UsdStoragePathExpression;

inline constexpr std::array<std::string_view, UsdStorageUnsupported + 1> StorageNames{
#define USD_NAME(tag, name, ...) name,
    USD_STORAGE_TYPES(USD_NAME, USD_NAME)
#undef USD_NAME
};

// Time codes use double on the wire.
constexpr size_t ElementSize(Storage type) { return type == UsdStorageTimeCode ? sizeof(double) : size_t(UsdStorageSize(type)); }
decltype(auto) WithComponent(Storage type, auto &&f) {
    switch (type) {
#define USD_COMPONENT(tag, name, crate, element, scalar, count, ...) \
    case UsdStorage##tag: return f.template operator()<scalar>();
        USD_STORAGE_TYPES(USD_COMPONENT, USD_SKIP_STORAGE)
#undef USD_COMPONENT
        default: return f.template operator()<double>();
    }
}

template<typename T>
concept Flat = UsdStorageSize(StorageOf<T>) == sizeof(T) && sizeof(T) > 0;
template<typename T>
concept Text = StorageOf<T> == UsdStorageString || StorageOf<T> == UsdStorageToken || StorageOf<T> == UsdStorageAsset || StorageOf<T> == UsdStoragePathExpression;
template<typename T>
concept Element = Flat<T> || Text<T>;

struct ValueType {
    Storage Type{UsdStorageUnsupported};
    bool IsArray{false};
};

struct Value {
    Storage Type{UsdStorageUnsupported};
    bool IsArray{false};
    // Flat elements and time codes in their storage layout.
    std::vector<std::byte> Bytes{};
    // Strings, tokens, path expressions and authored asset paths.
    std::vector<std::string> Texts{};
    // Use empty strings for unresolved asset paths.
    std::vector<std::string> Resolved{};
    // Dictionary leaves by colon-separated key paths.
    std::map<std::string, Value> Entries{};
    bool operator==(const Value &) const = default;
};

struct StageData;
struct StageDeleter {
    void operator()(StageData *);
};
struct Stage {
    std::unique_ptr<StageData, StageDeleter> Handle;
    std::vector<std::string> ExpandedInstances{};
};

struct StageTime {
    double Start, End, TimeCodesPerSecond, FramesPerSecond;
    bool HasRange{}; // Includes an explicitly authored single frame.

    double Seconds(double time) const { return (time - Start) / TimeCodesPerSecond; }
};
StageTime TimeOf(const Stage &);

template<UsdObjectKind K> struct [[gsl::Pointer(Stage)]] Object {
    static constexpr UsdObjectKind Kind{K};
    const Stage *Owner;
    int32_t Index;
};
using Prim = Object<UsdObjectKindPrim>;
using Attribute = Object<UsdObjectKindAttribute>;
using Relationship = Object<UsdObjectKindRelationship>;

// The VtArray owner keeps mapped or composed elements alive across stage reads.
template<Flat T> struct Array {
    std::shared_ptr<const void> Holder;
    std::span<const T> Elements;
};

// Empty clears the selection.
struct VariantChoice {
    std::string Prim, Set, Variant;
    std::string Instance{}; // Compose descendant selections through this instance in the session layer.
    bool operator==(const VariantChoice &) const = default;
};
ClipSets ClipSetsOf(Prim);
using ClipFields = std::vector<std::pair<std::string, std::string>>; // Relative attribute paths and type names
ClipFields ClipFieldsOf(Prim);
std::string ClipProperty(Attribute);
Value ClipMetadata(const ClipSets &);
bool SetClips(const Stage &, const std::string &path, const ClipSets &);
std::optional<Stage> ClipStage(const ClipSets &, const std::string &prim, double rate);
// Session-layer selections override all stage layers.
std::optional<Stage> Open(const std::filesystem::path &, bool load_payloads = true, std::span<const VariantChoice> selections = {});
// Open an in-memory stage from .usda text.
std::optional<Stage> OpenText(const std::string &);
// Open an in-memory root over the original layers with one over per supplied prim to limit each selection to one recomposition.
std::optional<Stage> OpenOver(const Stage &, std::span<const Prim>);

// Include metadata fallbacks on the pseudo-root.
std::string UpAxis(const Stage &);
double MetersPerUnit(const Stage &);
double KilogramsPerUnit(const Stage &);
double TimeCodesPerSecond(const Stage &);
std::array<double, 2> TimeCodeRange(const Stage &);
std::optional<Prim> DefaultPrim(const Stage &stage [[clang::lifetimebound]]);

inline Prim Root(const Stage &stage [[clang::lifetimebound]]) { return {&stage, 0}; }
std::optional<Prim> PrimAt(const Stage &stage [[clang::lifetimebound]], std::string_view path);

std::pair<int32_t, int32_t> AppendPrims(Prim, bool recursive);
inline auto PrimRange(Prim prim, bool recursive) {
    const auto [first, count] = AppendPrims(prim, recursive);
    return std::views::iota(first, first + count) | std::views::transform([owner = prim.Owner](int32_t index) { return Prim{owner, index}; });
}
// Include inactive, abstract and undefined children.
inline auto Children(Prim prim) { return PrimRange(prim, false); }
inline auto Descendants(Prim prim) { return PrimRange(prim, true); }

std::string Path(Prim);
bool HasPrefix(std::string_view path, std::string_view prefix);
std::string PrimIdentifier(Prim);
std::string TypeName(Prim);
Specifier SpecifierOf(Prim);
bool IsActive(Prim);
bool IsDefined(Prim);
std::optional<Prim> Prototype(Prim);
std::string GeometrySource(const Stage &, std::string_view path);
bool IsSchema(Prim, std::string_view schema);
bool HasApiSchema(Prim, std::string_view schema);
// Return composed apiSchemas excluding built-in type schemas.
std::vector<std::string> ApiSchemas(Prim);
std::vector<std::string> PropertyNames(Prim);
std::optional<Attribute> AttributeOf(Prim, std::string_view name);
std::optional<Relationship> RelationshipOf(Prim, std::string_view name);
std::vector<std::string> VariantSets(Prim);
std::vector<std::string> Variants(Prim, std::string_view set);
std::optional<std::string> VariantSelection(Prim, std::string_view set);
// Apply xformOpOrder for any prim type.
std::optional<Matrix4d> LocalTransform(Prim, Time = {});
// Check whether quaternion components match OpenUSD composition despite limited real-part precision at small angles.
bool ComposesAsComponents(const Quatd &);
// Only the operations after the last reset contribute. Inverse references share the forward property.
std::span<const Token> EffectiveOrder(std::span<const Token>);
inline std::string_view OpProperty(const Token &op) {
    constexpr std::string_view inverse{"!invert!"};
    return std::string_view{op.Text}.substr(op.Text.starts_with(inverse) ? inverse.size() : 0);
}
bool ResetsTransformStack(Prim);

namespace detail {
std::map<std::string, Value> AuthoredMetadata(const Stage *, UsdObjectKind, int32_t, std::span<const std::string_view> excluded);
std::optional<Value> Metadata(const Stage *, UsdObjectKind, int32_t, std::string_view key);
} // namespace detail

auto AuthoredMetadata(const auto &object, std::span<const std::string_view> excluded) {
    return detail::AuthoredMetadata(object.Owner, object.Kind, object.Index, excluded);
}
std::optional<Value> Metadata(const auto &object, std::string_view key) { return detail::Metadata(object.Owner, object.Kind, object.Index, key); }
std::optional<std::string> MetadataToken(const auto &object, std::string_view key) {
    const auto value = Metadata(object, key);
    if (!value || value->Texts.empty()) return {};
    return value->Texts.front();
}
// Fall back to the prim name.
std::string DisplayName(Prim);

std::string TypeName(Attribute);
ValueType TypeOf(Attribute);
bool IsUniform(Attribute);
bool IsCustom(Attribute);
bool IsCustom(Relationship);
bool IsAuthored(Attribute);
bool IsAuthored(Relationship);
bool HasDefault(Attribute);
ChannelDefault DefaultOf(Attribute);
double ScalarFallback(Attribute);
bool HasSpline(Attribute);
bool HasTimeSamplesOrSpline(Attribute);
Curve ReadCurve(Attribute, double start, double rate, double scale = 1);
Curve OutputCurve(const Curve &, double start, double rate, double scale, const std::string &type);
uint8_t CurveVersion(const Curve &);
std::string CurveText(const Curve &, size_t indent);
std::vector<uint8_t> CurveBinary(const Curve &, std::map<double, Value> &data);
bool Brackets(Attribute, double time, double &lower, double &upper);
std::set<std::string> CacheLayers(const Stage &);
void BeginSample(const Stage &, bool held);
bool Reload(Stage &);
// Include clip times in ascending order.
std::vector<double> TimeSamples(Attribute);
std::vector<std::string> Connections(Attribute);
// Resolve the default asset path relative to its authoring layer.
std::optional<std::string> AnchoredAssetPath(Attribute, Time = {});
std::vector<std::string> Targets(Relationship);
bool HasTargets(Relationship);
std::vector<std::string> ForwardedTargets(Relationship);
// The prim that a volume's field relationship leads to. A field has one, directly or through other relationships.
std::optional<std::string> FieldTarget(Relationship);
bool ValidPropertyName(std::string_view);

namespace detail {
bool ReadScalar(Attribute, Storage, Time, void *);
std::shared_ptr<const void> ReadArray(Attribute, Storage, Time, size_t &count);
std::optional<Value> ReadText(Attribute, Storage, bool is_array, Time);
template<Text T> T TextElement(Value &value, size_t i) {
    if constexpr (std::is_same_v<T, AssetPath>) return {std::move(value.Texts[i]), std::move(value.Resolved[i])};
    else return {std::move(value.Texts[i])};
}
} // namespace detail

// Return no value for missing or mistyped attributes.
template<Element T> std::optional<T> Get(Attribute attribute, Time time = {}) {
    if constexpr (Flat<T>) {
        T value;
        if (!detail::ReadScalar(attribute, StorageOf<T>, time, &value)) return {};
        return value;
    } else {
        auto value = detail::ReadText(attribute, StorageOf<T>, false, time);
        if (!value) return {};
        return detail::TextElement<T>(*value, 0);
    }
}

template<Flat T> std::optional<Array<T>> GetArray(Attribute attribute, Time time = {}) {
    size_t count;
    auto holder = detail::ReadArray(attribute, StorageOf<T>, time, count);
    if (!holder.use_count()) return {};
    const std::span elements{static_cast<const T *>(holder.get()), count};
    return Array<T>{std::move(holder), elements};
}

template<Text T> std::optional<std::vector<T>> GetArray(Attribute attribute, Time time = {}) {
    auto value = detail::ReadText(attribute, StorageOf<T>, true, time);
    if (!value) return {};
    const auto count = value->Texts.size();
    std::vector<T> elements;
    elements.reserve(count);
    for (size_t i = 0; i < count; ++i) elements.push_back(detail::TextElement<T>(*value, i));
    return elements;
}

template<Element T> std::optional<T> Get(Prim prim, std::string_view name, Time time = {}) {
    const auto attribute = AttributeOf(prim, name);
    return attribute ? Get<T>(*attribute, time) : std::nullopt;
}
template<Element T> auto GetArray(Prim prim, std::string_view name, Time time = {}) {
    const auto attribute = AttributeOf(prim, name);
    return attribute ? GetArray<T>(*attribute, time) : std::nullopt;
}

std::optional<Value> GetValue(Attribute, Time = {});
bool ValuesEqual(Attribute, Attribute, Time = {});

// Replace selections on an OpenOver stage or clear them with an empty set.
bool SetVariantSelection(Prim, std::string_view set, std::string_view variant, std::span<const Token> blocked = {});
// Return the single internal reference authored on a variant.
std::optional<std::string> VariantReference(const Stage &, std::string_view owner, std::string_view set, std::string_view variant);
// An empty variant target denotes an explicit empty relationship.
std::optional<std::string> AuthoredVariantTarget(const Stage &, std::string_view owner, std::string_view set, std::string_view variant, std::string_view target, std::string_view relationship);

enum class MaterialPurpose : uint8_t {
    All,
    Full,
    Preview,
    Physics,
};
constexpr std::array<std::string_view, 4> MaterialRelationships{"material:binding", "material:binding:full", "material:binding:preview", "material:binding:physics"};
// Resolve the effective binding, including fallback to all-purpose.
std::optional<Prim> BoundMaterial(Prim, MaterialPurpose);
std::optional<Prim> BoundMaterial(const Stage &, std::string_view path, MaterialPurpose);

constexpr std::array ShadingPurposes{MaterialPurpose::All, MaterialPurpose::Full, MaterialPurpose::Preview};
using ShadingOpinions = std::array<std::optional<std::string>, ShadingPurposes.size()>;
// Include authored empty relationships per shading purpose.
ShadingOpinions MaterialOpinions(Prim);
ShadingOpinions MaterialOpinions(const Stage &, std::string_view path);

// Use fully qualified names such as inputs:file.
struct Property {
    Prim Owner;
    std::string Name;
};
struct ShaderOutput : Property {};
using InputSource = std::variant<std::monostate, Property, ShaderOutput>;
// The name of one of MeshEditor's own nodes on the node graph that implements it for other readers.
inline constexpr std::string_view OwnNodeName{"mesheditor:node"};
// Follow graph outputs and interface inputs to the first connected source. Stop at a graph with an own node's name.
// Unresolved inputs and mesheditor: attributes use their own authored values or samples.
InputSource SourceOf(Prim, std::string_view property);
// Accept MaterialX aliases as well as USD color space names.
std::string ColorSpaceOf(Attribute);

struct CollectionQuery;
using Membership = std::shared_ptr<const CollectionQuery>;
struct SiteBinding {
    std::string Name, Collection, Material;
    MaterialPurpose Purpose;
    bool Strong;
};
std::vector<SiteBinding> SiteBindingsOf(Prim);
inline constexpr std::string_view CollectionModes[]{"automatic", "relationship", "expression"};
inline constexpr std::string_view ExpansionRules[]{"expandPrims", "explicitOnly", "expandPrimsAndProperties"};
inline constexpr std::string_view CollectionProperties[]{"includes", "excludes", "includeRoot", "expansionRule", "mode", "membershipExpression"};
inline std::string_view CollectionName(std::string_view path) {
    constexpr std::string_view prefix = ".collection:";
    const auto dot = path.find('.');
    return dot != path.npos && path.substr(dot).starts_with(prefix) ? path.substr(dot + prefix.size()) : std::string_view{};
}
struct CollectionFields : CollectionData<std::string> {
    std::string DisplayName;
    bool operator==(const CollectionFields &) const = default;
};
std::map<std::string, CollectionFields> CollectionsOf(Prim);
bool ValidCollectionName(std::string_view);
std::string ParsePattern(std::string_view text, const std::string &owner, CollectionFields &);
std::vector<size_t> RemovePatternReferences(std::string &expression, std::span<const size_t> slots);
std::string PrintPattern(const std::string &text, std::span<const std::string> references, const std::string &owner);
struct PatternSite {
    std::string Path, Type;
    std::vector<std::string> Apis;
    std::string Kind;
    std::map<std::string, std::string> Variants;
};
std::vector<std::string> SchemaProperties(const PatternSite &);
struct PatternIndex;
std::shared_ptr<const PatternIndex> IndexPatternSites(std::vector<PatternSite>, bool predicates);
std::string ValidatePattern(const std::string &text);
std::string MatchPattern(const std::string &text, const std::shared_ptr<const PatternIndex> &index, std::span<const std::span<const uint8_t>> references, std::vector<uint8_t> &matches);
Membership MembershipOf(Prim, std::string_view name);
bool Includes(const Membership &, const std::string &path);
} // namespace usd
