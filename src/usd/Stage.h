#pragma once

// A view of any USD stage with no schema knowledge.
// Handles borrow their stage and are used on the stage's thread.
// A fetched `Array` is readable on any thread.

#include "usd/StageApi.h"

#include <array>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace usd {
using Storage = UsdStorage;
using Specifier = UsdSpecifier;
// A time code, with no value for the default time.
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
#define USD_ELEMENT(type, storage) \
    template<> inline constexpr Storage StorageOf<type> = UsdStorage##storage;
USD_ELEMENT(bool, Bool)
USD_ELEMENT(uint8_t, UChar)
USD_ELEMENT(int32_t, Int)
USD_ELEMENT(uint32_t, UInt)
USD_ELEMENT(int64_t, Int64)
USD_ELEMENT(uint64_t, UInt64)
USD_ELEMENT(Half, Half)
USD_ELEMENT(float, Float)
USD_ELEMENT(double, Double)
USD_ELEMENT(Int2, Int2)
USD_ELEMENT(Int3, Int3)
USD_ELEMENT(Int4, Int4)
USD_ELEMENT(Half2, Half2)
USD_ELEMENT(Half3, Half3)
USD_ELEMENT(Half4, Half4)
USD_ELEMENT(Float2, Float2)
USD_ELEMENT(Float3, Float3)
USD_ELEMENT(Float4, Float4)
USD_ELEMENT(Double2, Double2)
USD_ELEMENT(Double3, Double3)
USD_ELEMENT(Double4, Double4)
USD_ELEMENT(Quath, Quath)
USD_ELEMENT(Quatf, Quatf)
USD_ELEMENT(Quatd, Quatd)
USD_ELEMENT(Matrix2d, Matrix2d)
USD_ELEMENT(Matrix3d, Matrix3d)
USD_ELEMENT(Matrix4d, Matrix4d)
USD_ELEMENT(std::string, String)
USD_ELEMENT(Token, Token)
USD_ELEMENT(AssetPath, Asset)
USD_ELEMENT(PathExpression, PathExpression)
#undef USD_ELEMENT

// The usda type name of each storage type, indexed by the storage type.
inline constexpr std::array<std::string_view, UsdStorageUnsupported + 1> StorageNames{
    "bool", "uchar", "int", "uint", "int64", "uint64", "half", "float", "double", "timecode",
    "int2", "int3", "int4", "half2", "half3", "half4", "float2", "float3", "float4", "double2", "double3", "double4",
    "quath", "quatf", "quatd", "matrix2d", "matrix3d", "matrix4d",
    "string", "token", "token", "asset", "pathExpression", "dictionary", ""
};

// Element types read as bytes in their storage layout.
template<typename T>
concept Flat = UsdStorageSize(StorageOf<T>) == sizeof(T) && sizeof(T) > 0;
// Element types read one element at a time.
template<typename T>
concept Text = StorageOf<T> == UsdStorageString || StorageOf<T> == UsdStorageToken || StorageOf<T> == UsdStorageAsset || StorageOf<T> == UsdStoragePathExpression;
template<typename T>
concept Element = Flat<T> || Text<T>;

static_assert(Flat<bool> && Flat<uint8_t> && Flat<int32_t> && Flat<uint32_t> && Flat<int64_t> && Flat<uint64_t> && Flat<Half> && Flat<float> && Flat<double>);
static_assert(Flat<Int2> && Flat<Int3> && Flat<Int4> && Flat<Half2> && Flat<Half3> && Flat<Half4>);
static_assert(Flat<Float2> && Flat<Float3> && Flat<Float4> && Flat<Double2> && Flat<Double3> && Flat<Double4>);
static_assert(Flat<Quath> && Flat<Quatf> && Flat<Quatd> && Flat<Matrix2d> && Flat<Matrix3d> && Flat<Matrix4d>);
static_assert(Text<std::string> && Text<Token> && Text<AssetPath> && Text<PathExpression>);

// The storage type of a value type name such as `point3f[]`.
struct ValueType {
    Storage Type{UsdStorageUnsupported};
    bool IsArray{false};
};
ValueType TypeOfName(std::string_view);

// A value of any storage type.
struct Value {
    Storage Type{UsdStorageUnsupported};
    bool IsArray{false};
    // Flat elements and time codes in their storage layout.
    std::vector<std::byte> Bytes{};
    // Strings, tokens, path expressions and authored asset paths.
    std::vector<std::string> Texts{};
    // Resolved asset paths, empty where unresolved.
    std::vector<std::string> Resolved{};
    // The leaves of a dictionary, keyed by `:` separated paths.
    std::map<std::string, Value> Entries{};
    bool operator==(const Value &) const = default;
};

// Calls the function given on a held pointer.
template<auto Free> struct Releaser {
    void operator()(void *handle) const { Free(handle); }
};

struct Stage {
    std::unique_ptr<void, Releaser<usd_release>> Handle;
    explicit Stage(void *handle) : Handle{handle} {}
};

template<UsdObjectKind K> struct [[gsl::Pointer(Stage)]] Object {
    static constexpr UsdObjectKind Kind{K};
    const Stage *Owner;
    int32_t Index;
};
using Prim = Object<UsdObjectKindPrim>;
using Attribute = Object<UsdObjectKindAttribute>;
using Relationship = Object<UsdObjectKindRelationship>;

// An array value fetched from a stage, with its elements valid while it is held.
template<Flat T> struct Array {
    std::unique_ptr<void, Releaser<usd_array_release>> Holder;
    std::span<const T> Elements;
    explicit Array(UsdArrayView view) : Holder{view.Holder}, Elements{static_cast<const T *>(view.Data), size_t(view.Count)} {}
};

// A variant set's selection at a prim, with an empty variant selecting none.
struct VariantChoice {
    std::string Prim, Set, Variant;
    bool operator==(const VariantChoice &) const = default;
};
// Opens the stage with the selections in its session layer, which are stronger than every opinion of its layers.
std::optional<Stage> Open(const std::filesystem::path &, bool load_payloads = true, std::span<const VariantChoice> selections = {});
// A stage over the stage's root layer, whose variant selections go into a new in-memory root layer and leave the stage's layers unchanged.
// The root layer holds an over at each prim given, so a selection at one recomposes the stage once.
std::optional<Stage> OpenOver(const Stage &, std::span<const Prim>);

// Stage metadata with its fallbacks, written as metadata of the pseudo-root.
std::string UpAxis(const Stage &);
double MetersPerUnit(const Stage &);
double KilogramsPerUnit(const Stage &);
double TimeCodesPerSecond(const Stage &);
std::array<double, 2> TimeCodeRange(const Stage &);
std::optional<Prim> DefaultPrim(const Stage &stage [[clang::lifetimebound]]);

// The pseudo-root, whose metadata is the stage's.
inline Prim Root(const Stage &stage [[clang::lifetimebound]]) { return {&stage, 0}; }
std::optional<Prim> PrimAt(const Stage &stage [[clang::lifetimebound]], std::string_view path);

// The prims a C function appends to the prim table for the prim.
inline auto PrimRange(Prim prim, auto append) {
    int32_t first{0};
    const auto count = append(prim.Owner->Handle.get(), prim.Index, &first);
    return std::views::iota(first, first + count) | std::views::transform([owner = prim.Owner](int32_t index) { return Prim{owner, index}; });
}
// Every child, including inactive, abstract and undefined prims.
inline auto Children(Prim prim) { return PrimRange(prim, usd_children); }
// Every prim below, in depth-first order.
inline auto Descendants(Prim prim) { return PrimRange(prim, usd_descendants); }

std::string Path(Prim);
// Whether the path is the prefix or a prim or property path below it.
bool HasPrefix(std::string_view path, std::string_view prefix);
std::string PrimIdentifier(Prim);
std::string TypeName(Prim);
Specifier SpecifierOf(Prim);
bool IsActive(Prim);
// The prototype of an instance.
std::optional<Prim> Prototype(Prim);
std::string GeometrySource(const Stage &, std::string_view path);
bool IsSchema(Prim, std::string_view schema);
bool HasApiSchema(Prim, std::string_view schema);
// The API schemas of the prim's composed `apiSchemas` metadata, without those its type includes.
std::vector<std::string> ApiSchemas(Prim);
std::vector<std::string> PropertyNames(Prim);
std::optional<Attribute> AttributeOf(Prim, std::string_view name);
std::optional<Relationship> RelationshipOf(Prim, std::string_view name);
std::vector<std::string> VariantSets(Prim);
std::vector<std::string> Variants(Prim, std::string_view set);
std::optional<std::string> VariantSelection(Prim, std::string_view set);
// The transform of a prim's transform operations, for a prim of any type with an `xformOpOrder` property.
std::optional<Matrix4d> LocalTransform(Prim, Time = {});
// Whether OpenUSD composes the orientation as the turn its components give.
// OpenUSD takes the angle from the real part, which a unit orientation holds finely enough unless the turn is small.
bool ComposesAsComponents(const Quatd &);
bool ResetsTransformStack(Prim);

namespace detail {
std::vector<std::string> MetadataKeys(const Stage *, UsdObjectKind, int32_t);
std::optional<Value> Metadata(const Stage *, UsdObjectKind, int32_t, std::string_view key);
} // namespace detail

// Authored metadata keys in order.
std::vector<std::string> MetadataKeys(const auto &object) { return detail::MetadataKeys(object.Owner, object.Kind, object.Index); }
// An authored metadata value, absent when it has no storage type.
std::optional<Value> Metadata(const auto &object, std::string_view key) { return detail::Metadata(object.Owner, object.Kind, object.Index, key); }
// The first text of an authored metadata value.
std::optional<std::string> MetadataToken(const auto &object, std::string_view key) {
    const auto value = Metadata(object, key);
    if (!value || value->Texts.empty()) return {};
    return value->Texts.front();
}
// The prim's `displayName` metadata, or else its name.
std::string DisplayName(Prim);

std::string TypeName(Attribute);
inline ValueType TypeOf(Attribute attribute) { return TypeOfName(TypeName(attribute)); }
bool IsUniform(Attribute);
bool IsCustom(const auto &property) { return usd_property_custom(property.Owner->Handle.get(), property.Kind, property.Index); }
// Whether any layer holds an opinion for the property.
bool IsAuthored(const auto &property) { return usd_property_authored(property.Owner->Handle.get(), property.Kind, property.Index); }
// Sample times in ascending order, including the times of value clips.
std::vector<double> TimeSamples(Attribute);
std::vector<std::string> Connections(Attribute);
// The attribute's default asset path anchored to the layer that authors it, or none.
std::optional<std::string> AnchoredAssetPath(Attribute);
std::vector<std::string> Targets(Relationship);

namespace detail {
std::optional<Value> GetText(Attribute, Storage, bool is_array, Time);
template<Text T> T TextElement(const Value &value, size_t i) {
    if constexpr (std::is_same_v<T, std::string>) return value.Texts[i];
    else if constexpr (std::is_same_v<T, AssetPath>) return {value.Texts[i], value.Resolved[i]};
    else return {value.Texts[i]};
}
} // namespace detail

// The value at a time, absent when the attribute has no value or a value of another type.
template<Element T> std::optional<T> Get(Attribute attribute, Time time = {}) {
    if constexpr (Flat<T>) {
        T value;
        if (!usd_get_scalar(attribute.Owner->Handle.get(), attribute.Index, StorageOf<T>, time.value_or(0), !time, &value)) return {};
        return value;
    } else {
        const auto value = detail::GetText(attribute, StorageOf<T>, false, time);
        if (!value) return {};
        return detail::TextElement<T>(*value, 0);
    }
}

template<Flat T> std::optional<Array<T>> GetArray(Attribute attribute, Time time = {}) {
    UsdArrayView view;
    if (!usd_get_array(attribute.Owner->Handle.get(), attribute.Index, StorageOf<T>, time.value_or(0), !time, &view)) return {};
    return Array<T>{view};
}

template<Text T> std::optional<std::vector<T>> GetArray(Attribute attribute, Time time = {}) {
    const auto value = detail::GetText(attribute, StorageOf<T>, true, time);
    if (!value) return {};
    const auto count = value->Texts.size();
    std::vector<T> elements;
    elements.reserve(count);
    for (size_t i = 0; i < count; ++i) elements.push_back(detail::TextElement<T>(*value, i));
    return elements;
}

// The value of the prim's attribute of the name at a time, absent when the prim has no such attribute or it has no value of the type.
template<Element T> std::optional<T> Get(Prim prim, std::string_view name, Time time = {}) {
    const auto attribute = AttributeOf(prim, name);
    return attribute ? Get<T>(*attribute, time) : std::nullopt;
}
// The array of the prim's attribute of the name at a time, absent when the prim has no such attribute or it has no array of the type.
template<Element T> auto GetArray(Prim prim, std::string_view name, Time time = {}) {
    const auto attribute = AttributeOf(prim, name);
    return attribute ? GetArray<T>(*attribute, time) : std::nullopt;
}

// The value at a time in any storage type.
std::optional<Value> GetValue(Attribute, Time = {});
bool ValuesEqual(Attribute, Attribute, Time = {});

// Replaces the variant selections a stage from `OpenOver` authors at the prim with the one given, or with none for an empty set.
bool SetVariantSelection(Prim, std::string_view set, std::string_view variant, std::span<const Token> blocked = {});
// A direct authored target at a variant spec. An empty target denotes an explicit empty relationship.
std::optional<std::string> AuthoredVariantTarget(const Stage &, std::string_view owner, std::string_view set, std::string_view variant, std::string_view target, std::string_view relationship);
} // namespace usd
