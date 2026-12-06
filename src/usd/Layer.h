#pragma once

// A USD layer as a table of specs, which MeshEditor authors and writes as a .usda, .usdc or .usdz file.
// It knows no schema and composes nothing.

#include "usd/Stage.h"

#include <cstring>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace usd {
enum class SpecType : uint8_t {
    PseudoRoot,
    Prim,
    Attribute,
    Relationship,
    VariantSet,
    Variant,
};

// Flat array elements in their storage layout, written once by their filler.
struct ArrayValue {
    Storage Type;
    size_t Count;
    std::unique_ptr<std::byte[]> Bytes;
};
// An attribute's value at the default time or at a sample time.
// A value of no storage type is a block.
using Datum = std::variant<Value, ArrayValue>;

// A reference to an asset's prim, or to a prim of the layer where the asset is empty.
struct ArcTarget {
    std::string Asset, PrimPath;
};

struct Spec {
    SpecType Type;
    std::string Name; // The path element, or the bare name of a variant set or variant
    // The children in the order they were made.
    std::vector<uint32_t> Prims{}, Properties{}, VariantSets{}, Variants{};
    Specifier Specifier{UsdSpecifierOver};
    // A prim's authored type, or an attribute's value type name.
    std::string TypeName{};
    bool Custom{false}, Uniform{false};
    std::optional<std::vector<std::string>> ApiSchemas{};
    std::vector<ArcTarget> References{};
    std::map<std::string, std::string> VariantSelections{};
    std::optional<Datum> Default{};
    std::map<double, Datum> Samples{};
    // Connections or targets, as an explicit list.
    std::optional<std::vector<std::string>> Paths{};
    std::map<std::string, Value> Metadata{};
};

struct Layer {
    // Specs at stable addresses, with the pseudo-root first.
    std::deque<Spec> Specs{};
    // The specs of each owner and name hash.
    std::unordered_map<uint64_t, std::vector<uint32_t>> Named{};

    Layer();
    Layer(const Layer &) = delete;
    Layer &operator=(const Layer &) = delete;
};

// Handles are spec indices.
template<UsdObjectKind> struct SpecHandle {
    Layer *Owner;
    uint32_t Index;
};
using PrimSpec = SpecHandle<UsdObjectKindPrim>;
using AttributeSpec = SpecHandle<UsdObjectKindAttribute>;
using RelationshipSpec = SpecHandle<UsdObjectKindRelationship>;

// The pseudo-root, whose metadata is the layer's.
inline PrimSpec Root(Layer &layer [[clang::lifetimebound]]) { return {&layer, 0}; }
// The prim spec at the path, outside any variant.
std::optional<PrimSpec> PrimAt(Layer &layer [[clang::lifetimebound]], std::string_view path);
// The prim's authored type.
std::string TypeName(PrimSpec);
// The prim's prepended API schemas.
std::vector<std::string> ApiSchemas(PrimSpec);
std::optional<AttributeSpec> AttributeOf(PrimSpec, std::string_view name);
std::optional<RelationshipSpec> RelationshipOf(PrimSpec, std::string_view name);
std::vector<std::string> Targets(RelationshipSpec);

// Defines the prim and its ancestors outside any variant, each a `def`, with the type where one is given.
PrimSpec DefinePrim(Layer &layer [[clang::lifetimebound]], std::string_view path, std::string_view type);
void SetSpecifier(PrimSpec, Specifier);
// Sets the prim's prepended API schemas.
void SetApiSchemas(PrimSpec, std::span<const std::string>);
// The attribute, made on the prim with the value type and variability when missing.
// A prim without a spec gets an `over`.
AttributeSpec MakeAttribute(PrimSpec, std::string_view name, std::string_view type_name, bool custom, bool uniform);
RelationshipSpec MakeRelationship(PrimSpec, std::string_view name, bool custom);
void SetConnections(AttributeSpec, std::span<const std::string> paths);
void SetTargets(RelationshipSpec, std::span<const std::string> paths);
void EraseRelationship(PrimSpec, std::string_view name);
// Prepends a reference to the asset's prim, or to a prim of this layer when `asset` is empty.
// An empty `prim_path` targets the asset's default prim.
void AddReference(PrimSpec, std::string_view asset, std::string_view prim_path);
// The variant's spec, made with its variant set when missing.
PrimSpec AddVariant(PrimSpec, std::string_view set, std::string_view variant);
// The child prim spec, made as an `over` when missing.
PrimSpec OverChild(PrimSpec, std::string_view name);
void SetVariantSelection(PrimSpec, std::string_view set, std::string_view variant);

namespace detail {
template<Element T> Value ValueOf(std::span<const T> values, bool is_array) {
    Value value{.Type = StorageOf<T>, .IsArray = is_array};
    if constexpr (Flat<T>) {
        value.Bytes.resize(values.size_bytes());
        if (!values.empty()) std::memcpy(value.Bytes.data(), values.data(), values.size_bytes());
    } else {
        for (const auto &v : values) {
            if constexpr (std::is_same_v<T, std::string>) value.Texts.push_back(v);
            else if constexpr (std::is_same_v<T, AssetPath>) value.Texts.push_back(v.Authored);
            else value.Texts.push_back(v.Text);
        }
    }
    return value;
}
void Put(AttributeSpec, Datum, Time);
void MergeMetadata(std::map<std::string, Value> &, std::string_view key, const Value &);
} // namespace detail

// A value of one element.
template<Element T> Value ScalarValue(const T &value) { return detail::ValueOf(std::span<const T>{&value, 1}, false); }

// Authors a metadata value, merging a dictionary's leaves into the existing dictionary.
template<UsdObjectKind K> void SetMetadata(SpecHandle<K> spec, std::string_view key, const Value &value) { detail::MergeMetadata(spec.Owner->Specs[spec.Index].Metadata, key, value); }

// Sets the value at the default time or at a sample time.
void SetValue(AttributeSpec, const Value &, Time = {});
template<Element T> void Set(AttributeSpec attribute, const T &value, Time time = {}) { SetValue(attribute, ScalarValue(value), time); }
// Sets an array of `count` elements, which `fill` writes once as a span over the layer's own storage.
template<Flat T> void FillArray(AttributeSpec attribute, size_t count, auto &&fill, Time time = {}) {
    ArrayValue array{StorageOf<T>, count, std::make_unique_for_overwrite<std::byte[]>(count * sizeof(T))};
    fill(std::span<T>{reinterpret_cast<T *>(array.Bytes.get()), count});
    detail::Put(attribute, std::move(array), time);
}
template<Element T> void SetArray(AttributeSpec attribute, std::span<const T> values, Time time = {}) {
    if constexpr (Flat<T>) FillArray<T>(attribute, values.size(), [&](std::span<T> out) { if (!values.empty()) std::memcpy(out.data(), values.data(), values.size_bytes()); }, time);
    else SetValue(attribute, detail::ValueOf(values, true), time);
}
// Blocks the default value, so that the attribute reads as having none.
void Block(AttributeSpec);

// Writes the layer in the format of the path's extension.
// A .usdz package holds the layer as a .usdc with the files, each at its file name.
bool Export(const Layer &, const std::filesystem::path &, std::span<const std::filesystem::path> files = {});
} // namespace usd
