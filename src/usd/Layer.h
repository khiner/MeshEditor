#pragma once

#include <cstdio>

// Store layer specs independently of schema interpretation and composition.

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

struct ArrayValue {
    Storage Type;
    size_t Count;
    std::shared_ptr<std::byte[]> Bytes;
    bool Spooled{};
    bool operator==(const ArrayValue &) const;
};
// An attribute value without a storage type denotes a block.
using Datum = std::variant<Value, ArrayValue>;

// An empty asset denotes an internal reference.
struct ArcTarget {
    std::string Asset, PrimPath;
};

struct Spec {
    SpecType Type;
    std::string Name; // The path element, or the bare name of a variant set or variant
    // Creation order
    std::vector<uint32_t> Prims{}, Properties{}, VariantSets{}, Variants{};
    Specifier Specifier{UsdSpecifierOver};
    // A prim's authored type, or an attribute's value type name.
    std::string TypeName{};
    bool Custom{false}, Uniform{false};
    std::optional<std::vector<std::string>> ApiSchemas{};
    std::vector<ArcTarget> References{};
    std::vector<int64_t> InactiveIds{};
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
    std::unordered_map<uint64_t, std::vector<uint32_t>> Named{};

    Layer();
    Layer(const Layer &) = delete;
    Layer &operator=(const Layer &) = delete;
};

struct SparseArrays;
// A sampling handle collects flat arrays for the current frame, including on child prims.
template<UsdObjectKind> struct SpecHandle {
    Layer *Owner;
    uint32_t Index;
    SparseArrays *Sampling{};
};
using PrimSpec = SpecHandle<UsdObjectKindPrim>;
using AttributeSpec = SpecHandle<UsdObjectKindAttribute>;
using RelationshipSpec = SpecHandle<UsdObjectKindRelationship>;

// Layer metadata belongs to the pseudo-root.
inline PrimSpec Root(Layer &layer [[clang::lifetimebound]]) { return {&layer, 0}; }
// The prim spec at the path, outside any variant.
std::optional<PrimSpec> PrimAt(Layer &layer [[clang::lifetimebound]], std::string_view path);
std::string TypeName(PrimSpec);
std::vector<std::string> ApiSchemas(PrimSpec);
std::optional<AttributeSpec> AttributeOf(PrimSpec, std::string_view name);
std::optional<RelationshipSpec> RelationshipOf(PrimSpec, std::string_view name);
std::vector<std::string> Targets(RelationshipSpec);

// Create def specs for all ancestors outside variants.
PrimSpec DefinePrim(Layer &layer [[clang::lifetimebound]], std::string_view path, std::string_view type);
void SetSpecifier(PrimSpec, Specifier);
void SetApiSchemas(PrimSpec, std::span<const std::string>);
// Create missing attributes using the supplied type and variability with an over for missing prim specs.
AttributeSpec MakeAttribute(PrimSpec, std::string_view name, std::string_view type_name, bool custom, bool uniform);
RelationshipSpec MakeRelationship(PrimSpec, std::string_view name, bool custom);
void SetConnections(AttributeSpec, std::span<const std::string> paths);
void SetTargets(RelationshipSpec, std::span<const std::string> paths);
void EraseRelationship(PrimSpec, std::string_view name);
// Transfer an authored property or child into a variant without copying array storage.
void MoveSpec(PrimSpec from, PrimSpec to, uint32_t index);
// Use an empty asset for this layer and an empty prim_path for the asset's default prim.
void AddReference(PrimSpec, std::string_view asset, std::string_view prim_path);
// Create the variant set and spec as needed.
PrimSpec AddVariant(PrimSpec, std::string_view set, std::string_view variant);
// Create missing children as overs.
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

template<Element T> Value ScalarValue(const T &value) { return detail::ValueOf(std::span<const T>{&value, 1}, false); }

// Merge dictionary leaves into existing metadata.
template<UsdObjectKind K> void SetMetadata(SpecHandle<K> spec, std::string_view key, const Value &value) { detail::MergeMetadata(spec.Owner->Specs[spec.Index].Metadata, key, value); }

void SetValue(AttributeSpec, const Value &, Time = {});
template<Element T> void Set(AttributeSpec attribute, const T &value, Time time = {}) { SetValue(attribute, ScalarValue(value), time); }
// Call fill once on a span of layer storage.
template<Flat T> void FillArray(AttributeSpec attribute, size_t count, auto &&fill, Time time = {}) {
    ArrayValue array{StorageOf<T>, count, std::make_shared_for_overwrite<std::byte[]>(count * sizeof(T))};
    fill(std::span<T>{reinterpret_cast<T *>(array.Bytes.get()), count});
    detail::Put(attribute, std::move(array), time);
}
template<Element T> void SetArray(AttributeSpec attribute, std::span<const T> values, Time time = {}) {
    if constexpr (Flat<T>) FillArray<T>(attribute, values.size(), [&](std::span<T> out) { if (!values.empty()) std::memcpy(out.data(), values.data(), values.size_bytes()); }, time);
    else SetValue(attribute, detail::ValueOf(values, true), time);
}
void Block(AttributeSpec, Time = {});

// Accumulate arrays in increasing time order. A constant stream costs one default.
// Retain the end of each run before the next change to preserve interpolation.
struct SparseArrays {
    Time Previous;
    std::map<Spec *, ArrayValue> Pending;
    std::shared_ptr<std::FILE> Spool;
    bool Failed{};
    void Store(ArrayValue &, const Datum *prior);
    PrimSpec At(PrimSpec prim) { return {prim.Owner, prim.Index, this}; }
    void FinishFrame(double time);
};

// Choose the format by extension and package USDZ as a USDC layer with files by basename.
bool Export(const Layer &, const std::filesystem::path &, std::span<const std::filesystem::path> files = {});
} // namespace usd
