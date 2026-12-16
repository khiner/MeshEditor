#include "usd/Stage.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <os/log.h>

namespace usd {
namespace {
// Initialize logging before opening the first stage to prevent a USDKit signpost crash.
void CreateLog() { static const auto log [[maybe_unused]] = os_log_create("MeshEditor", "usd"); }

UsdText ToText(std::string_view text) { return {text.data(), int64_t(text.size())}; }

void AssignString(void *context, const char *data, int64_t count) { static_cast<std::string *>(context)->assign(data, size_t(count)); }
void AppendString(void *context, const char *data, int64_t count) { static_cast<std::vector<std::string> *>(context)->emplace_back(data, size_t(count)); }

std::string ReadString(auto fn, auto... args) {
    std::string text;
    fn(args..., &text, AssignString);
    return text;
}
std::optional<std::string> ReadOptionalString(auto fn, auto... args) {
    std::string text;
    if (!fn(args..., &text, AssignString)) return {};
    return text;
}
std::vector<std::string> ReadStrings(auto fn, auto... args) {
    std::vector<std::string> texts;
    fn(args..., &texts, AppendString);
    return texts;
}

struct ValueBuilder {
    Value Root{};
    Value *Current{&Root};
    bool Received{false};
};

void ReceiveValue(void *context, UsdValueEvent event, UsdStorage storage, bool is_array, const void *data, int64_t count) {
    auto &builder = *static_cast<ValueBuilder *>(context);
    builder.Received = true;
    if (event == UsdValueEventKey) {
        builder.Root.Type = UsdStorageDictionary;
        builder.Current = &builder.Root.Entries[std::string{static_cast<const char *>(data), size_t(count)}];
        return;
    }
    auto &value = *builder.Current;
    value.Type = storage;
    value.IsArray = is_array;
    if (event == UsdValueEventElements) {
        const auto *bytes = static_cast<const std::byte *>(data);
        if (bytes) value.Bytes.insert(value.Bytes.end(), bytes, bytes + size_t(count) * ElementSize(storage));
    } else {
        auto &texts = event == UsdValueEventString ? value.Texts : value.Resolved;
        texts.emplace_back(static_cast<const char *>(data), size_t(count));
    }
}

// A dictionary with no entries sends no events.
std::optional<Value> ReadValue(auto fn, auto... args) {
    ValueBuilder builder;
    if (!fn(args..., &builder, ReceiveValue)) return {};
    if (!builder.Received) builder.Root.Type = UsdStorageDictionary;
    return std::move(builder.Root);
}

template<typename T> std::optional<T> Found(const Stage *owner, int32_t index) { return index < 0 ? std::nullopt : std::optional<T>{T{owner, index}}; }
} // namespace

ValueType TypeOfName(std::string_view name) {
    static const auto Storages = [] {
        std::map<std::string, Storage, std::less<>> storages;
        for (int32_t storage = 0; storage <= UsdStoragePathExpression; ++storage) {
            if (storage != UsdStorageTokenList) storages.emplace(StorageNames[storage], Storage(storage));
        }
        for (const std::string role : {"point3", "vector3", "normal3", "color3", "texCoord3"}) {
            storages.emplace(role + "h", UsdStorageHalf3);
            storages.emplace(role + "f", UsdStorageFloat3);
            storages.emplace(role + "d", UsdStorageDouble3);
        }
        storages.insert({{"color4h", UsdStorageHalf4}, {"color4f", UsdStorageFloat4}, {"color4d", UsdStorageDouble4}});
        storages.insert({{"texCoord2h", UsdStorageHalf2}, {"texCoord2f", UsdStorageFloat2}, {"texCoord2d", UsdStorageDouble2}});
        storages.emplace("frame4d", UsdStorageMatrix4d);
        return storages;
    }();
    const bool is_array = name.ends_with("[]");
    if (is_array) name.remove_suffix(2);
    const auto it = Storages.find(name);
    return {it == Storages.end() ? UsdStorageUnsupported : it->second, is_array};
}

std::optional<Stage> Open(const std::filesystem::path &path, bool load_payloads, std::span<const VariantChoice> selections) {
    CreateLog();
    std::vector<UsdText> texts;
    texts.reserve(selections.size() * 4u);
    for (const auto &[prim, set, variant, instance] : selections)
        texts.insert(texts.end(), {ToText(prim), ToText(set), ToText(variant), ToText(instance)});
    auto *handle = usd_open(ToText(path.native()), load_payloads, texts.data(), int32_t(selections.size()));
    if (!handle) return {};
    Stage stage{handle};
    for (const auto &choice : selections)
        if (!choice.Instance.empty()) stage.ExpandedInstances.push_back(choice.Instance);
    return stage;
}
std::optional<Stage> OpenOver(const Stage &stage, std::span<const Prim> prims) {
    const auto indices = prims | std::views::transform(&Prim::Index) | std::ranges::to<std::vector>();
    auto *handle = usd_open_over(stage.Handle.get(), indices.data(), int32_t(indices.size()));
    return handle ? std::optional<Stage>{std::in_place, handle} : std::nullopt;
}

std::string UpAxis(const Stage &stage) { return ReadString(usd_up_axis, stage.Handle.get()); }
double MetersPerUnit(const Stage &stage) { return usd_meters_per_unit(stage.Handle.get()); }
double KilogramsPerUnit(const Stage &stage) {
    double kilograms{1};
    if (const auto value = Metadata(Root(stage), "kilogramsPerUnit"); value && value->Type == UsdStorageDouble && value->Bytes.size() == sizeof(double)) std::memcpy(&kilograms, value->Bytes.data(), sizeof(double));
    return kilograms;
}
double TimeCodesPerSecond(const Stage &stage) { return usd_time_codes_per_second(stage.Handle.get()); }
std::array<double, 2> TimeCodeRange(const Stage &stage) {
    std::array<double, 2> range;
    usd_time_code_range(stage.Handle.get(), range.data());
    return range;
}
std::optional<Prim> DefaultPrim(const Stage &stage) { return Found<Prim>(&stage, usd_default_prim(stage.Handle.get())); }

std::optional<Prim> PrimAt(const Stage &stage, std::string_view path) { return Found<Prim>(&stage, usd_prim_at(stage.Handle.get(), ToText(path))); }

std::string Path(Prim prim) { return ReadString(usd_prim_path, prim.Owner->Handle.get(), prim.Index); }
bool HasPrefix(std::string_view path, std::string_view prefix) {
    if (prefix == "/") return path.starts_with('/');
    return path.starts_with(prefix) && (path.size() == prefix.size() || path[prefix.size()] == '/' || path[prefix.size()] == '.');
}
std::string PrimIdentifier(Prim prim) {
    const auto path = Path(prim);
    return path.substr(path.rfind('/') + 1u);
}
std::string DisplayName(Prim prim) {
    if (auto name = MetadataToken(prim, "displayName")) return std::move(*name);
    return PrimIdentifier(prim);
}
std::string TypeName(Prim prim) { return ReadString(usd_prim_type, prim.Owner->Handle.get(), prim.Index); }
Specifier SpecifierOf(Prim prim) { return usd_prim_specifier(prim.Owner->Handle.get(), prim.Index); }
bool IsActive(Prim prim) { return usd_prim_active(prim.Owner->Handle.get(), prim.Index); }
std::optional<Prim> Prototype(Prim prim) { return Found<Prim>(prim.Owner, usd_prototype(prim.Owner->Handle.get(), prim.Index)); }
std::string GeometrySource(const Stage &stage, std::string_view path) { return ReadString(usd_geometry_source, stage.Handle.get(), ToText(path)); }
bool IsSchema(Prim prim, std::string_view schema) { return usd_is_schema(prim.Owner->Handle.get(), prim.Index, ToText(schema)); }
bool HasApiSchema(Prim prim, std::string_view schema) { return usd_has_api_schema(prim.Owner->Handle.get(), prim.Index, ToText(schema)); }
std::vector<std::string> ApiSchemas(Prim prim) { return ReadStrings(usd_api_schemas, prim.Owner->Handle.get(), prim.Index); }
std::vector<std::string> PropertyNames(Prim prim) { return ReadStrings(usd_property_names, prim.Owner->Handle.get(), prim.Index); }
std::optional<Attribute> AttributeOf(Prim prim, std::string_view name) { return Found<Attribute>(prim.Owner, usd_attribute(prim.Owner->Handle.get(), prim.Index, ToText(name))); }
std::optional<Relationship> RelationshipOf(Prim prim, std::string_view name) { return Found<Relationship>(prim.Owner, usd_relationship(prim.Owner->Handle.get(), prim.Index, ToText(name))); }
std::vector<std::string> VariantSets(Prim prim) { return ReadStrings(usd_variant_sets, prim.Owner->Handle.get(), prim.Index); }
std::vector<std::string> Variants(Prim prim, std::string_view set) { return ReadStrings(usd_variants, prim.Owner->Handle.get(), prim.Index, ToText(set)); }
std::optional<std::string> VariantSelection(Prim prim, std::string_view set) { return ReadOptionalString(usd_variant_selection, prim.Owner->Handle.get(), prim.Index, ToText(set)); }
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
std::optional<Matrix4d> LocalTransform(Prim prim, Time time) {
    Matrix4d matrix;
    if (!usd_local_transform(prim.Owner->Handle.get(), prim.Index, time.value_or(0), !time, matrix.Rows.data())) return {};
    return matrix;
}
bool ResetsTransformStack(Prim prim) { return usd_resets_transform_stack(prim.Owner->Handle.get(), prim.Index); }

std::vector<std::string> detail::MetadataKeys(const Stage *owner, UsdObjectKind kind, int32_t index) { return ReadStrings(usd_metadata_keys, owner->Handle.get(), kind, index); }
std::optional<Value> detail::Metadata(const Stage *owner, UsdObjectKind kind, int32_t index, std::string_view key) { return ReadValue(usd_metadata, owner->Handle.get(), kind, index, ToText(key)); }
std::string TypeName(Attribute attribute) { return ReadString(usd_attribute_type, attribute.Owner->Handle.get(), attribute.Index); }
bool IsUniform(Attribute attribute) { return usd_attribute_uniform(attribute.Owner->Handle.get(), attribute.Index); }
std::vector<double> TimeSamples(Attribute attribute) {
    std::vector<double> times;
    usd_time_samples(attribute.Owner->Handle.get(), attribute.Index, &times, [](void *context, const double *data, int64_t count) { static_cast<std::vector<double> *>(context)->assign(data, data + count); });
    return times;
}
std::vector<std::string> Connections(Attribute attribute) { return ReadStrings(usd_connections, attribute.Owner->Handle.get(), attribute.Index); }
std::optional<std::string> AnchoredAssetPath(Attribute attribute) { return ReadOptionalString(usd_anchored_asset, attribute.Owner->Handle.get(), attribute.Index); }
std::vector<std::string> Targets(Relationship relationship) { return ReadStrings(usd_targets, relationship.Owner->Handle.get(), relationship.Index); }

std::optional<Value> detail::GetText(Attribute attribute, Storage storage, bool is_array, Time time) {
    return ReadValue(usd_get_text, attribute.Owner->Handle.get(), attribute.Index, storage, is_array, time.value_or(0), !time);
}
std::optional<Value> GetValue(Attribute attribute, Time time) {
    const auto type = TypeOf(attribute);
    const auto size = size_t(UsdStorageSize(type.Type));
    if (size == 0) return type.Type == UsdStorageUnsupported ? std::nullopt : detail::GetText(attribute, type.Type, type.IsArray, time);
    Value value{.Type = type.Type, .IsArray = type.IsArray};
    if (type.IsArray) {
        UsdArrayView view;
        if (!usd_get_array(attribute.Owner->Handle.get(), attribute.Index, type.Type, time.value_or(0), !time, &view)) return {};
        const auto *bytes = static_cast<const std::byte *>(view.Data);
        if (bytes) value.Bytes.assign(bytes, bytes + size_t(view.Count) * size);
        usd_array_release(view.Holder);
    } else {
        value.Bytes.resize(size);
        if (!usd_get_scalar(attribute.Owner->Handle.get(), attribute.Index, type.Type, time.value_or(0), !time, value.Bytes.data())) return {};
    }
    return value;
}

bool ValuesEqual(Attribute a, Attribute b, Time time) {
    const auto type = TypeOf(a);
    const auto size = size_t(UsdStorageSize(type.Type));
    if (!type.IsArray || !size) return GetValue(a, time) == GetValue(b, time);
    const auto read = [&](Attribute attribute) {
        UsdArrayView view{};
        if (!usd_get_array(attribute.Owner->Handle.get(), attribute.Index, type.Type, time.value_or(0), !time, &view)) return UsdArrayView{};
        return view;
    };
    const auto x = read(a), y = read(b);
    const std::unique_ptr<void, Releaser<usd_array_release>> hold_x{x.Holder}, hold_y{y.Holder};
    if (bool(x.Holder) != bool(y.Holder) || x.Count != y.Count) return false;
    return x.Data == y.Data || (x.Data && y.Data && std::memcmp(x.Data, y.Data, size * size_t(x.Count)) == 0);
}

bool SetVariantSelection(Prim prim, std::string_view set, std::string_view variant, std::span<const Token> blocked) {
    const auto names = blocked | std::views::transform([](const Token &name) { return ToText(name.Text); }) | std::ranges::to<std::vector>();
    return usd_set_variant_selection(prim.Owner->Handle.get(), prim.Index, ToText(set), ToText(variant), names.data(), int32_t(names.size()));
}

std::optional<std::string> VariantReference(const Stage &stage, std::string_view owner, std::string_view set, std::string_view variant) {
    return ReadOptionalString(usd_variant_reference, stage.Handle.get(), ToText(owner), ToText(set), ToText(variant));
}

std::optional<std::string> AuthoredVariantTarget(const Stage &stage, std::string_view owner, std::string_view set, std::string_view variant, std::string_view target, std::string_view relationship) {
    return ReadOptionalString(usd_authored_variant_target, stage.Handle.get(), ToText(owner), ToText(set), ToText(variant), ToText(target), ToText(relationship));
}
} // namespace usd
