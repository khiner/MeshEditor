#include "usd/Layer.h"
#include "usd/LayerFormats.h"

#include <functional>
#include <sys/mman.h>
#include <unistd.h>

namespace usd {
namespace {
uint64_t KeyOf(uint32_t owner, std::string_view name) { return uint64_t(owner) << 32u ^ std::hash<std::string_view>{}(name); }

std::optional<uint32_t> Find(const Layer &layer, uint32_t owner, std::string_view name, SpecType type) {
    const auto found = layer.Named.find(KeyOf(owner, name));
    if (found == layer.Named.end()) return {};
    for (const auto index : found->second) {
        if (const auto &spec = layer.Specs[index]; spec.Name == name && spec.Type == type) return index;
    }
    return {};
}

uint32_t Add(Layer &layer, uint32_t owner, std::string_view name, SpecType type) {
    const auto index = uint32_t(layer.Specs.size());
    layer.Specs.push_back({.Type = type, .Name = std::string{name}});
    layer.Named[KeyOf(owner, name)].push_back(index);
    auto &parent = layer.Specs[owner];
    switch (type) {
        case SpecType::Prim: parent.Prims.push_back(index); break;
        case SpecType::Attribute:
        case SpecType::Relationship: parent.Properties.push_back(index); break;
        case SpecType::VariantSet: parent.VariantSets.push_back(index); break;
        case SpecType::Variant: parent.Variants.push_back(index); break;
        case SpecType::PseudoRoot: break;
    }
    return index;
}

uint32_t PrimChild(Layer &layer, uint32_t owner, std::string_view name, Specifier specifier) {
    if (const auto found = Find(layer, owner, name, SpecType::Prim)) return *found;
    const auto index = Add(layer, owner, name, SpecType::Prim);
    layer.Specs[index].Specifier = specifier;
    return index;
}

uint32_t PropertyChild(Layer &layer, uint32_t owner, std::string_view name, SpecType type, std::string_view type_name, bool custom, bool uniform) {
    if (const auto found = Find(layer, owner, name, type)) return *found;
    const auto index = Add(layer, owner, name, type);
    auto &spec = layer.Specs[index];
    spec.TypeName = type_name;
    spec.Custom = custom;
    spec.Uniform = uniform;
    return index;
}
} // namespace

void detail::MergeMetadata(std::map<std::string, Value> &metadata, std::string_view key, const Value &value) {
    if (value.Type != UsdStorageDictionary) {
        metadata.insert_or_assign(std::string{key}, value);
        return;
    }
    // Leave empty dictionaries unauthored.
    for (const auto &[path, entry] : value.Entries) {
        if (entry.Type == UsdStorageUnsupported) continue;
        auto &dictionary = metadata[std::string{key}];
        if (dictionary.Type != UsdStorageDictionary) dictionary = Value{.Type = UsdStorageDictionary};
        dictionary.Entries.insert_or_assign(path, entry);
    }
}

Layer::Layer() { Specs.push_back({.Type = SpecType::PseudoRoot, .Name = {}}); }

std::optional<PrimSpec> PrimAt(Layer &layer, std::string_view path) {
    uint32_t at = 0;
    for (size_t begin = 1; begin < path.size();) {
        const auto end = std::min(path.find('/', begin), path.size());
        const auto found = Find(layer, at, path.substr(begin, end - begin), SpecType::Prim);
        if (!found) return {};
        at = *found;
        begin = end + 1;
    }
    return PrimSpec{&layer, at};
}
std::string TypeName(PrimSpec prim) { return prim.Owner->Specs[prim.Index].TypeName; }
std::vector<std::string> ApiSchemas(PrimSpec prim) { return prim.Owner->Specs[prim.Index].ApiSchemas.value_or(std::vector<std::string>{}); }
std::optional<AttributeSpec> AttributeOf(PrimSpec prim, std::string_view name) {
    const auto found = Find(*prim.Owner, prim.Index, name, SpecType::Attribute);
    return found ? std::optional{AttributeSpec{prim.Owner, *found}} : std::nullopt;
}
std::optional<RelationshipSpec> RelationshipOf(PrimSpec prim, std::string_view name) {
    const auto found = Find(*prim.Owner, prim.Index, name, SpecType::Relationship);
    return found ? std::optional{RelationshipSpec{prim.Owner, *found}} : std::nullopt;
}
std::vector<std::string> Targets(RelationshipSpec relationship) { return relationship.Owner->Specs[relationship.Index].Paths.value_or(std::vector<std::string>{}); }

PrimSpec DefinePrim(Layer &layer, std::string_view path, std::string_view type) {
    uint32_t at = 0;
    for (size_t begin = 1; begin < path.size();) {
        const auto end = std::min(path.find('/', begin), path.size());
        at = PrimChild(layer, at, path.substr(begin, end - begin), UsdSpecifierDef);
        if (layer.Specs[at].Specifier == UsdSpecifierOver) layer.Specs[at].Specifier = UsdSpecifierDef;
        begin = end + 1;
    }
    if (!type.empty()) layer.Specs[at].TypeName = type;
    return {&layer, at};
}
void SetSpecifier(PrimSpec prim, Specifier specifier) { prim.Owner->Specs[prim.Index].Specifier = specifier; }
void SetApiSchemas(PrimSpec prim, std::span<const std::string> schemas) { prim.Owner->Specs[prim.Index].ApiSchemas.emplace(schemas.begin(), schemas.end()); }

AttributeSpec MakeAttribute(PrimSpec prim, std::string_view name, std::string_view type_name, bool custom, bool uniform) {
    return {prim.Owner, PropertyChild(*prim.Owner, prim.Index, name, SpecType::Attribute, type_name, custom, uniform), prim.Sampling};
}
RelationshipSpec MakeRelationship(PrimSpec prim, std::string_view name, bool custom) {
    return {prim.Owner, PropertyChild(*prim.Owner, prim.Index, name, SpecType::Relationship, {}, custom, false)};
}
void SetConnections(AttributeSpec attribute, std::span<const std::string> paths) { attribute.Owner->Specs[attribute.Index].Paths.emplace(paths.begin(), paths.end()); }
void SetTargets(RelationshipSpec relationship, std::span<const std::string> paths) { relationship.Owner->Specs[relationship.Index].Paths.emplace(paths.begin(), paths.end()); }

void EraseRelationship(PrimSpec prim, std::string_view name) {
    auto &layer = *prim.Owner;
    const auto relationship = Find(layer, prim.Index, name, SpecType::Relationship);
    if (!relationship) return;
    std::erase(layer.Specs[prim.Index].Properties, *relationship);
    std::erase(layer.Named.at(KeyOf(prim.Index, name)), *relationship);
}

void MoveSpec(PrimSpec from, PrimSpec to, uint32_t index) {
    auto &layer = *from.Owner;
    const auto &spec = layer.Specs[index];
    const auto members = spec.Type == SpecType::Prim ? &Spec::Prims : &Spec::Properties;
    std::erase(layer.Specs[from.Index].*members, index);
    std::erase(layer.Named.at(KeyOf(from.Index, spec.Name)), index);
    (layer.Specs[to.Index].*members).push_back(index);
    layer.Named[KeyOf(to.Index, spec.Name)].push_back(index);
}

void AddReference(PrimSpec prim, std::string_view asset, std::string_view prim_path) { prim.Owner->Specs[prim.Index].References.push_back({std::string{asset}, std::string{prim_path}}); }
PrimSpec AddVariant(PrimSpec prim, std::string_view set, std::string_view variant) {
    auto &layer = *prim.Owner;
    const auto found = Find(layer, prim.Index, set, SpecType::VariantSet);
    const auto owner = found ? *found : Add(layer, prim.Index, set, SpecType::VariantSet);
    if (const auto variant_index = Find(layer, owner, variant, SpecType::Variant)) return {&layer, *variant_index};
    return {&layer, Add(layer, owner, variant, SpecType::Variant)};
}
PrimSpec OverChild(PrimSpec parent, std::string_view name) { return {parent.Owner, PrimChild(*parent.Owner, parent.Index, name, UsdSpecifierOver), parent.Sampling}; }
void SetVariantSelection(PrimSpec prim, std::string_view set, std::string_view variant) { prim.Owner->Specs[prim.Index].VariantSelections.insert_or_assign(std::string{set}, std::string{variant}); }

bool ArrayValue::operator==(const ArrayValue &other) const {
    return Type == other.Type && Count == other.Count && (!Count || Bytes == other.Bytes || !std::memcmp(Bytes.get(), other.Bytes.get(), Count * UsdStorageSize(Type)));
}

// Crate segments and ASCII output borrow these bytes until the layer is written.
// Leave large samples file-backed so clean pages can be evicted between passes.
void SparseArrays::Store(ArrayValue &array, const Datum *prior) {
    if (const auto *last = prior ? std::get_if<ArrayValue>(prior) : nullptr; last && *last == array) {
        array = *last;
        return;
    }
    const size_t size = array.Count * UsdStorageSize(array.Type);
    if (size < 16384 || Failed) return;
    if (!Spool) {
        if (auto *file = std::tmpfile()) Spool.reset(file, std::fclose);
        else {
            Failed = true;
            return;
        }
    }
    const auto page = getpagesize();
    auto *file = Spool.get();
    const auto offset = ftello(file);
    if (offset < 0 || std::fwrite(array.Bytes.get(), 1, size, file) != size || std::fflush(file)) {
        Failed = true;
        return;
    }
    const auto prefix = offset % page;
    void *ptr = mmap(nullptr, size + prefix, PROT_READ, MAP_PRIVATE, fileno(file), offset - prefix);
    if (ptr == MAP_FAILED) {
        Failed = true;
        return;
    }
    array.Spooled = true;
    array.Bytes.reset(static_cast<std::byte *>(ptr) + prefix, [ptr, length = size + prefix](auto *) { munmap(ptr, length); });
}

static const Datum &LastSample(const Spec &spec) { return spec.Samples.empty() ? *spec.Default : spec.Samples.rbegin()->second; }

void SparseArrays::FinishFrame(double time) {
    for (auto &[spec, pending] : Pending) {
        // A missing array on the next frame must not extend the last nonempty sample.
        auto value = std::exchange(pending, ArrayValue{pending.Type, 0, {}});
        if (!Previous) {
            spec->Default = std::move(value);
            continue;
        }
        const auto &last = LastSample(*spec);
        // Store shares equal buffers. An absent attribute has no buffer.
        const auto &prior = std::get<ArrayValue>(last);
        if (prior.Bytes == value.Bytes || (!prior.Count && !value.Count)) continue;
        spec->Samples.try_emplace(*Previous, last);
        spec->Samples.emplace(time, std::move(value));
        spec->Default.reset();
    }
    Previous = time;
}

void detail::Put(AttributeSpec attribute, Datum datum, Time time) {
    auto &spec = attribute.Owner->Specs[attribute.Index];
    if (auto *batch = attribute.Sampling; batch && !time && std::holds_alternative<ArrayValue>(datum)) {
        auto &value = std::get<ArrayValue>(datum);
        const auto [it, first] = batch->Pending.insert_or_assign(&spec, std::move(value));
        if (first) {
            spec.Samples.clear();
            spec.Default = ArrayValue{it->second.Type, 0, {}};
        }
        batch->Store(it->second, &LastSample(spec));
        return;
    }
    // Normalize negative zero in sample time keys.
    if (time) spec.Samples.insert_or_assign(*time + 0.0, std::move(datum));
    else spec.Default.emplace(std::move(datum));
}
void SetValue(AttributeSpec attribute, const Value &value, Time time) { detail::Put(attribute, value, time); }
void Block(AttributeSpec attribute, Time time) { detail::Put(attribute, Value{}, time); }

bool Export(const Layer &layer, const std::filesystem::path &path, std::span<const std::filesystem::path> files) {
    const auto extension = path.extension();
    if (extension == ".usdc" || extension == ".usd") return WriteUsdc(layer, path);
    if (extension == ".usda") return WriteUsda(layer, path);
    if (extension == ".usdz") return WriteUsdz(layer, path, files);
    return false;
}
} // namespace usd
