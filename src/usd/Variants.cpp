#include "usd/Variants.h"
#include "project/store/Hash.h"
#include "usd/Scene.h"

#include <algorithm>
#include <array>

namespace usd {
namespace {
// A hash of the bytes of a prim subtree's composed contents, chained over each run of bytes.
struct Hasher {
    uint64_t Hash{};

    void Bytes(const void *data, size_t size) {
        const auto run = store::HashBytes({static_cast<const std::byte *>(data), size});
        Hash = store::Mix64(Hash ^ run.A) ^ run.B;
    }
    void Text(std::string_view text) {
        Bytes(text.data(), text.size());
        Bytes("", 1);
    }
    void Add(const Value &value) {
        Bytes(&value.Type, sizeof value.Type);
        Bytes(&value.IsArray, sizeof value.IsArray);
        Bytes(value.Bytes.data(), value.Bytes.size());
        for (const auto &text : value.Texts) Text(text);
        for (const auto &[key, entry] : value.Entries) {
            Text(key);
            Add(entry);
        }
    }
};

// The hash of what the stage composes at each prim at and below the path, in walk order, apart from material bindings and the material networks they bind.
// An instance hashes the contents of its prototype at their paths relative to the instance.
// Without values it hashes the subtree's structure: its prims and the names, types and authored state of their properties.
// The walk stops at the first prim whose hash differs from the reference's, when there is a reference.
std::vector<uint64_t> ContentHashes(const Stage &stage, const std::string &path, bool values, std::span<const uint64_t> reference) {
    std::vector<uint64_t> hashes;
    const auto root = PrimAt(stage, path);
    if (!root) return hashes;
    const auto add = [&](this const auto &self, Prim prim, std::string_view prefix, const std::string &placement, std::string &network) -> bool {
        const auto normalize = [&](const std::string &path) {
            return !prefix.empty() && path.starts_with(prefix) ? placement + path.substr(prefix.size()) : path;
        };
        const auto prim_path = normalize(Path(prim));
        if (!network.empty() && prim_path.starts_with(network)) return true;
        const auto type = TypeName(prim);
        if (type == "Material" || type == "Shader" || type == "NodeGraph") {
            network = prim_path + "/";
            return true;
        }
        Hasher hasher;
        hasher.Text(prim_path);
        hasher.Text(type);
        const bool active = IsActive(prim);
        const auto specifier = SpecifierOf(prim);
        hasher.Bytes(&active, sizeof active);
        hasher.Bytes(&specifier, sizeof specifier);
        for (const auto &api : ApiSchemas(prim)) {
            if (api != "MaterialBindingAPI") hasher.Text(api);
        }
        for (const auto &name : PropertyNames(prim)) {
            if (name.starts_with("material:binding")) continue;
            hasher.Text(name);
            if (const auto attribute = AttributeOf(prim, name)) {
                const bool authored = IsAuthored(*attribute);
                hasher.Bytes(&authored, sizeof authored);
                if (!authored) continue;
                hasher.Text(TypeName(*attribute));
                if (!values) continue;
                if (const auto value = GetValue(*attribute)) hasher.Add(*value);
                for (const auto time : TimeSamples(*attribute)) {
                    hasher.Bytes(&time, sizeof time);
                    if (const auto value = GetValue(*attribute, time)) hasher.Add(*value);
                }
                for (const auto &source : Connections(*attribute)) hasher.Text(normalize(source));
            } else if (const auto relationship = values ? RelationshipOf(prim, name) : std::nullopt) {
                for (const auto &target : Targets(*relationship)) hasher.Text(normalize(target));
            }
        }
        hashes.push_back(hasher.Hash);
        if (!reference.empty() && (hashes.size() > reference.size() || reference[hashes.size() - 1u] != hasher.Hash)) return false;
        if (const auto prototype = Prototype(prim)) {
            const auto prototype_path = Path(*prototype);
            std::string child_network;
            for (const auto child : Descendants(*prototype)) {
                if (!self(child, prototype_path, prim_path, child_network)) return false;
            }
        }
        return true;
    };
    std::string network;
    if (!add(*root, {}, {}, network)) return hashes;
    for (const auto prim : Descendants(*root)) {
        if (!add(prim, {}, {}, network)) break;
    }
    return hashes;
}

struct BindingSite {
    uint32_t Node, Slot;
    std::string Path;
    ShadingOpinions Base;
    std::array<bool, ShadingPurposes.size()> Varied{};
};

// The material binding sites of the nodes at and below the prim's node, and of its instance's prototype, at their paths below the prim's read path.
std::vector<BindingSite> BindingSites(const Scene &scene, uint32_t owner, const std::string &path, const std::string &read_path) {
    std::vector<BindingSite> sites;
    const auto &node = scene.Nodes[owner];
    const auto *instance = std::get_if<Instance>(&node.Content);
    const auto prototype = instance ? scene.Prototypes[instance->Prototype].Path : std::string{};
    const auto descendants_prefix = path + "/";
    const auto prototype_prefix = prototype + "/";
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        const auto &candidate = scene.Nodes[n];
        const bool descendants = candidate.Prototype == node.Prototype && (candidate.Path == path || candidate.Path.starts_with(descendants_prefix));
        const bool in_instance = instance && candidate.Prototype == instance->Prototype && candidate.Path.starts_with(prototype_prefix);
        if (!descendants && !in_instance) continue;
        const auto add_slot = [&](uint32_t slot, std::string slot_path) {
            if (in_instance) slot_path.replace(0, prototype.size(), read_path);
            else if (slot_path.starts_with(path)) slot_path.replace(0, path.size(), read_path);
            sites.emplace_back(n, slot, std::move(slot_path));
        };
        if (const auto *mesh = std::get_if<uint32_t>(&candidate.Content)) {
            const auto &gprim = candidate.GprimPath.empty() ? candidate.Path : candidate.GprimPath;
            add_slot(0u, gprim);
            const auto &subsets = scene.Meshes[*mesh].SubsetNames;
            for (uint32_t i = 0; i < subsets.size(); ++i) add_slot(i + 1u, gprim + "/" + subsets[i]);
        } else if (std::holds_alternative<Shape>(candidate.Content)) {
            add_slot(0u, candidate.Path);
        }
    }
    return sites;
}

// Records the variant's opinions at the site that differ from the site's base.
// An opinion equal to the base still records where the variant authors it, since it masks another set's opinion when both are selected.
void RecordBindings(const Stage &stage, std::string_view owner, std::string_view set, std::string_view variant, BindingSite &site, ShadingOpinions opinions, std::vector<SceneBinding> &out) {
    for (size_t purpose = 0; purpose < opinions.size(); ++purpose) {
        if (opinions[purpose] == site.Base[purpose] &&
            (!opinions[purpose] || AuthoredVariantTarget(stage, owner, set, variant, site.Path, MaterialRelationships[purpose]) != opinions[purpose])) continue;
        site.Varied[purpose] = true;
        out.push_back({site.Node, site.Slot, ShadingPurposes[purpose], std::move(opinions[purpose])});
    }
}
// Gives the set the base binding of each site and purpose one of its variants binds.
void TakeBase(std::span<BindingSite> sites, SceneVariantSet &set) {
    for (auto &site : sites) {
        for (size_t p = 0; p < site.Base.size(); ++p) {
            if (std::exchange(site.Varied[p], false)) set.Base.push_back({site.Node, site.Slot, ShadingPurposes[p], site.Base[p]});
        }
    }
}

// Reads the prim's listed sets by selecting their variants on the over stage, which holds no selection of the prim before and after.
// The listed sets of a prim hold only bindings, so their base reads once with all of them blocked when there are several.
void ReadListedSets(const Stage &over, const VariantPrim &prim, std::span<const Token> listed, Scene &scene) {
    const auto &read_path = prim.ReadPath;
    auto sites = BindingSites(scene, prim.Node, Path(prim.P), read_path);
    const auto select = [&](std::string_view set, std::string_view variant, std::span<const Token> blocked = {}) {
        const auto target = PrimAt(over, read_path);
        return target && SetVariantSelection(*target, set, variant, blocked);
    };
    const auto read_base = [&] {
        for (auto &site : sites) site.Base = MaterialOpinions(over, site.Path);
    };
    const auto blocked = listed.size() > 1u ? listed : std::span<const Token>{};
    if (!blocked.empty() && select("", "", blocked)) read_base();
    const auto sets = VariantSets(prim.P);
    for (uint32_t k = 0; k < sets.size(); ++k) {
        const auto &set = sets[k];
        if (!std::ranges::contains(listed, set, &Token::Text)) continue;
        if (blocked.empty() && select(set, "")) read_base();
        SceneVariantSet out{.Owner = prim.Node, .Order = k, .Name = set, .Selection = VariantSelection(prim.P, set).value_or("")};
        for (const auto &variant : Variants(prim.P, set)) {
            auto &bindings = out.Variants[variant];
            if (!select(set, variant, blocked)) continue;
            for (auto &site : sites) RecordBindings(over, read_path, set, variant, site, MaterialOpinions(over, site.Path), bindings);
        }
        TakeBase(sites, out);
        scene.Variants.push_back(std::move(out));
    }
    select("", "");
}
} // namespace

void ReadVariants(const Stage &stage, std::span<const VariantPrim> prims, Scene &scene) {
    std::vector<std::pair<const VariantPrim *, std::vector<Token>>> listed;
    for (const auto &prim : prims) {
        auto material = GetArray<Token>(prim.P, "mesheditor:materialVariantSets").value_or(std::vector<Token>{});
        auto &prims_kept = scene.Nodes[prim.Node].Kept.Prims;
        const auto [entry, inserted] = prims_kept.try_emplace(Path(prim.P), KeptPrim{.Type = TypeName(prim.P)});
        for (const auto &set : VariantSets(prim.P)) {
            if (!std::ranges::contains(material, set, &Token::Text)) entry->second.VariantSets.emplace(set, KeptVariantSet{.Selection = VariantSelection(prim.P, set).value_or(""), .Variants = Variants(prim.P, set)});
        }
        if (inserted && !HoldsData(entry->second)) prims_kept.erase(entry);
        if (!material.empty()) listed.emplace_back(&prim, std::move(material));
    }
    if (listed.empty()) return;
    const auto over = OpenOver(stage, listed | std::views::transform([&](const auto &entry) { return PrimAt(stage, entry.first->ReadPath).value_or(entry.first->P); }) | std::ranges::to<std::vector>());
    if (!over) return;
    for (const auto &[prim, sets] : listed) ReadListedSets(*over, *prim, sets, scene);
}

std::optional<SceneVariantSet> ReadMaterialVariantSet(const Scene &scene, uint32_t node, const std::string &path, uint32_t order, const std::string &set, std::span<const std::string> variants, const std::string &selected, const Stage &stage, const std::function<std::optional<Stage>(const std::string &variant)> &open) {
    auto sites = BindingSites(scene, node, path, path);
    const auto read = [&](const Stage &composed) {
        return sites | std::views::transform([&](const BindingSite &site) { return MaterialOpinions(composed, site.Path); }) | std::ranges::to<std::vector>();
    };
    std::array<std::optional<std::vector<uint64_t>>, 2> reference;
    std::map<std::string, std::vector<ShadingOpinions>> opinions;
    opinions.emplace(selected, read(stage));
    for (const auto &variant : variants) {
        if (variant == selected) continue;
        const auto other = open(variant);
        if (!other) return {};
        for (const bool values : {false, true}) {
            if (!reference[values]) reference[values] = ContentHashes(stage, path, values, {});
            if (ContentHashes(*other, path, values, *reference[values]) != *reference[values]) return {};
        }
        opinions.emplace(variant, read(*other));
    }
    // The base is the stage without a selection of the set, which is the stage itself when it selects none.
    std::optional<Stage> cleared;
    if (!selected.empty() && !(cleared = open(""))) return {};
    for (auto &site : sites) site.Base = MaterialOpinions(cleared ? *cleared : stage, site.Path);
    SceneVariantSet out{.Owner = node, .Order = order, .Name = set, .Selection = selected};
    for (const auto &variant : variants) {
        auto &bindings = out.Variants[variant];
        auto &read_opinions = opinions.at(variant);
        for (size_t i = 0; i < sites.size(); ++i) RecordBindings(stage, path, set, variant, sites[i], std::move(read_opinions[i]), bindings);
    }
    TakeBase(sites, out);
    return out;
}
} // namespace usd
