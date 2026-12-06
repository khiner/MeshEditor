#include "usd/Variants.h"
#include "Parallel.h"
#include "project/store/Hash.h"
#include "usd/Geom.h"
#include "usd/Scene.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <format>
#include <functional>
#include <set>
#include <tuple>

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

// The over stages that check the prims at most, past which their contention in OpenUSD and the largest prim's own check leave the time as it is.
// The fewest prims each stage checks, whose checks outweigh the stage's open.
constexpr size_t OverStages = 4, MinPrimsPerOverStage = 64;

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

// A variant set of a prim: its selection, empty for none, and its variants.
struct PrimSet {
    std::string Name, Selection;
    std::vector<std::string> Variants;
};
// A prim the check reads: its path, its scene node and its sets, read from the stage before the check.
struct CheckedPrim {
    std::string Path, ReadPath;
    uint32_t Node;
    std::vector<PrimSet> Sets;
};
struct BindingSite {
    uint32_t Node, Slot;
    std::string Path;
    ShadingOpinions Base;
    std::array<bool, ShadingPurposes.size()> Varied{};
};

// Checks each set of the prim by selecting its variants on the over stage, which holds no selection before and after.
SceneVariants CheckSets(const Stage &over, const CheckedPrim &prim, const Scene &scene) {
    const auto &path = prim.Path;
    const auto owner = PrimAt(over, prim.ReadPath);
    if (!owner) return {};
    bool authored = false;
    const auto select = [&](std::string_view set, std::string_view variant, std::span<const Token> blocked = {}) {
        authored = !set.empty() || !blocked.empty();
        const auto target = PrimAt(over, prim.ReadPath);
        return target && SetVariantSelection(*target, set, variant, blocked);
    };
    // Cache hashes for the stage's original selections.
    std::array<std::optional<std::vector<uint64_t>>, 2> composed;
    const auto composed_hashes = [&](bool values) -> const std::vector<uint64_t> & {
        if (!composed[values]) {
            if (authored) select("", "");
            composed[values] = ContentHashes(over, prim.ReadPath, values, {});
        }
        return *composed[values];
    };
    const auto authored_sets = GetArray<Token>(*owner, "mesheditor:materialVariantSets").value_or(std::vector<Token>{});
    SceneVariants result;
    const auto find_slots = [&] {
        std::vector<BindingSite> sites;
        const auto &node = scene.Nodes[prim.Node];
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
                if (in_instance) slot_path.replace(0, prototype.size(), prim.ReadPath);
                else if (slot_path.starts_with(path)) slot_path.replace(0, path.size(), prim.ReadPath);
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
    };
    std::vector<Token> material_sets;
    for (const auto &[set, selection, variants] : prim.Sets) {
        if (variants.empty()) continue;
        const bool has_selection = std::ranges::contains(variants, selection);
        const auto &first = has_selection ? selection : variants.front();
        const bool bindings_only = std::ranges::all_of(std::array{false, true}, [&](bool values) {
            if (!has_selection && !select(set, first)) return false;
            std::vector<uint64_t> first_hashes;
            const auto &reference = has_selection ? composed_hashes(values) : (first_hashes = ContentHashes(over, prim.ReadPath, values, {}));
            return std::ranges::all_of(variants, [&](const std::string &variant) {
                return variant == first || (select(set, variant) && ContentHashes(over, prim.ReadPath, values, reference) == reference);
            });
        });
        if (bindings_only) material_sets.push_back({set});
    }
    if (material_sets.empty()) {
        if (authored) select("", "");
        return result;
    }
    // Sets whose variants agree can still supply geometry missing when they are blocked.
    // Keep the existing single-set probes if blocking the group changes the composed contents.
    std::span<const Token> blocked;
    if (material_sets.size() > 1u) {
        const auto &structure = composed_hashes(false), &values = composed_hashes(true);
        if (select("", "", material_sets) &&
            ContentHashes(over, prim.ReadPath, false, structure) == structure &&
            ContentHashes(over, prim.ReadPath, true, values) == values) blocked = material_sets;
    }
    auto sites = find_slots();
    const auto read_base = [&] {
        for (auto &site : sites) site.Base = MaterialOpinions(over, site.Path);
    };
    if (!blocked.empty()) read_base();
    for (size_t k = 0; k < prim.Sets.size(); ++k) {
        const auto &[set, selection, variants] = prim.Sets[k];
        if (!std::ranges::contains(material_sets, set, &Token::Text)) continue;
        if (blocked.empty()) {
            if (std::ranges::contains(variants, selection)) select(set, "");
            else if (authored) select("", "");
            read_base();
        }
        SceneVariantSet out{.Owner = prim.Node, .Order = uint32_t(k), .Name = set, .Selection = selection};
        for (const auto &variant : variants) {
            select(set, variant, blocked);
            auto &bindings = out.Variants.try_emplace(variant).first->second;
            for (auto &site : sites) {
                auto opinions = MaterialOpinions(over, site.Path);
                for (size_t purpose = 0; purpose < opinions.size(); ++purpose) {
                    // A direct opinion equal to the isolated result can still mask another set when it is selected.
                    // If it did not win even in isolation, retain the composed USD result.
                    if (opinions[purpose] == site.Base[purpose] &&
                        (!opinions[purpose] || AuthoredVariantTarget(over, prim.ReadPath, set, variant, site.Path, MaterialRelationships[purpose]) != opinions[purpose])) continue;
                    site.Varied[purpose] = true;
                    bindings.push_back({site.Node, site.Slot, ShadingPurposes[purpose], std::move(opinions[purpose])});
                }
            }
        }
        for (auto &site : sites) {
            for (size_t p = 0; p < site.Base.size(); ++p) {
                if (!std::exchange(site.Varied[p], false)) continue;
                out.Base.push_back({site.Node, site.Slot, ShadingPurposes[p], blocked.empty() ? std::move(site.Base[p]) : site.Base[p]});
            }
        }
        if (!out.Base.empty() || std::ranges::contains(authored_sets, set, &Token::Text)) result.push_back(std::move(out));
    }
    if (authored) select("", "");
    return result;
}
} // namespace

void ReadVariants(const Stage &stage, std::span<const VariantPrim> prims, Scene &scene) {
    if (prims.empty()) return;
    const auto checked = prims | std::views::transform([](const VariantPrim &prim) {
                             return CheckedPrim{Path(prim.P), prim.ReadPath, prim.Node, VariantSets(prim.P) | std::views::transform([&](const std::string &set) { return PrimSet{set, VariantSelection(prim.P, set).value_or(""), Variants(prim.P, set)}; }) | std::ranges::to<std::vector>()};
                         }) |
        std::ranges::to<std::vector>();
    // The prims check on over stages of their own, each on its own thread, which takes the next group of prims when it finishes one.
    // The instances of one prototype group together, so one stage learns which of their sets switch prototypes.
    // Each prim's check reads only its own selections, so its result is the same on any stage.
    struct Group {
        std::vector<uint32_t> Prims;
        size_t Weight{};
    };
    std::vector<Group> groups;
    std::map<std::string, size_t> instances;
    for (uint32_t i = 0; i < prims.size(); ++i) {
        const auto prototype = Prototype(prims[i].P);
        const auto group = prototype ? instances.try_emplace(Path(*prototype), groups.size()).first->second : groups.size();
        if (group == groups.size()) groups.emplace_back();
        auto &work = groups[group];
        work.Prims.push_back(i);
        const auto prefix = checked[i].Path + "/";
        uint32_t n = checked[i].Node + 1u;
        while (n < scene.Nodes.size() && scene.Nodes[n].Path.starts_with(prefix)) ++n;
        work.Weight += n - checked[i].Node;
    }
    // Start with the groups whose walks cover the most scene nodes.
    std::ranges::stable_sort(groups, std::greater{}, &Group::Weight);
    std::vector<SceneVariants> checks(prims.size());
    std::atomic<size_t> next_group{0};
    // The over stages release together once every check is done, since a stage's teardown can race another stage's composition.
    std::vector<std::optional<Stage>> overs(std::clamp<size_t>(prims.size() / MinPrimsPerOverStage, 1u, OverStages));
    const auto all = prims | std::views::transform([&](const VariantPrim &p) { return PrimAt(stage, p.ReadPath).value_or(p.P); }) | std::ranges::to<std::vector>();
    ParallelFor(uint32_t(overs.size()), [&](uint32_t s) {
        const auto &over = overs[s] = OpenOver(stage, all);
        for (size_t g = next_group++; g < groups.size(); g = next_group++) {
            if (over)
                for (const auto i : groups[g].Prims) checks[i] = CheckSets(*over, checked[i], scene);
        }
    });

    std::map<std::string, uint32_t> problem_counts;
    for (uint32_t i = 0; i < prims.size(); ++i) {
        const auto &[path, read_path, node, sets] = checked[i];
        auto &prims_kept = scene.Nodes[node].Kept.Prims;
        const auto [entry, inserted] = prims_kept.try_emplace(path, KeptPrim{.Type = TypeName(prims[i].P)});
        auto &kept = entry->second;
        auto next = checks[i].begin();
        for (size_t k = 0; k < sets.size(); ++k) {
            const auto &[set, selection, variants] = sets[k];
            if (next != checks[i].end() && next->Order == k) {
                scene.Variants.push_back(std::move(*next++));
                continue;
            }
            if (variants.size() > 1u) ++problem_counts[std::format("The variant set {} loads its selected variant and keeps the names of the others", set)];
            kept.VariantSets.emplace(set, KeptVariantSet{.Selection = selection, .Variants = variants});
        }
        if (inserted && !HoldsData(kept)) prims_kept.erase(entry);
    }
    for (const auto &[text, count] : problem_counts) scene.Problems.push_back(count > 1u ? std::format("{} ({} prims)", text, count) : text);
}
} // namespace usd
