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
// An instance hashes by its prototype's path, so a set whose variants instance different prototypes differs.
// Without values it hashes the subtree's structure: its prims and the names, types and authored state of their properties.
// The walk stops at the first prim whose hash differs from the reference's, when there is a reference.
std::vector<uint64_t> ContentHashes(const Stage &stage, const std::string &path, bool values, std::span<const uint64_t> reference) {
    std::vector<uint64_t> hashes;
    const auto root = PrimAt(stage, path);
    if (!root) return hashes;
    std::string network; // The path prefix of the material network being skipped
    const auto add = [&](Prim prim) {
        const auto prim_path = Path(prim);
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
        if (const auto prototype = Prototype(prim)) hasher.Text(Path(*prototype));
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
                for (const auto &source : Connections(*attribute)) hasher.Text(source);
            } else if (const auto relationship = values ? RelationshipOf(prim, name) : std::nullopt) {
                for (const auto &target : Targets(*relationship)) hasher.Text(target);
            }
        }
        hashes.push_back(hasher.Hash);
        return reference.empty() || (hashes.size() <= reference.size() && reference[hashes.size() - 1u] == hasher.Hash);
    };
    if (!add(*root)) return hashes;
    for (const auto prim : Descendants(*root)) {
        if (!add(prim)) break;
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
    std::string Path;
    uint32_t Node;
    std::vector<PrimSet> Sets;
};
// A set's check: the gprim nodes at and below its prim, and each variant's bound material of each of their slots in gprim and slot order.
// A set whose variants differ in more than material bindings holds no bound materials.
struct SetCheck {
    std::vector<uint32_t> Gprims;
    std::optional<std::vector<std::vector<std::string>>> Bound;
};
// The instance sets with a variant that composes another prototype than the selection, by the instance's prototype, the set, its selection and its variants.
// Another instance of the prototype composes another prototype at that variant too, since its instancing key changes by the same arcs.
using OtherPrototypes = std::set<std::tuple<std::string, std::string, std::string, std::vector<std::string>>>;

// The material slots of a gprim node: a mesh's slot prims, or a shape's own prim.
std::vector<std::string> SlotPrims(const Scene &scene, uint32_t n) {
    const auto &content = scene.Nodes[n].Content;
    return std::holds_alternative<uint32_t>(content) ? scene.Meshes[std::get<uint32_t>(content)].SlotPrims : std::vector{scene.Nodes[n].Path};
}

// Checks each set of the prim by selecting its variants on the over stage, which holds no selection before and after.
std::vector<SetCheck> CheckSets(const Stage &over, const CheckedPrim &prim, const Scene &scene, OtherPrototypes &other_prototype) {
    const auto &path = prim.Path;
    // The over authors at most one selection at the prim at a time, and none between prims, so each selection recomposes the stage once.
    bool authored = false;
    const auto select = [&](std::string_view set, std::string_view variant) {
        authored = !set.empty();
        const auto target = PrimAt(over, path);
        return target && SetVariantSelection(*target, set, variant);
    };
    const auto prototype_path = [&] {
        const auto target = PrimAt(over, path);
        const auto prototype = target ? Prototype(*target) : std::nullopt;
        return prototype ? Path(*prototype) : std::string{};
    };
    const auto composed_prototype = prototype_path();
    // The prim's hashes as the stage composes it, by whether they hold values, which every set of the prim compares its selected variant by.
    std::array<std::optional<std::vector<uint64_t>>, 2> composed;
    const auto composed_hashes = [&](bool values) {
        if (!composed[values]) {
            if (authored) select("", "");
            composed[values] = ContentHashes(over, path, values, {});
        }
        return *composed[values];
    };
    std::vector<SetCheck> checks;
    for (const auto &[set, selection, variants] : prim.Sets) {
        // Each variant composes the same contents apart from material bindings as the first in the order, the selected variant when there is one.
        // The structure of each variant compares first, and the values only when every variant's structure agrees.
        const bool has_selection = std::ranges::contains(variants, selection);
        std::vector<std::string_view> order;
        if (has_selection) order.push_back(selection);
        for (const auto &variant : variants) {
            if (variant != selection) order.push_back(variant);
        }
        const auto key = std::tuple{composed_prototype, set, selection, variants};
        const bool instance_switch = has_selection && !composed_prototype.empty();
        bool bindings_only = variants.size() > 1u && !(instance_switch && other_prototype.contains(key));
        for (const bool values : {false, true}) {
            std::vector<uint64_t> first;
            for (const auto variant : order) {
                if (!bindings_only) break;
                std::vector<uint64_t> hashes;
                if (has_selection && variant == selection) {
                    hashes = composed_hashes(values);
                } else if (select(set, variant)) {
                    if (!values && instance_switch && prototype_path() != composed_prototype) other_prototype.insert(key);
                    hashes = ContentHashes(over, path, values, first);
                } else {
                    bindings_only = false;
                    break;
                }
                if (variant == order.front()) first = std::move(hashes);
                else if (hashes != first) bindings_only = false;
            }
        }
        auto &check = checks.emplace_back();
        if (!bindings_only) continue;
        for (uint32_t n = prim.Node; n < scene.Nodes.size(); ++n) {
            const auto &candidate = scene.Nodes[n];
            if (candidate.Prototype != scene.Nodes[prim.Node].Prototype || (candidate.Path != path && !candidate.Path.starts_with(path + "/"))) continue;
            if (std::holds_alternative<uint32_t>(candidate.Content) || std::holds_alternative<Shape>(candidate.Content)) check.Gprims.push_back(n);
        }
        std::vector<std::vector<std::string>> bound(variants.size());
        for (size_t v = 0; v < bound.size(); ++v) {
            select(set, variants[v]);
            for (const auto n : check.Gprims) {
                for (const auto &slot_prim : SlotPrims(scene, n)) bound[v].push_back(BoundMaterial(over, slot_prim, MaterialPurpose::Full).transform([](Prim p) { return Path(p); }).value_or(std::string{}));
            }
        }
        // A set whose variants bind the same materials is not a material variant set.
        if (!std::ranges::all_of(bound, [&](const auto &b) { return b == bound.front(); })) check.Bound = std::move(bound);
    }
    if (authored) select("", "");
    return checks;
}
} // namespace

void ReadVariants(const Stage &stage, std::span<const VariantPrim> prims, Scene &scene) {
    if (prims.empty()) return;
    const auto checked = prims | std::views::transform([](const VariantPrim &prim) {
                             return CheckedPrim{Path(prim.P), prim.Node, VariantSets(prim.P) | std::views::transform([&](const std::string &set) { return PrimSet{set, VariantSelection(prim.P, set).value_or(""), Variants(prim.P, set)}; }) | std::ranges::to<std::vector>()};
                         }) |
        std::ranges::to<std::vector>();
    // The prims check on over stages of their own, each on its own thread, which takes the next group of prims when it finishes one.
    // The instances of one prototype group together, so one stage learns which of their sets switch prototypes.
    // Each prim's check reads only its own selections, so its result is the same on any stage.
    std::vector<std::vector<uint32_t>> groups;
    {
        std::map<std::string, uint32_t> instances; // The group of each prototype path
        for (uint32_t i = 0; i < prims.size(); ++i) {
            const auto prototype = Prototype(prims[i].P);
            if (!prototype) {
                groups.push_back({i});
                continue;
            }
            const auto [found, added] = instances.try_emplace(Path(*prototype), uint32_t(groups.size()));
            if (added) groups.emplace_back();
            groups[found->second].push_back(i);
        }
    }
    // The groups start in the order of the scene nodes at and below their prims, the most first, which the check's walks grow with.
    const auto subtree = [&](uint32_t i) {
        const auto &path = checked[i].Path;
        uint32_t n = checked[i].Node + 1u;
        while (n < scene.Nodes.size() && scene.Nodes[n].Path.starts_with(path + "/")) ++n;
        return size_t(n - checked[i].Node);
    };
    const auto sizes = groups | std::views::transform([&](const auto &group) { return std::ranges::fold_left(group | std::views::transform(subtree), size_t{0}, std::plus{}); }) | std::ranges::to<std::vector>();
    auto order = std::views::iota(size_t{0}, groups.size()) | std::ranges::to<std::vector>();
    std::ranges::stable_sort(order, std::greater{}, [&](size_t g) { return sizes[g]; });
    std::vector<std::vector<SetCheck>> checks(prims.size());
    std::atomic<size_t> next_group{0};
    // The over stages release together once every check is done, since a stage's teardown can race another stage's composition.
    std::vector<std::optional<Stage>> overs(std::clamp<size_t>(prims.size() / MinPrimsPerOverStage, 1u, OverStages));
    const auto all = prims | std::views::transform(&VariantPrim::P) | std::ranges::to<std::vector>();
    ParallelFor(uint32_t(overs.size()), [&](uint32_t s) {
        const auto &over = overs[s] = OpenOver(stage, all);
        OtherPrototypes other_prototype;
        for (size_t g = next_group++; g < groups.size(); g = next_group++) {
            for (const auto i : groups[order[g]]) checks[i] = over ? CheckSets(*over, checked[i], scene, other_prototype) : std::vector<SetCheck>(checked[i].Sets.size());
        }
    });

    std::map<std::string, uint32_t> problem_counts;
    for (uint32_t i = 0; i < prims.size(); ++i) {
        const auto &[path, node, sets] = checked[i];
        auto &prims_kept = scene.Nodes[node].Kept.Prims;
        const auto [entry, inserted] = prims_kept.try_emplace(path, KeptPrim{.Type = TypeName(prims[i].P)});
        auto &kept = entry->second;
        for (size_t k = 0; k < sets.size(); ++k) {
            const auto &[set, selection, variants] = sets[k];
            const auto &[gprims, bound] = checks[i][k];
            if (!bound) {
                if (variants.size() > 1u) ++problem_counts[std::format("The variant set {} loads its selected variant and keeps the names of the others", set)];
                kept.VariantSets.emplace(set, KeptVariantSet{.Selection = selection, .Variants = variants});
                continue;
            }
            for (size_t v = 0; v < variants.size(); ++v) {
                const auto name = std::format("{}/{}", set, variants[v]);
                auto at = std::ranges::find(scene.Variants.Names, name);
                if (at == scene.Variants.Names.end()) at = scene.Variants.Names.insert(at, name);
                const auto index = size_t(at - scene.Variants.Names.begin());
                size_t b = 0;
                for (const auto n : gprims) {
                    auto &slots = scene.Variants.Slots[n];
                    slots.resize(SlotPrims(scene, n).size());
                    for (auto &slot : slots) {
                        if (slot.size() <= index) slot.resize(index + 1u);
                        slot[index] = (*bound)[v][b++];
                    }
                }
            }
        }
        if (inserted && !HoldsData(kept)) prims_kept.erase(entry);
    }
    for (const auto &[text, count] : problem_counts) scene.Problems.push_back(count > 1u ? std::format("{} ({} prims)", text, count) : text);
}
} // namespace usd
