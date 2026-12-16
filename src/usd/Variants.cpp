#include "usd/Variants.h"
#include "usd/Scene.h"

#include <algorithm>
#include <array>

namespace usd {
namespace {
// Binding changes leave the placed hierarchy intact. Compare composed values directly,
// ignoring shading networks and the stage-specific names of native prototypes.
bool SameExceptBindings(Prim a, Prim b) {
    if (PrimIdentifier(a) != PrimIdentifier(b) || IsActive(a) != IsActive(b) || SpecifierOf(a) != SpecifierOf(b)) return false;
    const auto content = [](Prim prim) {
        auto data = ComposedPrim(prim);
        const auto path = Path(prim);
        if (path.starts_with("/__Prototype")) data.MakeTargetsRelative(path.substr(0, path.find('/', 1) + 1));
        std::erase(data.ApiSchemas, "MaterialBindingAPI");
        std::erase_if(data.Properties, [](const auto &p) { return p.first.starts_with("material:binding"); });
        return data;
    };
    if (content(a) != content(b)) return false;
    const auto objects = [](Prim prim) {
        return Children(Prototype(prim).value_or(prim)) | std::views::filter([](Prim child) {
                   const auto type = TypeName(child);
                   return type != "Material" && type != "Shader" && type != "NodeGraph";
               });
    };
    return std::ranges::equal(objects(a), objects(b), SameExceptBindings);
}

struct BindingSite {
    uint32_t Node, Slot;
    std::string Path;
    ShadingOpinions Base;
    std::array<bool, ShadingPurposes.size()> Varied{};
};

// Include instance prototype bindings relative to the read path.
std::vector<BindingSite> BindingSites(const Scene &scene, uint32_t owner, const std::string &path, const std::string &read_path) {
    std::vector<BindingSite> sites;
    const auto &node = scene.Nodes[owner];
    const auto *instance = std::get_if<Instance>(&node.Content);
    std::map<uint32_t, std::string> placements;
    if (instance) {
        if (instance->Sets.size() > 1) {
            for (const auto &set : instance->Sets) placements.emplace(set.Selected(), read_path + "/" + set.Name);
        } else placements.emplace(instance->Prototype, read_path);
    }
    const auto descendants_prefix = path + "/";
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        const auto &candidate = scene.Nodes[n];
        const bool descendants = candidate.Prototype == node.Prototype && (candidate.Path == path || candidate.Path.starts_with(descendants_prefix));
        const auto placement = placements.find(candidate.Prototype);
        if (!descendants && placement == placements.end()) continue;
        const auto add_slot = [&](uint32_t slot, std::string slot_path) {
            if (placement != placements.end()) {
                const auto &prefix = scene.Prototypes[candidate.Prototype].Path;
                if (!slot_path.starts_with(prefix + "/")) return;
                slot_path.replace(0, prefix.size(), placement->second);
            } else if (slot_path.starts_with(path)) slot_path.replace(0, path.size(), read_path);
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

// Record authored bindings even when equal to the base because they can override another selected set.
void RecordBindings(const Stage &stage, std::string_view owner, std::string_view set, std::string_view variant, BindingSite &site, ShadingOpinions opinions, std::vector<SceneBinding> &out) {
    for (size_t purpose = 0; purpose < opinions.size(); ++purpose) {
        if (opinions[purpose] == site.Base[purpose] &&
            (!opinions[purpose] || AuthoredVariantTarget(stage, owner, set, variant, site.Path, MaterialRelationships[purpose]) != opinions[purpose])) continue;
        site.Varied[purpose] = true;
        out.push_back({site.Node, site.Slot, ShadingPurposes[purpose], std::move(opinions[purpose])});
    }
}
// Capture base bindings by site and purpose.
void TakeBase(std::span<BindingSite> sites, SceneVariantSet &set) {
    for (auto &site : sites) {
        for (size_t p = 0; p < site.Base.size(); ++p) {
            if (std::exchange(site.Varied[p], false)) set.Base.push_back({site.Node, site.Slot, ShadingPurposes[p], site.Base[p]});
        }
    }
}

// Read the shared base once with all listed sets blocked.
// Clear over-stage prim selections before and after enumeration.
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
            if (const auto *instance = std::get_if<Instance>(&scene.Nodes[prim.Node].Content); instance && std::ranges::contains(instance->Sets, set, &InstanceSet::Name)) continue;
            if (std::ranges::contains(material, set, &Token::Text)) continue;
            auto &held = entry->second.VariantSets[set];
            held.Selection = VariantSelection(prim.P, set).value_or("");
            for (const auto &name : Variants(prim.P, set)) held.Variants.emplace(name, name);
        }
        if (inserted && !HoldsData(entry->second)) prims_kept.erase(entry);
        if (!material.empty()) listed.emplace_back(&prim, std::move(material));
    }
    // Surface prototype choices at each instance path. Never expose stage-assigned prototype names to actions.
    std::map<uint32_t, std::vector<uint32_t>> descendants;
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        const auto &node = scene.Nodes[n];
        if (node.Prototype != NoIndex && (!node.Kept.Prims.empty() || std::holds_alternative<Instance>(node.Content)))
            descendants[node.Prototype].push_back(n);
    }
    for (auto &node : scene.Nodes) {
        if (node.Prototype != NoIndex || node.Dropped) continue;
        const auto expose = [&](this auto &&self, const SceneNode &source, const std::string &at) -> void {
            const auto *instance = std::get_if<Instance>(&source.Content);
            if (!instance || !instance->Sets.empty()) return;
            const auto p = instance->Prototype;
            const auto &prefix = scene.Prototypes[p].Path;
            for (const auto index : descendants[p]) {
                const auto &child = scene.Nodes[index];
                for (const auto &[path, data] : child.Kept.Prims)
                    if (!data.VariantSets.empty() && path.starts_with(prefix + "/"))
                        node.Kept.Prims[at + path.substr(prefix.size())].VariantSets = data.VariantSets;
                if (child.Path.starts_with(prefix + "/")) self(child, at + child.Path.substr(prefix.size()));
            }
        };
        expose(node, node.Path);
    }
    if (listed.empty()) return;
    const auto over = OpenOver(stage, listed | std::views::transform([&](const auto &entry) { return PrimAt(stage, entry.first->ReadPath).value_or(entry.first->P); }) | std::ranges::to<std::vector>());
    if (!over) return;
    for (const auto &[prim, sets] : listed) ReadListedSets(*over, *prim, sets, scene);
}

std::optional<SceneVariantSet> ReadMaterialVariantSet(const Scene &scene, uint32_t node, const std::string &path, uint32_t order, const std::string &set, std::span<const std::string> variants, const std::string &selected, const Stage &stage, const std::function<std::optional<Stage>(const std::string &variant)> &open) {
    auto sites = BindingSites(scene, node, path, path);
    const auto cleared = selected.empty() ? std::nullopt : open("");
    if (!selected.empty() && !cleared) return {};
    const auto &base = cleared ? *cleared : stage;
    const auto root = PrimAt(base, path);
    if (!root) return {};
    for (auto &site : sites) site.Base = MaterialOpinions(base, site.Path);
    SceneVariantSet out{.Owner = node, .Order = order, .Name = set, .Selection = selected};
    for (const auto &variant : variants) {
        const auto other = variant == selected ? std::nullopt : open(variant);
        if (variant != selected && !other) return {};
        const auto &composed = other ? *other : stage;
        const auto at = PrimAt(composed, path);
        if (!at || !SameExceptBindings(*root, *at)) return {};
        auto &bindings = out.Variants[variant];
        for (auto &site : sites) RecordBindings(stage, path, set, variant, site, MaterialOpinions(composed, site.Path), bindings);
    }
    TakeBase(sites, out);
    return out;
}
} // namespace usd
