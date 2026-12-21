#include "usd/Geom.h"
#include "usd/Kept.h"

#include <format>

namespace usd {
std::optional<std::string> AuthoredToken(Prim prim, std::string_view name) {
    const auto attribute = AttributeOf(prim, name);
    if (!attribute || !IsAuthored(*attribute)) return {};
    if (const auto value = Get<Token>(*attribute)) return value->Text;
    return {};
}

std::string TokenOf(Prim prim, std::string_view attribute, std::string_view fallback) {
    const auto value = Get<Token>(prim, attribute);
    return value ? value->Text : std::string{fallback};
}

bool IsElementSet(Prim subset) {
    const auto element = TokenOf(subset, "elementType", "face");
    return TokenOf(subset, "familyName") != "materialBind" && (element == "face" || element == "point" || element == "edge");
}

std::string ComputedPurpose(std::span<const Prim> chain) {
    for (const auto prim : chain | std::views::reverse) {
        if (auto purpose = AuthoredToken(prim, "purpose")) return std::move(*purpose);
    }
    return "default";
}

std::vector<Prim> PrimChain(const Stage &stage, std::string_view path) {
    std::vector<Prim> chain;
    for (size_t end = path.find('/', 1u);; end = path.find('/', end + 1u)) {
        if (const auto prim = PrimAt(stage, path.substr(0, end))) chain.push_back(*prim);
        if (end == std::string_view::npos) break;
    }
    return chain;
}

std::optional<Primvar> PrimvarOf(Prim prim, std::string_view name, bool inherited) {
    if (name.size() <= 9u) return {};
    const auto attribute = AttributeOf(prim, name);
    if (!attribute || !IsAuthored(*attribute)) return {};
    const auto interpolation = MetadataToken(*attribute, "interpolation").value_or("constant");
    if (inherited && interpolation != "constant") return {};
    // A blocked primvar preserves its inherited value.
    if (!GetValue(*attribute) && TimeSamples(*attribute).empty()) return {};
    const auto primvar_name = name.substr(9);
    const auto element_size = Metadata(*attribute, "elementSize");
    int32_t size{1};
    if (element_size && element_size->Bytes.size() >= sizeof(int32_t)) std::memcpy(&size, element_size->Bytes.data(), sizeof(int32_t));
    const auto indices = AttributeOf(prim, std::format("{}:indices", name));
    return Primvar{std::string{primvar_name}, interpolation, *attribute, indices && IsAuthored(*indices) ? indices : std::nullopt, uint32_t(std::max(size, 1)), prim};
}

std::vector<Primvar> PrimvarsOf(std::span<const Prim> chain, ChainNames names) {
    std::vector<Primvar> primvars;
    std::vector<std::string> read;
    for (size_t i = 0; i < chain.size(); ++i) {
        const auto prim = chain[i];
        const bool own = i + 1u == chain.size();
        if (names.empty()) read = PropertyNames(prim);
        const auto &properties = names.empty() ? read : *names[i];
        // Point instancers carry inherited values on their placements. Keep their prototypes independent.
        if (!own && std::ranges::contains(properties, "protoIndices") && TypeName(prim) == "PointInstancer") {
            primvars.clear();
            continue;
        }
        for (const auto &name : properties) {
            if (!name.starts_with("primvars:") || name.ends_with(":indices")) continue;
            auto pv = PrimvarOf(prim, name, !own);
            if (!pv) continue;
            std::erase_if(primvars, [&](const Primvar &p) { return p.Name == pv->Name; });
            primvars.push_back(std::move(*pv));
        }
    }
    std::ranges::sort(primvars, {}, &Primvar::Name);
    return primvars;
}

std::vector<SkeletonBinding> SkeletonBindings(std::span<const Prim> root_chain) {
    std::vector<SkeletonBinding> bindings;
    const auto &stage = *root_chain.back().Owner;
    const auto joints_of = [&](Prim prim, std::string_view name) -> std::optional<std::vector<std::string>> {
        const auto attribute = AttributeOf(prim, name);
        const auto tokens = attribute && IsAuthored(*attribute) ? GetArray<Token>(*attribute) : std::nullopt;
        if (!tokens) return {};
        return *tokens | std::views::transform(&Token::Text) | std::ranges::to<std::vector>();
    };
    // The binding path can refer to an instance proxy of a skeleton.
    struct Bound {
        Prim Skeleton;
        std::string Path;
    };
    const auto skeleton_of = [&](const Relationship &relationship) -> std::optional<Bound> {
        const auto targets = Targets(relationship);
        if (targets.empty()) return {};
        // Resolve missing targets as prototype proxies only below instances.
        std::string_view path{targets.front()};
        for (size_t slash = path.size(); slash != std::string_view::npos && slash > 0; slash = path.rfind('/', slash - 1)) {
            const auto ancestor = PrimAt(stage, path.substr(0, slash));
            if (!ancestor) continue;
            const auto skeleton = slash == path.size() ? ancestor : Prototype(*ancestor).and_then([&](Prim prototype) { return PrimAt(stage, usd::Path(prototype) + std::string{path.substr(slash)}); });
            if (skeleton && IsSchema(*skeleton, "Skeleton")) return Bound{*skeleton, targets.front()};
            break;
        }
        return {};
    };
    const auto binding_of = [&](const Bound &bound) -> SkeletonBinding & {
        const auto found = std::ranges::find(bindings, bound.Path, &SkeletonBinding::Path);
        if (found != bindings.end()) return *found;
        return bindings.emplace_back(SkeletonBinding{.Skeleton = bound.Skeleton, .Path = bound.Path, .Joints = joints_of(bound.Skeleton, "joints").value_or(std::vector<std::string>{})});
    };
    struct Inherited {
        std::optional<Bound> Skeleton;
        std::optional<std::vector<std::string>> Joints;
    };
    std::vector<Prim> chain;
    const auto bind = [&](Prim prim, Inherited inherited) {
        if (const auto rel = RelationshipOf(prim, "skel:skeleton"); rel && IsAuthored(*rel)) inherited.Skeleton = skeleton_of(*rel);
        if (auto joints = joints_of(prim, "skel:joints")) inherited.Joints = std::move(joints);
        return inherited;
    };
    Inherited root;
    for (const auto prim : root_chain) {
        root = bind(prim, std::move(root));
        chain.push_back(prim);
    }
    // Visit active, defined prims through instance proxies.
    const auto visit = [&](auto &&self, Prim prim, std::string path, const Inherited &parent) -> void {
        if (!IsActive(prim) || SpecifierOf(prim) != UsdSpecifierDef) return;
        chain.push_back(prim);
        const auto inherited = bind(prim, parent);
        if (inherited.Skeleton && IsSchema(prim, "Boundable") && !IsSchema(prim, "Skeleton")) {
            const auto primvars = PrimvarsOf(chain);
            {
                auto &binding = binding_of(*inherited.Skeleton);
                SkinTarget target{.Target = prim, .Path = path, .GeomBind = {{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}}, .Joints = inherited.Joints};
                if (const auto geom_bind = std::ranges::find(primvars, std::string_view{"skel:geomBindTransform"}, &Primvar::Name); geom_bind != primvars.end()) {
                    if (const auto value = Get<Matrix4d>(geom_bind->Value)) target.GeomBind = *value;
                }
                if (target.Joints && *target.Joints != binding.Joints) {
                    for (const auto &joint : *target.Joints) {
                        const auto at = std::ranges::find(binding.Joints, joint);
                        target.JointMap.push_back(at == binding.Joints.end() ? -1 : int32_t(at - binding.Joints.begin()));
                    }
                }
                for (const auto &p : primvars)
                    if (p.Name.starts_with("skel:")) target.SkinPrimvars.push_back(p);
                binding.Targets.push_back(std::move(target));
            }
        }
        const auto prototype = Prototype(prim);
        for (const auto child : Children(prototype.value_or(prim))) {
            const auto name = usd::Path(child);
            self(self, child, path + name.substr(name.rfind('/')), inherited);
        }
        chain.pop_back();
    };
    const auto prototype = Prototype(root_chain.back());
    for (const auto child : Children(prototype.value_or(root_chain.back()))) {
        const auto name = Path(child);
        visit(visit, child, Path(root_chain.back()) + name.substr(name.rfind('/')), root);
    }
    return bindings;
}

std::optional<ShaderOutput> SurfaceOf(Prim material) {
    for (const std::string_view name : {"outputs:mtlx:surface", "outputs:surface"}) {
        const auto source = SourceOf(material, name);
        if (const auto *output = std::get_if<ShaderOutput>(&source)) return *output;
    }
    return {};
}
HeldImage HeldImageOf(Prim prim, std::string_view prefix) {
    return {Get<std::string>(prim, std::format("{}{}imageName", MeshEditorNamespace, prefix)), Get<bool>(prim, std::format("{}{}imageEmbedded", MeshEditorNamespace, prefix)).value_or(false)};
}
} // namespace usd
