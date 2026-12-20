#include "usd/Geom.h"
#include "usd/Kept.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <format>
#include <map>
#include <ranges>

namespace usd {
namespace {

bool Glob(std::string_view pattern, std::string_view text) {
    if (pattern.empty()) return text.empty();
    if (pattern[0] == '*') return Glob(pattern.substr(1), text) || (!text.empty() && Glob(pattern, text.substr(1)));
    if (text.empty()) return false;
    if (pattern[0] == '[') {
        const auto close = pattern.find(']', 1);
        if (close != std::string_view::npos) {
            const auto set = pattern.substr(1, close - 1);
            bool in{false};
            for (size_t i = 0; i < set.size(); ++i) {
                if (i + 2u < set.size() && set[i + 1] == '-') {
                    in |= text[0] >= set[i] && text[0] <= set[i + 2];
                    i += 2;
                } else {
                    in |= text[0] == set[i];
                }
            }
            return in && Glob(pattern.substr(close + 1), text.substr(1));
        }
    }
    return (pattern[0] == '?' || pattern[0] == text[0]) && Glob(pattern.substr(1), text.substr(1));
}
std::vector<std::string_view> Elements(std::string_view path) {
    std::vector<std::string_view> elements;
    for (const auto part : std::views::split(path, '/')) {
        if (!std::ranges::empty(part)) elements.emplace_back(part.begin(), part.end());
    }
    return elements;
}
// The path operator `//` matches any sequence of elements.
bool PatternMatches(std::string_view pattern, std::span<const std::string_view> path, const Membership &membership) {
    const auto matches = [&](std::string_view element, size_t index) {
        const auto brace = element.find('{');
        if (brace == std::string_view::npos) return Glob(element, path[index]);
        if (brace && !Glob(element.substr(0, brace), path[index])) return false;
        std::string location;
        for (size_t i = 0; i <= index; ++i) {
            location += '/';
            location += path[i];
        }
        const auto prim = PrimAt(*membership.Owner, location);
        if (!prim) return false;
        auto predicate = element.substr(brace + 1);
        if (predicate.ends_with('}')) predicate.remove_suffix(1);
        if (predicate == "defined") return SpecifierOf(*prim) == UsdSpecifierDef;
        if (predicate == "abstract") return SpecifierOf(*prim) == UsdSpecifierClass;
        if (predicate == "instance") return bool(Prototype(*prim));
        const auto split = predicate.find_first_of(":(");
        if (split != std::string_view::npos) {
            const auto name = predicate.substr(0, split);
            auto arg = predicate.substr(split + 1);
            if (arg.ends_with(')')) arg.remove_suffix(1);
            if (arg.starts_with('"') && arg.ends_with('"') && arg.size() >= 2) arg = arg.substr(1, arg.size() - 2);
            if (name == "isa") return IsSchema(*prim, arg);
            if (name == "kind") return MetadataToken(*prim, "kind") == arg;
            if (name == "hasAPI") return std::ranges::contains(ApiSchemas(*prim), arg);
        }
        membership.Unsupported = predicate;
        return false;
    };
    bool any_run_next{false};
    std::vector<std::pair<std::string_view, bool>> steps;
    size_t i = pattern.starts_with('/') ? 1u : 0u;
    while (i <= pattern.size()) {
        const auto slash = std::min(pattern.find('/', i), pattern.size());
        auto element = pattern.substr(i, slash - i);
        if (element.empty()) any_run_next = true;
        else steps.emplace_back(element, std::exchange(any_run_next, false));
        if (slash == pattern.size()) break;
        i = slash + 1u;
    }
    const auto match = [&](auto &&self, size_t step, size_t at) -> bool {
        if (step == steps.size()) return at == path.size() || any_run_next;
        const auto &[element, run] = steps[step];
        for (size_t start = at; start < path.size(); ++start) {
            if (matches(element, start) && self(self, step + 1u, start + 1u)) return true;
            if (!run) break;
        }
        return false;
    };
    return match(match, 0u, 0u);
}
// Apply complement ~, intersection &, difference - and union (+ or whitespace) in descending precedence.
struct ExpressionMatch {
    std::string_view Text;
    std::span<const std::string_view> Path;
    const Membership &Query;
    std::string_view Owner;
    const ExpressionMatch *Parent{};
    size_t At{0};

    void Skip() {
        while (At < Text.size() && std::isspace(uint8_t(Text[At]))) ++At;
    }
    bool Primary() {
        Skip();
        if (At < Text.size() && Text[At] == '~') {
            ++At;
            return !Primary();
        }
        if (At < Text.size() && Text[At] == '(') {
            ++At;
            const bool value = Union();
            Skip();
            if (At < Text.size() && Text[At] == ')') ++At;
            return value;
        }
        const auto start = At;
        int depth = 0;
        while (At < Text.size() && (depth > 0 || (!std::isspace(uint8_t(Text[At])) && !std::string_view{"+&-()"}.contains(Text[At])))) {
            if (Text[At] == '{' || Text[At] == '[') ++depth;
            if (Text[At] == '}' || Text[At] == ']') --depth;
            ++At;
        }
        const auto token = Text.substr(start, At - start);
        if (token.starts_with('%')) {
            for (const auto *ancestor = Parent; ancestor; ancestor = ancestor->Parent)
                if (ancestor->Text == Text && ancestor->Owner == Owner) {
                    Query.Unsupported = token;
                    return false;
                }
            const auto split = token.rfind(':');
            if (split == std::string_view::npos) {
                Query.Unsupported = token;
                return false;
            }
            auto owner = split == 1 ? Owner : token.substr(1, split - 1);
            const auto prim = PrimAt(*Query.Owner, owner);
            const auto attr = prim ? AttributeOf(*prim, std::format("collection:{}:membershipExpression", token.substr(split + 1))) : std::nullopt;
            if (attr)
                if (const auto nested = Get<PathExpression>(*attr)) {
                    ExpressionMatch sub{nested->Text, Path, Query, owner, this};
                    return sub.Union();
                }
            Query.Unsupported = token;
            return false;
        }
        return At > start && PatternMatches(token, Path, Query);
    }
    bool Intersection() {
        bool value = Primary();
        for (Skip(); At < Text.size() && Text[At] == '&'; Skip()) {
            ++At;
            value = Primary() && value;
        }
        return value;
    }
    bool Difference() {
        bool value = Intersection();
        for (Skip(); At < Text.size() && Text[At] == '-'; Skip()) {
            ++At;
            value = !Intersection() && value;
        }
        return value;
    }
    bool Union() {
        bool value = Difference();
        for (Skip(); At < Text.size() && Text[At] != ')'; Skip()) {
            if (Text[At] == '+') ++At;
            const auto before = At;
            value = Difference() || value;
            if (At == before) {
                Query.Unsupported = Text;
                break;
            }
        }
        return value;
    }
};

struct CollectionRef {
    std::string_view Path, Name;
    const CollectionRef *Parent{};
};
void AddMembership(const Stage &stage, CollectionRef ref, Membership &membership, bool light_link = false) {
    const auto &[prim_path, name, parent] = ref;
    for (auto p = parent; p; p = p->Parent)
        if (p->Path == prim_path && p->Name == name) {
            membership.Unsupported = std::format("{}.collection:{}", prim_path, name);
            return;
        }
    const auto prim = PrimAt(stage, prim_path);
    // Include both applied CollectionAPI instances and PhysicsCollisionGroup's built-in colliders collection.
    if (!prim) return;
    if (!light_link && !std::ranges::contains(ApiSchemas(*prim), std::format("CollectionAPI:{}", name)) && !(name == "colliders" && TypeName(*prim) == "PhysicsCollisionGroup")) return;
    const auto prefix = std::format("collection:{}:", name);
    const auto rule_text = AuthoredToken(*prim, prefix + "expansionRule").value_or("expandPrims");
    const auto rule = rule_text == "explicitOnly" ? Expansion::ExplicitOnly : rule_text == "expandPrimsAndProperties" ? Expansion::ExpandPrimsAndProperties :
                                                                                                                        Expansion::ExpandPrims;
    membership.Owner = &stage;
    if (!parent) {
        membership.PrimPath = prim_path;
        membership.ExplicitOnly = rule == Expansion::ExplicitOnly;
    }
    const auto root = AttributeOf(*prim, prefix + "includeRoot");
    const bool include_root = root && IsAuthored(*root) ? Get<bool>(*root).value_or(false) : light_link;
    const auto targets = [&](const std::string &property) {
        const auto rel = RelationshipOf(*prim, prefix + property);
        return rel ? Targets(*rel) : std::vector<std::string>{};
    };
    const auto mode = AuthoredToken(*prim, prefix + "mode").value_or("automatic");
    const auto includes = targets("includes"), excludes = targets("excludes");
    if (mode == "expression" || (mode == "automatic" && !include_root && includes.empty() && excludes.empty())) {
        if (const auto expression = AttributeOf(*prim, prefix + "membershipExpression"))
            if (auto value = Get<PathExpression>(*expression)) membership.Expressions.push_back(std::move(value->Text));
        return;
    }
    if (rule != Expansion::ExplicitOnly && include_root) membership.Rules.insert_or_assign("/", rule);
    for (const auto &target : includes) {
        const std::string_view path{target};
        if (const auto at = path.find(".collection:"); at != std::string_view::npos) AddMembership(stage, {path.substr(0, at), path.substr(at + 12), &ref}, membership);
        else membership.Rules.insert_or_assign(target, rule);
    }
    for (const auto &target : excludes) {
        if (rule != Expansion::ExplicitOnly && std::ranges::none_of(membership.Rules, [&](const auto &item) { return HasPrefix(target, item.first); }))
            membership.Rules.insert_or_assign("/", rule);
        membership.Rules.insert_or_assign(target, Expansion::Exclude);
    }
}

constexpr std::array<std::string_view, 4> MaterialCollections{"material:binding:collection:", "material:binding:collection:full:", "material:binding:collection:preview:", "material:binding:collection:physics:"};

std::optional<Prim> MaterialAt(const Stage &stage, std::string_view path) {
    const auto material = PrimAt(stage, path);
    return material && IsSchema(*material, "Material") ? material : std::nullopt;
}
bool Stronger(const Relationship &binding) { return MetadataToken(binding, "bindMaterialAs") == "strongerThanDescendants"; }

const std::vector<std::string> &NamesAt(std::span<const Prim> chain, ChainNames names, size_t i, std::vector<std::string> &read) {
    if (!names.empty()) return *names[i];
    return read = PropertyNames(chain[i]);
}

std::optional<Prim> BoundMaterialFor(std::span<const Prim> chain, MaterialPurpose purpose, ChainNames names, bool *authored_empty = nullptr) {
    const auto &stage = *chain.back().Owner;
    const auto path = Path(chain.back());
    const auto direct_name = MaterialRelationships[uint8_t(purpose)], collection_prefix = MaterialCollections[uint8_t(purpose)];
    std::optional<Prim> bound;
    std::vector<std::string> read;
    for (size_t i = chain.size(); i-- > 0;) {
        const auto prim = chain[i];
        bool found_collection = false;
        for (const auto &name : NamesAt(chain, names, i, read)) {
            if (!name.starts_with(collection_prefix)) continue;
            // Distinguish all-purpose bindings from purpose-specific names with the same prefix.
            if (purpose == MaterialPurpose::All && std::string_view{name}.substr(collection_prefix.size()).contains(':')) continue;
            const auto binding = RelationshipOf(prim, name);
            if (!binding) continue;
            const auto targets = Targets(*binding);
            if (targets.size() != 2u || !CollectionIncludes(stage, targets[0], path)) continue;
            if (const auto material = MaterialAt(stage, targets[1])) {
                if (!bound || Stronger(*binding)) bound = material;
                found_collection = true;
                break;
            }
        }
        if (found_collection) continue;
        if (const auto binding = RelationshipOf(prim, direct_name)) {
            const auto targets = Targets(*binding);
            if (targets.empty()) {
                if (authored_empty && !*authored_empty) *authored_empty = IsAuthored(*binding);
            } else if (const auto material = MaterialAt(stage, targets.front()); material && (!bound || Stronger(*binding))) {
                bound = material;
            }
        }
    }
    return bound;
}

// A connection chain longer than the node count implies a cycle.
constexpr uint32_t MaxConnections{1024};

InputSource SourceOf(Prim prim, std::string_view property, uint32_t depth) {
    const auto attribute = depth < MaxConnections ? AttributeOf(prim, property) : std::nullopt;
    if (!attribute) return {};
    for (const auto &connection : Connections(*attribute)) {
        const std::string_view path{connection};
        const auto dot = path.rfind('.');
        const auto target = dot == std::string_view::npos ? std::nullopt : PrimAt(*prim.Owner, path.substr(0, dot));
        const auto name = path.substr(dot + 1);
        if (!target || !AttributeOf(*target, name)) continue;
        if (name.starts_with("outputs:") && IsSchema(*target, "Shader")) return ShaderOutput{{*target, std::string{name}}};
        if (!name.starts_with("outputs:") && !name.starts_with("inputs:")) continue;
        if (auto source = SourceOf(*target, name, depth + 1u); !std::holds_alternative<std::monostate>(source)) return source;
    }
    if ((property.starts_with("inputs:") || property.starts_with(MeshEditorNamespace)) && IsAuthored(*attribute) && (GetValue(*attribute) || !TimeSamples(*attribute).empty())) return Property{prim, std::string{property}};
    return {};
}
} // namespace

std::optional<std::string> AuthoredToken(Prim prim, std::string_view name) {
    const auto attribute = AttributeOf(prim, name);
    if (!attribute || !IsAuthored(*attribute)) return {};
    if (const auto value = Get<Token>(*attribute)) return value->Text;
    return {};
}

bool CollectionIncludes(const Stage &stage, std::string_view collection, std::string_view path) {
    const auto at = collection.find(".collection:");
    if (at == std::string_view::npos) return false;
    Membership membership;
    AddMembership(stage, {collection.substr(0, at), collection.substr(at + 12)}, membership);
    return Includes(membership, path);
}
Membership LightLinkMembership(const Stage &stage, std::string_view light_path, std::string_view name) {
    Membership membership;
    AddMembership(stage, {light_path, name}, membership, true);
    return membership;
}
bool Includes(const Membership &membership, std::string_view path) {
    // Prefer the longest matching ancestor path including the prim itself.
    if (membership.Rules.empty() && membership.Expressions.empty()) return false;
    for (auto ancestor = path; !ancestor.empty();) {
        if (auto it = membership.Rules.find(ancestor); it != membership.Rules.end())
            return it->second != Expansion::Exclude && (it->second != Expansion::ExplicitOnly || ancestor == path);
        if (ancestor == "/") break;
        const auto slash = ancestor.rfind('/');
        if (slash == std::string_view::npos) break;
        ancestor = ancestor.substr(0, std::max<size_t>(1, slash));
    }
    if (membership.Expressions.empty()) return false;
    const auto elements = Elements(path);
    return std::ranges::any_of(membership.Expressions, [&](std::string_view text) {
        ExpressionMatch match{text, elements, membership, membership.PrimPath};
        return match.Union();
    });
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

std::optional<Prim> BoundMaterial(std::span<const Prim> chain, MaterialPurpose purpose, ChainNames names) {
    if (auto bound = BoundMaterialFor(chain, purpose, names); bound || purpose == MaterialPurpose::All) return bound;
    return BoundMaterialFor(chain, MaterialPurpose::All, names);
}
std::vector<Prim> PrimChain(const Stage &stage, std::string_view path) {
    std::vector<Prim> chain;
    for (size_t end = path.find('/', 1u);; end = path.find('/', end + 1u)) {
        if (const auto prim = PrimAt(stage, path.substr(0, end))) chain.push_back(*prim);
        if (end == std::string_view::npos) break;
    }
    return chain;
}

std::optional<Prim> BoundMaterial(const Stage &stage, std::string_view path, MaterialPurpose purpose) {
    const auto chain = PrimChain(stage, path);
    return chain.empty() ? std::nullopt : BoundMaterial(chain, purpose);
}

static std::optional<std::string> MaterialOpinion(std::span<const Prim> chain, MaterialPurpose purpose, ChainNames names) {
    if (chain.empty()) return {};
    bool authored_empty = false;
    if (const auto material = BoundMaterialFor(chain, purpose, names, &authored_empty)) return Path(*material);
    return authored_empty ? std::optional<std::string>{std::in_place} : std::nullopt;
}

ShadingOpinions MaterialOpinions(std::span<const Prim> chain, ChainNames names) {
    ShadingOpinions result;
    for (size_t i = 0; i < result.size(); ++i) result[i] = MaterialOpinion(chain, ShadingPurposes[i], names);
    return result;
}

ShadingOpinions MaterialOpinions(const Stage &stage, std::string_view path) {
    const auto chain = PrimChain(stage, path);
    const auto properties = chain | std::views::transform(PropertyNames) | std::ranges::to<std::vector>();
    const auto names = properties | std::views::transform([](const auto &names) { return &names; }) | std::ranges::to<std::vector>();
    return MaterialOpinions(chain, names);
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
        const auto &properties = NamesAt(chain, names, i, read);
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

InputSource SourceOf(Prim prim, std::string_view property) { return SourceOf(prim, property, 0u); }

std::optional<ShaderOutput> SurfaceOf(Prim material) {
    for (const std::string_view name : {"outputs:mtlx:surface", "outputs:surface"}) {
        const auto source = SourceOf(material, name);
        if (const auto *output = std::get_if<ShaderOutput>(&source)) return *output;
    }
    return {};
}
std::string ColorSpaceOf(Prim prim, Attribute attribute) {
    if (auto space = MetadataToken(attribute, "colorSpace"); space && !space->empty()) return std::move(*space);
    for (auto path = Path(prim); path.size() > 1u; path.resize(path.rfind('/'))) {
        const auto ancestor = PrimAt(*prim.Owner, path);
        if (!ancestor || !HasApiSchema(*ancestor, "ColorSpaceAPI")) continue;
        if (const auto token = Get<Token>(*ancestor, "colorSpace:name"); token && !token->Text.empty()) return token->Text;
    }
    return {};
}
HeldImage HeldImageOf(Prim prim, std::string_view prefix) {
    return {Get<std::string>(prim, std::format("{}{}imageName", MeshEditorNamespace, prefix)), Get<bool>(prim, std::format("{}{}imageEmbedded", MeshEditorNamespace, prefix)).value_or(false)};
}
} // namespace usd
