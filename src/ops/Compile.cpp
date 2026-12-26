#include "ops/Compile.h"
#include "Paths.h"
#include "Variant.h"
#include "gpu/OpPoint.h"
#include "materialx/Flatten.h"
#include "materialx/MetalSource.h"
#include "mesh/NamedAttribute.h"
#include "metal/MslSource.h"

#include <algorithm>
#include <bit>
#include <format>
#include <ranges>

namespace ops {
namespace {
// Stored lists storage domains and Held lists domains with the value available at the evaluation point.
// For point-only sources, specify OpNeeds and substitute the point for {}.
// Unlisted native nodes have no supported domain.
struct NativeSource {
    std::string_view Node;
    Domains Stored, Held{};
    uint32_t Needs{};
    std::string_view Code{};
};
constexpr Domains WeightedDomains{DomainBit(Domain::Texel) | DomainBit(Domain::Surface)};
constexpr Domains VoxelDomain{DomainBit(Domain::Voxel)};
constexpr std::array<NativeSource, 19> NativeSources{{
    {"elementindex", MeshDomains, {}, OpNeedsIndex, "{}.Index"},
    {"position", DomainBit(Domain::Vertex), WeightedDomains | VoxelDomain, OpNeedsPosition, "{}.Position"},
    {"normal", DomainBit(Domain::Vertex) | DomainBit(Domain::Face) | DomainBit(Domain::Corner), WeightedDomains, OpNeedsNormal, "normalize({}.Normal)"},
    {"tangent", DomainBit(Domain::Corner), WeightedDomains, OpNeedsTangent, "normalize({}.Tangent.xyz)"},
    {"bitangent", DomainBit(Domain::Corner), WeightedDomains, OpNeedsTangent | OpNeedsNormal, "OpTangent({}, false, true)"},
    {"texcoord", MeshDomains, WeightedDomains},
    {"geomcolor", MeshDomains, WeightedDomains},
    {"geompropvalue", MeshDomains, WeightedDomains | VoxelDomain},
    {"frame", AllDomains, {}, OpNeedsTime, "{}.Frame"},
    {"time", AllDomains, {}, OpNeedsTime, "{}.Time"},
    {"transformpoint", AllDomains},
    {"transformvector", AllDomains},
    {"transformnormal", AllDomains},
    {"image", AllDomains},
    {"hextiledimage", AllDomains},
    {"hextilednormalmap", AllDomains},
    {"heighttonormal", AllDomains},
    {"splitlr", AllDomains},
    {"splittb", AllDomains},
}};
const NativeSource *SourceOf(std::string_view node) {
    const auto it = std::ranges::find(NativeSources, node, &NativeSource::Node);
    return it == NativeSources.end() ? nullptr : &*it;
}

std::string Guarded(std::string_view file, std::string_view guard) { return std::format("#ifndef {0}\n#define {0}\n{1}#endif\n", guard, msl::Load(Paths::Shaders(), file).Text); }
// Load each shader include on first use and place sampling support before MaterialX functions.
const std::string &Prelude() {
    static const std::string prelude = Guarded("OpProgram.metal", "OP_PROGRAM");
    return prelude;
}
const std::string &ImagePrelude() {
    static const std::string prelude = Guarded("OpImage.metal", "OP_IMAGE");
    return prelude;
}

uint32_t Columns(mx::Type type) { return type == mx::Type::Matrix33 ? 3u : type == mx::Type::Matrix44 ? 4u :
                                                                                                        1u; }

// Assemble matrices in column order.
std::string ValueCode(mx::Type type, auto &&word) {
    const auto component = [&](uint32_t i) {
        if (type == mx::Type::Boolean) return std::format("({} != 0u)", word(i));
        if (type == mx::Type::Integer) return std::format("as_type<int>({})", word(i));
        return std::format("as_type<float>({})", word(i));
    };
    const auto words = mx::Words(type);
    if (words == 1u) return component(0u);
    const auto columns = Columns(type), rows = words / columns;
    std::string code{mx::MetalType(type)};
    code += '(';
    for (uint32_t c = 0u; c < columns; ++c) {
        if (columns > 1u) code += std::format("{}float{}(", c ? ", " : "", rows);
        for (uint32_t r = 0u; r < rows; ++r) code += (r ? ", " : "") + component(c * rows + r);
        if (columns > 1u) code += ')';
    }
    return code + ')';
}

// Store words from `first` in ValueCode order.
std::string WriteCode(mx::Type type, const std::string &value, uint32_t first) {
    const auto words = mx::Words(type);
    if (type == mx::Type::Boolean) return std::format("    out[{}] = uint({});\n", first, value);
    if (words == 1u) return std::format("    out[{}] = as_type<uint>({});\n", first, value);
    const auto columns = Columns(type), rows = words / columns;
    std::string code;
    for (uint32_t c = 0u; c < columns; ++c) {
        for (uint32_t r = 0u; r < rows; ++r) {
            code += std::format("    out[{}] = as_type<uint>({}{}[{}]);\n", first + c * rows + r, value, columns > 1u ? std::format("[{}]", c) : "", r);
        }
    }
    return code;
}

// Keep the source expression, string or image slot with the operations needed to reproduce it.
struct Arg {
    std::string Code, Text;
    Source Recipe;
};

Arg LiteralArg(mx::Type type, const mx::Value &value, uint32_t binding = ~0u) {
    if (const auto *text = std::get_if<std::string>(&value)) return {.Text = *text, .Recipe = Literal{type, value, binding}};
    const auto &words = std::get<std::vector<uint32_t>>(value);
    if (words.empty()) return {.Recipe = Literal{type, value}};
    return {.Code = ValueCode(type, [&](uint32_t i) { return std::format("0x{:08x}u", words[i]); }), .Recipe = Literal{type, value}};
}

// Reject missing ports and unsupported conversions.
std::optional<std::vector<std::optional<uint32_t>>> Conversions(const mx::Library &lib, uint32_t declaration, std::span<const mx::TypedInput> inputs) {
    const auto &ports = lib.Declarations[declaration].Inputs;
    std::vector<std::optional<uint32_t>> conversions;
    for (const auto &input : inputs) {
        const auto port = std::ranges::find(ports, input.Name, &mx::Port::Name);
        if (port == ports.end()) return {};
        const auto conversion = port->Type == input.Type ? std::nullopt : mx::FindDeclaration(lib, "convert", std::array{mx::TypedInput{"in", input.Type}}, port->Type);
        if (port->Type != input.Type && !conversion) return {};
        conversions.push_back(conversion);
    }
    return conversions;
}

// Retain each value's dependency graph to evaluate unavailable native sources on another domain.
// Regenerate point-dependent expressions at neighboring samples for filtering and derivatives.
struct Emitter {
    const mx::Library &Lib;
    ops::Domain Domain;
    std::string Body{};
    std::vector<uint32_t> Definitions{};
    std::vector<Attribute> Attributes{};
    uint32_t Needs{}, Temporaries{};
    std::optional<Fault> Failed{};
    std::map<uint32_t, mx::FlatGraph> Templates{};
    std::map<uint32_t, std::vector<uint32_t>> Expressions{};
    std::map<std::pair<mx::Type, uint32_t>, Arg> Reads{};
    Graph Recipe{};
    std::vector<uint32_t> RecipeNodes{}; // Originating graph node per recipe node
    std::vector<std::vector<std::string>> RecipeCodes{}; // Output expressions at the current point
    std::vector<bool> RecipeVaries{}; // Point dependencies by recipe node
    std::array<std::map<uint32_t, std::vector<std::string>>, 2> Neighbors{}; // Neighbor outputs by axis and recipe node
    std::string Point{"p"};
    uint32_t Node{};
};
Link AddRecipe(Emitter &e, Node node) {
    e.Recipe.Nodes.push_back(std::move(node));
    e.RecipeNodes.push_back(e.Node);
    e.RecipeCodes.emplace_back();
    e.RecipeVaries.push_back(false);
    return {uint32_t(e.Recipe.Nodes.size() - 1u), 0u};
}
// Extract all dependencies of `root` with `root` as the output.
Split SplitOf(const Emitter &e, uint32_t root, Domain domain) {
    std::vector<bool> kept(root + 1u);
    kept[root] = true;
    for (uint32_t n = root + 1u; n-- > 0u;) {
        if (!kept[n]) continue;
        for (const auto &input : e.Recipe.Nodes[n].Inputs)
            if (const auto *link = std::get_if<Link>(&input.Source)) kept[link->Node] = true;
    }
    Split split{.Domain = domain};
    std::vector<uint32_t> index(root + 1u);
    for (uint32_t n = 0u; n <= root; ++n) {
        if (!kept[n]) continue;
        index[n] = uint32_t(split.Graph.Nodes.size());
        auto node = e.Recipe.Nodes[n];
        for (auto &input : node.Inputs)
            if (auto *link = std::get_if<Link>(&input.Source)) link->Node = index[link->Node];
        split.Graph.Nodes.push_back(std::move(node));
        split.Nodes.push_back(e.RecipeNodes[n]);
    }
    split.Graph.Outputs.push_back({index[root], 0u});
    return split;
}

std::string_view Channels(mx::Type type) {
    const auto words = mx::Words(type);
    return words >= 1u && words <= 3u ? std::string_view{".xyz"}.substr(0u, words + 1u) : std::string_view{};
}
std::vector<std::string> DeclareResults(Emitter &e, const mx::Declaration &d) {
    std::vector<std::string> results;
    for (const auto &output : d.Outputs) {
        results.push_back(std::format("t{}", e.Temporaries++));
        e.Body += std::format("    {} {};\n", mx::MetalType(output.Type), results.back());
    }
    return results;
}

void EmitDeclaration(Emitter &, uint32_t declaration, uint32_t recipe, std::span<const Arg> in, std::span<const std::string> results);
// Recompute point-dependent outputs at the neighboring sample along `axis`.
std::vector<std::string> NeighborCodes(Emitter &e, uint32_t n, uint32_t axis) {
    if (!e.RecipeVaries[n]) return e.RecipeCodes[n];
    if (const auto found = e.Neighbors[axis].find(n); found != e.Neighbors[axis].end()) return found->second;
    const auto declaration = std::get<uint32_t>(e.Recipe.Nodes[n].Op);
    const auto &d = e.Lib.Declarations[declaration];
    std::vector<Arg> in;
    for (const auto &input : e.Recipe.Nodes[n].Inputs) {
        in.push_back(std::visit(overloaded{
                                    [&](const Literal &literal) { return LiteralArg(literal.Type, literal.Value, literal.Binding); },
                                    [](Word) -> Arg { std::unreachable(); }, // Access words through point-independent dot nodes
                                    [&](Link link) { return Arg{.Code = NeighborCodes(e, link.Node, axis)[link.Output], .Recipe = link}; },
                                    [](ops::Image image) { return Arg{.Recipe = image}; },
                                },
                                input.Source));
    }
    auto results = DeclareResults(e, d);
    const auto point = std::exchange(e.Point, std::format("p.Neighbors[{}]", axis));
    EmitDeclaration(e, declaration, n, in, results);
    e.Point = point;
    return e.Neighbors[axis].emplace(n, std::move(results)).first->second;
}
// Without differentials, reuse the original expression for zero differences.
// At a neighbor, add the original point's directional differences to the local value.
std::array<std::string, 2> NeighborArgs(Emitter &e, const Arg &arg) {
    const auto *link = std::get_if<Link>(&arg.Recipe);
    if (!Differentiable(e.Domain) || !link || !e.RecipeVaries[link->Node]) return {arg.Code, arg.Code};
    e.Needs |= OpNeedsNeighbors;
    std::array at{NeighborCodes(e, link->Node, 0u)[link->Output], NeighborCodes(e, link->Node, 1u)[link->Output]};
    if (e.Point == "p") return at;
    const auto &point = e.RecipeCodes[link->Node][link->Output];
    for (auto &code : at) code = std::format("({} + ({} - {}))", arg.Code, code, point);
    return at;
}

// Clamp constant addressing and return the sampler name even for missing images.
std::string ImageSampler(Emitter &e, const Arg &file, const Arg *fallback, mx::Type type, std::string_view u, std::string_view v, std::string_view filter) {
    e.Needs |= OpNeedsImages;
    const auto t = e.Temporaries++;
    const auto address = [](std::string_view mode) { return mode == "periodic" ? "repeat" : mode == "mirror" ? "mirrored_repeat" :
                                                                                                               "clamp_to_edge"; };
    const auto sampling = filter == "closest" ? "nearest" : "linear";
    e.Body += std::format("    constexpr sampler smp{}(s_address::{}, t_address::{}, filter::{}, mip_filter::{});\n", t, address(u), address(v), sampling, sampling);
    const auto *slot = std::get_if<Image>(&file.Recipe);
    const auto image = slot ? std::format("&{}.Images[{}u]", e.Point, slot->Slot) : std::string{"nullptr"};
    const auto present = slot ? std::format("OpImagePresent({}.Images, {}u)", e.Point, slot->Slot) : std::string{"false"};
    std::string tiled;
    if (slot && (slot->Tiled || slot->Dynamic || filter == "cubic")) {
        tiled = std::string{slot->Tiled ? ", true, float4(" : ", false, float4("} + fallback->Code;
        for (auto n = mx::Words(type); n < 4; ++n) tiled += ", 0.f";
        tiled += filter == "cubic" ? "), 4u" : ")";
    }
    if (slot && slot->Dynamic)
        e.Body += std::format("    const OpImageSampler img{} = FrameSampler(OpImageSampler{{{}, smp{}, {}{}}});\n", t, image, t, present, tiled);
    else e.Body += std::format("    const OpImageSampler img{}{{{}, smp{}, {}{}}};\n", t, image, t, present, tiled);
    return std::format("img{}", t);
}
void AddFunction(Emitter &e, uint32_t declaration) { e.Definitions.append_range(std::get<mx::Native>(e.Lib.Implementations[declaration]).Definitions); }
// Return the attribute slot expression. Surface programs index the mesh's row through their column list.
std::string AttributeSlot(Emitter &e, std::string name, mx::Type type, uint32_t binding = ~0u) {
    const auto it = std::ranges::find_if(e.Attributes, [&](const Attribute &a) { return !a.Source && a.Binding == binding && a.Name == name && a.Type == type; });
    const auto slot = uint32_t(it - e.Attributes.begin());
    if (it == e.Attributes.end()) e.Attributes.push_back({.Name = std::move(name), .Type = type, .Binding = binding});
    return e.Domain == Domain::Surface ? std::format("{}.Columns[{}u]", e.Point, slot) : std::format("{}u", slot);
}
// Name the UV map a library graph reads by its fixed index. Other graphs read texture coordinates by name.
std::string TexcoordSlot(Emitter &e, const Source &index) {
    return AttributeSlot(e, UvSetName(std::get<std::vector<uint32_t>>(std::get<Literal>(index).Value)[0]), mx::Type::Vector2);
}
// Return the slot of a two-component attribute read directly at a surface point.
std::optional<std::string> SurfaceTexcoordSlot(Emitter &e, const Arg &arg) {
    const auto *link = std::get_if<Link>(&arg.Recipe);
    if (e.Domain != Domain::Surface || e.Point != "p" || !link) return {};
    const auto &node = e.Recipe.Nodes[link->Node];
    const auto *declaration = std::get_if<uint32_t>(&node.Op);
    if (!declaration || e.Lib.Declarations[*declaration].Outputs[0].Type != mx::Type::Vector2) return {};
    const auto &name = e.Lib.Declarations[*declaration].Node;
    if (name == "texcoord") return TexcoordSlot(e, node.Inputs.front().Source);
    if (name != "geompropvalue") return {};
    const auto property = std::ranges::find(node.Inputs, "geomprop", &Input::Name);
    const auto *literal = property == node.Inputs.end() ? nullptr : std::get_if<Literal>(&property->Source);
    return literal ? std::optional{AttributeSlot(e, std::get<std::string>(literal->Value), mx::Type::Vector2, literal->Binding)} : std::nullopt;
}
// Convert V-up coordinates to top-first image rows.
// Filter with an attribute's own derivatives or neighbor differences and use default values for missing images.
void EmitImage(Emitter &e, uint32_t declaration, auto &&input, const std::string &result) {
    AddFunction(e, declaration);
    const auto &d = e.Lib.Declarations[declaration];
    const auto text = [&](std::string_view name) { return std::string_view{input(name)->Text}; };
    const auto image = ImageSampler(e, *input("file"), input("default"), d.Outputs[0].Type, text("uaddressmode"), text("vaddressmode"), text("filtertype"));
    const auto &texcoord = *input("texcoord");
    const auto transform = [](const std::string &uv) { return std::format("mx_transform_uv({}, float2(1.0), float2(0.0))", uv); };
    const auto uv = std::format("uv{}", e.Temporaries++);
    e.Body += std::format("    const float2 {} = {};\n", uv, transform(texcoord.Code));
    auto lookup = std::format("texture({}, {})", image, uv);
    if (const auto slot = SurfaceTexcoordSlot(e, texcoord)) {
        e.Needs |= OpNeedsDerivatives;
        const auto derivative = [&](std::string_view axis) { return std::format("OpAttributeDerivative(p, {}, p.WeightsD{}) * float2(1.0, -1.0)", *slot, axis); };
        lookup = std::format("textureGrad({}, {}, {}, {})", image, uv, derivative("x"), derivative("y"));
    } else if (Differentiable(e.Domain)) {
        const auto neighbors = NeighborArgs(e, texcoord);
        e.Body += std::format("    const float2 {0}x = {1}, {0}y = {2};\n", uv, transform(neighbors[0]), transform(neighbors[1]));
        lookup = std::format("textureGrad({0}, {1}, {1}x - {1}, {1}y - {1})", image, uv);
    }
    auto present = std::format("{}.Present", image);
    const auto *slot = std::get_if<Image>(&input("file")->Recipe);
    if (!(slot && (slot->Tiled || slot->Dynamic)) && text("uaddressmode") == "constant") present += std::format(" && {0}.x >= 0.0f && {0}.x <= 1.0f", uv);
    if (!(slot && (slot->Tiled || slot->Dynamic)) && text("vaddressmode") == "constant") present += std::format(" && {0}.y >= 0.0f && {0}.y <= 1.0f", uv);
    e.Body += std::format("    {} = {} ? {}{} : {};\n", result, present, lookup, Channels(d.Outputs[0].Type), input("default")->Code);
}
// Pass each input with its neighbor values and each image with its sampler.
// Use the default for missing images.
void EmitFunction(Emitter &e, uint32_t declaration, std::span<const Arg> in, auto &&input, const std::string &result) {
    AddFunction(e, declaration);
    const auto &d = e.Lib.Declarations[declaration];
    auto call = std::format("{}(", std::get<mx::Native>(e.Lib.Implementations[declaration]).Function);
    std::string present;
    for (size_t i = 0; i < d.Inputs.size(); ++i) {
        if (d.Inputs[i].Type == mx::Type::Filename) {
            const auto image = ImageSampler(e, in[i], input("default"), d.Outputs[0].Type, "periodic", "periodic", "linear");
            call += image + ", ";
            present = image + ".Present";
        } else if (mx::Words(d.Inputs[i].Type)) {
            const auto [x, y] = NeighborArgs(e, in[i]);
            call += std::format("{}, {}, {}, ", in[i].Code, x, y);
        }
    }
    call += result + ")";
    e.Body += present.empty() ? std::format("    {};\n", call) : std::format("    if ({}) {};\n    else {} = {};\n", present, call, result, input("default")->Code);
}

// Read unavailable native values through a split attribute on the storage domain or fail without one.
// Only a surface sample identifies the instance whose world transform applies.
void EmitNative(Emitter &e, uint32_t declaration, uint32_t recipe, std::span<const Arg> in, const std::string &result) {
    const auto &d = e.Lib.Declarations[declaration];
    const auto input = [&](std::string_view name) -> const Arg * {
        const auto port = std::ranges::find(d.Inputs, name, &mx::Port::Name);
        return port == d.Inputs.end() ? nullptr : &in[port - d.Inputs.begin()];
    };
    const auto world = [&](std::string_view name) {
        const auto *arg = input(name);
        return arg && arg->Text == "world";
    };
    if ((world("space") && e.Domain != Domain::Surface) || world("fromspace") != world("tospace")) {
        e.Failed = Fault::Unavailable;
        return;
    }
    const auto type = d.Outputs[0].Type;
    const auto &p = e.Point;
    const std::string_view node{d.Node};
    // Read integer and Boolean fields from the corner of greatest weight.
    const bool texel = e.Domain == Domain::Texel || e.Domain == Domain::Uv;
    const auto read = e.Domain == Domain::Voxel ? "OpVoxelAttribute" : !texel ? "OpAttribute" :
        type == mx::Type::Integer || type == mx::Type::Boolean                ? "OpLargestAttribute" :
        type == mx::Type::Vector2 || node == "texcoord"                       ? "OpTexelAttribute" :
                                                                                "OpAttribute";
    if (!(Availability(e.Lib, declaration) & DomainBit(e.Domain))) {
        const auto stored = StoredDomains(e.Lib, declaration);
        if (!ReadsFields(e.Domain) || !std::has_single_bit(stored)) {
            e.Failed = ReadsFields(e.Domain) && stored ? Fault::Ambiguous : Fault::Unavailable;
            return;
        }
        auto split = SplitOf(e, recipe, Domain(std::countr_zero(stored)));
        auto it = std::ranges::find(e.Attributes, std::optional{split}, &Attribute::Source);
        if (it == e.Attributes.end()) it = e.Attributes.insert(it, {std::format(".split.{}", e.Attributes.size()), type, std::move(split)});
        // Only stored domains split, and none of them reads a surface row.
        e.Body += std::format("    {} = {}({}, {}u, {});\n", result, read, p, uint32_t(it - e.Attributes.begin()), ValueCode(type, [](uint32_t) { return std::string{"0u"}; }));
        e.RecipeVaries[recipe] = true;
        return;
    }
    if (node == "image") return EmitImage(e, declaration, input, result);
    if (!std::get<mx::Native>(e.Lib.Implementations[declaration]).Function.empty()) return EmitFunction(e, declaration, in, input, result);
    const auto *source = SourceOf(node);
    const auto value = [&]() -> std::string {
        if (!source->Code.empty()) {
            e.Needs |= source->Needs;
            if (world("space")) {
                e.Needs |= OpNeedsWorld;
                if (node == "position") return std::format("TransformPoint(*{0}.World, {0}.Position)", p);
                if (node == "normal") return std::format("normalize(TransformNormal(*{0}.World, {0}.Normal))", p);
                e.Needs |= OpNeedsNormal;
                return std::format("OpTangent({}, true, {})", p, node == "bitangent");
            }
            return std::vformat(source->Code, std::make_format_args(p));
        }
        if (node == "texcoord") {
            const auto uv = std::format("{}({}, {}, float2(0.0f))", read, p, TexcoordSlot(e, input("index")->Recipe));
            return type == mx::Type::Vector2 ? uv : std::format("float3({}, 0.0f)", uv);
        }
        if (node == "geomcolor") {
            // A surface hit holds its color, which a curve's fields can supply.
            const auto color = [&]() -> std::string {
                if (e.Domain == Domain::Surface) {
                    e.Needs |= OpNeedsColor;
                    return std::format("{}.Color{}", p, Channels(type));
                }
                const auto one = [&](std::string_view name, mx::Type of) { return std::format("OpAttribute({}, {}, {}(1.0f))", p, AttributeSlot(e, std::string{name}, of), mx::MetalType(of)); };
                const auto rgb = one(ColorName, mx::Type::Color3);
                return mx::Words(type) == 4u ? std::format("float4({}, {})", rgb, one(OpacityName, mx::Type::Float)) : rgb + std::string{Channels(type)};
            }();
            // Missing color sets read zero.
            return std::format("({} == 0 ? {} : {}(0.0f))", input("index")->Code, color, mx::MetalType(type));
        }
        if (node == "geompropvalue") {
            const auto *property = input("geomprop");
            const auto *literal = std::get_if<Literal>(&property->Recipe);
            const auto slot = AttributeSlot(e, property->Text, type, literal ? literal->Binding : ~0u);
            return std::format("{}({}, {}, {})", read, p, slot, input("default")->Code);
        }
        if (node == "transformnormal") return std::format("normalize({})", input("in")->Code);
        return input("in")->Code; // transformpoint and transformvector
    }();
    e.RecipeVaries[recipe] = e.RecipeVaries[recipe] || node == "elementindex" || source->Held;
    e.Body += std::format("    {} = {};\n", result, value);
}

// Propagate point dependencies from native nodes and their inputs.
void EmitDeclaration(Emitter &e, uint32_t declaration, uint32_t recipe, std::span<const Arg> in, std::span<const std::string> results) {
    for (const auto &arg : in) {
        if (const auto *link = std::get_if<Link>(&arg.Recipe); link && e.RecipeVaries[link->Node]) e.RecipeVaries[recipe] = true;
    }
    if (std::holds_alternative<mx::Native>(e.Lib.Implementations[declaration])) return EmitNative(e, declaration, recipe, in, results.front());
    const auto codes = in | std::views::transform(&Arg::Code) | std::ranges::to<std::vector>();
    e.Body += std::format("    {}\n", mx::Call(e.Lib, declaration, codes, results, e.Definitions));
}

std::vector<Arg> Instantiate(Emitter &e, uint32_t declaration, std::span<const Arg> args) {
    auto [entry, inserted] = e.Templates.try_emplace(declaration);
    if (inserted) entry->second = mx::Flatten(e.Lib, declaration);
    const auto literal = [](const mx::Port &port, const mx::Value &value) { return LiteralArg(port.Type, value); };
    return entry->second.Instantiate(e.Lib, declaration, args, literal, [&](uint32_t op, const mx::Declaration &d, const std::vector<Arg> &in, std::vector<Arg> &out) {
        Node recipe{.Op = op};
        for (size_t i = 0; i < d.Inputs.size(); ++i) recipe.Inputs.push_back({d.Inputs[i].Name, in[i].Recipe});
        // Compare resolved sources, including image slots and value addresses. Equal current values can animate independently.
        auto &expressions = e.Expressions[op];
        const auto same = std::ranges::find_if(expressions, [&](uint32_t i) { return e.Recipe.Nodes[i] == recipe; });
        uint32_t id;
        if (same != expressions.end()) id = *same;
        else {
            id = AddRecipe(e, std::move(recipe)).Node;
            auto results = DeclareResults(e, d);
            EmitDeclaration(e, op, id, in, results);
            if (e.Failed) return;
            e.RecipeCodes[id] = std::move(results);
            expressions.push_back(id);
        }
        const auto &results = e.RecipeCodes[id];
        for (uint32_t o = 0; o < results.size(); ++o) out.push_back({.Code = results[o], .Recipe = Link{id, o}});
    });
}

Arg GeomProp(Emitter &e, const mx::GraphNode &property) {
    const auto &ports = e.Lib.Declarations[property.Declaration].Inputs;
    std::vector<Arg> args;
    for (const auto &port : ports) args.push_back(LiteralArg(port.Type, port.Default));
    for (const auto &input : property.Inputs) args[input.Input] = LiteralArg(ports[input.Input].Type, std::get<mx::Value>(input.Source));
    auto outputs = Instantiate(e, property.Declaration, args);
    return e.Failed ? Arg{} : std::move(outputs.front());
}
// Return a bit for each output that is a sum of attributes times values that are the same at every point.
// Each channel of a sum depends only on that channel of attributes with several.
uint32_t SumsOf(const Emitter &e, std::span<const Source> outputs) {
    enum class Form : uint8_t {
        Uniform,
        Scalars, // A sum of attributes with one channel
        Sum,
        Other,
    };
    const auto &nodes = e.Recipe.Nodes;
    std::vector<Form> forms(nodes.size());
    const auto link_of = [&](size_t n, std::string_view name) -> const Link * {
        const auto input = std::ranges::find(nodes[n].Inputs, name, &Input::Name);
        return input == nodes[n].Inputs.end() ? nullptr : std::get_if<Link>(&input->Source);
    };
    const auto declaration = [&](size_t n) -> const mx::Declaration & { return e.Lib.Declarations[std::get<uint32_t>(nodes[n].Op)]; };
    // The value whose channels a combine node puts back in order.
    const auto recombined = [&](size_t n) -> const Link * {
        const Link *whole = nullptr;
        for (uint32_t c = 0; c < nodes[n].Inputs.size(); ++c) {
            const auto *channel = std::get_if<Link>(&nodes[n].Inputs[c].Source);
            if (!channel || declaration(channel->Node).Node != "extract") return nullptr;
            const auto *source = link_of(channel->Node, "in");
            const auto index = std::ranges::find(nodes[channel->Node].Inputs, "index", &Input::Name);
            const auto *literal = index == nodes[channel->Node].Inputs.end() ? nullptr : std::get_if<Literal>(&index->Source);
            if (!source || (whole && !(*source == *whole)) || !literal || literal->Binding != ~0u || std::get<std::vector<uint32_t>>(literal->Value)[0] != c) return nullptr;
            whole = source;
        }
        return whole;
    };
    for (size_t n = 0; n < nodes.size(); ++n) {
        if (!e.RecipeVaries[n]) continue;
        const auto form = [&](std::string_view name) {
            const auto *link = link_of(n, name);
            return link ? forms[link->Node] : Form::Uniform;
        };
        const auto scaled = [](Form sum, Form factor) { return factor == Form::Uniform ? sum : Form::Other; };
        const auto &d = declaration(n);
        const auto &node = d.Node;
        if (node.starts_with("combine")) {
            const auto *whole = recombined(n);
            auto parts = Form::Uniform;
            for (const auto &input : nodes[n].Inputs) parts = std::max(parts, form(input.Name));
            forms[n] = parts <= Form::Scalars ? parts : whole ? forms[whole->Node] :
                                                                Form::Other;
            continue;
        }
        const auto type = d.Outputs.front().Type;
        forms[n] = node == "geompropvalue"      ? (type == mx::Type::Float ? Form::Scalars : mx::Words(type) > 1u ? Form::Sum :
                                                                                                                    Form::Other) :
            node == "dot" || node == "convert"  ? form("in") :
            node == "extract"                   ? (form("in") <= Form::Scalars ? form("in") : Form::Other) :
            node == "add" || node == "subtract" ? std::max(form("in1"), form("in2")) :
            node == "multiply"                  ? (form("in1") == Form::Uniform ? form("in2") : scaled(form("in1"), form("in2"))) :
            node == "divide"                    ? scaled(form("in1"), form("in2")) :
            node == "mix"                       ? (std::max(form("bg"), form("fg")) == Form::Uniform ? form("mix") : scaled(std::max(form("bg"), form("fg")), form("mix"))) :
                                                  Form::Other;
    }
    uint32_t sums = 0;
    for (size_t o = 0; o < outputs.size(); ++o) {
        const auto *link = std::get_if<Link>(&outputs[o]);
        if (!link || forms[link->Node] != Form::Other) sums |= 1u << o;
    }
    return sums;
}
} // namespace

std::optional<AttributeType> StorageOf(mx::Type type) {
    if (type == mx::Type::Boolean) return AttributeType::Bool;
    if (type == mx::Type::Integer) return AttributeType::Int;
    constexpr std::array FloatTypes{AttributeType::Float, AttributeType::Vec2, AttributeType::Vec3, AttributeType::Vec4};
    const auto words = mx::Words(type);
    return words >= 1u && words <= 4u ? std::optional{FloatTypes[words - 1u]} : std::nullopt;
}

std::optional<Resolution> Resolve(const mx::Library &lib, std::string_view node, std::span<const mx::TypedInput> inputs, std::optional<mx::Type> output) {
    std::optional<Resolution> best;
    uint32_t best_count{};
    for (const auto declaration : mx::NodeDeclarations(lib, node)) {
        if (!mx::OutputsMatch(lib.Declarations[declaration], output)) continue;
        auto conversions = Conversions(lib, declaration, inputs);
        if (!conversions) continue;
        const auto count = uint32_t(std::ranges::count_if(*conversions, [](const auto &c) { return c.has_value(); }));
        if (count == 0u && inputs.size() == lib.Declarations[declaration].Inputs.size()) return Resolution{declaration, std::move(*conversions)};
        if (best && count >= best_count) continue;
        best = Resolution{declaration, std::move(*conversions)};
        best_count = count;
    }
    return best;
}

Domains StoredDomains(const mx::Library &lib, uint32_t declaration) {
    const auto *source = SourceOf(lib.Declarations[declaration].Node);
    return source ? source->Stored : Domains{};
}

Domains Availability(const mx::Library &lib, uint32_t declaration) {
    if (!std::holds_alternative<mx::Native>(lib.Implementations[declaration])) return AllDomains;
    const auto stored = StoredDomains(lib, declaration);
    const auto through = std::popcount(uint32_t(stored & (DomainBit(Domain::Vertex) | DomainBit(Domain::Face)))) == 1;
    const auto &d = lib.Declarations[declaration];
    const auto *source = SourceOf(d.Node);
    // A grid holds only coordinates.
    const auto grid = d.Node == "texcoord" || (d.Node == "geompropvalue" && d.Outputs[0].Type == mx::Type::Vector2) ? DomainBit(Domain::Uv) : Domains{};
    return Domains((through ? stored | DomainBit(Domain::Corner) : stored) | (source ? source->Held : Domains{}) | grid);
}

DomainReduction DefaultReduction(AttributeType type, Domain from, Domain to) {
    if (type != AttributeType::Bool) return DomainReduction::Mean;
    const bool bounding = (from == Domain::Face && (to == Domain::Vertex || to == Domain::Edge)) || (from == Domain::Edge && to == Domain::Vertex);
    return bounding ? DomainReduction::Any : DomainReduction::All;
}

std::expected<Program, std::vector<NodeFault>> Compile(const mx::Library &lib, const Graph &graph, Domain domain, const std::vector<Attribute> *surface_attributes) {
    Emitter e{lib, domain};
    // Coverage and optical programs read the same attribute table as surface shading.
    if (surface_attributes) e.Attributes = *surface_attributes;
    Program program{};
    std::vector<NodeFault> faults;
    // Lowering can leave unused branches, including surface-only inputs in a flat texture bake.
    std::vector<bool> used(graph.Nodes.size());
    for (const auto output : graph.Outputs) used[output.Node] = true;
    for (size_t n = graph.Nodes.size(); n-- > 0;) {
        if (!used[n]) continue;
        for (const auto &input : graph.Nodes[n].Inputs)
            if (const auto *link = std::get_if<Link>(&input.Source)) used[link->Node] = true;
    }
    // Omit outputs for faulted nodes and their dependents.
    std::vector<std::optional<std::vector<Arg>>> node_outputs(graph.Nodes.size());
    std::vector<std::vector<mx::Type>> output_types(graph.Nodes.size());
    uint32_t reads = 0; // Number word names in read order
    const auto read_word = [&](Word word) {
        auto [read, added] = e.Reads.try_emplace({word.Type, word.Offset});
        if (!added) return read->second;
        const auto name = std::format("s{}", reads++);
        e.Body += std::format("    const {} {} = {};\n", mx::MetalType(word.Type), name, ValueCode(word.Type, [&](uint32_t i) { return std::format("v[{}]", word.Offset + i); }));
        // Represent split source words with dot nodes.
        const auto recipe = AddRecipe(e, {.Op = std::string{"dot"}, .Inputs = {{"in", word}}});
        e.RecipeCodes[recipe.Node] = {name};
        return read->second = Arg{.Code = name, .Recipe = recipe};
    };
    for (uint32_t n = 0; n < graph.Nodes.size(); ++n) {
        if (!used[n]) continue;
        const auto &node = graph.Nodes[n];
        e.Node = n;
        std::vector<mx::TypedInput> typed;
        bool reads_fault = false;
        for (const auto &input : node.Inputs) {
            const auto type = std::visit(
                overloaded{
                    [](const Literal &literal) { return literal.Type; },
                    [](Word word) { return word.Type; },
                    [&](Link link) {
                        reads_fault |= !node_outputs[link.Node];
                        // Missing declaration outputs prevent resolution of dependent nodes.
                        return !reads_fault && link.Output < output_types[link.Node].size() ? output_types[link.Node][link.Output] : mx::Type::MultiOutput;
                    },
                    [](Image) { return mx::Type::Filename; },
                },
                input.Source
            );
            typed.push_back({input.Name, type});
        }
        if (reads_fault) continue;
        const auto resolution = std::visit(
            overloaded{
                [&](const std::string &name) { return Resolve(lib, name, typed, node.Output); },
                [&](uint32_t declaration) {
                    auto conversions = Conversions(lib, declaration, typed);
                    return conversions ? std::optional{Resolution{declaration, std::move(*conversions)}} : std::nullopt;
                },
            },
            node.Op
        );
        if (!resolution) {
            faults.push_back({n, Fault::Unresolved});
            continue;
        }
        const auto &d = lib.Declarations[resolution->Declaration];
        if (std::ranges::any_of(d.Outputs, [](const mx::Port &port) { return mx::MetalType(port.Type).empty(); })) {
            faults.push_back({n, Fault::NoValue});
            continue;
        }
        // Read words in declaration order.
        std::vector<std::optional<size_t>> given(d.Inputs.size());
        for (size_t k = 0; k < node.Inputs.size(); ++k) given[mx::PortOf(d, node.Inputs[k].Name)] = k;
        std::vector<Arg> args;
        for (uint32_t i = 0; i < d.Inputs.size(); ++i) {
            const auto &port = d.Inputs[i];
            if (given[i]) {
                const auto arg = std::visit(
                    overloaded{
                        [](const Literal &literal) { return LiteralArg(literal.Type, literal.Value, literal.Binding); },
                        read_word,
                        [&](Link link) { return (*node_outputs[link.Node])[link.Output]; },
                        [](Image image) { return Arg{.Recipe = image}; },
                    },
                    node.Inputs[*given[i]].Source
                );
                const auto conversion = resolution->Conversions[*given[i]];
                args.push_back(conversion ? Instantiate(e, *conversion, std::array{arg}).front() : arg);
            } else if (port.DefaultGeomProp) {
                args.push_back(GeomProp(e, lib.GeomProps[*port.DefaultGeomProp]));
            } else {
                args.push_back(LiteralArg(port.Type, port.Default));
            }
        }
        auto outputs = e.Failed ? std::vector<Arg>{} : Instantiate(e, resolution->Declaration, args);
        if (e.Failed) {
            faults.push_back({n, *std::exchange(e.Failed, {})});
            continue;
        }
        node_outputs[n] = std::move(outputs);
        for (const auto &output : d.Outputs) output_types[n].push_back(output.Type);
    }
    const auto &scattering = graph.Surface;
    uint32_t output_words = 0, output_index = 0;
    std::vector<Source> recipes; // By output
    std::string writes;
    const auto write = [&](mx::Type type, const std::string &value) {
        writes += WriteCode(type, value, output_words);
        program.Outputs.push_back(type);
        output_words += mx::Words(type);
    };
    for (const auto [node, output] : graph.Outputs) {
        if (!node_outputs[node]) continue;
        if (output >= output_types[node].size()) {
            faults.push_back({node, Fault::Unresolved});
            continue;
        }
        const auto type = output_types[node][output];
        // Surface hits write contiguous words without the element driver's array of output bindings.
        if (domain != Domain::Point && !StorageOf(type)) {
            faults.push_back({node, Fault::Unstored});
        } else if (domain != Domain::Surface && (program.Outputs.size() == OpMaxOutputs || output_words + mx::Words(type) > OpMaxOutputWords)) {
            faults.push_back({node, Fault::OutputLimit});
        } else {
            const auto name = std::format("o{}", output_index++);
            writes += std::format("    const {} {} = {};\n", mx::MetalType(type), name, (*node_outputs[node])[output].Code);
            if (!scattering || output_index <= scattering->FirstLocal) write(type, name);
            recipes.push_back((*node_outputs[node])[output].Recipe);
        }
    }
    if (scattering) {
        static const auto library = Guarded("MaterialX.h", "OP_SCATTERING");
        program.Source = library;
        e.Needs |= scattering->Needs;
        writes += scattering->Body;
        for (const auto &[type, value] : scattering->Results) write(type, value);
    }
    if (domain == Domain::Voxel && e.Attributes.size() > OpMaxGrids) faults.push_back({graph.Outputs.front().Node, Fault::GridLimit});
    if (!faults.empty()) return std::unexpected{std::move(faults)};
    program.Sums = domain == Domain::Voxel ? SumsOf(e, recipes) : 0u;
    program.Attributes = std::move(e.Attributes);
    program.Needs = e.Needs;
    const auto *images = e.Needs & OpNeedsImages ? &ImagePrelude() : nullptr;
    const bool device_output = domain == Domain::Surface && !surface_attributes && !graph.ThreadOutput;
    program.Source += std::format("{}{}[[visible]] void ProgramFunction(const thread OpPoint &p, device const uint *v, thread uint *{}) {{\n{}{}{}}}\n", mx::MetalSource(lib, e.Definitions, images ? std::string_view{*images} : std::string_view{}), Prelude(), device_output ? "" : "out", device_output ? "    device uint *out = p.SurfaceOutput;\n" : "", e.Body, writes);
    return program;
}

} // namespace ops
