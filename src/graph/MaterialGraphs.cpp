#include "graph/MaterialGraphs.h"
#include "SortUnique.h"
#include "Variant.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "animation/Keying.h"
#include "gltf/GltfScene.h"
#include "graph/OpNodes.h"
#include "mesh/Mesh.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshStore.h"
#include "metal/Dispatch.h"
#include "metal/Gpu.h"
#include "ops/Evaluate.h"
#include "ops/TextureGraph.h"
#include "project/Assets.h"
#include "render/GpuBuffers.h"
#include "render/Image.h"
#include "render/MaterialComponents.h"
#include "render/MaterialPatterns.h"
#include "render/RenderChanges.h"
#include "render/RenderStores.h"
#include "scene/Entity.h"
#include "state/Registry.h"
#include "timeline/Timeline.h"
#include "usd/Kept.h"
#include "viewport/ViewportEvents.h"

#include <format>

namespace graph {
// Invalidate previews on changes to graphs, material records, textures, mesh attributes or assignments.
struct MaterialGraphChanges {
    state::DirtySet Changed, Meshes;
    uint64_t Revision{};
    // Shading revision of the owner at the last pattern update.
    uint64_t Borrowed{~uint64_t{0}};
    // Borrowed default records use the selected material's value block for base color.
    struct ValueProgram {
        state::Entity Material;
        MaterialProgram Program;
    };
    std::optional<ValueProgram> Value;
    // Cache the last preview result by node and revision.
    struct PreviewValue {
        state::Entity Material;
        std::vector<state::Entity> Path;
        uint64_t Revision;
        bool Value;
    };
    std::optional<PreviewValue> Checked;
};

namespace {
// Match named attributes by name and storage type on the weighted domain.
std::vector<OpAttributeRef> MaterialAttributes(const MeshStore &meshes, uint32_t id, ops::Domain domain, std::span<const ops::Attribute> attributes) {
    const auto found = attributes | std::views::transform([&](const ops::Attribute &attribute) {
                           const auto held = meshes.FindAttribute(id, attribute.Name);
                           return held != InvalidOffset && meshes.GetAttribute(held).Type == ops::StorageOf(attribute.Type) ? held : InvalidOffset;
                       }) |
        std::ranges::to<std::vector>();
    return ops::AttributeTable(meshes, domain, found);
}

// Leave entries empty for Surface inputs without an open_pbr_surface equivalent.
constexpr std::array<std::string_view, uint32_t(PbrInput::Count)> OpenPbrInputNames{
    "base_color",
    "base_metalness",
    "specular_roughness",
    "geometry_normal",
    "",
    "specular_weight",
    "specular_color",
    "geometry_opacity",
    "thin_film_weight",
    "thin_film_thickness",
    "fuzz_color",
    "fuzz_roughness",
    "coat_weight",
    "coat_roughness",
    "geometry_coat_normal",
    "emission_color",
    "",
    "specular_roughness_anisotropy",
    "",
    "subsurface_weight",
    "subsurface_color",
    "coat_color",
    "specular_ior",
};
constexpr mx::Type SurfaceInputType(uint32_t socket) {
    if (socket == detail::BsdfSocket) return mx::Type::Bsdf;
    if (socket == detail::EdfSocket) return mx::Type::Edf;
    const auto types = detail::SurfaceSockets[socket].Types;
    return types == detail::Float ? mx::Type::Float : types == detail::Normal3 ? mx::Type::Vector3 :
                                                                                 mx::Type::Color3;
}
// Reserve three words for nonscalar inputs and one for scalars.
static_assert(detail::BsdfSocket == uint32_t(PbrInput::Count));
static_assert([] {
    uint32_t triples = 0u;
    for (uint32_t s = 0; s < uint32_t(PbrInput::Count); ++s) triples |= uint32_t(detail::SurfaceSockets[s].Types != detail::Float) << s;
    return triples == PbrInputTriples;
}());

struct SurfaceLinks {
    CookPlan Plan;
    OpLayout Layout;
    uint32_t Surface;
    bool Mismatch{};
    uint32_t Inputs{};
    std::vector<std::pair<uint32_t, uint16_t>> Outputs;
    std::vector<uint16_t> Sockets;
};
SurfaceLinks LinksOf(const state::Registry &r, state::Entity material) {
    SurfaceLinks links{.Plan = Plan(r, material)};
    const auto &plan = links.Plan;
    links.Layout = LayoutOf(r, plan);
    links.Surface = IndexOf(plan, SurfaceNodeOf(r, material));
    for (uint16_t s = 0; links.Surface != NoNode && s < std::size(detail::SurfaceSockets); ++s) {
        const auto &link = plan.Inputs[plan.InputFirst[links.Surface] + s];
        if (link.FromNode == NoNode || !IsInlineOp(r, plan, link.FromNode)) continue;
        const auto type = OutputType(r, plan, links.Layout, link.FromNode, link.FromSocket);
        const auto target = SurfaceInputType(s);
        if ((mx::Distribution(target) || (type && mx::Distribution(*type))) && type != target) links.Mismatch = true;
        if (!type) continue;
        links.Outputs.emplace_back(link.FromNode, link.FromSocket);
        links.Sockets.push_back(s);
        links.Inputs |= 1u << s;
    }
    // Surface accepts either a named model's fields or distributions with optional opacity.
    if (links.Inputs & DistributionInputs) links.Mismatch |= (links.Inputs & ~(DistributionInputs | (1u << uint32_t(PbrInput::Alpha)))) != 0;
    return links;
}
std::vector<uint32_t> FiltersOf(const state::Registry &r, const CookPlan &plan) {
    std::vector<uint32_t> filters;
    for (uint32_t n = 0; n < plan.Nodes.size(); ++n)
        if (IsFilterOp(r, plan, n)) filters.push_back(n);
    return filters;
}

void ConvertOutput(OpGraph &graph, size_t output, mx::Type type, uint32_t node) {
    graph.Graph.Nodes.push_back({.Op = std::string{"convert"}, .Output = type, .Inputs = {{"in", graph.Graph.Outputs[output]}}});
    graph.Nodes.push_back(node);
    graph.Graph.Outputs[output] = {uint32_t(graph.Graph.Nodes.size() - 1u), 0u};
}
OpGraph SurfaceGraph(const state::Registry &r, const CookPlan &plan, const OpLayout &layout, std::span<const std::pair<uint32_t, uint16_t>> outputs, std::span<const uint16_t> sockets, uint32_t surface) {
    auto graph = OpGraphOf(r, plan, layout, outputs, FiltersOf(r, plan));
    for (size_t o = 0; o < outputs.size(); ++o) {
        const auto target = SurfaceInputType(sockets[o]);
        if (*OutputType(r, plan, layout, outputs[o].first, outputs[o].second) != target) ConvertOutput(graph, o, target, surface);
    }
    return graph;
}

template<class T>
void AppendWords(std::vector<uint32_t> &words, const T &record) {
    words.append_range(std::bit_cast<std::array<uint32_t, sizeof(T) / sizeof(uint32_t)>>(record));
}

const ops::Source *SourceOf(const ops::Node &node, std::string_view name) {
    const auto it = std::ranges::find(node.Inputs, name, &ops::Input::Name);
    return it == node.Inputs.end() ? nullptr : &it->Source;
}

// Reduce emission, flat export colors and identical diffuse responses to numeric expressions.
// Keep distinct angular responses in the source graph until the surface walk below.
std::optional<uint32_t> LowerDistributions(OpGraph &graph, std::span<const uint16_t> sockets, uint32_t surface, std::vector<uint32_t> *table = nullptr) {
    using mx::Type;
    using ops::Link;
    using ops::Literal;
    using ops::Source;
    using Value = std::optional<Source>;
    using Factor = SurfaceFactorKind;
    using Filter = SurfaceFilter;
    struct Branch {
        const ops::Node *Node;
        const mx::Declaration *Decl;
        Value Color;
        Value Given(std::string_view name) const {
            if (const auto *source = SourceOf(*Node, name)) return *source;
            return {};
        }
        Source Get(std::string_view name) const {
            if (auto value = Given(name)) return *value;
            const auto &port = Decl->Inputs[mx::PortOf(*Decl, name)];
            return Literal{port.Type, port.Default};
        }
        uint32_t Child(uint32_t i) const {
            const auto *source = SourceOf(*Node, Decl->Inputs[i].Name);
            return source ? std::get<Link>(*source).Node : NoNode;
        }
    };
    const auto &lib = mx::Libraries();
    auto nodes = std::exchange(graph.Graph.Nodes, {});
    auto owners = std::exchange(graph.Nodes, {});
    std::vector<Branch> branches;
    const auto emit = [&](ops::Node node, uint32_t owner) {
        graph.Nodes.push_back(owner);
        graph.Graph.Nodes.push_back(std::move(node));
        return Link{uint32_t(graph.Nodes.size() - 1), 0u};
    };
    std::vector<uint32_t> mapped(nodes.size());
    // Each link indexes either the numeric graph or the distribution branches, according to its resolved type.
    for (uint32_t i = 0; i < nodes.size(); ++i) {
        auto &node = nodes[i];
        for (auto &input : node.Inputs)
            if (auto *link = std::get_if<Link>(&input.Source)) link->Node = mapped[link->Node];
        const auto *decl = std::get_if<uint32_t>(&node.Op);
        if (!decl || !mx::Distribution(lib.Declarations[*decl].Outputs.front().Type)) {
            mapped[i] = emit(std::move(node), owners[i]).Node;
            continue;
        }
        mapped[i] = uint32_t(branches.size());
        auto &n = branches.emplace_back(&node, &lib.Declarations[*decl]);
        const auto &name = n.Decl->Node;
        const bool bsdf = n.Decl->Outputs.front().Type == Type::Bsdf;
        const auto op = [&](const char *name, std::vector<ops::Input> inputs, Type type = Type::Color3) {
            return emit({.Op = std::string{name}, .Output = type, .Inputs = std::move(inputs)}, owners[i]);
        };
        if (name == "uniform_edf") n.Color = n.Get("color");
        else if (name == "oren_nayar_diffuse_bsdf") {
            if (n.Get("energy_compensation") != Source{Literal{Type::Boolean, std::vector{0u}}}) return owners[i];
            n.Color = n.Get("color");
            if (!table) n.Color = op("multiply", {{"in1", *n.Color}, {"in2", op("max", {{"in1", n.Get("weight")}}, Type::Float)}});
        } else if (name == "dielectric_bsdf") {
            if (n.Get("scatter_mode") != Source{Literal{Type::String, std::string{"R"}}} || n.Given("thinfilm_thickness")) return owners[i];
        } else if (name != "translucent_bsdf") {
            const bool mix = name == "mix";
            const auto a = n.Child(0), b = name == "multiply" ? NoNode : n.Child(1);
            if (mix && a == b && a != NoNode) {
                branches.pop_back();
                mapped[i] = a;
                continue;
            }
            const Value empty;
            const auto &x = a == NoNode ? empty : branches[a].Color, &y = b == NoNode ? empty : branches[b].Color;
            if (bsdf && table) {
                if (!(x && y) || (name != "add" && !mix)) continue;
                const auto &lhs = branches[a], &rhs = branches[b];
                // Adding two partially covering lobes also adds their coverage.
                if (!mix && lhs.Given("weight")) continue;
                if (lhs.Given("normal") != rhs.Given("normal") || lhs.Get("weight") != rhs.Get("weight") || lhs.Given("roughness") != rhs.Given("roughness")) continue;
                if (!std::holds_alternative<Link>(*x) && !std::holds_alternative<Link>(*y) && !(mix && std::holds_alternative<Link>(n.Get("mix")))) continue;
            }
            if (name == "multiply" && x) {
                auto factor = n.Get("in2");
                if (bsdf) factor = op("clamp", {{"in", factor}}, n.Decl->Inputs[1].Type);
                n.Color = op("multiply", {{"in1", *x}, {"in2", factor}});
            } else if (mix && x != y) {
                const Literal black{Type::Color3, std::vector<uint32_t>(3)};
                n.Color = op("mix", {{"fg", x.value_or(black)}, {"bg", y.value_or(black)}, {"mix", n.Get("mix")}});
            } else if (name == "add" && x && y) n.Color = op("add", {{"in1", *x}, {"in2", *y}});
            else n.Color = x ? x : y;
            if (bsdf && table) {
                n.Node = branches[a].Node;
                n.Decl = branches[a].Decl;
            }
        }
    }

    const auto outputs = std::exchange(graph.Graph.Outputs, {});
    const auto output = [&](Type type, const Source &source) {
        graph.Graph.Outputs.push_back(emit({.Op = std::string{"dot"}, .Output = type, .Inputs = {{"in", source}}}, surface));
    };
    uint32_t root = NoNode, words = 0;
    Value emission;
    for (size_t i = 0; i < sockets.size(); ++i) {
        const auto id = mapped[outputs[i].Node];
        if (!table) {
            if (branches[id].Color) output(Type::Color3, *branches[id].Color);
        } else if (sockets[i] == detail::BsdfSocket) root = id;
        else if (sockets[i] == detail::EdfSocket) emission = branches[id].Color;
        else {
            graph.Graph.Outputs.push_back({id, outputs[i].Output});
            ++words;
        }
    }
    if (!table) return {};

    // Uniform signals address the existing value block. Share defaults and per-hit results across lobes.
    auto &data = *table;
    struct Signal {
        Source Input;
        Type Output;
        uint32_t Offset;
    };
    std::vector<Signal> sources;
    const auto ref = [&](const Value &value, Type type = Type::Float) -> uint32_t {
        if (!value) return InvalidOffset;
        if (const auto *word = std::get_if<ops::Word>(&*value); word && word->Type == type) return word->Offset;
        for (const auto &[source, target, offset] : sources)
            if (target == type && *value == source) return offset;
        uint32_t at;
        if (const auto *literal = std::get_if<Literal>(&*value)) {
            at = SurfaceDefault | uint32_t(data.size());
            data.append_range(std::get<std::vector<uint32_t>>(literal->Value));
        } else {
            at = SurfaceHit | words;
            output(type, *value);
            words += mx::Words(type);
        }
        sources.emplace_back(*value, type, at);
        return at;
    };
    // Only a layer consumes its top's transmission. Evaluate the deeper side of a composite
    // coat first to bound live scalars by the logarithm of its leaf count.
    struct Pass {
        Filter Kind;
        uint32_t Source{}, A{}, B{}, Depth{1};
    };
    constexpr uint32_t Opaque = 0, Clear = 1;
    std::vector<Pass> passes{{Filter::Opaque}, {Filter::Clear}};
    const auto coat = [&](uint32_t id) -> SurfaceFactor {
        if (passes[id].Kind == Filter::Lobe) return {Factor::Coat, passes[id].Source};
        const auto start = uint32_t(data.size());
        data.push_back(0);
        const auto write = [&](this const auto &self, uint32_t i) -> void {
            const auto &[kind, arg, a, b, depth] = passes[i];
            const bool swap = passes[a].Depth < passes[b].Depth;
            if (depth > 1) {
                self(swap ? b : a);
                self(swap ? a : b);
            }
            data.push_back(uint32_t(kind) | (uint32_t(swap) << 8));
            data.push_back(arg);
        };
        write(id);
        data[start] = uint32_t(data.size()) - start - 1;
        return {Factor::Filter, start};
    };

    // Carry the weights on the path to each leaf. Emit only lobes that reach the surface.
    std::vector<SurfaceLobe> lobes;
    std::vector<SurfaceFactor> path;
    const auto visit = [&](this const auto &self, uint32_t id, bool need_pass) -> uint32_t {
        if (id == NoNode) return Clear;
        const auto &n = branches[id];
        const auto &name = n.Decl->Node;
        const auto weighted = [&](uint32_t child, SurfaceFactor factor) {
            path.push_back(factor);
            const auto pass = self(child, need_pass);
            path.pop_back();
            return pass;
        };
        if (name == "multiply") {
            const auto type = n.Decl->Inputs[1].Type;
            return weighted(n.Child(0), {type == Type::Float ? Factor::Scalar : Factor::Color, ref(n.Get("in2"), type)});
        }
        if (name == "mix" || name == "add" || name == "layer") {
            const bool layer = name == "layer", mix = name == "mix";
            const uint32_t w = mix ? ref(n.Get("mix")) : 0;
            const auto a = mix ? weighted(n.Child(0), {Factor::Mix, w}) : self(n.Child(0), layer || need_pass);
            if (layer && a == Opaque) return Opaque;
            const auto b = mix ? weighted(n.Child(1), {Factor::Complement, w}) : layer && a != Clear ? weighted(n.Child(1), coat(a)) :
                                                                                                       self(n.Child(1), need_pass);
            if (!need_pass || (layer && b == Opaque) || (a == Opaque && b == Opaque)) return Opaque;
            if (mix && a == b) return a;
            const auto x = passes[a].Depth, y = passes[b].Depth;
            passes.push_back({layer ? Filter::Layer : mix ? Filter::Mix :
                                                            Filter::Add,
                              w, a, b, std::max(x, y) + (x == y)});
            return uint32_t(passes.size() - 1);
        }
        const bool glossy = name == "dielectric_bsdf";
        const auto kind = glossy ? SurfaceLobeKind::Dielectric : n.Color ? SurfaceLobeKind::Diffuse :
                                                                           SurfaceLobeKind::Translucent;
        lobes.push_back({kind, ref(n.Color ? *n.Color : n.Get(glossy ? "tint" : "color"), Type::Color3), ref(n.Get("weight")), ref(n.Given("normal"), Type::Vector3), glossy ? ref(n.Get("roughness"), Type::Vector2) : ref(n.Given("roughness")), glossy ? ref(n.Get("ior")) : InvalidOffset, ref(n.Given("tangent"), Type::Vector3), ref(n.Given("retroreflective"), Type::Boolean), uint32_t(data.size()), uint32_t(path.size())});
        for (const auto &f : path | std::views::reverse) AppendWords(data, f);
        if (!need_pass || (!glossy && !n.Given("weight"))) return Opaque;
        passes.push_back({Filter::Lobe, uint32_t(lobes.size() - 1)});
        return uint32_t(passes.size() - 1);
    };
    const auto edf = ref(emission, Type::Color3);
    visit(root, false);
    for (const auto &lobe : lobes) AppendWords(data, lobe);
    AppendWords(data, SurfaceHeader{uint32_t(lobes.size()), edf, uint32_t(data.size())});
    return {};
}

// Component-wise operations preserve channel dependencies.
constexpr std::array<std::string_view, 23> ComponentwiseNodes{"add", "subtract", "multiply", "divide", "modulo", "fract", "absval", "sign", "floor", "ceil", "round", "power", "safepower", "sqrt", "exp", "ln", "min", "max", "clamp", "mix", "invert", "smoothstep", "remap"};
// Track component use back to each image's alpha channel.
// Assume all channels for unknown dependencies and image reads outside image nodes.
std::vector<bool> ReadsImageAlpha(const ops::Graph &graph, size_t slots) {
    if (!slots) return {};
    const auto &lib = mx::Libraries();
    constexpr uint32_t All = ~0u, Alpha = 1u << 3u;
    std::vector<std::vector<uint32_t>> taken(graph.Nodes.size());
    const auto take = [&](const ops::Link &link, uint32_t components) {
        auto &outputs = taken[link.Node];
        if (outputs.size() <= link.Output) outputs.resize(link.Output + 1u);
        outputs[link.Output] |= components;
    };
    for (const auto &output : graph.Outputs) take(output, All);
    std::vector<bool> alpha(slots);
    for (auto n = graph.Nodes.size(); n-- > 0;) {
        const auto &outputs = taken[n];
        uint32_t any = 0;
        for (const auto components : outputs) any |= components;
        if (!any) continue;
        const auto &node = graph.Nodes[n];
        const auto *declaration = std::get_if<uint32_t>(&node.Op);
        const auto *d = declaration ? &lib.Declarations[*declaration] : nullptr;
        const std::string_view kind = d ? std::string_view{d->Node} : std::string_view{std::get<std::string>(node.Op)};
        for (const auto &input : node.Inputs) {
            if (const auto *image = std::get_if<ops::Image>(&input.Source)) {
                const bool image_alpha = d && kind == "image" ? mx::Words(d->Outputs.front().Type) == 4u && (any & Alpha) : true;
                alpha[image->Slot] = alpha[image->Slot] || image_alpha;
                continue;
            }
            const auto *link = std::get_if<ops::Link>(&input.Source);
            if (!link) continue;
            const bool same_type = d && std::ranges::any_of(d->Inputs, [&](const mx::Port &port) { return port.Name == input.Name && port.Type == d->Outputs.front().Type; });
            const bool selects = kind == "ifequal" || kind == "ifgreater" || kind == "ifgreatereq";
            uint32_t components = All;
            // Broadcast scalar conversions and preserve component order otherwise.
            if (kind == "dot") components = any;
            else if (const auto type = d ? std::optional{d->Outputs.front().Type} : node.Output; kind == "convert" && type) components = (any & ((1u << mx::Words(*type)) - 1u)) | 1u;
            else if (kind.starts_with("separate")) {
                components = 0u;
                for (uint32_t o = 0; o < outputs.size(); ++o) components |= outputs[o] ? 1u << o : 0u;
            } else if (kind == "extract" && input.Name == "in") {
                const auto index = std::ranges::find(node.Inputs, std::string_view{"index"}, &ops::Input::Name);
                const auto *literal = index != node.Inputs.end() ? std::get_if<ops::Literal>(&index->Source) : nullptr;
                const auto *words = literal ? std::get_if<std::vector<uint32_t>>(&literal->Value) : nullptr;
                if (words && !words->empty()) components = 1u << std::min((*words)[0], 31u);
            } else if (same_type && (selects ? input.Name == "in1" || input.Name == "in2" : std::ranges::contains(ComponentwiseNodes, kind))) {
                components = any;
            }
            take(*link, components);
        }
    }
    return alpha;
}

// Recognize imported UDIM alpha reads with one channel, scale and bias.
// Index tiles by image table slot.
std::optional<std::pair<PatternAlpha, std::vector<PatternAlphaTile>>> TiledAlphaOf(const ops::Graph &graph, std::span<const OpImage> images, ops::Link output) {
    const auto &lib = mx::Libraries();
    const auto node = [&](const ops::Link &link, std::string_view name) -> const ops::Node * {
        const auto &n = graph.Nodes[link.Node];
        const auto *declaration = std::get_if<uint32_t>(&n.Op);
        return declaration && lib.Declarations[*declaration].Name == name && link.Output == 0u ? &n : nullptr;
    };
    const auto link = [&](const ops::Node &n, std::string_view name) {
        const auto *source = SourceOf(n, name);
        return source ? std::get_if<ops::Link>(source) : nullptr;
    };
    const auto word = [&](const ops::Node &n, std::string_view name) -> std::optional<uint32_t> {
        const auto *source = SourceOf(n, name);
        const auto *w = source ? std::get_if<ops::Word>(source) : nullptr;
        return w ? std::optional{w->Offset} : std::nullopt;
    };
    const auto text = [&](const ops::Node &n, std::string_view name) {
        const auto *source = SourceOf(n, name);
        const auto *literal = source ? std::get_if<ops::Literal>(source) : nullptr;
        const auto *value = literal ? std::get_if<std::string>(&literal->Value) : nullptr;
        return value ? std::string_view{*value} : std::string_view{};
    };
    const auto &separate = graph.Nodes[output.Node];
    const auto *separate_declaration = std::get_if<uint32_t>(&separate.Op);
    if (!separate_declaration || lib.Declarations[*separate_declaration].Name != "ND_separate4_color4") return {};
    const auto channel = output.Output;
    const auto *at = link(separate, "in");
    PatternAlpha alpha{.Scale = InvalidOffset, .Bias = InvalidOffset, .Channel = channel};
    if (const auto *add = at ? node(*at, "ND_add_color4") : nullptr; add && word(*add, "in2")) {
        alpha.Bias = *word(*add, "in2") + channel;
        at = link(*add, "in1");
    }
    if (const auto *multiply = at ? node(*at, "ND_multiply_color4") : nullptr; multiply && word(*multiply, "in2")) {
        alpha.Scale = *word(*multiply, "in2") + channel;
        at = link(*multiply, "in1");
    }
    // Require matching tile numbers and coordinates through the final fallback.
    std::vector<PatternAlphaTile> tiles;
    const ops::Link *number = nullptr, *local = nullptr;
    while (at) {
        const auto *test = node(*at, "ND_ifequal_color4");
        if (!test) return {};
        const auto *value = link(*test, "value1"), *read = link(*test, "in1");
        const auto *image = read ? node(*read, "ND_image_color4") : nullptr;
        const auto *file = image ? SourceOf(*image, "file") : nullptr;
        const auto *slot = file ? std::get_if<ops::Image>(file) : nullptr;
        const auto *texcoord = image ? link(*image, "texcoord") : nullptr;
        if (!value || !slot || !texcoord || !word(*test, "value2") || !word(*image, "default") || (number && *number != *value) || (local && *local != *texcoord)) return {};
        number = value;
        local = texcoord;
        const auto wrap = [](std::string_view mode) { return mode == "periodic" ? TextureWrap::Repeat : mode == "mirror" ? TextureWrap::MirroredRepeat :
                                                                                                                           TextureWrap::ClampToEdge; };
        const auto filter = text(*image, "filtertype") == "closest" ? TextureFilter::Nearest : TextureFilter::Linear;
        const TextureSampling sampling{wrap(text(*image, "uaddressmode")), wrap(text(*image, "vaddressmode")), filter, filter, MipFilter::None, images[slot->Slot].Read.Srgb};
        tiles.push_back({*word(*test, "value2"), slot->Slot, PackSampling(sampling), *word(*image, "default") + channel});
        if (const auto fallback = word(*test, "in2")) {
            alpha.Fallback = *fallback + channel;
            at = nullptr;
        } else {
            at = link(*test, "in2");
            if (!at) return {};
        }
    }
    if (tiles.empty()) return {};
    // Tile number = first tile + floor(u) + columns × floor(v).
    const auto *first = node(*number, "ND_add_float");
    const auto *sum = first ? link(*first, "in1") : nullptr;
    const auto *row = sum ? node(*sum, "ND_add_float") : nullptr;
    const auto *u_part = row ? link(*row, "in1") : nullptr, *v_scaled = row ? link(*row, "in2") : nullptr;
    const auto *columns = v_scaled ? node(*v_scaled, "ND_multiply_float") : nullptr;
    const auto *v_part = columns ? link(*columns, "in1") : nullptr;
    if (!first || !word(*first, "in2") || !u_part || !columns || !word(*columns, "in2") || !v_part) return {};
    const auto *difference = node(*local, "ND_subtract_vector2");
    const auto *whole = difference ? link(*difference, "in2") : nullptr;
    const auto *combine = whole ? node(*whole, "ND_combine2_vector2") : nullptr;
    const auto *coordinates = difference ? link(*difference, "in1") : nullptr;
    if (!combine || !coordinates || !link(*combine, "in1") || *link(*combine, "in1") != *u_part || !link(*combine, "in2") || *link(*combine, "in2") != *v_part) return {};
    // Require both components to use the same UV set.
    const auto component = [&](const ops::Link &part) -> std::optional<uint32_t> {
        const auto *floor = node(part, "ND_floor_float");
        const auto *in = floor ? link(*floor, "in") : nullptr;
        const auto *extract = in ? node(*in, "ND_extract_vector2") : nullptr;
        const auto *from = extract ? link(*extract, "in") : nullptr;
        return from && *from == *coordinates ? word(*extract, "index") : std::nullopt;
    };
    const auto *set = node(*coordinates, "ND_texcoord_vector2");
    const auto u = component(*u_part), v = component(*v_part);
    if (!set || !word(*set, "index") || !u || !v) return {};
    alpha.Set = *word(*set, "index");
    alpha.U = *u;
    alpha.V = *v;
    alpha.Columns = *word(*columns, "in2");
    alpha.First = *word(*first, "in2");
    alpha.Tiles = uint32_t(tiles.size());
    return std::pair{alpha, std::move(tiles)};
}

struct CompiledMaterial {
    state::Entity Material;
    CookPlan Plan;
    OpGraph Graph;
    const ops::Compiled *Compiled;
    MaterialProgram Program;
};
// Update derived layouts, faults and programs outside Apply.
// Clear faults and programs when the last Surface input disconnects.
std::optional<CompiledMaterial> CompileMaterial(state::Registry &r, state::Entity material) {
    auto [plan, layout, surface, mismatch, inputs, outputs, sockets] = LinksOf(r, material);
    LayoutOpValues(r, material, plan, layout);
    OpGraph graph;
    std::optional<uint32_t> fault;
    MaterialProgram program{.Inputs = inputs};
    if (mismatch) fault = surface;
    else if (!outputs.empty()) {
        graph = SurfaceGraph(r, plan, layout, outputs, sockets, surface);
        if (inputs & DistributionInputs) fault = LowerDistributions(graph, sockets, surface, &program.Surface);
    }
    for (uint32_t n = 0; n < plan.Nodes.size(); ++n) Drop<NodeError>(r, PathOf(plan, n));
    if (outputs.empty() || fault) {
        if (fault) Keep(r, PathOf(plan, *fault), NodeError{mismatch ? NodeFault::Mismatch : NodeFault::Distribution});
        r.remove<MaterialProgram>(material);
        return {};
    }
    const auto *compiled = graph.Graph.Outputs.empty() ? nullptr : &ops::CompileShared(ops::GetDrivers(r), graph.Graph, ops::Domain::Surface);
    program.Base = graph.Base;
    return CompiledMaterial{material, std::move(plan), std::move(graph), compiled, std::move(program)};
}
void KeepProgram(state::Registry &r, CompiledMaterial &m) {
    auto &kept = m.Program;
    if (m.Compiled && !m.Compiled->Program) {
        KeepFaults(r, m.Plan, m.Graph, m.Compiled->Program.error());
        kept = {};
    } else if (m.Compiled) {
        const auto &program = m.Compiled->Program;
        kept.Program = *m.Compiled->Index;
        kept.Needs = program->Needs;
        for (const auto type : program->Outputs) kept.Words += mx::Words(type);
        const auto alpha = ReadsImageAlpha(m.Graph.Graph, m.Graph.Images.size());
        for (uint32_t i = 0; i < m.Graph.Images.size(); ++i) {
            kept.Images.push_back(m.Graph.Images[i].Read);
            if (alpha[i] && m.Graph.Images[i].Read.ImageEntity != state::Null) kept.AlphaImages.push_back(m.Graph.Images[i].Read.ImageEntity);
        }
        kept.Attributes = program->Attributes;
        constexpr auto Alpha = 1u << uint32_t(PbrInput::Alpha);
        if (kept.Inputs & Alpha) kept.Alpha = TiledAlphaOf(m.Graph.Graph, m.Graph.Images, m.Graph.Graph.Outputs[std::popcount(kept.Inputs & (Alpha - 1))]);
    }
    r.emplace_or_replace<MaterialProgram>(m.Material, std::move(kept));
}
// Link all material programs together before storing programs or faults.
void CompileMaterials(state::Registry &r, std::span<const state::Entity> materials) {
    std::vector<CompiledMaterial> compiled;
    for (const auto material : materials)
        if (auto program = CompileMaterial(r, material)) compiled.push_back(std::move(*program));
    if (std::ranges::any_of(compiled, &CompiledMaterial::Compiled)) ops::LinkCompiled(r, ops::GetDrivers(r));
    for (auto &program : compiled) KeepProgram(r, program);
}

// Append images from the shading registry and named attribute mappings from the drawing registry.
// Store the record count and empty table offset before per-record offsets, with InvalidOffset for undrawn records.
void AppendTables(const state::Registry &materials, const MeshStore &meshes, std::vector<uint32_t> &words, MaterialPattern &pattern, std::span<const ImageRead> images, std::span<const ops::Attribute> attributes, std::span<const uint32_t> drawn) {
    pattern.Program.Images.Offset = uint32_t(words.size());
    for (const auto &image : images) AppendWords(words, DocumentImage(materials, image).Texture);
    if (attributes.empty()) return;
    const auto append = [&](std::span<const OpAttributeRef> table) {
        const auto at = uint32_t(words.size());
        words.append_range(std::span{reinterpret_cast<const uint32_t *>(table.data()), table.size() * sizeof(OpAttributeRef) / sizeof(uint32_t)});
        return at;
    };
    pattern.Program.Attributes.Offset = uint32_t(words.size());
    const uint32_t ids = drawn.empty() ? 0u : drawn.back() + 1u;
    words.push_back(ids);
    words.push_back(0u);
    words.resize(words.size() + ids, InvalidOffset);
    words[pattern.Program.Attributes.Offset + 1u] = append(std::vector<OpAttributeRef>(attributes.size()));
    for (const auto id : drawn) words[pattern.Program.Attributes.Offset + 2u + id] = append(MaterialAttributes(meshes, id, ops::Domain::Surface, attributes));
}

// Return whether the pattern buffer changed and release it when no inputs are computed.
// Resolve named attributes on local meshes even with borrowed shading.
bool WritePatterns(state::Registry &r) {
    auto &patterns = r.Resources.get<MaterialPatterns>();
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto &m = ShadingRegistry(r);
    const auto value_slot = m.Resources.get<const GpuBuffers>().OpValues.Buffer.Slot;
    const auto programs = m.view<const MaterialProgram, const Material>();
    const auto &value = r.Resources.get<const MaterialGraphChanges>().Value;
    // Preserve program-free records for frames using previous shading features.
    if (!patterns.Records && !value && std::ranges::none_of(programs, [&](state::Entity e) { return m.get<const MaterialProgram>(e).Inputs != 0; })) return false;
    const auto count = r.Resources.get<const MaterialRecords>().Count<PBRMaterial>();
    patterns.Count = count;
    patterns.Values.clear();
    patterns.Words = 0u;
    std::vector<uint32_t> drawn;
    if ((value && !value->Program.Attributes.empty()) || std::ranges::any_of(programs, [&](state::Entity e) { return !m.get<const MaterialProgram>(e).Attributes.empty(); })) {
        for (const auto e : r.view<const EvaluatedMesh>())
            if (const auto id = DrawnStoreId(r, e)) drawn.push_back(*id);
        for (const auto e : r.view<const MeshHandle>())
            if (const auto id = DrawnStoreId(r, e)) drawn.push_back(*id);
        SortUnique(drawn);
    }
    constexpr auto stride = sizeof(MaterialPattern) / sizeof(uint32_t);
    std::vector<uint32_t> words;
    words.reserve(count * stride);
    for (uint32_t i = 0; i < count; ++i) AppendWords(words, MaterialPattern{});
    const auto write = [&](state::Entity material, const MaterialProgram &program, uint32_t index) {
        const auto *block = m.try_get<const OpValueBlock>(material);
        MaterialPattern pattern{
            .Program = {.Index = program.Program.value_or(InvalidOffset), .Needs = program.Needs, .Values = {value_slot, (block ? block->Block.Offset : 0u) + program.Base}},
            .Inputs = program.Inputs,
            .Words = program.Words,
        };
        words.append_range(program.Surface);
        AppendTables(m, r.Resources.get<const MeshStore>(), words, pattern, program.Images, program.Attributes, drawn);
        // Use texture slots for ray alpha tiles and omit slots for missing textures.
        if (program.Alpha) {
            const auto &[alpha, tiles] = *program.Alpha;
            pattern.Alpha = uint32_t(words.size());
            AppendWords(words, alpha);
            for (auto tile : tiles) {
                const auto &read = program.Images[tile.Slot];
                tile.Slot = DocumentImage(m, read).Texture.Texture ? m.get<const Image>(read.ImageEntity).Slot : InvalidSlot;
                AppendWords(words, tile);
            }
        }
        std::memcpy(words.data() + index * stride, &pattern, sizeof(pattern));
        if (block) patterns.Values.push_back(block->Block);
        if (!program.Words) return;
        if (!patterns.Words) patterns.CommonNeeds = program.Needs;
        else if (patterns.CommonNeeds != program.Needs) patterns.CommonNeeds = InvalidOffset;
        patterns.Words = std::max(patterns.Words, program.Words);
    };
    for (const auto [material, program, record] : programs.each()) {
        if (program.Inputs && record.Index < count) write(material, program, record.Index);
    }
    if (value) write(value->Material, value->Program, 0u);
    const auto set_slots = [&](std::span<MaterialPattern> records, uint32_t slot) {
        for (auto &pattern : records) {
            pattern.Program.Images.Slot = slot;
            if (pattern.Program.Attributes.Offset) pattern.Program.Attributes.Slot = slot;
        }
    };
    if (patterns.Records) {
        set_slots({reinterpret_cast<MaterialPattern *>(words.data()), count}, patterns.Records->Slot);
        if (std::ranges::equal(std::as_bytes(std::span{words}), patterns.Records->Contents().first(patterns.Records->UsedSize))) return false;
    }
    patterns.Records = std::make_unique<mtl::Buffer>(buffers.Ctx, std::as_bytes(std::span{words}));
    set_slots(patterns.Records->GetMutableSpan<MaterialPattern>({0u, count}), patterns.Records->Slot);
    return true;
}
// Use the source path or the image name for an image without a file.
std::string ImageFile(const state::Registry &r, state::Entity entity) {
    const auto *image = r.valid(entity) ? r.try_get<const Image>(entity) : nullptr;
    if (!image) return {};
    const auto *path = std::get_if<std::string>(&image->Source);
    return path ? project::ResolveAsset(r, *path).string() : image->Name;
}

// Prefer port constants to node literals and return none for omitted inputs.
std::optional<std::vector<uint32_t>> WordValue(const state::Registry &r, const CookPlan &plan, uint32_t n, std::string_view input, mx::Type type) {
    const auto &authored = Authored(r, plan.Nodes[n]);
    const auto &op = authored.get<const Op>(plan.Nodes[n].Entity);
    const auto socket = InputSocket(*DefinitionOf(op.Node), input);
    const auto *constant = socket ? &plan.Inputs[plan.InputFirst[n] + *socket].Constant : nullptr;
    if (constant && *constant) return std::vector<uint32_t>{(*constant)->Words.begin(), (*constant)->Words.begin() + mx::Words(type)};
    if (!op.Literals.contains(input)) return {};
    return std::vector<uint32_t>{std::from_range, LiteralWords(authored, plan.Nodes[n].Entity, input, type)};
}

// Only UV set zero is available on the unit square.
bool ReadsFirstTexcoords(const state::Registry &r, const CookPlan &plan, const OpGraph &graph) {
    const auto &lib = mx::Libraries();
    for (uint32_t i = 0; i < graph.Graph.Nodes.size(); ++i) {
        const auto &node = graph.Graph.Nodes[i];
        const auto *declaration = std::get_if<uint32_t>(&node.Op);
        if ((declaration ? std::string_view{lib.Declarations[*declaration].Node} : std::string_view{std::get<std::string>(node.Op)}) != "texcoord") continue;
        const auto index = std::ranges::find(node.Inputs, "index", &ops::Input::Name);
        if (index == node.Inputs.end()) continue;
        const auto *word = std::get_if<ops::Word>(&index->Source);
        if (!word) return false;
        // Omitted indices use UV set zero.
        const auto value = WordValue(r, plan, graph.Nodes[i], "index", word->Type);
        if (value && (value->empty() || value->front() != 0u)) return false;
    }
    return true;
}
} // namespace

std::string_view SurfaceInputName(PbrInput input, bool open_pbr) { return open_pbr ? OpenPbrInputNames[uint32_t(input)] : detail::SurfaceSockets[uint32_t(input)].Name; }

std::expected<mx::MaterialDocument, std::string> MaterialXOf(const state::Registry &r, state::Entity material, const PBRMaterial &record, MaterialXAuthoring *authoring) {
    const auto &lib = mx::Libraries();
    // MaterialX and USD identifiers permit letters, digits and underscores with a nondigit first.
    const auto name = usd::PrimName(r.get<const Material>(material).Name);
    const auto links = r.all_of<MaterialGraph>(material) ? LinksOf(r, material) : SurfaceLinks{.Surface = NoNode};
    if (links.Mismatch) return std::unexpected{"Incompatible MaterialX surface input"};
    const auto &plan = links.Plan;
    const auto graph = OpGraphOf(r, plan, links.Layout, links.Outputs, FiltersOf(r, plan));
    mx::MaterialDocument document{.Name = name, .Graph = {.Name = "NG_" + name}};
    auto &nodes = document.Graph.Nodes;
    const auto output_type = [&](const mx::NodeOutput &from) { return lib.Declarations[nodes[from.Node].Declaration].Outputs[from.Output].Type; };
    const auto converted = [&](mx::Source source, mx::Type from, mx::Type to, std::string node_name) -> mx::Source {
        if (from == to) return source;
        nodes.push_back({.Name = std::move(node_name), .Declaration = *mx::FindDeclaration(lib, "convert", std::array{mx::TypedInput{"in", from}}, to), .Inputs = {{0u, std::move(source)}}});
        return mx::NodeOutput{uint32_t(nodes.size() - 1u), 0u};
    };
    std::vector<uint32_t> index(graph.Graph.Nodes.size());
    for (uint32_t i = 0; i < graph.Graph.Nodes.size(); ++i) {
        const auto &node = graph.Graph.Nodes[i];
        const auto n = graph.Nodes[i];
        const auto &authored = Authored(r, plan.Nodes[n]);
        const auto &op = authored.get<const Op>(plan.Nodes[n].Entity);
        std::vector<std::tuple<std::string, mx::Source, mx::Type>> sources;
        for (const auto &input : node.Inputs) {
            if (const auto *link = std::get_if<ops::Link>(&input.Source)) {
                const mx::NodeOutput from{index[link->Node], link->Output};
                sources.emplace_back(input.Name, from, output_type(from));
            } else if (const auto *image = std::get_if<ops::Image>(&input.Source)) {
                sources.emplace_back(input.Name, mx::Value{ImageFile(r, graph.Images[image->Slot].Read.ImageEntity)}, mx::Type::Filename);
            } else if (const auto *word = std::get_if<ops::Word>(&input.Source)) {
                // Use declaration defaults for field fallbacks and omitted inputs.
                const auto value = std::ranges::contains(graph.Reads, i, &OpRead::Node) ? std::nullopt : WordValue(r, plan, n, input.Name, word->Type);
                if (value) sources.emplace_back(input.Name, mx::Value{*value}, word->Type);
            } else {
                const auto &literal = std::get<ops::Literal>(input.Source);
                sources.emplace_back(input.Name, literal.Value, literal.Type);
            }
        }
        const auto declaration = [&]() -> std::optional<uint32_t> {
            if (const auto *resolved = std::get_if<uint32_t>(&node.Op)) return *resolved;
            const auto typed = sources | std::views::transform([](const auto &source) { return mx::TypedInput{std::get<0>(source), std::get<2>(source)}; }) | std::ranges::to<std::vector>();
            const auto resolution = ops::Resolve(lib, std::get<std::string>(node.Op), typed, node.Output);
            return resolution ? std::optional{resolution->Declaration} : std::nullopt;
        }();
        if (!declaration) return std::unexpected{std::format("Node '{}' of material '{}' has no MaterialX declaration for its inputs", op.Node, name)};
        const auto &d = lib.Declarations[*declaration];
        mx::GraphNode written{.Name = std::format("{}{}", d.Node, i), .Declaration = *declaration};
        for (auto &[input, source, type] : sources) {
            const auto port = PortOf(d, input);
            const auto to = d.Inputs[port].Type;
            const bool value = to == mx::Type::String || to == mx::Type::Filename;
            written.Inputs.push_back({port, value ? std::move(source) : converted(std::move(source), type, to, std::format("convert{}_{}", i, input))});
        }
        for (const auto &input : node.Inputs) {
            const auto *image = std::get_if<ops::Image>(&input.Source);
            if (image && graph.Images[image->Slot].Read.Srgb) std::ranges::find(written.Inputs, PortOf(d, input.Name), &mx::GraphInput::Input)->ColorSpace = mx::SrgbTexture;
        }
        index[i] = uint32_t(nodes.size());
        if (authoring) {
            if (const auto *kept = authored.try_get<const usd::KeptPrims>(plan.Nodes[n].Entity)) {
                if (const auto shader = kept->Prims.find(""); shader != kept->Prims.end()) authoring->ShaderMetadata.emplace(index[i], &shader->second);
            }
        }
        nodes.push_back(std::move(written));
    }
    const auto graph_output = [&](std::string_view name, mx::Type type, mx::Source source) {
        document.Outputs.emplace_back(std::string{name}, type);
        document.Graph.Outputs.push_back(std::move(source));
        return uint32_t(document.Graph.Outputs.size() - 1u);
    };
    std::vector<std::optional<uint32_t>> computed(std::size(detail::SurfaceSockets));
    for (size_t o = 0; o < links.Sockets.size(); ++o) {
        const auto socket = links.Sockets[o];
        const auto &from = graph.Graph.Outputs[o];
        const mx::NodeOutput output{index[from.Node], from.Output};
        const std::string input{detail::SurfaceSockets[socket].Name};
        const auto type = SurfaceInputType(socket);
        computed[socket] = graph_output(input, type, converted(output, output_type(output), type, "convert_" + input));
    }
    const auto words = [](auto... values) { return mx::Value{std::vector<uint32_t>{std::bit_cast<uint32_t>(values)...}}; };
    const auto color = [&](vec3 c) { return words(c.x, c.y, c.z); };
    const auto node = [&](std::string_view op, std::vector<std::tuple<std::string_view, mx::Source, mx::Type>> inputs) -> mx::NodeOutput {
        const auto typed = inputs | std::views::transform([](const auto &input) { return mx::TypedInput{std::get<0>(input), std::get<2>(input)}; }) | std::ranges::to<std::vector>();
        const auto declaration = ops::Resolve(lib, op, typed)->Declaration;
        mx::GraphNode written{.Name = std::format("{}_{}", op, nodes.size()), .Declaration = declaration};
        for (auto &[input, source, _] : inputs) written.Inputs.push_back({PortOf(lib.Declarations[declaration], input), std::move(source)});
        nodes.push_back(std::move(written));
        return {uint32_t(nodes.size() - 1u), 0u};
    };
    std::vector<ChannelTarget> keyed;
    if (const auto *clips = r.try_get<const AnimationClips>(material)) {
        for (const auto &clip : clips->Clips) {
            for (const auto &channel : clip.Channels) {
                if (channel.Target.Component == animation::StoreOf<PBRMaterial>()) keyed.push_back(channel.Target);
            }
        }
    }
    std::map<const TextureInfo *, mx::NodeOutput> channel_samples;
    // Preserve sample type, channel and address modes.
    const auto sample = [&](const TextureInfo &texture, mx::Type type, std::optional<uint32_t> channel = {}, std::optional<mx::NodeOutput> *rotation = nullptr) -> mx::Source {
        const auto extract = [&](mx::NodeOutput from) { return node("extract", {{"in", from, mx::Type::Color4}, {"index", words(*channel), mx::Type::Integer}}); };
        if (channel) {
            if (const auto sample = channel_samples.find(&texture); sample != channel_samples.end()) return extract(sample->second);
        }
        const auto entity = ImageAt(r, texture.Slot);
        const auto targets = animation::TextureTransformTargets(record, texture);
        const bool transform_keyed = std::ranges::any_of(keyed, [&](const ChannelTarget &target) {
            return targets.front().Offset <= target.Offset && target.Offset <= targets.back().Offset;
        });
        std::array<uint32_t, 3> transform_nodes{};
        const auto graph = ops::TextureGraph(lib, texture, channel ? mx::Type::Color4 : type, {}, transform_keyed, &transform_nodes);
        const auto first = uint32_t(nodes.size());
        if (rotation && (texture.UvRotation != 0.f || std::ranges::contains(keyed, targets.back()))) *rotation = mx::NodeOutput{first + transform_nodes.back(), 0u};
        for (const auto &graph_node : graph.Nodes) {
            const auto declaration = std::get<uint32_t>(graph_node.Op);
            const auto &d = lib.Declarations[declaration];
            mx::GraphNode written{.Name = std::format("{}_{}", d.Node, nodes.size()), .Declaration = declaration};
            for (const auto &input : graph_node.Inputs) {
                const bool srgb = std::holds_alternative<ops::Image>(input.Source) && (texture.Sampling & SamplingSrgb) != 0u;
                written.Inputs.push_back({PortOf(d, input.Name), std::visit(overloaded{
                                                                                [&](const ops::Literal &l) -> mx::Source { return l.Value; },
                                                                                [&](const ops::Link &l) -> mx::Source { return mx::NodeOutput{first + l.Node, l.Output}; },
                                                                                [&](const ops::Image &) -> mx::Source { return mx::Value{ImageFile(r, entity)}; },
                                                                                [&](const ops::Word &) -> mx::Source { std::unreachable(); },
                                                                            },
                                                                            input.Source),
                                          std::string{srgb ? mx::SrgbTexture : std::string_view{}}});
            }
            // Emit filter extensions only for deviations from filtertype.
            if (d.Node == "image") {
                const auto filtertype = std::ranges::find(written.Inputs, PortOf(d, "filtertype"), &mx::GraphInput::Input);
                const auto s = UnpackSampling(texture.Sampling);
                if (ops::FiltertypeFilters(filtertype == written.Inputs.end() ? "linear" : std::get<std::string>(std::get<mx::Value>(filtertype->Source))) != std::tuple{s.MagFilter, s.MinFilter, s.Mip}) {
                    for (const auto name : {ops::TextureFilterNames[uint32_t(s.MagFilter)], ops::TextureFilterNames[uint32_t(s.MinFilter)], ops::MipFilterNames[uint32_t(s.Mip)]}) {
                        written.Extensions.push_back({uint32_t(written.Extensions.size()), mx::Value{std::string{name}}});
                    }
                }
            }
            nodes.push_back(std::move(written));
        }
        if (authoring && transform_keyed) {
            for (uint32_t i = 0; i < targets.size(); ++i) {
                const auto target = std::ranges::find(keyed, targets[i]);
                if (target == keyed.end()) continue;
                const auto n = first + transform_nodes[i];
                const auto &d = lib.Declarations[nodes[n].Declaration];
                authoring->Channels.push_back({n, uint32_t(PortOf(d, i == 2u ? "in1" : "in2")), *target});
            }
        }
        const mx::NodeOutput output{first + graph.Outputs[0].Node, graph.Outputs[0].Output};
        if (!channel) return output;
        channel_samples.emplace(&texture, output);
        return extract(output);
    };
    const auto scalar = [&](const TextureChannel &texture) { return sample(texture.Texture, mx::Type::Float, uint32_t(texture.Channel)); };
    const auto times = [&](mx::Source source, mx::Type type, mx::Value factor) -> mx::Source { return node("multiply", {{"in1", std::move(source), type}, {"in2", std::move(factor), type}}); };
    // Decode tangent normals to [-1, 1] before scaling the tangent axes.
    const auto normal = [&](const TextureInfo &texture, vec2 scale) -> mx::Source {
        std::optional<mx::NodeOutput> rotation;
        const auto read = sample(texture, mx::Type::Vector3, {}, &rotation);
        const auto unit = node("subtract", {{"in1", node("multiply", {{"in1", read, mx::Type::Vector3}, {"in2", words(2.f), mx::Type::Float}}), mx::Type::Vector3}, {"in2", words(1.f), mx::Type::Float}});
        auto scaled = times(unit, mx::Type::Vector3, words(scale.x, scale.y, 1.f));
        if (rotation) scaled = node("rotate3d", {{"in", std::move(scaled), mx::Type::Vector3}, {"amount", *rotation, mx::Type::Float}, {"axis", words(0.f, 0.f, 1.f), mx::Type::Vector3}});
        return scaled;
    };
    // Prefer graph outputs, then scaled texture samples, then material values.
    const auto input = [&](std::string_view name, mx::Type type, mx::Value value) {
        if (!std::holds_alternative<std::string>(value) || !std::get<std::string>(value).empty()) document.Surface.push_back({.Name = std::string{name}, .Type = type, .Source = std::move(value)});
    };
    // Encode a signed tangent normal for the standard MaterialX normalmap input.
    const auto normalmap = [&](std::string_view name, mx::Source tangent) -> mx::NodeOutput {
        const auto scaled = node("multiply", {{"in1", std::move(tangent), mx::Type::Vector3}, {"in2", words(0.5f), mx::Type::Float}});
        const auto encoded = node("add", {{"in1", scaled, mx::Type::Vector3}, {"in2", words(0.5f), mx::Type::Float}});
        const auto declaration = *mx::FindDeclaration(lib, "normalmap", std::array{mx::TypedInput{"in", mx::Type::Vector3}, mx::TypedInput{"scale", mx::Type::Float}}, mx::Type::Vector3);
        nodes[scaled.Node].Name = std::format("{}_scaled", name);
        nodes[encoded.Node].Name = std::format("{}_encoded", name);
        nodes.push_back({.Name = std::format("{}_map", name), .Declaration = declaration, .Inputs = {{PortOf(lib.Declarations[declaration], "in"), encoded}}});
        return {uint32_t(nodes.size() - 1u), 0u};
    };
    const auto output = [&](std::string_view name, mx::Type type, mx::Source source, bool tangent_normal = false) {
        if (tangent_normal) source = normalmap(name, std::move(source));
        document.Surface.push_back({.Name = std::string{name}, .Type = type, .Source = graph_output(name, type, std::move(source))});
    };
    const auto textured = [](const TextureInfo &texture) { return texture.Slot != InvalidSlot; };
    // Map OpenPbr inputs by meaning and unlit base color and alpha to emission color and opacity.
    const bool unlit = record.Unlit != 0u, open_pbr = !unlit && record.Model == SurfaceModel::OpenPbr;
    if (unlit) document.Shader = "ND_surface_unlit";
    else if (open_pbr) document.Shader = "ND_open_pbr_surface_surfaceshader";
    const auto shader_input = [&](uint32_t s) -> std::string_view {
        if (document.Shader == "ND_surface") return "opacity";
        if (unlit && s == uint32_t(PbrInput::BaseColor)) return "emission_color";
        if (unlit) return s == uint32_t(PbrInput::Alpha) ? "opacity" : "";
        return SurfaceInputName(PbrInput(s), open_pbr);
    };
    const auto surface = [&](PbrInput pbr, mx::Value value, const TextureInfo *texture, auto &&textured_value) {
        const auto s = uint32_t(pbr);
        const auto type = SurfaceInputType(s);
        const auto name = shader_input(s);
        if (name.empty()) return;
        if (computed[s]) {
            const auto index = *computed[s];
            if (type == mx::Type::Vector3) document.Graph.Outputs[index] = normalmap(document.Outputs[index].first, std::move(document.Graph.Outputs[index]));
            document.Surface.push_back({.Name = std::string{name}, .Type = type, .Source = index});
        } else if (texture && textured(*texture)) output(name, type, textured_value(), type == mx::Type::Vector3);
        else input(name, type, std::move(value));
    };
    const auto scaled = [&](PbrInput pbr, float factor, const TextureChannel &texture) {
        surface(pbr, words(factor), &texture.Texture, [&] { return times(scalar(texture), mx::Type::Float, words(factor)); });
    };
    const auto tinted = [&](PbrInput pbr, vec3 factor, const TextureInfo &texture) {
        surface(pbr, color(factor), &texture, [&] { return times(sample(texture, mx::Type::Color3), mx::Type::Color3, color(factor)); });
    };
    const auto extension = [&](std::string_view name, mx::Type type, mx::Value value, bool at_default, const TextureInfo *texture, auto &&textured_value) {
        if (texture && textured(*texture)) {
            document.Extensions.push_back({.Name = std::string{name}, .Type = type, .Source = graph_output(name, type, textured_value())});
        } else if (!at_default) {
            document.Extensions.push_back({.Name = std::string{name}, .Type = type, .Source = std::move(value)});
        }
    };
    const bool distributions = links.Inputs & DistributionInputs;
    if (!distributions) tinted(PbrInput::BaseColor, vec3{record.BaseColorFactor}, record.BaseColorTexture);
    if (distributions) {
        document.Shader = "ND_surface";
        for (const auto s : {detail::BsdfSocket, detail::EdfSocket}) {
            if (computed[s]) document.Surface.push_back({detail::SurfaceSockets[s].Name, SurfaceInputType(s), *computed[s]});
        }
        scaled(PbrInput::Alpha, record.BaseColorFactor.w, record.OpacityTexture);
    } else if (unlit) {
        const bool opaque = record.AlphaMode == MaterialAlphaMode::Opaque;
        const auto alpha = [&] { return times(scalar(record.OpacityTexture), mx::Type::Float, words(record.BaseColorFactor.w)); };
        if (opaque) {
            extension("alpha", mx::Type::Float, words(record.BaseColorFactor.w), record.BaseColorFactor.w == 1.f, &record.OpacityTexture.Texture, alpha);
        } else {
            surface(PbrInput::Alpha, words(record.BaseColorFactor.w), &record.OpacityTexture.Texture, alpha);
            extension("alpha_mode", mx::Type::Integer, words(uint32_t(record.AlphaMode)), false, nullptr, [] { return mx::Source{}; });
        }
        const PBRMaterial defaults;
        extension("alpha_cutoff", mx::Type::Float, words(record.AlphaCutoff), record.AlphaMode != MaterialAlphaMode::Mask && record.AlphaCutoff == defaults.AlphaCutoff, nullptr, [] { return mx::Source{}; });
        extension("metallic", mx::Type::Float, words(record.MetallicFactor), record.MetallicFactor == defaults.MetallicFactor, &record.MetallicTexture.Texture, [&] { return times(scalar(record.MetallicTexture), mx::Type::Float, words(record.MetallicFactor)); });
        extension("roughness", mx::Type::Float, words(record.RoughnessFactor), record.RoughnessFactor == defaults.RoughnessFactor, &record.RoughnessTexture.Texture, [&] { return times(scalar(record.RoughnessTexture), mx::Type::Float, words(record.RoughnessFactor)); });
    } else if (open_pbr) {
        const auto &o = record.OpenPbr;
        input("base_weight", mx::Type::Float, words(o.BaseWeight));
        input("base_diffuse_roughness", mx::Type::Float, words(o.DiffuseRoughness));
        scaled(PbrInput::Metallic, record.MetallicFactor, record.MetallicTexture);
        scaled(PbrInput::Specular, record.Specular.Factor, record.Specular.Texture);
        tinted(PbrInput::SpecularColor, record.Specular.ColorFactor, record.Specular.ColorTexture);
        scaled(PbrInput::Roughness, record.RoughnessFactor, record.RoughnessTexture);
        surface(PbrInput::Ior, words(record.Ior), nullptr, [] { return mx::Source{}; });
        surface(PbrInput::AnisotropyStrength, words(record.Anisotropy.Strength), nullptr, [] { return mx::Source{}; });
        if (textured(record.Transmission.Texture.Texture)) output("transmission_weight", mx::Type::Float, times(scalar(record.Transmission.Texture), mx::Type::Float, words(record.Transmission.Factor)));
        else input("transmission_weight", mx::Type::Float, words(record.Transmission.Factor));
        input("transmission_color", mx::Type::Color3, color(record.Volume.AttenuationColor));
        input("transmission_depth", mx::Type::Float, words(record.Volume.AttenuationDistance));
        input("transmission_scatter", mx::Type::Color3, color(o.TransmissionScatter));
        input("transmission_scatter_anisotropy", mx::Type::Float, words(o.TransmissionScatterAnisotropy));
        input("transmission_dispersion_scale", mx::Type::Float, words(record.Dispersion));
        input("transmission_dispersion_abbe_number", mx::Type::Float, words(o.DispersionAbbe));
        surface(PbrInput::SubsurfaceWeight, words(o.SubsurfaceWeight), nullptr, [] { return mx::Source{}; });
        surface(PbrInput::SubsurfaceColor, color(o.SubsurfaceColor), nullptr, [] { return mx::Source{}; });
        input("subsurface_radius", mx::Type::Float, words(o.SubsurfaceRadius));
        input("subsurface_radius_scale", mx::Type::Color3, color(o.SubsurfaceRadiusScale));
        input("subsurface_scatter_anisotropy", mx::Type::Float, words(o.SubsurfaceAnisotropy));
        input("fuzz_weight", mx::Type::Float, words(o.FuzzWeight));
        tinted(PbrInput::SheenColor, record.Sheen.ColorFactor, record.Sheen.ColorTexture);
        scaled(PbrInput::SheenRoughness, record.Sheen.RoughnessFactor, record.Sheen.RoughnessTexture);
        scaled(PbrInput::Clearcoat, record.Clearcoat.Factor, record.Clearcoat.Texture);
        surface(PbrInput::CoatColor, color(o.CoatColor), nullptr, [] { return mx::Source{}; });
        scaled(PbrInput::ClearcoatRoughness, record.Clearcoat.RoughnessFactor, record.Clearcoat.RoughnessTexture);
        input("coat_roughness_anisotropy", mx::Type::Float, words(o.CoatAnisotropy));
        input("coat_ior", mx::Type::Float, words(o.CoatIor));
        input("coat_darkening", mx::Type::Float, words(o.CoatDarkening));
        scaled(PbrInput::Iridescence, record.Iridescence.Factor, record.Iridescence.Texture);
        surface(PbrInput::IridescenceThickness, words(record.Iridescence.ThicknessMaximum), nullptr, [] { return mx::Source{}; });
        input("thin_film_ior", mx::Type::Float, words(record.Iridescence.Ior));
        input("emission_luminance", mx::Type::Float, words(record.EmissiveStrength));
        tinted(PbrInput::Emissive, record.EmissiveFactor, record.EmissiveTexture);
        const auto *opacity = record.AlphaMode == MaterialAlphaMode::Opaque ? nullptr : &record.OpacityTexture.Texture;
        surface(PbrInput::Alpha, words(record.BaseColorFactor.w), opacity, [&] { return times(scalar(record.OpacityTexture), mx::Type::Float, words(record.BaseColorFactor.w)); });
        input("geometry_thin_walled", mx::Type::Boolean, mx::Value{std::vector<uint32_t>{record.Volume.ThicknessFactor == 0.f ? 1u : 0u}});
        surface(PbrInput::Normal, mx::Value{std::string{}}, &record.NormalTexture, [&] { return normal(record.NormalTexture, record.NormalScale); });
        surface(PbrInput::ClearcoatNormal, mx::Value{std::string{}}, &record.Clearcoat.NormalTexture, [&] { return normal(record.Clearcoat.NormalTexture, record.Clearcoat.NormalScale); });
    } else {
        scaled(PbrInput::Metallic, record.MetallicFactor, record.MetallicTexture);
        scaled(PbrInput::Roughness, record.RoughnessFactor, record.RoughnessTexture);
        surface(PbrInput::Normal, mx::Value{std::string{}}, &record.NormalTexture, [&] { return normal(record.NormalTexture, record.NormalScale); });
        // Occlusion = 1 + strength × (sample − 1).
        surface(PbrInput::Occlusion, mx::Value{std::string{}}, &record.OcclusionTexture.Texture, [&] {
            const auto less = node("subtract", {{"in1", scalar(record.OcclusionTexture), mx::Type::Float}, {"in2", words(1.f), mx::Type::Float}});
            return node("add", {{"in1", times(less, mx::Type::Float, words(record.OcclusionStrength)), mx::Type::Float}, {"in2", words(1.f), mx::Type::Float}});
        });
        if (textured(record.Transmission.Texture.Texture)) output("transmission", mx::Type::Float, times(scalar(record.Transmission.Texture), mx::Type::Float, words(record.Transmission.Factor)));
        else input("transmission", mx::Type::Float, words(record.Transmission.Factor));
        scaled(PbrInput::Specular, record.Specular.Factor, record.Specular.Texture);
        tinted(PbrInput::SpecularColor, record.Specular.ColorFactor, record.Specular.ColorTexture);
        surface(PbrInput::Ior, words(record.Ior), nullptr, [] { return mx::Source{}; });
        // Preserve opacity textures even in opaque mode because alpha mode determines coverage.
        surface(PbrInput::Alpha, words(record.BaseColorFactor.w), &record.OpacityTexture.Texture, [&] { return times(scalar(record.OpacityTexture), mx::Type::Float, words(record.BaseColorFactor.w)); });
        input("alpha_mode", mx::Type::Integer, mx::Value{std::vector<uint32_t>{uint32_t(record.AlphaMode)}});
        input("alpha_cutoff", mx::Type::Float, words(record.AlphaCutoff));
        scaled(PbrInput::Iridescence, record.Iridescence.Factor, record.Iridescence.Texture);
        input("iridescence_ior", mx::Type::Float, words(record.Iridescence.Ior));
        // The thickness texture maps from the minimum thickness to the maximum.
        surface(PbrInput::IridescenceThickness, words(record.Iridescence.ThicknessMaximum), &record.Iridescence.ThicknessTexture.Texture, [&] {
            const auto range = times(scalar(record.Iridescence.ThicknessTexture), mx::Type::Float, words(record.Iridescence.ThicknessMaximum - record.Iridescence.ThicknessMinimum));
            return node("add", {{"in1", range, mx::Type::Float}, {"in2", words(record.Iridescence.ThicknessMinimum), mx::Type::Float}});
        });
        tinted(PbrInput::SheenColor, record.Sheen.ColorFactor, record.Sheen.ColorTexture);
        scaled(PbrInput::SheenRoughness, record.Sheen.RoughnessFactor, record.Sheen.RoughnessTexture);
        scaled(PbrInput::Clearcoat, record.Clearcoat.Factor, record.Clearcoat.Texture);
        scaled(PbrInput::ClearcoatRoughness, record.Clearcoat.RoughnessFactor, record.Clearcoat.RoughnessTexture);
        surface(PbrInput::ClearcoatNormal, mx::Value{std::string{}}, &record.Clearcoat.NormalTexture, [&] { return normal(record.Clearcoat.NormalTexture, record.Clearcoat.NormalScale); });
        tinted(PbrInput::Emissive, record.EmissiveFactor, record.EmissiveTexture);
        input("emissive_strength", mx::Type::Float, words(record.EmissiveStrength));
        scaled(PbrInput::Thickness, record.Volume.ThicknessFactor, record.Volume.ThicknessTexture);
        // A zero attenuation distance is infinite, which the shader's default gives.
        if (record.Volume.AttenuationDistance > 0.f) input("attenuation_distance", mx::Type::Float, words(record.Volume.AttenuationDistance));
        input("attenuation_color", mx::Type::Color3, color(record.Volume.AttenuationColor));
        // Decode rotated direction from red and green in [0, 1] and strength from blue.
        const auto &anisotropy = record.Anisotropy.Texture;
        surface(PbrInput::AnisotropyStrength, words(record.Anisotropy.Strength), &anisotropy, [&] { return times(sample(anisotropy, mx::Type::Float, 2u), mx::Type::Float, words(record.Anisotropy.Strength)); });
        surface(PbrInput::AnisotropyRotation, words(record.Anisotropy.Rotation), &anisotropy, [&] {
            const auto direction = [&](uint32_t c) { return node("subtract", {{"in1", times(sample(anisotropy, mx::Type::Float, c), mx::Type::Float, words(2.f)), mx::Type::Float}, {"in2", words(1.f), mx::Type::Float}}); };
            const auto angle = node("atan2", {{"iny", direction(1u), mx::Type::Float}, {"inx", direction(0u), mx::Type::Float}});
            return node("add", {{"in1", angle, mx::Type::Float}, {"in2", words(record.Anisotropy.Rotation), mx::Type::Float}});
        });
        // Write nondefault dispersion and diffuse transmission as value or scaled texture extensions.
        const auto &diffuse = record.DiffuseTransmission;
        extension("dispersion", mx::Type::Float, words(record.Dispersion), record.Dispersion == 0.f, nullptr, [] { return mx::Source{}; });
        extension("diffuse_transmission", mx::Type::Float, words(diffuse.Factor), diffuse.Factor == 0.f, &diffuse.Texture.Texture, [&] { return times(scalar(diffuse.Texture), mx::Type::Float, words(diffuse.Factor)); });
        extension("diffuse_transmission_color", mx::Type::Color3, color(diffuse.ColorFactor), diffuse.ColorFactor == vec3{1}, &diffuse.ColorTexture, [&] { return times(sample(diffuse.ColorTexture, mx::Type::Color3), mx::Type::Color3, color(diffuse.ColorFactor)); });
    }
    // Use explicit primvar names for nonstandard UV set names.
    if (const auto *sets = r.try_get<const MaterialUvSets>(material)) {
        const auto by_name = *mx::FindDeclaration(lib, "geompropvalue", std::array{mx::TypedInput{"geomprop", mx::Type::String}}, mx::Type::Vector2);
        for (auto &written : nodes) {
            const auto &d = lib.Declarations[written.Declaration];
            if (d.Node != "texcoord") continue;
            const auto index = std::ranges::find(written.Inputs, PortOf(d, "index"), &mx::GraphInput::Input);
            const auto *value = index == written.Inputs.end() ? nullptr : std::get_if<mx::Value>(&index->Source);
            if (index != written.Inputs.end() && !value) continue;
            const auto set = value ? std::get<std::vector<uint32_t>>(*value).front() : 0u;
            if (set >= sets->Names.size() || sets->Names[set] == UvSetName(set)) continue;
            written = {.Name = std::move(written.Name), .Declaration = by_name, .Inputs = {{PortOf(lib.Declarations[by_name], "geomprop"), mx::Value{sets->Names[set]}}}};
        }
    }
    return document;
}

std::expected<std::string, std::string> WriteMaterialX(const state::Registry &r, state::Entity material) {
    const auto document = MaterialXOf(r, material, r.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>()[r.get<const Material>(material).Index]);
    if (!document) return std::unexpected{document.error()};
    const auto &lib = mx::Libraries();
    const auto declarations = document->Graph.Nodes | std::views::transform(&mx::GraphNode::Declaration) | std::ranges::to<std::vector>();
    const auto definitions = mx::OwnDefinitions(lib, declarations);
    if (!definitions) return std::unexpected{std::format("Material '{}': {}", document->Name, definitions.error())};
    return mx::WriteMaterial(lib, *document, *definitions);
}

MaterialBake BakeMaterialInputs(state::Registry &r, uint32_t size, std::string_view surface_format, std::string_view exported) {
    MaterialBake bake;
    if (r.view<const MaterialProgram>().empty()) return bake;
    auto &meshes = r.Resources.get<MeshStore>();
    auto &buffers = r.Resources.get<GpuBuffers>();
    auto &drivers = ops::GetDrivers(r);
    const auto materials = MaterialsByIndex(r);
    const auto frame = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
    const float time = animation::FrameSeconds(r, frame);
    const auto bake_input = [&](uint16_t socket, uint32_t extent, const OpGraph &graph, state::Entity mesh, auto &&record) {
        const auto components = mx::Words(SurfaceInputType(socket));
        const auto stride = ops::TexelStride(components);
        const mtl::Buffer output{buffers.Ctx, uint64_t(extent) * extent * stride * sizeof(float), mtl::BufferLifetime::Workspace};
        const auto images = graph.Images | std::views::transform([&](const OpImage &image) { return DocumentImage(r, image.Read).Texture; }) | std::ranges::to<std::vector>();
        mtl::ComputeChain chain{meshes.BufferContext()};
        record(chain, images, output.Slot);
        chain.Submit();
        const auto texels = output.GetSpan<float>({0u, extent * extent * stride});
        BakedInput input{.Input = PbrInput(socket), .Mesh = mesh, .Width = extent, .Height = extent, .Components = components};
        input.Texels.reserve(size_t(extent) * extent * components);
        for (uint32_t t = 0; t < extent * extent; ++t) input.Texels.append_range(texels.subspan(size_t(t) * stride, components));
        return std::make_shared<const BakedInput>(std::move(input));
    };
    struct BakingInput {
        uint16_t Socket;
        OpGraph Graph;
        const ops::Compiled *Square;
        std::shared_ptr<const BakedInput> Shared;
    };
    struct Baking {
        std::vector<BakingInput> Inputs;
        uint32_t Values; // First word in the op value store
    };
    std::map<state::Entity, Baking> bakings;
    const auto compile = [&](state::Entity material) {
        const auto [held, added] = bakings.try_emplace(material);
        if (!added) return;
        auto &baking = held->second;
        const auto [plan, layout, surface, mismatch, inputs, outputs, sockets] = LinksOf(r, material);
        const auto *block = r.try_get<const OpValueBlock>(material);
        baking.Values = block ? block->Block.Offset : 0u;
        for (size_t o = 0; o < outputs.size(); ++o) {
            // Flat surfaces omit subsurface weight, subsurface color, coat color and varying IOR.
            if (const auto input = PbrInput(sockets[o]); input == PbrInput::SubsurfaceWeight || input == PbrInput::SubsurfaceColor || input == PbrInput::CoatColor || input == PbrInput::Ior) {
                bake.Unbaked.push_back(std::format("Material '{}' computes its {}, which {} does not hold, so {} without it", r.get<const Material>(material).Name, detail::SurfaceSockets[sockets[o]].Name, surface_format, exported));
                continue;
            }
            auto graph = SurfaceGraph(r, plan, layout, std::span{outputs}.subspan(o, 1u), std::span{sockets}.subspan(o, 1u), surface);
            auto socket = sockets[o];
            // Flat fallbacks can carry the diffuse and emission colors of the same distribution graph.
            if (socket >= detail::BsdfSocket) {
                if (LowerDistributions(graph, std::span{sockets}.subspan(o, 1u), surface) || graph.Graph.Outputs.empty()) continue;
                socket = uint16_t(socket == detail::BsdfSocket ? PbrInput::BaseColor : PbrInput::Emissive);
            }
            const auto &compiled = ops::CompileShared(drivers, graph.Graph, ops::Domain::Texel);
            if (!compiled.Program) {
                const auto input = detail::SurfaceSockets[sockets[o]].Name;
                bake.Unbaked.push_back(std::format("Material '{}' computes its {} from a node that does not evaluate on texels, so the {} exports as the material's value", r.get<const Material>(material).Name, input, input));
                continue;
            }
            // Bake once over the unit square for inputs depending only on UV set zero.
            constexpr uint32_t MeshFields = OpNeedsPosition | OpNeedsNormal | OpNeedsTangent | OpNeedsColor | OpNeedsIndex;
            const bool independent = !(compiled.Program->Needs & MeshFields) && compiled.Program->Attributes.empty() && ReadsFirstTexcoords(r, plan, graph);
            const auto *square = independent ? &ops::CompileShared(drivers, graph.Graph, ops::Domain::Uv) : nullptr;
            baking.Inputs.push_back({socket, std::move(graph), square, {}});
        }
        const auto computed = baking.Inputs | std::views::transform([](const BakingInput &input) { return PbrInput(input.Socket); }) | std::ranges::to<std::vector>();
        if (auto conflict = gltf::BakeConflict(r, material, computed)) {
            bake.Unbaked.push_back(std::format("{}, so the material exports with its values", *conflict));
            baking.Inputs.clear();
        }
    };
    std::vector<state::Entity> mesh_entities{std::from_range, r.view<const EvaluatedMesh>()};
    for (const auto [_, owned] : r.view<const GraphOwnedMesh>().each()) {
        if (r.valid(owned.MeshEntity)) mesh_entities.push_back(owned.MeshEntity);
    }
    SortUnique(mesh_entities);
    // Visit (mesh, record ID, material) for each computed material used by triangles.
    const auto each_drawn = [&](auto &&visit) {
        for (const auto mesh_entity : mesh_entities) {
            const auto id = GetMesh(r, mesh_entity).GetStoreId();
            const auto &record = meshes.Get(id);
            if (!record.TriangleCount) continue;
            std::vector<uint32_t> indices{std::from_range, meshes.Arenas().PrimitiveMaterials.Get(record.PrimitiveMaterials)};
            SortUnique(indices);
            for (const auto index : indices) {
                const auto material = index < materials.size() ? materials[index] : state::Null;
                const auto *program = material != state::Null ? r.try_get<const MaterialProgram>(material) : nullptr;
                if (program && program->Inputs) visit(mesh_entity, id, material);
            }
        }
    };
    each_drawn([&](state::Entity, uint32_t, state::Entity material) { compile(material); });
    ops::LinkCompiled(r, drivers);
    for (auto &[material, baking] : bakings) {
        for (auto &input : baking.Inputs) {
            if (!input.Square || !input.Square->Program) continue;
            // USD can store a uniform color directly, including on geometry without UVs.
            const auto channel = PbrInput(input.Socket);
            const bool color = channel == PbrInput::BaseColor || channel == PbrInput::Emissive;
            const uint32_t extent = color && surface_format == "UsdPreviewSurface" && !input.Square->Program->Needs ? 1u : size;
            input.Shared = bake_input(input.Socket, extent, input.Graph, state::Null, [&](auto &chain, const auto &images, auto output) {
                ops::RecordGrid(chain, drivers, *input.Square, {buffers.OpValues.Buffer.Slot, baking.Values + input.Graph.Base}, images, {extent, extent, 0u}, {output, 0u}, float(frame), time);
            });
        }
    }
    each_drawn([&](state::Entity mesh_entity, uint32_t id, state::Entity material) {
        const auto &baking = bakings.at(material);
        if (baking.Inputs.empty()) return;
        if (!meshes.Get(id).CornerUvs[0].Count && std::ranges::any_of(baking.Inputs, [](const auto &input) { return !input.Shared || input.Shared->Width > 1; })) {
            bake.Unbaked.push_back(std::format("Mesh '{}' has no texture coordinates, so it exports material '{}' with its values", GetName(r, mesh_entity), r.get<const Material>(material).Name));
            return;
        }
        auto &material_baked = bake.Materials.emplace_back(BakedMaterial{.Material = material, .Mesh = mesh_entity});
        for (const auto &input : baking.Inputs) {
            if (input.Shared) {
                material_baked.Inputs.push_back(input.Shared);
                continue;
            }
            const auto &compiled = ops::CompileShared(drivers, input.Graph.Graph, ops::Domain::Texel);
            material_baked.Inputs.push_back(bake_input(input.Socket, size, input.Graph, mesh_entity, [&](auto &chain, const auto &images, auto output) {
                ops::RecordTexels(chain, drivers, meshes, id, compiled, {buffers.OpValues.Buffer.Slot, baking.Values + input.Graph.Base}, MaterialAttributes(meshes, id, ops::Domain::Texel, compiled.Program->Attributes), images, {0u, size, size, size}, {output, 0u}, float(frame), time);
            }));
        }
    });
    return bake;
}

void RegisterMaterialGraphHandlers(state::Registry &r) {
    using state::On;
    r.Resources.emplace<MaterialPatterns>();
    auto &changes = r.Resources.emplace<MaterialGraphChanges>();
    changes.Changed.bind(r)
        .on<MaterialGraph>(On::Create | On::Update | On::Destroy)
        .on<GraphNode>(On::Create | On::Update)
        .on<GraphNodes>(On::Create | On::Update)
        .on<SubgraphNode>(On::Update)
        .on<SubgraphInterface>(On::Create | On::Update)
        .on<NodeInputs>(On::Update)
        .on<Op>(On::Update)
        .on<OpValueBlock>(On::Create | On::Update)
        .on<Material>(On::Create | On::Update | On::Destroy)
        .on<Image>(On::Create | On::Update | On::Destroy);
    changes.Meshes.bind(r).on<MeshGeometryDirty>(On::Create | On::Update).on<EvaluatedMesh>(On::Create | On::Update).on<MeshHandle>(On::Create | On::Update).on<MeshMaterialAssignment>(On::Create | On::Update);
}

void NoteMaterialValues(state::Registry &r) { ++r.Resources.get<MaterialGraphChanges>().Revision; }
void NotePatternImages(state::Registry &r, std::span<const state::Entity> images) {
    auto &changes = r.Resources.get<MaterialGraphChanges>().Changed;
    for (const auto image : images) changes.emplace(image);
}
uint64_t MaterialsRevision(const state::Registry &r) { return r.Resources.get<const MaterialGraphChanges>().Revision; }

void SettleMaterialGraphs(state::Registry &r) {
    auto &all_changes = r.Resources.get<MaterialGraphChanges>();
    auto &changes = all_changes.Changed;
    // Reuse the owner's programs but resolve patterns against local meshes.
    if (!OwnsShading(r)) {
        const auto revision = ShadingRegistry(r).Resources.get<const MaterialGraphChanges>().Revision;
        const bool meshes = !all_changes.Meshes.empty();
        all_changes.Meshes.clear();
        changes.clear();
        if (std::exchange(all_changes.Borrowed, revision) == revision && !meshes) return;
        WritePatterns(r);
        r.Resources.get<RenderChanges>().Materials.emplace(state::Document);
        return;
    }
    // Invalidate named attribute tables on mesh changes.
    const bool attributes = !all_changes.Meshes.empty() && std::ranges::any_of(r.view<const MaterialProgram>(), [&](state::Entity e) { return !r.get<const MaterialProgram>(e).Attributes.empty(); });
    all_changes.Meshes.clear();
    if (!changes.empty() || attributes || AnyChanged(r.Resources.get<const RenderChanges>().Materials)) ++all_changes.Revision;
    if (changes.empty() && !attributes) return;
    std::vector<state::Entity> materials;
    bool patterns = r.Resources.get<const MaterialPatterns>().Records || !r.view<const MaterialProgram>().empty();
    bool subgraphs = false;
    for (const auto e : changes) {
        const auto *node = r.valid(e) ? r.try_get<const GraphNode>(e) : nullptr;
        const auto graph = node ? node->Graph : e;
        subgraphs |= r.valid(graph) && r.all_of<Subgraph>(graph);
        if (r.valid(graph) && r.all_of<MaterialGraph>(graph)) materials.push_back(graph);
        else if (r.valid(e) && r.all_of<MaterialProgram>(e)) r.remove<MaterialProgram>(e);
    }
    // Include all transitive readers of a changed subgraph.
    if (subgraphs) materials.append_range(r.view<const MaterialGraph>());
    SortUnique(materials);
    CompileMaterials(r, materials);
    patterns |= !materials.empty() || attributes;
    changes.clear();
    if (!patterns) return;
    if (WritePatterns(r)) r.Resources.get<RenderChanges>().Materials.emplace(state::Document);
}

void ResetPrograms(state::Registry &r) {
    // Reuse the owner's programs for this epoch.
    if (OwnsShading(r)) {
        std::vector<state::Entity> materials{std::from_range, r.view<const MaterialGraph>()};
        SortUnique(materials);
        CompileMaterials(r, materials);
    }
    if (WritePatterns(r)) r.Resources.get<RenderChanges>().Materials.emplace(state::Document);
}

namespace {
std::optional<std::tuple<CookPlan, OpLayout, uint32_t, uint16_t, mx::Type>> PreviewOutput(const state::Registry &r, state::Entity material, std::span<const state::Entity> path) {
    if (!r.valid(material) || !r.all_of<MaterialGraph>(material)) return {};
    auto plan = Plan(r, material);
    const auto node = IndexOf(plan, path);
    if (node == NoNode || !IsInlineOp(r, plan, node)) return {};
    auto layout = LayoutOf(r, plan);
    const auto socket = uint16_t(DefinitionOf(Authored(r, plan.Nodes[node]).get<const Op>(plan.Nodes[node].Entity).Node)->Inputs);
    const auto type = OutputType(r, plan, layout, node, socket);
    if (!type || mx::Words(*type) == 0u || mx::Words(*type) > 4u) return {};
    return std::tuple{std::move(plan), std::move(layout), node, socket, *type};
}
} // namespace

bool HasPreviewValue(state::Registry &r, state::Entity material, std::span<const state::Entity> path) {
    auto &changes = r.Resources.get<MaterialGraphChanges>();
    if (auto &checked = changes.Checked; !checked || checked->Revision != changes.Revision || checked->Material != material || !std::ranges::equal(checked->Path, path)) {
        checked = {material, {path.begin(), path.end()}, changes.Revision, PreviewOutput(r, material, path).has_value()};
    }
    return changes.Checked->Value;
}

void ShowNodeValue(state::Registry &r, state::Registry &borrower, state::Entity material, std::span<const state::Entity> path) {
    auto &value = borrower.Resources.get<MaterialGraphChanges>().Value;
    value.reset();
    if (const auto output = PreviewOutput(r, material, path)) {
        const auto &[plan, layout, node, socket, type] = *output;
        auto graph = OpGraphOf(r, plan, layout, std::array{std::pair{node, socket}}, FiltersOf(r, plan));
        // MaterialX converts scalars to gray and the first three vector components to RGB.
        using enum mx::Type;
        if (type == Integer || type == Boolean) ConvertOutput(graph, 0u, Float, node);
        if (type == Vector2 || type == Vector4) ConvertOutput(graph, 0u, Vector3, node);
        if (type != Color3) ConvertOutput(graph, 0u, Color3, node);
        auto &drivers = ops::GetDrivers(r);
        const auto &compiled = ops::CompileShared(drivers, graph.Graph, ops::Domain::Surface);
        ops::LinkCompiled(r, drivers);
        if (compiled.Program) {
            value.emplace(material, MaterialProgram{.Program = *compiled.Index, .Needs = compiled.Program->Needs, .Inputs = 1u << uint32_t(PbrInput::BaseColor), .Words = 3u, .Base = graph.Base, .Images = graph.Images | std::views::transform(&OpImage::Read) | std::ranges::to<std::vector>(), .Attributes = compiled.Program->Attributes});
        }
    }
    if (WritePatterns(borrower)) borrower.Resources.get<RenderChanges>().Materials.emplace(state::Document);
}
} // namespace graph
