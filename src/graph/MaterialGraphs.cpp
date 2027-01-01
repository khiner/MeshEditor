#include "graph/MaterialGraphs.h"
#include "File.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "animation/Keying.h"
#include "gltf/GltfScene.h"
#include "graph/MaterialImport.h"
#include "graph/OccurrenceImages.h"
#include "graph/OpNodes.h"
#include "image/ImageEncode.h"
#include "materialx/Flatten.h"
#include "materialx/Surface.h"
#include "mesh/ScratchPasses.h"
#include "ops/Evaluate.h"
#include "ops/TextureGraph.h"
#include "render/GpuBufferOps.h"
#include "render/MaterialComponents.h"
#include "render/MaterialPatterns.h"
#include "render/ObjectGeometry.h"
#include "render/Pipelines.h"
#include "render/RenderChanges.h"
#include "render/RenderStores.h"
#include "render/SurfaceFields.h"
#include "render/Textures.h"
#include "scene/Instance.h"
#include "timeline/Timeline.h"
#include "usd/Kept.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/Viewport.h"

namespace graph {
// Invalidate previews on changes to graphs, material records, textures, mesh attributes or assignments.
struct MaterialGraphChanges {
    state::DirtySet Changed, Meshes;
    uint64_t Revision{};
    using Input = std::pair<state::Entity, uint16_t>;
    std::map<Input, std::vector<uint32_t>> Destinations;
    std::set<Input> Displacement;
    std::vector<Input> Edited;
    std::set<state::Entity> WithImages;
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
struct AttributeSource {
    uint32_t Mesh, Point;
};

// The surface wins, then the closest placement. Nested points are fixed within a drawing node.
auto AttributeRefs(const MeshStore &meshes, uint32_t id, ops::Domain domain, std::span<const AttributeColumn> columns, std::span<const AttributeSource> sources = {}) {
    return columns | std::views::transform([&meshes, id, domain, sources](const AttributeColumn &column) {
               const auto find = [&](uint32_t mesh) {
                   const auto index = meshes.FindAttribute(mesh, column.Name);
                   return index != InvalidOffset && meshes.GetAttribute(index).Type == column.Type ? index : InvalidOffset;
               };
               auto ref = ops::AttributeRef(meshes, domain, find(id));
               if (ref.Values.ValuesSlot != InvalidSlot) return ref;
               for (const auto [mesh, point] : sources) {
                   const auto index = find(mesh);
                   if (index == InvalidOffset) continue;
                   auto values = meshes.AttributeRef(index);
                   if (point == InvalidOffset) return OpAttributeRef{values, OpElement::Placement};
                   values.Offset += point;
                   return OpAttributeRef{values, OpElement::Constant};
               }
               return ref;
           });
}
AttributeColumn ColumnOf(const ops::Attribute &a) { return {a.Name, *ops::StorageOf(a.Type)}; }
constexpr mx::Type SurfaceInputType(uint32_t socket) {
    if (socket == detail::BsdfSocket) return mx::Type::Bsdf;
    if (socket == detail::EdfSocket) return mx::Type::Edf;
    if (socket == detail::VolumeSocket) return mx::Type::VolumeShader;
    return mx::SurfaceInputs[socket].Type;
}
static_assert(detail::BsdfSocket == uint32_t(PbrInput::Count));
struct SurfaceLinks {
    CookPlan Plan;
    OpLayout Layout;
    uint32_t Surface;
    bool Mismatch{};
    uint64_t Inputs{}, Conversions{};
    std::vector<uint32_t> Filters;
    std::vector<std::pair<uint32_t, uint16_t>> Outputs;
    std::vector<uint16_t> Sockets;
    std::optional<std::pair<uint32_t, uint16_t>> Volume{}; // Separate from the inputs of the surface
};
std::vector<uint32_t> FiltersOf(const state::Registry &r, const CookPlan &plan) {
    std::vector<uint32_t> filters;
    for (uint32_t n = 0; n < plan.Nodes.size(); ++n)
        if (IsFilterOp(r, plan, n)) filters.push_back(n);
    return filters;
}
SurfaceLinks LinksOf(const state::Registry &r, state::Entity material) {
    SurfaceLinks links{.Plan = Plan(r, material)};
    const auto &plan = links.Plan;
    links.Layout = LayoutOf(r, plan);
    links.Filters = FiltersOf(r, plan);
    links.Surface = IndexOf(plan, SurfaceNodeOf(r, material));
    for (uint16_t s = 0; links.Surface != NoNode && s < std::size(detail::SurfaceSockets); ++s) {
        const auto &link = plan.Inputs[plan.InputFirst[links.Surface] + s];
        if (link.FromNode == NoNode || !IsInlineOp(r, plan, link.FromNode)) continue;
        const auto type = OutputType(r, plan, links.Layout, link.FromNode, link.FromSocket);
        const auto target = SurfaceInputType(s);
        if ((mx::Distribution(target) || (type && mx::Distribution(*type))) && type != target) links.Mismatch = true;
        if (!type) continue;
        if (s == detail::VolumeSocket) {
            links.Volume.emplace(link.FromNode, link.FromSocket);
            continue;
        }
        if (s == uint16_t(PbrInput::Displacement)) links.Mismatch |= *type != mx::Type::Float && *type != mx::Type::Vector3;
        else if (*type != target) links.Conversions |= uint64_t(1) << s;
        links.Outputs.emplace_back(link.FromNode, link.FromSocket);
        links.Sockets.push_back(s);
        links.Inputs |= uint64_t(1) << s;
    }
    // Opacity and displacement apply to both named models and distribution graphs.
    if (links.Inputs & DistributionInputs) links.Mismatch |= (links.Inputs & ~(DistributionInputs | PbrInputBit(PbrInput::Alpha) | PbrInputBit(PbrInput::Displacement))) != 0;
    return links;
}

ops::Link Emit(OpGraph &graph, ops::Node node, uint32_t owner) {
    graph.Nodes.push_back(owner);
    graph.Graph.Nodes.push_back(std::move(node));
    return {uint32_t(graph.Nodes.size() - 1), 0u};
}
void ConvertOutput(OpGraph &graph, size_t output, mx::Type type, uint32_t node) {
    graph.Graph.Outputs[output] = Emit(graph, {.Op = std::string{"convert"}, .Output = type, .Inputs = {{"in", graph.Graph.Outputs[output]}}}, node);
}
template<class T>
void AppendWords(std::vector<uint32_t> &words, const T &record) {
    words.append_range(std::bit_cast<std::array<uint32_t, sizeof(T) / sizeof(uint32_t)>>(record));
}

const ops::Source *SourceOf(const ops::Node &node, std::string_view name) {
    const auto it = std::ranges::find(node.Inputs, name, &ops::Input::Name);
    return it == node.Inputs.end() ? nullptr : &it->Source;
}
// The source of an input, or its default value.
ops::Source InputOf(const ops::Node &node, const mx::Declaration &decl, std::string_view name) {
    if (const auto *source = SourceOf(node, name)) return *source;
    const auto &port = decl.Inputs[mx::PortOf(decl, name)];
    return ops::Literal{port.Type, port.Default};
}

struct CompiledMaterial {
    state::Entity Material;
    const ops::Compiled *Compiled{}, *Displacement{}, *Volume{};
    MaterialProgram Program;
    struct Boundary {
        std::optional<ops::SurfaceCode> Surface;
        std::vector<ops::Link> Outputs;
    } Optics, Glow;
};
// Take the nodes out of a graph, expand compositional definitions and pass each distribution to `reduce`, which returns the index that later nodes link to. Emit the other nodes.
// The shared numeric compiler instantiates numeric definitions.
std::vector<uint32_t> ExpandDistributions(OpGraph &graph, auto &&reduce) {
    auto nodes = std::exchange(graph.Graph.Nodes, {});
    const auto owners = std::exchange(graph.Nodes, {});
    using Value = std::optional<ops::Source>;
    const auto &lib = mx::Libraries();
    static const auto implementations = [&] {
        std::map<uint32_t, mx::FlatGraph> graphs;
        for (uint32_t i = 0; i < lib.Declarations.size(); ++i)
            if (lib.Declarations[i].Outputs.size() == 1 && mx::Distribution(lib.Declarations[i].Outputs.front().Type) && std::holds_alternative<mx::Graph>(lib.Implementations[i]))
                graphs.emplace(i, mx::Flatten(lib, i));
        return graphs;
    }();
    const auto place = [&](ops::Node node, uint32_t owner) {
        const auto *decl = std::get_if<uint32_t>(&node.Op);
        if (!decl || !mx::Distribution(lib.Declarations[*decl].Outputs.front().Type)) return Emit(graph, std::move(node), owner).Node;
        return reduce(std::move(node), lib.Declarations[*decl], owner);
    };
    std::vector<uint32_t> mapped(nodes.size());
    for (uint32_t i = 0; i < nodes.size(); ++i) {
        auto &node = nodes[i];
        for (auto &input : node.Inputs)
            if (auto *link = std::get_if<ops::Link>(&input.Source)) link->Node = mapped[link->Node];
        const auto *decl = std::get_if<uint32_t>(&node.Op);
        const auto it = decl ? implementations.find(*decl) : implementations.end();
        if (it == implementations.end()) {
            mapped[i] = place(std::move(node), owners[i]);
            continue;
        }
        const auto literal = [](const mx::Port &p, const mx::Value &v) -> Value {
            if (mx::Distribution(p.Type)) return {};
            return ops::Literal{p.Type, v};
        };
        std::vector<Value> args;
        for (const auto &p : lib.Declarations[*decl].Inputs) {
            if (const auto *arg = SourceOf(node, p.Name)) args.emplace_back(*arg);
            else args.push_back(p.DefaultGeomProp ? Value{} : literal(p, p.Default));
        }
        auto result = it->second.template Instantiate<Value>(lib, *decl, args, literal, [&](uint32_t op, const mx::Declaration &d, const auto &in, auto &out) {
            ops::Node n{.Op = op};
            for (size_t j = 0; j < in.size(); ++j)
                if (in[j]) n.Inputs.push_back({d.Inputs[j].Name, *in[j]});
            const auto id = place(std::move(n), owners[i]);
            for (uint32_t j = 0; j < d.Outputs.size(); ++j) out.emplace_back(ops::Link{id, j});
        });
        mapped[i] = std::get<ops::Link>(*result.front()).Node;
    }
    return mapped;
}

// Reduce emission, flat export colors and identical diffuse responses to numeric expressions.
// Keep distinct angular responses in the source graph until the surface walk below.
void LowerDistributions(OpGraph &graph, std::span<const uint16_t> sockets, uint32_t surface, CompiledMaterial *material) {
    using mx::Type;
    using ops::Link;
    using ops::Literal;
    using ops::Source;
    using Value = std::optional<Source>;
    struct Branch {
        ops::Node Node;
        const mx::Declaration *Decl;
        Value Color;
        bool Live{}, Throughput{}, Interior{}, Refract{};
        bool Composite() const { return Decl->Inputs.front().Type == Type::Bsdf; }
        bool VolumeLayer() const { return Decl->Name == "ND_layer_vdf" && Child(1) != NoNode; }
        Value Given(std::string_view name) const {
            if (const auto *source = SourceOf(Node, name)) return *source;
            return {};
        }
        Source Get(std::string_view name) const { return InputOf(Node, *Decl, name); }
        uint32_t Child(uint32_t i) const {
            const auto *source = SourceOf(Node, Decl->Inputs[i].Name);
            return source ? std::get<Link>(*source).Node : NoNode;
        }
    };
    const auto &lib = mx::Libraries();
    std::vector<Branch> branches;
    // Links index the numeric graph or distribution branches according to their resolved type.
    const auto mapped = ExpandDistributions(graph, [&](ops::Node node, const mx::Declaration &decl, uint32_t owner) {
        const auto index = uint32_t(branches.size());
        auto &n = branches.emplace_back(std::move(node), &decl);
        const auto &name = decl.Node;
        const bool bsdf = decl.Outputs.front().Type == Type::Bsdf;
        const auto op = [&](const char *name, std::vector<ops::Input> inputs, Type type = Type::Color3) {
            return Emit(graph, {.Op = std::string{name}, .Output = type, .Inputs = std::move(inputs)}, owner);
        };
        if (name == "uniform_edf") n.Color = n.Get("color");
        else if (name == "generalized_schlick_edf") {
            if (!material && n.Child(3) != NoNode) n.Color = branches[n.Child(3)].Color;
        } else if (name == "oren_nayar_diffuse_bsdf") {
            n.Color = n.Get("color");
            if (!material) n.Color = op("multiply", {{"in1", *n.Color}, {"in2", op("max", {{"in1", n.Get("weight")}}, Type::Float)}});
        } else if (name == "mix" || name == "add" || name == "multiply" || name == "layer") {
            const bool mix = name == "mix";
            const auto a = n.Child(0), b = name == "multiply" ? NoNode : n.Child(1);
            if (mix && a == b && a != NoNode) {
                branches.pop_back();
                return a;
            }
            const Value empty;
            const auto &x = a == NoNode ? empty : branches[a].Color, &y = b == NoNode ? empty : branches[b].Color;
            if (material) {
                if (!bsdf) return index;
                if (!(x && y) || (name != "add" && !mix)) return index;
                const auto &lhs = branches[a], &rhs = branches[b];
                // Adding two partially covering lobes also adds their coverage.
                if (!mix && lhs.Given("weight")) return index;
                if (lhs.Given("energy_compensation") || rhs.Given("energy_compensation")) return index;
                if (lhs.Given("normal") != rhs.Given("normal") || lhs.Get("weight") != rhs.Get("weight") || lhs.Given("roughness") != rhs.Given("roughness")) return index;
                if (!std::holds_alternative<Link>(*x) && !std::holds_alternative<Link>(*y) && !(mix && std::holds_alternative<Link>(n.Get("mix")))) return index;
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
            if (material) {
                n.Node = branches[a].Node;
                n.Decl = branches[a].Decl;
            }
        }
        return index;
    });

    const auto outputs = std::exchange(graph.Graph.Outputs, {});
    const auto output = [&](std::vector<Link> &list, Type type, const Source &source) {
        list.push_back(Emit(graph, {.Op = std::string{"dot"}, .Output = type, .Inputs = {{"in", source}}}, surface));
        return uint32_t(list.size() - 1);
    };
    uint32_t root = NoNode, words = 0;
    uint32_t emission = NoNode;
    for (size_t i = 0; i < sockets.size(); ++i) {
        const auto id = mapped[outputs[i].Node];
        if (!material) {
            if (branches[id].Color) output(graph.Graph.Outputs, Type::Color3, *branches[id].Color);
        } else if (sockets[i] == detail::BsdfSocket) root = id;
        else if (sockets[i] == detail::EdfSocket) emission = id;
        else {
            graph.Graph.Outputs.push_back({id, outputs[i].Output});
            ++words;
        }
    }
    if (!material) return;

    // Uniform signals address the existing value block. Share defaults and per-hit results across lobes.
    auto &program = material->Program;
    auto &data = program.Surface;
    enum class Target { Surface,
                        Optics,
                        Glow };
    struct Signal {
        Source Input;
        Type Target;
        uint32_t Offset{InvalidOffset};
        uint32_t Outputs[3]{InvalidOffset, InvalidOffset, InvalidOffset};
    };
    std::vector<Signal> sources;
    const auto signal = [&](const Source &value, Type type) -> Signal & {
        for (auto &s : sources)
            if (s.Target == type && s.Input == value) return s;
        return sources.emplace_back(value, type);
    };
    const auto ref = [&](const Value &value, Type type = Type::Float) -> uint32_t {
        if (!value) return InvalidOffset;
        // MaterialX constants already live in the editable value block. Reuse them even through a shared node.
        const auto *input = &*value;
        if (const auto *link = std::get_if<Link>(input)) {
            const auto &node = graph.Graph.Nodes[link->Node];
            const auto *decl = std::get_if<uint32_t>(&node.Op);
            if (decl && lib.Declarations[*decl].Node == "constant") input = SourceOf(node, "value");
        }
        if (const auto *word = std::get_if<ops::Word>(input); word && word->Type == type) return word->Offset;
        auto &s = signal(*value, type);
        if (s.Offset != InvalidOffset) return s.Offset;
        if (const auto *literal = std::get_if<Literal>(&*value)) {
            s.Offset = SurfaceDefault | uint32_t(data.size());
            data.append_range(std::get<std::vector<uint32_t>>(literal->Value));
        } else {
            s.Offset = SurfaceHit | words;
            s.Outputs[std::to_underlying(Target::Surface)] = output(graph.Graph.Outputs, type, *value);
            words += mx::Words(type);
        }
        return s.Offset;
    };
    // Match declarations, defaults and shared parameters against the graph compiled at build time.
    const auto specialize = [&] {
        static const auto shape = mx::LayeredBase(lib);
        std::array<Value, 4> args;
        const auto match = [&](this const auto &self, uint32_t id, mx::NodeOutput out) -> bool {
            if (id == NoNode) return false;
            const auto &n = branches[id];
            const auto &node = shape.Nodes[out.Node];
            if (std::get<uint32_t>(n.Node.Op) != node.Declaration) return false;
            for (uint32_t j = 0; j < node.Inputs.size(); ++j) {
                const auto &p = n.Decl->Inputs[j];
                const auto &input = node.Inputs[j];
                if (const auto *child = std::get_if<mx::NodeOutput>(&input)) {
                    if (!self(n.Child(j), *child)) return false;
                } else if (const auto *slot = std::get_if<mx::InterfaceInput>(&input)) {
                    auto &bound = args[slot->Input];
                    const auto value = p.Name == "color" && n.Color ? *n.Color : n.Get(p.Name);
                    if (bound && *bound != value) return false;
                    bound = value;
                } else if (auto value = n.Given(p.Name); value && (p.DefaultGeomProp || *value != Source{Literal{p.Type, p.Default}})) return false;
            }
            return true;
        };
        if (!std::ranges::any_of(shape.Outputs, [&](const auto &out) { return match(root, std::get<mx::NodeOutput>(out)); })) return false;
        const auto &[color, f0, slopes, metallic] = args;
        // Only collapse a vector width when the two axes are structurally identical.
        Value width;
        bool perceptual = false;
        if (auto *v = std::get_if<Literal>(&*slopes)) {
            const auto &xy = std::get<std::vector<uint32_t>>(v->Value);
            if (xy[0] != xy[1]) return false;
            width = Literal{Type::Float, std::vector{xy[0]}};
        } else if (auto *l = std::get_if<Link>(&*slopes)) {
            const auto &node = graph.Graph.Nodes[l->Node];
            const auto *decl = std::get_if<uint32_t>(&node.Op);
            const auto &kind = decl ? lib.Declarations[*decl].Node : std::get<std::string>(node.Op);
            if (kind == "combine2") {
                const auto *x = SourceOf(node, "in1"), *y = SourceOf(node, "in2");
                if (x && y && *x == *y) width = *x;
            } else if (kind == "roughness_anisotropy" && !SourceOf(node, "anisotropy")) {
                if (const auto *rough = SourceOf(node, "roughness")) width = *rough;
                perceptual = true;
            }
        }
        if (!width) return false;
        const SurfaceBase inputs{ref(color, Type::Color3), ref(f0, Type::Color3), ref(metallic), ref(width), uint32_t(perceptual)};
        AppendWords(data, inputs);
        AppendWords(data, SurfaceHeader{0, 0, 0, uint32_t(data.size())});
        program.Inputs = (program.Inputs & ~DistributionInputs) | LayeredInputs;
        return true;
    };
    if (root != NoNode && emission == NoNode && specialize()) return;
    // Only the top of a layer and its dependencies need a forward throughput.
    // Resolve reachability after simplification so a dead branch never allocates hit storage.
    const auto count = branches.size();
    bool medium = false, tinted = false;
    if (root != NoNode) branches[root].Live = true;
    if (emission != NoNode) branches[emission].Live = true;
    for (size_t i = count; i-- > 0;) {
        auto &n = branches[i];
        if (!n.Live) continue;
        // A dielectric film can give the layers below it different weights in each channel.
        tinted |= n.Decl->Name == "ND_multiply_bsdfC" || (n.Throughput && n.Decl->Node == "dielectric_bsdf" && n.Given("thinfilm_thickness"));
        n.Interior |= n.VolumeLayer();
        for (uint32_t j = 0; j < n.Decl->Inputs.size(); ++j) {
            if (!mx::Distribution(n.Decl->Inputs[j].Type)) continue;
            const auto child = n.Child(j);
            if (child == NoNode) continue;
            auto &input = branches[child];
            input.Live = true;
            input.Interior |= n.Interior;
            input.Throughput |= n.Throughput || (j == 0 && n.Decl->Node == "layer");
        }
    }
    struct Leaf {
        uint32_t Node;
        SurfaceLobe Lobe;
        bool BothSides;
    };
    std::vector<Leaf> leaves;
    for (uint32_t i = 0; i < count; ++i) {
        auto &n = branches[i];
        if (!n.Live || n.Decl->Outputs[0].Type != Type::Bsdf || n.Composite()) continue;
        const auto &name = n.Decl->Node;
        using Kind = SurfaceLobeKind;
        const bool dielectric = name == "dielectric_bsdf", schlick = name == "generalized_schlick_bsdf", conductor = name == "conductor_bsdf";
        const bool glossy = dielectric || schlick || conductor;
        const bool sheen = name == "sheen_bsdf", subsurface = name == "subsurface_bsdf";
        const auto choice = [&](const char *input) { return std::get<std::string>(std::get<Literal>(n.Get(input)).Value); };
        const auto kind = dielectric ? Kind::Dielectric : schlick ? Kind::Schlick :
            conductor                                             ? Kind::Conductor :
            sheen                                                 ? (choice("mode") == "zeltner" ? Kind::Fuzz : Kind::Sheen) :
            subsurface                                            ? Kind::Subsurface :
            name == "translucent_bsdf"                            ? Kind::Translucent :
                                                                    Kind::Diffuse;
        const auto scatter = dielectric || schlick ? choice("scatter_mode") : "R";
        if (scatter != "R") {
            n.Refract = true;
            program.Flags |= GraphTransmission;
            if (n.Interior) program.Flags |= GraphMedium;
        }
        if (kind == Kind::Translucent || subsurface) program.Flags |= GraphDiffuseTransmission;
        SurfaceLobe l{
            .Kind = kind,
            .Color = ref(n.Color ? *n.Color : n.Get(dielectric ? "tint" : conductor ? "ior" :
                                                        schlick                     ? "color0" :
                                                                                      "color"),
                         Type::Color3),
            .Weight = ref(n.Get("weight")),
            .Normal = ref(n.Given("normal"), Type::Vector3),
            .Roughness = glossy ? ref(n.Get("roughness"), Type::Vector2) : sheen ? ref(n.Get("roughness")) :
                                                                                   ref(n.Given("roughness")),
            .Ior = dielectric ? ref(n.Get("ior")) : InvalidOffset,
            .Tangent = ref(n.Given("tangent"), Type::Vector3),
            .Retroreflective = ref(n.Given("retroreflective"), Type::Boolean),
            .Compensation = ref(n.Given("energy_compensation"), Type::Boolean),
            .Film = ref(n.Given("thinfilm_thickness")),
            .FilmIor = glossy && n.Given("thinfilm_thickness") ? ref(n.Get("thinfilm_ior")) : InvalidOffset,
            .Extinction = conductor ? ref(n.Get("extinction"), Type::Color3) : InvalidOffset,
            .Color82 = schlick ? ref(n.Get("color82"), Type::Color3) : InvalidOffset,
            .Color90 = schlick ? ref(n.Get("color90"), Type::Color3) : InvalidOffset,
            .Exponent = schlick ? ref(n.Get("exponent")) : InvalidOffset,
            .Transmission = uint32_t(scatter == "T"),
            .Radius = subsurface ? ref(n.Get("radius"), Type::Color3) : InvalidOffset,
            .Anisotropy = subsurface ? ref(n.Get("anisotropy")) : InvalidOffset,
            .Factor = InvalidOffset,
        };
        medium |= subsurface;
        leaves.emplace_back(i, l, scatter == "RT" || subsurface);
    }

    uint32_t radiance = InvalidOffset;
    if (emission != NoNode && branches[emission].Decl->Node == "uniform_edf") {
        const auto color = branches[emission].Get("color");
        radiance = ref(color, Type::Color3);
        output(material->Glow.Outputs, Type::Color3, color);
        branches[emission].Live = false;
        emission = NoNode;
    }
    const bool compose = root != NoNode && branches[root].Composite();
    const bool volume = program.Flags & GraphMedium;
    uint32_t attenuation = InvalidOffset;
    // Lower the same distribution at a surface, a transmitting boundary or a sampled emitter.
    const auto compile = [&](ops::SurfaceCode &op, Target target) {
        const bool boundary = target == Target::Optics, glow = target == Target::Glow;
        auto &list = glow ? material->Glow.Outputs : boundary ? material->Optics.Outputs :
                                                                graph.Graph.Outputs;
        op.FirstLocal = uint32_t(list.size());
        // A signal used both by a lobe and by composition is evaluated once.
        const auto input = [&](const Source &value, const mx::Port &port) {
            if (const auto *literal = std::get_if<Literal>(&value)) return mx::Literal(port, literal->Value);
            auto &s = signal(value, port.Type);
            auto &index = s.Outputs[std::to_underlying(target)];
            if (index == InvalidOffset) index = output(list, port.Type, value);
            return std::format("o{}", index);
        };
        mx::Composition composition(count);
        const auto var = [](uint32_t i) { return std::format("mx{}", i); };
        const bool optical = boundary || volume;
        std::string body;
        for (uint32_t i = 0; i < count; ++i) {
            const auto &n = branches[i];
            if (!n.Live) continue;
            const auto &d = *n.Decl;
            const auto type = d.Outputs[0].Type;
            const bool bsdf = type == Type::Bsdf;
            const bool composite = bsdf && n.Composite();
            if ((boundary && type == Type::Edf) || (glow && type != Type::Edf)) continue;
            const bool transmit = n.Refract && (optical || n.Throughput);
            if (type == Type::Vdf || (bsdf && !composite && !n.Throughput && !transmit)) {
                // Distance-dependent attenuation is applied at the actual boundary.
                body += std::format("    BSDF {}{{}};\n", var(i));
                continue;
            }
            auto &call = composition.Nodes[i];
            call.Decl = &d;
            call.Function = std::get<mx::Native>(lib.Implementations[std::get<uint32_t>(n.Node.Op)]).Function;
            for (uint32_t j = 0; j < d.Inputs.size(); ++j) {
                const auto &port = d.Inputs[j];
                if (mx::Distribution(port.Type)) {
                    const auto child = n.Child(j);
                    call.Inputs.push_back(child == NoNode ? (port.Type == Type::Edf ? "float3(0)" : "BSDF{}") : var(child));
                    if (port.Type == Type::Bsdf && child != NoNode) call.Children.emplace_back(j, child);
                } else if (port.Name == "normal" && !n.Given(port.Name)) call.Inputs.emplace_back("indirect.N");
                else if (port.Name == "tangent" && !n.Given(port.Name)) call.Inputs.emplace_back("float3(0)");
                else call.Inputs.push_back(input(n.Get(port.Name), port));
            }
            body += call.Emit(var(i), transmit);
            if (optical && bsdf && !composite) {
                if (transmit) body += std::format("    {}.response *= 1.f - mx_compute_fresnel(saturate(abs(dot({}, indirect.V))), {});\n", var(i), call.Arg("normal"), call.Fresnel());
                else body += std::format("    {}.response = 0;\n", var(i));
            }
            if ((!composite && bsdf && (d.Node == "sheen_bsdf" || d.Node == "dielectric_bsdf" || d.Node == "generalized_schlick_bsdf")) || d.Node == "generalized_schlick_edf")
                op.Needs = OpNeedsPosition | OpNeedsNormal | OpNeedsView;
        }
        op.Body = "    using namespace pbrlib;\n";
        op.Body += op.Needs ? "    const ClosureData indirect{CLOSURE_TYPE_INDIRECT, {}, p.ViewDirection, normalize(TransformNormal(*p.World, p.Normal))};\n" : "    const ClosureData indirect{CLOSURE_TYPE_INDIRECT};\n";
        if (program.Flags & GraphTransmission) op.Body += "    const ClosureData transmit{CLOSURE_TYPE_TRANSMISSION, {}, indirect.V, indirect.N};\n";
        if (!boundary && emission != NoNode) op.Body += "    const ClosureData emit{CLOSURE_TYPE_EMISSION, {}, indirect.V, indirect.N};\n";
        op.Body += body;
        if (glow) {
            op.Results.emplace_back(Type::Color3, var(emission));
            return;
        }
        if (boundary) op.Results.emplace_back(Type::Color3, var(root) + ".response");
        if (boundary && !volume) return;
        const auto store = [&](std::string value) {
            const auto offset = SurfaceHit | words;
            op.Results.emplace_back(Type::Color3, std::move(value));
            words += 3;
            return offset;
        };
        if (!boundary && emission != NoNode) radiance = store(var(emission));
        if (compose) {
            const auto weights = composition.Weights(root, op.Body);
            if (volume) {
                // A ray segment has one homogeneous interior. At each layer, weight its
                // extinction by the transmitted response reaching it, including shared BSDFs.
                op.Body += "    float3 extinction(0);\n";
                for (uint32_t i = 0; i < count; ++i) {
                    const auto &layer = branches[i];
                    if (!layer.Live || !layer.VolumeLayer()) continue;
                    const auto &v = branches[layer.Child(1)];
                    const auto coefficient = [&](std::string_view name) { return input(v.Get(name), v.Decl->Inputs[mx::PortOf(*v.Decl, name)]); };
                    op.Body += std::format("    extinction += {} * {}.response * max({} + {}, 0.f);\n", weights[i], var(i), coefficient("absorption"), coefficient("scattering"));
                }
                op.Body += std::format("    extinction /= max({}.response, 1.e-8f);\n", var(root));
                if (boundary) {
                    op.Results.emplace_back(Type::Color3, "extinction");
                    return;
                }
                attenuation = store("extinction");
            }
            for (auto &[node, lobe, both] : leaves) {
                if (tinted) lobe.Factor = store(weights[node]);
                else {
                    lobe.Factor = words++;
                    op.Results.emplace_back(Type::Float, weights[node] + ".x");
                }
            }
        }
    };
    if (program.Flags & GraphTransmission) compile(material->Optics.Surface.emplace(), Target::Optics);
    if (emission != NoNode) compile(material->Glow.Surface.emplace(), Target::Glow);
    if (compose || emission != NoNode) compile(graph.Graph.Surface.emplace(), Target::Surface);
    uint32_t lobe_count = uint32_t(leaves.size());
    for (auto &[node, lobe, both] : leaves) {
        AppendWords(data, lobe);
        if (!both) continue;
        lobe.Transmission = 1;
        AppendWords(data, lobe);
        ++lobe_count;
    }
    AppendWords(data, SurfaceHeader{lobe_count, radiance, uint32_t(medium || volume), uint32_t(data.size()), attenuation});
}

// Reduce a volume to the outputs of a VolumeCode program.
void LowerVolume(OpGraph &graph, uint32_t surface) {
    using mx::Type;
    using ops::Source;
    using Parts = std::array<std::optional<Source>, VolumePartCount>;
    const auto &lib = mx::Libraries();
    const auto root = std::exchange(graph.Graph.Outputs, {}).front().Node;
    std::vector<Parts> branches;
    const auto color_op = [&](const char *name, std::vector<ops::Input> inputs, uint32_t owner) { return Emit(graph, {.Op = std::string{name}, .Output = Type::Color3, .Inputs = std::move(inputs)}, owner); };
    const auto gray = [](float value) { return ops::Literal{Type::Color3, std::vector<uint32_t>(3, std::bit_cast<uint32_t>(value))}; };
    const auto at = [](auto &parts, VolumePart part) -> auto & { return parts[size_t(part)]; };
    const auto mapped = ExpandDistributions(graph, [&](const ops::Node &node, const mx::Declaration &d, uint32_t owner) {
        const auto op = [&](const char *name, std::vector<ops::Input> inputs) { return color_op(name, std::move(inputs), owner); };
        const auto get = [&](std::string_view name) { return InputOf(node, d, name); };
        const auto color = [&](std::string_view name) { return op("convert", {{"in", get(name)}}); };
        const auto child = [&](std::string_view name) {
            const auto *source = SourceOf(node, name);
            return source ? branches[std::get<ops::Link>(*source).Node] : Parts{};
        };
        const auto combine = [](const Parts &a, const Parts &b, auto &&join) {
            Parts out;
            for (size_t p = 0; p < out.size(); ++p)
                if (a[p] || b[p]) out[p] = join(a[p], b[p]);
            return out;
        };
        Parts out;
        if (d.Node == "absorption_vdf") at(out, VolumePart::Absorption) = color("absorption");
        else if (d.Node == "anisotropic_vdf") {
            at(out, VolumePart::Absorption) = color("absorption");
            at(out, VolumePart::Scattering) = color("scattering");
            at(out, VolumePart::Phase) = op("multiply", {{"in1", *at(out, VolumePart::Scattering)}, {"in2", color("anisotropy")}});
        } else if (d.Node == "uniform_edf") at(out, VolumePart::Emission) = get("color");
        else if (d.Node == "volume") {
            out = child("vdf");
            at(out, VolumePart::Emission) = child("edf")[size_t(VolumePart::Emission)];
        } else if (d.Node == "dot") out = child("in");
        else if (d.Node == "add") {
            out = combine(child("in1"), child("in2"), [&](const auto &a, const auto &b) -> Source { return a && b ? op("add", {{"in1", *a}, {"in2", *b}}) : a ? *a :
                                                                                                                                                                *b; });
        } else if (d.Node == "multiply") {
            out = child("in1");
            for (auto &value : out)
                if (value) value = op("multiply", {{"in1", *value}, {"in2", get("in2")}});
        } else if (d.Node == "mix") {
            out = combine(child("fg"), child("bg"), [&](const auto &fg, const auto &bg) -> Source { return op("mix", {{"fg", fg.value_or(gray(0.f))}, {"bg", bg.value_or(gray(0.f))}, {"mix", get("mix")}}); });
        } else if (d.Node == "generalized_schlick_edf") {
            // A volume has no normal, so emission keeps the color that faces the viewer.
            if (const auto base = child("base")[size_t(VolumePart::Emission)]) at(out, VolumePart::Emission) = op("multiply", {{"in1", *base}, {"in2", get("color0")}});
        }
        branches.push_back(std::move(out));
        return uint32_t(branches.size() - 1);
    });

    const auto name_of = [&](const ops::Node &node) {
        const auto *name = std::get_if<std::string>(&node.Op);
        return std::string_view{name ? *name : lib.Declarations[std::get<uint32_t>(node.Op)].Node};
    };
    std::vector<bool> varies(graph.Nodes.size());
    for (size_t n = 0; n < varies.size(); ++n) {
        const auto &node = graph.Graph.Nodes[n];
        const auto *decl = std::get_if<uint32_t>(&node.Op);
        varies[n] = name_of(node) == "geompropvalue" || name_of(node) == "position" ||
            std::ranges::any_of(node.Inputs, [&](const auto &input) { const auto *link = std::get_if<ops::Link>(&input.Source); return link && varies[link->Node]; }) ||
            (decl && std::ranges::any_of(lib.Declarations[*decl].Inputs, [&](const auto &port) { return port.DefaultGeomProp && !SourceOf(node, port.Name); }));
    }
    // Return a color with the same value at every voxel that is zero only where the source is zero everywhere, or null.
    const auto gate = [&](this auto &&self, const Source &source) -> std::optional<Source> {
        const auto *link = std::get_if<ops::Link>(&source);
        if (!link || !varies[link->Node]) return color_op("absval", {{"in", color_op("multiply", {{"in1", gray(1.f)}, {"in2", source}}, surface)}}, surface);
        const auto node = graph.Graph.Nodes[link->Node];
        const auto name = name_of(node);
        const auto of = [&](std::string_view input) { const auto *from = SourceOf(node, input); return from ? self(*from) : std::nullopt; };
        if (name == "dot" || name == "convert") return of("in");
        if (name == "divide") return of("in1");
        const bool sum = name == "add" || name == "subtract", blend = name == "mix";
        if (!sum && !blend && name != "multiply") return {};
        const auto a = of(blend ? "fg" : "in1"), b = of(blend ? "bg" : "in2");
        if (a && b) return color_op(name == "multiply" ? "multiply" : "add", {{"in1", *a}, {"in2", *b}}, surface);
        return name != "multiply" ? std::nullopt : a ? a :
                                                       b;
    };
    auto computed = branches[mapped[root]];
    // Emission that adds a grid to a computed color keeps the grid's direct read.
    if (const auto *link = at(computed, VolumePart::Emission) ? std::get_if<ops::Link>(&*at(computed, VolumePart::Emission)) : nullptr; link && name_of(graph.Graph.Nodes[link->Node]) == "add") {
        const auto node = graph.Graph.Nodes[link->Node];
        const auto *first = SourceOf(node, "in1"), *second = SourceOf(node, "in2");
        if (first && second) {
            at(computed, VolumePart::Emission) = *first;
            at(computed, VolumePart::AddedEmission) = *second;
        }
    }
    for (const auto &part : computed) graph.Graph.Outputs.push_back(color_op("dot", {{"in", part.value_or(gray(0.f))}}, surface));
    for (const auto &part : computed) graph.Graph.Outputs.push_back(color_op("dot", {{"in", gate(part.value_or(gray(0.f))).value_or(gray(1.f))}}, surface));
}

// Compile all connected inputs for shading, or just the requested input for baking.
OpGraph SurfaceGraph(const state::Registry &r, const SurfaceLinks &links, CompiledMaterial *material, size_t first = 0) {
    const auto count = material ? links.Sockets.size() : 1u;
    const auto sockets = std::span{links.Sockets}.subspan(first, count);
    auto graph = OpGraphOf(r, links.Plan, links.Layout, std::span{links.Outputs}.subspan(first, count), links.Filters);
    for (size_t i = 0; i < count; ++i)
        if (links.Conversions & (uint64_t(1) << sockets[i])) ConvertOutput(graph, i, SurfaceInputType(sockets[i]), links.Surface);
    if (sockets.back() >= detail::BsdfSocket) LowerDistributions(graph, sockets, links.Surface, material);
    return graph;
}

// Follow one scalar component through the same graph used for the displacement program.
// Unsupported inputs retain the full program and its camera-independent sampling grid.
std::optional<HeightRecipe> HeightOf(const ops::Graph &graph, const MaterialCode &code) {
    using Op = HeightRecipe::Operation;
    if (code.Words != 1 || graph.Outputs.size() != 1 || code.Attributes.size() > 1 || !code.AttributeInputs.empty()) return {};
    auto link = graph.Outputs.front();
    HeightRecipe height;
    bool wave = false, selected = false;
    for (;;) {
        const auto &node = graph.Nodes.at(link.Node);
        const auto *index = std::get_if<uint32_t>(&node.Op);
        if (!index) return {};
        const auto &decl = mx::Libraries().Declarations[*index];
        const auto &name = decl.Node;
        const auto *in = std::get_if<ops::Link>(SourceOf(node, "in"));
        if (name == "separate2" || name == "separate3" || name == "separate4") {
            if (selected || !in) return {};
            selected = true;
            height.Component = link.Output;
            link = *in;
            continue;
        }
        if (link.Output) return {};
        if (name == "add" || name == "subtract" || name == "multiply") {
            const auto *source = std::get_if<ops::Link>(SourceOf(node, "in1"));
            const auto *word = std::get_if<ops::Word>(SourceOf(node, "in2"));
            if (!source || !word || (word->Type != mx::Type::Float && word->Type != decl.Outputs[0].Type)) return {};
            height.Steps.push_back({name == "add" ? Op::Add : name == "subtract" ? Op::Subtract :
                                                                                   Op::Multiply,
                                    word->Offset + (word->Type == mx::Type::Float ? 0u : height.Component)});
            link = *source;
            continue;
        }
        if (name == "sin" || name == "cos") {
            if (wave || !in) return {};
            wave = true;
            height.Steps.push_back({name == "sin" ? Op::Sine : Op::Cosine});
            link = *in;
            continue;
        }
        if (height.Component >= mx::Words(decl.Outputs[0].Type)) return {};
        if (name == "position") {
            if (!code.Attributes.empty() || !selected) return {};
        } else if (name == "image") {
            const auto *file = std::get_if<ops::Image>(SourceOf(node, "file"));
            if (!file || file->Dynamic || file->Tiled || file->Slot >= code.Images.size() || code.Attributes.size() != 1) return {};
            if (const auto *uv = SourceOf(node, "texcoord")) {
                const auto *from = std::get_if<ops::Link>(uv);
                if (!from || from->Output != 0u) return {};
                const auto &coord = graph.Nodes[from->Node];
                const auto *id = std::get_if<uint32_t>(&coord.Op);
                if (!id) return {};
                const auto &source = mx::Libraries().Declarations[*id];
                if (source.Outputs[0].Type != mx::Type::Vector2 || (source.Node != "geompropvalue" && source.Node != "texcoord")) return {};
            }
            const auto text = [&](std::string_view port) {
                const auto value = InputOf(node, decl, port);
                const auto *literal = std::get_if<ops::Literal>(&value);
                return literal ? std::get<std::string>(literal->Value) : std::string{};
            };
            const auto filter = text("filtertype"), u = text("uaddressmode"), v = text("vaddressmode");
            if ((filter != "linear" && filter != "cubic") || u.empty() || v.empty()) return {};
            height.Cubic = filter == "cubic";
            height.Image = file->Slot;
            height.Sampling = PackSampling(ops::ImageSampling(u, v, filter));
        } else if ((name != "geompropvalue" && name != "texcoord") || code.Attributes.size() != 1) return {};
        std::ranges::reverse(height.Steps);
        return height;
    }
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
                const auto *literal = std::get_if<ops::Literal>(SourceOf(node, "index"));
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

// Return the name of coordinates read without a default or an animated name.
std::optional<std::string> DirectCoordinates(const ops::Node *node) {
    const auto *id = node ? std::get_if<uint32_t>(&node->Op) : nullptr;
    if (!id) return {};
    const auto &declaration = mx::Libraries().Declarations[*id];
    if (declaration.Node != "geompropvalue" || declaration.Outputs[0].Type != mx::Type::Vector2 || SourceOf(*node, "default")) return {};
    const auto *name = std::get_if<ops::Literal>(SourceOf(*node, "geomprop"));
    return name && name->Binding == ~0u ? std::optional{std::get<std::string>(name->Value)} : std::nullopt;
}

struct DirectImage {
    PatternAlpha Read;
    std::string Uv{};
};
// Share direct tiled reads between opacity and USD preview export.
std::optional<DirectImage> DirectRead(const ops::Graph &graph, std::span<const OpImage> images, ops::Link output, bool preview = false) {
    const auto declaration = [](const ops::Node *node) -> std::string_view {
        const auto *id = node ? std::get_if<uint32_t>(&node->Op) : nullptr;
        return id ? mx::Libraries().Declarations[*id].Name : std::string_view{};
    };
    const auto linked = [&](const ops::Node &node, std::string_view port) -> const ops::Node * {
        const auto *from = std::get_if<ops::Link>(SourceOf(node, port));
        return from && !from->Output ? &graph.Nodes[from->Node] : nullptr;
    };
    const auto *image = &graph.Nodes[output.Node];
    const auto name = declaration(image);
    if (name == "ND_constant_float") {
        if (const auto *value = std::get_if<ops::Word>(SourceOf(*image, "value"))) return DirectImage{{.Fallback = value->Offset}};
        return {};
    }
    PatternAlpha read{.Scale = InvalidOffset, .Bias = InvalidOffset, .Channel = output.Output};
    if (name == "ND_separate4_color4" || name == "ND_convert_color4_color3") {
        image = linked(*image, "in");
        for (auto [op, offset] : {std::pair{"ND_add_color4", &read.Bias}, {"ND_multiply_color4", &read.Scale}}) {
            if (declaration(image) != op) continue;
            const auto *value = std::get_if<ops::Word>(SourceOf(*image, "in2"));
            if (!value) return {};
            *offset = value->Offset;
            image = linked(*image, "in1");
        }
        if (declaration(image) != "ND_image_color4") return {};
    } else if (name != "ND_image_float" && name != "ND_image_color3" && name != "ND_image_vector3") return {};
    const auto *slot = std::get_if<ops::Image>(SourceOf(*image, "file"));
    const auto *uv = linked(*image, "texcoord");
    if (!slot || slot->Dynamic || (!preview && !slot->Tiled) || (preview && images[slot->Slot].Read.ImageEntity == state::Null)) return {};
    const auto uv_name = DirectCoordinates(uv);
    if (uv ? !uv_name : SourceOf(*image, "texcoord") != nullptr) return {};
    const auto *fallback = std::get_if<ops::Word>(SourceOf(*image, "default"));
    if (!fallback && (!preview || SourceOf(*image, "default"))) return {};
    const auto text = [&](std::string_view port) -> std::string_view {
        const auto *literal = std::get_if<ops::Literal>(SourceOf(*image, port));
        return literal ? std::get<std::string>(literal->Value) : std::string_view{};
    };
    // TiledAlpha supplies the fallback for missing tiles. Filter inside each tile like the material shader.
    // Preserve the authored address modes for USD preview export.
    const auto address = [&](std::string_view port) {
        const auto mode = text(port);
        return !preview && mode == "constant" ? "clamp" : mode;
    };
    read.Fallback = fallback ? fallback->Offset : InvalidOffset;
    read.Image = slot->Slot;
    read.Sampling = PackSampling(ops::ImageSampling(address("uaddressmode"), address("vaddressmode"), text("filtertype"), images[slot->Slot].Read.Srgb));
    return DirectImage{read, uv_name.value_or(UvSetName(0))};
}

// The side of the square that holds every texel of the images a graph reads at its layout's coordinates, each image repeated by its tiling.
// Nothing when anything else in the graph varies over the surface, or when a bake of that side would not sample the centers of an image's texels.
std::optional<uint32_t> ImageDetail(const ops::Graph &graph, std::span<const ImageValue> images, std::span<const uint32_t> values, ops::Link output) {
    static constexpr std::array<std::string_view, 8> Pointwise{"math", "channel", "conditional", "organization", "adjustment", "compositing", "procedural", "colortransform"};
    const auto &lib = mx::Libraries();
    const auto pair = [&](const ops::Node &node, const mx::Port &port) -> std::optional<vec2> {
        const auto of = [](std::span<const uint32_t> words) { return words.size() < 2u ? std::optional<vec2>{} : vec2{std::bit_cast<float>(words[0]), std::bit_cast<float>(words[1])}; };
        const auto *source = SourceOf(node, port.Name);
        if (!source) return of(std::get<std::vector<uint32_t>>(port.Default));
        if (const auto *word = std::get_if<ops::Word>(source)) return of(values.subspan(std::min<size_t>(word->Offset, values.size())));
        const auto *literal = std::get_if<ops::Literal>(source);
        const auto *words = literal ? std::get_if<std::vector<uint32_t>>(&literal->Value) : nullptr;
        return words ? of(*words) : std::nullopt;
    };
    std::vector<bool> seen(graph.Nodes.size());
    std::vector<uint32_t> pending{output.Node};
    float side = 0.f;
    while (!pending.empty()) {
        const auto n = pending.back();
        pending.pop_back();
        if (seen[n]) continue;
        seen[n] = true;
        const auto &node = graph.Nodes[n];
        const auto *id = std::get_if<uint32_t>(&node.Op);
        if (!id) return {};
        const auto &d = lib.Declarations[*id];
        const bool tiled = d.Node == "tiledimage", image = tiled || d.Node == "image";
        if (image) {
            const auto *file = std::get_if<ops::Image>(SourceOf(node, "file"));
            if (!file || file->Tiled || file->Dynamic) return {};
            vec2 repeats{1.f};
            for (const auto &port : d.Inputs) {
                if (!tiled || port.Type != mx::Type::Vector2 || port.Name == "texcoord") continue;
                const auto value = pair(node, port);
                if (!value || (port.Name == "uvoffset" && *value != vec2{0.f})) return {};
                if (port.Name == "uvtiling" || port.Name == "realworldtilesize") repeats *= *value;
                else if (port.Name == "realworldimagesize") repeats /= *value;
            }
            const auto extent = vec2{float(images[file->Slot].Width), float(images[file->Slot].Height)} * repeats;
            for (const float texels : {extent.x, extent.y}) {
                if (!std::isfinite(texels) || texels < 0.f || texels != std::round(texels)) return {};
                side = std::max(side, texels);
            }
        } else if (!std::ranges::contains(Pointwise, d.NodeGroup)) return {};
        for (const auto &port : d.Inputs) {
            const auto *source = SourceOf(node, port.Name);
            const auto *link = source ? std::get_if<ops::Link>(source) : nullptr;
            if (image && port.Name == "texcoord") {
                if (source && !(link && DirectCoordinates(&graph.Nodes[link->Node]))) return {};
            } else if (link) pending.push_back(link->Node);
            else if (!source && port.DefaultGeomProp) return {};
        }
    }
    return side > 1.f ? std::optional{uint32_t(std::min(side, 65536.f))} : std::nullopt;
}

// Clear the faults of plan nodes outside `faulted` and leave the others for Keep, which writes only a changed fault.
// The cook of a material's images keeps their faults.
void DropFaultsExcept(state::Registry &r, const SurfaceLinks &links, std::span<const uint32_t> faulted) {
    for (uint32_t n = 0; n < links.Plan.Nodes.size(); ++n)
        if (!std::ranges::contains(faulted, n) && !HoldsOutputs(links.Layout, n)) Drop<NodeError>(r, PathOf(links.Plan, n));
}
std::vector<MaterialImage> ImagesOf(const CookPlan &plan, std::span<const OpImage> images) {
    return images | std::views::transform([&](const OpImage &image) {
               return image.From == NoNode ? MaterialImage{image} : MaterialImage{image, {std::from_range, PathOf(plan, image.From)}, uint32_t(image.Socket) - InputsOf(plan, image.From)};
           }) |
        std::ranges::to<std::vector>();
}
// Update derived layouts, faults and programs outside Apply.
// Clear faults and programs when the last Surface input disconnects.
std::optional<CompiledMaterial> CompileMaterial(state::Registry &r, state::Entity material, std::vector<std::string> &coverage) {
    auto links = LinksOf(r, material);
    auto &plan = links.Plan;
    LayoutOpValues(r, material, plan, links.Layout);
    auto &with_images = r.Resources.get<MaterialGraphChanges>().WithImages;
    if (std::ranges::any_of(links.Filters, [&](uint32_t n) { return HoldsOutputs(links.Layout, n); })) with_images.insert(material);
    else with_images.erase(material);
    CompiledMaterial m{.Material = material};
    auto &kept = m.Program;
    for (const auto &slot : links.Layout.Slots) {
        const auto source = slot.Source(r, plan);
        if (source.FromNode != state::Null) kept.Bindings.push_back({source.FromNode, source.FromSocket, slot.Kind != OpSlotKind::Literal, false, slot.Offset});
    }
    if ((links.Outputs.empty() && !links.Volume) || links.Mismatch) {
        DropFaultsExcept(r, links, links.Mismatch ? std::span<const uint32_t>{&links.Surface, 1u} : std::span<const uint32_t>{});
        if (links.Mismatch) Keep(r, PathOf(plan, links.Surface), NodeError{NodeFault::Mismatch});
        // Ops that do not reach the surface still hold values.
        if (!kept.Bindings.empty()) return m;
        r.remove<MaterialProgram>(material);
        return {};
    }
    std::vector<uint32_t> faulted;
    const auto compile = [&](OpGraph &source, MaterialCode &code, ops::Domain domain = ops::Domain::Surface) -> const ops::Compiled * {
        // Keep one attribute slot per animated reader, even when two names currently agree.
        for (uint32_t i = 0; i < source.Graph.Nodes.size(); ++i) {
            for (auto &input : source.Graph.Nodes[i].Inputs) {
                if (input.Name != "geomprop") continue;
                const auto &node = plan.Nodes[source.Nodes[i]];
                auto *literal = std::get_if<ops::Literal>(&input.Source);
                if (!literal || node.InBuiltinSubgraph || (!r.all_of<AnimationClips>(node.Entity) && r.get<const Op>(node.Entity).Shared.empty())) continue;
                if (!TextInputOf(r, r.get<const Op>(node.Entity), "geomprop")) continue;
                literal->Binding = i;
                literal->Value = std::string{};
            }
        }
        const auto &compiled = ops::CompileShared(ops::GetDrivers(r), source.Graph, domain);
        if (!compiled.Program) {
            for (const auto &fault : compiled.Program.error()) faulted.push_back(source.Nodes[fault.Node]);
            KeepFaults(r, plan, source, compiled.Program.error());
            return nullptr;
        }
        const auto &program = *compiled.Program;
        code.Base = source.Base;
        code.Needs = program.Needs;
        for (const auto type : program.Outputs) code.Words += mx::Words(type);
        code.Attributes = program.Attributes;
        for (uint32_t i = 0; i < code.Attributes.size(); ++i)
            if (auto slot = code.Attributes[i].Binding; slot != ~0u) code.AttributeInputs.emplace_back(i, plan.Nodes[source.Nodes[slot]].Entity);
        code.Images = ImagesOf(plan, source.Images);
        const auto alpha = ReadsImageAlpha(source.Graph, source.Images.size());
        for (uint32_t i = 0; i < source.Images.size(); ++i) {
            const auto &read = source.Images[i].Read;
            if (alpha[i] && read.ImageEntity != state::Null) kept.AlphaImages.push_back(read.ImageEntity);
        }
        return &compiled;
    };
    constexpr auto displacement = PbrInputBit(PbrInput::Displacement);
    if (links.Inputs & displacement) {
        const auto i = std::popcount(links.Inputs & (displacement - 1u));
        auto field = SurfaceGraph(r, links, nullptr, i);
        field.Graph.ThreadOutput = true;
        MaterialCode code;
        m.Displacement = compile(field, code);
        if (m.Displacement) {
            kept.Height = HeightOf(field.Graph, code);
            kept.Displacement = std::make_unique<MaterialCode>(std::move(code));
            // Only inputs read by the displacement branch require a new geometry sample.
            for (const auto &node : field.Graph.Nodes)
                for (const auto &input : node.Inputs)
                    if (const auto *word = std::get_if<ops::Word>(&input.Source)) {
                        const auto offset = field.Base + word->Offset;
                        const auto binding = std::ranges::lower_bound(kept.Bindings, offset, {}, &MaterialProgram::Binding::Offset);
                        if (binding != kept.Bindings.end() && binding->Offset == offset) binding->Displaced = true;
                    }
        }
        links.Outputs.erase(links.Outputs.begin() + i);
        links.Sockets.erase(links.Sockets.begin() + i);
        links.Inputs &= ~displacement;
    }
    if (links.Volume) {
        auto field = OpGraphOf(r, plan, links.Layout, std::span{&*links.Volume, 1u}, links.Filters);
        VolumeCode code;
        LowerVolume(field, links.Surface);
        m.Volume = compile(field, code, ops::Domain::Voxel);
        if (m.Volume) {
            code.Sums = m.Volume->Program->Sums;
            kept.Volume = std::make_unique<VolumeCode>(std::move(code));
        }
    }
    if (links.Outputs.empty()) {
        DropFaultsExcept(r, links, faulted);
        return m;
    }
    kept.Inputs = links.Inputs;
    auto source = SurfaceGraph(r, links, &m);
    auto &graph = source.Graph;
    const bool shades = !graph.Outputs.empty() || graph.Surface;
    if (shades) m.Compiled = compile(source, kept);
    DropFaultsExcept(r, links, faulted);
    if (shades && !m.Compiled) {
        kept = {.Displacement = std::move(kept.Displacement), .Height = std::move(kept.Height), .Volume = std::move(kept.Volume), .AlphaImages = std::move(kept.AlphaImages), .Bindings = std::move(kept.Bindings)};
        return m;
    }
    // Cutouts are tested on candidates. Evaluate optical properties only on the selected boundary.
    const auto outputs = std::exchange(graph.Outputs, {});
    const auto boundary = [&](uint64_t inputs, CompiledMaterial::Boundary part = {}) -> BoundaryProgram {
        graph.Surface = std::move(part.Surface);
        graph.Outputs = std::move(part.Outputs);
        if (!graph.Surface && graph.Outputs.empty()) {
            for (uint64_t bits = inputs & kept.Inputs; bits; bits &= bits - 1)
                graph.Outputs.push_back(outputs[std::popcount(kept.Inputs & ((bits & -bits) - 1))]);
            if (graph.Outputs.empty()) return {};
        }
        auto program = ops::Compile(mx::Libraries(), graph, ops::Domain::Surface, &kept.Attributes).value();
        coverage.push_back(std::move(program.Source));
        return {uint32_t(coverage.size() - 1), program.Needs};
    };
    constexpr auto opacity = PbrInputBit(PbrInput::Alpha);
    if (kept.Inputs & opacity) {
        if (auto direct = DirectRead(graph, source.Images, outputs[std::popcount(kept.Inputs & (opacity - 1))])) {
            direct->Read.Attribute = uint32_t(std::ranges::find(kept.Attributes, direct->Uv, &ops::Attribute::Name) - kept.Attributes.begin());
            kept.Alpha = direct->Read;
        } else kept.Coverage = boundary(opacity);
    }
    kept.Glow = boundary(PbrInputBit(PbrInput::Emissive), std::move(m.Glow));
    kept.Optics = boundary(OpticalInputs, std::move(m.Optics));
    return m;
}
// Link all material programs together before publishing their indices.
void CompileMaterials(state::Registry &r, std::span<const state::Entity> materials) {
    // Only retain the output records until link time. Release each cook plan and graph as we go.
    std::vector<CompiledMaterial> compiled;
    std::vector<std::string> coverage;
    for (const auto material : materials)
        if (auto program = CompileMaterial(r, material, coverage)) compiled.push_back(std::move(*program));
    if (std::ranges::any_of(compiled, [](const auto &m) { return m.Compiled || m.Displacement || m.Volume; })) ops::LinkCompiled(ops::GetDrivers(r));
    const auto indices = coverage.empty() ? std::vector<uint32_t>{} : GetPipelines(r).Main.Compiler.AddCoverage(coverage);
    for (auto &m : compiled) {
        if (m.Compiled) m.Program.Program = *m.Compiled->Index;
        if (m.Displacement) m.Program.Displacement->Program = *m.Displacement->Index;
        if (m.Volume) m.Program.Volume->Program = *m.Volume->Index;
        for (auto *part : {&m.Program.Coverage, &m.Program.Optics, &m.Program.Glow})
            if (part->Index != InvalidOffset) part->Index = indices[part->Index];
        r.emplace_or_replace<MaterialProgram>(m.Material, std::move(m.Program));
    }
    for (auto material : materials) r.Resources.get<RenderChanges>().Materials.emplace(material);
    auto &changes = r.Resources.get<MaterialGraphChanges>();
    changes.Destinations.clear();
    changes.Displacement.clear();
    for (const auto [_, program, block] : r.view<const MaterialProgram, const OpValueBlock>().each())
        for (const auto &[owner, input, shared, displaced, offset] : program.Bindings) {
            if (shared) changes.Destinations[{owner, input}].push_back(block.Block.Offset + offset);
            if (displaced) changes.Displacement.emplace(owner, input);
        }
}

void ForEachPattern(const state::Registry &r, auto &&visit) {
    const auto count = r.Resources.get<const MaterialPatterns>().Count;
    const auto &value = r.Resources.get<const MaterialGraphChanges>().Value;
    for (const auto [material, program, record] : ShadingRegistry(r).view<const MaterialProgram, const Material>().each()) {
        if (record.Index >= count || (value && !record.Index)) continue;
        if (program.Inputs) visit(material, program, record.Index, program);
        if (program.Displacement) visit(material, *program.Displacement, record.Index + count, program);
    }
    if (value) visit(value->Material, value->Program, 0u, value->Program);
}

bool WritePatterns(state::Registry &r) {
    auto &patterns = r.Resources.get<MaterialPatterns>();
    auto &buffers = r.Resources.get<GpuBuffers>();
    const auto &m = ShadingRegistry(r);
    const auto value_slot = m.Resources.get<const GpuBuffers>().OpValues.Buffer.Slot;
    auto &changes = r.Resources.get<MaterialGraphChanges>();
    changes.Meshes.emplace(state::Document);
    if (&r == &m) r.Resources.get<TextureStore>().FrameInputsDirty = true;
    patterns.Frames.clear();
    // Preserve program-free records for frames using previous shading features.
    const auto programs = m.view<const MaterialProgram, const Material>();
    patterns.AnimatedNames = false;
    patterns.HasDisplacement = std::ranges::any_of(programs, [&](state::Entity e) { return bool(m.get<const MaterialProgram>(e).Displacement); });
    if (!patterns.Records && !changes.Value && !patterns.HasDisplacement && std::ranges::none_of(programs, [&](state::Entity e) { return m.get<const MaterialProgram>(e).Inputs != 0; })) return false;
    const auto count = r.Resources.get<const MaterialRecords>().Count<PBRMaterial>();
    patterns.Count = count;
    patterns.Values.clear();
    if (!patterns.Records) patterns.Records = std::make_unique<mtl::Buffer>(buffers.Ctx, 0);
    auto &records = *patterns.Records;
    std::ranges::fill(records.SetCount<MaterialPattern>(patterns.HasDisplacement ? 2u * count : count), MaterialPattern{});
    const auto append = [&](const auto &v) { records.Update(BytesOf(v), records.UsedSize); };
    ForEachPattern(r, [&](state::Entity material, const MaterialCode &program, uint32_t index, const MaterialProgram &surface) {
        const auto *block = m.try_get<const OpValueBlock>(material);
        MaterialPattern pattern{
            .Program = {.Index = program.Program.value_or(InvalidOffset), .Needs = program.Needs, .Values = {value_slot, (block ? block->Block.Offset : 0u) + program.Base}},
            .Inputs = program.Inputs,
            .Words = program.Words,
        };
        if (index < count) append(surface.Surface);
        pattern.Program.Images = {records.Slot, records.Count<uint32_t>()};
        for (const auto &image : program.Images) {
            if (image.Frame.Owner != state::Null) patterns.Frames[image.Frame].push_back(records.UsedSize);
            append(ImageOf(m, material, image).Texture);
        }
        patterns.AnimatedNames |= !program.AttributeInputs.empty();
        if (index < count) {
            pattern.Optics = surface.Optics;
            pattern.Glow = surface.Glow;
            if (surface.Coverage.Index != InvalidOffset) {
                pattern.Alpha = ProceduralAlpha | surface.Coverage.Index;
                pattern.AlphaNeeds = surface.Coverage.Needs;
            }
            if (surface.Alpha) {
                pattern.Alpha = records.Count<uint32_t>();
                append(*surface.Alpha);
            }
        }
        records.Update(BytesOf(pattern), index * sizeof(MaterialPattern));
        if (block && (index < count || !surface.Inputs)) patterns.Values.push_back(block->Block);
    });
    patterns.AttributeStart = patterns.BindingStart = records.Count<uint32_t>();
    auto hash = store::HashBytes(records.GetSpan<std::byte>());
    // Replacing a tile can change displacement and shading without changing the table address.
    if (const auto tiles = m.Resources.get<const TextureStore>().Tiles.GetSpan<std::byte>(); !tiles.empty()) {
        const auto content = store::HashBytes(tiles);
        hash.A ^= content.A;
        hash.B ^= content.B;
    }
    return std::exchange(patterns.Hash, hash) != hash;
}

// A direct read can vary between placements sharing one UV layout. A linked fallback still needs baking.
std::optional<MaterialBake::PrimvarReader> PreviewPrimvar(const state::Registry &r, const SurfaceLinks &links, size_t output) {
    const auto n = links.Outputs[output].first;
    const auto decl = links.Layout.Nodes[n].Declaration;
    if (!decl) return {};
    const auto &d = mx::Libraries().Declarations[*decl];
    if (d.Node != "geompropvalue") return {};
    const auto type = d.Outputs.front().Type;
    if (type != mx::Type::Float && type != mx::Type::Vector3 && type != mx::Type::Color3) return {};
    if (mx::Words(type) != mx::Words(SurfaceInputType(links.Sockets[output]))) return {};
    const auto &plan = links.Plan;
    const auto &op = OpOf(r, plan, n);
    const auto socket = *InputSocket(*DefinitionOf(op.Node), "default");
    const auto &link = plan.Inputs[plan.InputFirst[n] + socket];
    if (link.FromNode != NoNode) return {};
    const auto name = TextOf(op, "geomprop", *decl);
    if (name.empty()) return {};
    const auto &node = plan.Nodes[n];
    const auto words = link.Constant ? std::span{link.Constant->Words}.first(mx::Words(type)) : LiteralWords(Authored(r, node), node.Entity, "default", type);
    return MaterialBake::PrimvarReader{std::string{name}, type, words.empty() ? d.Inputs[mx::PortOf(d, "default")].Default : mx::Value{std::vector<uint32_t>{std::from_range, words}}};
}

} // namespace

std::vector<ops::Attribute> AttributesOf(const state::Registry &shading, const MaterialCode &program) {
    auto attributes = program.Attributes;
    for (const auto &[i, e] : program.AttributeInputs) {
        if (auto name = TextInputOf(shading, shading.get<const Op>(e), "geomprop")) attributes[i].Name = *name;
    }
    return attributes;
}

void UpdateSurfaceModes(state::Registry &r, state::Entity material) {
    const auto index = r.get<const Material>(material).Index;
    const auto &m = GetMaterials(r)[index];
    const auto *program = r.try_get<const MaterialProgram>(material);
    uint32_t inputs = 0;
    if (program) {
        inputs = program->Flags;
        if (program->Inputs & PbrInputBit(PbrInput::Thickness)) inputs |= GraphMedium;
        if (program->Inputs & PbrInputBit(PbrInput::Transmission)) inputs |= GraphTransmission;
        if (program->Inputs & PbrInputBit(PbrInput::Alpha)) inputs |= GraphOpacity;
        if (program->Alpha) inputs |= GraphDirectMask;
        if (program->Inputs & (DistributionInputs | LayeredInputs)) inputs |= GraphDistribution;
    }
    if (program && program->Volume && program->Volume->Program) inputs |= GraphVolume;
    if (inputs != m.GraphInputs) r.Resources.get<MaterialRecords>().Update(std::as_bytes(std::span{&inputs, 1}), index * sizeof(m) + offsetof(PBRMaterial, GraphInputs));
    if (m.Model == SurfaceModel::Gltf) return;
    const auto mode = SurfaceAlphaMode(m, inputs & GraphOpacity);
    if (mode != m.AlphaMode) r.Resources.get<MaterialRecords>().Update(std::as_bytes(std::span{&mode, 1}), index * sizeof(m) + offsetof(PBRMaterial, AlphaMode));
}

// Mesh colors multiply the base color and, for non-opaque materials, coverage.
static uint64_t DisplayInputs(const PBRMaterial &m, uint64_t inputs) {
    return (!m.MeshColor || (inputs & DistributionInputs) ? 0 : PbrInputBit(PbrInput::BaseColor)) |
        (!m.MeshOpacity || m.AlphaMode == MaterialAlphaMode::Opaque ? 0 : PbrInputBit(PbrInput::Alpha));
}

static MaterialImage PassedImage(const state::Registry &r, state::Entity material, const CookPlan &plan, MaterialImage image) {
    while (!image.Path.empty()) {
        const auto *held = HeldOutput(r, material, image.Path, image.Output);
        if (!held || held->Views) break;
        const auto &op = OpOf(r, plan, image.From);
        const auto socket = InputSocket(*DefinitionOf(op.Node), "in");
        if (!socket) break;
        const auto &link = plan.Inputs[plan.InputFirst[image.From] + *socket];
        const auto *read = ImageInputOf(r, op, "in");
        image = ImagesOf(plan, std::array{OpImage{.From = link.FromNode, .Socket = link.FromSocket, .Read = link.FromNode == NoNode && read ? *read : ImageRead{}}}).front();
    }
    return image;
}
// Without `images`, return the name the file would have.
static std::expected<std::string, std::string> WriteOpImage(const state::Registry &r, state::Entity material, const CookPlan &plan, const MaterialImage &image, ImageExport *images) {
    const auto *held = HeldOutput(r, material, image.Path, image.Output);
    if (!held || !held->Views) return {};
    const auto &inputs = HeldOutputs(r, material, image.Path)->Inputs;
    const auto &op = OpOf(r, plan, image.From);
    const auto name = std::format("{}_{}{}.exr", op.Node, DefinitionOf(op.Node)->Sockets[image.Socket].Name, inputs ? "_" + store::Hex(*inputs) : std::string{});
    if (!images) return name;
    const auto &texture = held->Views->Texture;
    const auto [width, height] = texture.Extent;
    const uint32_t stride = ops::TexelStride(held->Components);
    const auto encoded = [&]<typename Float>(Float) {
        std::vector<Float> texels(size_t(width) * height * stride);
        texture.Handle->getBytes(texels.data(), width * stride * sizeof(Float), MTL::Region::Make2D(0, 0, width, height), 0);
        // The encoder takes one or four floats per texel.
        return EncodeImageExr(std::span<const Float>{Restrided(std::move(texels), size_t(width) * height, stride == 2u ? 4u : stride)}, width, height);
    };
    // The file holds the texture's floats at their own width.
    const auto format = texture.Handle->pixelFormat();
    const bool halves = format == MTL::PixelFormatR16Float || format == MTL::PixelFormatRG16Float || format == MTL::PixelFormatRGBA16Float;
    return (halves ? encoded(_Float16{}) : encoded(float{})).and_then([&](const auto &bytes) { return images->WriteAsset(name, bytes); });
}

std::expected<mx::MaterialDocument, std::string> MaterialXOf(const state::Registry &r, state::Entity material, const PBRMaterial &record, ImageExport *images, MaterialXAuthoring *authoring) {
    const auto &lib = mx::Libraries();
    // MaterialX and USD identifiers permit letters, digits and underscores with a nondigit first.
    const auto name = usd::PrimName(r.get<const Material>(material).Name);
    const auto links = r.all_of<MaterialGraph>(material) ? LinksOf(r, material) : SurfaceLinks{.Surface = NoNode};
    if (links.Mismatch) return std::unexpected{"Incompatible MaterialX surface input"};
    const auto &plan = links.Plan;
    auto linked = links.Outputs;
    if (links.Volume) linked.push_back(*links.Volume);
    const auto graph = linked.empty() ? OpGraph{} : OpGraphOf(r, plan, links.Layout, linked, links.Filters);
    const auto op_images = ImagesOf(plan, graph.Images);
    mx::MaterialDocument document{.Name = name, .Graph = {.Name = "NG_" + name}};
    auto &nodes = document.Graph.Nodes;
    const auto output_type = [&](const mx::NodeOutput &from) { return lib.Declarations[nodes[from.Node].Declaration].Outputs[from.Output].Type; };
    const auto converted = [&](mx::Source source, mx::Type from, mx::Type to, std::string node_name) -> mx::Source {
        if (from == to) return source;
        nodes.push_back({.Name = std::move(node_name), .Declaration = *mx::FindDeclaration(lib, "convert", std::array{mx::TypedInput{"in", from}}, to), .Inputs = {{0u, std::move(source)}}});
        return mx::NodeOutput{uint32_t(nodes.size() - 1u), 0u};
    };
    struct Input {
        std::string_view Name;
        mx::Source Source;
        mx::Type Type;
        bool Srgb{};
        const AnimationChannel *Channel{};
    };
    const auto resolve = [&](std::string_view op, const std::vector<Input> &inputs, std::optional<mx::Type> output = {}) {
        const auto typed = inputs | std::views::transform([](const Input &i) { return mx::TypedInput{i.Name, i.Type}; }) | std::ranges::to<std::vector>();
        return ops::Resolve(lib, op, typed, output);
    };
    const auto append = [&](uint32_t declaration, std::vector<Input> &inputs, uint32_t index = InvalidOffset) {
        // Select a UV map with a standard name by index, since other MaterialX renderers might not name theirs the same way.
        if (inputs.size() == 1u && inputs[0].Name == "geomprop" && !inputs[0].Channel && lib.Declarations[declaration].Outputs[0].Type == mx::Type::Vector2) {
            if (const auto uv = UvSetIndex(std::get<std::string>(std::get<mx::Value>(inputs[0].Source)))) {
                inputs = {{"index", mx::Value{std::vector<uint32_t>{*uv}}, mx::Type::Integer}};
                declaration = *mx::FindDeclaration(lib, "texcoord", std::array{mx::TypedInput{"index", mx::Type::Integer}}, mx::Type::Vector2);
            }
        }
        const auto &d = lib.Declarations[declaration];
        mx::GraphNode written{.Name = index == InvalidOffset ? std::format("{}_{}", d.Node, nodes.size()) : std::format("{}{}", d.Node, index), .Declaration = declaration};
        written.Inputs.reserve(inputs.size());
        for (auto &[input, source, type, srgb, channel] : inputs) {
            const auto port = PortOf(d, input);
            const auto to = d.Inputs[port].Type;
            if (index != InvalidOffset && type != to && to != mx::Type::String && to != mx::Type::Filename) source = converted(std::move(source), type, to, std::format("convert{}_{}", index, input));
            written.Inputs.push_back({port, std::move(source), std::string{srgb ? mx::SrgbTexture : std::string_view{}}});
        }
        const auto n = uint32_t(nodes.size());
        if (index != InvalidOffset && authoring)
            for (const auto &[input, in] : std::views::zip(inputs, written.Inputs)) {
                if (!input.Channel) continue;
                const auto *conversion = std::get_if<mx::NodeOutput>(&in.Source);
                const auto entry = conversion ? MaterialXAuthoring::Input{conversion->Node, "in"} : MaterialXAuthoring::Input{n, d.Inputs[in.Input].Name};
                authoring->Samples.emplace(entry, MaterialXAuthoring::Field{.A = input.Channel});
            }
        nodes.push_back(std::move(written));
        return mx::NodeOutput{n, 0u};
    };
    const auto node = [&](std::string_view op, std::vector<Input> inputs) { return append(resolve(op, inputs)->Declaration, inputs); };
    std::vector<Input> sources;
    std::vector<uint32_t> index(graph.Graph.Nodes.size());
    for (uint32_t i = 0; i < graph.Graph.Nodes.size(); ++i) {
        const auto &node = graph.Graph.Nodes[i];
        const auto n = graph.Nodes[i];
        const auto &authored = Authored(r, plan.Nodes[n]);
        const auto &op = authored.get<const Op>(plan.Nodes[n].Entity);
        const auto choice = [&](std::string_view name) { return authoring && &authored == &r ? ChoiceChannel(r, plan.Nodes[n].Entity, op, name) : nullptr; };
        const bool usdTexture = op.Node == "UsdUVTexture";
        const auto *encoding = usdTexture ? TextInputOf(authored, op, "sourceColorSpace") : nullptr;
        const auto *colors = usdTexture ? choice("sourceColorSpace") : nullptr;
        bool automatic = false;
        ImageInput reader;
        sources.clear();
        for (const auto &input : node.Inputs) {
            if (const auto *link = std::get_if<ops::Link>(&input.Source)) {
                const mx::NodeOutput from{index[link->Node], link->Output};
                sources.emplace_back(input.Name, from, output_type(from));
            } else if (const auto *image = std::get_if<ops::Image>(&input.Source)) {
                reader = graph.Images[image->Slot].Frame;
                const auto source = PassedImage(r, material, plan, op_images[image->Slot]);
                const auto e = source.Read.ImageEntity;
                std::expected<std::string, std::string> file = !source.Path.empty() ? WriteOpImage(r, material, plan, source, images) : images ? images->WriteImage(r, e) :
                                                                                                                                                 ImageFile(r, e);
                if (!file) return std::unexpected{file.error()};
                const auto &read = source.Read;
                const auto *files = choice(input.Name);
                if (usdTexture && authoring && !colors) {
                    automatic = encoding ? *encoding == "auto" : read.Auto;
                    if (!encoding && files) automatic |= std::ranges::any_of(files->Choices(), [](const auto &item) { return std::get<ImageRead>(item).Auto; });
                }
                const bool srgb = encoding ? *encoding == "sRGB" : read.Srgb;
                sources.emplace_back(input.Name, mx::Value{std::move(*file)}, mx::Type::Filename, srgb && !colors && !automatic, files);
            } else if (const auto *word = std::get_if<ops::Word>(&input.Source)) {
                // Use declaration defaults for field fallbacks and omitted inputs.
                const auto &slots = links.Layout.Slots;
                const auto slot = std::ranges::lower_bound(slots, graph.Base + word->Offset, {}, &OpLayout::Slot::Offset);
                if (slot->Kind == OpSlotKind::Read) continue;
                std::vector<uint32_t> value{std::from_range, slot->Values(r, plan)};
                sources.emplace_back(input.Name, mx::Value{std::move(value)}, word->Type, false, authoring ? InputChannel(r, slot->Source(r, plan)) : nullptr);
            } else {
                const auto &literal = std::get<ops::Literal>(input.Source);
                sources.emplace_back(input.Name, literal.Value, literal.Type, false, choice(input.Name));
            }
        }
        const auto declaration = [&]() -> std::optional<uint32_t> {
            if (const auto *resolved = std::get_if<uint32_t>(&node.Op)) return *resolved;
            const auto resolution = resolve(std::get<std::string>(node.Op), sources, node.Output);
            return resolution ? std::optional{resolution->Declaration} : std::nullopt;
        }();
        if (!declaration) return std::unexpected{std::format("Node '{}' of material '{}' has no MaterialX declaration for its inputs", authored.get<const Op>(plan.Nodes[n].Entity).Node, name)};
        index[i] = append(*declaration, sources, i).Node;
        if (authoring && reader.Owner != state::Null) authoring->Readers.emplace(index[i], reader);
        if (colors) authoring->Samples.emplace(MaterialXAuthoring::Input{index[i], "sourceColorSpace"}, MaterialXAuthoring::Field{.A = colors});
        if (automatic || colors) nodes[index[i]].Extensions.push_back({0, mx::Value{std::string{"auto"}}});
        if (const auto *kept = authoring ? authored.try_get<const usd::KeptPrims>(plan.Nodes[n].Entity) : nullptr)
            if (const auto shader = kept->Prims.find(""); shader != kept->Prims.end()) authoring->ShaderMetadata.emplace(index[i], &shader->second);
    }
    const auto graph_output = [&](std::string_view name, mx::Type type, mx::Source source) {
        document.Outputs.emplace_back(std::string{name}, type);
        document.Graph.Outputs.push_back(std::move(source));
        return uint32_t(document.Graph.Outputs.size() - 1u);
    };
    if (links.Volume) {
        const auto &from = graph.Graph.Outputs.back();
        document.Volume = graph_output("volume", mx::Type::VolumeShader, mx::NodeOutput{index[from.Node], from.Output});
    }
    std::array<std::optional<uint32_t>, std::size(detail::SurfaceSockets)> computed;
    for (size_t o = 0; o < links.Sockets.size(); ++o) {
        const auto socket = links.Sockets[o];
        const auto &from = graph.Graph.Outputs[o];
        const mx::NodeOutput output{index[from.Node], from.Output};
        const std::string input{detail::SurfaceSockets[socket].Name};
        if (socket == uint16_t(PbrInput::Displacement)) {
            const auto type = output_type(output);
            document.Displacement.push_back({input, type, graph_output(input, type, output)});
            continue;
        }
        const auto type = SurfaceInputType(socket);
        computed[socket] = graph_output(input, type, converted(output, output_type(output), type, "convert_" + input));
    }
    const auto words = [](auto... values) { return mx::Value{std::vector<uint32_t>{std::bit_cast<uint32_t>(values)...}}; };
    const auto color = [&](vec3 c) { return words(c.x, c.y, c.z); };
    const auto keyed = ChannelsOf(animation::ActiveClip(r, material));
    if (!authoring && images) images->Animated = !keyed.empty() || std::ranges::any_of(plan.Nodes, [&](const auto &node) {
                                  return !node.InBuiltinSubgraph && animation::ActiveClip(r, node.Entity);
                              });
    const auto animated = [&](size_t offset) -> const AnimationChannel * {
        for (const auto &ch : keyed)
            if (ch.Target.Component == animation::StoreOf<PBRMaterial>() && offset - ch.Target.Offset < ch.Target.Count * sizeof(float)) return &ch;
        return nullptr;
    };
    const auto uvs = TextureUvNames(r);
    const auto track = [&](uint32_t n, std::string_view port, auto sample) {
        if (authoring) authoring->Samples.emplace(std::pair{n, port}, sample);
    };
    // Scalars, colors and UV transforms use contiguous words in the material record.
    const auto sample_field = [&](ChannelTarget target, bool normal = false) -> MaterialXAuthoring::Field {
        const auto *ch = animated(target.Offset);
        if (!ch) return {};
        return {[=](const PBRMaterial &m) -> mx::Value {
                    std::vector<uint32_t> v(target.Count);
                    std::memcpy(v.data(), reinterpret_cast<const std::byte *>(&m) + target.Offset, target.Count * sizeof(float));
                    if (normal) v.push_back(std::bit_cast<uint32_t>(1.f));
                    return v;
                },
                ch};
    };
    std::map<const TextureInfo *, mx::NodeOutput> channel_samples;
    std::expected<std::string, std::string> texture_file;
    // Preserve sample type, channel and address modes.
    const auto sample = [&](const TextureInfo &texture, mx::Type type, std::optional<uint32_t> channel = {}, std::optional<mx::NodeOutput> *rotation = nullptr) -> mx::Source {
        const auto extract = [&](mx::NodeOutput from) { return node("extract", {{"in", from, mx::Type::Color4}, {"index", words(*channel), mx::Type::Integer}}); };
        if (channel) {
            if (const auto sample = channel_samples.find(&texture); sample != channel_samples.end()) return extract(sample->second);
        }
        const auto entity = ImageAt(r, texture.Slot);
        const auto targets = animation::TextureTransformTargets(record, texture);
        const bool transform_keyed = std::ranges::any_of(targets, [&](const auto &t) { return animated(t.Offset); });
        std::array<uint32_t, 3> transform_nodes{};
        const auto graph = ops::TextureGraph(lib, texture, uvs[texture.TexCoord], channel ? mx::Type::Color4 : type, {}, transform_keyed, &transform_nodes);
        const auto first = uint32_t(nodes.size());
        if (rotation && (texture.UvRotation != 0.f || animated(targets.back().Offset))) *rotation = mx::NodeOutput{first + transform_nodes.back(), 0u};
        for (const auto &graph_node : graph.Nodes) {
            const auto declaration = std::get<uint32_t>(graph_node.Op);
            const auto &d = lib.Declarations[declaration];
            sources.clear();
            for (const auto &[name, source] : graph_node.Inputs) {
                if (const auto *literal = std::get_if<ops::Literal>(&source)) sources.emplace_back(name, literal->Value, literal->Type);
                else if (const auto *link = std::get_if<ops::Link>(&source)) sources.emplace_back(name, mx::NodeOutput{first + link->Node, link->Output}, mx::Type{});
                else {
                    if (texture_file) texture_file = images ? images->WriteImage(r, entity) : ImageFile(r, entity);
                    sources.emplace_back(name, mx::Value{texture_file.value_or("")}, mx::Type::Filename, bool(texture.Sampling & SamplingSrgb));
                }
            }
            append(declaration, sources);
            // Emit filter extensions only for deviations from filtertype.
            if (d.Node != "image") continue;
            auto &written = nodes.back();
            const auto filter = std::ranges::find(written.Inputs, PortOf(d, "filtertype"), &mx::GraphInput::Input);
            const auto s = UnpackSampling(texture.Sampling);
            const auto mode = filter == written.Inputs.end() ? "linear" : std::get<std::string>(std::get<mx::Value>(filter->Source));
            if (ops::FiltertypeFilters(mode) != std::tuple{s.MagFilter, s.MinFilter, s.Mip})
                for (const auto name : {ops::TextureFilterNames[uint32_t(s.MagFilter)], ops::TextureFilterNames[uint32_t(s.MinFilter)], ops::MipFilterNames[uint32_t(s.Mip)]})
                    written.Extensions.push_back({uint32_t(written.Extensions.size()), mx::Value{std::string{name}}});
        }
        if (transform_keyed)
            for (const auto &[i, t] : std::views::enumerate(targets))
                if (auto field = sample_field(t)) track(first + transform_nodes[i], i == 2u ? "in1" : "in2", field);
        const mx::NodeOutput output{first + graph.Outputs[0].Node, graph.Outputs[0].Output};
        if (!channel) return output;
        channel_samples.emplace(&texture, output);
        return extract(output);
    };
    const auto scalar = [&](const TextureChannel &texture) { return sample(texture.Texture, mx::Type::Float, uint32_t(texture.Channel)); };
    const auto times = [&](mx::Source source, mx::Type type, mx::Value factor, const MaterialXAuthoring::Field &sample_factor = {}) -> mx::Source {
        if (!sample_factor && std::ranges::all_of(std::get<std::vector<uint32_t>>(factor), [](uint32_t v) { return v == std::bit_cast<uint32_t>(1.f); })) return source;
        const auto product = node("multiply", {{"in1", std::move(source), type}, {"in2", std::move(factor), type}});
        if (sample_factor) track(product.Node, "in2", sample_factor);
        return product;
    };
    const auto with = [&](std::string_view op, mx::Source vector, float factor) { return node(op, {{"in1", std::move(vector), mx::Type::Vector3}, {"in2", words(factor), mx::Type::Float}}); };
    // Decode tangent normals to [-1, 1] before scaling the tangent axes.
    const auto normal = [&](const TextureInfo &texture, vec2 scale, const MaterialXAuthoring::Field &factor) -> mx::Source {
        std::optional<mx::NodeOutput> rotation;
        const auto read = sample(texture, mx::Type::Vector3, {}, &rotation);
        auto scaled = times(with("subtract", with("multiply", read, 2.f), 1.f), mx::Type::Vector3, words(scale.x, scale.y, 1.f), factor);
        if (rotation) scaled = node("rotate3d", {{"in", std::move(scaled), mx::Type::Vector3}, {"amount", *rotation, mx::Type::Float}, {"axis", words(0.f, 0.f, 1.f), mx::Type::Vector3}});
        return scaled;
    };
    // Encode a signed tangent normal for the standard MaterialX normalmap input.
    const auto normalmap = [&](std::string_view name, mx::Source tangent) -> mx::NodeOutput {
        const auto scaled = with("multiply", std::move(tangent), 0.5f), encoded = with("add", scaled, 0.5f);
        const auto declaration = *mx::FindDeclaration(lib, "normalmap", std::array{mx::TypedInput{"in", mx::Type::Vector3}, mx::TypedInput{"scale", mx::Type::Float}}, mx::Type::Vector3);
        nodes[scaled.Node].Name = std::format("{}_scaled", name);
        nodes[encoded.Node].Name = std::format("{}_encoded", name);
        nodes.push_back({.Name = std::format("{}_map", name), .Declaration = declaration, .Inputs = {{PortOf(lib.Declarations[declaration], "in"), encoded}}});
        return {uint32_t(nodes.size() - 1u), 0u};
    };
    // Keep the shader's input types stable across samples, including zero height and unit scale.
    const auto scale = sample_field(animation::Target<&PBRMaterial::DisplacementScale>());
    const auto *height = animated(offsetof(PBRMaterial, Displacement));
    const auto *tangent = animated(offsetof(PBRMaterial, DisplacementUV));
    const bool scaled = record.DisplacementScale != 1.f || scale;
    auto &displacement = document.Displacement;
    if (displacement.empty()) {
        const auto uv = record.DisplacementUV;
        if (uv != vec2{} || tangent) displacement.push_back({"displacement", mx::Type::Vector3, words(uv.x, uv.y, record.Displacement)});
        else if (scaled || record.Displacement != 0.f || height) displacement.push_back({"displacement", mx::Type::Float, words(record.Displacement)});
    }
    if (scaled) displacement.push_back({"scale", mx::Type::Float, words(record.DisplacementScale)});
    if (scale) track(InvalidOffset, "scale", scale);
    if ((height || tangent) && std::holds_alternative<mx::Value>(displacement.front().Source)) {
        track(InvalidOffset, "displacement", MaterialXAuthoring::Field{[words, vector = displacement.front().Type == mx::Type::Vector3](const PBRMaterial &m) {
                                                                           return vector ? words(m.DisplacementUV.x, m.DisplacementUV.y, m.Displacement) : words(m.Displacement);
                                                                       },
                                                                       height, tangent});
    }
    const bool preview = record.Model == SurfaceModel::UsdPreview;
    const bool open = record.Model == SurfaceModel::OpenPbr;
    const bool distributions = links.Inputs & DistributionInputs;
    if (record.Model == SurfaceModel::None && !distributions) {
        document.Shader.clear();
        return document;
    }
    const bool unlit = !distributions && record.Model == SurfaceModel::Gltf && record.Unlit;
    const bool opaque = record.AlphaMode == MaterialAlphaMode::Opaque;
    document.Shader = distributions ? "ND_surface" : unlit ? "ND_surface_unlit" :
                                                             SurfaceDeclaration(record.Model).Name;
    if (distributions) {
        for (const auto s : {detail::BsdfSocket, detail::EdfSocket}) {
            if (computed[s]) document.Surface.push_back({detail::SurfaceSockets[s].Name, SurfaceInputType(s), *computed[s]});
        }
    }

    // USD can omit static schema defaults. Keep explicit glTF film thickness to distinguish the upper limit from a texture range.
    const auto &ports = lib.Declarations[lib.DeclarationsByName.at(document.Shader)].Inputs;
    document.Surface.reserve(ports.size());
    const auto omit = [&](std::string_view name, const auto &value, PbrInput input = PbrInput::Count) {
        if (!authoring || name == "iridescence_thickness") return false;
        if (input != PbrInput::Count && !unlit && !distributions) return MatchesDefault(*SurfacePort(record.Model, input), value);
        const auto port = std::ranges::find(ports, name, &mx::Port::Name);
        return port != ports.end() && MatchesDefault(*port, value);
    };
    const auto display = authoring && authoring->DisplayColor ? DisplayInputs(record, links.Inputs) : 0;
    // Prefer connected outputs, then scaled texture samples, then field values.
    for (uint32_t s = 0; s < uint32_t(PbrInput::Count); ++s) {
        const auto p = PbrInput(s);
        if (p == PbrInput::Displacement) continue;
        auto name = SurfaceInputName(p, record.Model);
        if (name.empty()) continue;
        bool extension = p == PbrInput::DiffuseTransmission || p == PbrInput::DiffuseTransmissionColor;
        if (distributions) {
            if (p != PbrInput::Alpha) continue;
            name = "opacity";
        } else if (unlit) {
            if (p == PbrInput::BaseColor) name = "emission_color";
            else if (p == PbrInput::Alpha && !opaque) name = "opacity";
            else if (p == PbrInput::Alpha || p == PbrInput::Metallic || p == PbrInput::Roughness) extension = true;
            else continue;
        }
        auto &inputs = extension ? document.Extensions : document.Surface;
        const auto type = SurfaceInputType(s);
        const bool map_normal = !preview && (p == PbrInput::Normal || p == PbrInput::ClearcoatNormal);
        const auto output = [&](mx::Source source, const MaterialXAuthoring::Field &factor = {}) {
            if (map_normal) source = normalmap(name, std::move(source));
            if (display & PbrInputBit(p)) {
                const std::string prop{p == PbrInput::Alpha ? OpacityName : ColorName};
                const auto read = node("geompropvalue", {{"geomprop", mx::Value{prop}, mx::Type::String}, {"default", p == PbrInput::Alpha ? words(1.f) : color(vec3{1}), type}});
                if (factor) track(uint32_t(nodes.size()), "in1", factor);
                source = node("multiply", {{"in1", std::move(source), type}, {"in2", read, type}});
            } else if (auto *value = std::get_if<mx::Value>(&source)) {
                if (factor) track(InvalidOffset, name, factor);
                inputs.push_back({std::string{name}, type, std::move(*value)});
                return;
            }
            if (computed[s]) document.Graph.Outputs[*computed[s]] = std::move(source);
            else computed[s] = graph_output(name, type, std::move(source));
            inputs.push_back({std::string{name}, type, *computed[s]});
        };
        if (computed[s]) {
            output(std::move(document.Graph.Outputs[*computed[s]]));
            continue;
        }
        VisitSurfaceValue(record, p, [&](const auto &value, const auto *texture) {
            using T = std::remove_cvref_t<decltype(value)>;
            MaterialXAuthoring::Field factor;
            if (!keyed.empty()) factor = sample_field(animation::SurfaceTarget(p), std::same_as<T, vec2>);
            const auto literal = [&] {
                if (!factor && !extension && !(display & PbrInputBit(p)) && omit(name, value, p)) return;
                if constexpr (std::same_as<T, vec3>) output(color(value), factor);
                else if constexpr (std::same_as<T, float>) output(words(value), factor);
            };
            if constexpr (std::same_as<T, vec2>) {
                if (texture->Slot != InvalidSlot) output(normal(*texture, value, factor));
            } else if constexpr (std::same_as<T, vec3>) {
                if (texture && texture->Slot != InvalidSlot) output(times(sample(*texture, type), type, color(value), factor));
                else if (!extension || value != vec3{1} || factor) literal();
            } else {
                const auto &anisotropy = record.Anisotropy.Texture;
                if (!open && anisotropy.Slot != InvalidSlot && p == PbrInput::AnisotropyStrength) {
                    output(times(sample(anisotropy, type, 2u), type, words(value), factor));
                } else if (anisotropy.Slot != InvalidSlot && p == PbrInput::AnisotropyRotation) {
                    // Decode rotated direction from red and green in [0, 1].
                    const auto direction = [&](uint32_t c) { return node("subtract", {{"in1", times(sample(anisotropy, type, c), type, words(2.f)), type}, {"in2", words(1.f), type}}); };
                    const auto angle = node("atan2", {{"iny", direction(1u), type}, {"inx", direction(0u), type}});
                    if (factor) track(uint32_t(nodes.size()), "in2", factor);
                    output(node("add", {{"in1", angle, type}, {"in2", words(value), type}}));
                } else if (texture && texture->Texture.Slot != InvalidSlot && !(open && opaque && p == PbrInput::Alpha && !distributions)) {
                    const auto read = scalar(*texture);
                    if (!preview && p == PbrInput::Occlusion) {
                        const auto less = node("subtract", {{"in1", read, type}, {"in2", words(1.f), type}});
                        output(node("add", {{"in1", times(less, type, words(value), factor), type}, {"in2", words(1.f), type}}));
                    } else if (p == PbrInput::IridescenceThickness) {
                        const float minimum = record.Iridescence.ThicknessMinimum;
                        const auto keyed_min = sample_field(animation::Target<&PBRMaterial::Iridescence, &Iridescence::ThicknessMinimum>());
                        if (factor || keyed_min) factor = {[words](const PBRMaterial &m) { return words(m.Iridescence.ThicknessMaximum - m.Iridescence.ThicknessMinimum); }, factor.A, keyed_min.A};
                        const auto scaled = times(read, type, words(value - minimum), factor);
                        if (keyed_min) track(uint32_t(nodes.size()), "in2", keyed_min);
                        output(node("add", {{"in1", scaled, type}, {"in2", words(minimum), type}}));
                    } else output(times(read, type, words(value), factor));
                } else {
                    // White occlusion and infinite attenuation are the glTF shader defaults.
                    if (!preview && p == PbrInput::Occlusion) return;
                    if (!open && p == PbrInput::AttenuationDistance && value <= 0.f && !factor) return;
                    if (extension && !factor && value == (p == PbrInput::DiffuseTransmission ? 0.f : 1.f)) return;
                    literal();
                }
            }
        });
    }
    if (!distributions) {
        auto &inputs = unlit ? document.Extensions : document.Surface;
        const auto setting = [&](std::string_view name, mx::Type type, size_t offset, auto read, bool skip = false) {
            const auto value = read(record);
            if (const auto *ch = animated(offset)) track(InvalidOffset, name, MaterialXAuthoring::Field{[words, read](const PBRMaterial &m) { return words(read(m)); }, ch});
            else if (skip || (!unlit && omit(name, value))) return;
            inputs.push_back({std::string{name}, type, words(value)});
        };
        if (open) {
            setting("geometry_thin_walled", mx::Type::Boolean, offsetof(PBRMaterial, Volume) + offsetof(Volume, ThicknessFactor), [](const auto &m) { return uint32_t(m.Volume.ThicknessFactor == 0.f); });
        } else {
            if (preview) {
                setting("useSpecularWorkflow", mx::Type::Integer, offsetof(PBRMaterial, SpecularWorkflow), [](const auto &m) { return m.SpecularWorkflow; });
                setting("opacityMode", mx::Type::Integer, offsetof(PBRMaterial, Presence), [](const auto &m) { return m.Presence; });
            } else setting("alpha_mode", mx::Type::Integer, offsetof(PBRMaterial, AlphaMode), [](const auto &m) { return uint32_t(m.AlphaMode); }, unlit && opaque);
            setting(preview ? "opacityThreshold" : "alpha_cutoff", mx::Type::Float, offsetof(PBRMaterial, AlphaCutoff), [](const auto &m) { return m.AlphaCutoff; }, unlit && record.AlphaMode != MaterialAlphaMode::Mask && record.AlphaCutoff == PBRMaterial{}.AlphaCutoff);
        }
    }
    if (!texture_file) return std::unexpected{std::move(texture_file.error())};
    return document;
}

ImageExport::~ImageExport() {
    std::error_code error;
    for (const auto &file : Created) std::filesystem::remove(file, error);
}

bool ImageExport::PackageExtension(const std::filesystem::path &path) {
    static constexpr std::array extensions{".usda", ".usdc", ".usd", ".usdz", ".png", ".jpg", ".jpeg", ".exr", ".avif", ".wav", ".mp3", ".m4a"};
    return std::ranges::contains(extensions, path.extension().string());
}

std::expected<std::string, std::string> ImageExport::WriteAsset(std::string_view name, std::span<const std::byte> bytes, bool png, bool upright) {
    auto target = Directory / std::filesystem::path{name}.filename();
    std::vector<std::byte> storage;
    if (png || (Package && !PackageExtension(target))) {
        auto encoded = DecodeImageRgba8(bytes, name, upright).and_then([&](const DecodedImage &in) { return EncodeImagePngRgba8(in.Pixels, in.Width, in.Height, name); });
        if (!encoded) return std::unexpected{encoded.error()};
        storage = std::move(*encoded);
        bytes = storage;
        target.replace_extension(".png");
    }
    // Reuse identical external files and number conflicts. Only newly written files belong to this export.
    const auto stem = target.stem().string(), ext = target.extension().string();
    std::error_code error;
    for (uint32_t n = 1; Created.contains(target) || (!Package && std::filesystem::exists(target, error)); ++n) {
        if (!Created.contains(target)) {
            const auto existing = File::Read(target);
            if (existing && std::ranges::equal(*existing, bytes)) return "./" + target.filename().string();
        }
        target = Directory / std::format("{}_{}{}", stem, n, ext);
    }
    if (error) return std::unexpected{std::format("Cannot check image '{}': {}", target.string(), error.message())};
    if (auto written = File::WriteAtomic(target, bytes); !written) return std::unexpected{written.error()};
    Created.insert(target);
    return "./" + target.filename().string();
}

// Reserve the whole pattern, including gaps. Never overwrite source files.
std::string ImageExport::TilePattern(const std::string &name) const {
    const auto dir = Directory.empty() ? std::filesystem::current_path() : std::filesystem::absolute(Directory);
    auto pattern = name;
    for (uint32_t n = 1; !UdimTiles((dir / pattern).string()).empty() || !SequenceFrames(dir / pattern).empty(); ++n) pattern = std::format("{}_{}", n, name);
    return pattern;
}

std::expected<std::string, std::string> ImageExport::WriteImage(const state::Registry &r, state::Entity entity) {
    if (!r.valid(entity)) return {};
    if (const auto found = Patterns.find(entity); found != Patterns.end()) return found->second;
    const auto keep = [&](const std::string &path) {
        ByFile.emplace(path, entity);
        return Patterns.emplace(entity, path).first->second;
    };
    if (r.all_of<Udim>(entity)) return WriteTiles(r, entity).transform(keep);
    const auto file = ImageFile(r, entity);
    if (const auto *image = r.try_get<const Image>(entity); !image || !image->Upright) return file;
    const bool sequence = IsSequence(file);
    const auto frames = sequence ? SequenceFrames(file) : std::vector{0};
    const auto turned = [&](int frame) {
        const auto header = ReadImageFileHeader(FrameFile(file, frame), file);
        return header && header->Orientation != 1u;
    };
    if (std::ranges::none_of(frames, turned)) return file;
    const auto name = TilePattern(std::filesystem::path{file}.filename().replace_extension(".png").string());
    std::string path = "./" + name;
    for (const auto frame : frames) {
        const auto written = File::Read(FrameFile(file, frame)).and_then([&](const auto &bytes) { return WriteAsset(FrameFile(name, frame), std::as_bytes(std::span{bytes}), true, true); });
        if (!written) return std::unexpected{written.error()};
        if (!sequence) path = *written;
    }
    return keep(path);
}

std::expected<std::string, std::string> ImageExport::WriteTiles(const state::Registry &r, state::Entity entity) {
    const auto &set = r.get<const Udim>(entity);
    const auto file = ImageFile(r, entity);
    const auto numbered = [](std::string pattern, uint32_t tile) { return pattern.replace(pattern.find(UdimToken), UdimToken.size(), std::to_string(tile)); };
    if (set.Tiles.empty() || (!Package && !set.Pattern.empty() && std::ranges::all_of(set.Tiles, [&](const auto &pair) {
            return ImageFile(r, pair.second) == numbered(file, pair.first);
        }))) return file;

    auto name = std::filesystem::path{file}.filename();
    const auto ext = name.extension().string();
    const bool png = (Package && !PackageExtension(name)) ||
        std::ranges::any_of(set.Tiles, [&](const auto &pair) { return std::filesystem::path{r.get<const Image>(pair.second).Name}.extension() != ext; });
    if (png) name.replace_extension(".png");
    if (!name.string().contains(UdimToken)) name = "image.<UDIM>" + (png ? ".png" : ext);
    const auto pattern = TilePattern(name.string());
    for (const auto &[number, e] : set.Tiles) {
        const auto &image = r.get<const Image>(e);
        const auto encoded = EncodedImageBytes(r, image);
        if (!encoded) {
            if (std::holds_alternative<std::string>(image.Source) && !std::filesystem::exists(ImageFile(r, e))) continue;
            return std::unexpected{encoded.error()};
        }
        const auto written = WriteAsset(numbered(pattern, number), encoded->Bytes, png && image.MimeType != MimeType::PNG);
        if (!written) return std::unexpected{written.error()};
    }
    return "./" + pattern;
}

std::expected<std::string, std::string> WriteMaterialX(const state::Registry &r, state::Entity material, ImageExport *images) {
    const auto document = MaterialXOf(r, material, r.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>()[r.get<const Material>(material).Index], images);
    if (!document) return std::unexpected{document.error()};
    const auto &lib = mx::Libraries();
    const auto declarations = document->Graph.Nodes | std::views::transform(&mx::GraphNode::Declaration) | std::ranges::to<std::vector>();
    const auto definitions = mx::OwnDefinitions(lib, declarations);
    if (!definitions) return std::unexpected{std::format("Material '{}': {}", document->Name, definitions.error())};
    return mx::WriteMaterial(lib, *document, *definitions);
}

namespace {
using BakeTiles = std::map<uint32_t, std::vector<uint32_t>>;
struct BakingInput {
    PbrInput Input;
    const ops::Compiled &Compiled;
    SlotOffset Values;
    std::vector<OpImageTexture> Images;
    bool Grid;
    uint32_t Extent;
    std::string Uv;
    bool ApplyBaseFactor;
    struct Target {
        BakedInput *Input{};
        const BakeTiles *Tiles{};
    };
    std::map<uint32_t, Target> Targets;
    BakeTiles GridTiles;
};

// Index each live triangle once per mesh and UV layout. Keep only the addresses needed by mesh-dependent jobs.
struct BakeLayout {
    BakeTiles Tiles;
    std::vector<std::pair<BakingInput *, BakedMaterial *>> Jobs;
    bool Addresses{}, Outside{};
};
struct BakeLayouts {
    std::map<state::Entity, BakeLayout> Materials;
    std::map<uint32_t, std::vector<BakeLayout *>> Slots;
};

void IndexTiles(const Mesh &mesh, std::string_view uv_name, BakeLayouts &layouts) {
    const auto &store = mesh.GetStore();
    const auto uvs = store.AttributeView<vec2>(store.FindTexcoords(mesh.GetStoreId(), uv_name));
    const auto primitives = store.FacePrimitives(mesh.GetStoreId());
    const auto triangles = mesh.DerivedTriangles();
    const auto first = store.Arenas().Triangles.Base(store.Get(mesh.GetStoreId()).TriangleData);
    for (auto it = triangles.begin(); it != triangles.end(); ++it) {
        const auto corners = *it;
        const auto face = mesh.GetConnectivity().FaceOf(he::HH{corners.x});
        const auto slot = layouts.Slots.find(face ? primitives.GetOr(*face) : 0u);
        if (slot == layouts.Slots.end()) continue;
        const vec2 p[]{uvs[corners.x], uvs[corners.y], uvs[corners.z]};
        const auto a = p[1] - p[0], b = p[2] - p[0];
        const float area = a.x * b.y - a.y * b.x;
        if (!std::isfinite(area) || area == 0.f) continue;
        const auto low = Min(p[0], Min(p[1], p[2])), high = Max(p[0], Max(p[1], p[2]));
        if (low.x < 0 || low.y < 0 || high.x > 10 || high.y > 10)
            for (auto *layout : slot->second) layout->Outside = true;
        // A triangle edge separates the tile if even its farthest corner lies outside.
        const auto intersects = [&](float x, float y) {
            for (uint32_t k = 0; k < 3; ++k) {
                const auto edge = p[(k + 1) % 3] - p[k];
                const auto n = vec2{-edge.y, edge.x} * (area > 0 ? 1.f : -1.f);
                if (Dot(n, vec2{x + float(n.x > 0), y + float(n.y > 0)} - p[k]) <= 0.f) return false;
            }
            return true;
        };
        for (uint32_t y = uint32_t(std::clamp(low.y, 0.f, 10.f)); y < 10 && y < high.y; ++y)
            for (uint32_t x = uint32_t(std::clamp(low.x, 0.f, 10.f)); x < 10 && x < high.x; ++x) {
                if (!intersects(float(x), float(y))) continue;
                for (auto *layout : slot->second) {
                    auto &list = layout->Tiles[y * 10 + x];
                    if (layout->Addresses) list.push_back(first + it.Handle());
                }
            }
    }
}
} // namespace

float PreviewScale(PbrInput input, const PBRMaterial &record) {
    if (input == PbrInput::Displacement) return record.DisplacementScale;
    if (input == PbrInput::BaseColor && record.Model == SurfaceModel::OpenPbr) return record.OpenPbr.BaseWeight;
    if (input == PbrInput::Emissive && record.Model != SurfaceModel::UsdPreview) return record.EmissiveStrength;
    return 1.f;
}

MaterialBake BakeMaterialInputs(state::Registry &r, uint32_t size, ImageExport *preview, std::vector<BakedMaterial> bindings) {
    MaterialBake bake;
    if (preview ? bindings.empty() : r.view<const MaterialProgram>().empty()) return bake;

    auto &meshes = r.Resources.get<MeshStore>();
    auto &buffers = r.Resources.get<GpuBuffers>();
    auto &drivers = ops::GetDrivers(r);
    const auto frame = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
    const float time = animation::FrameSeconds(r, frame);
    const auto uvs = TextureUvNames(r);
    std::map<state::Entity, std::vector<BakingInput>> bakings;
    const auto compile = [&](state::Entity material, const MaterialProgram *program, bool display, std::vector<BakingInput> &baking) {
        auto links = program ? LinksOf(r, material) : SurfaceLinks{};
        const auto &owner = r.get<const Material>(material);
        const auto &record = GetMaterials(r)[owner.Index];
        // Mesh colors multiply both authored graphs and the ordinary material fields.
        const auto products = display ? DisplayInputs(record, links.Inputs) : 0;
        for (auto input : {PbrInput::BaseColor, PbrInput::Alpha})
            if (products & ~links.Inputs & PbrInputBit(input)) links.Sockets.push_back(uint16_t(input));
        const auto *block = r.try_get<const OpValueBlock>(material);
        const auto base = block ? block->Block.Offset : 0u;
        for (size_t o = 0; o < links.Sockets.size(); ++o) {
            const auto source = links.Sockets[o];
            const auto name = detail::SurfaceSockets[source].Name;
            // Flat exports can carry the diffuse and emission colors of a distribution graph.
            const auto input = source == detail::BsdfSocket ? PbrInput::BaseColor : source == detail::EdfSocket ? PbrInput::Emissive :
                                                                                                                  PbrInput(source);
            if (input == PbrInput::Displacement) {
                // Only scalar fields independent of instance transforms can be baked for a shared preview.
                if (!preview || !program->Displacement) continue;
                if (program->Displacement->Words != 1u) {
                    bake.Unbaked.push_back(std::format("Preview Surface omits vector displacement on '{}'", owner.Name));
                    continue;
                }
            }
            const bool alpha = input == PbrInput::Alpha;
            const bool multiply = products & PbrInputBit(input);
            const bool builtin = o >= links.Outputs.size();
            const bool keyed_weight = preview && input == PbrInput::BaseColor && record.Model == SurfaceModel::OpenPbr && animation::ActiveChannel(r, material, animation::Target<&PBRMaterial::OpenPbr, &OpenPbr::BaseWeight>());
            if (preview && !multiply) {
                if (SurfaceInputName(input, SurfaceModel::UsdPreview).empty() || (input == PbrInput::SpecularColor && record.Model != SurfaceModel::UsdPreview)) {
                    bake.Unbaked.push_back(std::format("Preview Surface omits '{}' on '{}'", name, owner.Name));
                    continue;
                }
                // A direct primvar connection has nowhere to apply an additional scale.
                const bool direct = PreviewScale(input, record) == 1.f && !keyed_weight &&
                    !(input == PbrInput::Displacement && animation::ActiveChannel(r, material, animation::Target<&PBRMaterial::DisplacementScale>())) &&
                    !(input == PbrInput::Emissive && record.Model != SurfaceModel::UsdPreview && animation::ActiveChannel(r, material, animation::Target<&PBRMaterial::EmissiveStrength>()));
                if (auto read = direct ? PreviewPrimvar(r, links, o) : std::nullopt) {
                    bake.Primvars.emplace(std::pair{material, input}, std::move(*read));
                    continue;
                }
            }
            OpGraph graph;
            if (builtin) {
                const auto &texture = alpha ? record.OpacityTexture.Texture : record.BaseColorTexture;
                if (texture.Slot != InvalidSlot) {
                    graph.Graph = ops::TextureGraph(mx::Libraries(), texture, uvs[texture.TexCoord], alpha ? mx::Type::Float : mx::Type::Color3, alpha ? std::optional{uint32_t(record.OpacityTexture.Channel)} : std::nullopt, false);
                    graph.Images.push_back({.Read = {ImageAt(r, texture.Slot), bool(texture.Sampling & SamplingSrgb)}});
                    if (std::ranges::any_of(animation::TextureTransformTargets(record, texture), [&](const auto &t) { return animation::ActiveChannel(r, material, t); }))
                        bake.Unbaked.push_back(std::format("Preview Surface evaluates the texture transform of '{}' on '{}' at frame {}", name, owner.Name, frame));
                } else {
                    const auto c = record.BaseColorFactor;
                    const bool white = alpha ? c.w == 1.f : vec3{c.x, c.y, c.z} * PreviewScale(input, record) == vec3{1};
                    const auto *clip = animation::ActiveClip(r, material);
                    const bool keyed = clip && std::ranges::any_of(clip->Channels, [](const auto &ch) {
                                           return ch.Target.Component == animation::StoreOf<PBRMaterial>() && ch.Target.Offset - offsetof(PBRMaterial, BaseColorFactor) < sizeof(vec4);
                                       });
                    if (white && !keyed_weight && !keyed) {
                        const auto type = alpha ? mx::Type::Float : mx::Type::Color3;
                        bake.Primvars.emplace(std::pair{material, input}, MaterialBake::PrimvarReader{std::string{alpha ? OpacityName : ColorName}, type, std::vector<uint32_t>(mx::Words(type), std::bit_cast<uint32_t>(1.f))});
                        continue;
                    }
                }
            } else {
                graph = SurfaceGraph(r, links, nullptr, o);
                if (graph.Graph.Outputs.empty()) continue;
            }
            if (multiply) {
                auto &nodes = graph.Graph.Nodes;
                ops::Link value{uint32_t(nodes.size()), 0};
                nodes.push_back({.Op = "geomcolor", .Output = alpha ? mx::Type::Color4 : mx::Type::Color3});
                if (alpha) {
                    nodes.push_back({.Op = "separate4", .Inputs = {{"in", value}}});
                    value = {uint32_t(nodes.size() - 1), 3};
                }
                if (!graph.Graph.Outputs.empty()) {
                    nodes.push_back({.Op = "multiply", .Inputs = {{"in1", graph.Graph.Outputs.front()}, {"in2", value}}});
                    value = {uint32_t(nodes.size() - 1), 0};
                }
                graph.Graph.Outputs = {value};
            }
            const auto direct = preview && !multiply && !graph.Images.empty() ? DirectRead(graph.Graph, graph.Images, graph.Graph.Outputs.front(), true) : std::nullopt;
            const auto values = block ? buffers.OpValues.Get(block->Block).subspan(graph.Base) : std::span<const uint32_t>{};
            if (direct && direct->Read.Image != InvalidSlot) {
                const auto &[read, uv] = *direct;
                const auto copy = [&](uint32_t offset, std::array<float, 4> fallback, uint32_t count = 4u) {
                    if (offset != InvalidOffset) std::memcpy(fallback.data(), values.data() + offset, count * sizeof(float));
                    return fallback;
                };
                const auto &out = graph.Graph.Nodes[graph.Graph.Outputs.front().Node];
                const auto &d = mx::Libraries().Declarations[std::get<uint32_t>(out.Op)];
                const auto width = mx::Words(d.Outputs.front().Type);
                auto file = preview->WriteImage(r, graph.Images[read.Image].Read.ImageEntity);
                if (!file) {
                    bake.Unbaked.push_back(std::move(file.error()));
                    continue;
                }
                bake.Textures.emplace(std::pair{material, input}, MaterialBake::TextureRead{std::move(*file), uv, read.Sampling, width == 3 ? "rgb" : std::string(1, "rgba"[read.Channel]), copy(read.Fallback, {}, d.Node == "image" ? width : 4u), copy(read.Scale, {1, 1, 1, 1}), copy(read.Bias, {})});
                continue;
            }
            const auto &compiled = ops::CompileShared(drivers, graph.Graph, ops::Domain::Texel);
            if (!compiled.Program) {
                bake.Unbaked.push_back(std::format("Material '{}' computes its {} from a node that does not evaluate on texels, so the {} exports as the material's value", owner.Name, name, name));
                continue;
            }
            const auto needs = compiled.Program->Needs;
            if (preview && (needs & (OpNeedsView | OpNeedsWorld))) {
                bake.Unbaked.push_back(std::format("Preview Surface cannot bake view or world coordinates for '{}' on '{}'", name, owner.Name));
                continue;
            }
            if (preview && (needs & OpNeedsTime)) bake.Unbaked.push_back(std::format("Preview Surface evaluates '{}' on '{}' at frame {}", name, owner.Name, frame));
            constexpr uint32_t MeshFields = OpNeedsPosition | OpNeedsNormal | OpNeedsTangent | OpNeedsIndex;
            // Lay the texels out by the only coordinates the program reads and by the first otherwise.
            const auto &attributes = compiled.Program->Attributes;
            const bool one_layout = ops::ReadsOneLayout(*compiled.Program);
            const auto uv = one_layout && !attributes.empty() ? attributes.front().Name : UvSetName(0);
            const bool grid = !(needs & MeshFields) && one_layout;
            const bool uniform = grid && attributes.empty() && !(needs & ~OpNeedsTime);
            const auto storage = preview ? (uniform ? gltf::BakeStorage::Uniform : gltf::BakeStorage::Texture) : gltf::StorageOf(input);
            if (storage == gltf::BakeStorage::None || (storage == gltf::BakeStorage::Uniform && !uniform)) {
                bake.Unbaked.push_back(std::format("Material '{}' computes its {}, which glTF does not hold{}, so it exports with the stored value", owner.Name, detail::SurfaceSockets[uint16_t(input)].Name, storage == gltf::BakeStorage::Uniform ? " as a texture" : ""));
                continue;
            }
            const auto held = ImagesOf(links.Plan, graph.Images) | std::views::transform([&](const MaterialImage &image) { return ImageOf(r, material, image); }) | std::ranges::to<std::vector>();
            // A bake larger than the images its graph reads holds nothing more.
            const auto detail = grid ? ImageDetail(graph.Graph, held, values, graph.Graph.Outputs.front()) : std::nullopt;
            const uint32_t extent = storage == gltf::BakeStorage::Uniform ? 1u : std::min(size, detail.value_or(size));
            baking.push_back({input, compiled, {buffers.OpValues.Buffer.Slot, base + graph.Base}, held | std::views::transform(&ImageValue::Texture) | std::ranges::to<std::vector>(), grid, extent, uv, builtin, {}});
        }
        if (preview) return;
        // glTF packs several inputs into one texture, so lay every input of a material out by one attribute and at one size.
        const auto first = std::ranges::find_if(baking, [](const auto &job) { return job.Grid && !job.Compiled.Program->Attributes.empty(); });
        if (first != baking.end()) {
            const auto uv = first->Uv;
            for (auto &job : baking) {
                job.Grid &= job.Uv == uv || job.Compiled.Program->Attributes.empty();
                job.Uv = uv;
            }
        }
        uint32_t extent = 0u;
        for (auto &job : baking) {
            // A job that lost its own layout reads its images between their texels.
            if (!job.Grid) job.Extent = size;
            extent = std::max(extent, job.Extent);
        }
        for (auto &job : baking)
            if (job.Extent > 1u) job.Extent = extent;
        const auto computed = baking | std::views::transform(&BakingInput::Input) | std::ranges::to<std::vector>();
        if (auto conflict = gltf::BakeConflict(r, material, computed)) {
            bake.Unbaked.push_back(std::format("{}, so the material exports with its values", *conflict));
            baking.clear();
        }
    };
    if (!preview) {
        const auto materials = MaterialsByIndex(r);
        std::vector<state::Entity> entities{std::from_range, r.view<const EvaluatedMesh>()};
        for (const auto [_, owned] : r.view<const GraphOwnedMesh>().each())
            if (r.valid(owned.MeshEntity)) entities.push_back(owned.MeshEntity);
        SortUnique(entities);
        for (const auto mesh : entities) {
            const auto &record = meshes.Get(GetMesh(r, mesh).GetStoreId());
            if (!record.TriangleData.Count) continue;
            std::vector<uint32_t> indices{std::from_range, meshes.Arenas().PrimitiveMaterials.Get(record.PrimitiveMaterials)};
            SortUnique(indices);
            for (const auto index : indices)
                if (index < materials.size() && materials[index] != state::Null) bindings.push_back({materials[index], mesh});
        }
    }
    const auto target = [&](BakingInput &job, BakedMaterial &binding, uint32_t id, const BakeTiles *tiles = nullptr) {
        auto &out = job.Targets[job.Grid ? InvalidStoreId : id];
        if (!out.Input) {
            const auto components = mx::Words(job.Compiled.Program->Outputs.front());
            out.Input = &bake.Inputs.emplace_back(job.Input, job.Grid ? state::Null : binding.Mesh, job.Extent, job.Extent, components);
            out.Input->Uv = job.Uv;
            out.Input->ApplyBaseFactor = job.ApplyBaseFactor;
            out.Tiles = tiles;
        }
        // Mesh-independent graphs bake the union of the tiles used by all bound meshes.
        if (job.Grid && tiles) {
            for (const auto &[tile, _] : *tiles) job.GridTiles.try_emplace(tile);
            out.Tiles = &job.GridTiles;
        }
        binding.Inputs.push_back(out.Input);
    };
    std::map<std::pair<uint32_t, std::string>, BakeLayouts> layouts;
    for (auto &binding : bindings) {
        auto &[material, mesh, inputs, slots, display] = binding;
        const auto *program = r.try_get<const MaterialProgram>(material);
        if (!display && (!program || (!program->Inputs && (!preview || !program->Displacement)))) continue;
        auto [it, first] = bakings.try_emplace(material);
        if (first) compile(material, program, display, it->second);
        if (it->second.empty()) continue;
        const auto id = !preview ? GetMesh(r, mesh).GetStoreId() : mesh == state::Null ? InvalidStoreId :
                                                                                         DrawnStoreId(r, mesh).value_or(InvalidStoreId);
        if (slots.size() > 1) SortUnique(slots);
        for (auto &job : it->second) {
            const bool uniform = job.Extent == 1 && job.Grid;
            if (!uniform && (id == InvalidStoreId || !meshes.Get(id).TriangleData.Count || meshes.FindTexcoords(id, job.Uv) == InvalidOffset)) {
                const auto &name = r.get<const Material>(material).Name;
                const auto field = detail::SurfaceSockets[uint32_t(job.Input)].Name;
                if (mesh == state::Null) bake.Unbaked.push_back(std::format("Unbound material '{}' uses its stored {} for Preview Surface", name, field));
                else bake.Unbaked.push_back(std::format("Mesh '{}' has no texture coordinates '{}', so material '{}' uses its stored {}", GetName(r, mesh), job.Uv, name, field));
            } else if (uniform || !preview) {
                target(job, binding, id);
            } else {
                auto &group = layouts[{id, job.Uv}];
                auto [entry, added] = group.Materials.try_emplace(material);
                auto &layout = entry->second;
                layout.Addresses |= !job.Grid;
                layout.Jobs.emplace_back(&job, &binding);
                if (added)
                    for (const auto slot : slots) group.Slots[slot].push_back(&layout);
            }
        }
    }
    for (auto &[key, group] : layouts) {
        IndexTiles(Mesh{meshes, key.first}, key.second, group);
        for (const auto &[material, layout] : group.Materials) {
            const auto &name = r.get<const Material>(material).Name;
            if (layout.Outside) bake.Unbaked.push_back(std::format("Preview Surface for '{}' has UVs outside tiles 1001–1100", name));
            if (layout.Tiles.empty()) bake.Unbaked.push_back(std::format("Preview Surface for '{}' has no UV triangles in the supported tiles", name));
            else
                for (const auto &[job, binding] : layout.Jobs) target(*job, *binding, key.first, &layout.Tiles);
        }
    }
    if (!preview) std::erase_if(bindings, [](const BakedMaterial &b) { return b.Inputs.empty(); });
    bake.Materials = std::move(bindings);
    if (bake.Inputs.empty()) return bake;
    ops::LinkCompiled(drivers);
    mtl::ComputeChain batch{meshes.BufferContext()};
    const BakeTiles single{{0, {}}};
    for (auto &[material, jobs] : bakings)
        for (const auto &job : jobs)
            for (auto &[id, target] : job.Targets) {
                auto input = target.Input;
                const uint32_t extent = job.Extent, components = input->Components, stride = ops::TexelStride(components);
                const bool texture = preview && extent > 1;
                const auto &tiles = target.Tiles ? *target.Tiles : single;
                const bool tiled = texture && (tiles.size() > 1 || !tiles.contains(0));
                const auto attributes = job.Grid ? std::vector<OpAttributeRef>{} : AttributeRefs(meshes, id, ops::Domain::Texel, job.Compiled.Program->Attributes | std::views::transform(ColumnOf) | std::ranges::to<std::vector>()) | std::ranges::to<std::vector>();
                std::string pattern;
                if (texture) {
                    const auto &m = r.get<const Material>(material);
                    // Leave room for the channel, tile, conflict suffix and atomic write's temporary filename.
                    pattern = std::format("{}_{}_{}", usd::PrimName(m.Name).substr(0, 160), m.Index, detail::SurfaceSockets[uint32_t(job.Input)].Name);
                    if (!job.Grid) pattern += std::format("_{}", id);
                    pattern = tiled ? preview->TilePattern(pattern + ".<UDIM>.exr") : pattern + ".exr";
                    if (tiled) input->File = "./" + pattern;
                }
                for (const auto &[tile, triangles] : tiles) {
                    const auto texels = uint64_t(extent) * extent;
                    const auto words = texels * stride;
                    const auto scratch = words + (job.Grid ? 0u : 2u * (texels + triangles.size()));
                    if (batch.Scratch.Buffer.UsedSize > 4 && batch.Scratch.Buffer.UsedSize + scratch * sizeof(float) > (128u << 20)) {
                        batch.Submit();
                        if (!bake.Error.empty()) return bake;
                        batch.ReleaseScratch();
                    }
                    const auto range = TakeScratch(batch, words);
                    const SlotOffset output{batch.Scratch.Buffer.Slot, range.Offset};
                    if (job.Grid) ops::RecordGrid(batch, drivers, job.Compiled, job.Values, job.Images, {extent, extent, 0u, tile}, output, float(frame), time);
                    else ops::RecordTexels(batch, drivers, meshes, id, job.Compiled, job.Values, attributes, job.Images, ops::RecordCover(batch, drivers.Pipelines, meshes, id, {meshes.FindTexcoords(id, job.Uv), extent, extent, extent, tile, triangles}), output, float(frame), time);
                    batch.AfterSubmit([=, &batch, &bake] {
                        const auto values = batch.Scratch.Buffer.GetSpan<float>(range);
                        if (texture) {
                            if (!bake.Error.empty()) return;
                            auto name = pattern;
                            if (tiled) name.replace(name.find(UdimToken), UdimToken.size(), std::to_string(UdimFirst + tile));
                            auto written = EncodeImageExr(values, extent, extent).and_then([&](const auto &bytes) { return preview->WriteAsset(name, bytes); });
                            if (!written) bake.Error = std::move(written.error());
                            else if (!tiled) input->File = *written;
                            return;
                        }
                        auto &out = input->Texels;
                        if (stride == components) out.assign_range(values);
                        else {
                            out.reserve(size_t(extent) * extent * components);
                            for (size_t i = 0; i < values.size(); i += stride) out.append_range(values.subspan(i, components));
                        }
                    });
                }
            }
    batch.Submit();
    return bake;
}

void RegisterMaterialGraphHandlers(state::Registry &r) {
    using state::On;
    r.Resources.emplace<MaterialPatterns>();
    auto &changes = r.Resources.emplace<MaterialGraphChanges>();
    // Removed materials still invalidate offsets in the shared pattern and image tables.
    changes.Changed.bind(r, state::Clearing::Explicit)
        .on<MaterialGraph>(On::Create | On::Update | On::Destroy)
        .on<GraphNode>(On::Create | On::Update)
        .on<GraphNodes>(On::Create | On::Update)
        .on<SubgraphNode>(On::Update)
        .on<SubgraphInterface>(On::Create | On::Update)
        .on<NodeInputs>(On::Update)
        .on<Op>(On::Update)
        .on<OpValueBlock>(On::Create | On::Update | On::Destroy)
        .on<Material>(On::Create | On::Update | On::Destroy)
        .on<Image>(On::Create | On::Update | On::Destroy)
        .on<Udim>(On::Create | On::Update | On::Destroy)
        .on<TextureUvs>(On::Create | On::Update);
    changes.Meshes.bind(r).on<MeshGeometryDirty>(On::Create | On::Update).on<EvaluatedMesh>(On::Create | On::Update).on<MeshHandle>(On::Create | On::Update).on<MeshMaterialAssignment>(On::Create | On::Update);
}

void NoteSharedInput(state::Registry &r, state::Entity node, uint16_t input) {
    r.Resources.get<MaterialGraphChanges>().Edited.emplace_back(node, input);
}

// Settle layouts before writing offsets. Several edits in a gesture can target the same input.
static void UpdateSharedInputs(state::Registry &r, MaterialGraphChanges &changes) {
    if (changes.Edited.empty()) return;
    SortUnique(changes.Edited);
    auto &values = r.Resources.get<GpuBuffers>().OpValues;
    for (const auto &key : changes.Edited) {
        const auto found = changes.Destinations.find(key);
        if (found == changes.Destinations.end()) continue;
        const auto [node, input] = key;
        const auto words = SocketWords(r, node, input);
        for (const auto offset : found->second) std::ranges::copy(words, values.GetMutable({offset, uint32_t(words.size())}).begin());
        NoteMaterialValues(r, node, input);
    }
    changes.Edited.clear();
}

const AnimationChannel *MaterialProgram::Binding::Channel(const state::Registry &r) const { return InputChannel(r, {Owner, Input}); }

void NoteMaterialValues(state::Registry &r, state::Entity node, uint16_t input) {
    auto &changes = r.Resources.get<MaterialGraphChanges>();
    if (changes.Displacement.contains({node, input})) r.Resources.get<MaterialPatterns>().DisplacementEdited = true;
    ++changes.Revision;
}
void NoteAllMaterialValues(state::Registry &r) {
    ++r.Resources.get<MaterialGraphChanges>().Revision;
    r.Resources.get<MaterialPatterns>().DisplacementEdited = true;
}
void NoteAttributeName(state::Registry &r) {
    r.Resources.get<MaterialGraphChanges>().Meshes.emplace(state::Document);
    NoteAllMaterialValues(r);
}
void UpdateFrameImages(state::Registry &r) {
    auto &changes = r.Resources.get<MaterialGraphChanges>();
    auto &patterns = r.Resources.get<MaterialPatterns>();
    const auto &textures = r.Resources.get<const TextureStore>();
    bool changed = false;
    for (auto reader : textures.Changed) {
        const auto destinations = patterns.Frames.find(reader->first);
        if (destinations == patterns.Frames.end()) continue;
        for (auto offset : destinations->second) patterns.Records->Update(BytesOf(reader->second->Address()), offset);
        changed = true;
    }
    if (!changed) return;
    ++changes.Revision;
    patterns.DisplacementEdited |= patterns.HasDisplacement;
}
void NotePatternImages(state::Registry &r, std::span<const state::Entity> images) {
    auto &changes = r.Resources.get<MaterialGraphChanges>().Changed;
    for (const auto image : images) changes.emplace(image);
}
std::vector<state::Entity> MaterialsWithImages(const state::Registry &r) {
    // A removed material stays in the set.
    return r.Resources.get<const MaterialGraphChanges>().WithImages | std::views::filter([&](state::Entity e) { return r.valid(e) && r.all_of<MaterialGraph>(e); }) | std::ranges::to<std::vector>();
}
ImageValue ImageOf(const state::Registry &r, state::Entity material, const MaterialImage &image) {
    if (image.Path.empty()) return DocumentImage(r, image);
    const auto *held = HeldOutput(r, material, image.Path, image.Output);
    return held ? ValueOf(*held) : NoImage;
}
uint64_t MaterialsRevision(const state::Registry &r) { return r.Resources.get<const MaterialGraphChanges>().Revision; }

void SettleMaterialGraphs(state::Registry &r) {
    auto &all_changes = r.Resources.get<MaterialGraphChanges>();
    auto &changes = all_changes.Changed;
    // Reuse the owner's programs but resolve patterns against local meshes.
    if (!OwnsShading(r)) {
        const auto revision = ShadingRegistry(r).Resources.get<const MaterialGraphChanges>().Revision;
        changes.clear();
        if (std::exchange(all_changes.Borrowed, revision) != revision) {
            WritePatterns(r);
            r.Resources.get<RenderChanges>().Materials.emplace(state::Document);
        }
        return;
    }
    if (!changes.empty() || AnyChanged(r.Resources.get<const RenderChanges>().Materials)) ++all_changes.Revision;
    if (changes.empty()) return UpdateSharedInputs(r, all_changes);
    std::vector<state::Entity> materials;
    std::set<state::Entity> subgraphs;
    for (const auto e : changes) {
        const auto *node = r.valid(e) ? r.try_get<const GraphNode>(e) : nullptr;
        const auto graph = node ? node->Graph : e;
        if (r.valid(graph) && r.all_of<Subgraph>(graph)) subgraphs.insert(graph);
        if (r.valid(graph) && r.all_of<MaterialGraph>(graph)) materials.push_back(graph);
        else if (r.valid(e) && r.all_of<MaterialProgram>(e)) r.remove<MaterialProgram>(e);
    }
    // Include all transitive readers of a changed subgraph.
    if (!subgraphs.empty()) {
        std::multimap<state::Entity, state::Entity> readers;
        for (const auto [node, use, owner] : r.view<const SubgraphNode, const GraphNode>().each()) {
            if (const auto source = UserSubgraph(use.SubgraphId); source != state::Null) readers.emplace(source, owner.Graph);
        }
        std::vector<state::Entity> pending{std::from_range, subgraphs};
        while (!pending.empty()) {
            const auto [begin, end] = readers.equal_range(pending.back());
            pending.pop_back();
            for (auto it = begin; it != end; ++it) {
                const auto owner = it->second;
                if (r.all_of<MaterialGraph>(owner)) materials.push_back(owner);
                else if (r.all_of<Subgraph>(owner) && subgraphs.insert(owner).second) pending.push_back(owner);
            }
        }
    }
    SortUnique(materials);
    CompileMaterials(r, materials);
    changes.clear();
    if (WritePatterns(r)) r.Resources.get<RenderChanges>().Materials.emplace(state::Document);
    r.Resources.get<MaterialPatterns>().DisplacementEdited = true;
    UpdateSharedInputs(r, all_changes);
}

// Material reads determine which UVs to generate before cooking. Bind their attribute storage
// once the cook has published its records and compaction has assigned the final instance slots.
void SyncAttributeRows(state::Registry &r, bool slots_changed) {
    auto &changes = r.Resources.get<MaterialGraphChanges>();
    auto &patterns = r.Resources.get<MaterialPatterns>();
    auto &store = r.Resources.get<MeshStore>();
    const auto &shading = ShadingRegistry(r);
    auto restructured = store.TakeRestructured();
    std::vector<AttributeColumn> outputs;
    if (r.all_of<RenderOutputs>(state::Document)) {
        for (auto e : r.view<const Viewport, const ViewCameraState>()) {
            const auto add = [&](const OutputField &field) {
                if (field.Source == OutputChannel::Primvar) outputs.push_back({field.Name, field.Type});
            };
            if (const auto *layout = r.get<const Viewport>(e).Writing) {
                for (const auto &placement : layout->Fields) add(placement.Field);
            } else add(PreviewField(r, e));
        }
    }
    const bool programs = changes.Meshes.contains(state::Document) || !patterns.Rows || outputs != patterns.OutputColumns;
    const bool meshes_changed = !changes.Meshes.empty();
    changes.Meshes.clear();
    if (!programs && !meshes_changed && !slots_changed && restructured.empty() && store.RecordCount() <= patterns.MeshRows) return;

    if (!patterns.Rows) patterns.Rows = std::make_unique<mtl::Buffer>(r.Resources.get<GpuBuffers>().Ctx, 0);
    uint32_t written = patterns.MeshRows;
    if (programs) {
        patterns.OutputColumns = std::move(outputs);
        patterns.HasBindings = false;
        if (!patterns.OutputColumns.empty() && !patterns.Records) patterns.Records = std::make_unique<mtl::Buffer>(r.Resources.get<GpuBuffers>().Ctx, 0);
        std::vector<AttributeColumn> columns(FirstUvColumn);
        columns[ColorColumn] = {std::string{ColorName}, AttributeType::Vec3};
        columns[OpacityColumn] = {std::string{OpacityName}, AttributeType::Float};
        columns[TangentColumn] = {std::string{TangentName}, AttributeType::Vec4};
        for (auto &name : TextureUvNames(shading)) columns.push_back({std::move(name), AttributeType::Vec2});
        if (patterns.Records) patterns.Records->SetUsedSize(patterns.AttributeStart * sizeof(uint32_t));
        ForEachPattern(r, [&](state::Entity, const MaterialCode &program, uint32_t index, const MaterialProgram &) {
            if (program.Attributes.empty()) return;
            std::vector<uint32_t> list{uint32_t(program.Attributes.size())};
            for (const auto &a : AttributesOf(shading, program)) {
                const auto column = ColumnOf(a);
                const auto found = std::ranges::find(columns, column);
                list.push_back(uint32_t(found - columns.begin()));
                if (found == columns.end()) columns.push_back(column);
            }
            const auto first = patterns.Records->Count<uint32_t>();
            patterns.Records->Update(BytesOf(list), first * sizeof(uint32_t));
            patterns.Records->GetMutableSpan<MaterialPattern>({index, 1})[0].Program.Attributes = {patterns.Records->Slot, first + 1u};
        });
        if (patterns.Records) patterns.BindingStart = patterns.Records->Count<uint32_t>();
        for (const auto &column : patterns.OutputColumns)
            if (!std::ranges::contains(columns, column)) columns.push_back(column);
        if (columns != patterns.Columns) written = 0u;
        patterns.Columns = std::move(columns);
    }

    const auto width = uint32_t(patterns.Columns.size()), count = store.RecordCount();
    const auto write = [&](uint32_t row, uint32_t mesh, std::span<const AttributeSource> sources) {
        std::ranges::copy(AttributeRefs(store, mesh, ops::Domain::Surface, patterns.Columns, sources), patterns.Rows->GetMutableSpan<OpAttributeRef>({row * width, width}).begin());
    };
    if (patterns.Rows->Count<OpAttributeRef>() < count * width) patterns.Rows->SetCount<OpAttributeRef>(count * width);
    const bool moved = written == 0u || count > patterns.MeshRows;
    patterns.MeshRows = std::max(patterns.MeshRows, count);
    SortUnique(restructured);
    for (const auto mesh : restructured)
        if (mesh < written) write(mesh, mesh, {});
    for (auto mesh = written; mesh < count; ++mesh) write(mesh, mesh, {});

    // Programs and RenderVars share one placement binding per instance slot.
    if (patterns.Records && (patterns.BindingStart > patterns.AttributeStart || !patterns.OutputColumns.empty()) && (programs || moved || meshes_changed || slots_changed)) {
        auto &buffer = *patterns.Records;
        buffer.SetUsedSize(patterns.BindingStart * sizeof(uint32_t));
        std::vector<PatternBinding> bindings;
        std::vector<AttributeSource> sources;
        auto rows = patterns.MeshRows;
        const auto bind = [&](const PlacedEntities &placed) {
            const auto &block = r.BlockAt(placed.First);
            for (uint32_t k = 0; k < placed.Nodes.size(); ++k) {
                if (placed.Nodes[k].MeshEntity == state::Null) continue;
                const auto *draw = r.try_get<const RenderInstance>(r.BlockEntity(block, k, 0));
                const auto drawn = draw ? DrawnStoreId(r, draw->Entity) : std::nullopt;
                if (!drawn) continue;
                sources.clear();
                for (auto i = k; i != InvalidOffset; i = placed.Nodes[i].Placer) {
                    const auto &source = placed.Nodes[i];
                    if (source.At == InvalidOffset) continue;
                    const auto points = r.get<const ObjectGeometry>(source.Source).Entity;
                    if (r.get<const GraphPlacements>(points).SurfacePreview) continue;
                    const auto mesh = GetMesh(r, points);
                    if (mesh.VertexCount()) sources.push_back({mesh.GetStoreId(), source.At == OwnPlacement ? InvalidOffset : *mesh.VertexAt(source.At)});
                }
                if (sources.empty()) continue;
                if (bindings.empty()) bindings.assign(r.Resources.get<const GpuBuffers>().Instances.Owners.size(), {InvalidOffset, 0u});
                patterns.Rows->SetCount<OpAttributeRef>((rows + 1u) * width);
                write(rows, *drawn, sources);
                auto *out = bindings.data() + draw->BufferIndex;
                const auto [mesh, point] = sources.back();
                if (point == InvalidOffset) {
                    for (auto v : Mesh{store, mesh}.vertices()) *out++ = {rows, *v};
                } else std::fill_n(out, block.Count, PatternBinding{rows, 0u});
                ++rows;
            }
        };
        if (!r.view<const GraphPlacements>().empty())
            for (const auto &[_, placed] : r.view<const PlacedEntities>().each()) bind(placed);
        patterns.HasBindings = !bindings.empty();
        buffer.Update(BytesOf(bindings), buffer.UsedSize);
        ForEachPattern(r, [&](state::Entity, const MaterialCode &, uint32_t index, const MaterialProgram &) {
            buffer.GetMutableSpan<MaterialPattern>({index, 1})[0].BindingOffset = bindings.empty() ? InvalidOffset : patterns.BindingStart;
        });
        r.Resources.get<RenderChanges>().Materials.emplace(state::Document);
    } else if (programs) r.Resources.get<RenderChanges>().Materials.emplace(state::Document);
}

MaterialReads MaterialReadsOf(const state::Registry &r, uint32_t material, uint32_t debug_channels) {
    const auto &shading = ShadingRegistry(r);
    const auto &m = GetMaterials(r)[material];
    const auto entity = MaterialAt(shading, material);
    const auto *program = entity == state::Null ? nullptr : shading.try_get<const MaterialProgram>(entity);
    MaterialReads reads;
    const bool frame = program && (program->Inputs & FrameInputs);
    const auto uvs = TextureUvNames(shading);
    ForEachTextureUv(m, debug_channels, frame, [&](uint32_t uv) { reads.push_back(uvs[uv]); });
    // Horizontal displacement follows the first coordinates.
    if (m.DisplacementUV != vec2{} || (program && program->Displacement && program->Displacement->Words == 3u)) reads.push_back(UvSetName(0));
    const auto add = [&](const MaterialCode &code) {
        for (auto &a : AttributesOf(shading, code)) reads.push_back(std::move(a.Name));
        if (code.Needs & OpNeedsTangent) reads.emplace_back(TangentName);
        if (code.Needs & OpNeedsColor) reads.insert(reads.end(), {std::string{ColorName}, std::string{OpacityName}});
    };
    if (program) {
        add(*program);
        if (program->Displacement) add(*program->Displacement);
    }
    if (m.MeshColor) reads.emplace_back(ColorName);
    if (m.MeshOpacity && m.AlphaMode != MaterialAlphaMode::Opaque) reads.emplace_back(OpacityName);
    if (ReadsTangentFrame(m, debug_channels, frame) || Shows(debug_channels, DebugChannel::TangentW)) reads.emplace_back(TangentName);
    SortUnique(reads);
    return reads;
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
    const auto socket = uint16_t(DefinitionOf(OpOf(r, plan, node).Node)->Inputs);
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
        ops::LinkCompiled(drivers);
        if (compiled.Program) {
            value.emplace(material, MaterialProgram{{.Program = *compiled.Index, .Needs = compiled.Program->Needs, .Inputs = PbrInputBit(PbrInput::BaseColor), .Words = 3u, .Base = graph.Base, .Images = ImagesOf(plan, graph.Images), .Attributes = compiled.Program->Attributes}});
        }
    }
    if (WritePatterns(borrower)) borrower.Resources.get<RenderChanges>().Materials.emplace(state::Document);
}
} // namespace graph
