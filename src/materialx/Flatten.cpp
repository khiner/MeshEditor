#include "materialx/Flatten.h"
#include "Variant.h"

#include <algorithm>
#include <array>
#include <bit>
#include <format>

namespace mx {
std::string Literal(const Port &p, const Value &v) {
    if (auto *s = std::get_if<std::string>(&v)) {
        const auto it = std::ranges::find(p.EnumNames, *s);
        if (it == p.EnumNames.end()) throw std::runtime_error(p.Name + " " + *s);
        return std::to_string(it - p.EnumNames.begin());
    }
    const auto &bits = std::get<std::vector<uint32_t>>(v);
    if (bits.empty()) return "{}";
    if (p.Type == Type::Boolean) return bits[0] ? "true" : "false";
    if (p.Type == Type::Integer) return std::to_string(int32_t(bits[0]));
    std::string value;
    for (auto word : bits) value += std::format("{}{}f", value.empty() ? "" : ", ", std::format("{:#}", std::bit_cast<float>(word)));
    return bits.size() == 1 ? value : std::format("float{}({})", bits.size(), value);
}

namespace {
// Inline dependencies in flat and resolve interface references against the supplied sources.
std::vector<Source> Inline(const Library &lib, std::span<const GraphNode> nodes, std::span<const Source> outputs, std::span<const Source> interface, FlatGraph &flat) {
    const auto resolve = [&](const Source &source, const auto &expand) {
        return std::visit(
            overloaded{
                [](const Value &value) { return Source{value}; },
                [&](InterfaceInput in) { return interface[in.Input]; },
                [&](NodeOutput out) { return expand(out.Node)[out.Output]; },
            },
            source
        );
    };
    std::vector<std::optional<std::vector<Source>>> node_outputs(nodes.size());
    const auto expand = [&](this const auto &self, uint32_t n) -> const std::vector<Source> & {
        if (node_outputs[n]) return *node_outputs[n];
        const auto &node = nodes[n];
        const auto &ports = lib.Declarations[node.Declaration].Inputs;
        std::vector<std::optional<Source>> set(ports.size());
        for (const auto &input : node.Inputs) set[input.Input] = resolve(input.Source, self);
        const auto unset = [&](const Port &port) {
            if (!port.DefaultGeomProp) return Source{port.Default};
            return Inline(lib, std::span{&lib.GeomProps[*port.DefaultGeomProp], 1}, std::array{Source{NodeOutput{0, 0}}}, {}, flat)[0];
        };
        std::vector<Source> inputs;
        for (size_t i = 0; i < ports.size(); ++i) inputs.push_back(set[i] ? std::move(*set[i]) : unset(ports[i]));
        if (const auto *graph = std::get_if<Graph>(&lib.Implementations[node.Declaration])) {
            node_outputs[n] = Inline(lib, graph->Nodes, graph->Outputs, inputs, flat);
        } else {
            const auto index = uint32_t(flat.Nodes.size());
            const auto output_count = uint32_t(lib.Declarations[node.Declaration].Outputs.size());
            flat.Nodes.push_back({node.Declaration, std::move(inputs)});
            node_outputs[n].emplace();
            for (uint32_t o = 0; o < output_count; ++o) node_outputs[n]->push_back(NodeOutput{index, o});
        }
        return *node_outputs[n];
    };
    std::vector<Source> result;
    for (const auto &output : outputs) result.push_back(resolve(output, expand));
    return result;
}
} // namespace

FlatGraph Flatten(const Library &lib, uint32_t declaration) {
    const auto &d = lib.Declarations[declaration];
    GraphNode root{.Declaration = declaration};
    std::vector<Source> interface;
    for (uint32_t i = 0; i < d.Inputs.size(); ++i) {
        root.Inputs.push_back({i, InterfaceInput{i}});
        interface.push_back(InterfaceInput{i});
    }
    std::vector<Source> outputs;
    for (uint32_t o = 0; o < d.Outputs.size(); ++o) outputs.push_back(NodeOutput{0, o});
    FlatGraph flat;
    flat.Outputs = Inline(lib, std::span{&root, 1}, outputs, interface, flat);
    return flat;
}

FlatGraph LayeredBase(const Library &lib) {
    FlatGraph graph;
    const auto add = [&](const char *name, std::initializer_list<std::pair<const char *, Source>> links) {
        const auto id = lib.DeclarationsByName.at(name);
        const auto &d = lib.Declarations[id];
        auto &node = graph.Nodes.emplace_back(FlatNode{id});
        for (const auto &p : d.Inputs) node.Inputs.emplace_back(p.Default);
        for (const auto &[port, source] : links) node.Inputs.at(PortOf(d, port)) = source;
        return NodeOutput{uint32_t(graph.Nodes.size() - 1), 0};
    };
    const InterfaceInput color{0}, f0{1}, width{2}, metal{3};
    const auto schlick = [&](InterfaceInput reflectance) {
        return add("ND_generalized_schlick_bsdf", {{"color0", reflectance}, {"roughness", width}});
    };
    const auto matte = add("ND_oren_nayar_diffuse_bsdf", {{"color", color}});
    const auto layer = add("ND_layer_bsdf", {{"top", schlick(f0)}, {"base", matte}});
    const auto mix = add("ND_mix_bsdf", {{"fg", schlick(color)}, {"bg", layer}, {"mix", metal}});
    graph.Outputs = {layer, mix};
    add("ND_surface", {{"bsdf", mix}});
    return graph;
}

std::string Composition::Operation::Emit(std::string_view result, bool transmission) const {
    const bool edf = Decl->Outputs.front().Type == Type::Edf;
    auto call = std::format("    {} {}{{}}; {}({}", edf ? "EDF" : "BSDF", result, Function, edf ? "emit" : (transmission ? "transmit" : "indirect"));
    for (const auto &arg : Inputs) call += ", " + arg;
    return call + std::format(", {});\n", result);
}

std::string Composition::Operation::Fresnel() const {
    const auto film = Arg("thinfilm_thickness") + ", " + Arg("thinfilm_ior");
    if (Decl->Node == "dielectric_bsdf") return std::format("mx_init_fresnel_dielectric({}, {})", Arg("ior"), film);
    if (Decl->Node == "conductor_bsdf") return std::format("mx_init_fresnel_conductor({}, {}, {})", Arg("ior"), Arg("extinction"), film);
    if (Decl->Node == "generalized_schlick_bsdf") return std::format("mx_init_fresnel_schlick({}, {}, {}, {}, {})", Arg("color0"), Arg("color82"), Arg("color90"), Arg("exponent"), film);
    throw std::runtime_error(Decl->Name);
}

std::vector<std::string> Composition::Weights(uint32_t root, std::string &code) const {
    // For fixed throughput, add, mix, multiply and layer are linear in their child responses.
    // Apply the same library function to one incoming edge at a time, keeping the actual
    // throughputs. Accumulate fan-out before visiting the child, once per edge, not once per path.
    std::vector<std::string> weights(Nodes.size());
    weights[root] = "float3(1)";
    for (uint32_t i = root + 1; i-- > 0;) {
        if (weights[i].empty()) continue;
        const auto &op = Nodes[i];
        if (op.Children.empty()) continue;
        Operation edge{op.Decl, op.Function, op.Inputs};
        for (auto [slot, child] : op.Children) {
            for (auto [j, _] : op.Children)
                edge.Inputs[j] = std::format("BSDF{{{}, {}.throughput}}", j == slot ? weights[i] : "float3(0)", op.Inputs[j]);
            const auto result = std::format("w{}_{}", i, slot);
            code += edge.Emit(result);
            auto &weight = weights[child];
            if (weight.empty()) weight = result + ".response";
            else code += std::format("    {} += {}.response;\n", weight, result);
        }
    }
    return weights;
}
} // namespace mx
