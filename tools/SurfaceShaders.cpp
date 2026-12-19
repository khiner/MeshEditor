#include "Paths.h"
#include "materialx/Flatten.h"
#include "materialx/MetalSource.h"
#include "materialx/Surface.h"

#include <algorithm>
#include <bit>
#include <format>
#include <fstream>

namespace {
using namespace mx;

// The graph reads the same sampled inputs as the inspector and authored material graphs.
std::string Input(size_t model, std::string_view name) {
    static const std::map<std::string_view, std::string_view> sources{
        {"BaseColor", "cl.BaseColor.rgb"},
        {"Alpha", "cl.BaseColor.a"},
        {"Normal", "cl.N"},
        {"ClearcoatNormal", "cl.ClearcoatN"},
        {"Tangent", "cl.Normal.t"},
        {"CoatTangent", "cl.CoatT"},
        {"Specular", "cl.SpecularWeight"},
        {"Emissive", "emission"},
        {"EmissiveStrength", "ctx.Value(PbrInput::EmissiveStrength, m.EmissiveStrength)"},
        {"AttenuationColor", "ctx.Value(PbrInput::AttenuationColor, float3(m.Volume.AttenuationColor))"},
        {"AttenuationDistance", "ctx.Value(PbrInput::AttenuationDistance, m.Volume.AttenuationDistance)"},
        {"FilmIor", "ctx.Value(PbrInput::FilmIor, m.Iridescence.Ior)"},
        {"AnisotropyRotation", "0.f"},
        {"CoatIor", "max(ctx.Value(PbrInput::CoatIor, o.CoatIor), 1e-4f)"},
        {"DiffuseRoughness", "EnableDiffuseRoughness ? ctx.Value(PbrInput::DiffuseRoughness, o.DiffuseRoughness) : 0.f"},
        {"CoatAnisotropy", "EnableAnisotropy ? saturate(ctx.Value(PbrInput::CoatAnisotropy, o.CoatAnisotropy)) : 0.f"},
        {"FuzzWeight", "EnableFuzz ? ctx.Value(PbrInput::FuzzWeight, o.FuzzWeight) : 0.f"},
        {"SubsurfaceWeight", "EnableDiffuseTrans ? saturate(ctx.Value(PbrInput::SubsurfaceWeight, o.SubsurfaceWeight)) : 0.f"},
        {"useSpecularWorkflow", "int(m.SpecularWorkflow)"},
        {"geometry_thin_walled", "cl.Thickness == 0.f"},
        {"opacityMode", "int(m.Presence)"},
        {"opacityThreshold", "m.AlphaCutoff"},
        {"alpha_mode", "int(m.AlphaMode)"},
        {"alpha_cutoff", "m.AlphaCutoff"},
    };
    for (const auto &[id, type, names] : SurfaceInputs)
        if (names[model] == name) {
            if (auto it = sources.find(id); it != sources.end()) return std::string(it->second);
            if (names[0].empty()) {
                const auto field = id == "Scatter" ? "TransmissionScatter" : id == "ScatterAnisotropy" ? "TransmissionScatterAnisotropy" :
                                                                                                         id;
                return std::format("ctx.Value(PbrInput::{}, o.{})", id, field);
            }
            return std::format("cl.{}", id);
        }
    return std::string(sources.at(name));
}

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

struct Compiler {
    const Library &Lib;
    std::vector<uint32_t> Definitions;
    std::vector<std::string_view> Functions;
    std::string Code, Volume;
    void Graph(size_t model) {
        const auto name = mx::SurfaceShaders[model];
        const bool gltf = name == "gltf_pbr", open = name == "open_pbr_surface";
        const auto declarations = NodeDeclarations(Lib, name);
        if (declarations.empty()) throw std::runtime_error(std::format("Missing MaterialX surface {}", name));
        const auto id = declarations.front();
        const auto &surface = Lib.Declarations.at(id);
        const auto graph = Flatten(Lib, id);
        const auto linked = [&](uint32_t n, std::string_view key, std::string_view input) {
            const auto &node = graph.Nodes[n];
            const auto &op = Lib.Declarations[node.Declaration];
            const auto *port = std::get_if<InterfaceInput>(&node.Inputs.at(PortOf(op, key)));
            return port && surface.Inputs[port->Input].Name == input;
        };
        // A linear combination of lobes can be projected onto each leaf independently.
        // Keep the throughput of both branches in every projection, including shared subgraphs.
        using Projection = std::map<uint32_t, std::string>;
        std::vector<Projection> basis(graph.Nodes.size());
        std::optional<uint32_t> transmissionLeaf;
        bool exitFound = false;
        std::vector<std::vector<std::string>> args;
        std::vector<std::vector<std::string>> values;
        // A ray traversing the medium between two hits needs only the VDF inputs.
        std::vector<bool> medium(graph.Nodes.size());
        for (size_t n = graph.Nodes.size(); n-- > 0;) {
            const auto &node = graph.Nodes[n];
            if (Lib.Declarations[node.Declaration].Outputs[0].Type == Type::Vdf) medium[n] = true;
            if (medium[n])
                for (auto &input : node.Inputs)
                    if (auto *link = std::get_if<NodeOutput>(&input)) medium[link->Node] = true;
        }
        const auto source = [&](const Port &p, const Source &s, bool volume) {
            if (auto *v = std::get_if<Value>(&s)) return Literal(p, *v);
            if (auto *in = std::get_if<InterfaceInput>(&s)) return volume ? surface.Inputs.at(in->Input).Name : Input(model, surface.Inputs.at(in->Input).Name);
            const auto out = std::get<NodeOutput>(s);
            return values.at(out.Node).at(out.Output);
        };
        Code += std::format("{}__attribute__((always_inline)) inline void {}(thread PbrClosure &cl, const thread PbrContext &ctx, float3 emission) {{\n", gltf ? "template<bool Fused = false>\n" : "", name);
        Code += R"(    using namespace pbrlib;
    device const auto &m = *cl.Material;
    device const auto &o = m.OpenPbr;
    const ClosureData indirect{CLOSURE_TYPE_INDIRECT, {}, cl.V, cl.N};
    const ClosureData transmit{CLOSURE_TYPE_TRANSMISSION, {}, cl.V, cl.N};
    const ClosureData emit{CLOSURE_TYPE_EMISSION, {}, cl.V, cl.N};
)";
        for (uint32_t i = 0; i < graph.Nodes.size(); ++i) {
            const auto &node = graph.Nodes[i];
            const auto &d = Lib.Declarations[node.Declaration];
            const auto &impl = Lib.Implementations[node.Declaration];
            const auto &k = d.Node;
            auto &a = args.emplace_back();
            auto &out = values.emplace_back();
            for (uint32_t j = 0; j < d.Inputs.size(); ++j) a.push_back(source(d.Inputs[j], node.Inputs[j], medium[i]));
            const auto arg = [&](std::string_view key) -> std::string & { return a.at(PortOf(d, key)); };
            const auto child = [&](size_t j) { return std::get<NodeOutput>(node.Inputs.at(j)).Node; };
            const auto var = std::format("v{}", i);
            const auto type = d.Outputs[0].Type;
            if (k == "surface") {
                Code += std::format("    cl.Emission = {};\n    cl.Opacity = {};\n", arg("edf"), arg("opacity"));
                for (auto &[leaf, result] : basis.at(child(0))) {
                    const auto &op = Lib.Declarations[graph.Nodes[leaf].Declaration];
                    const auto get = [&](std::string_view port) { return args[leaf].at(PortOf(op, port)); };
                    const auto response = result + ".response";
                    const auto &kind = op.Node;
                    if (kind == "oren_nayar_diffuse_bsdf" && gltf) Code += std::format("    cl.DiffuseTransmissionWeight = {} * cl.DiffuseTransmission * cl.DiffuseTransmissionColor;\n    cl.DiffuseWeight = {} * (1.f - cl.DiffuseTransmission) * {};\n", response, response, get("color"));
                    else if (kind == "oren_nayar_diffuse_bsdf") Code += std::format("    AddDiffuse(cl, {}, {}, {}, {});\n", response, get("color"), get("roughness"), get("energy_compensation"));
                    else if (kind == "translucent_bsdf") Code += std::format("    cl.DiffuseTransmissionWeight += {};\n", response);
                    else if (kind == "subsurface_bsdf") Code += std::format("    AddSubsurface(cl, {}, {} * ctx.In.WorldScale, {});\n", response, get("radius"), get("anisotropy"));
                    else if (kind == "sheen_bsdf") Code += std::format("    AddSheen(cl, {}, {}, {});\n", response, get("roughness"), get("mode"));
                    else if (kind == "dielectric_bsdf" && get("scatter_mode") == "1") {
                        Code += std::format("    cl.TransmissionWeight = {};\n", response);
                        Code += std::format("    cl.TransmissionTint = {};\n", get("tint"));
                        if (open) Code += std::format("    cl.Ior = {};\n", get("ior"));
                    } else {
                        const bool coat = linked(leaf, "weight", open ? "coat_weight" : "clearcoat");
                        const bool metal = kind == "generalized_schlick_bsdf" && (open || linked(leaf, "color0", "base_color"));
                        const auto film = get("thinfilm_thickness") + ", " + get("thinfilm_ior");
                        std::string fd;
                        if (kind == "generalized_schlick_bsdf") fd = std::format("mx_init_fresnel_schlick({}, {}, {}, {}, {})", get("color0"), get("color82"), get("color90"), get("exponent"), film);
                        else if (kind == "conductor_bsdf") fd = std::format("mx_init_fresnel_conductor({}, {}, {})", get("ior"), get("extinction"), film);
                        else if (kind == "dielectric_bsdf") fd = std::format("mx_init_fresnel_dielectric({}, {})", get("ior"), film);
                        else throw std::runtime_error(op.Name);
                        Code += std::format("    AddReflection<{}, {}>(cl, {}, {}, {});\n", coat, metal, response, get("roughness"), fd);
                    }
                }
                continue;
            }
            if (Distribution(type)) {
                const auto &function = std::get<Native>(impl).Function;
                if (!std::ranges::contains(Functions, function)) Functions.push_back(function);
            }
            if (type == Type::Bsdf && d.Inputs[0].Type == Type::Bsdf) {
                // The innermost reflection above transmission is encountered again on exit.
                if (!exitFound && transmissionLeaf && k == "layer" && basis[child(1)].contains(*transmissionLeaf)) {
                    Code += std::format("    cl.ExitThroughput = {}.throughput.x;\n", a[0]);
                    exitFound = true;
                }
                for (size_t j = 0; j < d.Inputs.size(); ++j)
                    if (d.Inputs[j].Type == Type::Bsdf) basis[i].insert_range(basis[child(j)]);
                for (auto &[leaf, dest] : basis[i]) {
                    dest = std::format("{}_{}", var, leaf);
                    auto inputs = a;
                    for (size_t j = 0; j < d.Inputs.size(); ++j)
                        if (d.Inputs[j].Type == Type::Bsdf) {
                            const auto &parts = basis[child(j)];
                            inputs[j] = parts.contains(leaf) ? parts.at(leaf) : std::format("BSDF{{0, {}.throughput}}", parts.begin()->second);
                        }
                    Code += std::format("    BSDF {}; {}(indirect", dest, std::get<Native>(impl).Function);
                    for (auto &input : inputs) Code += ", " + input;
                    Code += ", " + dest + ");\n";
                }
                out.push_back(basis[i].begin()->second);
                continue;
            }
            if (Distribution(type)) {
                // glTF diffuse transmission has its own color. Project the common weight
                // onto unit color, then apply each color once at the surface output.
                const bool diffuse = gltf && k == "oren_nayar_diffuse_bsdf";
                if (type == Type::Bsdf) basis[i][i] = var;
                const auto &function = std::get<Native>(impl).Function;
                const bool transmission = type == Type::Vdf || (k == "dielectric_bsdf" && arg("scatter_mode") == "1");
                if (gltf && k == "generalized_schlick_bsdf" && !linked(i, "color0", "base_color")) arg("color0") = "(Fused ? cl.SpecularColor : " + arg("color0") + ")";
                if (type == Type::Vdf) {
                    Volume += std::format("    return {{{}, {}, {}}};\n}}\n", arg("absorption"), arg("scattering"), arg("anisotropy"));
                    Code += std::format("    cl.Medium = OpenPbrMedium({}, {}, {}, {});\n", Input(model, "transmission_color"), Input(model, "transmission_depth"), Input(model, "transmission_scatter"), Input(model, "transmission_scatter_anisotropy"));
                    a = {"cl.Medium.Absorption * cl.VolumeDistance", "cl.Medium.Scattering", "cl.Medium.Anisotropy"};
                }
                Code += std::format("    {} {}{{}}; {}({}", type == Type::Edf ? "EDF" : "BSDF", var, function, type == Type::Edf ? "emit" : transmission ? "transmit" :
                                                                                                                                                           "indirect");
                if (transmission && type == Type::Bsdf) transmissionLeaf = i;
                for (size_t j = 0; j < a.size(); ++j) Code += ", " + (diffuse && d.Inputs[j].Name == "color" ? "float3(1.f)" : a[j]);
                Code += ", " + var + ");\n";
                out.push_back(var);
                continue;
            }
            if (k == "normal" || k == "tangent" || k == "bitangent" || k == "normalmap") {
                out.push_back(k == "normal" ? "cl.Normal.ng" : k == "tangent" ? "cl.Normal.t" :
                                  k == "bitangent"                            ? "cl.Normal.b" :
                                                                                "cl.N");
                continue;
            }
            auto &body = medium[i] ? Volume : Code;
            for (const auto &port : d.Outputs) {
                out.push_back(d.Outputs.size() == 1 ? var : var + "_" + port.Name);
                body += std::format("    {} {}; ", MetalType(port.Type), out.back());
            }
            body += Call(Lib, node.Declaration, a, out, Definitions) + "\n";
        }
        Code += "}\n";
    }
};
} // namespace
int main(int, char **argv) {
    Paths::Init(std::filesystem::path(argv[1]).parent_path(), {});
    mx::Library pbr;
    const auto &lib = mx::Libraries();
    Compiler compiler{lib};
    for (size_t model = 0; model < mx::SurfaceShaders.size(); ++model) compiler.Graph(model);
    // Include integrator entry points in addition to the functions called by the surface graphs.
    compiler.Functions.insert(compiler.Functions.end(), {"mx_add_bsdf", "mx_ggx_dir_albedo", "mx_fresnel_schlick", "mx_zeltner_sheen_importance_sample"});
    const auto defs = mx::LoadShaderFunctions(pbr, argv[1], compiler.Functions);
    // Expose the closure context and Fresnel model to Metal constant folding.
    for (auto &def : pbr.Definitions) {
        auto &t = def.Text;
        // Both mx_math.metal and mx_microfacet.glsl define pi. Keep the Metal constant.
        if (t.starts_with("#define M_PI ") && !t.starts_with("#define M_PI M_PI_F")) t.clear();
        if (t.starts_with("void ") || t.starts_with("float") || t.starts_with("FresnelData ")) {
            if (t.starts_with("float3 mx_fresnel_airy(")) t.insert(0, "__attribute__((noinline)) ");
            else t.insert(0, "__attribute__((always_inline)) inline ");
        }
    }
    constexpr std::string_view context = R"(

namespace pbrlib {
// Project the responses onto unit illumination. The integrators supply the incident light.
struct BSDF { float3 response = 0, throughput = 1; };
using VDF = BSDF;
using EDF = float3;
template<class F> inline float3 mx_environment_radiance(float3, float3, float3, float2, int, F) { return float3(1); }
inline float3 mx_environment_irradiance(float3) { return float3(1); }
template<class F> inline float3 mx_surface_transmission(float3, float3, float3, float2, int, F, float3 tint) { return tint; }
#define DIRECTIONAL_ALBEDO_METHOD 0
#define AIRY_FRESNEL_ITERATIONS 2
)";
    std::ofstream(argv[2]) << "#pragma once\n"
                           << mx::MetalSource(pbr, defs, context, "PBRLIB") << R"(
#undef AIRY_FRESNEL_ITERATIONS
#undef DIRECTIONAL_ALBEDO_METHOD
#undef M_PI
#undef M_PI_INV
#undef M_FLOAT_EPS
struct Volume {
    float3 Absorption, Scattering;
    float Anisotropy;
};
inline Volume OpenPbrMedium(float3 transmission_color, float transmission_depth, float3 transmission_scatter, float transmission_scatter_anisotropy) {
    if (transmission_depth <= 0.f) return {};
    transmission_color = max(transmission_color, 1e-30f);
)" << compiler.Volume << "}\n";
    std::ofstream(argv[3]) << mx::MetalSource(lib, compiler.Definitions, "namespace surfaces {\n", "SURFACE") << compiler.Code << "}\n";
}
