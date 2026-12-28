#include "Paths.h"
#include "materialx/Flatten.h"
#include "materialx/MetalSource.h"
#include "materialx/Surface.h"

#include <algorithm>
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
        {"Tangent", "cl.AnisotropicT"},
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

struct Compiler {
    const Library &Lib;
    std::vector<uint32_t> Definitions;
    std::vector<std::string_view> Functions;
    std::string Code, Volume, Fields;
    void Graph(size_t model) {
        const bool layered = model == mx::SurfaceShaders.size();
        const std::string_view name = layered ? "layered_base" : mx::SurfaceShaders[model];
        const bool gltf = name == "gltf_pbr", open = name == "open_pbr_surface";
        const auto declarations = NodeDeclarations(Lib, layered ? "surface" : name);
        if (declarations.empty()) throw std::runtime_error(std::format("Missing MaterialX surface {}", name));
        const auto id = declarations.front();
        const auto &surface = Lib.Declarations.at(id);
        const auto graph = layered ? LayeredBase(Lib) : Flatten(Lib, id);
        const auto linked = [&](uint32_t n, std::string_view key, std::string_view input) {
            const auto &node = graph.Nodes[n];
            const auto &op = Lib.Declarations[node.Declaration];
            const auto *port = std::get_if<InterfaceInput>(&node.Inputs.at(PortOf(op, key)));
            return !layered && port && surface.Inputs[port->Input].Name == input;
        };
        Composition composition(graph.Nodes.size());
        std::vector<bool> transmitting(graph.Nodes.size());
        std::map<std::string, std::string> captured;
        std::string direct;
        std::map<std::string_view, uint32_t> counts;
        std::map<std::vector<std::string>, std::pair<std::string, std::string>> schlick;
        const auto capture = [&](const std::string &expr, std::string_view type) -> std::string {
            if (expr.starts_with("cl.") || expr.starts_with("float3(") || expr == "false" || expr == "true" || std::isdigit(expr.front())) return expr;
            const auto [it, fresh] = captured.try_emplace(expr);
            if (fresh) {
                it->second = std::format("d{}_{}", type, counts[type]++);
                const auto field = std::format("    {} {};\n", type, it->second);
                if (!Fields.contains(field)) Fields += field;
                Code += std::format("    cl.Direct.{} = {};\n", it->second, expr);
            }
            return "cl.Direct." + it->second;
        };
        bool exitFound = false;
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
            if (layered) {
                if (p.DefaultGeomProp) return std::string(p.Name == "normal" ? "cl.N" : "cl.Normal.t");
                if (p.Type == Type::Edf) return std::string("float3(0)");
                if (auto *in = std::get_if<InterfaceInput>(&s))
                    return std::string(std::array{"cl.BaseColor.rgb", "cl.SpecularColor", "float2(cl.Roughness * cl.Roughness)", "cl.Metallic"}.at(in->Input));
            }
            if (auto *v = std::get_if<Value>(&s)) return Literal(p, *v);
            if (auto *in = std::get_if<InterfaceInput>(&s)) return volume ? surface.Inputs.at(in->Input).Name : Input(model, surface.Inputs.at(in->Input).Name);
            const auto out = std::get<NodeOutput>(s);
            return values.at(out.Node).at(out.Output);
        };
        Code += std::format("__attribute__((always_inline)) inline void {}(thread PbrClosure &cl, const thread PbrContext &ctx, float3 emission) {{\n", name);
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
            auto &operation = composition.Nodes[i];
            operation.Decl = &d;
            auto &a = operation.Inputs;
            auto &out = values.emplace_back();
            for (uint32_t j = 0; j < d.Inputs.size(); ++j) a.push_back(source(d.Inputs[j], node.Inputs[j], medium[i]));
            const auto child = [&](size_t j) { return std::get<NodeOutput>(node.Inputs.at(j)).Node; };
            const auto var = std::format("v{}", i);
            const auto type = d.Outputs[0].Type;
            if (k == "surface") {
                Code += std::format("    cl.Emission = {};\n    cl.Opacity = {};\n", operation.Arg("edf"), operation.Arg("opacity"));
                const auto weights = composition.Weights(child(0), Code);
                for (uint32_t leaf = 0; leaf < i; ++leaf) {
                    const auto &lobe = composition.Nodes[leaf];
                    if (weights[leaf].empty() || !lobe.Children.empty()) continue;
                    const auto &op = *lobe.Decl;
                    const auto response = std::format("({} * v{}.response)", weights[leaf], leaf);
                    const auto &kind = op.Node;
                    // Capture only the graph values needed by direct lights. Everything else stays
                    // in the once-per-hit function, including all layer weights and texture reads.
                    const bool diffuse = kind == "oren_nayar_diffuse_bsdf";
                    const bool sheen = kind == "sheen_bsdf";
                    const bool ggx = !diffuse && !sheen && !transmitting[leaf] && kind != "subsurface_bsdf" && kind != "translucent_bsdf";
                    const bool coat = ggx && linked(leaf, "weight", open ? "coat_weight" : "clearcoat");
                    if (ggx || sheen || (diffuse && open)) {
                        const auto normal = lobe.Arg("normal");
                        const bool film = ggx && lobe.Arg("thinfilm_thickness") != "0.f";
                        std::string test = diffuse ? "EnableDiffuseRoughness && diffuse && " : "";
                        if (sheen) test += open ? "cl.HasFuzz && " : "cl.HasSheen && ";
                        if (coat) test += "cl.HasClearcoat && ";
                        if ((open && kind == "generalized_schlick_bsdf") || kind == "conductor_bsdf") test += "EnableMetal && cl.Metallic > 0.f && ";
                        if (open && ggx && kind == "dielectric_bsdf" && !coat) test += "EnableDielectric && ";
                        if (film) test += "EnableIridescence && cl.Iridescence > 0.f && ";
                        auto inputs = lobe.Inputs;
                        // Unit illumination already includes GGX compensation, tint and weight.
                        // Equal Schlick distributions are linear in their two endpoint colors.
                        std::string factor = ggx ? response : weights[leaf];
                        bool first = true;
                        if (ggx) {
                            inputs[PortOf(op, "weight")] = "1.f";
                            if (kind == "dielectric_bsdf") inputs[PortOf(op, "tint")] = "float3(1.f)";
                            if (kind == "generalized_schlick_bsdf" && !film && !open) {
                                auto &f0 = inputs[PortOf(op, "color0")], &f90 = inputs[PortOf(op, "color90")];
                                f0 = f90 = "";
                                auto [it, fresh] = schlick.try_emplace(inputs);
                                first = fresh;
                                for (auto [port, field] : {std::pair{"color0", &it->second.first}, std::pair{"color90", &it->second.second}}) {
                                    const auto term = std::format("{} * max({}, 0.f)", response, lobe.Arg(port));
                                    if (fresh) *field = capture(term, "float3");
                                    else Code += std::format("    {} += {};\n", *field, term);
                                }
                                f0 = it->second.first;
                                f90 = it->second.second;
                                factor = "1.f";
                            }
                        }
                        if (first) {
                            direct += std::format("    if ({}dot({}, L) > 0.f) {{ BSDF b; {}{}(light", test, normal, lobe.Function, ggx ? "<true>" : "");
                            for (size_t j = 0; j < inputs.size(); ++j) direct += ", " + capture(inputs[j], MetalType(op.Inputs[j].Type));
                            const auto value = capture(factor, "float3");
                            if (ggx) direct += std::format(", b); out.Reflect({} * b.response, mirror.{}); }}\n", value, coat ? "y" : "x");
                            else direct += std::format(", b); out.{} += {} * b.response; }}\n", diffuse ? "Diffuse" : "Glossy", value);
                        }
                    }
                    if (kind == "oren_nayar_diffuse_bsdf" && gltf) Code += std::format("    cl.DiffuseTransmissionWeight = {} * cl.DiffuseTransmission * cl.DiffuseTransmissionColor;\n    cl.DiffuseWeight = {} * (1.f - cl.DiffuseTransmission) * {};\n", response, response, lobe.Arg("color"));
                    else if (diffuse) Code += std::format("    cl.DiffuseWeight += {};\n", response);
                    else if (kind == "translucent_bsdf") Code += std::format("    cl.DiffuseTransmissionWeight += {};\n", response);
                    else if (kind == "subsurface_bsdf") Code += std::format("    AddSubsurface(cl, {}, {} * ctx.In.WorldScale, {});\n", response, lobe.Arg("radius"), lobe.Arg("anisotropy"));
                    else if (kind == "sheen_bsdf") Code += std::format("    AddSheen(cl, {}, {}, {});\n", response, lobe.Arg("roughness"), lobe.Arg("mode"));
                    else if (kind == "dielectric_bsdf" && lobe.Arg("scatter_mode") == "1") {
                        Code += std::format("    cl.TransmissionWeight = {};\n", response);
                        Code += std::format("    cl.TransmissionTint = {};\n", lobe.Arg("tint"));
                        if (open) Code += std::format("    cl.Ior = {};\n", lobe.Arg("ior"));
                    } else {
                        Code += std::format("    AddReflection<{}>(cl, {}, {}, {});\n", coat, response, lobe.Arg("roughness"), lobe.Fresnel());
                    }
                }
                continue;
            }
            if (Distribution(type)) {
                operation.Function = std::get<Native>(impl).Function;
                if (!std::ranges::contains(Functions, operation.Function)) Functions.push_back(operation.Function);
                for (uint32_t j = 0; j < d.Inputs.size(); ++j)
                    if (d.Inputs[j].Type == Type::Bsdf) {
                        operation.Children.emplace_back(j, child(j));
                        if (transmitting[child(j)]) transmitting[i] = true;
                    }
                // The first interface above a transmitted ray is encountered again on exit.
                if (!exitFound && k == "layer" && transmitting[child(1)]) {
                    Code += std::format("    cl.ExitThroughput = {}.throughput.x;\n", a[0]);
                    exitFound = true;
                }
                const bool transmission = type == Type::Vdf || (k == "dielectric_bsdf" && operation.Arg("scatter_mode") == "1");
                if (type == Type::Vdf) {
                    Volume += std::format("    return {{{}, {}, {}}};\n}}\n", operation.Arg("absorption"), operation.Arg("scattering"), operation.Arg("anisotropy"));
                    Code += std::format("    cl.Medium = OpenPbrMedium({}, {}, {}, {});\n", Input(model, "transmission_color"), Input(model, "transmission_depth"), Input(model, "transmission_scatter"), Input(model, "transmission_scatter_anisotropy"));
                    a = {"cl.Medium.Absorption * cl.VolumeDistance", "cl.Medium.Scattering", "cl.Medium.Anisotropy"};
                }
                transmitting[i] = transmitting[i] || (transmission && type == Type::Bsdf);
                // Split the unit-color response between glTF diffuse reflection and transmission at the surface output.
                if (gltf && k == "oren_nayar_diffuse_bsdf") {
                    auto unit = operation;
                    unit.Inputs[PortOf(d, "color")] = "float3(1.f)";
                    Code += unit.Emit(var);
                } else Code += operation.Emit(var, transmission);
                out.push_back(var);
                continue;
            }
            if (k == "normal" || k == "tangent" || k == "bitangent" || k == "normalmap") {
                out.push_back(k == "normal" ? "cl.Normal.ng" : k == "tangent" ? "cl.AnisotropicT" :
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
        Code += std::format(R"(}}
__attribute__((always_inline)) inline void {}_direct(const thread PbrClosure &cl, float3 L, bool diffuse, thread PbrLightColor &out, float2 mirror) {{
    using namespace pbrlib;
    const ClosureData light{{CLOSURE_TYPE_REFLECTION, L, cl.V, cl.N, {{}}, 1.f}};
)",
                            name) +
            direct + "}\n";
    }
};
} // namespace
int main(int, char **argv) {
    Paths::Init(std::filesystem::path(argv[1]).parent_path(), {});
    mx::Library pbr;
    const auto &lib = mx::Libraries();
    Compiler compiler{lib};
    for (size_t model = 0; model <= mx::SurfaceShaders.size(); ++model) compiler.Graph(model);
    // Include integrator entry points in addition to the functions called by the surface graphs.
    compiler.Functions.insert(compiler.Functions.end(), {"mx_add_bsdf", "mx_add_edf", "mx_multiply_edf_float", "mx_multiply_bsdf_float", "mx_ggx_dir_albedo", "mx_fresnel_schlick", "mx_zeltner_sheen_importance_sample"});
    const auto defs = mx::LoadShaderFunctions(pbr, argv[1], compiler.Functions);
    // Expose the closure context and Fresnel model to Metal constant folding.
    for (auto &def : pbr.Definitions) {
        auto &t = def.Text;
        // EON uses the signed dot product for the azimuthal correlation term.
        if (t.starts_with("void mx_oren_nayar_diffuse_bsdf(")) {
            const std::string clamp = "clamp(dot(L, V), M_FLOAT_EPS, 1.0)";
            if (const auto at = t.find(clamp); at != std::string::npos) t.replace(at, clamp.size(), "dot(L, V)");
        }
        // Isotropic materials need no tangent frame. Match the minimum GGX width
        // used for sampling near-delta lobes without changing the integrated albedo.
        const std::string frame = "float3 Ht = float3(dot(H, X), dot(H, Y), dot(H, N));";
        if (const auto at = t.find(frame); at != std::string::npos) {
            t.replace(at, frame.size(), R"(float nh = dot(H, N);
        float3 Ht = safeAlpha.x == safeAlpha.y ? float3(sqrt(saturate(1.f - nh * nh)), 0.f, nh) : float3(dot(H, X), dot(H, Y), nh);)");
            const std::string comp = "mx_ggx_energy_compensation(NdotV, avgAlpha, fd)";
            t.insert(t.find(comp), "prepared ? float3(1.f) : ");
            const std::string ndf = "mx_ggx_NDF(Ht, safeAlpha)";
            t.replace(t.find(ndf), ndf.size(), "mx_ggx_NDF(Ht, max(safeAlpha, 1e-3f))");
        }
        // Both mx_math.metal and mx_microfacet.glsl define pi. Keep the Metal constant.
        if (t.starts_with("#define M_PI ") && !t.starts_with("#define M_PI M_PI_F")) t.clear();
        if (t.starts_with("void ") || t.starts_with("float") || t.starts_with("FresnelData ")) {
            if (t.starts_with("float3 mx_fresnel_airy(")) t.insert(0, "__attribute__((noinline)) ");
            else t.insert(0, "__attribute__((always_inline)) inline ");
            if (t.contains("prepared ?")) t.insert(0, "template<bool prepared = false>\n");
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
)" << compiler.Volume << "struct DirectInputs {\n"
                           << compiler.Fields << "};\n}\n";
    std::ofstream(argv[3]) << mx::MetalSource(lib, compiler.Definitions, "namespace surfaces {\n", "SURFACE") << compiler.Code << "}\n";
}
