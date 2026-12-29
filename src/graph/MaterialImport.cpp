#include "graph/MaterialImport.h"
#include "File.h"
#include "Parallel.h"
#include "Variant.h"
#include "action/Errors.h"
#include "animation/Fields.h"
#include "graph/MaterialGraphs.h"
#include "graph/OpNodes.h"
#include "mesh/MeshStore.h"
#include "ops/TextureGraph.h"
#include "project/Assets.h"
#include "render/MaterialComponents.h"
#include "render/MaterialTextureSchema.h"
#include "render/SurfaceFields.h"
#include "state/Registry.h"
#include "usd/Kept.h"
#include "usd/Package.h"

#include <charconv>

namespace graph {
struct SampledInput {
    usd::Attribute Attribute;
    std::vector<double> Times; // Time codes
    mx::Type Type;
    std::string ColorSpace;
    bool Spline;
    bool OpacityMode;
    std::span<const uint32_t> Fallback;
    uint32_t Uses{}, Constant{NoNode};
    std::vector<ChannelTarget> UvChannels;
    SocketLink Choice;
};
struct ShadeNetwork {
    std::string Name;
    usd::StageTime Time;
    std::vector<mx::GraphNode> Nodes; // Each named by its prim's path
    std::vector<bool> Inlined; // By node
    uint32_t Surface;
    std::optional<uint32_t> Displacement, Volume;
    std::string DisplacementError, VolumeError;
    bool HasSurface{true}; // Otherwise Surface is a default that nothing authors.
    std::map<std::string, SampledInput> Sampled; // By attribute path
    std::map<std::pair<uint32_t, uint32_t>, std::string> SampledPorts;
    bool Animated(uint32_t node) const {
        const auto it = SampledPorts.lower_bound({node, 0});
        return it != SampledPorts.end() && it->first.first == node;
    }
    std::map<uint32_t, usd::KeptPrim> ShaderMetadata;
    std::set<std::string> UnconvertedSpaces; // Working color spaces requiring no conversion
    std::map<std::string, usd::HeldImage, std::less<>> Images; // Shader image settings by file
};

namespace {
using Words = std::vector<uint32_t>;
constexpr uint32_t Network{0};

std::optional<uint32_t> DeclarationNamed(const mx::Library &lib, std::string_view name) {
    const auto found = lib.DeclarationsByName.find(name);
    return found == lib.DeclarationsByName.end() ? std::nullopt : std::optional{found->second};
}
// Resolve `info:id` against MaterialX declarations, including those for UsdShade.
std::optional<uint32_t> DeclarationOf(const mx::Library &lib, std::string_view id) {
    // MaterialX 1.38 used this id for the scalar-scale overload (MaterialXCore/Version.cpp).
    if (id == "ND_normalmap") id = "ND_normalmap_float";
    if (const auto declaration = DeclarationNamed(lib, id)) return declaration;
    // Use the default version for native UsdShade shaders.
    if (id == "UsdPreviewSurface" || id == "UsdUVTexture" || id == "UsdTransform2d") return mx::NodeDeclarations(lib, id).front();
    if (!id.starts_with("UsdPrimvarReader_")) return {};
    // Primvar readers use USD type names.
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 9> Types{{
        {"float", "float"},
        {"float2", "vector2"},
        {"float3", "vector3"},
        {"float4", "vector4"},
        {"normal", "vector3"},
        {"point", "vector3"},
        {"vector", "vector3"},
        {"int", "integer"},
        {"string", "string"},
    }};
    const auto type = std::ranges::find(Types, id.substr(17), &std::pair<std::string_view, std::string_view>::first);
    return type == Types.end() ? std::nullopt : DeclarationNamed(lib, std::format("ND_UsdPrimvarReader_{}", type->second));
}

std::optional<Words> WordsOf(const usd::Value &value, mx::Type type) {
    if (value.IsArray) return {};
    const bool integral = type == mx::Type::Integer || type == mx::Type::Boolean;
    const auto read = [&]<typename T>(size_t n) -> std::optional<Words> {
        const auto count = std::min(n, value.Bytes.size() / sizeof(T));
        if (count != mx::Words(type)) return {};
        Words words;
        words.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            T component;
            std::memcpy(&component, value.Bytes.data() + i * sizeof(T), sizeof(T));
            const double c = double(component);
            words.push_back(integral ? uint32_t(int32_t(c)) : std::bit_cast<uint32_t>(float(c)));
        }
        return words;
    };
    switch (value.Type) {
        case UsdStorageBool: return read.operator()<bool>(1);
        case UsdStorageInt: return read.operator()<int32_t>(1);
        case UsdStorageInt2: return read.operator()<int32_t>(2);
        case UsdStorageInt3: return read.operator()<int32_t>(3);
        case UsdStorageInt4: return read.operator()<int32_t>(4);
        case UsdStorageHalf: return read.operator()<usd::Half>(1);
        case UsdStorageHalf2: return read.operator()<usd::Half>(2);
        case UsdStorageHalf3: return read.operator()<usd::Half>(3);
        case UsdStorageHalf4: return read.operator()<usd::Half>(4);
        case UsdStorageFloat: return read.operator()<float>(1);
        case UsdStorageFloat2: return read.operator()<float>(2);
        case UsdStorageFloat3: return read.operator()<float>(3);
        case UsdStorageFloat4: return read.operator()<float>(4);
        case UsdStorageDouble: return read.operator()<double>(1);
        case UsdStorageDouble2: return read.operator()<double>(2);
        case UsdStorageDouble3: return read.operator()<double>(3);
        case UsdStorageDouble4: return read.operator()<double>(4);
        case UsdStorageMatrix3d: return read.operator()<double>(9);
        case UsdStorageMatrix4d: return read.operator()<double>(16);
        default: return {};
    }
}

// Prefer stage color space metadata over UsdUVTexture's source color space.
// Treat values other than sRGB and raw as auto.
std::string ColorSpaceOf(usd::Prim shader, bool usd_texture, usd::Attribute attribute) {
    if (const auto space = usd::ColorSpaceOf(attribute); !space.empty()) return mx::SpaceName(space);
    const auto source = usd::AttributeOf(shader, "inputs:sourceColorSpace");
    if (!usd_texture && !source) return "";
    const auto token = source ? usd::Get<usd::Token>(*source) : std::nullopt;
    if (token && token->Text == "sRGB") return std::string{mx::SrgbTexture};
    return token && token->Text == "raw" ? "raw" : "auto";
}

// Relative paths without a layer resolve to neither files nor package members.
bool Exists(const std::string &path) {
    return (std::filesystem::path{path}.is_absolute() && std::filesystem::exists(path)) || usd::MapPackageMember(path);
}

} // namespace

std::vector<TileFile> UdimTiles(std::string_view file, TileDirectories *directories) {
    std::vector<TileFile> tiles;
    const auto at = file.find(UdimToken);
    if (at == std::string_view::npos) return {};
    const auto tile_path = [&](uint32_t tile) { return std::format("{}{}{}", file.substr(0, at), tile, file.substr(at + UdimToken.size())); };
    // Enumerate unpackaged tiles with one directory read.
    const std::filesystem::path path{file};
    if (const auto name = path.filename().string(); !file.ends_with(']') && path.is_absolute() && name.contains(UdimToken)) {
        const auto name_at = name.find(UdimToken);
        const auto prefix = std::string_view{name}.substr(0, name_at), suffix = std::string_view{name}.substr(name_at + UdimToken.size());
        const auto dir = path.parent_path();
        const auto match = [&](std::string_view entry_name) {
            if (entry_name.size() != prefix.size() + 4u + suffix.size() || !entry_name.starts_with(prefix) || !entry_name.ends_with(suffix)) return;
            uint32_t tile{0};
            const auto digits = entry_name.substr(prefix.size(), 4u);
            if (std::from_chars(digits.data(), digits.data() + digits.size(), tile).ptr != digits.data() + digits.size() || tile < UdimFirst || tile >= UdimFirst + UdimCount) return;
            tiles.emplace_back(tile, (dir / entry_name).string());
        };
        std::error_code error;
        if (directories) {
            auto [it, fresh] = directories->try_emplace(dir);
            auto &names = it->second;
            if (fresh) {
                for (const auto &entry : std::filesystem::directory_iterator{dir, error}) names.push_back(entry.path().filename().string());
                std::ranges::sort(names);
            }
            for (auto i = std::ranges::lower_bound(names, prefix); i != names.end() && i->starts_with(prefix); ++i) match(*i);
        } else
            for (const auto &entry : std::filesystem::directory_iterator{dir, error}) match(entry.path().filename().string());
        std::ranges::sort(tiles, {}, &TileFile::Number);
        return tiles;
    }
    for (uint32_t tile = UdimFirst; tile < UdimFirst + UdimCount; ++tile) {
        if (auto tile_file = tile_path(tile); Exists(tile_file)) tiles.emplace_back(tile, std::move(tile_file));
    }
    return tiles;
}

namespace {
// Anchor relative UDIM names to the authoring layer when asset resolution fails.
std::string FileOf(usd::Attribute attribute, const usd::Value &value, usd::Time time = {}) {
    if (!value.Resolved.empty() && !value.Resolved.front().empty()) return value.Resolved.front();
    if (const auto &text = value.Texts.front(); !text.empty() && !std::filesystem::path{text}.is_absolute()) {
        if (auto anchored = usd::AnchoredAssetPath(attribute, time)) return std::move(*anchored);
    }
    return value.Texts.front();
}

// Shaders and node graphs lack an object display name field.
usd::KeptPrim KeepShadingPrim(usd::Prim prim) {
    auto kept = usd::Keep(prim, {});
    if (auto name = usd::Metadata(prim, "displayName")) kept.Metadata.emplace("displayName", std::move(*name));
    return kept;
}

std::optional<Words> InputWords(const usd::Value &value, mx::Type type, bool opacity_mode, const std::string &space, ShadeNetwork &net) {
    if (opacity_mode && !value.Texts.empty()) return Words{value.Texts.front() == "presence" ? 1u : 0u};
    auto words = WordsOf(value, type);
    if (words && (type == mx::Type::Color3 || type == mx::Type::Color4)) {
        const auto component = [&](uint32_t c) { return std::bit_cast<float>((*words)[c]); };
        if (const auto converted = mx::ToLinearRec709(space, {component(0), component(1), component(2)})) {
            for (uint32_t c = 0; c < 3u; ++c) (*words)[c] = std::bit_cast<uint32_t>((*converted)[c]);
        } else net.UnconvertedSpaces.insert(space);
    }
    return words;
}

mx::TypedInput ShaderInput(const mx::Declaration &d, uint32_t port) {
    if (port == d.Inputs.size() && d.Node == "UsdUVTexture") return {"sourceColorSpace", mx::Type::String};
    return port < d.Inputs.size() ? mx::TypedInput{d.Inputs[port].Name, d.Inputs[port].Type} : mx::ExtensionInputs(d.Node)[port - d.Inputs.size()];
}

const mx::Source *SetSource(const mx::GraphNode &node, size_t port) {
    const auto set = std::ranges::find(node.Inputs, port, &mx::GraphInput::Input);
    return set == node.Inputs.end() ? nullptr : &set->Source;
}

mx::Source SourceOrDefault(const mx::Declaration &d, const mx::GraphNode &node, size_t port) {
    const auto *set = SetSource(node, port);
    return set ? *set : mx::Source{d.Inputs[port].Default};
}

struct NetworkReader {
    const mx::Library &Lib;
    std::string_view DocumentColorSpace;
    ShadeNetwork Net;
    std::map<std::string, uint32_t, std::less<>> Nodes; // Prim indices change across lookups
    std::string Error;

    // Follow constants and dots to the index of a texcoord node. Return none for a computed or animated index.
    std::optional<uint32_t> TexcoordIndex(uint32_t node) const {
        // Bound the walk because linked dots can form a cycle.
        for (size_t steps = 0; steps < Net.Nodes.size(); ++steps) {
            if (Net.SampledPorts.contains({node, 0u})) return {};
            const auto source = SourceOrDefault(Lib.Declarations[Net.Nodes[node].Declaration], Net.Nodes[node], 0u);
            if (const auto *value = std::get_if<mx::Value>(&source)) return std::get<Words>(*value)[0];
            node = std::get<mx::NodeOutput>(source).Node;
            if (const auto &op = Lib.Declarations[Net.Nodes[node].Declaration].Node; op != "constant" && op != "dot") return {};
        }
        return {};
    }

    std::optional<uint32_t> Node(usd::Prim shader, std::optional<mx::Type> terminal = {}) {
        auto path = usd::Path(shader);
        if (const auto found = Nodes.find(path); found != Nodes.end()) return found->second;
        const auto id_attribute = usd::AttributeOf(shader, "info:id").or_else([&] { return usd::AttributeOf(shader, usd::OwnNodeName); });
        const auto id = id_attribute ? usd::Get<usd::Token>(*id_attribute) : std::nullopt;
        const auto declaration = id ? DeclarationOf(Lib, id->Text) : std::nullopt;
        if (!declaration) {
            Error = id ? std::format("Shader '{}' has no MaterialX declaration for its id '{}'", usd::Path(shader), id->Text) : std::format("Shader '{}' has no info:id", usd::Path(shader));
            return {};
        }
        const auto &d = Lib.Declarations[*declaration];
        if (terminal == mx::Type::DisplacementShader && d.Node != "UsdPreviewSurface" && d.Node != "displacement" && d.Name != "ND_mix_displacementshader" && d.Name != "ND_dot_displacementshader") {
            Error = std::format("Shader '{}' is not a supported displacement shader", path);
            return {};
        }
        const auto index = uint32_t(Net.Nodes.size());
        Nodes.emplace(path, index);
        Net.Nodes.push_back({.Name = std::move(path), .Declaration = *declaration});
        Net.Inlined.push_back(false);
        if (auto kept = KeepShadingPrim(shader); usd::HoldsData(kept)) Net.ShaderMetadata.emplace(index, std::move(kept));
        // Default metadata-based texture wrapping to black because imported files lack wrap metadata.
        const bool usd_texture = id->Text == "UsdUVTexture";
        std::vector<mx::GraphInput> inputs, extension_inputs;
        // Read MeshEditor extension inputs from attributes with matching names.
        const auto extensions = mx::ExtensionInputs(d.Node);
        for (uint32_t p = 0; p < d.Inputs.size() + extensions.size() + (d.Node == "UsdUVTexture"); ++p) {
            const bool extension = p >= d.Inputs.size();
            const auto port = ShaderInput(d, p);
            if (terminal == mx::Type::SurfaceShader && d.Node == "UsdPreviewSurface" && port.Name == "displacement") continue;
            // MaterialX carries a fixed encoding on the filename. USD can independently key the decoding mode.
            const bool encoding = extension && d.Node == "UsdUVTexture";
            if (encoding) {
                const auto file = usd::SourceOf(shader, "inputs:file");
                if (auto *src = std::get_if<usd::Property>(&file))
                    if (auto a = usd::AttributeOf(src->Owner, src->Name); a && !usd::ColorSpaceOf(*a).empty()) continue;
            }
            const auto name = extension && !encoding ? std::format("{}{}", usd::MeshEditorNamespace, port.Name) : std::format("inputs:{}", port.Name);
            const auto source = usd::SourceOf(shader, name);
            std::optional<mx::Source> read;
            std::string color_space;
            if (const auto *output = std::get_if<usd::ShaderOutput>(&source)) {
                const auto from = Node(output->Owner);
                if (!from) return {};
                const auto &outputs = Lib.Declarations[Net.Nodes[*from].Declaration].Outputs;
                // Map UsdShade's surface and result outputs to MaterialX out.
                const auto named = std::ranges::find(outputs, std::string_view{output->Name}.substr(8), &mx::Port::Name);
                if (named == outputs.end() && outputs.size() != 1u) {
                    Error = std::format("Shader '{}' has no output '{}'", usd::Path(output->Owner), output->Name);
                    return {};
                }
                read = mx::NodeOutput{*from, named == outputs.end() ? 0u : uint32_t(named - outputs.begin())};
            } else if (const auto *property = std::get_if<usd::Property>(&source)) {
                const auto attribute = usd::AttributeOf(property->Owner, property->Name);
                const auto value = usd::GetValue(*attribute);
                const bool mode = port.Name == "opacityMode" && id->Text == "UsdPreviewSurface";
                std::string space;
                if (port.Type == mx::Type::Filename) {
                    if (value && !value->Texts.empty()) {
                        auto file = FileOf(*attribute, *value);
                        Net.Images.try_emplace(file, usd::HeldImageOf(shader));
                        read = mx::Value{std::move(file)};
                    }
                    color_space = ColorSpaceOf(shader, usd_texture, *attribute);
                    if (color_space.empty() && std::ranges::any_of(d.Outputs, [](const mx::Port &output) { return output.Type == mx::Type::Color3 || output.Type == mx::Type::Color4; })) color_space = DocumentColorSpace;
                } else if (port.Type == mx::Type::String) {
                    if (value && !value->Texts.empty()) read = mx::Value{value->Texts.front()};
                } else if (mx::Words(port.Type)) {
                    if (port.Type == mx::Type::Color3 || port.Type == mx::Type::Color4) {
                        const auto source = usd::ColorSpaceOf(*attribute);
                        space = source.empty() ? std::string{DocumentColorSpace} : mx::SpaceName(source);
                    }
                    if (value)
                        if (auto words = InputWords(*value, port.Type, mode, space, Net)) read = mx::Value{std::move(*words)};
                } else continue;
                const bool spline = usd::HasSpline(*attribute);
                if (auto times = usd::TimeSamples(*attribute); spline || !times.empty()) {
                    const auto path = std::format("{}.{}", usd::Path(property->Owner), property->Name);
                    Net.SampledPorts.emplace(std::pair{index, p}, path);
                    const auto *fallback = extension ? nullptr : std::get_if<Words>(&d.Inputs[p].Default);
                    const auto defaults = fallback ? std::span<const uint32_t>{*fallback} : std::span<const uint32_t>{};
                    auto it = Net.Sampled.try_emplace(path, *attribute, std::move(times), port.Type, port.Type == mx::Type::Filename ? color_space : std::move(space), spline, mode, defaults).first;
                    ++it->second.Uses;
                    if (!read) {
                        if (!mx::Words(port.Type)) read = extension ? mx::Value{std::string{}} : d.Inputs[p].Default;
                        else read = mx::Value{defaults.empty() ? Words(mx::Words(port.Type)) : *fallback};
                    }
                }
            }
            if (usd_texture && (port.Name == "wrapS" || port.Name == "wrapT")) {
                const auto *text = read ? std::get_if<std::string>(&std::get<mx::Value>(*read)) : nullptr;
                const std::string wrap = text ? *text : "useMetadata";
                read = mx::Value{std::string{ops::AddressMode(wrap)}};
            }
            // UsdShade defaults to zero coordinates and MaterialX to the first texture coordinates.
            if (usd_texture && port.Name == "st" && !read) read = mx::Value{Words{0u, 0u}};
            if (encoding && !Net.SampledPorts.contains({index, p})) continue;
            if (read && extension) extension_inputs.push_back({uint32_t(p - d.Inputs.size()), std::move(*read), std::move(color_space)});
            else if (read) inputs.push_back({p, std::move(*read), std::move(color_space)});
        }
        // MaterialX uses the same default for missing files and borders.
        // Use a transparent black border for resolved UsdUVTexture files and the fallback for missing files.
        if (usd_texture && !Net.Animated(index)) {
            const auto file = std::ranges::find(inputs, mx::PortOf(d, "file"), &mx::GraphInput::Input);
            const auto *value = file == inputs.end() ? nullptr : std::get_if<mx::Value>(&file->Source);
            const auto *path = value ? std::get_if<std::string>(value) : nullptr;
            if (path && !path->contains(UdimToken) && Exists(*path)) {
                std::erase_if(inputs, [&](const mx::GraphInput &input) { return input.Input == mx::PortOf(d, "fallback"); });
                inputs.push_back({mx::PortOf(d, "fallback"), mx::Value{Words(4u, 0u)}, ""});
            }
        }
        // Map primvar name and fallback to geompropvalue property and default.
        if (d.Node == "UsdPrimvarReader") {
            if (const auto read = mx::FindDeclaration(Lib, "geompropvalue", std::array{mx::TypedInput{"geomprop", mx::Type::String}}, d.Outputs[0].Type)) {
                const auto &g = Lib.Declarations[*read];
                for (auto &input : inputs) {
                    auto sampled = Net.SampledPorts.extract({index, input.Input});
                    input.Input = mx::PortOf(g, d.Inputs[input.Input].Name == "varname" ? "geomprop" : "default");
                    if (sampled) {
                        sampled.key().second = input.Input;
                        Net.SampledPorts.insert(std::move(sampled));
                    }
                }
                Net.Nodes[index].Declaration = *read;
            }
        }
        Net.Nodes[index].Inputs = std::move(inputs);
        Net.Nodes[index].Extensions = std::move(extension_inputs);
        // Read texture coordinates by the name of the UV map that the index selects.
        if (d.Node == "texcoord") {
            const auto uv = TexcoordIndex(index);
            if (!uv) {
                Error = std::format("Shader '{}' computes or animates its texture coordinate index", usd::Path(shader));
                return {};
            }
            const auto read = *mx::FindDeclaration(Lib, "geompropvalue", std::array{mx::TypedInput{"geomprop", mx::Type::String}}, mx::Type::Vector2);
            std::vector<mx::GraphInput> name{{mx::PortOf(Lib.Declarations[read], "geomprop"), mx::Value{UvSetName(*uv)}, ""}};
            if (d.Outputs[0].Type == mx::Type::Vector2) {
                Net.Nodes[index].Declaration = read;
                Net.Nodes[index].Inputs = std::move(name);
            } else {
                Net.Nodes[index].Declaration = *mx::FindDeclaration(Lib, "convert", std::array{mx::TypedInput{"in", mx::Type::Vector2}}, d.Outputs[0].Type);
                Net.Nodes[index].Inputs = {{0u, mx::NodeOutput{uint32_t(Net.Nodes.size()), 0u}, ""}};
                Net.Nodes.push_back({.Name = usd::Path(shader), .Declaration = read, .Inputs = std::move(name)});
                Net.Inlined.push_back(false);
            }
        }
        return index;
    }
};

std::expected<ShadeNetwork, std::string> ReadNetwork(usd::Prim material, std::string_view document_color_space, const usd::StageTime &time) {
    NetworkReader reader{mx::Libraries(), document_color_space, {.Name = usd::DisplayName(material), .Time = time}};
    // A broken branch must not discard the surface or block a usable universal output.
    const auto resolve = [&](std::array<std::string_view, 2> names, mx::Type type, std::string ShadeNetwork::*problem) -> std::optional<uint32_t> {
        for (const auto name : names) {
            const auto source = usd::SourceOf(material, name);
            const auto *output = std::get_if<usd::ShaderOutput>(&source);
            if (!output) continue;
            const auto net = reader.Net;
            const auto nodes = reader.Nodes;
            const auto node = reader.Node(output->Owner, type);
            const bool wrong = node && type == mx::Type::VolumeShader && reader.Lib.Declarations[reader.Net.Nodes[*node].Declaration].Outputs.front().Type != type;
            if (node && !wrong) return node;
            reader.Net = net;
            reader.Nodes = nodes;
            reader.Net.*problem = wrong ? std::format("Shader '{}' is not a volume shader", usd::Path(output->Owner)) : std::move(reader.Error);
        }
        return {};
    };
    reader.Net.Displacement = resolve({"outputs:mtlx:displacement", "outputs:displacement"}, mx::Type::DisplacementShader, &ShadeNetwork::DisplacementError);
    reader.Net.Volume = resolve({"outputs:mtlx:volume", "outputs:volume"}, mx::Type::VolumeShader, &ShadeNetwork::VolumeError);
    if (const auto surface = usd::SurfaceOf(material)) {
        const auto node = reader.Node(surface->Owner, mx::Type::SurfaceShader);
        if (!node) return std::unexpected{std::move(reader.Error)};
        reader.Net.Surface = *node;
    } else {
        if (!reader.Net.Displacement && !reader.Net.Volume) return std::unexpected{std::format("Material '{}' has no surface shader", usd::Path(material))};
        // A material without a surface shader gets the default preview surface, or none for only a volume.
        reader.Net.HasSurface = !reader.Net.Volume;
        reader.Net.Surface = uint32_t(reader.Net.Nodes.size());
        reader.Net.Nodes.push_back({.Name = "surface", .Declaration = *DeclarationOf(reader.Lib, "UsdPreviewSurface")});
        reader.Net.Inlined.push_back(false);
    }
    return std::move(reader.Net);
}

const mx::Source *SetSource(const mx::Library &lib, const mx::GraphNode &node, std::string_view name) {
    return SetSource(node, mx::PortOf(lib.Declarations[node.Declaration], name));
}

// USD applies scale, counterclockwise rotation in degrees and translation.
// MaterialX place2d divides by scale and reverses rotation and translation.
bool SpecTransform(const mx::Declaration &d) { return d.Node == "UsdTransform2d"; }

// Store numeric components as floats.
struct Number {
    std::vector<float> V;
};
struct Text {
    std::string V, ColorSpace;
};
// V-up coordinates map to (M0 u + M1 v + M2, M3 u + M4 v + M5).
struct Coordinates {
    std::string Set; // UV primvar name
    std::array<float, 6> M;
    bool operator==(const Coordinates &) const = default;
};
// Affine scalar R0 u + R1 v + R2.
struct CoordinateForm {
    std::string Set;
    std::array<float, 3> R;
};
struct AuthoredUvTransform {
    ops::UvTransform Value;
    uint32_t Scope;
    mx::NodeOutput Degrees;
    std::array<std::string, 3> SampledPaths;
    std::string Set;
    bool operator==(const AuthoredUvTransform &) const = default;
};
struct ImageSample {
    std::string File, ColorSpace;
    Coordinates At;
    std::string AddressU, AddressV, Filter;
    std::vector<float> Default;
    std::array<std::string, 3> Filters{}; // Optional magnification, minification and mip filter overrides
    std::optional<AuthoredUvTransform> Transform;
    bool operator==(const ImageSample &) const = default;
};
// Represent each component as a scaled and biased image channel.
struct Texels {
    uint32_t Sample; // Into Analysis::Samples
    uint32_t Count;
    std::array<uint32_t, 4> Channel{0, 1, 2, 3};
    std::array<float, 4> Scale{1, 1, 1, 1}, Bias{0, 0, 0, 0};
};
// Add the offset to the direction angle decoded from red and green in [-1, 1].
struct DirectionAngle {
    uint32_t Sample; // Into Analysis::Samples
    float Offset;
};
struct RotatedNormal {
    Texels Components;
    uint32_t Scope;
    mx::NodeOutput Degrees;
};
struct Unknown {};
bool Rgb(const Texels &t) { return t.Count == 3u && t.Channel[0] == 0u && t.Channel[1] == 1u && t.Channel[2] == 2u; }
using Expr = std::variant<Unknown, Number, Text, Coordinates, CoordinateForm, Texels, DirectionAngle, RotatedNormal>;
template<typename T> std::optional<T> Get(const Expr &expr) {
    const auto *value = std::get_if<T>(&expr);
    return value ? std::optional{*value} : std::nullopt;
}

// Evaluate static values with inlined graph definitions without modifying the network.
struct Analysis {
    const mx::Library &Lib;
    const ShadeNetwork &Net;
    struct Scope {
        const mx::Graph *Graph;
        uint32_t Outer, Owner;
    };
    std::deque<Scope> Scopes{{nullptr, Network, Network}};
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> Inner; // By scope and node, the scope of the node's graph
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, Expr> Memo; // By scope, node and output
    std::vector<ImageSample> Samples;
    std::set<std::string> MissingFiles;

    const std::vector<mx::GraphNode> &NodesOf(uint32_t scope) const { return scope == Network ? Net.Nodes : Scopes[scope].Graph->Nodes; }
    uint32_t InnerScope(uint32_t scope, uint32_t node) {
        const auto [found, added] = Inner.try_emplace({scope, node}, uint32_t(Scopes.size()));
        if (added) Scopes.push_back({&std::get<mx::Graph>(Lib.Implementations[NodesOf(scope)[node].Declaration]), scope, node});
        return found->second;
    }
    bool InlinesGraph(uint32_t scope, uint32_t node) const {
        return std::holds_alternative<mx::Graph>(Lib.Implementations[NodesOf(scope)[node].Declaration]);
    }

    Expr ValueOf(const mx::Value &value, mx::Type type, std::string_view color_space) {
        if (const auto *text = std::get_if<std::string>(&value)) return Text{*text, std::string{color_space}};
        const auto &words = std::get<Words>(value);
        Number number;
        for (const auto word : words) number.V.push_back(type == mx::Type::Integer || type == mx::Type::Boolean ? float(int32_t(word)) : std::bit_cast<float>(word));
        if (words.empty()) number.V.assign(mx::Words(type), 0.f);
        return number;
    }
    Expr Input(uint32_t scope, const mx::GraphNode &node, uint32_t port) {
        const auto &d = Lib.Declarations[node.Declaration];
        const auto set = std::ranges::find(node.Inputs, port, &mx::GraphInput::Input);
        // Prefer geometric properties over port defaults.
        if (set == node.Inputs.end()) return d.Inputs[port].DefaultGeomProp ? Node(scope, Lib.GeomProps[*d.Inputs[port].DefaultGeomProp], 0u) : ValueOf(d.Inputs[port].Default, d.Inputs[port].Type, "");
        return Source(scope, set->Source, d.Inputs[port].Type, set->ColorSpace);
    }
    Expr Source(uint32_t scope, const mx::Source &source, mx::Type type, std::string_view color_space = {}) {
        return std::visit(
            overloaded{
                [&](const mx::Value &value) { return ValueOf(value, type, color_space); },
                [&](const mx::NodeOutput &output) { return Output(scope, output.Node, output.Output); },
                [&](const mx::InterfaceInput &input) {
                    const auto &outer = Scopes[scope];
                    auto expr = Input(outer.Outer, NodesOf(outer.Outer)[outer.Owner], input.Input);
                    if (auto *text = std::get_if<Text>(&expr); text && text->ColorSpace.empty()) text->ColorSpace = color_space;
                    return expr;
                },
            },
            source
        );
    }
    Expr Output(uint32_t scope, uint32_t node, uint32_t output) {
        const auto key = std::tuple{scope, node, output};
        if (const auto found = Memo.find(key); found != Memo.end()) return found->second;
        if (scope == Network && (Net.ShaderMetadata.contains(node) || Net.Animated(node))) return Unknown{};
        auto expr = InlinesGraph(scope, node) && !SpecTransform(Lib.Declarations[NodesOf(scope)[node].Declaration]) ? GraphOutput(scope, node, output) : Node(scope, NodesOf(scope)[node], output);
        return Memo.emplace(key, std::move(expr)).first->second;
    }
    Expr GraphOutput(uint32_t scope, uint32_t node, uint32_t output) {
        const auto inner = InnerScope(scope, node);
        const auto &d = Lib.Declarations[NodesOf(scope)[node].Declaration];
        return Source(inner, Scopes[inner].Graph->Outputs[output], d.Outputs[output].Type);
    }

    const mx::GraphNode *LinkedNode(uint32_t scope, const mx::Source *source, std::string_view op) const {
        const auto *out = std::get_if<mx::NodeOutput>(source);
        if (!out) return nullptr;
        const auto &node = NodesOf(scope)[out->Node];
        return Lib.Declarations[node.Declaration].Node == op ? &node : nullptr;
    }

    // Recognize scale, rotation and offset between V flips.
    // Recover signed scale and unwrapped angle from literals when the affine matrix loses them.
    std::optional<AuthoredUvTransform> AuthoredTransform(uint32_t scope, const mx::GraphNode &image) {
        const auto node_at = [&](const mx::GraphNode *node, std::string_view port, std::string_view op) {
            return node ? LinkedNode(scope, SetSource(Lib, *node, port), op) : nullptr;
        };
        const auto number = [&](const mx::GraphNode *node, std::string_view port, bool keyed = false) -> std::vector<float> {
            if (!node) return {};
            const auto index = mx::PortOf(Lib.Declarations[node->Declaration], port);
            if (!keyed && scope == Network && Net.SampledPorts.contains({uint32_t(node - Net.Nodes.data()), uint32_t(index)})) return {};
            const auto value = Get<Number>(Input(scope, *node, index));
            return value ? value->V : std::vector<float>{};
        };
        const auto flip = [&](const mx::GraphNode *node, std::string_view port) -> const mx::GraphNode * {
            const auto *add = node_at(node, port, "add");
            const auto *multiply = node_at(add, "in1", "multiply");
            return number(add, "in2") == std::vector{0.f, 1.f} && number(multiply, "in2") == std::vector{1.f, -1.f} ? multiply : nullptr;
        };
        const auto *offset = node_at(flip(&image, "texcoord"), "in1", "add");
        const auto *rotate = node_at(offset, "in1", "rotate2d");
        const auto *scale = node_at(rotate, "in", "multiply");
        const auto *radians = node_at(rotate, "amount", "multiply");
        const auto *uv = flip(scale, "in1");
        if (!uv || number(radians, "in2") != std::vector{ops::DegreesPerRadian}) return {};
        const auto coordinates = Get<Coordinates>(Input(scope, *uv, mx::PortOf(Lib.Declarations[uv->Declaration], "in1")));
        if (!coordinates || coordinates->M != std::array<float, 6>{1, 0, 0, 0, 1, 0}) return {};
        const auto along = number(offset, "in2", true), by = number(scale, "in2", true), angle = number(radians, "in1", true);
        if (along.size() != 2u || by.size() != 2u || angle.size() != 1u) return {};
        const auto path = [&](const mx::GraphNode *node, std::string_view port) -> std::string {
            if (scope != Network) return {};
            const auto found = Net.SampledPorts.find({uint32_t(node - Net.Nodes.data()), uint32_t(mx::PortOf(Lib.Declarations[node->Declaration], port))});
            return found == Net.SampledPorts.end() ? std::string{} : found->second;
        };
        return AuthoredUvTransform{{{along[0], along[1]}, {by[0], by[1]}, angle[0]}, scope, std::get<mx::NodeOutput>(*SetSource(Lib, *rotate, "amount")), {path(offset, "in2"), path(scale, "in2"), path(radians, "in1")}, coordinates->Set};
    }

    Expr Node(uint32_t scope, const mx::GraphNode &node, uint32_t output) {
        const auto &d = Lib.Declarations[node.Declaration];
        const auto in = [&](std::string_view name) { const auto p = mx::PortOf(d, name); return p == d.Inputs.size() ? Expr{} : Input(scope, node, p); };
        const auto out_type = d.Outputs[output].Type;
        const std::string_view op{d.Node};
        if (op == "image") {
            const auto file = in("file"), fallback = in("default"), texcoord = in("texcoord");
            const auto *text = std::get_if<Text>(&file);
            const auto *value = std::get_if<Number>(&fallback);
            if (!text || !value) return Unknown{};
            if (text->V.contains(UdimToken) || IsSequence(text->V)) return Unknown{};
            if (text->V.empty()) return *value;
            if (!Exists(text->V)) {
                MissingFiles.insert(text->V);
                return *value;
            }
            const auto *at = std::get_if<Coordinates>(&texcoord);
            const auto transform = AuthoredTransform(scope, node);
            if (!at && !transform) return Unknown{};
            const auto address = [&](std::string_view name) {
                const auto mode = Get<Text>(in(name));
                return mode ? mode->V : std::string{};
            };
            if (!address("layer").empty() || address("filtertype") == "cubic") return Unknown{};
            ImageSample sample{text->V, text->ColorSpace, at ? *at : Coordinates{transform->Set}, address("uaddressmode"), address("vaddressmode"), address("filtertype"), value->V};
            sample.Transform = transform;
            for (const auto &extension : node.Extensions) {
                const auto *name = std::get_if<mx::Value>(&extension.Source);
                if (const auto *filter = name ? std::get_if<std::string>(name) : nullptr) sample.Filters[extension.Input] = *filter;
            }
            auto found = std::ranges::find(Samples, sample);
            if (found == Samples.end()) found = Samples.insert(found, std::move(sample));
            const auto count = mx::Words(d.Outputs[0].Type);
            return Texels{.Sample = uint32_t(found - Samples.begin()), .Count = count};
        }
        if (op == "texcoord") {
            const auto index = Get<Number>(in("index"));
            if (out_type != mx::Type::Vector2 || !index) return Unknown{};
            return Coordinates{UvSetName(uint32_t(index->V[0])), {1, 0, 0, 0, 1, 0}};
        }
        if (op == "geompropvalue") {
            const auto name = Get<Text>(in("geomprop"));
            if (out_type != mx::Type::Vector2 || !name) return Unknown{};
            return Coordinates{name->V, {1, 0, 0, 0, 1, 0}};
        }
        if (op == "constant" || op == "dot") return in(op == "dot" ? "in" : "value");
        if (op == "ifgreater" || op == "ifgreatereq" || op == "ifequal") {
            const auto a = Get<Number>(in("value1"));
            const auto b = Get<Number>(in("value2"));
            if (!a || !b) return Unknown{};
            const bool chosen = op == "ifgreater" ? a->V[0] > b->V[0] : op == "ifgreatereq" ? a->V[0] >= b->V[0] :
                                                                                              a->V == b->V;
            return in(chosen ? "in1" : "in2");
        }
        if (op == "switch") {
            const auto which = Get<Number>(in("which"));
            if (!which) return Unknown{};
            const auto index = std::clamp(int32_t(std::floor(which->V[0])), 0, 9);
            return in(std::format("in{}", index + 1));
        }
        if (op == "convert") return Convert(in("in"), d.Inputs[0].Type, out_type);
        if (op == "extract" || op.starts_with("separate")) {
            const auto source = in("in");
            uint32_t component = output;
            if (op == "extract") {
                const auto index = Get<Number>(in("index"));
                if (!index) return Unknown{};
                component = uint32_t(index->V[0]);
            }
            return Component(source, component, mx::Words(out_type));
        }
        if (op.starts_with("combine")) return Combine(node, scope);
        if (op == "UsdTransform2d") {
            const auto source = in("in");
            const auto scale = Get<Number>(in("scale")), rotation = Get<Number>(in("rotation")), translation = Get<Number>(in("translation"));
            if (!scale || !rotation || !translation) return Unknown{};
            const float radians = rotation->V[0] * std::numbers::pi_v<float> / 180.f, c = std::cos(radians), s = std::sin(radians);
            // The linear part's rows, then the translation.
            const std::array<float, 4> l{c * scale->V[0], -s * scale->V[1], s * scale->V[0], c * scale->V[1]};
            if (const auto *n = std::get_if<Number>(&source)) return Number{{l[0] * n->V[0] + l[1] * n->V[1] + translation->V[0], l[2] * n->V[0] + l[3] * n->V[1] + translation->V[1]}};
            const auto *uv = std::get_if<Coordinates>(&source);
            if (!uv) return Unknown{};
            const auto &m = uv->M;
            return Coordinates{uv->Set, {l[0] * m[0] + l[1] * m[3], l[0] * m[1] + l[1] * m[4], l[0] * m[2] + l[1] * m[5] + translation->V[0], l[2] * m[0] + l[3] * m[3], l[2] * m[1] + l[3] * m[4], l[2] * m[2] + l[3] * m[5] + translation->V[1]}};
        }
        if (op == "rotate2d") {
            const auto source = in("in");
            const auto amount = Get<Number>(in("amount"));
            if (!amount) return Unknown{};
            const float radians = amount->V[0] * std::numbers::pi_v<float> / 180.f, c = std::cos(radians), s = std::sin(radians);
            // MaterialX rotate2d rotates clockwise to (c x + s y, -s x + c y).
            if (const auto *n = std::get_if<Number>(&source)) return Number{{c * n->V[0] + s * n->V[1], -s * n->V[0] + c * n->V[1]}};
            const auto *uv = std::get_if<Coordinates>(&source);
            if (!uv) return Unknown{};
            const auto &m = uv->M;
            return Coordinates{uv->Set, {c * m[0] + s * m[3], c * m[1] + s * m[4], c * m[2] + s * m[5], -s * m[0] + c * m[3], -s * m[1] + c * m[4], -s * m[2] + c * m[5]}};
        }
        if (op == "rotate3d") {
            const auto source = in("in");
            const auto *t = std::get_if<Texels>(&source);
            const auto axis = Get<Number>(in("axis"));
            const auto amount = SetSource(Lib, node, "amount");
            const auto *degrees = std::get_if<mx::NodeOutput>(amount);
            if (t && Rgb(*t) && axis && axis->V == std::vector{0.f, 0.f, 1.f} && degrees) return RotatedNormal{*t, scope, *degrees};
        }
        if (op == "atan2") {
            const auto y = in("iny"), x = in("inx");
            const auto *ty = std::get_if<Texels>(&y), *tx = std::get_if<Texels>(&x);
            const auto unit = [](const Texels &t, uint32_t channel) { return t.Count == 1u && t.Channel[0] == channel && t.Scale[0] == 2.f && t.Bias[0] == -1.f; };
            if (ty && tx && ty->Sample == tx->Sample && unit(*ty, 1u) && unit(*tx, 0u)) return DirectionAngle{tx->Sample, 0.f};
        }
        if (op == "add" || op == "subtract" || op == "multiply" || op == "divide") return Arithmetic(op, in("in1"), in("in2"), out_type);
        if (op == "dotproduct") {
            const auto a = in("in1"), b = in("in2");
            const auto *x = std::get_if<Number>(&a), *y = std::get_if<Number>(&b);
            if (x && y) {
                float sum = 0.f;
                for (size_t i = 0; i < x->V.size(); ++i) sum += x->V[i] * y->V[i];
                return Number{{sum}};
            }
            const auto *uv = std::get_if<Coordinates>(x ? &b : &a);
            const auto *weights = x ? x : y;
            if (!uv || !weights || weights->V.size() != 2u) return Unknown{};
            const auto &m = uv->M;
            const float wx = weights->V[0], wy = weights->V[1];
            return CoordinateForm{uv->Set, {wx * m[0] + wy * m[3], wx * m[1] + wy * m[4], wx * m[2] + wy * m[5]}};
        }
        return Fold(op, node, scope, out_type);
    }

    // Combine coordinates from one set only and represent constant sample components with zero scale and the value as bias.
    Expr Combine(const mx::GraphNode &node, uint32_t scope) {
        const auto &d = Lib.Declarations[node.Declaration];
        std::vector<Expr> parts;
        for (uint32_t p = 0; p < d.Inputs.size(); ++p) parts.push_back(Input(scope, node, p));
        if (std::ranges::all_of(parts, [](const Expr &e) { return std::holds_alternative<Number>(e); })) {
            Number result;
            for (const auto &part : parts) result.V.append_range(std::get<Number>(part).V);
            return result;
        }
        if (parts.size() == 2u) {
            const auto *x = std::get_if<CoordinateForm>(&parts[0]), *y = std::get_if<CoordinateForm>(&parts[1]);
            if (x && y && x->Set == y->Set) return Coordinates{x->Set, {x->R[0], x->R[1], x->R[2], y->R[0], y->R[1], y->R[2]}};
        }
        std::optional<uint32_t> sample;
        Texels combined{.Count = 0u};
        for (const auto &part : parts) {
            if (const auto *n = std::get_if<Number>(&part)) {
                for (const auto v : n->V) {
                    if (combined.Count == 4u) return Unknown{};
                    combined.Channel[combined.Count] = 0u;
                    combined.Scale[combined.Count] = 0.f;
                    combined.Bias[combined.Count++] = v;
                }
                continue;
            }
            const auto *t = std::get_if<Texels>(&part);
            if (!t || (sample && *sample != t->Sample) || combined.Count + t->Count > 4u) return Unknown{};
            sample = t->Sample;
            for (uint32_t i = 0; i < t->Count; ++i) {
                combined.Channel[combined.Count] = t->Channel[i];
                combined.Scale[combined.Count] = t->Scale[i];
                combined.Bias[combined.Count++] = t->Bias[i];
            }
        }
        combined.Sample = *sample;
        return combined;
    }
    Expr Convert(const Expr &source, mx::Type from, mx::Type to) {
        const auto widen = [&](std::vector<float> v) {
            const auto count = mx::Words(to);
            if (v.size() == 1u) v.assign(count, v[0]);
            else if (v.size() > count) v.resize(count);
            else
                while (v.size() < count) v.push_back(v.size() == 3u ? 1.f : 0.f);
            return v;
        };
        if (const auto *n = std::get_if<Number>(&source)) return Number{widen(n->V)};
        if (const auto *uv = std::get_if<Coordinates>(&source)) return to == mx::Type::Vector2 ? Expr{*uv} : Expr{Unknown{}};
        const auto *texels = std::get_if<Texels>(&source);
        if (!texels || from == mx::Type::Boolean || from == mx::Type::Integer || to == mx::Type::Boolean || to == mx::Type::Integer) return Unknown{};
        auto converted = *texels;
        const auto count = mx::Words(to);
        if (texels->Count == 1u) {
            converted.Channel.fill(texels->Channel[0]);
            converted.Scale.fill(texels->Scale[0]);
            converted.Bias.fill(texels->Bias[0]);
        } else {
            // Fill missing alpha with one and other components with zero.
            for (uint32_t i = texels->Count; i < count; ++i) {
                converted.Channel[i] = 0u;
                converted.Scale[i] = 0.f;
                converted.Bias[i] = i == 3u ? 1.f : 0.f;
            }
        }
        converted.Count = count;
        return converted;
    }
    Expr Component(const Expr &source, uint32_t component, uint32_t width) {
        if (const auto *n = std::get_if<Number>(&source)) {
            // Extract returns one vector from a matrix or one scalar from a vector.
            if (component >= n->V.size() / width) return Unknown{};
            const auto first = n->V.begin() + component * width;
            return Number{{first, first + width}};
        }
        if (const auto *uv = std::get_if<Coordinates>(&source)) {
            if (component > 1u) return Unknown{};
            const auto *row = &uv->M[component * 3u];
            return CoordinateForm{uv->Set, {row[0], row[1], row[2]}};
        }
        const auto *texels = std::get_if<Texels>(&source);
        if (!texels || component >= texels->Count) return Unknown{};
        return Texels{texels->Sample, 1u, {texels->Channel[component]}, {texels->Scale[component]}, {texels->Bias[component]}};
    }
    Expr Arithmetic(std::string_view op, const Expr &a, const Expr &b, mx::Type type) {
        const auto count = mx::Words(type);
        const auto at = [&](const Number &n, size_t i) { return n.V.size() == 1u ? n.V[0] : n.V[i]; };
        const auto apply = [&](float x, float y) {
            if (op == "add") return x + y;
            if (op == "subtract") return x - y;
            if (op == "multiply") return x * y;
            return x / y;
        };
        const auto *x = std::get_if<Number>(&a), *y = std::get_if<Number>(&b);
        if (const auto *normal = std::get_if<RotatedNormal>(&a); normal && y && y->V.size() == 1u && (op == "add" || op == "multiply")) {
            const auto encoded = Arithmetic(op, normal->Components, b, type);
            if (const auto *texels = std::get_if<Texels>(&encoded)) return RotatedNormal{*texels, normal->Scope, normal->Degrees};
        }
        if (const auto *angle = std::get_if<DirectionAngle>(x ? &b : &a); angle && (x || y) && op == "add") return DirectionAngle{angle->Sample, angle->Offset + (x ? x : y)->V[0]};
        if (x && y) {
            if (type == mx::Type::Matrix33 || type == mx::Type::Matrix44) return Unknown{};
            Number result;
            for (size_t i = 0; i < count; ++i) result.V.push_back(apply(at(*x, i), at(*y, i)));
            return result;
        }
        // Constant minus sample negates scale and constant divided by sample is non-affine.
        if (const auto *t = std::get_if<Texels>(y ? &a : &b); t && (y || (x && op != "divide"))) {
            auto scaled = *t;
            for (size_t i = 0; i < t->Count; ++i) {
                const float k = at(y ? *y : *x, i);
                const auto with = [&](float v) { return y ? apply(v, k) : apply(k, v); };
                if (op == "multiply" || op == "divide") scaled.Scale[i] = with(t->Scale[i]);
                else if (op == "subtract" && !y) scaled.Scale[i] = -t->Scale[i];
                scaled.Bias[i] = with(t->Bias[i]);
            }
            return scaled;
        }
        const auto affine = [&](const auto &value, const Number &k, bool left) -> Expr {
            auto mapped = value;
            constexpr bool Pair = std::is_same_v<std::decay_t<decltype(value)>, Coordinates>;
            const size_t rows = Pair ? 2u : 1u;
            auto *m = [&] {
                if constexpr (Pair) return mapped.M.data();
                else return mapped.R.data();
            }();
            for (size_t r = 0; r < rows; ++r) {
                const float c = at(k, r);
                auto *row = m + 3 * r;
                if (op == "multiply" || (op == "divide" && left)) {
                    for (size_t i = 0; i < 3; ++i) row[i] = apply(row[i], c);
                } else if (op == "add" || (op == "subtract" && left)) {
                    row[2] = apply(row[2], c);
                } else if (op == "subtract") {
                    for (size_t i = 0; i < 3; ++i) row[i] = -row[i];
                    row[2] += c;
                } else {
                    return Expr{Unknown{}};
                }
            }
            return Expr{mapped};
        };
        if (const auto *uv = std::get_if<Coordinates>(&a); uv && y) return affine(*uv, *y, true);
        if (const auto *uv = std::get_if<Coordinates>(&b); uv && x) return affine(*uv, *x, false);
        if (const auto *f = std::get_if<CoordinateForm>(&a); f && y) return affine(*f, *y, true);
        if (const auto *f = std::get_if<CoordinateForm>(&b); f && x) return affine(*f, *x, false);
        return Unknown{};
    }

    Expr Fold(std::string_view op, const mx::GraphNode &node, uint32_t scope, mx::Type type) {
        const auto &d = Lib.Declarations[node.Declaration];
        std::vector<Number> inputs;
        for (uint32_t p = 0; p < d.Inputs.size(); ++p) {
            if (d.Inputs[p].Type == mx::Type::String || d.Inputs[p].Type == mx::Type::Filename) continue;
            const auto value = Input(scope, node, p);
            const auto *number = std::get_if<Number>(&value);
            if (!number) return Unknown{};
            inputs.push_back(*number);
        }
        const auto count = mx::Words(type);
        const auto at = [&](size_t input, size_t i) { return inputs[input].V.size() == 1u ? inputs[input].V[0] : inputs[input].V[i]; };
        const auto map = [&](auto &&f) {
            Number result;
            for (size_t i = 0; i < count; ++i) result.V.push_back(f(i));
            return Expr{result};
        };
        if (op == "power") return map([&](size_t i) { return std::pow(at(0, i), at(1, i)); });
        if (op == "sqrt") return map([&](size_t i) { return std::sqrt(at(0, i)); });
        if (op == "absval") return map([&](size_t i) { return std::abs(at(0, i)); });
        if (op == "min") return map([&](size_t i) { return std::min(at(0, i), at(1, i)); });
        if (op == "max") return map([&](size_t i) { return std::max(at(0, i), at(1, i)); });
        if (op == "clamp") return map([&](size_t i) { return std::clamp(at(0, i), at(1, i), at(2, i)); });
        if (op == "mix") return map([&](size_t i) { return at(1, i) + (at(0, i) - at(1, i)) * at(2, i); });
        if (op == "sin") return map([&](size_t i) { return std::sin(at(0, i)); });
        if (op == "cos") return map([&](size_t i) { return std::cos(at(0, i)); });
        if (op == "atan2") return map([&](size_t i) { return std::atan2(at(0, i), at(1, i)); });
        if (op == "magnitude") {
            float sum = 0.f;
            for (const auto v : inputs[0].V) sum += v * v;
            return Number{{std::sqrt(sum)}};
        }
        if (op == "roughness_anisotropy") {
            const float roughness = inputs[0].V[0], anisotropy = inputs[1].V[0];
            const float squared = std::clamp(roughness * roughness, std::numeric_limits<float>::epsilon(), 1.f);
            if (anisotropy <= 0.f) return Number{{squared, squared}};
            const float aspect = std::sqrt(1.f - std::clamp(anisotropy, 0.f, .98f));
            return Number{{std::min(squared / aspect, 1.f), squared * aspect}};
        }
        return Unknown{};
    }
};

std::optional<TextureInfo> TextureOf(const ImageSample &sample, uint32_t texcoord, uint32_t slot, std::span<const uint32_t> channels, bool srgb) {
    for (auto mode : {std::string_view{sample.AddressU}, std::string_view{sample.AddressV}})
        if (!mode.empty() && !std::ranges::contains(ops::AddressModes, mode)) return {};
    if (!sample.Filter.empty() && sample.Filter != "linear" && sample.Filter != "closest") return {};
    auto sampling = ops::ImageSampling(sample.AddressU, sample.AddressV, sample.Filter, srgb);
    // Constant wrapping matches a transparent black border only for a zero default.
    if (sampling.WrapS == TextureWrap::ClampToBlack || sampling.WrapT == TextureWrap::ClampToBlack)
        for (uint32_t c : channels)
            if (c < sample.Default.size() && sample.Default[c] != 0.f) return {};
    // Prefer filter extensions over filtertype.
    const auto named = [&](auto names, std::string_view name, auto &filter) {
        if (const auto found = std::ranges::find(names, name); found != names.end()) filter = std::remove_cvref_t<decltype(filter)>(found - names.begin());
    };
    named(ops::TextureFilterNames, sample.Filters[0], sampling.MagFilter);
    named(ops::TextureFilterNames, sample.Filters[1], sampling.MinFilter);
    named(ops::MipFilterNames, sample.Filters[2], sampling.Mip);
    TextureInfo info{.Slot = slot, .TexCoord = uint16_t(texcoord), .Sampling = PackSampling(sampling)};
    // Flip V before and after scale, rotation and translation.
    if (!sample.Transform && sample.At.M == std::array<float, 6>{1, 0, 0, 0, 1, 0}) return info;
    const auto transform = sample.Transform ? std::optional{sample.Transform->Value} : ops::UvTransformOf(sample.At.M);
    if (!transform) return {};
    info.UvOffset = transform->Offset;
    info.UvScale = transform->Scale;
    info.UvRotation = transform->Rotation;
    return info;
}

ImageHead HeadOf(const std::string &path) {
    constexpr size_t limit = 1u << 16u;
    const auto inspect = [](std::span<const std::byte> bytes) { return ImageHead{SniffMimeType(bytes), AutoSrgb(bytes)}; };
    if (const auto member = usd::MapPackageMember(path)) return inspect(member->Bytes.first(std::min(member->Bytes.size(), limit)));
    return inspect(File::ReadHead(path, limit).value_or({}));
}

bool Linear(std::string_view space) { return space.empty() || space == "lin_rec709" || space == "raw" || space == "none"; }
// Floating-point texture formats lack sRGB decoding.
bool Floating(const ImageHead &head) { return head.Type == MimeType::EXR || head.Type == MimeType::HDR; }

void ReadHeads(ImportedImage &image, const std::string &file) {
    if (file.empty() || IsSequence(file)) return;
    if (!file.contains(UdimToken)) {
        image.Head = HeadOf(file);
        return;
    }
    image.Tiles = UdimTiles(file);
    for (auto &tile : image.Tiles) {
        const auto head = HeadOf(tile.Path);
        tile.Type = head.Type;
        if (image.Head.Type == MimeType::None) image.Head = head;
    }
}

std::string Filename(const std::string &file) { return std::filesystem::path{usd::InnermostPath(file)}.filename().string(); }

state::Entity ReadImage(state::Registry &r, const std::string &file, MimeType type, const std::string &name, bool embedded, bool tile) {
    auto source = [&]() -> std::variant<std::string, std::vector<std::byte>> {
        if (embedded || file.ends_with(']')) {
            if (const auto asset = usd::MapAsset(file)) return std::vector<std::byte>{asset->Bytes.begin(), asset->Bytes.end()};
        }
        return project::AssetReference(r, file).string();
    }();
    return AddImage(r, std::move(source), type, name, tile);
}

state::Entity ReadTiles(state::Registry &r, const std::string &file, const std::string &name, std::span<const TileFile> files, bool embedded, state::Entity entity = state::Null) {
    if (entity == state::Null) entity = r.create();
    else
        for (const auto &[_, image] : r.get<const Udim>(entity).Tiles) r.destroy(image);
    Udim set{name, embedded || file.ends_with(']') ? "" : project::AssetReference(r, file).string()};
    for (const auto &[number, path, type] : files) set.Tiles.emplace(number, ReadImage(r, path, type, Filename(path), embedded, true));
    r.emplace_or_replace<Udim>(entity, std::move(set));
    return entity;
}

constexpr std::string_view Digits{"0123456789"};

// Replace the last tile number in a name with the token. Return the number, or nothing without one.
std::string SubstituteTile(std::string &name) {
    for (auto end = name.size(); end;) {
        const auto last = name.find_last_of(Digits, end - 1);
        if (last == std::string::npos) break;
        end = name.find_last_not_of(Digits, last) + 1;
        if (last + 1 - end != 4) continue;
        const auto tile = name.substr(end, 4);
        if (const auto number = std::stoul(tile); number < UdimFirst || number >= UdimFirst + UdimCount) continue;
        name.replace(end, 4, UdimToken);
        return tile;
    }
    return {};
}
} // namespace

std::expected<std::filesystem::path, std::string> SequencePattern(const std::filesystem::path &path, bool tiled, std::span<const std::string> files) {
    auto name = path.stem().string();
    std::string tile{UdimToken};
    if (tiled && !name.contains(UdimToken) && (tile = SubstituteTile(name)).empty()) return std::unexpected{"Choose a frame with a UDIM number from 1001 to 1100"};
    const auto extension = path.extension().string();
    if (!IsSequence(name)) {
        const auto last = name.find_last_of(Digits);
        if (last == std::string::npos) return std::unexpected{"Choose a numbered image sequence"};
        const auto first = name.find_last_not_of(Digits, last) + 1;
        const auto part = [&](size_t from, size_t to) {
            auto text = name.substr(from, to - from);
            if (const auto at = text.find(UdimToken); at != std::string::npos) text.replace(at, UdimToken.size(), tile);
            return text;
        };
        const auto before = part(0, first), after = part(last + 1, name.size()) + extension;
        // Numbers have as many digits as the shortest one. A leading zero shows that this one has no more.
        auto width = last + 1 - first;
        const auto compare = [&](const std::filesystem::path &file) {
            const auto other = file.filename().string();
            if (other.size() <= before.size() + after.size() || !other.starts_with(before) || !other.ends_with(after)) return;
            const auto digits = std::string_view{other}.substr(before.size(), other.size() - before.size() - after.size());
            if (digits.find_first_not_of(Digits) == digits.npos) width = std::min(width, digits.size());
        };
        std::error_code error;
        if (name[first] != '0') {
            std::ranges::for_each(files, compare);
            if (files.empty())
                for (const auto &entry : std::filesystem::directory_iterator{path.parent_path(), error}) compare(entry.path());
        }
        name.replace(first, last + 1 - first, width == 1 ? "{frame}" : std::format("{{0{}frame}}", width));
    }
    return path.parent_path() / (name + extension);
}
std::vector<int> SequenceFrames(const std::filesystem::path &pattern) {
    std::vector<int> frames;
    const auto name = pattern.filename().string();
    const auto offset = name.find('{');
    if (offset == std::string::npos) return frames;
    std::error_code error;
    for (const auto &entry : std::filesystem::directory_iterator(pattern.parent_path(), error)) {
        const auto file = entry.path().filename().string();
        if (file.size() <= offset) continue;
        int n;
        if (std::from_chars(file.data() + offset, file.data() + file.size(), n).ec == std::errc{} && n >= 0 && FrameFile(name, n) == file) frames.push_back(n);
    }
    std::ranges::sort(frames);
    return frames;
}
std::expected<state::Entity, std::string> LinkUdim(state::Registry &r, const std::filesystem::path &path, state::Entity set) {
    auto name = path.filename().string();
    if (!SubstituteTile(name).empty()) {
        const auto file = project::ResolveAsset(r, path.parent_path() / name).string();
        ImportedImage image;
        ReadHeads(image, file);
        if (image.Tiles.empty()) return std::unexpected{"No matching tiles found"};
        return ReadTiles(r, file, name, image.Tiles, false, set);
    }
    return std::unexpected{"Choose a tile with a number from 1001 to 1100 in its filename"};
}

const ImportedImage &ImportImage(state::Registry &r, MaterialImport &context, const std::string &file, const usd::HeldImage &held) {
    const auto [it, fresh] = context.Images.try_emplace(file);
    auto &image = it->second;
    if (image.Image != state::Null) return image;
    if (fresh) ReadHeads(image, file);
    const auto name = held.Name.value_or(Filename(file));
    if (file.contains(UdimToken) && !IsSequence(file)) image.Image = ReadTiles(r, file, name, std::exchange(image.Tiles, {}), held.Embedded);
    else image.Image = ReadImage(r, file, image.Head.Type, name, held.Embedded, false);
    return image;
}

void ReadNetworks(MaterialImport &context, std::span<const usd::Prim> materials) {
    const auto &lib = mx::Libraries();
    std::vector<decltype(context.Images)::iterator> pending;
    if (materials.empty()) return;
    const auto time = usd::TimeOf(*materials.front().Owner);
    for (const auto material : materials) {
        auto network = ReadNetwork(material, context.DocumentColorSpace, time);
        if (!network) continue;
        for (const auto &node : network->Nodes) {
            for (const auto &input : node.Inputs) {
                const auto *value = lib.Declarations[node.Declaration].Inputs[input.Input].Type == mx::Type::Filename ? std::get_if<mx::Value>(&input.Source) : nullptr;
                if (const auto *file = value ? std::get_if<std::string>(value) : nullptr)
                    if (const auto [it, fresh] = context.Images.try_emplace(*file); fresh) pending.push_back(it);
            }
        }
        context.Networks.emplace(usd::Path(material), std::make_shared<ShadeNetwork>(std::move(*network)));
    }
    ParallelFor(uint32_t(pending.size()), [&](uint32_t i) { ReadHeads(pending[i]->second, pending[i]->first); });
}

namespace {
struct SurfaceSource {
    std::optional<mx::Source> Source;
    mx::Type Type;
};

struct Builder {
    state::Registry &R;
    MaterialImport &Context;
    const mx::Library &Lib{mx::Libraries()};
    ShadeNetwork Net;
    Analysis A{Lib, Net};
    std::map<std::string, SurfaceSource, std::less<>> Surface; // Key by gltf_pbr or open_pbr_surface input name
    bool OpenPbrSource{}; // Use OpenPbr for open_pbr_surface and standard_surface
    std::vector<SourceInput> Unmapped;
    bool TangentNormal{}; // UsdPreviewSurface supplies tangent-space normals
    std::optional<float> Cutoff; // surface_unlit's alpha cutoff extension
    bool OpacityBlends{}; // Blend for opacity below one
    bool Unlit{};
    uint8_t HeldDisplay{}; // Display primvars of the bound gprims

    std::vector<std::string> Problems;

    state::Entity Material{state::Null};
    state::Entity SurfaceNode{state::Null};
    std::map<state::Entity, OpLiteralWords> Literals;

    const ImportedImage &ImageOf(const std::string &file) {
        const auto held = Net.Images.find(file);
        return ImportImage(R, Context, file, held == Net.Images.end() ? usd::HeldImage{} : held->second);
    }
    ImageRead ReadImage(const std::string &file, std::string_view space) {
        const auto &image = ImageOf(file);
        const bool srgb = !Floating(image.Head) && (space == "auto" ? image.Head.AutoSrgb : space == mx::SrgbTexture);
        return {image.Image, srgb, IsSequence(file) && space == "auto"};
    }
    // Sparse file keys can reference thousands of assets. Only an active member needs pixels.
    ImageRead FileKey(const std::string &file, std::string_view space) {
        if (file.empty()) return {};
        if (Context.Images.contains(file)) return ReadImage(file, space);
        auto [it, fresh] = Context.Keyed.try_emplace(file);
        if (fresh) {
            it->second = R.create();
            R.emplace<::Image>(it->second, project::AssetReference(R, file).string(), MimeType::None, Filename(file), InvalidSlot);
        }
        return {it->second, space == mx::SrgbTexture, space == "auto"};
    }
    PBRMaterial RecordValue{.DoubleSided = 1u};
    // Require an exact factor and zero bias for direct texture reads.
    std::optional<TextureInfo> Read(const Texels &texels, const TextureInfo &destination) {
        const auto &sample = A.Samples[texels.Sample];
        const auto read = ReadImage(sample.File, sample.ColorSpace);
        if (!read.Srgb && !Linear(sample.ColorSpace) && sample.ColorSpace != "auto") return {};
        const auto texture = TextureOf(sample, InternTextureUv(R, sample.At.Set), R.get<const ::Image>(read.ImageEntity).Slot, std::span{texels.Channel}.first(texels.Count), read.Srgb);
        if (texture && sample.Transform) {
            const auto targets = animation::TextureTransformTargets(RecordValue, destination);
            for (const auto &[path, target] : std::views::zip(sample.Transform->SampledPaths, targets)) {
                if (!path.empty()) Net.Sampled.at(path).UvChannels.push_back(target);
            }
        }
        return texture;
    }

    Expr Analyze(std::string_view name) {
        const auto &input = Surface.at(std::string{name});
        if (!input.Source) return Unknown{};
        return A.Source(Network, *input.Source, input.Type);
    }
    bool IsSet(std::string_view name) const {
        const auto found = Surface.find(name);
        return found != Surface.end() && found->second.Source;
    }
    std::optional<std::vector<float>> Constant(std::string_view name) {
        const auto found = Surface.find(name);
        if (found == Surface.end()) return {};
        if (!found->second.Source) return {};
        const auto expr = Analyze(name);
        const auto *number = std::get_if<Number>(&expr);
        return number ? std::optional{number->V} : std::nullopt;
    }

    // Omit op connections for inputs represented directly in the record.
    std::vector<std::pair<PbrInput, std::string>> Computed;

    void ReadInput(std::string_view name, PbrInput input, float &factor, TextureChannel *texture) {
        const auto expr = Analyze(name);
        const bool gltf = RecordValue.Model == SurfaceModel::Gltf;
        const bool occlusion = gltf && input == PbrInput::Occlusion;
        const bool thickness = input == PbrInput::IridescenceThickness;
        if (const auto *n = std::get_if<Number>(&expr)) {
            // glTF interpolates from white to the sample, so only white is representable without a texture.
            if (!occlusion) factor = n->V[0];
            else if (n->V[0] != 1.f) Computed.emplace_back(input, name);
            return;
        }
        if (const auto *t = std::get_if<Texels>(&expr); t && texture && t->Count == 1u && (thickness || t->Bias[0] == (occlusion ? 1.f - t->Scale[0] : 0.f))) {
            // Texture reads use the original channel. The material applies the scale and bias.
            if (const auto info = Read(*t, texture->Texture)) {
                *texture = {*info, ColorChannel(t->Channel[0])};
                factor = t->Scale[0];
                if (thickness) {
                    RecordValue.Iridescence.ThicknessMinimum = t->Bias[0];
                    factor += t->Bias[0];
                }
                return;
            }
        }
        Computed.emplace_back(input, name);
    }
    void ReadInput(std::string_view name, PbrInput input, vec3 &factor, TextureInfo *texture) {
        const auto expr = Analyze(name);
        if (const auto *n = std::get_if<Number>(&expr)) {
            factor = vec3{n->V[0], n->V[1], n->V[2]};
            return;
        }
        if (const auto *t = std::get_if<Texels>(&expr); t && texture && Rgb(*t) && t->Bias[0] == 0.f && t->Bias[1] == 0.f && t->Bias[2] == 0.f) {
            if (const auto info = Read(*t, *texture)) {
                *texture = *info;
                factor = vec3{t->Scale[0], t->Scale[1], t->Scale[2]};
                return;
            }
        }
        Computed.emplace_back(input, std::string{name});
    }

    // Use a normal texture and scale for representable normalmap nodes and the graph otherwise.
    void ReadInput(std::string_view name, PbrInput input, vec2 &scale, TextureInfo *image) {
        auto &texture = *image;
        const auto expr = Analyze(name);
        if (TangentNormal) {
            if (const auto *n = std::get_if<Number>(&expr); n && n->V == std::vector<float>{0, 0, 1}) return;
            // Decode [0, 1] to [-1, 1] before scaling both the scale and bias per tangent axis.
            if (const auto *t = std::get_if<Texels>(&expr); t && Rgb(*t) && t->Scale[2] == 2.f && t->Bias[2] == -1.f && t->Bias[0] == -t->Scale[0] / 2.f && t->Bias[1] == -t->Scale[1] / 2.f) {
                if (const auto info = Read(*t, texture)) {
                    texture = *info;
                    scale = vec2{t->Scale[0] / 2.f, t->Scale[1] / 2.f};
                    return;
                }
            }
            FrameOf(expr, texture);
            Computed.emplace_back(input, std::string{name});
            return;
        }
        const auto map = NormalMap(*Surface.at(std::string{name}).Source);
        if (!map) {
            Keep(name, *Surface.at(std::string{name}).Source, mx::Type::Vector3);
            return;
        }
        const auto encoded = A.Source(map->first, map->second.Encoded, mx::Type::Vector3);
        // Scaling encoded texels about 0.5 scales the decoded normal along the same axis.
        auto *t = std::get_if<Texels>(&encoded);
        if (const auto *rotated = std::get_if<RotatedNormal>(&encoded)) {
            const auto &transform = A.Samples[rotated->Components.Sample].Transform;
            if (transform && rotated->Scope == transform->Scope && rotated->Degrees == transform->Degrees && map->second.Scale == vec2{1}) t = &rotated->Components;
        }
        if (!map->second.ScaleSource && t && Rgb(*t) && t->Bias[0] == (1.f - t->Scale[0]) / 2.f && t->Bias[1] == (1.f - t->Scale[1]) / 2.f && t->Scale[2] == 1.f && t->Bias[2] == 0.f) {
            if (const auto info = Read(*t, texture)) {
                texture = *info;
                scale = vec2{map->second.Scale.x * t->Scale[0], map->second.Scale.y * t->Scale[1]};
                return;
            }
        }
        FrameOf(encoded, texture);
        Computed.emplace_back(input, std::string{name});
    }
    // Preserve texture coordinates and rotation to match the computed normal's tangent frame.
    void FrameOf(const Expr &normal, TextureInfo &texture) {
        if (const auto *rotated = std::get_if<RotatedNormal>(&normal)) {
            texture.TexCoord = uint16_t(InternTextureUv(R, A.Samples[rotated->Components.Sample].At.Set));
            return;
        }
        if (const auto *texels = std::get_if<Texels>(&normal)) {
            const auto &at = A.Samples[texels->Sample].At;
            texture.TexCoord = uint16_t(InternTextureUv(R, at.Set));
            if (const auto transform = ops::UvTransformOf(at.M)) texture.UvRotation = transform->Rotation;
        }
    }
    struct NormalMapped {
        mx::Source Encoded;
        vec2 Scale{1};
        const mx::Source *ScaleSource{};
        mx::Type ScaleType{};
    };
    std::optional<std::pair<uint32_t, NormalMapped>> NormalMap(mx::Source source, uint32_t scope = Network) {
        for (uint32_t step = 0; step < 64u; ++step) {
            if (const auto *input = std::get_if<mx::InterfaceInput>(&source)) {
                const auto &outer = A.Scopes[scope];
                const auto &owner = A.NodesOf(outer.Outer)[outer.Owner];
                const auto *set = SetSource(owner, input->Input);
                if (!set) return {};
                source = *set;
                scope = outer.Outer;
                continue;
            }
            const auto *output = std::get_if<mx::NodeOutput>(&source);
            if (!output) return {};
            const auto &node = A.NodesOf(scope)[output->Node];
            const auto &d = Lib.Declarations[node.Declaration];
            if (d.Node == "normalmap") {
                // Unset normal, tangent and bitangent inputs use the surface frame.
                for (const auto *frame : {"normal", "tangent", "bitangent"}) {
                    if (std::ranges::contains(node.Inputs, mx::PortOf(d, frame), &mx::GraphInput::Input)) return {};
                }
                NormalMapped mapped{SourceOrDefault(d, node, mx::PortOf(d, "in"))};
                const auto port = mx::PortOf(d, "scale");
                const auto scale = A.Input(scope, node, port);
                if (const auto *k = std::get_if<Number>(&scale)) mapped.Scale = vec2{k->V[0], k->V.back()};
                else {
                    mapped.ScaleSource = SetSource(node, port);
                    mapped.ScaleType = d.Inputs[port].Type;
                }
                return std::pair{scope, std::move(mapped)};
            }
            if (d.Node != "dot" && !A.InlinesGraph(scope, output->Node)) return {};
            if (d.Node == "dot") {
                const auto *in = SetSource(node, 0u);
                if (!in) return {};
                source = *in;
                continue;
            }
            const auto inner = A.InnerScope(scope, output->Node);
            source = A.Scopes[inner].Graph->Outputs[output->Output];
            scope = inner;
        }
        return {};
    }

    void Keep(std::string_view name, const mx::Source &source, mx::Type type) {
        SourceInput kept{.Name = std::string{name}, .Type = std::string{mx::Name(type)}, .Connected = !std::holds_alternative<mx::Value>(source)};
        if (const auto *value = std::get_if<mx::Value>(&source)) {
            if (const auto *text = std::get_if<std::string>(value)) kept.Text = *text;
            else kept.Words = std::get<Words>(*value);
        } else if (const auto *output = std::get_if<mx::NodeOutput>(&source)) {
            const auto &node = Net.Nodes[output->Node];
            kept.Text = std::format("{}.{}", node.Name, Lib.Declarations[node.Declaration].Outputs[output->Output].Name);
        }
        Unmapped.push_back(std::move(kept));
    }

    struct Link {
        SocketLink From;
        mx::Type Type;
    };
    struct Literal {
        mx::Type Type;
        Words Value;
    };
    using Emitted = std::variant<std::monostate, Literal, Text, Link>;

    Words WordsOf(const Number &n, mx::Type type) {
        Words words;
        for (const auto v : n.V) words.push_back(type == mx::Type::Integer || type == mx::Type::Boolean ? uint32_t(int32_t(v)) : std::bit_cast<uint32_t>(v));
        return words;
    }
    // An op decodes its file as linear or sRGB. A file no image was imported for is a sparse key.
    bool OpDecodes(const Text &file) {
        const auto &space = file.ColorSpace;
        const auto imported = Context.Images.find(file.V);
        return Linear(space) || space == "auto" || (space == mx::SrgbTexture && (imported == Context.Images.end() || !Floating(imported->second.Head)));
    }
    // Expand a node whose file has a color space that an op does not decode, so its inner image nodes convert the color space.
    bool ConvertsThroughGraph(uint32_t scope, uint32_t node) {
        if (!A.InlinesGraph(scope, node) || (scope == Network && Net.Animated(node))) return false;
        const auto &n = A.NodesOf(scope)[node];
        const auto &ports = Lib.Declarations[n.Declaration].Inputs;
        return std::ranges::any_of(std::views::iota(0u, uint32_t(ports.size())), [&](uint32_t p) {
            if (ports[p].Type != mx::Type::Filename) return false;
            const auto file = Get<Text>(A.Input(scope, n, p));
            if (file && !file->V.empty()) ImageOf(file->V);
            return file && !OpDecodes(*file);
        });
    }
    // Require a unique declaration for the input types and first output type.
    std::map<uint32_t, bool> Expressible;
    bool OpSelects(uint32_t declaration) {
        if (const auto found = Expressible.find(declaration); found != Expressible.end()) return found->second;
        const auto &d = Lib.Declarations[declaration];
        const auto *definition = DefinitionOf(d.Node);
        std::vector<mx::TypedInput> typed;
        for (const auto &port : d.Inputs) {
            if (mx::Words(port.Type) || mx::Distribution(port.Type) || port.Type == mx::Type::Filename || port.Type == mx::Type::String) typed.push_back({port.Name, port.Type});
        }
        const auto resolved = definition ? ops::Resolve(Lib, d.Node, typed, definition->StoresOutput ? std::optional{d.Outputs.front().Type} : std::nullopt) : std::nullopt;
        return Expressible.emplace(declaration, resolved && resolved->Declaration == declaration).first->second;
    }
    Emitted Emit(uint32_t scope, const mx::Source &source, mx::Type type, std::string_view color_space = {}) {
        if (mx::Distribution(type)) {
            if (const auto *link = std::get_if<mx::NodeOutput>(&source)) return OpOutput(scope, link->Node, link->Output);
            return {};
        }
        if (type == mx::Type::Integer)
            if (const auto *value = std::get_if<mx::Value>(&source)) return Literal{type, std::get<Words>(*value)};
        const auto expr = A.Source(scope, source, type, color_space);
        // Keep authored numeric nodes shared across graph branches, even if all their current inputs are uniform.
        if (const auto *n = std::get_if<Number>(&expr); n && mx::Words(type)) {
            const auto *link = std::get_if<mx::NodeOutput>(&source);
            if (!link || scope != Network || !OpSelects(Net.Nodes[link->Node].Declaration)) return Literal{type, WordsOf(*n, type)};
        }
        if (const auto *text = std::get_if<Text>(&expr)) return *text;
        // Share one node per name.
        if (const auto *uv = std::get_if<Coordinates>(&expr); uv && type == mx::Type::Vector2 && uv->M == std::array<float, 6>{1, 0, 0, 0, 1, 0}) {
            if (const auto found = Texcoords.find(uv->Set); found != Texcoords.end()) return found->second;
            return Texcoords.emplace(uv->Set, Make("geompropvalue", {{"geomprop", Text{uv->Set, ""}}}, mx::Type::Vector2)).first->second;
        }
        return std::visit(
            overloaded{
                [&](const mx::Value &value) -> Emitted {
                    const auto number = A.ValueOf(value, type, color_space);
                    return Literal{type, WordsOf(std::get<Number>(number), type)};
                },
                [&](const mx::NodeOutput &output) -> Emitted {
                    // Equal-width vector and color conversions preserve input words.
                    const auto &node = A.NodesOf(scope)[output.Node];
                    const auto &d = Lib.Declarations[node.Declaration];
                    const auto vector_color = [](mx::Type a, mx::Type b) { return (a == mx::Type::Vector3 && b == mx::Type::Color3) || (a == mx::Type::Vector4 && b == mx::Type::Color4); };
                    if (d.Node == "convert" && (scope != Network || !Net.SampledPorts.contains({output.Node, 0})) && node.Inputs.size() == 1u && (vector_color(d.Inputs[0].Type, d.Outputs[0].Type) || vector_color(d.Outputs[0].Type, d.Inputs[0].Type))) return Emit(scope, node.Inputs[0].Source, d.Inputs[0].Type);
                    const bool inline_graph = A.InlinesGraph(scope, output.Node) && (Lib.Declarations[node.Declaration].Node == "UsdUVTexture" || !OpSelects(node.Declaration)) && !(scope == Network && (Net.ShaderMetadata.contains(output.Node) || Net.Animated(output.Node)));
                    if ((scope == Network && Net.Inlined[output.Node]) || ConvertsThroughGraph(scope, output.Node) || inline_graph) {
                        const auto inner = A.InnerScope(scope, output.Node);
                        return Emit(inner, A.Scopes[inner].Graph->Outputs[output.Output], type);
                    }
                    return OpOutput(scope, output.Node, output.Output);
                },
                [&](const mx::InterfaceInput &input) -> Emitted {
                    const auto &outer = A.Scopes[scope];
                    const auto &owner = A.NodesOf(outer.Outer)[outer.Owner];
                    const auto &port = Lib.Declarations[owner.Declaration].Inputs[input.Input];
                    const auto set = std::ranges::find(owner.Inputs, input.Input, &mx::GraphInput::Input);
                    if (set != owner.Inputs.end()) return Emit(outer.Outer, set->Source, port.Type, set->ColorSpace);
                    if (!port.DefaultGeomProp) return Literal{port.Type, WordsOf(std::get<Number>(A.ValueOf(port.Default, port.Type, "")), port.Type)};
                    return GeomPropOutput(port);
                },
            },
            source
        );
    }
    state::Entity CreateOp(const mx::Declaration &d) {
        const auto *definition = DefinitionOf(d.Node);
        const auto op = R.create();
        // A named read needs no default to set its type.
        R.emplace<Op>(op, d.Node, definition->StoresOutput || d.Node == "geompropvalue" ? std::optional{d.Outputs.front().Type} : std::nullopt);
        AddToGraph(R, Material, {op, KindOf<Op>}, std::vector<SocketLink>(definition->Inputs));
        return op;
    }
    uint16_t OutputSocket(const mx::Declaration &d, uint32_t output) {
        const auto &definition = *DefinitionOf(d.Node);
        for (uint16_t s = definition.Inputs; s < definition.Sockets.size(); ++s)
            if (definition.Sockets[s].Name == d.Outputs[output].Name) return s;
        return definition.Inputs;
    }
    Emitted GeomPropOutput(const mx::Port &port) {
        const auto &geomprop = Lib.GeomProps[*port.DefaultGeomProp];
        const auto &d = Lib.Declarations[geomprop.Declaration];
        const auto op = CreateOp(d);
        for (const auto &input : geomprop.Inputs) Apply(op, d, d.Inputs[input.Input], ValueEmitted(input.Source, d.Inputs[input.Input].Type));
        return Link{{op, OutputSocket(d, 0u)}, d.Outputs[0].Type};
    }
    Emitted ValueEmitted(const mx::Source &source, mx::Type type) {
        const auto &value = std::get<mx::Value>(source);
        if (const auto *text = std::get_if<std::string>(&value)) return Text{*text, ""};
        return Literal{type, std::get<Words>(value)};
    }
    void Apply(state::Entity op, const mx::Declaration &d, const mx::Port &port, const Emitted &emitted) {
        const auto &definition = *DefinitionOf(d.Node);
        std::visit(
            overloaded{
                [](std::monostate) {},
                [&](const Literal &literal) {
                    R.patch<Op>(op, [&](Op &edited) { edited.Literals.insert_or_assign(port.Name, literal.Type); });
                    Literals[op].insert_or_assign(port.Name, std::pair{literal.Type, literal.Value});
                },
                [&](const Text &text) {
                    if (port.Type != mx::Type::Filename) {
                        R.patch<Op>(op, [&](Op &edited) { edited.Texts.insert_or_assign(port.Name, text.V); });
                        return;
                    }
                    if (text.V.empty()) return;
                    if (!text.V.contains(UdimToken) && !IsSequence(text.V) && !Exists(text.V)) A.MissingFiles.insert(text.V);
                    const auto read = ReadImage(text.V, text.ColorSpace);
                    if (const auto *set = R.try_get<const Udim>(read.ImageEntity); set && set->Tiles.empty()) A.MissingFiles.insert(text.V);
                    R.patch<Op>(op, [&](Op &edited) { edited.Images.insert_or_assign(port.Name, read); });
                },
                [&](const Link &link) {
                    if (const auto socket = InputSocket(definition, port.Name)) SetInput(R, op, *socket, link.From);
                },
            },
            emitted
        );
    }
    struct NodeOps {
        state::Entity Op;
        std::optional<Link> Read;
    };
    std::map<std::pair<uint32_t, uint32_t>, NodeOps> Ops; // By scope and node
    std::map<std::string, Link> Texcoords;
    // Supply explicit defaults to disambiguate overloaded declarations.
    state::Entity DeclaredOp(uint32_t declaration, std::span<const std::pair<uint32_t, Emitted>> inputs) {
        const auto &d = Lib.Declarations[declaration];
        const auto op = CreateOp(d);
        std::vector<mx::TypedInput> typed;
        for (const auto &[port, emitted] : inputs) {
            Apply(op, d, d.Inputs[port], emitted);
            if (const auto *literal = std::get_if<Literal>(&emitted)) typed.push_back({d.Inputs[port].Name, literal->Type});
            else if (const auto *link = std::get_if<Link>(&emitted)) typed.push_back({d.Inputs[port].Name, link->Type});
            else if (!std::holds_alternative<std::monostate>(emitted)) typed.push_back({d.Inputs[port].Name, d.Inputs[port].Type});
        }
        const auto output_type = R.get<const Op>(op).Output;
        for (const auto &port : d.Inputs) {
            const auto resolved = ops::Resolve(Lib, d.Node, typed, output_type);
            if (resolved && resolved->Declaration == declaration) break;
            if (!mx::Words(port.Type) || std::ranges::contains(typed, std::string_view{port.Name}, &mx::TypedInput::Name) || port.DefaultGeomProp) continue;
            Apply(op, d, port, Emit(Network, mx::Source{port.Default}, port.Type));
            typed.push_back({port.Name, port.Type});
        }
        return op;
    }
    Link Make(std::string_view node, std::vector<std::pair<std::string_view, Emitted>> inputs, mx::Type type) {
        std::vector<mx::TypedInput> typed;
        for (const auto &[name, emitted] : inputs) {
            if (const auto *literal = std::get_if<Literal>(&emitted)) typed.push_back({name, literal->Type});
            else if (const auto *link = std::get_if<Link>(&emitted)) typed.push_back({name, link->Type});
        }
        const auto declaration = *mx::FindDeclaration(Lib, node, typed, type);
        const auto &d = Lib.Declarations[declaration];
        std::vector<std::pair<uint32_t, Emitted>> ports;
        for (auto &[name, emitted] : inputs) ports.emplace_back(mx::PortOf(d, name), std::move(emitted));
        return {{DeclaredOp(declaration, ports), OutputSocket(d, 0u)}, type};
    }
    // Use a library conversion node when the texture format cannot decode to the working space.
    Link ToWorkingSpace(Link image, const Text &file) {
        const auto &space = file.ColorSpace;
        if (OpDecodes(file) || (image.Type != mx::Type::Color3 && image.Type != mx::Type::Color4)) return image;
        const auto conversion = std::format("{}_to_lin_rec709", space);
        if (mx::NodeDeclarations(Lib, conversion).empty()) {
            Net.UnconvertedSpaces.emplace(space);
            return image;
        }
        return Make(conversion, {{"in", image}}, image.Type);
    }
    Link Transform2d(const mx::Declaration &d, std::span<const std::pair<uint32_t, Emitted>> inputs) {
        const auto value = [&](std::string_view name) -> Emitted {
            const auto port = mx::PortOf(d, name);
            if (const auto set = std::ranges::find(inputs, port, &std::pair<uint32_t, Emitted>::first); set != inputs.end()) return set->second;
            return Emit(Network, mx::Source{d.Inputs[port].Default}, d.Inputs[port].Type);
        };
        // Negate USD rotation for clockwise MaterialX rotate2d.
        auto rotation = value("rotation");
        if (auto *literal = std::get_if<Literal>(&rotation)) literal->Value[0] = std::bit_cast<uint32_t>(-std::bit_cast<float>(literal->Value[0]));
        else rotation = Make("multiply", {{"in1", rotation}, {"in2", Literal{mx::Type::Float, {std::bit_cast<uint32_t>(-1.f)}}}}, mx::Type::Float);
        const auto scaled = Make("multiply", {{"in1", value("in")}, {"in2", value("scale")}}, mx::Type::Vector2);
        return Make("add", {{"in1", Make("rotate2d", {{"in", scaled}, {"amount", rotation}}, mx::Type::Vector2)}, {"in2", value("translation")}}, mx::Type::Vector2);
    }
    Link OpOutput(uint32_t scope, uint32_t node_index, uint32_t output) {
        const auto &node = A.NodesOf(scope)[node_index];
        const auto &d = Lib.Declarations[node.Declaration];
        auto found = Ops.find({scope, node_index});
        if (found == Ops.end()) {
            std::vector<std::pair<uint32_t, Emitted>> inputs;
            std::optional<Text> file;
            for (const auto &input : node.Inputs) {
                const auto &port = d.Inputs[input.Input];
                // An explicit nodedef default has the same editable control as an omitted one.
                if (mx::Distribution(d.Outputs[output].Type)) {
                    const auto *value = std::get_if<mx::Value>(&input.Source);
                    if (value && *value == port.Default && !Net.SampledPorts.contains({node_index, input.Input})) continue;
                }
                auto emitted = Emit(scope, input.Source, port.Type, input.ColorSpace);
                if (const auto *text = std::get_if<Text>(&emitted); text && port.Type == mx::Type::Filename) file = *text;
                inputs.emplace_back(input.Input, std::move(emitted));
            }
            const bool image = d.Node == "image" && file;
            if (SpecTransform(d)) {
                found = Ops.emplace(std::pair{scope, node_index}, NodeOps{state::Null, Transform2d(d, inputs)}).first;
            } else {
                const auto op = DeclaredOp(node.Declaration, inputs);
                if (d.Node == "UsdUVTexture" && !node.Extensions.empty()) {
                    if (auto *v = std::get_if<mx::Value>(&node.Extensions.front().Source))
                        R.patch<Op>(op, [&](Op &edited) { edited.Texts["sourceColorSpace"] = std::get<std::string>(*v); });
                }
                found = Ops.emplace(std::pair{scope, node_index}, NodeOps{op, image ? std::optional{ToWorkingSpace({{op, OutputSocket(d, 0u)}, d.Outputs[0].Type}, *file)} : std::nullopt}).first;
            }
            if (scope == Network) {
                if (const auto kept = Net.ShaderMetadata.find(node_index); kept != Net.ShaderMetadata.end()) {
                    const auto &emitted = found->second;
                    const auto op = emitted.Op != state::Null ? emitted.Op : emitted.Read->From.FromNode;
                    R.emplace_or_replace<usd::KeptPrims>(op, usd::KeptPrims{{{"", kept->second}}});
                }
            }
        }
        if (const auto &read = found->second.Read) return *read;
        return Link{{found->second.Op, OutputSocket(d, output)}, d.Outputs[output].Type};
    }

    void EnsureSurface() {
        if (SurfaceNode == state::Null) {
            R.emplace<MaterialGraph>(Material);
            R.emplace<GraphNodes>(Material);
            SurfaceNode = CreateNode(R, KindOf<graph::Surface>);
            AddToGraph(R, Material, {SurfaceNode, KindOf<graph::Surface>}, std::vector<SocketLink>(InputCount[KindOf<graph::Surface>]));
        }
    }
    void LinkSurface(PbrInput input, std::string_view name) {
        EnsureSurface();
        const auto &source = Surface.at(std::string{name});
        const bool world_normal = (input == PbrInput::Normal || input == PbrInput::ClearcoatNormal) && !TangentNormal;
        if (!world_normal) {
            SetInput(R, SurfaceNode, uint16_t(input), AsLink(Emit(Network, *source.Source, source.Type)).From);
            return;
        }
        // Decode tangent normals to [-1, 1] before applying tangent-axis scales.
        const auto map = NormalMap(*source.Source);
        const auto scalar = [](float v) { return Literal{mx::Type::Float, {std::bit_cast<uint32_t>(v)}}; };
        const auto encoding = EncodedNormal(map->first, map->second.Encoded);
        auto unit = encoding ? AsLink(Emit(map->first, *encoding, mx::Type::Vector3)) : Make("subtract", {{"in1", Make("multiply", {{"in1", AsLink(Emit(map->first, map->second.Encoded, mx::Type::Vector3))}, {"in2", scalar(2.f)}}, mx::Type::Vector3)}, {"in2", scalar(1.f)}}, mx::Type::Vector3);
        if (const auto &m = map->second; m.ScaleSource) {
            const auto scale = Emit(map->first, *m.ScaleSource, m.ScaleType);
            const auto axis = [&](uint32_t index) -> Emitted {
                if (m.ScaleType == mx::Type::Float) return scale;
                return Make("extract", {{"in", scale}, {"index", Literal{mx::Type::Integer, {index}}}}, mx::Type::Float);
            };
            const auto xy = Make("combine3", {{"in1", axis(0)}, {"in2", axis(1)}, {"in3", scalar(1.f)}}, mx::Type::Vector3);
            unit = Make("multiply", {{"in1", unit}, {"in2", xy}}, mx::Type::Vector3);
        } else if (const auto k = m.Scale; k != vec2{1}) unit = Make("multiply", {{"in1", unit}, {"in2", Literal{mx::Type::Vector3, {std::bit_cast<uint32_t>(k.x), std::bit_cast<uint32_t>(k.y), std::bit_cast<uint32_t>(1.f)}}}}, mx::Type::Vector3);
        SetInput(R, SurfaceNode, uint16_t(input), unit.From);
    }
    // Recover x from the encoded tangent normal add(multiply(x, 0.5), 0.5).
    const mx::Source *EncodedNormal(uint32_t scope, const mx::Source &encoded) const {
        const auto first_of = [&](const mx::Source *source, std::string_view op) -> const mx::Source * {
            const auto *node = A.LinkedNode(scope, source, op);
            if (!node || Lib.Declarations[node->Declaration].Inputs.size() != 2u || node->Inputs.size() != 2u) return nullptr;
            if (scope == Network && Net.Animated(uint32_t(node - Net.Nodes.data()))) return nullptr;
            const auto *half = SetSource(*node, 1u);
            const auto *value = std::get_if<mx::Value>(half);
            const auto *words = std::get_if<Words>(value);
            return words && !words->empty() && std::ranges::all_of(*words, [](uint32_t w) { return w == std::bit_cast<uint32_t>(0.5f); }) ? SetSource(*node, 0u) : nullptr;
        };
        return first_of(first_of(&encoded, "add"), "multiply");
    }
    Link AsLink(Emitted emitted) {
        if (const auto *literal = std::get_if<Literal>(&emitted)) return Make("constant", {{"value", *literal}}, literal->Type);
        return std::get<Link>(emitted);
    }
};

// Resolve the surface interface, adapting surface_unlit and standard_surface to the editable models.
std::expected<void, std::string> Translate(Builder &b) {
    const auto &lib = b.Lib;
    auto &net = b.Net;
    for (const auto &port : SurfaceDeclaration(SurfaceModel::Gltf).Inputs) b.Surface.emplace(port.Name, SurfaceSource{{}, port.Type});
    const auto surface = net.Nodes[net.Surface];
    const auto &d = lib.Declarations[surface.Declaration];
    // Retain unsupported source inputs only for nondefault values.
    const auto keep_unread = [&](const auto &read) {
        for (const auto &input : surface.Inputs) {
            const auto &port = d.Inputs[input.Input];
            const auto *value = std::get_if<mx::Value>(&input.Source);
            if (!read(input.Input, port) && !(value && *value == port.Default)) b.Keep(port.Name, input.Source, port.Type);
        }
    };
    if (d.Node == "gltf_pbr") {
        for (const auto &input : surface.Inputs) b.Surface.at(d.Inputs[input.Input].Name).Source = input.Source;
        for (uint32_t e = 0; e < mx::GltfExtensionInputs.size(); ++e) {
            const auto found = std::ranges::find(surface.Extensions, e, &mx::GraphInput::Input);
            b.Surface.emplace(mx::GltfExtensionInputs[e].Name, SurfaceSource{found == surface.Extensions.end() ? std::nullopt : std::optional{found->Source}, mx::GltfExtensionInputs[e].Type});
        }

        return {};
    }
    b.OpacityBlends = true;
    if (d.Name == "ND_surface") {
        auto &m = b.RecordValue;
        m.MetallicFactor = 0.f;
        m.Specular.Factor = 0.f;
        m.BaseColorFactor = {0.f, 0.f, 0.f, 1.f};
        b.Surface.at("alpha").Source = SourceOrDefault(d, surface, mx::PortOf(d, "opacity"));
        keep_unread([](auto, const auto &port) { return mx::Distribution(port.Type) || port.Name == "opacity"; });
        return {};
    }
    if (d.Node == "UsdPreviewSurface") {
        b.TangentNormal = true;
        b.Surface.clear();
        for (uint32_t i = 0; i < d.Inputs.size(); ++i) {
            const auto &port = d.Inputs[i];
            b.Surface.emplace(port.Name, SurfaceSource{SourceOrDefault(d, surface, i), port.Type});
        }
        const auto number = [&](std::string_view input) {
            const auto value = b.A.Input(Network, surface, mx::PortOf(d, input));
            const auto *n = std::get_if<Number>(&value);
            return n ? std::optional{n->V[0]} : std::nullopt;
        };
        auto &m = b.RecordValue;
        m.Model = SurfaceModel::UsdPreview;
        const auto workflow = number("useSpecularWorkflow"), threshold = number("opacityThreshold"), mode = number("opacityMode");
        if (!workflow || !threshold || !mode) return std::unexpected{"the workflow, opacity mode and threshold must be uniform"};
        m.SpecularWorkflow = *workflow != 0.f;
        m.Presence = *mode == 1.f;
        m.AlphaCutoff = *threshold;
        return {};
    }
    if (d.Node == "surface_unlit") {
        // Use emission color times emission for base color and opacity for alpha.
        b.Unlit = true;
        const auto source = [&](uint32_t port) { return SourceOrDefault(d, surface, port); };
        const auto emission = mx::PortOf(d, "emission"), emission_color = mx::PortOf(d, "emission_color"), opacity = mx::PortOf(d, "opacity");
        auto color = source(emission_color);
        if (const auto amount = source(emission); amount != mx::Source{d.Inputs[emission].Default}) {
            const auto multiply = *DeclarationNamed(lib, "ND_multiply_color3FA");
            const auto &times = lib.Declarations[multiply];
            net.Nodes.push_back({.Name = "surface_unlit_emission", .Declaration = multiply, .Inputs = {{mx::PortOf(times, "in1"), std::move(color)}, {mx::PortOf(times, "in2"), amount}}});
            net.Inlined.push_back(false);
            color = mx::NodeOutput{uint32_t(net.Nodes.size() - 1u), 0u};
        }
        b.Surface.at("base_color").Source = std::move(color);
        b.Surface.at("alpha").Source = source(opacity);
        const bool authored_opacity = SetSource(lib, surface, "opacity") != nullptr;
        for (const auto &extension : surface.Extensions) {
            const auto name = mx::UnlitExtensionInputs[extension.Input].Name;
            if (name == "alpha") {
                if (authored_opacity) continue;
                b.OpacityBlends = false;
            }
            b.Surface.at(std::string{name}).Source = extension.Source;
        }
        if (b.IsSet("alpha_mode")) b.OpacityBlends = false;
        if (b.OpacityBlends && b.IsSet("alpha_cutoff")) {
            const auto value = b.Constant("alpha_cutoff");
            if (!value) return std::unexpected{"its alpha_cutoff input is not constant"};
            b.Cutoff = (*value)[0];
        }
        keep_unread([&](uint32_t port, const mx::Port &) { return port == emission || port == emission_color || port == opacity; });
        return {};
    }
    if (d.Node != "standard_surface" && d.Node != "open_pbr_surface") return std::unexpected{std::format("its surface shader '{}' has no translation to gltf_pbr or open_pbr_surface", d.Name)};
    // Translate standard_surface through MaterialX and copy native open_pbr_surface inputs directly.
    b.OpenPbrSource = true;
    b.Surface.clear();
    const auto open = *DeclarationNamed(lib, "ND_open_pbr_surface_surfaceshader");
    const auto &open_ports = lib.Declarations[open].Inputs;
    for (const auto &port : open_ports) b.Surface.emplace(port.Name, SurfaceSource{{}, port.Type});
    if (d.Node == "open_pbr_surface") {
        for (const auto &input : surface.Inputs) b.Surface.at(d.Inputs[input.Input].Name).Source = input.Source;
    } else {
        const auto declaration = DeclarationNamed(lib, "ND_standard_surface_to_open_pbr_surface");
        if (!declaration) return std::unexpected{"the translation from standard_surface is missing"};
        mx::GraphNode node{.Name = "standard_surface_to_open_pbr_surface", .Declaration = *declaration};
        const auto &to = lib.Declarations[*declaration];
        for (const auto &input : surface.Inputs) {
            const auto port = std::ranges::find(to.Inputs, d.Inputs[input.Input].Name, &mx::Port::Name);
            if (port != to.Inputs.end()) node.Inputs.push_back({uint32_t(port - to.Inputs.begin()), input.Source, input.ColorSpace});
        }
        net.Nodes.push_back(std::move(node));
        net.Inlined.push_back(true);
        const auto translation = uint32_t(net.Nodes.size() - 1u);
        const auto &outputs = to.Outputs;
        for (auto &[name, input] : b.Surface) {
            const auto output = std::ranges::find(outputs, std::format("{}_out", name), &mx::Port::Name);
            if (output != outputs.end()) input.Source = mx::NodeOutput{translation, uint32_t(output - outputs.begin())};
        }
        // Supply world normals and tangents separately because the translation omits geometry inputs.
        for (const auto &[open_input, standard_input] : {std::pair{"geometry_normal", "normal"}, {"geometry_coat_normal", "coat_normal"}, {"geometry_tangent", "tangent"}, {"geometry_coat_tangent", "coat_tangent"}}) {
            if (const auto source = SetSource(lib, surface, standard_input)) b.Surface.at(open_input).Source = *source;
        }
        keep_unread([&](uint32_t, const mx::Port &port) {
            return std::ranges::contains(to.Inputs, port.Name, &mx::Port::Name) || std::ranges::contains(std::array{"normal", "coat_normal", "tangent", "coat_tangent"}, std::string_view{port.Name});
        });
    }
    // Prefer shader defaults to record defaults and use surface geometry for unspecified geometry inputs.
    for (const auto &port : open_ports) {
        auto &input = b.Surface.at(port.Name);
        if (!input.Source && !port.DefaultGeomProp) input.Source = mx::Source{port.Default};
    }
    return {};
}

// Preserve record values for missing or unnamed source inputs.
void ReadModel(Builder &b, PBRMaterial &m) {
    // Read anisotropy direction from red and green in [0, 1] and strength from blue.
    if (b.IsSet("anisotropy_strength") && b.IsSet("anisotropy_rotation")) {
        const auto strength = b.Analyze("anisotropy_strength"), rotation = b.Analyze("anisotropy_rotation");
        const auto *t = std::get_if<Texels>(&strength);
        const auto *angle = std::get_if<DirectionAngle>(&rotation);
        if (t && angle && t->Sample == angle->Sample && t->Count == 1u && t->Channel[0] == 2u && t->Bias[0] == 0.f) {
            if (const auto read = b.Read(Texels{t->Sample, 3u}, m.Anisotropy.Texture)) {
                m.Anisotropy = {.Strength = t->Scale[0], .Rotation = angle->Offset, .Texture = *read};
            }
        }
    }
    for (uint32_t i = 0; i < uint32_t(PbrInput::Count); ++i) {
        const auto input = PbrInput(i);
        if (input == PbrInput::Displacement) continue;
        const auto name = SurfaceInputName(input, m.Model);
        if (name.empty() || !b.IsSet(name)) continue;
        const auto &source = *b.Surface.at(std::string{name}).Source;
        const auto *from = std::get_if<mx::NodeOutput>(&source);
        const bool constant = from && b.Lib.Declarations[b.Net.Nodes[from->Node].Declaration].Node == "constant";
        const bool world_normal = !b.TangentNormal && (input == PbrInput::Normal || input == PbrInput::ClearcoatNormal);
        if ((constant && !world_normal) || input == PbrInput::Tangent || input == PbrInput::CoatTangent) b.Computed.emplace_back(input, name);
        else if (m.Anisotropy.Texture.Slot != InvalidSlot && (input == PbrInput::AnisotropyStrength || input == PbrInput::AnisotropyRotation)) continue;
        else VisitSurfaceValue(m, input, [&](auto &value, auto *texture) { b.ReadInput(name, input, value, texture); });
    }
}

// Return the primvar name that a geompropvalue node reads, or an empty name.
std::string ReadPrimvar(Builder &b, const auto &node) {
    const auto &d = b.Lib.Declarations[node.Declaration];
    if (d.Node != "geompropvalue") return {};
    const auto name = Get<Text>(b.A.Input(Network, node, mx::PortOf(d, "geomprop")));
    return name ? std::string{name->V} : std::string{};
}

// Remove default-one displayColor and displayOpacity factors and return their set.
uint8_t TakeDisplayFactors(Builder &b) {
    uint8_t taken = 0;
    for (const auto &[input, primvar, bit] : {std::tuple{PbrInput::BaseColor, ColorName, usd::DisplayColorBit}, {PbrInput::Alpha, OpacityName, usd::DisplayOpacityBit}}) {
        const auto surface = b.Surface.find(SurfaceInputName(input, b.RecordValue.Model));
        if (surface == b.Surface.end() || !surface->second.Source) continue;
        auto &source = surface->second.Source;
        const auto *product = std::get_if<mx::NodeOutput>(&*source);
        if (!product) continue;
        const auto &node = b.Net.Nodes[product->Node];
        const auto &d = b.Lib.Declarations[node.Declaration];
        const auto operand = [&](std::string_view name) { return SourceOrDefault(d, node, mx::PortOf(d, name)); };
        if (d.Node != "multiply" || d.Inputs.size() != 2u || d.Inputs[0].Type != d.Inputs[1].Type) continue;
        const auto factor = operand("in2");
        const auto *reader = std::get_if<mx::NodeOutput>(&factor);
        if (!reader || b.Net.Animated(reader->Node) || b.Net.Animated(product->Node)) continue;
        const auto &read = b.Net.Nodes[reader->Node];
        if (ReadPrimvar(b, read) != primvar) continue;
        const auto unit = Get<Number>(b.A.Input(Network, read, mx::PortOf(b.Lib.Declarations[read.Declaration], "default")));
        if (!unit || !std::ranges::all_of(unit->V, [](float v) { return v == 1.f; })) continue;
        source = operand("in1");
        taken |= bit;
    }
    return taken;
}

// Reduce displacement shaders to one numeric field so they use the regular material graph compiler.
void ReadDisplacement(Builder &b, uint32_t terminal) {
    auto &m = b.RecordValue;
    const auto node = [&](std::string_view declaration, std::vector<mx::GraphInput> inputs) -> mx::Source {
        const auto index = uint32_t(b.Net.Nodes.size());
        b.Net.Nodes.push_back({.Name = std::format("displacement_{}", index), .Declaration = *DeclarationNamed(b.Lib, declaration), .Inputs = std::move(inputs)});
        b.Net.Inlined.push_back(false);
        return mx::NodeOutput{index, 0};
    };
    struct Field {
        mx::Source Value{mx::Value{Words{0}}};
        mx::Type Type{mx::Type::Float};
    };
    std::map<uint32_t, Field> fields;
    const auto read = [&](this auto &self, uint32_t i) -> Field {
        const auto [it, fresh] = fields.try_emplace(i);
        auto &field = it->second;
        if (!fresh) return field;
        const auto &d = b.Lib.Declarations[b.Net.Nodes[i].Declaration];
        const auto source = [&](std::string_view name) { return SourceOrDefault(d, b.Net.Nodes[i], mx::PortOf(d, name)); };
        const auto branch = [&](std::string_view name) {
            const auto input = source(name);
            const auto *link = std::get_if<mx::NodeOutput>(&input);
            return link ? self(link->Node) : Field{};
        };
        if (d.Node == "dot") return field = branch("in");
        if (d.Node == "mix") {
            auto fg = branch("fg"), bg = branch("bg");
            if (fg.Type != bg.Type) {
                auto &scalar = fg.Type == mx::Type::Float ? fg : bg;
                scalar = {node("ND_combine3_vector3", {{2, scalar.Value}}), mx::Type::Vector3};
            }
            return field = {node(fg.Type == mx::Type::Float ? "ND_mix_float" : "ND_mix_vector3", {{0, fg.Value}, {1, bg.Value}, {2, source("mix")}}), fg.Type};
        }
        if (d.Node != "displacement" && d.Node != "UsdPreviewSurface") return field;
        field = {source("displacement"), d.Inputs[mx::PortOf(d, "displacement")].Type};
        if (d.Node == "displacement") {
            const auto factor = source("scale");
            if (const auto *literal = std::get_if<mx::Value>(&factor); literal && i == terminal)
                m.DisplacementScale = std::bit_cast<float>(std::get<Words>(*literal)[0]);
            else if (factor != mx::Source{d.Inputs[mx::PortOf(d, "scale")].Default})
                field.Value = node(field.Type == mx::Type::Float ? "ND_multiply_float" : "ND_multiply_vector3FA", {{0, field.Value}, {1, factor}});
        }
        return field;
    };
    auto [value, type] = read(terminal);
    // dPdu and dPdv inherit the conversion of positions to meters. Only normal distances need scaling.
    const auto units = b.Context.MetersPerUnit;
    if (const auto *literal = std::get_if<mx::Value>(&value)) {
        const auto &words = std::get<Words>(*literal);
        if (type == mx::Type::Vector3) m.DisplacementUV = {std::bit_cast<float>(words[0]), std::bit_cast<float>(words[1])};
        m.Displacement = std::bit_cast<float>(words.back()) * units;
        return;
    }
    if (type == mx::Type::Float) m.DisplacementScale *= units;
    else if (units != 1.f) {
        const mx::Value conversion{Words{std::bit_cast<uint32_t>(1.f), std::bit_cast<uint32_t>(1.f), std::bit_cast<uint32_t>(units)}};
        value = node("ND_multiply_vector3", {{0, std::move(value)}, {1, conversion}});
    }
    b.Surface["displacement"] = {std::move(value), type};
    b.Computed.emplace_back(PbrInput::Displacement, "displacement");
}

std::expected<PBRMaterial, std::string> Record(Builder &b) {
    if (const auto translated = Translate(b); !translated) return std::unexpected{std::format("Material '{}': {}", b.Net.Name, translated.error())};
    if (b.OpenPbrSource) b.RecordValue.Model = SurfaceModel::OpenPbr;
    const auto factors = TakeDisplayFactors(b);

    // Render both sides because geometry controls face culling.
    auto &m = b.RecordValue;
    ReadModel(b, m);
    if (b.Net.Displacement) ReadDisplacement(b, *b.Net.Displacement);
    m.Unlit = b.Unlit ? 1u : 0u;
    const auto uniform = [&](std::string_view name, auto &field) {
        if (!b.IsSet(name)) return;
        if (const auto value = b.Constant(name)) {
            if constexpr (std::is_same_v<std::decay_t<decltype(field)>, vec3>) field = vec3{(*value)[0], (*value)[1], (*value)[2]};
            else field = (*value)[0];
        } else {
            b.Keep(name, *b.Surface.at(std::string{name}).Source, b.Surface.at(std::string{name}).Type);
        }
    };
    const auto alpha_input = SurfaceInputName(PbrInput::Alpha, b.RecordValue.Model);
    if (b.OpenPbrSource) {
        // Closed volumes supply thickness for raster refraction and ray-traced media.
        float thin = 0.f;
        uniform("geometry_thin_walled", thin);
        m.Volume.ThicknessFactor = thin != 0.f ? 0.f : 1.f;
    } else if (m.Model != SurfaceModel::UsdPreview) {
        uniform("alpha_cutoff", m.AlphaCutoff);
        float alpha_mode = 0.f;
        uniform("alpha_mode", alpha_mode);
        m.AlphaMode = MaterialAlphaMode(uint32_t(alpha_mode));
    }
    // Apply alpha cutoff when present and blend partial opacity otherwise.
    if (m.Model != SurfaceModel::Gltf) {
        m.AlphaMode = SurfaceAlphaMode(m, !b.Constant(alpha_input));
    } else if (b.OpacityBlends) {
        const auto opacity = b.Constant(alpha_input);
        const auto &d = b.Lib.Declarations[b.Net.Nodes[b.Net.Surface].Declaration];
        const bool animated = b.Net.SampledPorts.contains({b.Net.Surface, uint32_t(mx::PortOf(d, "opacity"))});
        m.AlphaMode = b.Cutoff ? MaterialAlphaMode::Mask : !animated && opacity && (*opacity)[0] == 1.f ? MaterialAlphaMode::Opaque :
                                                                                                          MaterialAlphaMode::Blend;
        if (b.Cutoff) m.AlphaCutoff = *b.Cutoff;
    }
    // Opaque materials ignore mesh opacity either way, so keep its default.
    auto replaced = b.HeldDisplay;
    for (const auto &node : b.Net.Nodes) {
        const auto primvar = ReadPrimvar(b, node);
        replaced |= primvar == ColorName ? usd::DisplayColorBit : primvar == OpacityName ? usd::DisplayOpacityBit :
                                                                                           0;
    }
    m.MeshColor = (factors | ~replaced) & usd::DisplayColorBit ? 1u : 0u;
    m.MeshOpacity = m.AlphaMode == MaterialAlphaMode::Opaque || ((factors | ~replaced) & usd::DisplayOpacityBit) ? 1u : 0u;
    if (!b.Net.HasSurface) m.Model = SurfaceModel::None;
    return m;
}

// These settings live on the material and have no graph socket, even when
// their animated USD input also drives a graph.
std::optional<ChannelTarget> SettingTarget(std::string_view name) {
    using M = PBRMaterial;
    if (name == "useSpecularWorkflow") return animation::Target<&M::SpecularWorkflow>();
    if (name == "opacityMode") return animation::Target<&M::Presence>();
    if (name == "opacityThreshold" || name == "alpha_cutoff") return animation::Target<&M::AlphaCutoff>();
    if (name == "alpha_mode") return animation::Target<&M::AlphaMode>();
    if (name == "geometry_thin_walled") return animation::Target<&M::Volume, &Volume::ThicknessFactor>();
    return {};
}

// A shared source must stay upstream of its consumers. Inputs of adapted nodes
// likewise need a value that survives the translation to ordinary graph operators.
void BindSources(Builder &b) {
    auto &net = b.Net;
    std::erase_if(net.SampledPorts, [&](const auto &entry) {
        const auto &[key, path] = entry;
        auto &input = net.Sampled.at(path);
        const auto [index, port] = key;
        const auto &d = b.Lib.Declarations[net.Nodes[index].Declaration];
        const auto name = ShaderInput(d, port).Name;
        if (!mx::Words(input.Type)) return false;
        const bool adapted = d.Node == "standard_surface" || SpecTransform(d) || d.Node == "normalmap" ||
            (index == net.Surface && (name == "tangent" || name == "geometry_tangent" || name == "geometry_coat_tangent")) ||
            (d.Node == "surface_unlit" && (name == "emission" || name == "emission_color")) ||
            (d.Node == "gltf_pbr" && name == "occlusion") ||
            (d.Node == "UsdPreviewSurface" && name == "normal") ||
            (net.Displacement && index != *net.Displacement && d.Node == "displacement") ||
            d.Name == "ND_mix_displacementshader";
        if (!adapted && (input.Uses == 1 || (index == net.Surface && SettingTarget(name)))) return false;
        auto &owner = net.Nodes[index];
        const bool extension = port >= d.Inputs.size();
        auto &inputs = extension ? owner.Extensions : owner.Inputs;
        const auto at = std::ranges::find(inputs, extension ? port - d.Inputs.size() : port, &mx::GraphInput::Input);
        const bool first = input.Constant == NoNode;
        if (first) input.Constant = net.Nodes.size();
        auto source = std::exchange(at->Source, mx::NodeOutput{input.Constant, 0});
        if (first) {
            const auto declaration = *mx::FindDeclaration(b.Lib, "constant", std::array{mx::TypedInput{"value", input.Type}}, input.Type);
            net.Nodes.push_back({.Name = path, .Declaration = declaration, .Inputs = {{0, std::move(source)}}});
            net.Inlined.push_back(false);
        }
        return true;
    });
    for (const auto &[path, input] : net.Sampled)
        if (input.Constant != NoNode) net.SampledPorts.emplace(std::pair{input.Constant, 0u}, path);
}

auto KeyInputs(Builder &b) {
    std::vector<std::pair<state::Entity, AnimationChannel>> channels;
    auto &net = b.Net;
    for (const auto &[key, path] : net.SampledPorts) {
        const auto [index, port] = key;
        const auto &d = b.Lib.Declarations[net.Nodes[index].Declaration];
        const auto name = ShaderInput(d, port).Name;
        auto &input = net.Sampled.at(path);

        const auto before = channels.size();
        const auto bind = [&](state::Entity owner, ChannelTarget target, unsigned start = 0, float scale = 1.f, bool invert = false) {
            if (target.Discrete() && input.Uses > 1) {
                const SocketLink socket{owner, uint16_t(target.Offset)};
                if (input.Choice.FromNode != state::Null) {
                    if (input.Choice != socket) b.R.patch<Op>(owner, [&](Op &op) {
                        op.Shared.emplace(name, input.Choice);
                        if (input.Type == mx::Type::String) op.Texts.try_emplace(std::string{name});
                    });
                    return;
                }
                input.Choice = socket;
            }
            AnimationChannel channel{.Target = target, .Default = usd::DefaultOf(input.Attribute)};
            if (target.Discrete() || input.Type == mx::Type::Boolean || input.Type == mx::Type::Integer) channel.Interp = AnimationInterpolation::Step;
            if (target.Count == 1 && !target.Held() && start < input.Fallback.size()) channel.CurveFallback = std::bit_cast<float>(input.Fallback[start]) * scale;
            if (input.Spline) {
                channel.SetCurve(usd::ReadCurve(input.Attribute, net.Time.Start, net.Time.TimeCodesPerSecond, scale));
                if (channel.Curve()) channels.emplace_back(owner, std::move(channel));
                return;
            }
            channel.Times.reserve(input.Times.size());
            if (target.Discrete()) {
                channel.Token = usd::TypeName(input.Attribute) == "token";
                channel.Keys.emplace<std::vector<InputChoice>>().reserve(1 + input.Times.size());
                channel.Choices().emplace_back();
            } else if (target.WideScalar()) channel.Keys.emplace<std::vector<double>>().reserve(input.Times.size());
            else channel.Values().reserve(input.Times.size() * target.Count);
            for (const double t : input.Times) {
                channel.Times.push_back(net.Time.Seconds(t));
                const auto value = usd::GetValue(input.Attribute, t);
                if (target.Discrete()) {
                    const bool missing = !value || value->Texts.empty();
                    if (missing) channel.Blocks.push_back(channel.Times.size() - 1);
                    if (input.Type == mx::Type::Filename) {
                        auto file = missing ? std::string{} : FileOf(input.Attribute, *value, t);
                        channel.Choices().emplace_back(b.FileKey(file, input.ColorSpace));
                    } else {
                        std::string text = missing ? (name == "sourceColorSpace" ? "auto" : std::get<std::string>(d.Inputs[port].Default)) : value->Texts.front();
                        if (d.Node == "UsdUVTexture" && (name == "wrapS" || name == "wrapT")) text = ops::AddressMode(text);
                        channel.Choices().emplace_back(std::move(text));
                    }
                    continue;
                }
                const auto words = value ? InputWords(*value, input.Type, input.OpacityMode, input.ColorSpace, b.Net) : std::nullopt;
                if (words && words->size() < start + target.Count) return;
                if (!words) channel.Blocks.push_back(channel.Times.size() - 1);
                for (uint32_t c = start; c < start + target.Count; ++c) {
                    const auto w = words ? (*words)[c] : (c < input.Fallback.size() ? input.Fallback[c] : 0u);
                    if (target.Kind == ValueKind::Integer) channel.Wide()->push_back(int32_t(w));
                    else if (invert) channel.Values().push_back(float(!w));
                    else if (target.Held()) channel.Values().push_back(float(w));
                    else channel.Values().push_back(std::bit_cast<float>(w) * scale);
                }
            }
            channels.emplace_back(owner, std::move(channel));
        };
        if (const auto it = b.Ops.find({Network, index}); it != b.Ops.end() && it->second.Op != state::Null) {
            const auto *def = DefinitionOf(d.Node);
            if (const auto socket = ChoiceSocket(*def, name)) bind(it->second.Op, InputTarget(*socket, input.Type));
            if (!mx::Words(input.Type)) continue;
        }
        for (const auto &target : input.UvChannels) bind(b.Material, target);
        if (net.Displacement == index && name == "displacement") {
            const bool vector = input.Type == mx::Type::Vector3;
            if (vector) bind(b.Material, animation::Target<&PBRMaterial::DisplacementUV>());
            bind(b.Material, animation::Target<&PBRMaterial::Displacement>(), vector ? 2 : 0, b.Context.MetersPerUnit);
        } else if (net.Displacement == index && name == "scale") {
            const bool computed = b.Surface.contains("displacement") && b.Surface.at("displacement").Source && b.Surface.at("displacement").Type == mx::Type::Float;
            bind(b.Material, animation::Target<&PBRMaterial::DisplacementScale>(), 0, computed ? b.Context.MetersPerUnit : 1.f);
        } else if (index == net.Surface) {
            if (const auto setting = SettingTarget(name)) bind(b.Material, *setting, 0, 1.f, name == "geometry_thin_walled");
            else {
                const auto port_name = name == "opacity" && (b.Unlit || d.Name == "ND_surface") ? "alpha" : name;
                for (uint32_t s = 0; s < uint32_t(PbrInput::Count); ++s) {
                    if (SurfaceInputName(PbrInput(s), b.RecordValue.Model) != port_name) continue;
                    const auto target = animation::SurfaceTarget(PbrInput(s));
                    if (target.Count == mx::Words(input.Type)) bind(b.Material, target);
                }
            }
        }
        if (channels.size() == before) b.Problems.push_back(std::format("could not animate '{}'", path));
    }
    return channels;
}

std::expected<ImportedMaterial, std::string> Build(state::Registry &r, MaterialImport &context, usd::Prim material, uint8_t held_display, ShadeNetwork network) {
    auto surface_metadata = network.ShaderMetadata.extract(network.Surface);
    Builder b{.R = r, .Context = context, .Net = std::move(network), .HeldDisplay = held_display};
    if (!b.Net.Sampled.empty()) BindSources(b);
    const auto m = Record(b);
    if (!m) return std::unexpected{m.error()};
    b.Material = AddMaterial(r, *m, b.Net.Name);
    usd::KeptPrims metadata;
    if (auto kept = usd::Keep(material, {}); usd::HoldsData(kept)) metadata.Prims.emplace("", std::move(kept));
    if (!surface_metadata.empty()) metadata.Prims.emplace(usd::SurfaceShaderKey, std::move(surface_metadata.mapped()));
    const auto stage_output = usd::AttributeOf(material, "outputs:mtlx:surface").or_else([&] { return usd::AttributeOf(material, "outputs:surface"); });
    for (const auto child : usd::Descendants(material)) {
        if (!usd::IsSchema(child, "NodeGraph")) continue;
        const auto child_path = usd::Path(child);
        const auto prefix = child_path + "/";
        const bool holds_nodes = std::ranges::any_of(b.Net.Nodes, [&](const auto &node) { return node.Name.starts_with(prefix); });
        if (!holds_nodes && (!stage_output || std::ranges::none_of(usd::Connections(*stage_output), [&](const std::string &connection) { return connection.starts_with(child_path + "."); }))) continue;
        auto kept = KeepShadingPrim(child);
        if (!usd::HoldsData(kept)) continue;
        if (!metadata.Prims.try_emplace(std::string{usd::MaterialNodeGraphKey}, std::move(kept)).second) {
            action::Warn(r, std::format("Material '{}' combines its node graphs and leaves out the metadata of '{}'", b.Net.Name, child_path));
        }
    }
    if (!metadata.Prims.empty()) r.emplace<usd::KeptPrims>(b.Material, std::move(metadata));
    const auto &surface = b.Net.Nodes[b.Net.Surface];
    if (b.Lib.Declarations[surface.Declaration].Name == "ND_surface") {
        b.EnsureSurface();
        for (const auto socket : {detail::BsdfSocket, detail::EdfSocket}) {
            const auto *source = SetSource(b.Lib, surface, detail::SurfaceSockets[socket].Name);
            if (const auto *link = source ? std::get_if<mx::NodeOutput>(source) : nullptr)
                SetInput(r, b.SurfaceNode, socket, b.OpOutput(Network, link->Node, link->Output).From);
        }
    }
    if (const auto &volume = b.Net.Volume) {
        b.EnsureSurface();
        SetInput(r, b.SurfaceNode, detail::VolumeSocket, b.OpOutput(Network, *volume, 0u).From);
    }
    for (const auto &[input, name] : b.Computed) b.LinkSurface(input, name);
    if (b.SurfaceNode != state::Null) {
        LayoutGraphValues(r, b.Material);
        for (const auto &[op, words] : b.Literals) WriteLiterals(r, op, words);
    }
    if (!b.Unmapped.empty()) r.emplace<MaterialSource>(b.Material, b.Lib.Declarations[surface.Declaration].Name, b.Unmapped);
    if (!b.Net.Displacement && !b.Net.DisplacementError.empty())
        action::Warn(r, std::format("Material '{}' imports without displacement. {}", b.Net.Name, b.Net.DisplacementError));
    if (!b.Net.Volume && !b.Net.VolumeError.empty())
        action::Warn(r, std::format("Material '{}' imports without its volume. {}", b.Net.Name, b.Net.VolumeError));
    for (const auto &kept : b.Unmapped)
        action::Warn(r, std::format("Material '{}' has input '{}', which it does not compute", b.Net.Name, kept.Name));
    for (const auto &file : b.A.MissingFiles) action::Warn(r, std::format("Material '{}' reads the missing texture '{}', which reads as its default", b.Net.Name, file));
    auto channels = KeyInputs(b);
    for (const auto &space : b.Net.UnconvertedSpaces) action::Warn(r, std::format("Material '{}' reads color space '{}', which it reads as the working space", b.Net.Name, space));
    for (const auto &problem : b.Problems) action::Warn(r, std::format("Material '{}' {}", b.Net.Name, problem));
    return ImportedMaterial{b.Material, std::move(channels)};
}
} // namespace

std::expected<ImportedMaterial, std::string> ImportMaterial(state::Registry &r, usd::Prim material, MaterialImport &context, uint8_t held_display, bool reuse) {
    if (const auto read = context.Networks.find(usd::Path(material)); read != context.Networks.end()) {
        if (reuse) return Build(r, context, material, held_display, *read->second);
        return Build(r, context, material, held_display, std::move(*context.Networks.extract(read).mapped()));
    }
    auto network = ReadNetwork(material, context.DocumentColorSpace, usd::TimeOf(*material.Owner));
    if (!network) return std::unexpected{std::move(network.error())};
    return Build(r, context, material, held_display, std::move(*network));
}

std::expected<std::vector<ImportedMaterial>, std::string> ImportMaterialX(state::Registry &r, const std::filesystem::path &path) {
    const auto stage = usd::Open(project::ResolveAsset(r, path));
    if (!stage) return std::unexpected{std::string{"the document does not open"}};
    const auto materials = usd::Descendants(usd::Root(*stage)) | std::views::filter([](usd::Prim prim) { return usd::IsSchema(prim, "Material"); }) | std::ranges::to<std::vector>();
    if (materials.empty()) return std::unexpected{std::string{"the document holds no material"}};
    MaterialImport context;
    if (const auto data = usd::Metadata(usd::Root(*stage), "customLayerData")) {
        if (const auto color = data->Entries.find("colorSpace"); color != data->Entries.end() && !color->second.Texts.empty()) context.DocumentColorSpace = mx::SpaceName(color->second.Texts.front());
    }
    ReadNetworks(context, materials);
    std::vector<ImportedMaterial> imported;
    for (const auto prim : materials) {
        if (auto material = ImportMaterial(r, prim, context)) imported.push_back(std::move(*material));
        else action::Fail(r, std::move(material.error()));
    }
    return imported;
}
} // namespace graph
