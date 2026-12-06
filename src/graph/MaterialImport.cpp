#include "graph/MaterialImport.h"
#include "File.h"
#include "Parallel.h"
#include "SortUnique.h"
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
#include "state/Registry.h"
#include "usd/Animation.h"
#include "usd/Kept.h"
#include "usd/Package.h"

#include <charconv>
#include <cmath>
#include <cstring>
#include <deque>
#include <format>
#include <functional>
#include <set>

namespace graph {
// A numeric input's attribute that holds time samples.
struct SampledInput {
    usd::Attribute Attribute;
    std::vector<double> Times; // Time codes
};
// A material's shading network: its shader nodes, and the translations the builder adds, whose graph definitions it inlines.
struct ShadeNetwork {
    std::string Name;
    std::vector<mx::GraphNode> Nodes; // Each named by its prim's path
    std::vector<bool> Inlined; // By node
    uint32_t Surface; // The surface shader's node
    std::string Displacement; // The path of the shader output the material's displacement reads, below the material without its leading path, if any
    std::map<std::string, SampledInput> Sampled; // By attribute path
    std::map<std::pair<uint32_t, uint32_t>, std::string> SampledPorts;
    std::map<uint32_t, usd::KeptPrim> ShaderMetadata;
    std::set<std::string> UnconvertedSpaces; // The color spaces of values and images that read as the working space, which no conversion node converts
    std::map<std::string, usd::HeldImage, std::less<>> Images; // What the reading shaders hold for the image of each file
};

namespace {
using Words = std::vector<uint32_t>;
constexpr uint32_t Network{0}; // The scope of the network's own nodes

// The time each time-sampled numeric input reads its value at, by attribute path.
using InputTimes = std::function<usd::Time(const std::string &)>;

std::optional<uint32_t> DeclarationNamed(const mx::Library &lib, std::string_view name) {
    const auto found = lib.DeclarationsByName.find(name);
    return found == lib.DeclarationsByName.end() ? std::nullopt : std::optional{found->second};
}
// The declaration of a shader's `info:id`: a MaterialX declaration, or the declaration MaterialX gives a UsdShade shader of its own.
std::optional<uint32_t> DeclarationOf(const mx::Library &lib, std::string_view id) {
    if (const auto declaration = DeclarationNamed(lib, id)) return declaration;
    // UsdShade's own shaders take their node's default version.
    if (id == "UsdPreviewSurface" || id == "UsdUVTexture" || id == "UsdTransform2d") return mx::NodeDeclarations(lib, id).front();
    if (!id.starts_with("UsdPrimvarReader_")) return {};
    // The primvar readers name the value type by its USD name.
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

// The components of a numeric value, as the port type's words.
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

// The color space of a file input as MaterialX names it: the stage's for the attribute that holds it, else for a UsdUVTexture's file its source color space.
// A source color space other than "sRGB" or "raw" reads as "auto", which leaves it to the image.
std::string ColorSpaceOf(usd::Prim shader, bool usd_texture, const usd::Property &file, usd::Attribute attribute) {
    if (const auto space = usd::ColorSpaceOf(file.Owner, attribute); !space.empty()) return mx::SpaceName(space);
    if (!usd_texture) return "";
    const auto source = usd::AttributeOf(shader, "inputs:sourceColorSpace");
    const auto token = source ? usd::Get<usd::Token>(*source) : std::nullopt;
    if (token && token->Text == "sRGB") return std::string{mx::SrgbTexture};
    return token && token->Text == "raw" ? "raw" : "auto";
}

// Whether a resolved path names a file or package member.
// A path left relative resolved against no layer, so it names neither.
bool Exists(const std::string &path) {
    return (std::filesystem::path{path}.is_absolute() && std::filesystem::exists(path)) || usd::MapPackageMember(path);
}

// The token of a file path that each UDIM tile's number replaces.
constexpr std::string_view UdimToken{"<UDIM>"};
// Each tile of a UDIM file that exists, by its number: 1001 plus the integer part of u plus ten times the integer part of v, for tiles 1001 to 1100.
std::vector<std::pair<uint32_t, std::string>> UdimTiles(std::string_view file) {
    std::vector<std::pair<uint32_t, std::string>> tiles;
    const auto at = file.find(UdimToken);
    const auto tile_path = [&](uint32_t tile) { return std::format("{}{}{}", file.substr(0, at), tile, file.substr(at + UdimToken.size())); };
    // A file on disk, outside a package, with the token in its name lists its tiles from one read of its directory.
    const std::filesystem::path path{file};
    if (const auto name = path.filename().string(); !file.ends_with(']') && path.is_absolute() && name.contains(UdimToken)) {
        const auto name_at = name.find(UdimToken);
        const auto prefix = std::string_view{name}.substr(0, name_at), suffix = std::string_view{name}.substr(name_at + UdimToken.size());
        std::error_code error;
        for (const auto &entry : std::filesystem::directory_iterator{path.parent_path(), error}) {
            const auto entry_name = entry.path().filename().string();
            if (entry_name.size() != prefix.size() + 4u + suffix.size() || !entry_name.starts_with(prefix) || !entry_name.ends_with(suffix)) continue;
            uint32_t tile{0};
            const auto digits = std::string_view{entry_name}.substr(prefix.size(), 4u);
            if (std::from_chars(digits.data(), digits.data() + digits.size(), tile).ptr != digits.data() + digits.size() || tile < 1001 || tile > 1100) continue;
            tiles.emplace_back(tile, tile_path(tile));
        }
        std::ranges::sort(tiles);
        return tiles;
    }
    for (uint32_t tile = 1001; tile <= 1100; ++tile) {
        if (auto tile_file = tile_path(tile); Exists(tile_file)) tiles.emplace_back(tile, std::move(tile_file));
    }
    return tiles;
}

// The file an asset input reads: its resolved path, or for a relative UDIM path, which names no file, the path anchored to the layer that authors it.
std::string FileOf(usd::Attribute attribute, const usd::Value &value) {
    if (!value.Resolved.empty() && !value.Resolved.front().empty()) return value.Resolved.front();
    if (const auto &text = value.Texts.front(); text.contains(UdimToken) && !std::filesystem::path{text}.is_absolute()) {
        if (auto anchored = usd::AnchoredAssetPath(attribute)) return std::move(*anchored);
    }
    return value.Texts.front();
}

// Whether a file path names a file or package member, or a UDIM file with a tile.
bool Resolves(const std::string &file) {
    if (file.contains(UdimToken)) return !UdimTiles(file).empty();
    return !file.empty() && Exists(file);
}

// A shader or node graph has no object name field to hold its authored display name.
usd::KeptPrim KeepShadingPrim(usd::Prim prim) {
    auto kept = usd::Keep(prim, {});
    if (auto name = usd::Metadata(prim, "displayName")) kept.Metadata.emplace("displayName", std::move(*name));
    return kept;
}

// Reads the network a material's surface reads.
struct NetworkReader {
    const mx::Library &Lib;
    const InputTimes &When;
    std::string_view DocumentColorSpace;
    ShadeNetwork Net;
    std::map<std::string, uint32_t, std::less<>> Nodes; // By prim path, since each lookup of a prim gives it a new index
    std::string Error;

    std::optional<uint32_t> Node(usd::Prim shader) {
        auto path = usd::Path(shader);
        if (const auto found = Nodes.find(path); found != Nodes.end()) return found->second;
        const auto id_attribute = usd::AttributeOf(shader, "info:id");
        const auto id = id_attribute ? usd::Get<usd::Token>(*id_attribute) : std::nullopt;
        const auto declaration = id ? DeclarationOf(Lib, id->Text) : std::nullopt;
        if (!declaration) {
            Error = id ? std::format("Shader '{}' has no MaterialX declaration for its id '{}'", usd::Path(shader), id->Text) : std::format("Shader '{}' has no info:id", usd::Path(shader));
            return {};
        }
        const auto index = uint32_t(Net.Nodes.size());
        Nodes.emplace(path, index);
        Net.Nodes.push_back({.Name = std::move(path), .Declaration = *declaration});
        Net.Inlined.push_back(false);
        if (auto kept = KeepShadingPrim(shader); usd::HoldsData(kept)) Net.ShaderMetadata.emplace(index, std::move(kept));
        const auto &d = Lib.Declarations[*declaration];
        // UsdShade's own texture reads its wraps' tokens, and leaves them to the file where it uses the metadata, which no file holds, so they read black.
        const bool usd_texture = id->Text == "UsdUVTexture";
        std::vector<mx::GraphInput> inputs, extension_inputs;
        // A node reads each of its extension inputs from MeshEditor's attribute of the input's name.
        const auto extensions = mx::ExtensionInputs(d.Node);
        for (uint32_t p = 0; p < d.Inputs.size() + extensions.size(); ++p) {
            const bool extension = p >= d.Inputs.size();
            const auto port = extension ? extensions[p - d.Inputs.size()] : mx::TypedInput{d.Inputs[p].Name, d.Inputs[p].Type};
            const auto name = extension ? std::format("{}{}", usd::MeshEditorNamespace, port.Name) : std::format("inputs:{}", port.Name);
            const auto source = usd::SourceOf(shader, name);
            std::optional<mx::Source> read;
            std::string color_space;
            if (const auto *output = std::get_if<usd::ShaderOutput>(&source)) {
                const auto from = Node(output->Owner);
                if (!from) return {};
                const auto &outputs = Lib.Declarations[Net.Nodes[*from].Declaration].Outputs;
                // UsdShade's shaders name their one output `surface` or `result`, which MaterialX names `out`.
                const auto named = std::ranges::find(outputs, std::string_view{output->Name}.substr(8), &mx::Port::Name);
                if (named == outputs.end() && outputs.size() != 1u) {
                    Error = std::format("Shader '{}' has no output '{}'", usd::Path(output->Owner), output->Name);
                    return {};
                }
                read = mx::NodeOutput{*from, named == outputs.end() ? 0u : uint32_t(named - outputs.begin())};
            } else if (const auto *property = std::get_if<usd::Property>(&source)) {
                const auto attribute = usd::AttributeOf(property->Owner, property->Name);
                // A numeric input reads at its time, and file and string inputs at the default time.
                usd::Time time{};
                if (port.Type != mx::Type::Filename && port.Type != mx::Type::String) {
                    if (auto times = usd::TimeSamples(*attribute); !times.empty()) {
                        auto attribute_path = std::format("{}.{}", usd::Path(property->Owner), property->Name);
                        time = When(attribute_path);
                        Net.SampledPorts.emplace(std::pair{index, p}, attribute_path);
                        Net.Sampled.emplace(std::move(attribute_path), SampledInput{*attribute, std::move(times)});
                    }
                }
                // An input that holds only time samples has no value at the default time, and reads its port's default.
                const auto value = usd::GetValue(*attribute, time);
                if (!value) {
                } else if (port.Type == mx::Type::Filename) {
                    if (!value->Texts.empty()) {
                        auto file = FileOf(*attribute, *value);
                        Net.Images.try_emplace(file, usd::HeldImageOf(shader));
                        read = mx::Value{std::move(file)};
                    }
                    color_space = ColorSpaceOf(shader, usd_texture, *property, *attribute);
                    if (color_space.empty() && std::ranges::any_of(d.Outputs, [](const mx::Port &output) { return output.Type == mx::Type::Color3 || output.Type == mx::Type::Color4; })) color_space = DocumentColorSpace;
                } else if (port.Type == mx::Type::String) {
                    if (!value->Texts.empty()) read = mx::Value{value->Texts.front()};
                } else if (port.Name == "opacityMode" && id->Text == "UsdPreviewSurface" && !value->Texts.empty()) {
                    // UsdPreviewSurface's opacity mode is a token, which MaterialX's declaration numbers in its enumeration's order.
                    read = mx::Value{Words{value->Texts.front() == "presence" ? 1u : 0u}};
                } else if (auto words = WordsOf(*value, port.Type)) {
                    // A color reads in the working space, converted from the color space the stage gives its attribute.
                    if (port.Type == mx::Type::Color3 || port.Type == mx::Type::Color4) {
                        const auto source = usd::ColorSpaceOf(property->Owner, *attribute);
                        const auto space = source.empty() ? std::string{DocumentColorSpace} : mx::SpaceName(source);
                        const auto component = [&](uint32_t c) { return std::bit_cast<float>((*words)[c]); };
                        if (const auto converted = mx::ToLinearRec709(space, {component(0), component(1), component(2)})) {
                            for (uint32_t c = 0; c < 3u; ++c) (*words)[c] = std::bit_cast<uint32_t>((*converted)[c]);
                        } else {
                            Net.UnconvertedSpaces.insert(space);
                        }
                    }
                    read = mx::Value{std::move(*words)};
                }
            }
            if (usd_texture && (port.Name == "wrapS" || port.Name == "wrapT")) {
                const auto *text = read ? std::get_if<std::string>(&std::get<mx::Value>(*read)) : nullptr;
                const std::string wrap = text ? *text : "useMetadata";
                read = mx::Value{wrap == "repeat" ? "periodic" : wrap == "black" || wrap == "useMetadata" ? "constant" :
                                                                                                            wrap};
            }
            // UsdShade's own texture reads its unconnected coordinates as zero, where MaterialX's reads the first coordinate set.
            if (usd_texture && port.Name == "st" && !read) read = mx::Value{Words{0u, 0u}};
            if (read && extension) extension_inputs.push_back({uint32_t(p - d.Inputs.size()), std::move(*read), std::move(color_space)});
            else if (read) inputs.push_back({p, std::move(*read), std::move(color_space)});
        }
        // A UsdUVTexture reads its fallback only where its file does not resolve, and its black border is transparent black whatever the fallback holds.
        // MaterialX's image reads its default for both, so a texture whose file resolves reads a default of zero.
        if (usd_texture) {
            const auto file = std::ranges::find(inputs, mx::PortOf(d, "file"), &mx::GraphInput::Input);
            const auto *value = file == inputs.end() ? nullptr : std::get_if<mx::Value>(&file->Source);
            const auto *path = value ? std::get_if<std::string>(value) : nullptr;
            if (path && Resolves(*path)) {
                std::erase_if(inputs, [&](const mx::GraphInput &input) { return input.Input == mx::PortOf(d, "fallback"); });
                inputs.push_back({mx::PortOf(d, "fallback"), mx::Value{Words(4u, 0u)}, ""});
            }
        }
        // A primvar reader is MaterialX's geompropvalue of its type, which reads its name as the property and its fallback as the default.
        if (d.Node == "UsdPrimvarReader") {
            if (const auto read = mx::FindDeclaration(Lib, "geompropvalue", std::array{mx::TypedInput{"geomprop", mx::Type::String}}, d.Outputs[0].Type)) {
                const auto &g = Lib.Declarations[*read];
                for (auto &input : inputs) input.Input = mx::PortOf(g, d.Inputs[input.Input].Name == "varname" ? "geomprop" : "default");
                Net.Nodes[index].Declaration = *read;
            }
        }
        Net.Nodes[index].Inputs = std::move(inputs);
        Net.Nodes[index].Extensions = std::move(extension_inputs);
        return index;
    }
};

std::expected<ShadeNetwork, std::string> ReadNetwork(usd::Prim material, const InputTimes &when, std::string_view document_color_space) {
    const auto surface = usd::SurfaceOf(material);
    if (!surface) return std::unexpected{std::format("Material '{}' has no surface shader", usd::Path(material))};
    const auto path = usd::Path(material);
    NetworkReader reader{mx::Libraries(), when, document_color_space, {.Name = usd::DisplayName(material)}};
    const auto node = reader.Node(surface->Owner);
    if (!node) return std::unexpected{std::move(reader.Error)};
    reader.Net.Surface = *node;
    for (const std::string_view name : {"outputs:mtlx:displacement", "outputs:displacement"}) {
        const auto source = usd::SourceOf(material, name);
        if (const auto *output = std::get_if<usd::ShaderOutput>(&source); output && reader.Net.Displacement.empty()) {
            const auto shader = usd::Path(output->Owner);
            reader.Net.Displacement = std::format("{}.{}", shader.starts_with(path + "/") ? shader.substr(path.size() + 1u) : shader, output->Name);
        }
    }
    return std::move(reader.Net);
}

const mx::Source *SetSource(const mx::GraphNode &node, size_t port) {
    const auto set = std::ranges::find(node.Inputs, port, &mx::GraphInput::Input);
    return set == node.Inputs.end() ? nullptr : &set->Source;
}

const mx::Source *SetSource(const mx::Library &lib, const mx::GraphNode &node, std::string_view name) {
    return SetSource(node, mx::PortOf(lib.Declarations[node.Declaration], name));
}

mx::Source SourceOrDefault(const mx::Declaration &d, const mx::GraphNode &node, size_t port) {
    const auto *set = SetSource(node, port);
    return set ? *set : mx::Source{d.Inputs[port].Default};
}

// UsdTransform2d follows the USD specification, which scales its input, rotates it counterclockwise by the rotation in degrees and translates it.
// MaterialX's implementation through place2d divides by the scale and inverts the rotation and translation.
bool SpecTransform(const mx::Declaration &d) { return d.Node == "UsdTransform2d"; }

// What the builder knows of a value.
// A number of any numeric type holds its components as floats.
struct Number {
    std::vector<float> V;
};
struct Text {
    std::string V, ColorSpace;
};
// Texture coordinates as an affine map of a coordinate set's, with V up: (M0 u + M1 v + M2, M3 u + M4 v + M5).
struct Coordinates {
    std::string Set; // The primvar that holds the set
    std::array<float, 6> M;
    bool operator==(const Coordinates &) const = default;
};
// A float that is an affine function of a coordinate set's coordinates: R0 u + R1 v + R2.
struct CoordinateForm {
    std::string Set;
    std::array<float, 3> R;
};
struct AuthoredUvTransform {
    ops::UvTransform Value;
    uint32_t Scope;
    mx::NodeOutput Degrees;
    std::array<std::string, 3> SampledPaths;
    bool operator==(const AuthoredUvTransform &) const = default;
};
// A sample of an image, as the image node reads it.
struct ImageSample {
    std::string File, ColorSpace;
    Coordinates At;
    std::string AddressU, AddressV, Filter;
    std::vector<float> Default;
    std::array<std::string, 3> Filters{}; // The image's magnification, minification and mip filter extension inputs, each empty where it sets none
    std::optional<AuthoredUvTransform> Transform;
    bool operator==(const ImageSample &) const = default;
};
// Components of a sample, each a channel of the image times a scale plus a bias.
struct Texels {
    uint32_t Sample; // Into Analysis::Samples
    uint32_t Count;
    std::array<uint32_t, 4> Channel{0, 1, 2, 3};
    std::array<float, 4> Scale{1, 1, 1, 1}, Bias{0, 0, 0, 0};
};
// The angle of the direction a sample's red and green channels map to in [-1, 1], plus an offset.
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
// Whether the components are a sample's red, green and blue channels in order.
bool Rgb(const Texels &t) { return t.Count == 3u && t.Channel[0] == 0u && t.Channel[1] == 1u && t.Channel[2] == 2u; }
using Expr = std::variant<Unknown, Number, Text, Coordinates, CoordinateForm, Texels, DirectionAngle, RotatedNormal>;
template<typename T> std::optional<T> Get(const Expr &expr) {
    const auto *value = std::get_if<T>(&expr);
    return value ? std::optional{*value} : std::nullopt;
}

// Evaluates what it can of a network's values, inlining graph definitions, without changing the network.
struct Analysis {
    const mx::Library &Lib;
    const ShadeNetwork &Net;
    // A graph definition the network inlines, of the node `Owner` of scope `Outer`.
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
    // The value of a node's input, by port index.
    Expr Input(uint32_t scope, const mx::GraphNode &node, uint32_t port) {
        const auto &d = Lib.Declarations[node.Declaration];
        const auto set = std::ranges::find(node.Inputs, port, &mx::GraphInput::Input);
        // An unset port takes its geometric property's value, or else its default.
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
        if (scope == Network && Net.ShaderMetadata.contains(node)) return Unknown{};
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

    // Recognizes a texture transform authored as scale, rotate and offset between V flips.
    // Its editable literals also give the signed scale and unwrapped angle if the affine rows lose them.
    std::optional<AuthoredUvTransform> AuthoredTransform(uint32_t scope, const mx::GraphNode &image) {
        const auto node_at = [&](const mx::GraphNode *node, std::string_view port, std::string_view op) {
            return node ? LinkedNode(scope, SetSource(Lib, *node, port), op) : nullptr;
        };
        const auto number = [&](const mx::GraphNode *node, std::string_view port) -> std::vector<float> {
            if (!node) return {};
            const auto value = Get<Number>(Input(scope, *node, mx::PortOf(Lib.Declarations[node->Declaration], port)));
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
        const auto along = number(offset, "in2"), by = number(scale, "in2"), angle = number(radians, "in1");
        if (along.size() != 2u || by.size() != 2u || angle.size() != 1u) return {};
        const auto path = [&](const mx::GraphNode *node, std::string_view port) -> std::string {
            if (scope != Network) return {};
            const auto found = Net.SampledPorts.find({uint32_t(node - Net.Nodes.data()), uint32_t(mx::PortOf(Lib.Declarations[node->Declaration], port))});
            return found == Net.SampledPorts.end() ? std::string{} : found->second;
        };
        return AuthoredUvTransform{{{along[0], along[1]}, {by[0], by[1]}, angle[0]}, scope, std::get<mx::NodeOutput>(*SetSource(Lib, *rotate, "amount")), {path(offset, "in2"), path(scale, "in2"), path(radians, "in1")}};
    }

    Expr Node(uint32_t scope, const mx::GraphNode &node, uint32_t output) {
        const auto &d = Lib.Declarations[node.Declaration];
        const auto in = [&](std::string_view name) { const auto p = mx::PortOf(d, name); return p == d.Inputs.size() ? Expr{} : Input(scope, node, p); };
        const auto out_type = d.Outputs[output].Type;
        const std::string_view op{d.Node};
        if (op == "image") {
            // A sample's components of the image node, or its default where its file is missing.
            const auto file = in("file"), fallback = in("default"), texcoord = in("texcoord");
            const auto *text = std::get_if<Text>(&file);
            const auto *value = std::get_if<Number>(&fallback);
            if (!text || !value) return Unknown{};
            // A UDIM file's tiles read through nodes, and one without tiles reads its default.
            if (text->V.contains(UdimToken)) {
                if (!UdimTiles(text->V).empty()) return Unknown{};
                MissingFiles.insert(text->V);
                return *value;
            }
            // An image of no file reads its default, and one whose file is missing reads it too.
            if (text->V.empty()) return *value;
            if (!Resolves(text->V)) {
                MissingFiles.insert(text->V);
                return *value;
            }
            const auto *at = std::get_if<Coordinates>(&texcoord);
            if (!at) return Unknown{};
            const auto address = [&](std::string_view name) {
                const auto mode = Get<Text>(in(name));
                return mode ? mode->V : std::string{};
            };
            ImageSample sample{text->V, text->ColorSpace, *at, address("uaddressmode"), address("vaddressmode"), address("filtertype"), value->V};
            sample.Transform = AuthoredTransform(scope, node);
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
        // A selection by constants takes its chosen input.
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
            return Component(source, component);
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
            // MaterialX's rotate2d turns clockwise: (c x + s y, -s x + c y).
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

    // The components of a combine node's inputs in order: numbers, coordinate forms of one set, or a sample's components, where a number is a component of no scale and its value as bias.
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
            // A widened component is a constant of no scale: one for a color's alpha and zero otherwise.
            for (uint32_t i = texels->Count; i < count; ++i) {
                converted.Channel[i] = 0u;
                converted.Scale[i] = 0.f;
                converted.Bias[i] = i == 3u ? 1.f : 0.f;
            }
        }
        converted.Count = count;
        return converted;
    }
    Expr Component(const Expr &source, uint32_t component) {
        if (const auto *n = std::get_if<Number>(&source)) return component < n->V.size() ? Expr{Number{{n->V[component]}}} : Expr{Unknown{}};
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
        // The other operand's component for each of `count`.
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
        // A direction's angle shifts by a constant.
        if (const auto *angle = std::get_if<DirectionAngle>(x ? &b : &a); angle && (x || y) && op == "add") return DirectionAngle{angle->Sample, angle->Offset + (x ? x : y)->V[0]};
        if (x && y) {
            if (type == mx::Type::Matrix33 || type == mx::Type::Matrix44) return Unknown{};
            Number result;
            for (size_t i = 0; i < count; ++i) result.V.push_back(apply(at(*x, i), at(*y, i)));
            return result;
        }
        // A sample's components scale and shift by constants, a constant less a sample negates its scale, and a constant over a sample is no scale.
        if (const auto *t = std::get_if<Texels>(y ? &a : &b); t && (y || (x && op != "divide"))) {
            auto scaled = *t;
            for (size_t i = 0; i < t->Count; ++i) {
                const float k = at(y ? *y : *x, i);
                // The operation in operand order, with the constant on its side.
                const auto with = [&](float v) { return y ? apply(v, k) : apply(k, v); };
                if (op == "multiply" || op == "divide") scaled.Scale[i] = with(t->Scale[i]);
                else if (op == "subtract" && !y) scaled.Scale[i] = -t->Scale[i];
                scaled.Bias[i] = with(t->Bias[i]);
            }
            return scaled;
        }
        // Coordinates map through constants.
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

    // The value of a node of constant inputs, for the nodes the translation graphs and texture placements hold.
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

// A texture read of the material's record, from a sample that one holds exactly.
std::optional<TextureInfo> TextureOf(const ImageSample &sample, uint32_t texcoord, uint32_t slot, std::span<const uint32_t> channels, bool srgb) {
    const auto wrap = [&](std::string_view mode) -> std::optional<TextureWrap> {
        if (mode.empty() || mode == "periodic") return TextureWrap::Repeat;
        if (mode == "clamp") return TextureWrap::ClampToEdge;
        if (mode == "mirror") return TextureWrap::MirroredRepeat;
        // A record's black border is transparent, which a constant mode gives where its default is zero.
        if (mode == "constant" && std::ranges::all_of(channels, [&](uint32_t c) { return c >= sample.Default.size() || sample.Default[c] == 0.f; })) return TextureWrap::ClampToBlack;
        return {};
    };
    const auto s = wrap(sample.AddressU), t = wrap(sample.AddressV);
    if (!s || !t || (sample.Filter != "" && sample.Filter != "linear" && sample.Filter != "closest")) return {};
    // The image's filter extension inputs give its filters, which its filtertype gives otherwise.
    auto [mag, min, mip] = ops::FiltertypeFilters(sample.Filter);
    const auto named = [&](auto names, std::string_view name, auto &filter) {
        if (const auto found = std::ranges::find(names, name); found != names.end()) filter = std::remove_cvref_t<decltype(filter)>(found - names.begin());
    };
    named(ops::TextureFilterNames, sample.Filters[0], mag);
    named(ops::TextureFilterNames, sample.Filters[1], min);
    named(ops::MipFilterNames, sample.Filters[2], mip);
    TextureInfo info{.Slot = slot, .TexCoord = uint16_t(texcoord), .Sampling = PackSampling({*s, *t, mag, min, mip, srgb})};
    // The image reads (u, 1 - v) of the material's coordinates through the transform's scale, rotation and offset, with V flipped back.
    if (!sample.Transform && sample.At.M == std::array<float, 6>{1, 0, 0, 0, 1, 0}) return info;
    const auto transform = sample.Transform ? std::optional{sample.Transform->Value} : ops::UvTransformOf(sample.At.M);
    if (!transform) return {};
    info.UvOffset = transform->Offset;
    info.UvScale = transform->Scale;
    info.UvRotation = transform->Rotation;
    return info;
}

// The image header's sRGB decode where a read leaves it to the image: an 8-bit image of three or four channels decodes from sRGB.
bool AutoSrgb(std::span<const std::byte> bytes) {
    const auto *u8 = reinterpret_cast<const uint8_t *>(bytes.data());
    switch (SniffMimeType(bytes)) {
        case MimeType::PNG: return bytes.size() > 25 && u8[24] == 8u && (u8[25] == 2u || u8[25] == 3u || u8[25] == 6u);
        case MimeType::JPEG:
            // The frame header holds the component count.
            for (size_t i = 2; i + 9 < bytes.size();) {
                if (u8[i] != 0xFF) return false;
                const auto marker = u8[i + 1];
                if (marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC) return u8[i + 4] == 8u && (u8[i + 9] == 3u || u8[i + 9] == 4u);
                i += 2u + (size_t(u8[i + 2]) << 8u | u8[i + 3]);
            }
            return false;
        case MimeType::WEBP: return true;
        default: return false;
    }
}

// The header of a file or package member, read from its first bytes.
ImageHead HeadOf(const std::string &path) {
    const auto member = usd::MapPackageMember(path);
    const auto bytes = member ? std::vector<std::byte>{member->Bytes.begin(), member->Bytes.begin() + std::min<size_t>(member->Bytes.size(), 1u << 16u)} : File::ReadHead(path, 1u << 16u).value_or({});
    return {SniffMimeType(bytes), AutoSrgb(bytes)};
}

bool Linear(std::string_view space) { return space.empty() || space == "lin_rec709" || space == "raw" || space == "none"; }
// Whether the image holds floating-point values, which no texture format decodes from sRGB.
bool Floating(const ImageHead &head) { return head.Type == MimeType::EXR || head.Type == MimeType::HDR; }

} // namespace

const ImportedImage &ImportImage(state::Registry &r, MaterialImport &context, const std::string &file, const usd::HeldImage &held) {
    if (const auto found = context.Images.find(file); found != context.Images.end()) return found->second;
    const auto read = context.Heads.find(file);
    const auto head = read != context.Heads.end() ? read->second : HeadOf(file);
    auto source = [&]() -> std::variant<std::string, std::vector<std::byte>> {
        if (const auto member = usd::MapPackageMember(file)) return std::vector<std::byte>{member->Bytes.begin(), member->Bytes.end()};
        if (held.Embedded) {
            if (auto bytes = File::Read(file)) return std::move(*bytes);
        }
        return project::AssetReference(r, file).string();
    }();
    const auto image = AddImage(r, std::move(source), head.Type, held.Name.value_or(std::filesystem::path{std::string{usd::InnermostPath(file)}}.filename().string()));
    return context.Images.emplace(file, ImportedImage{image, head}).first->second;
}

void ReadNetworks(MaterialImport &context, std::span<const usd::Prim> materials) {
    const auto &lib = mx::Libraries();
    std::vector<std::string> files;
    for (const auto material : materials) {
        auto network = ReadNetwork(material, [](const std::string &) { return usd::Time{}; }, context.DocumentColorSpace);
        if (!network) continue;
        for (const auto &node : network->Nodes) {
            for (const auto &input : node.Inputs) {
                const auto *value = lib.Declarations[node.Declaration].Inputs[input.Input].Type == mx::Type::Filename ? std::get_if<mx::Value>(&input.Source) : nullptr;
                if (const auto *file = value ? std::get_if<std::string>(value) : nullptr) files.push_back(*file);
            }
        }
        context.Networks.emplace(usd::Path(material), std::make_shared<const ShadeNetwork>(std::move(*network)));
    }
    SortUnique(files);
    // A UDIM file reads the header of each of its tiles.
    std::vector<std::vector<std::pair<std::string, ImageHead>>> heads(files.size());
    ParallelFor(uint32_t(files.size()), [&](uint32_t i) {
        auto tiles = files[i].contains(UdimToken) ? UdimTiles(files[i]) | std::views::values | std::ranges::to<std::vector>() : std::vector{files[i]};
        for (auto &tile : tiles) {
            if (context.Images.contains(tile)) continue;
            heads[i].emplace_back(std::move(tile), HeadOf(tile));
        }
    });
    for (auto &file_heads : heads) context.Heads.insert(std::make_move_iterator(file_heads.begin()), std::make_move_iterator(file_heads.end()));
}

namespace {
// A surface input a source shader's network sets, of gltf_pbr or of open_pbr_surface for an OpenPBR source, from a network source or else its default.
struct SurfaceSource {
    std::optional<mx::Source> Source;
    mx::Type Type;
};

// Builds a material from a network.
struct Builder {
    state::Registry &R;
    MaterialImport &Context;
    const mx::Library &Lib{mx::Libraries()};
    ShadeNetwork Net;
    Analysis A{Lib, Net};
    std::map<std::string, SurfaceSource, std::less<>> Surface; // By gltf_pbr input name, or by open_pbr_surface input name for an OpenPBR source
    bool OpenPbrSource{}; // The source shader is open_pbr_surface or standard_surface, whose inputs the record holds in its OpenPbr model
    std::vector<SourceInput> Unmapped;
    bool TangentNormal{}; // The normal input holds the normal in the tangent frame, as UsdPreviewSurface's does
    std::optional<float> SpecularScale; // UsdPreviewSurface's specular color over the dielectric reflectance of its IOR
    std::optional<float> Cutoff; // UsdPreviewSurface's opacity threshold, or surface_unlit's alpha cutoff extension
    bool OpacityBlends{}; // The alpha is a source shader's opacity, which blends where it is less than one
    bool Unlit{}; // The source shader is surface_unlit, which shades with its color alone
    bool Presence{}; // UsdPreviewSurface's opacity scales its whole lighting response, where in its transparent mode it scales the diffuse response only
    std::vector<std::string> Sets; // Primvar names by coordinate set
    std::vector<std::string> Problems;

    state::Entity Material{state::Null};
    state::Entity SurfaceNode{state::Null};
    std::map<state::Entity, OpLiteralWords> Literals;

    // The coordinate set index of a primvar, assigning the next free one, or none past the fourth.
    std::optional<uint32_t> SetIndex(const std::string &name) {
        if (const auto found = std::ranges::find(Sets, name); found != Sets.end()) return uint32_t(found - Sets.begin());
        // A set index's own name takes that index, and another name the first index that no read name holds.
        auto index = std::ranges::find_if(std::views::iota(0u, MeshStore::MaxUvSets), [&](uint32_t i) { return UvSetName(i) == name; });
        if (*index == MeshStore::MaxUvSets) index = std::ranges::find_if(std::views::iota(0u, MeshStore::MaxUvSets), [&](uint32_t i) { return i >= Sets.size() || Sets[i].empty(); });
        if (*index == MeshStore::MaxUvSets) return {};
        if (Sets.size() <= *index) Sets.resize(*index + 1u);
        if (!Sets[*index].empty()) return {};
        Sets[*index] = name;
        return *index;
    }
    const ImportedImage &ImageOf(const std::string &file) {
        const auto held = Net.Images.find(file);
        return ImportImage(R, Context, file, held == Net.Images.end() ? usd::HeldImage{} : held->second);
    }
    // Whether the sample's texture format decodes it from sRGB, choosing from the image where its color space leaves it to the image.
    bool Srgb(const ImageSample &sample) {
        const auto &head = ImageOf(sample.File).Head;
        return !Floating(head) && (sample.ColorSpace == "auto" ? head.AutoSrgb : sample.ColorSpace == mx::SrgbTexture);
    }
    PBRMaterial RecordValue{.DoubleSided = 1u};
    std::map<std::string, std::vector<ChannelTarget>> UvChannels;
    // The record's read of the components, when it reads them exactly with the factor it holds and no bias.
    std::optional<TextureInfo> Read(const Texels &texels, const TextureInfo &destination) {
        const auto &sample = A.Samples[texels.Sample];
        const bool linear = Linear(sample.ColorSpace), srgb = !linear && Srgb(sample);
        if (!linear && !srgb && sample.ColorSpace != "auto") return {};
        const auto set = SetIndex(sample.At.Set);
        if (!set) return {};
        const auto texture = TextureOf(sample, *set, R.get<const ::Image>(ImageOf(sample.File).Image).Slot, std::span{texels.Channel}.first(texels.Count), srgb);
        if (texture && sample.Transform) {
            const auto targets = animation::TextureTransformTargets(RecordValue, destination);
            for (const auto &[path, target] : std::views::zip(sample.Transform->SampledPaths, targets)) {
                if (!path.empty()) UvChannels[path].push_back(target);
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
    // The input's constant value, its default where unset, or none.
    std::optional<std::vector<float>> Constant(std::string_view name) {
        const auto found = Surface.find(name);
        if (found == Surface.end()) return {};
        if (!found->second.Source) return {};
        const auto expr = Analyze(name);
        const auto *number = std::get_if<Number>(&expr);
        return number ? std::optional{number->V} : std::nullopt;
    }

    // The ops each set surface input links, with each input the record holds removed from them.
    std::vector<std::pair<PbrInput, std::string>> Computed;

    // Writes a float input's value, or its texture and factor, or marks it computed.
    void Scalar(std::string_view name, PbrInput input, float &factor, TextureChannel *texture) {
        if (!IsSet(name)) return;
        const auto expr = Analyze(name);
        if (const auto *n = std::get_if<Number>(&expr)) {
            factor = n->V[0];
            return;
        }
        if (const auto *t = std::get_if<Texels>(&expr); t && texture && t->Count == 1u && t->Bias[0] == 0.f) {
            if (const auto info = Read(*t, texture->Texture)) {
                *texture = {*info, ColorChannel(t->Channel[0])};
                factor = t->Scale[0];
                return;
            }
        }
        Computed.emplace_back(input, std::string{name});
    }
    // Writes a color input's value, or its texture and factor, or marks it computed.
    void Color(std::string_view name, PbrInput input, vec3 &factor, TextureInfo *texture, float scale = 1.f) {
        if (!IsSet(name)) return;
        const auto expr = Analyze(name);
        if (const auto *n = std::get_if<Number>(&expr)) {
            factor = vec3{n->V[0] * scale, n->V[1] * scale, n->V[2] * scale};
            return;
        }
        if (const auto *t = std::get_if<Texels>(&expr); t && texture && Rgb(*t) && t->Bias[0] == 0.f && t->Bias[1] == 0.f && t->Bias[2] == 0.f) {
            if (const auto info = Read(*t, *texture)) {
                *texture = *info;
                factor = vec3{t->Scale[0] * scale, t->Scale[1] * scale, t->Scale[2] * scale};
                return;
            }
        }
        Computed.emplace_back(input, std::string{name});
    }

    // The tangent-frame normal of a world normal input: the normal map of a normalmap node, as the record's texture and scale, or the node graph computing it.
    void Normal(std::string_view name, PbrInput input, vec2 &scale, TextureInfo &texture) {
        if (!IsSet(name)) return;
        const auto expr = Analyze(name);
        if (TangentNormal) {
            if (const auto *n = std::get_if<Number>(&expr); n && n->V == std::vector<float>{0, 0, 1}) return;
            // A texel of [0, 1] maps to [-1, 1] by a scale of two and a bias of minus one, and a further scale of each tangent axis scales that axis's scale and bias.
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
        // A world normal reads its tangent-frame normal through a normalmap of its encoded texel, which the record's normal texture holds.
        const auto map = NormalMap(*Surface.at(std::string{name}).Source);
        if (!map) {
            Keep(name, *Surface.at(std::string{name}).Source, mx::Type::Vector3);
            return;
        }
        const auto encoded = A.Source(map->first, map->second.Encoded, mx::Type::Vector3);
        // An encoded texel scaled about a half along each axis of the tangent plane decodes to the texel's normal scaled along that axis.
        auto *t = std::get_if<Texels>(&encoded);
        if (const auto *rotated = std::get_if<RotatedNormal>(&encoded)) {
            const auto &transform = A.Samples[rotated->Components.Sample].Transform;
            if (transform && rotated->Scope == transform->Scope && rotated->Degrees == transform->Degrees && map->second.Scale == vec2{1}) t = &rotated->Components;
        }
        if (t && Rgb(*t) && t->Bias[0] == (1.f - t->Scale[0]) / 2.f && t->Bias[1] == (1.f - t->Scale[1]) / 2.f && t->Scale[2] == 1.f && t->Bias[2] == 0.f) {
            if (const auto info = Read(*t, texture)) {
                texture = *info;
                scale = vec2{map->second.Scale.x * t->Scale[0], map->second.Scale.y * t->Scale[1]};
                return;
            }
        }
        FrameOf(encoded, texture);
        Computed.emplace_back(input, std::string{name});
    }
    // A computed normal's tangent frame follows the coordinates its texels read, which the record's normal texture holds as its coordinate set and rotation.
    void FrameOf(const Expr &normal, TextureInfo &texture) {
        if (const auto *rotated = std::get_if<RotatedNormal>(&normal)) {
            if (const auto set = SetIndex(A.Samples[rotated->Components.Sample].At.Set)) texture.TexCoord = uint16_t(*set);
            return;
        }
        if (const auto *texels = std::get_if<Texels>(&normal)) {
            const auto &at = A.Samples[texels->Sample].At;
            if (const auto set = SetIndex(at.Set)) texture.TexCoord = uint16_t(*set);
            if (const auto transform = ops::UvTransformOf(at.M)) texture.UvRotation = transform->Rotation;
        }
    }
    // A normalmap node a world normal reads, through inlined graphs that pass it on: its scope, its encoded input and its scale.
    struct NormalMapped {
        mx::Source Encoded;
        vec2 Scale;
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
                // The record's normal map has the surface's own frame, which a normalmap of its normal, tangent and bitangent left unset gives.
                for (const auto *frame : {"normal", "tangent", "bitangent"}) {
                    if (std::ranges::contains(node.Inputs, mx::PortOf(d, frame), &mx::GraphInput::Input)) return {};
                }
                const auto scale = A.Input(scope, node, mx::PortOf(d, "scale"));
                const auto *k = std::get_if<Number>(&scale);
                if (!k) return {};
                const auto encoded = SetSource(Lib, node, "in");
                if (!encoded) return {};
                return std::pair{scope, NormalMapped{*encoded, vec2{k->V[0], k->V.back()}}};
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

    // Keeps an input the material does not compute, and reports it.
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
    // Whether a node of a graph definition reads a UDIM file, whose tiles its definition's image node reads.
    bool ReadsUdim(uint32_t scope, uint32_t node) {
        if (!A.InlinesGraph(scope, node)) return false;
        const auto &n = A.NodesOf(scope)[node];
        const auto &ports = Lib.Declarations[n.Declaration].Inputs;
        return std::ranges::any_of(std::views::iota(0u, uint32_t(ports.size())), [&](uint32_t p) {
            if (ports[p].Type != mx::Type::Filename) return false;
            const auto file = Get<Text>(A.Input(scope, n, p));
            return file && file->V.contains(UdimToken);
        });
    }
    // Whether an op can select the declaration, as one whose inputs all hold values of their port types.
    // Another declaration of the node with the same inputs and first output leaves an op unable to tell them apart.
    std::map<uint32_t, bool> Expressible;
    bool OpSelects(uint32_t declaration) {
        if (const auto found = Expressible.find(declaration); found != Expressible.end()) return found->second;
        const auto &d = Lib.Declarations[declaration];
        const auto *definition = DefinitionOf(d.Node);
        std::vector<mx::TypedInput> typed;
        for (const auto &port : d.Inputs) {
            if (mx::Words(port.Type) || port.Type == mx::Type::Filename || port.Type == mx::Type::String) typed.push_back({port.Name, port.Type});
        }
        const auto resolved = definition ? ops::Resolve(Lib, d.Node, typed, definition->StoresOutput ? std::optional{d.Outputs.front().Type} : std::nullopt) : std::nullopt;
        return Expressible.emplace(declaration, resolved && resolved->Declaration == declaration).first->second;
    }
    // The op output of a node, its value where constant, or a text.
    Emitted Emit(uint32_t scope, const mx::Source &source, mx::Type type, std::string_view color_space = {}) {
        const auto expr = A.Source(scope, source, type, color_space);
        if (const auto *n = std::get_if<Number>(&expr); n && mx::Words(type)) return Literal{type, WordsOf(*n, type)};
        if (const auto *text = std::get_if<Text>(&expr)) return *text;
        // A primvar read as texture coordinates is the coordinate set of its index, which a mesh holds for the materials that read it.
        if (const auto *uv = std::get_if<Coordinates>(&expr); uv && type == mx::Type::Vector2 && uv->M == std::array<float, 6>{1, 0, 0, 0, 1, 0}) {
            if (const auto set = SetIndex(uv->Set)) {
                if (const auto found = Texcoords.find(*set); found != Texcoords.end()) return found->second;
                return Texcoords.emplace(*set, Make("texcoord", {{"index", Literal{mx::Type::Integer, {*set}}}}, mx::Type::Vector2)).first->second;
            }
            return Make("geompropvalue", {{"geomprop", Text{uv->Set, ""}}}, mx::Type::Vector2);
        }
        return std::visit(
            overloaded{
                [&](const mx::Value &value) -> Emitted {
                    const auto number = A.ValueOf(value, type, color_space);
                    return Literal{type, WordsOf(std::get<Number>(number), type)};
                },
                [&](const mx::NodeOutput &output) -> Emitted {
                    // A convert between a vector and a color of the same width passes its input's words through.
                    const auto &node = A.NodesOf(scope)[output.Node];
                    const auto &d = Lib.Declarations[node.Declaration];
                    const auto vector_color = [](mx::Type a, mx::Type b) { return (a == mx::Type::Vector3 && b == mx::Type::Color3) || (a == mx::Type::Vector4 && b == mx::Type::Color4); };
                    if (d.Node == "convert" && node.Inputs.size() == 1u && (vector_color(d.Inputs[0].Type, d.Outputs[0].Type) || vector_color(d.Outputs[0].Type, d.Inputs[0].Type))) return Emit(scope, node.Inputs[0].Source, d.Inputs[0].Type);
                    const bool inline_graph = A.InlinesGraph(scope, output.Node) && !OpSelects(node.Declaration) && !(scope == Network && Net.ShaderMetadata.contains(output.Node));
                    if ((scope == Network && Net.Inlined[output.Node]) || ReadsUdim(scope, output.Node) || inline_graph) {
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
        R.emplace<Op>(op, d.Node, definition->StoresOutput ? std::optional{d.Outputs.front().Type} : std::nullopt);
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
    // Sets an op's input to an emitted value, link or text.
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
                    if (!Resolves(text.V)) {
                        A.MissingFiles.insert(text.V);
                        return;
                    }
                    ImageSample sample{.File = text.V, .ColorSpace = text.ColorSpace};
                    const ImageRead read{ImageOf(text.V).Image, Srgb(sample)};
                    R.patch<Op>(op, [&](Op &edited) { edited.Images.insert_or_assign(port.Name, read); });
                },
                [&](const Link &link) {
                    if (const auto socket = InputSocket(definition, port.Name)) SetInput(R, op, *socket, link.From);
                },
            },
            emitted
        );
    }
    // The op of a node, and for an image the output its read gives in the working space.
    struct NodeOps {
        state::Entity Op;
        std::optional<Link> Read;
    };
    std::map<std::pair<uint32_t, uint32_t>, NodeOps> Ops; // By scope and node
    std::map<uint32_t, Link> Texcoords; // The texcoord op reading each coordinate set
    // The op of a declaration with its inputs by port, whose defaults pin the declaration where the set inputs' types resolve several.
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
    // The op of the stdlib node whose declaration the inputs' types and the output type select, by input name.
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
    // An image's output converted from its file's color space to the working space through the library's conversion node, where its texture format does not decode it.
    Link ToWorkingSpace(Link image, const Text &file) {
        const auto &space = file.ColorSpace;
        if (Linear(space) || space == "auto" || (image.Type != mx::Type::Color3 && image.Type != mx::Type::Color4)) return image;
        const auto imported = Context.Images.find(file.V);
        if (space == mx::SrgbTexture && (imported == Context.Images.end() || !Floating(imported->second.Head))) return image;
        const auto conversion = std::format("{}_to_lin_rec709", space);
        if (mx::NodeDeclarations(Lib, conversion).empty()) {
            Net.UnconvertedSpaces.emplace(space);
            return image;
        }
        return Make(conversion, {{"in", image}}, image.Type);
    }
    // A UDIM image reads the tile its coordinates' integer parts select, at the coordinates less those parts, and its default outside the tiles that exist.
    // Its ops are made in the order a load of their export makes them, which reads the last tile first.
    Link Udim(uint32_t declaration, std::vector<std::pair<uint32_t, Emitted>> inputs, const Text &file) {
        const auto &d = Lib.Declarations[declaration];
        const auto type = d.Outputs[0].Type;
        const auto input = [&](uint32_t p) { return std::ranges::find(inputs, p, &std::pair<uint32_t, Emitted>::first); };
        const auto texcoord = mx::PortOf(d, "texcoord"), fallback = mx::PortOf(d, "default"), filename = mx::PortOf(d, "file");
        Emitted result = input(fallback) != inputs.end() ? input(fallback)->second : Emit(Network, mx::Source{d.Inputs[fallback].Default}, type);
        const auto tiles = UdimTiles(file.V);
        if (tiles.empty()) {
            A.MissingFiles.insert(file.V);
            return AsLink(result);
        }
        const auto uv = input(texcoord) != inputs.end() ? input(texcoord)->second : GeomPropOutput(d.Inputs[texcoord]);
        const auto scalar = [](float v) { return Literal{mx::Type::Float, {std::bit_cast<uint32_t>(v)}}; };
        // A component of literal coordinates is a literal.
        const auto floor = [&](uint32_t component) {
            const auto *literal = std::get_if<Literal>(&uv);
            return Make("floor", {{"in", literal ? Emitted{Literal{mx::Type::Float, {literal->Value[component]}}} : Make("extract", {{"in", uv}, {"index", Literal{mx::Type::Integer, {component}}}}, mx::Type::Float)}}, mx::Type::Float);
        };
        const auto fu = floor(0u), fv = floor(1u);
        const auto tile = Make("add", {{"in1", Make("add", {{"in1", fu}, {"in2", Make("multiply", {{"in1", fv}, {"in2", scalar(10.f)}}, mx::Type::Float)}}, mx::Type::Float)}, {"in2", scalar(1001.f)}}, mx::Type::Float);
        const auto local = Make("subtract", {{"in1", uv}, {"in2", Make("combine2", {{"in1", fu}, {"in2", fv}}, mx::Type::Vector2)}}, mx::Type::Vector2);
        std::vector<Link> reads;
        for (const auto &path : std::views::reverse(tiles) | std::views::values) {
            auto tile_inputs = inputs;
            std::erase_if(tile_inputs, [&](const auto &i) { return i.first == texcoord || i.first == filename; });
            tile_inputs.emplace_back(texcoord, local);
            tile_inputs.emplace_back(filename, Text{path, file.ColorSpace});
            reads.emplace_back(ToWorkingSpace({{DeclaredOp(declaration, tile_inputs), OutputSocket(d, 0u)}, type}, Text{path, file.ColorSpace}));
        }
        for (uint32_t i = 0; i < tiles.size(); ++i) {
            result = Make("ifequal", {{"value1", tile}, {"value2", scalar(float(tiles[i].first))}, {"in1", reads[tiles.size() - 1u - i]}, {"in2", result}}, type);
        }
        return AsLink(result);
    }
    // The USD specification's UsdTransform2d of the inputs by port.
    Link Transform2d(const mx::Declaration &d, std::span<const std::pair<uint32_t, Emitted>> inputs) {
        const auto value = [&](std::string_view name) -> Emitted {
            const auto port = mx::PortOf(d, name);
            if (const auto set = std::ranges::find(inputs, port, &std::pair<uint32_t, Emitted>::first); set != inputs.end()) return set->second;
            return Emit(Network, mx::Source{d.Inputs[port].Default}, d.Inputs[port].Type);
        };
        // MaterialX's rotate2d turns clockwise, so it turns by the negated rotation.
        auto rotation = value("rotation");
        if (auto *literal = std::get_if<Literal>(&rotation)) literal->Value[0] = std::bit_cast<uint32_t>(-std::bit_cast<float>(literal->Value[0]));
        else rotation = Make("multiply", {{"in1", rotation}, {"in2", Literal{mx::Type::Float, {std::bit_cast<uint32_t>(-1.f)}}}}, mx::Type::Float);
        const auto scaled = Make("multiply", {{"in1", value("in")}, {"in2", value("scale")}}, mx::Type::Vector2);
        return Make("add", {{"in1", Make("rotate2d", {{"in", scaled}, {"amount", rotation}}, mx::Type::Vector2)}, {"in2", value("translation")}}, mx::Type::Vector2);
    }
    Emitted OpOutput(uint32_t scope, uint32_t node_index, uint32_t output) {
        const auto &node = A.NodesOf(scope)[node_index];
        const auto &d = Lib.Declarations[node.Declaration];
        auto found = Ops.find({scope, node_index});
        if (found == Ops.end()) {
            std::vector<std::pair<uint32_t, Emitted>> inputs;
            std::optional<Text> file;
            for (const auto &input : node.Inputs) {
                const auto &port = d.Inputs[input.Input];
                auto emitted = Emit(scope, input.Source, port.Type, input.ColorSpace);
                if (const auto *text = std::get_if<Text>(&emitted); text && port.Type == mx::Type::Filename) file = *text;
                inputs.emplace_back(input.Input, std::move(emitted));
            }
            const bool image = d.Node == "image" && file;
            if (SpecTransform(d)) {
                found = Ops.emplace(std::pair{scope, node_index}, NodeOps{state::Null, Transform2d(d, inputs)}).first;
            } else if (image && file->V.contains(UdimToken)) {
                found = Ops.emplace(std::pair{scope, node_index}, NodeOps{state::Null, Udim(node.Declaration, std::move(inputs), *file)}).first;
            } else {
                const auto op = DeclaredOp(node.Declaration, inputs);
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

    // Links the Surface input to the op computing the network input, a constant op for a value.
    void LinkSurface(PbrInput input, std::string_view name) {
        if (SurfaceNode == state::Null) {
            R.emplace<MaterialGraph>(Material);
            R.emplace<GraphNodes>(Material);
            SurfaceNode = CreateNode(R, KindOf<graph::Surface>);
            AddToGraph(R, Material, {SurfaceNode, KindOf<graph::Surface>}, std::vector<SocketLink>(InputCount[KindOf<graph::Surface>]));
        }
        const auto &source = Surface.at(std::string{name});
        const bool world_normal = (input == PbrInput::Normal || input == PbrInput::ClearcoatNormal) && !TangentNormal;
        if (!world_normal) {
            SetInput(R, SurfaceNode, uint16_t(input), AsLink(Emit(Network, *source.Source, source.Type)).From);
            return;
        }
        // The world normal's normalmap reads its encoded texel, which maps to the tangent frame's [-1, 1] scaled along each axis of the tangent plane.
        const auto map = NormalMap(*source.Source);
        const auto scalar = [](float v) { return Literal{mx::Type::Float, {std::bit_cast<uint32_t>(v)}}; };
        // An encoding of a tangent normal by a half scale and a half bias decodes to the normal it encodes.
        const auto encoding = EncodedNormal(map->first, map->second.Encoded);
        auto unit = encoding ? AsLink(Emit(map->first, *encoding, mx::Type::Vector3)) : Make("subtract", {{"in1", Make("multiply", {{"in1", AsLink(Emit(map->first, map->second.Encoded, mx::Type::Vector3))}, {"in2", scalar(2.f)}}, mx::Type::Vector3)}, {"in2", scalar(1.f)}}, mx::Type::Vector3);
        if (const auto k = map->second.Scale; k != vec2{1}) unit = Make("multiply", {{"in1", unit}, {"in2", Literal{mx::Type::Vector3, {std::bit_cast<uint32_t>(k.x), std::bit_cast<uint32_t>(k.y), std::bit_cast<uint32_t>(1.f)}}}}, mx::Type::Vector3);
        SetInput(R, SurfaceNode, uint16_t(input), unit.From);
    }
    // The tangent normal x of an encoded normal add(multiply(x, 0.5), 0.5), or none.
    const mx::Source *EncodedNormal(uint32_t scope, const mx::Source &encoded) const {
        const auto first_of = [&](const mx::Source *source, std::string_view op) -> const mx::Source * {
            const auto *node = A.LinkedNode(scope, source, op);
            if (!node || Lib.Declarations[node->Declaration].Inputs.size() != 2u || node->Inputs.size() != 2u) return nullptr;
            const auto *half = SetSource(*node, 1u);
            const auto *value = std::get_if<mx::Value>(half);
            const auto *words = std::get_if<Words>(value);
            return words && !words->empty() && std::ranges::all_of(*words, [](uint32_t w) { return w == std::bit_cast<uint32_t>(0.5f); }) ? SetSource(*node, 0u) : nullptr;
        };
        return first_of(first_of(&encoded, "add"), "multiply");
    }
    // The link of an emitted value, through a constant op for a literal.
    Link AsLink(Emitted emitted) {
        if (const auto *literal = std::get_if<Literal>(&emitted)) return Make("constant", {{"value", *literal}}, literal->Type);
        return std::get<Link>(emitted);
    }
};

// The surface inputs of a surface shader node.
// gltf_pbr's own, UsdPreviewSurface's by its table, and surface_unlit's color and opacity are gltf_pbr inputs.
// open_pbr_surface's own, and standard_surface's through MaterialX's translation to open_pbr_surface, which the network instantiates, are open_pbr_surface inputs of the record's OpenPbr model.
std::expected<void, std::string> Translate(Builder &b) {
    const auto &lib = b.Lib;
    auto &net = b.Net;
    const auto gltf = *DeclarationNamed(lib, "ND_gltf_pbr_surfaceshader");
    for (const auto &port : lib.Declarations[gltf].Inputs) b.Surface.emplace(port.Name, SurfaceSource{{}, port.Type});
    const auto surface = net.Nodes[net.Surface];
    const auto &d = lib.Declarations[surface.Declaration];
    // A source shader's input that no gltf_pbr input reads is kept, unless it holds its default, which leaves the shader as it is.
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
        if (const auto tangent = SetSource(lib, surface, "tangent")) b.Keep("tangent", *tangent, mx::Type::Vector3);
        b.Surface.at("tangent").Source.reset();
        return {};
    }
    b.OpacityBlends = true;
    if (d.Node == "UsdPreviewSurface") {
        b.TangentNormal = true;
        // Each gltf_pbr input UsdPreviewSurface's input maps to, which takes its default where unset.
        const auto map = [&](std::string_view gltf_input, std::string_view input) {
            b.Surface.at(std::string{gltf_input}).Source = SourceOrDefault(d, surface, mx::PortOf(d, input));
        };
        const auto number = [&](std::string_view input) {
            const auto value = b.A.Input(Network, surface, mx::PortOf(d, input));
            const auto *n = std::get_if<Number>(&value);
            return n ? std::optional{n->V[0]} : std::nullopt;
        };
        for (const auto &[gltf_input, input] : {std::pair{"base_color", "diffuseColor"}, {"emissive", "emissiveColor"}, {"roughness", "roughness"}, {"clearcoat", "clearcoat"}, {"clearcoat_roughness", "clearcoatRoughness"}, {"alpha", "opacity"}, {"ior", "ior"}, {"occlusion", "occlusion"}}) map(gltf_input, input);
        if (SetSource(lib, surface, "normal")) map("normal", "normal");
        // The specular workflow's color is the reflectance at normal incidence, which the specular color scales from the IOR's.
        const auto workflow = number("useSpecularWorkflow");
        if (!workflow) return std::unexpected{"its useSpecularWorkflow input is not constant"};
        if (*workflow != 0.f) {
            b.Surface.at("metallic").Source = mx::Source{mx::Value{Words{std::bit_cast<uint32_t>(0.f)}}};
            map("specular_color", "specularColor");
            const auto ior = number("ior");
            if (!ior) return std::unexpected{"its ior input is not constant"};
            const float f0 = std::pow((*ior - 1.f) / (*ior + 1.f), 2.f);
            b.SpecularScale = f0 > 0.f ? 1.f / f0 : 1.f;
        } else {
            map("metallic", "metallic");
        }
        const auto threshold = number("opacityThreshold");
        if (!threshold) return std::unexpected{"its opacityThreshold input is not constant"};
        if (*threshold > 0.f) b.Cutoff = *threshold;
        const auto mode = number("opacityMode");
        if (!mode) return std::unexpected{"its opacityMode input is not constant"};
        b.Presence = *mode == 1.f;
        keep_unread([](uint32_t, const mx::Port &port) { return port.Name != "displacement"; });
        return {};
    }
    if (d.Node == "surface_unlit") {
        // An unlit record shows its base color, which is surface_unlit's emission color times its emission, and its alpha is the opacity.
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
    // open_pbr_surface's inputs land in the record's OpenPbr model as they are, and standard_surface's read through MaterialX's translation to open_pbr_surface.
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
        // The translation's inputs read standard_surface's of the same name.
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
        // The translation leaves out the world shading normals and tangents, which open_pbr_surface's geometry inputs are.
        for (const auto &[open_input, standard_input] : {std::pair{"geometry_normal", "normal"}, {"geometry_coat_normal", "coat_normal"}, {"geometry_tangent", "tangent"}, {"geometry_coat_tangent", "coat_tangent"}}) {
            if (const auto source = SetSource(lib, surface, standard_input)) b.Surface.at(open_input).Source = *source;
        }
        keep_unread([&](uint32_t, const mx::Port &port) {
            return std::ranges::contains(to.Inputs, port.Name, &mx::Port::Name) || std::ranges::contains(std::array{"normal", "coat_normal", "tangent", "coat_tangent"}, std::string_view{port.Name});
        });
    }
    // An unset input takes its default, which differs from the record's, and the geometry inputs default to the surface's own.
    for (const auto &port : open_ports) {
        auto &input = b.Surface.at(port.Name);
        if (!input.Source && !port.DefaultGeomProp) input.Source = mx::Source{port.Default};
    }
    for (const auto *tangent : {"geometry_tangent", "geometry_coat_tangent"}) {
        if (const auto &input = b.Surface.at(tangent); input.Source) b.Keep(tangent, *input.Source, input.Type);
    }
    return {};
}

// The record of the source shader's inputs: its OpenPbr model of an open_pbr_surface's inputs, and else its glTF model of the gltf_pbr inputs.
// A read of an input the source shader lacks, by an empty name or a name its inputs do not hold, leaves the record as it is.
void ReadModel(Builder &b, PBRMaterial &m) {
    const bool open = b.OpenPbrSource;
    const auto scalar = [&](PbrInput input, float &factor, TextureChannel *texture) { b.Scalar(SurfaceInputName(input, open), input, factor, texture); };
    const auto color = [&](PbrInput input, vec3 &factor, TextureInfo *texture, float scale = 1.f) { b.Color(SurfaceInputName(input, open), input, factor, texture, scale); };
    const auto normal = [&](PbrInput input, vec2 &scale, TextureInfo &texture) { b.Normal(SurfaceInputName(input, open), input, scale, texture); };
    if (open) m.Model = SurfaceModel::OpenPbr;
    color(PbrInput::BaseColor, reinterpret_cast<vec3 &>(m.BaseColorFactor), &m.BaseColorTexture);
    scalar(PbrInput::Metallic, m.MetallicFactor, &m.MetallicTexture);
    scalar(PbrInput::Roughness, m.RoughnessFactor, &m.RoughnessTexture);
    normal(PbrInput::Normal, m.NormalScale, m.NormalTexture);
    // The occlusion is one plus its strength times the texture's value less one: a scale of the strength and a bias of one less it.
    if (b.IsSet("occlusion")) {
        const auto expr = b.Analyze("occlusion");
        const auto *n = std::get_if<Number>(&expr);
        const auto *t = std::get_if<Texels>(&expr);
        const auto read = t && t->Count == 1u && t->Bias[0] == 1.f - t->Scale[0] ? b.Read(Texels{t->Sample, 1u, t->Channel}, m.OcclusionTexture.Texture) : std::nullopt;
        if (read) {
            m.OcclusionTexture = {*read, ColorChannel(t->Channel[0])};
            m.OcclusionStrength = t->Scale[0];
        } else if (!n || n->V[0] != 1.f) {
            b.Computed.emplace_back(PbrInput::Occlusion, "occlusion");
        }
    }
    b.Scalar(open ? "transmission_weight" : "transmission", PbrInput::Count, m.Transmission.Factor, &m.Transmission.Texture);
    b.Scalar("diffuse_transmission", PbrInput::Count, m.DiffuseTransmission.Factor, &m.DiffuseTransmission.Texture);
    b.Color("diffuse_transmission_color", PbrInput::Count, m.DiffuseTransmission.ColorFactor, &m.DiffuseTransmission.ColorTexture);
    scalar(PbrInput::Specular, m.Specular.Factor, &m.Specular.Texture);
    color(PbrInput::SpecularColor, m.Specular.ColorFactor, &m.Specular.ColorTexture, b.SpecularScale.value_or(1.f));
    scalar(PbrInput::Alpha, m.BaseColorFactor.w, &m.OpacityTexture);
    scalar(PbrInput::Iridescence, m.Iridescence.Factor, &m.Iridescence.Texture);
    // The thickness texture maps from the minimum thickness to the maximum: a scale of their difference and a bias of the minimum.
    if (open) {
        scalar(PbrInput::IridescenceThickness, m.Iridescence.ThicknessMaximum, nullptr);
    } else if (b.IsSet("iridescence_thickness")) {
        const auto expr = b.Analyze("iridescence_thickness");
        const auto *t = std::get_if<Texels>(&expr);
        const auto read = t && t->Count == 1u ? b.Read(Texels{t->Sample, 1u, t->Channel}, m.Iridescence.ThicknessTexture.Texture) : std::nullopt;
        if (const auto *n = std::get_if<Number>(&expr)) {
            m.Iridescence.ThicknessMaximum = n->V[0];
        } else if (read) {
            m.Iridescence.ThicknessTexture = {*read, ColorChannel(t->Channel[0])};
            m.Iridescence.ThicknessMinimum = t->Bias[0];
            m.Iridescence.ThicknessMaximum = t->Bias[0] + t->Scale[0];
        } else {
            b.Computed.emplace_back(PbrInput::IridescenceThickness, "iridescence_thickness");
        }
    }
    color(PbrInput::SheenColor, m.Sheen.ColorFactor, &m.Sheen.ColorTexture);
    scalar(PbrInput::SheenRoughness, m.Sheen.RoughnessFactor, &m.Sheen.RoughnessTexture);
    scalar(PbrInput::Clearcoat, m.Clearcoat.Factor, &m.Clearcoat.Texture);
    scalar(PbrInput::ClearcoatRoughness, m.Clearcoat.RoughnessFactor, &m.Clearcoat.RoughnessTexture);
    normal(PbrInput::ClearcoatNormal, m.Clearcoat.NormalScale, m.Clearcoat.NormalTexture);
    color(PbrInput::Emissive, m.EmissiveFactor, &m.EmissiveTexture);
    scalar(PbrInput::Thickness, m.Volume.ThicknessFactor, &m.Volume.ThicknessTexture);
    // The anisotropy texture holds the direction mapped to [0, 1] in its red and green channels and the strength in its blue channel, which the record reads for both inputs.
    if (b.IsSet("anisotropy_strength") && b.IsSet("anisotropy_rotation")) {
        const auto strength = b.Analyze("anisotropy_strength"), rotation = b.Analyze("anisotropy_rotation");
        const auto *t = std::get_if<Texels>(&strength);
        const auto *angle = std::get_if<DirectionAngle>(&rotation);
        if (t && angle && t->Sample == angle->Sample && t->Count == 1u && t->Channel[0] == 2u && t->Bias[0] == 0.f) {
            if (const auto read = b.Read(Texels{t->Sample, 3u}, m.Anisotropy.Texture)) {
                m.Anisotropy = {.Strength = t->Scale[0], .Rotation = angle->Offset, .Texture = *read};
                return;
            }
        }
    }
    scalar(PbrInput::AnisotropyStrength, m.Anisotropy.Strength, nullptr);
    scalar(PbrInput::AnisotropyRotation, m.Anisotropy.Rotation, nullptr);
    scalar(PbrInput::SubsurfaceWeight, m.OpenPbr.SubsurfaceWeight, nullptr);
    color(PbrInput::SubsurfaceColor, m.OpenPbr.SubsurfaceColor, nullptr);
    color(PbrInput::CoatColor, m.OpenPbr.CoatColor, nullptr);
}

// A color and opacity that multiply by the displayColor and displayOpacity primvars of default one read as their other factors, since the load makes those primvars a mesh's color set, which multiplies into every material.
void TakeDisplayColor(Builder &b) {
    for (const auto &[input, primvar] : {std::pair{std::string_view{"base_color"}, "displayColor"}, {SurfaceInputName(PbrInput::Alpha, b.OpenPbrSource), "displayOpacity"}}) {
        const auto surface = b.Surface.find(input);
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
        if (!reader) continue;
        const auto &read = b.Net.Nodes[reader->Node];
        const auto &r = b.Lib.Declarations[read.Declaration];
        const auto value = [&](std::string_view name) { return b.A.Input(Network, read, mx::PortOf(r, name)); };
        const auto geomprop = Get<Text>(value("geomprop"));
        const auto unit = Get<Number>(value("default"));
        if (r.Node == "geompropvalue" && geomprop && geomprop->V == primvar && unit && std::ranges::all_of(unit->V, [](float v) { return v == 1.f; })) source = operand("in1");
    }
}

// The record of the network's inputs, with the inputs it does not hold marked computed or kept.
std::expected<PBRMaterial, std::string> Record(Builder &b) {
    if (const auto translated = Translate(b); !translated) return std::unexpected{std::format("Material '{}': {}", b.Net.Name, translated.error())};
    TakeDisplayColor(b);

    // Shading networks leave face culling to the geometry, so the material renders both faces.
    auto &m = b.RecordValue;
    ReadModel(b, m);
    m.Unlit = b.Unlit ? 1u : 0u;
    // Uniform inputs take constants.
    const auto uniform = [&](std::string_view name, auto &field) {
        if (!b.IsSet(name)) return;
        if (const auto value = b.Constant(name)) {
            if constexpr (std::is_same_v<std::decay_t<decltype(field)>, vec3>) field = vec3{(*value)[0], (*value)[1], (*value)[2]};
            else field = (*value)[0];
        } else {
            b.Keep(name, *b.Surface.at(std::string{name}).Source, b.Surface.at(std::string{name}).Type);
        }
    };
    const auto alpha_input = SurfaceInputName(PbrInput::Alpha, b.OpenPbrSource);
    const auto transmission_input = b.OpenPbrSource ? "transmission_weight" : "transmission";
    b.Scalar(SurfaceInputName(PbrInput::Ior, b.OpenPbrSource), PbrInput::Ior, m.Ior, nullptr);
    if (b.OpenPbrSource) {
        auto &o = m.OpenPbr;
        uniform("thin_film_ior", m.Iridescence.Ior);
        uniform("emission_luminance", m.EmissiveStrength);
        uniform("transmission_depth", m.Volume.AttenuationDistance);
        uniform("transmission_color", m.Volume.AttenuationColor);
        uniform("transmission_dispersion_scale", m.Dispersion);
        uniform("transmission_dispersion_abbe_number", o.DispersionAbbe);
        uniform("base_weight", o.BaseWeight);
        uniform("base_diffuse_roughness", o.DiffuseRoughness);
        uniform("coat_ior", o.CoatIor);
        uniform("coat_roughness_anisotropy", o.CoatAnisotropy);
        uniform("coat_darkening", o.CoatDarkening);
        uniform("fuzz_weight", o.FuzzWeight);
        uniform("subsurface_radius", o.SubsurfaceRadius);
        uniform("subsurface_radius_scale", o.SubsurfaceRadiusScale);
        uniform("subsurface_scatter_anisotropy", o.SubsurfaceAnisotropy);
        uniform("transmission_scatter", o.TransmissionScatter);
        uniform("transmission_scatter_anisotropy", o.TransmissionScatterAnisotropy);
        // A closed volume has a thickness, which the raster refraction and the ray traced medium read, and a thin wall has none.
        float thin = 0.f;
        uniform("geometry_thin_walled", thin);
        m.Volume.ThicknessFactor = thin != 0.f ? 0.f : 1.f;
    } else {
        uniform("dispersion", m.Dispersion);
        uniform("iridescence_ior", m.Iridescence.Ior);
        uniform("emissive_strength", m.EmissiveStrength);
        uniform("attenuation_distance", m.Volume.AttenuationDistance);
        uniform("attenuation_color", m.Volume.AttenuationColor);
        uniform("alpha_cutoff", m.AlphaCutoff);
        float alpha_mode = 0.f;
        uniform("alpha_mode", alpha_mode);
        m.AlphaMode = MaterialAlphaMode(uint32_t(alpha_mode));
    }
    // A source shader's opacity covers the surface, which its alpha cutoff masks, and else alpha blending gives where the opacity is not one.
    if (b.OpacityBlends) {
        const auto opacity = b.Constant(alpha_input);
        m.AlphaMode = b.Cutoff ? MaterialAlphaMode::Mask : opacity && (*opacity)[0] == 1.f ? MaterialAlphaMode::Opaque :
                                                                                             MaterialAlphaMode::Blend;
        if (b.Cutoff) m.AlphaCutoff = *b.Cutoff;
        // Alpha blending scales the whole response, as UsdPreviewSurface's presence mode does.
        if (b.TangentNormal && m.AlphaMode == MaterialAlphaMode::Blend && !b.Presence) b.Problems.push_back("blends by its opacity in the transparent opacity mode, which leaves the specular and emissive response unscaled, and reads as the presence mode");
    }
    // A transmission the record does not hold has no Surface input.
    if (const auto transmission = std::ranges::find(b.Computed, std::string_view{transmission_input}, [](const auto &c) { return std::string_view{c.second}; }); transmission != b.Computed.end()) {
        b.Keep(transmission_input, *b.Surface.at(transmission_input).Source, mx::Type::Float);
        b.Computed.erase(transmission);
    }
    // An extension the record does not hold as a value or a scaled texture is left out.
    for (const auto &[name, type] : mx::GltfExtensionInputs) {
        if (std::erase_if(b.Computed, [&](const auto &c) { return c.second == name; }) > 0u) b.Problems.push_back(std::format("leaves out its {}, which is not a value or a scaled texture", name));
    }
    return m;
}

// Calls `f(target)` with the channel target of each keyable field of the value, by its byte offset in `root`.
void ForEachKeyableField(const PBRMaterial &root, const auto &value, auto &&f) {
    field::ForEach(value, [&](const auto &member, auto) {
        using F = std::remove_cvref_t<decltype(member)>;
        if constexpr (animation::KeyableField<F>) f(ChannelTarget{animation::StoreOf<PBRMaterial>(), uint16_t(reinterpret_cast<const std::byte *>(&member) - reinterpret_cast<const std::byte *>(&root)), animation::FieldCount<F>(), animation::FieldKind<F>()});
        else if constexpr (field::Walkable<F>) ForEachKeyableField(root, member, f);
    });
}
float FloatAt(const PBRMaterial &m, size_t offset) {
    float v;
    std::memcpy(&v, reinterpret_cast<const std::byte *>(&m) + offset, sizeof v);
    return v;
}

// Keys each record field that the network's time-sampled inputs vary, with the record the network builds at each of their sample times.
// An input lands on the record when, at one of its sample times, a keyable field of the record built with every sampled input at that time differs from the record built with the others alone.
// Inputs that build a field together, as a texture transform's rows do, land together.
// A texture rotation, which a texture transform holds as an angle in [-pi, pi], takes at each time the full turns that bring it nearest its value at the time before.
// Each other input whose samples differ from its default value is reported, since it imports at its default value.
std::vector<AnimationChannel> KeyInputs(state::Registry &r, MaterialImport &context, usd::Prim material, const ShadeNetwork &network, const PBRMaterial &base, const std::map<std::string, std::vector<ChannelTarget>> &uv_channels) {
    // The record with the inputs `sampled` holds at the time, and the others at the default time, or the default-time record where it does not build.
    const auto record_at = [&](const auto &sampled, double time) {
        auto at = ReadNetwork(material, [&](const std::string &path) { return sampled(path) ? usd::Time{time} : usd::Time{}; }, context.DocumentColorSpace);
        if (!at) return base;
        Builder b{.R = r, .Context = context, .Net = std::move(*at)};
        return Record(b).value_or(base);
    };
    const auto differs = [&](const PBRMaterial &m, const ChannelTarget &target, const PBRMaterial &from) {
        return std::ranges::any_of(std::views::iota(uint16_t(0), target.Count), [&](uint16_t c) { return FloatAt(m, target.Offset + c * sizeof(float)) != FloatAt(from, target.Offset + c * sizeof(float)); });
    };
    const auto stage_time = usd::TimeOf(*material.Owner);
    std::vector<AnimationChannel> channels;
    for (const auto &[path, targets] : uv_channels) {
        const auto &input = network.Sampled.at(path);
        for (const auto &target : targets) {
            AnimationChannel channel{.Target = target};
            for (const double time : input.Times) {
                const auto value = usd::GetValue(input.Attribute, time);
                if (!value || value->Bytes.size() != target.Count * sizeof(float)) continue;
                channel.Times.push_back(stage_time.Seconds(time));
                const auto at = channel.Values.size();
                channel.Values.resize(at + target.Count);
                std::memcpy(channel.Values.data() + at, value->Bytes.data(), value->Bytes.size());
            }
            if (!channel.Times.empty()) channels.push_back(std::move(channel));
        }
    }
    const auto direct_count = channels.size();
    const auto has_uv_channel = [&](const ChannelTarget &target) { return std::ranges::contains(std::span{channels}.first(direct_count), target, &AnimationChannel::Target); };
    const auto inferred = [&](const std::string &path) { return network.Sampled.contains(path) && !uv_channels.contains(path); };
    std::set<double> times;
    std::set<std::string> keyed;
    for (const auto &[path, input] : network.Sampled) {
        if (uv_channels.contains(path)) continue;
        const bool lands = std::ranges::any_of(input.Times, [&](double t) {
            const auto m = record_at(inferred, t);
            const auto others = record_at([&](const std::string &p) { return p != path && inferred(p); }, t);
            bool different = false;
            ForEachKeyableField(base, base, [&](const ChannelTarget &target) { different |= !has_uv_channel(target) && differs(m, target, others); });
            return different;
        });
        if (lands) {
            keyed.insert(path);
            times.insert(input.Times.begin(), input.Times.end());
            continue;
        }
        const auto rest = usd::GetValue(input.Attribute);
        if (std::ranges::any_of(input.Times, [&](double t) { const auto v = usd::GetValue(input.Attribute, t); return !v || !rest || v->Bytes != rest->Bytes; })) {
            action::Warn(r, std::format("Material '{}' has the time-sampled input '{}', which imports at its default value", network.Name, path));
        }
    }
    std::vector<PBRMaterial> records;
    std::vector<float> seconds;
    for (const auto t : times) {
        records.push_back(record_at([&](const std::string &p) { return keyed.contains(p); }, t));
        seconds.push_back(stage_time.Seconds(t));
    }
    std::set<size_t> rotations;
    ForEachTexture(base, [&](const TextureInfo &t) { rotations.insert(animation::TextureTransformTargets(base, t).back().Offset); });
    ForEachKeyableField(base, base, [&](const ChannelTarget &target) {
        if (has_uv_channel(target) || !std::ranges::any_of(records, [&](const PBRMaterial &m) { return differs(m, target, base); })) return;
        AnimationChannel channel{.Target = target, .Times = seconds};
        for (const auto &m : records)
            for (uint16_t c = 0; c < target.Count; ++c) channel.Values.push_back(FloatAt(m, target.Offset + c * sizeof(float)));
        if (rotations.contains(target.Offset)) {
            constexpr double Turn = 2 * std::numbers::pi;
            for (size_t i = 1; i < channel.Values.size(); ++i) channel.Values[i] = float(channel.Values[i] + std::round((double(channel.Values[i - 1]) - channel.Values[i]) / Turn) * Turn);
        }
        channels.push_back(std::move(channel));
    });
    return channels;
}

std::expected<ImportedMaterial, std::string> Build(state::Registry &r, MaterialImport &context, usd::Prim material, ShadeNetwork network) {
    auto surface_metadata = network.ShaderMetadata.extract(network.Surface);
    Builder b{.R = r, .Context = context, .Net = std::move(network)};
    const auto m = Record(b);
    if (!m) return std::unexpected{m.error()};
    auto channels = b.Net.Sampled.empty() ? std::vector<AnimationChannel>{} : KeyInputs(r, context, material, b.Net, *m, b.UvChannels);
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
    for (const auto &[input, name] : b.Computed) b.LinkSurface(input, name);
    if (b.SurfaceNode != state::Null) {
        LayoutGraphValues(r, b.Material);
        for (const auto &[op, words] : b.Literals) WriteLiterals(r, op, words);
    }
    // An anisotropic surface's tangent follows the first coordinate set, as MaterialX's default tangent does, so the material reads that set without a texture.
    if (b.Sets.empty() && (m->Anisotropy.Strength != 0.f || std::ranges::contains(b.Computed, PbrInput::AnisotropyStrength, &std::pair<PbrInput, std::string>::first))) b.Sets.resize(1u);
    for (uint32_t i = 0; i < b.Sets.size(); ++i) {
        if (b.Sets[i].empty()) b.Sets[i] = UvSetName(i);
    }
    // A material reading each set by its index's own name holds no names, as one that reads no set does.
    if (std::ranges::any_of(std::views::iota(0u, uint32_t(b.Sets.size())), [&](uint32_t i) { return b.Sets[i] != UvSetName(i); })) r.emplace<MaterialUvSets>(b.Material, b.Sets);
    // A displacement shader is kept as the material's source, which displaces nothing.
    if (!b.Net.Displacement.empty()) b.Unmapped.push_back({.Name = "displacement", .Type = "displacementshader", .Text = b.Net.Displacement, .Connected = true});
    const auto &surface = b.Net.Nodes[b.Net.Surface];
    // The displacement is the material's own, so a source holding only it names no shader.
    const bool shader_inputs = std::ranges::any_of(b.Unmapped, [](const SourceInput &input) { return input.Name != "displacement"; });
    if (!b.Unmapped.empty()) r.emplace<MaterialSource>(b.Material, shader_inputs ? b.Lib.Declarations[surface.Declaration].Name : std::string{}, b.Unmapped);
    for (const auto &kept : b.Unmapped) action::Warn(r, std::format("Material '{}' has input '{}', which it does not compute", b.Net.Name, kept.Name));
    for (const auto &file : b.A.MissingFiles) action::Warn(r, std::format("Material '{}' reads the missing texture '{}', which reads as its default", b.Net.Name, file));
    for (const auto &space : b.Net.UnconvertedSpaces) action::Warn(r, std::format("Material '{}' reads color space '{}', which it reads as the working space", b.Net.Name, space));
    for (const auto &problem : b.Problems) action::Warn(r, std::format("Material '{}' {}", b.Net.Name, problem));
    return ImportedMaterial{b.Material, b.Sets, std::move(channels)};
}
} // namespace

std::expected<ImportedMaterial, std::string> ImportMaterial(state::Registry &r, usd::Prim material, MaterialImport &context) {
    auto path = usd::Path(material);
    if (const auto found = context.Materials.find(path); found != context.Materials.end()) return found->second;
    auto network = [&]() -> std::expected<ShadeNetwork, std::string> {
        if (const auto read = context.Networks.find(path); read != context.Networks.end()) return *read->second;
        return ReadNetwork(material, [](const std::string &) { return usd::Time{}; }, context.DocumentColorSpace);
    }();
    if (!network) return std::unexpected{std::move(network.error())};
    auto built = Build(r, context, material, std::move(*network));
    if (built) context.Materials.emplace(std::move(path), *built);
    return built;
}

std::expected<std::vector<ImportedMaterial>, std::string> ImportMaterialX(state::Registry &r, const std::filesystem::path &path) {
    const auto stage = usd::Open(path);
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
