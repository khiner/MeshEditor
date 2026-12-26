#pragma once

#include "materialx/Xml.h"

#include <array>
#include <filesystem>
#include <map>
#include <span>
#include <variant>

namespace mx {
enum class Type : uint8_t {
    Boolean,
    Integer,
    Float,
    Vector2,
    Vector3,
    Vector4,
    Color3,
    Color4,
    Matrix33,
    Matrix44,
    String,
    Filename,
    SurfaceShader,
    DisplacementShader,
    VolumeShader,
    LightShader,
    Material,
    Bsdf,
    Edf,
    Vdf,
    MultiOutput,
};
constexpr bool Distribution(Type type) { return type == Type::Bsdf || type == Type::Edf || type == Type::Vdf || type == Type::VolumeShader; }
std::string_view Name(Type);
// Return the 32-bit word count or zero for types without Metal values.
uint32_t Words(Type);
// Return an empty name for types without Metal values.
std::string_view MetalType(Type);

// Store components in file order, booleans as one word (0 or 1) and strings and filenames as text.
using Value = std::variant<std::vector<uint32_t>, std::string>;

struct Port {
    std::string Name;
    mx::Type Type;
    // Unspecified defaults are zero.
    Value Default;
    bool Uniform;
    std::vector<std::string> EnumNames;
    std::vector<Value> EnumValues;
    // An unconnected input reads this geometric property instead of `Default`.
    std::optional<uint32_t> DefaultGeomProp; // Index into Library::GeomProps
    std::string UiName, Doc, UiFolder, Unit;
    bool Advanced{};
    std::optional<Value> UiMin, UiMax, UiSoftMin, UiSoftMax;
};

struct Declaration {
    std::string Name, Node, NodeGroup, Doc, Version;
    std::vector<Port> Inputs, Outputs;
    bool Own; // Defined outside MaterialX's libraries, so other readers lack it
};

// Substitute input values for {{input}}.
struct InlineExpression {
    std::string Source;
    std::vector<uint32_t> Definitions; // Library::Definitions indices of math references and port operators.
};
// An implementation as a function taking the inputs in declaration order, then a reference for each output.
struct FunctionCall {
    std::string Function;
    std::vector<uint32_t> Definitions; // The function's overloads, as indices into Library::Definitions
};
// Native nodes can call a MaterialX function with overloads indexed by Definitions.
// Use OpImageSampler with V up and the top row first.
// Derivative calls pass each value parameter followed by its x and y neighbors.
struct Native {
    std::vector<uint32_t> Definitions{};
    std::string Function{};
};

struct NodeOutput {
    uint32_t Node, Output; // Node index in its graph and output index in the node's declaration
    bool operator==(const NodeOutput &) const = default;
};
struct InterfaceInput {
    uint32_t Input; // Input index in the graph's declaration
    bool operator==(const InterfaceInput &) const = default;
};
using Source = std::variant<Value, NodeOutput, InterfaceInput>;

// sRGB transfer with Rec. 709 primaries.
inline constexpr std::string_view SrgbTexture = "srgb_texture";
// Resolve Color Interop Forum names and MaterialX aliases, map non-color data to raw and preserve unknown names.
std::string SpaceName(std::string_view interop);
std::string_view ColorInteropName(std::string_view space);
std::span<const std::string_view> LinearRec709Spaces();
// Return linear Rec. 709 or no value for unsupported conversions, preserving working-space colors and raw data.
std::optional<std::array<float, 3>> ToLinearRec709(std::string_view space, std::array<float, 3>);
// Converts packed RGBA pixels in place, preserving alpha.
bool ToLinearRec709(std::string_view space, std::span<float> rgba);
struct GraphInput {
    uint32_t Input; // Input index in the node's declaration
    mx::Source Source;
    std::string ColorSpace{}; // Source space for filename inputs or empty for the working space.
    bool operator==(const GraphInput &) const = default;
};
struct GraphNode {
    std::string Name;
    uint32_t Declaration;
    std::vector<GraphInput> Inputs; // Omitted inputs use defaults.
    std::vector<GraphInput> Extensions{}; // ExtensionInputs indices omitted from MaterialX documents.
    bool operator==(const GraphNode &) const = default;
};
struct Graph {
    std::string Name;
    std::vector<GraphNode> Nodes;
    std::vector<Source> Outputs; // By declaration output index
    bool operator==(const Graph &) const = default;
};

using Implementation = std::variant<Native, InlineExpression, FunctionCall, Graph>;

// A top-level function, structure, constant or macro of a function file ported to Metal.
struct Definition {
    std::string Text;
    std::vector<uint32_t> Uses; // Dependencies by earlier Library::Definitions index.
};

struct Library {
    std::vector<Declaration> Declarations;
    std::vector<Implementation> Implementations; // By declaration index
    std::map<std::string, std::vector<uint32_t>, std::less<>> DeclarationsByNode; // In load order, after the node's default version
    std::map<std::string, uint32_t, std::less<>> DeclarationsByName;
    std::vector<GraphNode> GeomProps;
    std::vector<Definition> Definitions; // Math first, then files after includes in source order.
};

// Load library declarations, graphs and GLSL, rejecting missing implementations and competing graph definitions.
std::expected<Library, std::string> Load(std::span<const std::filesystem::path> folders);

// MaterialX's stdlib, cmlib, nprlib, pbrlib, bxdf and translation nodes with MeshEditor's own nodes, and any added folders, loaded on first use.
const Library &Libraries();
// Load the selected renderer entry points and their dependencies through the library's Metal translator.
std::vector<uint32_t> LoadShaderFunctions(Library &, const std::filesystem::path &libraries, std::span<const std::string_view> functions);
// Register extra folders before first use to load them after MeshEditor's nodes.
void AddLibraryFolder(std::filesystem::path);

struct TypedInput {
    std::string_view Name;
    mx::Type Type;
};
std::span<const uint32_t> NodeDeclarations(const Library &, std::string_view node);
// Return the MaterialX nodes that implement one of MeshEditor's own nodes, or null for other declarations.
const Graph *OwnGraph(const Library &, uint32_t declaration);
// Return the input index or input count when absent.
uint32_t PortOf(const Declaration &, std::string_view input);
// Match the specified type, multiple outputs for MultiOutput or any outputs when unspecified.
bool OutputsMatch(const Declaration &, std::optional<Type> output);
// Return the first declaration matching all supplied input names, input types and optional output type.
std::optional<uint32_t> FindDeclaration(const Library &, std::string_view node, std::span<const TypedInput> inputs, std::optional<Type> output = {});

// Surface shader inputs use literals or outputs of a single node graph.
struct SurfaceInput {
    std::string Name;
    mx::Type Type;
    std::variant<Value, uint32_t> Source; // A value, or the graph output of that index
    bool operator==(const SurfaceInput &) const = default;
};
struct MaterialDocument {
    std::string Name;
    std::string Shader{"ND_gltf_pbr_surfaceshader"}; // Empty without a surface
    mx::Graph Graph;
    std::vector<std::pair<std::string, Type>> Outputs;
    std::vector<SurfaceInput> Surface;
    std::vector<SurfaceInput> Displacement;
    std::optional<uint32_t> Volume{}; // The output that holds the volume shader
    std::vector<SurfaceInput> Extensions; // MaterialX omits these shader extension values.
    bool operator==(const MaterialDocument &) const = default;
};
// Additional named glTF properties outside gltf_pbr.
inline constexpr std::array GltfExtensionInputs{TypedInput{"diffuse_transmission", Type::Float}, TypedInput{"diffuse_transmission_color", Type::Color3}};
// Extra editable inputs for surface_unlit.
inline constexpr std::array UnlitExtensionInputs{
    TypedInput{"alpha_cutoff", Type::Float},
    TypedInput{"alpha_mode", Type::Integer},
    TypedInput{"alpha", Type::Float},
    TypedInput{"metallic", Type::Float},
    TypedInput{"roughness", Type::Float},
};
// Each sampler filter accepts nearest or linear, plus none for mip filtering, beyond image's single filtertype.
inline constexpr std::array ImageExtensionInputs{TypedInput{"magfilter", Type::String}, TypedInput{"minfilter", Type::String}, TypedInput{"mipfilter", Type::String}};
constexpr std::span<const TypedInput> ExtensionInputs(std::string_view node) {
    if (node == "gltf_pbr") return GltfExtensionInputs;
    if (node == "surface_unlit") return UnlitExtensionInputs;
    if (node == "image") return ImageExtensionInputs;
    return {};
}
// Write definitions before the material.
std::string WriteMaterial(const Library &, const MaterialDocument &, std::span<const xml::Element> definitions = {});
// Include custom declarations and their transitive graph definitions or fail for native implementations unavailable to other readers.
std::expected<std::vector<xml::Element>, std::string> OwnDefinitions(const Library &, std::span<const uint32_t> declarations);
} // namespace mx
