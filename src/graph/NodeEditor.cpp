#include "graph/NodeEditor.h"
#include "FileDialog.h"
#include "audio/AudioUi.h"
#include "graph/AudioGraphs.h"
#include "materialx/Surface.h"
#include "render/SurfaceFields.h"
#include "scene/Entity.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"

#include "action/Bone.h"
#include "action/Selection.h"
#include "action/Timeline.h"
#include "action/View.h"
#include "animation/Clips.h"
#include "armature/ArmatureComponents.h"
#include "graph/GeometryCache.h"
#include "graph/MaterialGraphs.h"
#include "graph/ModelResults.h"
#include "graph/NodeTheme.h"
#include "graph/NodeView.h"
#include "graph/OpNodes.h"
#include "metal/ImGuiTexture.h"
#include "ml/Models.h"
#include "render/ObjectGeometry.h"
#include "selection/SelectionComponents.h"
#include "timeline/TimelineUi.h"
#include "ui/InterfaceUi.h"
#include "ui/MaterialEdit.h"
#include "viewport/FrameState.h"
#include "viewport/MaterialPreview.h"
#include "viewport/ViewportConsumerFence.h"

#include <imgui_stdlib.h>
#include <imspinner.h>

#include <numeric>

namespace graph {
using namespace ImGui;
using numeric::uvec2;
using numeric::vec2;

namespace {
constexpr float WireStraightening{3.5f};
constexpr float MinZoom{.25f}, MaxZoom{3.f};
constexpr float TrackpadPoints{10.f}; // Trackpad points per scroll unit
constexpr float ZoomStep{1.1f}, TrackpadStepPoints{100.f}; // One wheel notch or 100 trackpad points per step.

constexpr const char *GroupNames[]{"Sources", "Operators", "Combine", "Attributes", "Math", "Generators", "Instances", "Volumes", "Audio", "Materials"};
static_assert(std::size(GroupNames) == size_t(KindGroup::Materials) + 1);
using C = NodeThemeColors;
constexpr vec4 C::*GroupColors[]{&C::SourcesTitle, &C::OperatorsTitle, &C::CombineTitle, &C::AttributesTitle, &C::MathTitle, &C::GeneratorsTitle, &C::InstancesTitle, &C::VolumesTitle, &C::AudioTitle};
// Only built-in subgraphs are in Materials, and a subgraph's node has the color of its own kind.
static_assert(std::size(GroupColors) == size_t(KindGroup::Materials) && !std::ranges::contains(KindSpecs, KindGroup::Materials, &KindSpec::Group));
constexpr auto KindTitles{[]<typename... Ks>(TypeList<Ks...>) { return std::array{field::TypeLabel<Ks>.c_str()...}; }(NodeKinds{})};
static_assert(!std::ranges::contains(KindSpecs, nullptr, &KindSpec::Help), "Every node kind needs a Help sentence.");

constexpr const char *FaultTexts[]{
    "The selection does not fit this operation.",
    "A parameter is invalid.",
    "An attribute input is missing or has the wrong type or domain.",
    "Loop requires triangular faces. Triangulate the input first.",
    "The result exceeds the geometry budget. Choose a lower subdivision level or a larger voxel size.",
    "An input mesh is not a closed surface.",
    "A region input leaves the first region's plane.",
    "The node produced no geometry.",
    "The node reads no mesh: the Object Info object has none, or the Instance input is unlinked.",
    "No declaration of this node takes its input types.",
    "The node's output is not a value.",
    "The node reads what its consumer's domain lacks.",
    "The node blurs a field of one set of texture coordinates, and its input reads more, so the node passes it unblurred.",
    "The node reads what several domains store, none of them its consumer's. Add a Convert Domain node to choose the domain it reads on.",
    "The output has no attribute type on its consumer's domain.",
    "The consumer reads more outputs than one evaluation writes.",
    "The field or the material's volume reads more than 16 grids.",
    "A consumer input does not take the output's type.",
    "This operation requires a polygon mesh. Use Curve to Mesh or Volume to Mesh first.",
    "This operation requires points. Use Mesh to Points first.",
    "The input has no grid of numbers with this name.",
    "The input has no level set with this name. Use Mesh to Volume first.",
    "The input has no grid of vectors with this name.",
    "The input has no elements of this domain. Volumes have the Voxel domain, and other geometry has the others.",
    "Volumes join only with volumes, and each grid needs its own name.",
    "No attribute of this name and type. The node outputs its default.",
    "The node's model is not installed, or it failed.",
};
static_assert(std::size(FaultTexts) == field::EnumCount<NodeFault>);
constexpr const char *ComputingText{"The node's model is computing its result."};
std::string FaultText(const state::Registry &a, state::Entity node, NodeFault fault) {
    const auto *op = a.try_get<const Op>(node);
    if (fault != NodeFault::NotFound || !op) return FaultTexts[uint8_t(fault)];
    const auto name = op->Texts.find("geomprop");
    return std::format("No attribute \"{}\" of this type. The node outputs its default.", name != op->Texts.end() ? name->second : std::string{});
}

constexpr const char *DataTypeNames[]{"Float", "2D Vector", "Vector", "4D Vector", "Color", "Color with Alpha", "3x3 Matrix", "4x4 Matrix", "Integer", "Boolean", "Geometry", "Instances", "Image", "Reference", "BSDF", "EDF", "VDF", "Volume", "String", "Audio", "Clip"};
static_assert(std::size(DataTypeNames) == field::EnumCount<DataType>);
const char *LabelOf(Socket socket) {
    if (socket.Name) return socket.Name;
    if (socket.Selection) return "Selection";
    if (socket.Types & NumericTypes) return socket.Varies ? "Attribute" : "Value";
    return DataTypeNames[std::countr_zero(socket.Types)];
}
constexpr vec4 C::*TypeColors[]{&C::FloatSocket, &C::MixedSocket, &C::VectorSocket, &C::Vector4Socket, &C::ColorSocket, &C::ColorSocket, &C::MatrixSocket, &C::MatrixSocket, &C::IntegerSocket, &C::BooleanSocket, &C::GeometrySocket, &C::InstancesSocket, &C::ImageSocket, &C::MixedSocket, &C::GeometrySocket, &C::ColorSocket, &C::VectorSocket, &C::VectorSocket, &C::StringSocket, &C::AudioSocket, &C::ClipSocket};
static_assert(std::size(TypeColors) == field::EnumCount<DataType>);
vec4 SocketColor(const C &colors, DataTypes types) { return std::has_single_bit(types) ? colors.*TypeColors[std::countr_zero(types)] : colors.MixedSocket; }

// Split MaterialX names at underscores, capitalize words and format dimensions as 3D.
std::string Presented(std::string_view name) {
    const auto digit = [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; };
    std::string text;
    bool start = true;
    for (size_t i = 0; i < name.size(); ++i) {
        const auto c = name[i];
        if (c == '_') {
            text += ' ';
            start = true;
        } else if (i > 0u && i + 2u == name.size() && digit(c) && !digit(name[i - 1u]) && name[i + 1u] == 'd') {
            text += std::format(" {}D", c);
            break;
        } else {
            text += start ? char(std::toupper(static_cast<unsigned char>(c))) : c;
            start = false;
        }
    }
    return text;
}
const char *TypeTitle(mx::Type type) {
    static const auto titles = [] {
        std::array<std::string, size_t(mx::Type::MultiOutput) + 1u> titles;
        for (size_t t = 0; t < titles.size(); ++t) titles[t] = Presented(mx::Name(mx::Type(t)));
        return titles;
    }();
    return titles[size_t(type)].c_str();
}

// Title overrides in MaterialX name order.
constexpr std::pair<std::string_view, std::string_view> OpTitles[]{
    {"absval", "Absolute"},
    {"acescg_to_lin_rec709", "ACEScg to Linear Rec. 709"},
    {"acos", "Arccosine"},
    {"adobergb_to_lin_rec709", "Adobe RGB to Linear Rec. 709"},
    {"asin", "Arcsine"},
    {"atan2", "Arctangent 2"},
    {"bitangent", "Surface Bitangent"},
    {"ceil", "Ceiling"},
    {"cellnoise2d", "Cell Noise 2D"},
    {"cellnoise3d", "Cell Noise 3D"},
    {"colorcorrect", "Color Correct"},
    {"combine2", "Combine 2"},
    {"combine3", "Combine 3"},
    {"combine4", "Combine 4"},
    {"convertdomain", "Convert Domain"},
    {"cos", "Cosine"},
    {"cosh", "Hyperbolic Cosine"},
    {"creatematrix", "Create Matrix"},
    {"crossproduct", "Cross Product"},
    {"degrees", "To Degrees"},
    {"disjointover", "Disjoint Over"},
    {"documentimage", "Document Image"},
    {"dotproduct", "Dot Product"},
    {"edgeloop", "Edge Loop"},
    {"edgering", "Edge Ring"},
    {"edit", "Edit Image"},
    {"elementindex", "Element Index"},
    {"exp", "Exponent"},
    {"facingratio", "Facing Ratio"},
    {"fract", "Fraction"},
    {"g18_rec709_to_lin_rec709", "Gamma 1.8 Rec. 709 to Linear Rec. 709"},
    {"g22_ap1_to_lin_rec709", "Gamma 2.2 AP1 to Linear Rec. 709"},
    {"g22_rec709_to_lin_rec709", "Gamma 2.2 Rec. 709 to Linear Rec. 709"},
    {"geomcolor", "Geometry Color"},
    {"geompropvalue", "Geometric Property"},
    {"geompropvalueuniform", "Uniform Geometric Property"},
    {"heighttonormal", "Height to Normal"},
    {"hextiledimage", "Hex Tiled Image"},
    {"hextilednormalmap", "Hex Tiled Normal Map"},
    {"hsvadjust", "HSV Adjust"},
    {"hsvtorgb", "HSV to RGB"},
    {"ifequal", "If Equal"},
    {"ifgreater", "If Greater"},
    {"ifgreatereq", "If Greater or Equal"},
    {"inversesqrt", "Inverse Square Root"},
    {"invertmatrix", "Invert Matrix"},
    {"latlongimage", "Lat-Long Image"},
    {"lin_adobergb_to_lin_rec709", "Linear Adobe RGB to Linear Rec. 709"},
    {"lin_displayp3_to_lin_rec709", "Linear Display P3 to Linear Rec. 709"},
    {"ln", "Natural Logarithm"},
    {"max", "Maximum"},
    {"min", "Minimum"},
    {"multiplyadd", "Multiply Add"},
    {"nearlyequal", "Nearly Equal"},
    {"normalmap", "Normal Map"},
    {"pingpong", "Ping-Pong"},
    {"planeside", "Plane Side"},
    {"premult", "Premultiply"},
    {"radians", "To Radians"},
    {"ramp4", "Ramp 4"},
    {"ramplr", "Ramp Left Right"},
    {"ramptb", "Ramp Top Bottom"},
    {"randomcolor", "Random Color"},
    {"randomfloat", "Random Float"},
    {"realpower", "Real Power"},
    {"rec709_display_to_lin_rec709", "Rec. 709 Display to Linear Rec. 709"},
    {"rgbtohsv", "RGB to HSV"},
    {"roundhalfup", "Round Half Up"},
    {"safeacos", "Safe Arccosine"},
    {"safeasin", "Safe Arcsine"},
    {"safedivide", "Safe Divide"},
    {"safemodulo", "Safe Modulo"},
    {"safenormalize", "Safe Normalize"},
    {"safepower", "Safe Power"},
    {"safesqrt", "Safe Square Root"},
    {"selection", "Selection Attribute"},
    {"separate2", "Separate 2"},
    {"separate3", "Separate 3"},
    {"separate4", "Separate 4"},
    {"sin", "Sine"},
    {"sinh", "Hyperbolic Sine"},
    {"smoothmax", "Smooth Maximum"},
    {"smoothmin", "Smooth Minimum"},
    {"smoothstep", "Smooth Step"},
    {"splitlr", "Split Left Right"},
    {"splittb", "Split Top Bottom"},
    {"sqrt", "Square Root"},
    {"srgb_displayp3_to_lin_rec709", "sRGB Display P3 to Linear Rec. 709"},
    {"srgb_texture_to_lin_rec709", "sRGB Texture to Linear Rec. 709"},
    {"surface_unlit", "Unlit Surface"},
    {"surfacematerial", "Surface Material"},
    {"tan", "Tangent"},
    {"tangent", "Surface Tangent"},
    {"tanh", "Hyperbolic Tangent"},
    {"texcoord", "Texture Coordinate"},
    {"tiledcircles", "Tiled Circles"},
    {"tiledcloverleafs", "Tiled Cloverleafs"},
    {"tiledhexagons", "Tiled Hexagons"},
    {"tiledimage", "Tiled Image"},
    {"transformmatrix", "Transform Matrix"},
    {"transformnormal", "Transform Normal"},
    {"transformpoint", "Transform Point"},
    {"transformvector", "Transform Vector"},
    {"trianglewave", "Triangle Wave"},
    {"triplanarprojection", "Triplanar Projection"},
    {"truncatedmodulo", "Truncated Modulo"},
    {"unifiednoise2d", "Unified Noise 2D"},
    {"unifiednoise3d", "Unified Noise 3D"},
    {"unpremult", "Unpremultiply"},
    {"viewdirection", "View Direction"},
    {"volumematerial", "Volume Material"},
    {"worleynoise2d", "Worley Noise 2D"},
    {"worleynoise3d", "Worley Noise 3D"},
    {"xor", "Exclusive Or"},
};
static_assert(std::ranges::is_sorted(OpTitles, {}, &std::pair<std::string_view, std::string_view>::first));

struct OpEntry {
    std::string_view Node;
    std::string Title; // Prefer explicit OpTitles entries
    std::vector<std::string> Labels;
    std::vector<std::string> TextLabels;
    uint32_t Group{NoNode}; // NoNode excludes the op from geometry graphs
};
struct OpGroup {
    std::string Title;
    std::vector<uint32_t> Ops; // In title order
};
struct OpCatalog {
    std::vector<OpEntry> Ops; // In node name order
    std::vector<OpGroup> Groups; // In title order
};
const mx::Port *FindPort(const mx::Declaration &declaration, std::string_view name, bool input) {
    const auto &ports = input ? declaration.Inputs : declaration.Outputs;
    const auto port = std::ranges::find(ports, name, &mx::Port::Name);
    return port == ports.end() ? nullptr : &*port;
}
const OpCatalog &Ops() {
    static const auto catalog = [] {
        const auto &lib = mx::Libraries();
        // Prefer the first UI name to the declaration name.
        const auto label = [&](std::span<const uint32_t> declarations, std::string_view name, bool input) {
            for (const auto d : declarations) {
                if (const auto *port = FindPort(lib.Declarations[d], name, input); port && !port->UiName.empty()) return port->UiName;
            }
            return Presented(name);
        };
        OpCatalog catalog;
        for (const auto &[node, declarations] : lib.DeclarationsByNode) {
            const auto made = MakeOp(node);
            if (!made) continue;
            const auto *definition = DefinitionOf(made->Node);
            const auto titled = std::ranges::lower_bound(OpTitles, std::string_view{node}, {}, &std::pair<std::string_view, std::string_view>::first);
            OpEntry entry{.Node = node, .Title = titled != std::ranges::end(OpTitles) && titled->first == node ? std::string{titled->second} : Presented(node)};
            for (uint16_t s = 0; s < definition->Sockets.size(); ++s) {
                // Present MaterialX filenames as image inputs.
                auto text = label(declarations, definition->Sockets[s].Name, s < definition->Inputs);
                entry.Labels.push_back(definition->Sockets[s].Types == TypeBit(DataType::Image) && text == "Filename" ? std::string{"Image"} : std::move(text));
            }
            for (const auto &text : definition->Texts) entry.TextLabels.push_back(label(declarations, text.first, true));
            if (definition->Domains) {
                const auto group = Presented(lib.Declarations[declarations.front()].NodeGroup);
                auto found = std::ranges::find(catalog.Groups, group, &OpGroup::Title);
                if (found == catalog.Groups.end()) found = catalog.Groups.insert(found, {group, {}});
                found->Ops.push_back(uint32_t(catalog.Ops.size()));
            }
            catalog.Ops.push_back(std::move(entry));
        }
        std::ranges::sort(catalog.Groups, {}, &OpGroup::Title);
        for (uint32_t g = 0; g < catalog.Groups.size(); ++g) {
            auto &ops = catalog.Groups[g].Ops;
            std::ranges::sort(ops, {}, [&](uint32_t op) -> const std::string & { return catalog.Ops[op].Title; });
            for (const auto op : ops) catalog.Ops[op].Group = g;
        }
        return catalog;
    }();
    return catalog;
}
const OpEntry *FindOp(std::string_view node) {
    const auto &ops = Ops().Ops;
    const auto found = std::ranges::lower_bound(ops, node, {}, &OpEntry::Node);
    return found != ops.end() && found->Node == node ? &*found : nullptr;
}
// Prefer the resolved declaration and fall back to the first declaration containing the port.
const mx::Port *DeclaredPort(std::string_view node, std::optional<uint32_t> declaration, std::string_view name, bool input) {
    if (node == "UsdUVTexture" && name == "sourceColorSpace") {
        static const mx::Port color{.Name = "sourceColorSpace", .Type = mx::Type::String, .Default = std::string{"auto"}, .Uniform = true, .EnumNames = {"auto", "raw", "sRGB"}, .Doc = "Decode RGB as sRGB, leave values raw, or detect the encoding from the image."};
        return &color;
    }
    const auto &lib = mx::Libraries();
    if (const auto *port = declaration ? FindPort(lib.Declarations[*declaration], name, input) : nullptr) return port;
    for (const auto d : mx::NodeDeclarations(lib, node))
        if (const auto *port = FindPort(lib.Declarations[d], name, input)) return port;
    return nullptr;
}
// Use the first available documentation if the resolved declaration lacks it.
const char *OpDoc(std::string_view node, std::optional<uint32_t> declaration) {
    const auto &lib = mx::Libraries();
    if (declaration && !lib.Declarations[*declaration].Doc.empty()) return lib.Declarations[*declaration].Doc.c_str();
    for (const auto d : mx::NodeDeclarations(lib, node))
        if (!lib.Declarations[d].Doc.empty()) return lib.Declarations[d].Doc.c_str();
    return nullptr;
}

const char *SocketTypeText(Socket socket) {
    const bool input = socket.Direction == SocketDirection::In;
    static std::unordered_map<DataTypes, std::string> texts[2];
    auto &text = texts[input][socket.Types];
    if (!text.empty()) return text.c_str();
    text = input ? "Input, " : "Output, ";
    if (socket.Types == NumericTypes) {
        text += "any type";
        return text.c_str();
    }
    for (uint32_t types = socket.Types; types != 0u;) {
        text += DataTypeNames[std::countr_zero(types)];
        types &= types - 1u;
        if (types != 0u) text += std::has_single_bit(types) ? " or " : ", ";
    }
    return text.c_str();
}

template<typename K> constexpr const char *FieldHelp(Socket socket) {
    const char *help{};
    if constexpr (Parameterized<K>) {
        field::ForEachIndex<K>([&]<size_t I> {
            if (socket.Field != I) return;
            using F = field::At<K, I>::Field;
            help = Spec<K, I>.Help;
            if constexpr (field::Walkable<F>) field::ForEachIndex<F>([&]<size_t J> { if (socket.Member == J) help = NestedSpec<K, I, J>.Help; });
        });
    }
    return help;
}
constexpr auto SocketHelps{[]<typename... Ks>(TypeList<Ks...>) {
    std::array<const char *, Sockets.size()> helps{};
    (std::ranges::transform(detail::SocketsOf<Ks>(), helps.begin() + SocketFirst[KindOf<Ks>], FieldHelp<Ks>), ...);
    return helps;
}(NodeKinds{})};

ImVec2 Im(vec2 v) { return {v.x, v.y}; }
using ui::U32;
void DrawSocket(ImDrawList &draw, const NodeTheme &theme, ImVec2 at, float radius, float multi_half, Socket socket, vec4 color, bool hovered) {
    const auto fill = U32(color), outline = U32(hovered ? theme.Colors.Hovered : theme.Colors.Outline);
    if (socket.Multi) {
        const ImVec2 half{radius * .8f, multi_half};
        draw.AddRectFilled(at - half, at + half, fill, half.x);
        draw.AddRect(at - half, at + half, outline, half.x, 0, theme.Sizes.OutlineWidth);
        return;
    }
    if (socket.Varies) {
        const float r = radius * 1.2f;
        draw.AddQuadFilled({at.x, at.y - r}, {at.x + r, at.y}, {at.x, at.y + r}, {at.x - r, at.y}, fill);
        draw.AddQuad({at.x, at.y - r}, {at.x + r, at.y}, {at.x, at.y + r}, {at.x - r, at.y}, outline, theme.Sizes.OutlineWidth);
        return;
    }
    draw.AddCircleFilled(at, radius, fill);
    draw.AddCircle(at, radius, outline, 0, theme.Sizes.OutlineWidth);
}

// Center input and output sockets in the left and right cells below the title.
// Collapsed tray sockets share a row and expanded sockets use separate rows.
constexpr float MultiHalf{.38f}, MultiSpacing{.22f}; // Multi-input half height and maximum link spacing in cells.
constexpr float CanvasMargin{.5f}; // Margin before cell zero on both axes.

// A grid cell's side in canvas points.
float CellOf(const NodeTheme &theme) { return theme.Sizes.Cell.FollowFrameHeight ? GetFrameHeight() : theme.Sizes.Cell.Points; }
uint32_t CellsOf(float cell, float points) { return std::max(1u, uint32_t(std::ceil(points / cell))); }

const char *OperationTitle(const state::Registry &r, state::Entity node, uint16_t kind) {
    if (kind == KindOf<Op>) return FindOp(r.get<const Op>(node).Node)->Title.c_str();
    const char *title = KindTitles[kind];
    VisitKind(kind, [&]<typename K> {
        if constexpr (requires { &K::Operation; }) {
            using Operation = decltype(K::Operation);
            const auto operation = size_t(std::ranges::find(field::EnumValues<Operation>, r.get<const K>(node).Operation) - field::EnumValues<Operation>.begin());
            static const auto titles = [] {
                std::vector<std::string> titles;
                for (const auto *label : field::EnumLabels<Operation>) titles.push_back(std::string{field::TypeLabel<K>.c_str()} + " " + label);
                return titles;
            }();
            title = titles[operation].c_str();
        }
    });
    return title;
}
const char *LabelOf(const NodeView &view, uint32_t node, uint16_t socket) { return view.Labels[view.SocketFirst[node] + socket].c_str(); }
// Resolve socket types against the occurrence at `path` in the root plan.
void ResolveOps(const state::Registry &r, NodeView &view, std::span<const state::Entity> path, const CookPlan &source) {
    const auto &a = AuthoredOf(r, view);
    view.Declarations.assign(view.Nodes.size(), std::nullopt);
    view.ShownTypes.assign_range(view.Sockets | std::views::transform([](Socket socket) { return DataTypes(socket.Types & ~socket.Converts); }));
    if (std::ranges::none_of(view.Nodes, [](const EditorNode &node) { return node.Kind == KindOf<Op>; })) return;
    const auto &lib = mx::Libraries();
    const auto layout = LayoutOf(r, source);
    for (uint32_t n = 0; n < view.Nodes.size(); ++n) {
        if (view.Nodes[n].Kind != KindOf<Op>) continue;
        const auto entity = view.Nodes[n].Item;
        const auto &op = a.get<const Op>(entity);
        NodePath occurrence{path.begin(), path.end()};
        occurrence.push_back(entity);
        const auto at = IndexOf(source, occurrence);
        const auto declaration = at == NoNode ? std::nullopt : layout.Nodes[at].Declaration;
        view.Declarations[n] = declaration;
        const auto sockets = NodeSockets(view, n);
        for (uint16_t s = 0; s < sockets.size(); ++s) {
            const std::string_view name{sockets[s].Name};
            const bool input = sockets[s].Direction == SocketDirection::In;
            const auto type = [&]() -> std::optional<mx::Type> {
                if (const auto *port = declaration ? FindPort(lib.Declarations[*declaration], name, input) : nullptr) return port->Type;
                const auto literal = input ? op.Literals.find(name) : op.Literals.end();
                return literal == op.Literals.end() ? std::nullopt : std::optional{literal->second};
            }();
            if (const auto data = type ? DataTypeOf(*type) : std::nullopt) view.ShownTypes[view.SocketFirst[n] + s] = TypeBit(*data);
        }
    }
}
// Resolve ops in the root graph and include usage counts for shared subgraphs.
NodeView GeometryPage(const state::Registry &r, const UseCounts &uses, state::Entity root, std::span<const state::Entity> path) {
    const auto &a = RegistryAt(r, path);
    const auto *graph = r.try_get<const GeometryGraph>(root);
    // Mark the displayed occurrence or its enclosing node.
    const auto shown = graph ? DisplayedPath(*graph) : NodePath{};
    const bool below = shown.size() > path.size() && std::ranges::equal(path, std::span{shown}.first(path.size()));
    auto view = ProjectGraph(a, path.empty() ? root : SubgraphOf(r, path.back()).Entity, below ? std::span{shown}.subspan(path.size()) : std::span<const state::Entity>{});
    for (uint32_t n = 0; n < view.Nodes.size(); ++n) {
        auto &[entity, title, type_title, kind] = view.Nodes[n];
        title = kind != KindOf<SubgraphNode> || a.all_of<SubgraphNode>(entity) ? NodeTitle(a, entity) :
            SlotsOf(view, n) > 0u                                              ? std::string{"Subgraph Output"} :
                                                                                 std::string{"Subgraph Input"};
        if (const auto *use = a.try_get<const SubgraphNode>(entity)) {
            if (const auto count = UseCount(uses, use->SubgraphId); count > 1u) title += std::format(" ({} uses)", count);
        }
        type_title = KindTitles[kind];
        const auto *op = kind == KindOf<Op> ? FindOp(a.get<const Op>(entity).Node) : nullptr;
        const auto sockets = NodeSockets(view, n);
        for (uint16_t s = 0; s < sockets.size(); ++s) {
            if (kind == KindOf<Surface> && s < detail::BsdfSocket) {
                const auto model = GetMaterials(r)[MaterialIndexOf(r, root)].Model;
                const auto *port = SurfacePort(model, PbrInput(s));
                if (!port && !LinksInto(view, n, s)) {
                    view.Labels.emplace_back();
                    continue;
                }
                if (port && !port->UiName.empty()) {
                    view.Labels.push_back(port->UiName);
                    continue;
                }
            }
            view.Labels.emplace_back(op ? op->Labels[s] : LabelOf(sockets[s]));
        }
    }
    const auto *compiled = r.try_get<const CookPlan>(root);
    ResolveOps(r, view, path, compiled ? *compiled : Compile(r, root));
    return view;
}
uint32_t ActiveIndex(const state::Registry &r, const NodeView &view) {
    if (view.Authored) return NodeOf(view, ActiveNodeOf(*view.Authored, view.Graph));
    // Bone pages use the active bone.
    if (const auto bone = NodeOf(view, FindActiveBone(r)); bone != NoNode) return bone;
    return NodeOf(view, FindActiveNode(r));
}
// Use graph selection for geometry and entity tags elsewhere.
bool Selected(const state::Registry &r, const NodeView &view, uint32_t node) {
    const auto entity = view.Nodes[node].Item;
    if (!view.Authored) return r.any_of<::Selected, BoneSelection>(entity);
    const auto *selection = view.Authored->try_get<const GraphActive>(view.Graph);
    return selection && selection->Contains(entity);
}
std::vector<state::Entity> ItemsOf(const NodeView &view, std::span<const uint32_t> indices) {
    std::vector<state::Entity> items;
    items.reserve(indices.size());
    for (const auto n : indices) items.push_back(view.Nodes[n].Item);
    SortUnique(items);
    return items;
}

bool IsLinked(const NodeView &view, uint32_t node, uint16_t socket) { return view.Wires[view.InputFirst[node] + socket].FromNode != NoNode; }
std::vector<Socket> LinkedParameters(const NodeView &view, uint32_t node) {
    const auto [first, end] = ParameterRange(view.Nodes[node].Kind);
    std::vector<Socket> linked;
    for (auto s = first; s < end; ++s) {
        if (IsLinked(view, node, s)) linked.push_back(NodeSockets(view, node)[s]);
    }
    return linked;
}

constexpr const char *UnlinkedTray{"Parameters"};
// Show linked socket labels on the closed tray.
std::string TrayLinks(const NodeView &view, uint32_t node) {
    std::string label;
    for (uint16_t s = 0u; s < InputsOf(view, node); ++s) {
        if (InTray(view, node, s) && IsLinked(view, node, s)) label += std::string{label.empty() ? "" : ", "} + LabelOf(view, node, s);
    }
    return label;
}

// Shown is the shared row after regular inputs when the tray is closed.
struct InputRows {
    std::vector<uint16_t> Closed, Open;
    uint16_t Shown{}, Tray{};
    uint16_t ClosedCount() const { return Shown + uint16_t(Tray > 0u); }
    uint16_t OpenCount() const { return Shown + Tray; }
};
bool VisibleSocket(const NodeView &view, uint32_t node, uint16_t socket) {
    return view.Nodes[node].Kind != KindOf<Surface> || *LabelOf(view, node, socket);
}
InputRows RowsOf(uint16_t inputs, auto &&in_tray, auto &&visible) {
    InputRows rows{std::vector<uint16_t>(inputs), std::vector<uint16_t>(inputs)};
    for (uint16_t s = 0u; s < inputs; ++s) {
        if (!visible(s)) rows.Closed[s] = rows.Open[s] = UINT16_MAX;
        else if (!in_tray(s)) rows.Closed[s] = rows.Open[s] = rows.Shown++;
    }
    for (uint16_t s = 0u; s < inputs; ++s) {
        if (!visible(s) || !in_tray(s)) continue;
        rows.Closed[s] = rows.Shown;
        rows.Open[s] = rows.Shown + rows.Tray++;
    }
    return rows;
}

struct Box {
    uint32_t X, Y;
    uint16_t W, H;
    bool In, Out;
};
// Size closed boxes for expanded labels and truncate labels beyond MaxLabelCells with an ellipsis.
Box BoxOf(const NodeTheme &theme, float cell, const char *title, std::span<const Socket> sockets, const InputRows &rows, const char *tray, auto &&label) {
    const auto inputs = uint16_t(rows.Closed.size());
    const uint32_t outputs = uint32_t(sockets.size()) - inputs;
    const auto text_cells = [&](const char *text, float indent) {
        return std::min(CellsOf(cell, (theme.Sizes.Margin + theme.Sizes.LabelSpacing) * 2.f + indent + CalcTextSize(text).x), uint32_t(theme.Sizes.MaxLabelCells));
    };
    const auto label_cells = [&](uint16_t s) { return text_cells(label(s), s < inputs && rows.Open[s] >= rows.Shown ? theme.Sizes.ParameterIndent : 0.f); };
    std::vector<uint32_t> left(std::max<uint32_t>(rows.OpenCount(), outputs));
    for (uint16_t s = 0u; s < inputs; ++s)
        if (rows.Open[s] != UINT16_MAX) left[rows.Open[s]] = label_cells(s);
    if (rows.Tray > 0u) left[rows.Shown] = std::max(left[rows.Shown], text_cells(tray, 0.f));
    const bool in = rows.ClosedCount() > 0u, out = outputs > 0u;
    uint32_t width = CellsOf(cell, CalcTextSize(title).x + (theme.Sizes.Margin + theme.Sizes.TitlePadding) * 2.f);
    for (uint32_t row = 0u; row < left.size(); ++row) width = std::max(width, uint32_t(in) + left[row] + (row < outputs ? label_cells(uint16_t(inputs + row)) : 0u) + uint32_t(out));
    return {0, 0, uint16_t(width), uint16_t(1u + std::max({uint32_t(rows.ClosedCount()), outputs, 1u})), in, out};
}
bool Overlap(const Box &a, const Box &b) { return a.X < b.X + b.W && b.X < a.X + a.W && a.Y < b.Y + b.H && b.Y < a.Y + a.H; }
// Index spans by first row in the smallest level with cells at least as tall as the span.
// A query needs only overlapping cells and their immediate predecessor.
constexpr uint32_t RowCell{8u};
struct RowIndex {
    struct Span {
        uint32_t Top{1u}, Bottom{0u}, Next{NoNode}, Prev{NoNode};
    };
    std::vector<Span> Spans; // By id
    std::unordered_map<uint64_t, uint32_t> First; // First span per occupied cell
    uint32_t Levels{};
};
uint32_t LevelOf(uint32_t top, uint32_t bottom) { return uint32_t(std::bit_width((bottom - top) / RowCell)); }
uint64_t CellOf(uint32_t level, uint32_t row) { return uint64_t(level) << 32u | row / (uint64_t(RowCell) << level); }
void RemoveRows(RowIndex &index, uint32_t id) {
    if (id >= index.Spans.size() || index.Spans[id].Top > index.Spans[id].Bottom) return;
    const auto span = std::exchange(index.Spans[id], {});
    if (span.Next != NoNode) index.Spans[span.Next].Prev = span.Prev;
    if (span.Prev != NoNode) index.Spans[span.Prev].Next = span.Next;
    else if (span.Next != NoNode) index.First[CellOf(LevelOf(span.Top, span.Bottom), span.Top)] = span.Next;
    else index.First.erase(CellOf(LevelOf(span.Top, span.Bottom), span.Top));
}
void SetRows(RowIndex &index, uint32_t id, uint32_t top, uint32_t bottom) {
    RemoveRows(index, id);
    const auto level = LevelOf(top, bottom);
    index.Levels = std::max(index.Levels, level + 1u);
    if (index.Spans.size() <= id) index.Spans.resize(id + 1u);
    const auto [first, empty] = index.First.try_emplace(CellOf(level, top), id);
    const auto next = empty ? NoNode : std::exchange(first->second, id);
    if (next != NoNode) index.Spans[next].Prev = id;
    index.Spans[id] = {top, bottom, next, NoNode};
}
void SetRows(RowIndex &index, uint32_t node, const Box &box) { SetRows(index, node, box.Y, box.Y + box.H - 1u); }
// Visit each intersecting span once.
void ForEachIn(const RowIndex &index, uint32_t top, uint32_t bottom, auto &&f) {
    for (uint32_t level = 0u; level < index.Levels; ++level) {
        const auto first = CellOf(level, top), last = CellOf(level, bottom);
        for (auto cell = first - uint64_t(uint32_t(first) > 0u); cell <= last; ++cell) {
            const auto at = index.First.find(cell);
            for (auto id = at == index.First.end() ? NoNode : at->second; id != NoNode; id = index.Spans[id].Next) {
                if (index.Spans[id].Top <= bottom && index.Spans[id].Bottom >= top) f(id);
            }
        }
    }
}

bool Fits(std::span<const Box> boxes, const RowIndex &index, std::span<const uint32_t> group, int64_t dx, int64_t dy, auto &&counts) {
    for (const auto m : group) {
        auto box = boxes[m];
        const int64_t x = int64_t(box.X) + dx, y = int64_t(box.Y) + dy;
        if (x < 0 || y < 0) return false;
        box.X = uint32_t(x);
        box.Y = uint32_t(y);
        bool clear = true;
        ForEachIn(index, box.Y, box.Y + box.H - 1u, [&](uint32_t n) { clear = clear && (!counts(n) || !Overlap(box, boxes[n])); });
        if (!clear) return false;
    }
    return true;
}
constexpr int64_t PlaceReach{64}; // Maximum search radius in cells
// Use the nearest free offset within PlaceReach or place the group to the right of all relevant boxes.
std::pair<int64_t, int64_t> Place(std::span<const Box> boxes, const RowIndex &index, std::span<const uint32_t> group, int64_t dx, int64_t dy, auto &&counts) {
    for (int64_t ring = 0; ring <= PlaceReach; ++ring) {
        for (int64_t i = -ring; i <= ring; ++i) {
            for (int64_t j = -ring; j <= ring; ++j) {
                if ((std::abs(i) == ring || std::abs(j) == ring) && Fits(boxes, index, group, dx + i, dy + j, counts)) return {dx + i, dy + j};
            }
        }
    }
    int64_t right = 0, left = INT64_MAX, top = INT64_MAX;
    for (uint32_t n = 0u; n < boxes.size(); ++n) {
        if (counts(n)) right = std::max(right, int64_t(boxes[n].X) + boxes[n].W);
    }
    for (const auto m : group) {
        left = std::min(left, int64_t(boxes[m].X));
        top = std::min(top, int64_t(boxes[m].Y));
    }
    return {right - left, std::max(dy, -top)};
}
struct LaneLayout {
    struct Return {
        uint32_t After{NoNode}, Row{NoNode}; // Free column and row for a leftward link, or NoNode
    };
    std::vector<Box> Cells; // Lane row spanning the column
    std::vector<uint32_t> SlotFirst, Crossed; // Half-open range in Crossed given by consecutive SlotFirst offsets
    std::vector<Return> Returns; // By slot
};
// Stack connected components in node order with one free row between them.
// Place nodes left of their first reader and then right of their rightmost input, leaving a column between stacks.
// Traverse inputs in slot order from the last node and share each output's lane across links in the same column.
// Reserve the row below each component for links that close cycles.
LaneLayout AutoLayout(const NodeView &view, std::span<Box> boxes) {
    const auto count = uint32_t(boxes.size());
    const auto &wires = view.Wires;
    const auto &slot_first = view.InputFirst;
    std::vector<std::vector<uint32_t>> inputs(count), readers(count);
    std::vector<uint32_t> island(count);
    std::ranges::iota(island, 0u);
    const auto island_of = [&](uint32_t n) {
        while (island[n] != n) n = island[n] = island[island[n]];
        return n;
    };
    const auto connect = [&](uint32_t from, uint32_t to) {
        if (from == NoNode || from == to) return;
        inputs[to].push_back(from);
        readers[from].push_back(to);
        const auto [first, second] = std::minmax({island_of(from), island_of(to)});
        island[second] = first;
    };
    for (uint32_t n = 0u; n < count; ++n) {
        for (auto slot = slot_first[n]; slot < slot_first[n + 1u]; ++slot) connect(wires[slot].FromNode, n);
    }
    // Ignore back edges to open nodes when assigning columns.
    constexpr uint32_t Open{NoNode - 1u};
    std::vector<uint32_t> order, finished(count, NoNode);
    std::vector<int32_t> column(count);
    const auto finish = [&](this const auto &self, uint32_t n) -> void {
        if (finished[n] != NoNode) return;
        finished[n] = Open;
        for (const auto reader : readers[n]) {
            self(reader);
            if (finished[reader] != Open) column[n] = std::min(column[n], column[reader] - 1);
        }
        finished[n] = uint32_t(order.size());
        order.push_back(n);
    };
    for (uint32_t n = 0u; n < count; ++n) finish(n);
    for (const auto n : order | std::views::reverse) {
        int32_t right = INT32_MIN;
        for (const auto input : inputs[n]) {
            if (finished[input] > finished[n]) right = std::max(right, column[input]);
        }
        if (right != INT32_MIN) column[n] = right + 1;
    }
    // Place input and output boundaries outside the component's other columns.
    const auto boundary = [&](uint32_t n) { return view.Authored && view.Nodes[n].Item == view.Graph; };
    std::vector<int32_t> first(count, INT32_MAX), last(count, INT32_MIN);
    for (uint32_t n = 0u; n < count; ++n) {
        if (boundary(n)) continue;
        first[island_of(n)] = std::min(first[island_of(n)], column[n]);
        last[island_of(n)] = std::max(last[island_of(n)], column[n]);
    }
    for (uint32_t n = 0u; n < count; ++n) {
        if (boundary(n) && first[island_of(n)] <= last[island_of(n)]) column[n] = OutputBoundary(view, n) ? last[island_of(n)] + 1 : first[island_of(n)] - 1;
    }
    // Forward links finish at their reader first.
    LaneLayout lanes;
    lanes.SlotFirst.assign(wires.size() + 1u, 0u);
    for (uint32_t n = 0u; n < count; ++n) {
        for (auto slot = slot_first[n]; slot < slot_first[n + 1u]; ++slot) {
            const auto from = wires[slot].FromNode;
            lanes.SlotFirst[slot + 1u] = from != NoNode && from != n && finished[from] > finished[n] ? uint32_t(column[n] - column[from] - 1) : 0u;
        }
    }
    for (uint32_t slot = 0u; slot < wires.size(); ++slot) lanes.SlotFirst[slot + 1u] += lanes.SlotFirst[slot];
    lanes.Crossed.resize(lanes.SlotFirst.back());
    std::vector<std::tuple<uint32_t, int32_t, uint32_t>> lane_places;
    std::map<std::tuple<uint32_t, uint16_t, int32_t>, uint32_t> lane_of;
    std::vector<uint32_t> walked(count, NoNode);
    uint32_t reached = 0u;
    const auto walk = [&](this const auto &self, uint32_t n) -> void {
        if (walked[n] != NoNode) return;
        walked[n] = reached++;
        for (auto slot = slot_first[n]; slot < slot_first[n + 1u]; ++slot) {
            const auto [from, socket] = wires[slot];
            if (from == NoNode || from == n) continue;
            const auto at = reached++;
            for (auto i = lanes.SlotFirst[slot]; i < lanes.SlotFirst[slot + 1u]; ++i) {
                const auto lane_column = column[from] + 1 + int32_t(i - lanes.SlotFirst[slot]);
                const auto [lane, added] = lane_of.try_emplace({from, socket, lane_column}, uint32_t(lane_places.size()));
                if (added) lane_places.emplace_back(island_of(from), lane_column, at);
                lanes.Crossed[i] = lane->second;
            }
            self(from);
        }
    };
    for (const auto n : order) walk(n);
    lanes.Cells.assign(lane_places.size(), {0u, 0u, 0u, 1u, false, false});
    // Lane indices follow node indices.
    std::vector<uint32_t> sorted(count + lane_places.size());
    std::ranges::iota(sorted, 0u);
    const auto place = [&](uint32_t i) { return i < count ? std::tuple{island_of(i), column[i], walked[i]} : lane_places[i - count]; };
    std::ranges::sort(sorted, {}, place);
    const auto box = [&](uint32_t i) -> Box & { return i < count ? boxes[i] : lanes.Cells[i - count]; };
    std::vector<uint32_t> right(count), below(count);
    uint32_t top = 0u;
    for (const auto items : sorted | std::views::chunk_by([&](uint32_t a, uint32_t b) { return std::get<0>(place(a)) == std::get<0>(place(b)); })) {
        uint32_t left = 0u, bottom = top;
        for (const auto stacked : items | std::views::chunk_by([&](uint32_t a, uint32_t b) { return std::get<1>(place(a)) == std::get<1>(place(b)); })) {
            uint32_t width = 0u, y = top;
            for (const auto i : stacked) {
                box(i).X = left;
                box(i).Y = y;
                y += box(i).H;
                width = std::max(width, uint32_t(box(i).W));
            }
            for (const auto i : stacked) {
                if (i >= count) lanes.Cells[i - count].W = uint16_t(width);
                else right[i] = left + width;
            }
            left += width + 1u;
            bottom = std::max(bottom, y);
        }
        below[std::get<0>(place(items.front()))] = bottom;
        top = bottom + 1u;
    }
    lanes.Returns.assign(wires.size(), {});
    for (uint32_t n = 0u; n < count; ++n) {
        for (auto slot = slot_first[n]; slot < slot_first[n + 1u]; ++slot) {
            const auto from = wires[slot].FromNode;
            if (from != NoNode && from != n && finished[from] <= finished[n]) lanes.Returns[slot] = {right[from], below[island_of(from)]};
        }
    }
    return lanes;
}
} // namespace

std::string NodeTitle(const state::Registry &r, state::Entity node) {
    const auto kind = r.get<const GraphNode>(node).Kind;
    return kind == KindOf<SubgraphNode> ? SubgraphNodeName(r, node) : std::string{OperationTitle(r, node, kind)};
}
std::vector<SocketTitle> SocketTitles(const state::Registry &r, state::Entity node) {
    std::vector<SocketTitle> titles;
    if (const auto *interface = InterfaceOf(r, node)) {
        for (const auto &port : interface->Ports) titles.push_back({port.Id, port.Name});
        return titles;
    }
    const auto *graph_node = r.try_get<const GraphNode>(node);
    if (!graph_node) return titles;
    const auto *op = graph_node->Kind == KindOf<Op> ? FindOp(r.get<const Op>(node).Node) : nullptr;
    const auto sockets = SocketsOf(r, node);
    for (uint16_t s = 0; s < sockets.size(); ++s) titles.push_back({s, op && s < op->Labels.size() ? op->Labels[s] : std::string{LabelOf(sockets[s])}});
    return titles;
}

// Rebuild views on epoch, page or graph revision changes and remeasure on view or theme changes.
// Reindex boxes and wires after measurement or manual placement changes.
struct NodePage {
    uint64_t Epoch{};
    state::Entity Root{state::Null}; // Root graph of Path
    std::vector<state::Entity> Path; // Enclosing subgraph nodes, outermost first
    state::Entity Mesh{state::Null}; // Null without a mesh occurrence
    uint64_t Revision{UINT64_MAX}, GraphRevision{UINT64_MAX};
    NodeView View;
    bool Rebuilt{};
    std::vector<InputRows> Rows;
    struct Measured {
        state::Entity Item;
        uint64_t Text;
        Box Size;
    };
    std::vector<Measured> Sizes;
    NodeThemeSizes Theme;
    float Cell{}, Font{};
    uint64_t Content{};
    std::vector<Box> Auto;
    LaneLayout Lanes;
    std::vector<uint32_t> OutFirst, Out;
    uint64_t Cells{UINT64_MAX};
    std::vector<Box> Boxes;
    std::vector<uint32_t> Moved; // Sorted nodes displaced from their automatic positions
    RowIndex Nodes, Wires;
};

namespace {
// Reuse layout when the rebuilt view is identical.
NodePage &PageOf(const state::Registry &r, NodesPanel &panel) {
    if (!panel.Page || panel.Page->Epoch != r.Epoch) panel.Page = std::make_shared<NodePage>(NodePage{.Epoch = r.Epoch});
    auto &page = *panel.Page;
    const auto &canvas = panel.Canvas;
    const auto shown = EditorGraph(r, panel);
    const auto root = canvas.Path.empty() ? shown : canvas.Root;
    const bool geometry = !canvas.Path.empty() || r.all_of<GraphNodes>(root);
    const auto &changes = r.Resources.get<const GraphChanges>();
    const auto graph = geometry ? changes.GraphRevision : 0u;
    if (page.Root == root && page.Path == canvas.Path && page.Revision == changes.Revision && page.GraphRevision == graph) return page;
    page.Root = root;
    page.Path = canvas.Path;
    page.Mesh = geometry && r.all_of<GeometryGraph>(root) ? root : state::Null;
    page.Revision = changes.Revision;
    page.GraphRevision = graph;
    if (auto view = geometry ? GeometryPage(r, UsesOf(r, panel), root, canvas.Path) : ProjectItemGraph(r, shown); view != page.View) {
        page.View = std::move(view);
        page.Rebuilt = true;
    }
    return page;
}
NodePath PathOf(const NodePage &page, state::Entity node) {
    auto path = page.Path;
    path.push_back(node);
    return path;
}
// Return no fault for pages without occurrences, which a mesh's graph, a material graph and the audio graph have.
const NodeFault *FaultOf(const state::Registry &r, const NodePage &page, state::Entity node) {
    if (page.Mesh == state::Null && !r.any_of<MaterialGraph, AudioGraph>(page.Root)) return nullptr;
    return FaultAt(r, PathOf(page, node));
}

uint64_t Mix(uint64_t hash, uint64_t value) { return hash ^ (value + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u)); }
uint64_t Mix(uint64_t hash, std::string_view text) { return Mix(hash, std::hash<std::string_view>{}(text)); }

// Reuse boxes for unchanged text and layout for unchanged text and wires.
// Return whether layout changed.
bool Measure(NodePage &page, const NodeTheme &theme, float cell, bool restyled) {
    const auto &view = page.View;
    const auto count = uint32_t(view.Nodes.size());
    page.Theme = theme.Sizes;
    page.Cell = cell;
    page.Font = GetFontSize();
    page.Rows.clear();
    std::vector<NodePage::Measured> sizes;
    std::vector<Box> boxes;
    uint64_t content = count;
    for (uint32_t n = 0u; n < count; ++n) {
        const auto &rows = page.Rows.emplace_back(RowsOf(InputsOf(view, n), [&](uint16_t s) { return InTray(view, n, s); }, [&](uint16_t s) { return VisibleSocket(view, n, s); }));
        const auto sockets = NodeSockets(view, n);
        const auto tray = TrayLinks(view, n);
        auto text = Mix(Mix(0u, view.Nodes[n].Title), tray);
        for (uint16_t s = 0u; s < sockets.size(); ++s) {
            text = Mix(text, LabelOf(view, n, s));
            if (s < rows.Closed.size()) text = Mix(text, uint64_t(rows.Closed[s]) << 16u | rows.Open[s]);
        }
        const auto item = view.Nodes[n].Item;
        const auto measured = std::ranges::lower_bound(page.Sizes, item, {}, &NodePage::Measured::Item);
        const bool kept = !restyled && measured != page.Sizes.end() && measured->Item == item && measured->Text == text;
        boxes.push_back(kept ? measured->Size : BoxOf(theme, cell, view.Nodes[n].Title.c_str(), sockets, rows, tray.empty() ? UnlinkedTray : tray.c_str(), [&](uint16_t s) { return LabelOf(view, n, s); }));
        sizes.push_back({item, text, boxes.back()});
        content = Mix(content, text);
    }
    const auto &wires = view.Wires;
    for (const auto link : wires) content = Mix(content, uint64_t(link.FromNode) << 16u | link.FromSocket);
    std::ranges::sort(sizes, {}, &NodePage::Measured::Item);
    page.Sizes = std::move(sizes);
    if (!restyled && content == page.Content && page.Auto.size() == count) return false;
    page.Content = content;
    page.Lanes = AutoLayout(view, boxes);
    page.Auto = std::move(boxes);
    page.OutFirst.assign(count + 1u, 0u);
    for (const auto link : wires) {
        if (link.FromNode != NoNode) ++page.OutFirst[link.FromNode + 1u];
    }
    for (uint32_t n = 0u; n < count; ++n) page.OutFirst[n + 1u] += page.OutFirst[n];
    page.Out.resize(page.OutFirst.back());
    auto next = page.OutFirst;
    for (uint32_t slot = 0u; slot < wires.size(); ++slot) {
        if (wires[slot].FromNode != NoNode) page.Out[next[wires[slot].FromNode]++] = slot;
    }
    return true;
}

uint32_t ReaderOf(const NodeView &view, uint32_t slot) { return uint32_t(std::ranges::upper_bound(view.InputFirst, slot) - view.InputFirst.begin()) - 1u; }
// Use automatic lanes only while both endpoints remain at automatic positions.
bool Routed(const NodePage &page, uint32_t from, uint32_t to) {
    const auto automatic = [&](uint32_t n) { return page.Boxes[n].X == page.Auto[n].X && page.Boxes[n].Y == page.Auto[n].Y; };
    return automatic(from) && automatic(to);
}
std::span<const uint32_t> CrossedBy(const NodePage &page, uint32_t slot) {
    const auto &lanes = page.Lanes;
    return std::span{lanes.Crossed}.subspan(lanes.SlotFirst[slot], lanes.SlotFirst[slot + 1u] - lanes.SlotFirst[slot]);
}
// Index the wire over both endpoint boxes and all intermediate lane rows.
void FileWire(NodePage &page, uint32_t slot, uint32_t reader) {
    const auto from = page.View.Wires[slot].FromNode;
    const auto routed = Routed(page, from, reader);
    uint32_t top = std::min(page.Boxes[reader].Y, page.Boxes[from].Y), bottom = std::max(page.Boxes[reader].Y + page.Boxes[reader].H, page.Boxes[from].Y + page.Boxes[from].H);
    for (const auto lane : routed ? CrossedBy(page, slot) : std::span<const uint32_t>{}) {
        top = std::min(top, page.Lanes.Cells[lane].Y);
        bottom = std::max(bottom, page.Lanes.Cells[lane].Y + 1u);
    }
    if (const auto row = page.Lanes.Returns[slot].Row; routed && row != NoNode) bottom = std::max(bottom, row + 1u);
    SetRows(page.Wires, slot, top, bottom - 1u);
}
void FileWires(NodePage &page, uint32_t n) {
    const auto &view = page.View;
    for (auto slot = view.InputFirst[n]; slot < view.InputFirst[n + 1u]; ++slot) {
        if (view.Wires[slot].FromNode != NoNode) FileWire(page, slot, n);
    }
    for (const auto slot : std::span{page.Out}.subspan(page.OutFirst[n], page.OutFirst[n + 1u] - page.OutFirst[n])) FileWire(page, slot, ReaderOf(view, slot));
}

// Resolve collisions in placement order, moving automatic boxes to the nearest free cells.
// For unchanged layouts, reconsider only displaced boxes.
void Arrange(const state::Registry &r, NodePage &page, bool relaid) {
    const auto &view = page.View;
    const auto count = uint32_t(view.Nodes.size());
    const auto &wires = view.Wires;
    auto &boxes = page.Boxes;
    auto changed = std::move(page.Moved);
    if (relaid) {
        boxes = page.Auto;
        page.Nodes = {};
        page.Wires = {};
        for (uint32_t n = 0u; n < count; ++n) SetRows(page.Nodes, n, boxes[n]);
    } else {
        for (const auto n : changed) {
            boxes[n] = page.Auto[n];
            SetRows(page.Nodes, n, boxes[n]);
        }
    }
    page.Moved.clear();
    if (const auto *layout = AuthoredOf(r, view).try_get<const GraphLayout>(view.Graph)) {
        std::vector<uint32_t> placed;
        for (const auto &cell : layout->Cells) {
            const auto n = !cell.Output ? NodeOf(view, cell.Item) : !view.Nodes.empty() && OutputBoundary(view, uint32_t(view.Nodes.size() - 1u)) && view.Nodes.back().Item == cell.Item ? uint32_t(view.Nodes.size() - 1u) :
                                                                                                                                                                                           NoNode;
            if (n == NoNode) continue;
            RemoveRows(page.Nodes, n);
            boxes[n].X = cell.Position.x;
            boxes[n].Y = cell.Position.y;
            placed.push_back(n);
        }
        std::ranges::sort(placed);
        const auto is_placed = [&](uint32_t n) { return std::ranges::binary_search(placed, n); };
        const auto settle = [&](uint32_t n, auto &&counts) {
            const auto [dx, dy] = Place(boxes, page.Nodes, std::array{n}, 0, 0, counts);
            boxes[n].X = uint32_t(int64_t(boxes[n].X) + dx);
            boxes[n].Y = uint32_t(int64_t(boxes[n].Y) + dy);
            SetRows(page.Nodes, n, boxes[n]);
        };
        for (const auto n : placed) settle(n, is_placed);
        std::vector<uint32_t> crowded;
        for (const auto n : placed) {
            ForEachIn(page.Nodes, boxes[n].Y, boxes[n].Y + boxes[n].H - 1u, [&](uint32_t other) {
                if (!is_placed(other) && Overlap(boxes[n], boxes[other])) crowded.push_back(other);
            });
        }
        SortUnique(crowded);
        for (const auto n : crowded) {
            RemoveRows(page.Nodes, n);
            settle(n, [](uint32_t) { return true; });
        }
        page.Moved = std::move(placed);
        page.Moved.append_range(crowded);
        std::ranges::sort(page.Moved);
    }
    if (relaid) {
        for (uint32_t n = 0u, slot = 0u; n < count; ++n) {
            for (; slot < view.InputFirst[n + 1u]; ++slot) {
                if (wires[slot].FromNode != NoNode) FileWire(page, slot, n);
            }
        }
    } else {
        changed.append_range(page.Moved);
        SortUnique(changed);
        for (const auto n : changed) FileWires(page, n);
    }
}

// Map cell c to Origin + c * Step.
struct PageScreen {
    const NodeTheme &Theme;
    ImVec2 Origin;
    float Step; // A cell's side in screen points
    float Zoom;
    uint32_t Expanded;
    NodePage &Page;
    std::vector<uint32_t> Shown, ShownWires; // Visible nodes and wire slots in order
    uint32_t DetachNode{NoNode}; // Node whose input link is being dragged
    uint16_t DetachSlot{};
    uint32_t DropNode{NoNode}; // Reserve DropIndex for the dragged wire
    uint16_t DropSocket{}, DropIndex{};
};
uint32_t RowAt(const PageScreen &graph, float y) { return uint32_t(std::max(0.f, std::floor((y - graph.Origin.y) / graph.Step))); }
uint32_t HeightOf(const PageScreen &graph, uint32_t node) {
    const uint32_t outputs = uint32_t(NodeSockets(graph.Page.View, node).size()) - InputsOf(graph.Page.View, node);
    return node == graph.Expanded ? 1u + std::max({uint32_t(graph.Page.Rows[node].OpenCount()), outputs, 1u}) : graph.Page.Boxes[node].H;
}
ImRect RectOf(const PageScreen &graph, uint32_t node) {
    const auto &box = graph.Page.Boxes[node];
    const float margin = graph.Theme.Sizes.Margin * graph.Zoom;
    return {graph.Origin + ImVec2{float(box.X), float(box.Y)} * graph.Step + ImVec2{margin, margin}, graph.Origin + ImVec2{float(box.X + box.W), float(box.Y + HeightOf(graph, node))} * graph.Step - ImVec2{margin, margin}};
}
ImVec2 RowAt(const PageScreen &graph, uint32_t node, bool input, uint32_t row) {
    const auto &box = graph.Page.Boxes[node];
    return graph.Origin + ImVec2{float(box.X) + (input ? .5f : float(box.W) - .5f), float(box.Y) + 1.5f + float(row)} * graph.Step;
}
// Anchor collapsed tray sockets at the chevron.
ImVec2 SocketAt(const PageScreen &graph, uint32_t node, uint16_t socket) {
    const auto inputs = InputsOf(graph.Page.View, node);
    if (socket >= inputs) return RowAt(graph, node, false, socket - inputs);
    const auto &rows = graph.Page.Rows[node];
    return RowAt(graph, node, true, node == graph.Expanded ? rows.Open[socket] : rows.Closed[socket]);
}
ImVec2 TrayAt(const PageScreen &graph, uint32_t node) { return RowAt(graph, node, true, graph.Page.Rows[node].Shown); }
ImRect TrayRect(const PageScreen &graph, uint32_t node) {
    const float reach = graph.Theme.Sizes.SocketRadius * 1.2f * graph.Zoom + 3.f, row = graph.Step;
    const auto at = TrayAt(graph, node);
    return {{at.x - reach, at.y - row * .5f}, {at.x + reach, at.y + (float(graph.Page.Rows[node].Tray) - .5f) * row}};
}
// Center evenly spaced links on the socket.
ImVec2 MultiAt(const PageScreen &graph, ImVec2 socket, uint32_t position, uint32_t total) {
    const float spacing = std::min(MultiSpacing, MultiHalf * 2.f / float(std::max(total, 1u))) * graph.Step;
    return {socket.x, socket.y + (float(position) - float(total - 1u) * .5f) * spacing};
}
std::optional<uint16_t> DetachedIndex(const PageScreen &graph, uint32_t node, uint16_t socket) {
    if (graph.DetachNode != node || SlotSocket(graph.Page.View, node, graph.DetachSlot) != socket) return {};
    return SlotIndex(graph.Page.View, node, graph.DetachSlot);
}
uint32_t ShownLinks(const PageScreen &graph, uint32_t node, uint16_t socket) { return LinksInto(graph.Page.View, node, socket) - uint32_t(DetachedIndex(graph, node, socket).has_value()); }
// Skip the detached link and reserve a gap for the new insertion.
ImVec2 SlotAt(const PageScreen &graph, uint32_t node, uint16_t slot) {
    const auto &view = graph.Page.View;
    const auto socket = SlotSocket(view, node, slot);
    const auto at = SocketAt(graph, node, socket);
    if (!NodeSockets(view, node)[socket].Multi) return at;
    uint32_t position = SlotIndex(view, node, slot), total = ShownLinks(graph, node, socket);
    if (const auto detached = DetachedIndex(graph, node, socket); detached && *detached < position) --position;
    if (graph.DropNode == node && graph.DropSocket == socket) {
        if (position >= graph.DropIndex) ++position;
        ++total;
    }
    return MultiAt(graph, at, position, total);
}

// Store the start followed by two controls and an endpoint per cubic.
// Straight segments use their endpoints as controls.
using Wire = std::span<const ImVec2>;
void CurveTo(std::vector<ImVec2> &path, ImVec2 to, float curving) {
    const auto from = path.back();
    const float dx = std::abs(to.x - from.x), dy = std::abs(to.y - from.y);
    const float straightening = dx > 0.f ? std::min(1.f, dy / dx * WireStraightening) : 1.f;
    const ImVec2 handle{curving * dx * straightening, 0.f};
    path.append_range(std::array{from + handle, to - handle, to});
}
void LineTo(std::vector<ImVec2> &path, ImVec2 to) { path.append_range(std::array{path.back(), to, to}); }
ImVec2 NearestOnWire(Wire w, ImVec2 p) {
    auto nearest = w[0];
    for (size_t i = 1u; i < w.size(); i += 3u) {
        if (const auto q = ImBezierCubicClosestPoint(w[i - 1u], w[i], w[i + 1u], w[i + 2u], p, 24); ImLengthSqr(q - p) < ImLengthSqr(nearest - p)) nearest = q;
    }
    return nearest;
}
// Approximate curves with line segments for intersection tests.
bool Crosses(Wire w, const ImRect &rect) {
    constexpr int Pieces{24};
    for (size_t i = 1u; i < w.size(); i += 3u) {
        auto a = w[i - 1u];
        for (int k = 1; k <= Pieces; ++k) {
            const auto b = ImBezierCubicCalc(w[i - 1u], w[i], w[i + 1u], w[i + 2u], float(k) / float(Pieces));
            const auto d = b - a;
            float enter = 0.f, leave = 1.f;
            bool inside = true;
            for (const auto [p, q] : {std::pair{-d.x, a.x - rect.Min.x}, std::pair{d.x, rect.Max.x - a.x}, std::pair{-d.y, a.y - rect.Min.y}, std::pair{d.y, rect.Max.y - a.y}}) {
                if (p == 0.f) inside &= q >= 0.f;
                else if (p < 0.f) enter = std::max(enter, q / p);
                else leave = std::min(leave, q / p);
            }
            if (inside && enter <= leave) return true;
            a = b;
        }
    }
    return false;
}
void DrawWire(ImDrawList &draw, Wire w, ImU32 color, float thickness) {
    draw.PathLineTo(w[0]);
    for (size_t i = 1u; i < w.size(); i += 3u) {
        if (w[i] == w[i - 1u] && w[i + 1u] == w[i + 2u]) draw.PathLineTo(w[i + 2u]);
        else draw.PathBezierCubicCurveTo(w[i], w[i + 1u], w[i + 2u]);
    }
    draw.PathStroke(color, ImDrawFlags_None, thickness);
}
// Visit each visible link as `f(wire, link, node, slot)`.
// Route through lane centers and free columns, using the row below the component for backward links.
// Connect manually placed nodes with a single curve.
void ForEachWire(const PageScreen &graph, auto &&f) {
    const auto &view = graph.Page.View;
    const auto &page = graph.Page;
    const float curving = graph.Theme.Sizes.WireCurving;
    const auto x_of = [&](uint32_t cells) { return graph.Origin.x + float(cells) * graph.Step; };
    std::vector<ImVec2> path;
    for (const auto shown : graph.ShownWires) {
        const auto n = ReaderOf(view, shown);
        const auto slot = uint16_t(shown - view.InputFirst[n]);
        const auto link = view.Wires[shown];
        if (n == graph.DetachNode && slot == graph.DetachSlot) continue;
        const auto to = SlotAt(graph, n, slot);
        path.assign(1u, SocketAt(graph, link.FromNode, link.FromSocket));
        const auto back = page.Lanes.Returns[shown];
        if (Routed(page, link.FromNode, n)) {
            if (back.Row != NoNode) {
                const float row = graph.Origin.y + (float(back.Row) + .5f) * graph.Step;
                LineTo(path, {x_of(back.After), path.back().y});
                CurveTo(path, {x_of(back.After) + .5f * graph.Step, row}, curving);
                LineTo(path, {x_of(page.Boxes[n].X) - .5f * graph.Step, row});
            } else {
                for (const auto lane : CrossedBy(page, shown)) {
                    const auto &cell = page.Lanes.Cells[lane];
                    LineTo(path, {x_of(cell.X - 1u), path.back().y});
                    CurveTo(path, {x_of(cell.X), graph.Origin.y + (float(cell.Y) + .5f) * graph.Step}, curving);
                }
                LineTo(path, {x_of(page.Boxes[n].X - 1u), path.back().y});
            }
            CurveTo(path, {x_of(page.Boxes[n].X), to.y}, curving);
            LineTo(path, to);
        } else {
            CurveTo(path, to, curving);
        }
        f(Wire{path}, link, n, slot);
    }
}

enum class HitType : uint8_t { None,
                               Socket,
                               Parameters,
                               Node };
struct Hit {
    HitType Type{HitType::None};
    uint32_t Node{NoNode};
    uint16_t Socket{};
    uint16_t Index{}; // On a multi-input socket, the index of the link nearest the mouse
};
// Test expanded nodes first, sockets before bodies and other nodes in reverse draw order.
Hit HitTest(const PageScreen &graph, ImVec2 mouse) {
    const auto &view = graph.Page.View;
    const float reach = std::max(graph.Theme.Sizes.SocketRadius * graph.Zoom, 4.f) + 3.f;
    const auto near = [&](ImVec2 at, float half) {
        const auto d = mouse - at;
        return half > 0.f ? std::abs(d.x) <= reach && std::abs(d.y) <= half + 3.f : ImLengthSqr(d) <= reach * reach;
    };
    const auto sockets = [&](uint32_t n) -> std::optional<Hit> {
        const auto &rows = graph.Page.Rows[n];
        const bool closed = n != graph.Expanded;
        const auto inputs = InputsOf(view, n);
        const auto all = NodeSockets(view, n);
        for (uint16_t s = 0u; s < all.size(); ++s) {
            if (!VisibleSocket(view, n, s)) continue;
            if (s < inputs && closed && InTray(view, n, s)) continue;
            const auto at = SocketAt(graph, n, s);
            if (!near(at, all[s].Multi ? MultiHalf * graph.Step : 0.f)) continue;
            uint16_t index = 0u;
            if (all[s].Multi) {
                const auto links = LinksInto(view, n, s);
                for (uint16_t k = 1u; k < links; ++k) {
                    if (std::abs(MultiAt(graph, at, k, links).y - mouse.y) < std::abs(MultiAt(graph, at, index, links).y - mouse.y)) index = k;
                }
            }
            return Hit{HitType::Socket, n, s, index};
        }
        if (rows.Tray > 0u && closed && near(TrayAt(graph, n), 0.f)) return Hit{HitType::Parameters, n, 0u};
        return {};
    };
    if (graph.Expanded != NoNode) {
        if (const auto hit = sockets(graph.Expanded)) return *hit;
        if (RectOf(graph, graph.Expanded).Contains(mouse)) return {HitType::Node, graph.Expanded, 0u};
    }
    for (const auto n : graph.Shown | std::views::reverse) {
        if (const auto hit = sockets(n)) return *hit;
    }
    for (const auto n : graph.Shown | std::views::reverse) {
        if (RectOf(graph, n).Contains(mouse)) return {HitType::Node, n, 0u};
    }
    return {};
}

bool Joins(Socket held, Socket other) {
    if (held.Direction == other.Direction) return false;
    return held.Direction == SocketDirection::Out ? Links(held, other) : Links(other, held);
}
bool Accepts(const state::Registry &r, const NodeView &view, uint32_t held_node, uint16_t held_socket, uint32_t node, uint16_t socket) {
    if (NodeSockets(view, held_node)[held_socket].Direction == NodeSockets(view, node)[socket].Direction) return false;
    if (view.Authored) return (node != held_node || view.Nodes[node].Kind == KindOf<SubgraphNode>) && Joins(NodeSockets(view, held_node)[held_socket], NodeSockets(view, node)[socket]);
    const auto &a = BindingOf(view, held_node, held_socket), &b = BindingOf(view, node, socket);
    const auto *input = std::get_if<SceneReference>(&a);
    return input ? ReferenceAccepts(r, *input, std::get<state::Entity>(b)) : ReferenceAccepts(r, std::get<SceneReference>(b), std::get<state::Entity>(a));
}
// Limit compatible targets to tray sockets when `tray` is set.
std::vector<uint16_t> LinkingSockets(const state::Registry &r, const PageScreen &graph, uint32_t held_node, uint16_t held_socket, uint32_t node, bool tray) {
    const auto &view = graph.Page.View;
    const auto inputs = InputsOf(view, node);
    std::vector<uint16_t> sockets;
    for (uint16_t s = 0u; s < NodeSockets(view, node).size(); ++s) {
        if (!VisibleSocket(view, node, s)) continue;
        if (s < inputs ? tray && !InTray(view, node, s) : tray) continue;
        if (Accepts(r, view, held_node, held_socket, node, s)) sockets.push_back(s);
    }
    return sockets;
}
action::nodes::Link LinkOf(const NodeView &view, uint32_t held_node, uint16_t held_socket, uint32_t node, uint16_t socket, uint16_t index = UINT16_MAX) {
    const bool from_held = NodeSockets(view, held_node)[held_socket].Direction == SocketDirection::Out;
    const auto held = view.Nodes[held_node].Item, other = view.Nodes[node].Item;
    return from_held ? action::nodes::Link{view.Graph, held, SocketId(view, held_node, held_socket), other, SocketId(view, node, socket), index} : action::nodes::Link{view.Graph, other, SocketId(view, node, socket), held, SocketId(view, held_node, held_socket)};
}
action::nodes::Unlink UnlinkOf(const NodeView &view, uint32_t node, uint16_t slot) {
    return {view.Graph, view.Nodes[node].Item, SocketId(view, node, SlotSocket(view, node, slot)), SlotIndex(view, node, slot)};
}
action::nodes::InsertNode InsertOf(const NodeView &view, uint32_t node, uint32_t to_node, uint16_t to_slot, uint32_t shift = 0u) {
    return {view.Graph, view.Nodes[node].Item, view.Nodes[to_node].Item, SocketId(view, to_node, SlotSocket(view, to_node, to_slot)), shift, SlotIndex(view, to_node, to_slot)};
}
// Accept reference and item sockets in either order.
action::nodes::AssignReference AssignOf(const NodeView &view, uint32_t a_node, uint16_t a_socket, uint32_t b_node, uint16_t b_socket) {
    const auto &a = BindingOf(view, a_node, a_socket), &b = BindingOf(view, b_node, b_socket);
    const auto *input = std::get_if<SceneReference>(&a);
    return input ? action::nodes::AssignReference{*input, std::get<state::Entity>(b)} : action::nodes::AssignReference{std::get<SceneReference>(b), std::get<state::Entity>(a)};
}
// Disconnect and reconnect in one undo step.
// Dropping on the same multi-input socket can reorder links.
void Connect(const state::Registry &r, NodesPanel &panel, const NodeView &view, uint32_t node, uint16_t socket, uint16_t index = UINT16_MAX) {
    const bool detached = panel.DetachNode != NoNode;
    const auto left_node = panel.DetachNode;
    const auto left_slot = panel.DetachSlot;
    panel.DetachNode = NoNode;
    const bool returns = detached && node == left_node && socket == SlotSocket(view, left_node, left_slot);
    if (returns && !NodeSockets(view, node)[socket].Multi) return;
    if (!action::Begin(action::Phase::Record)) return;
    if (view.Authored) {
        action::AddToGesture(LinkOf(view, panel.DragNode, panel.DragSocket, node, socket, index));
        if (detached && !returns) action::AddToGesture(UnlinkOf(view, left_node, left_slot));
    } else {
        // Clear the old reference before reinserting an entry into its original list.
        if (const auto *left = detached && !returns ? std::get_if<SceneReference>(&BindingOf(view, left_node, left_slot)) : nullptr; left && ReferenceAccepts(r, *left, state::Null)) {
            action::AddToGesture(action::nodes::AssignReference{*left, state::Null});
        }
        action::AddToGesture(AssignOf(view, panel.DragNode, panel.DragSocket, node, socket));
    }
}
void Disconnect(const state::Registry &r, const NodeView &view, uint32_t node, uint16_t slot) {
    if (view.Authored) action::Emit(UnlinkOf(view, node, slot));
    else if (const auto *reference = std::get_if<SceneReference>(&BindingOf(view, node, slot)); reference && ReferenceAccepts(r, *reference, state::Null)) action::Emit(action::nodes::AssignReference{*reference, state::Null});
}
// Connect the sole compatible socket or return true if several targets opened the picker.
bool DropOnNode(const state::Registry &r, NodesPanel &panel, const PageScreen &graph, uint32_t node, bool tray) {
    const auto sockets = LinkingSockets(r, graph, panel.DragNode, panel.DragSocket, node, tray);
    if (sockets.size() == 1u) Connect(r, panel, graph.Page.View, node, sockets.front());
    if (sockets.size() <= 1u) return false;
    panel.PickNode = node;
    panel.PickTray = tray;
    OpenPopup("##PickPort");
    return true;
}

// Begin dragging above the `after` count with the active node at the given cell.
void Grab(NodesPanel &panel, uint32_t after, uvec2 start) {
    panel.Drag = NodeDrag::Grab;
    panel.DragNode = NoNode;
    panel.GrabAfter = after;
    panel.MoveStart = start;
    panel.Press = vec2{GetIO().MousePos};
    panel.Moved = false;
}

std::vector<uint32_t> SelectedNodes(const state::Registry &r, const NodeView &view) {
    std::vector<uint32_t> selected;
    if (view.Nodes.empty()) return selected;
    if (!view.Authored) {
        const auto add = [&](state::Entity e) {
            if (const auto n = NodeOf(view, e); n != NoNode) selected.push_back(n);
        };
        for (const auto e : r.view<const ::Selected>()) add(e);
        for (const auto e : r.view<const BoneSelection>()) add(e);
        std::ranges::sort(selected);
        return selected;
    }
    if (const auto *selection = view.Authored->try_get<const GraphActive>(view.Graph)) {
        for (const auto item : selection->Selection) {
            if (const auto n = NodeOf(view, item); n != NoNode) selected.push_back(n);
        }
        if (const auto last = uint32_t(view.Nodes.size() - 1u); OutputBoundary(view, last) && selection->Contains(view.Graph)) selected.push_back(last);
    }
    SortUnique(selected);
    return selected;
}

// Connect adjacent selections left to right at the first compatible input.
// Avoid cycles and preserve occupied inputs unless `replace` is set.
std::vector<action::nodes::Link> MakeLinks(const NodePage &page, std::vector<uint32_t> nodes, bool replace) {
    const auto &view = page.View;
    if (!view.Authored) return {};
    std::ranges::stable_sort(nodes, {}, [&](uint32_t n) { return page.Boxes[n].X; });
    const auto &input_first = view.InputFirst;
    auto wires = view.Wires;
    std::vector<action::nodes::Link> links;
    for (size_t i = 0u; i + 1u < nodes.size(); ++i) {
        auto from = nodes[i], to = nodes[i + 1u];
        if (InputsOf(view, to) == 0u || NodeSockets(view, from).size() == InputsOf(view, from)) std::swap(from, to);
        if (Upstream(input_first, std::span{wires}, from, [](uint32_t) { return true; })[to]) continue;
        const auto from_sockets = NodeSockets(view, from), to_sockets = NodeSockets(view, to);
        const auto first_link = [&](bool linked) -> std::optional<action::nodes::Link> {
            for (uint16_t input = 0u; input < InputsOf(view, to); ++input) {
                const auto current = wires[input_first[to] + input];
                // Preserve links made earlier in this command.
                if ((current.FromNode != NoNode) != linked || current != view.Wires[input_first[to] + input]) continue;
                for (uint16_t output = InputsOf(view, from); output < from_sockets.size(); ++output) {
                    if (Links(from_sockets[output], to_sockets[input]) && (current.FromNode != from || current.FromSocket != output)) return action::nodes::Link{view.Graph, view.Nodes[from].Item, output, view.Nodes[to].Item, input};
                }
            }
            return {};
        };
        auto link = first_link(false);
        if (!link && replace) link = first_link(true);
        if (!link) continue;
        wires[input_first[to] + link->ToSocket] = {from, link->FromSocket};
        link->FromSocket = SocketId(view, from, link->FromSocket);
        link->ToSocket = SocketId(view, to, link->ToSocket);
        links.push_back(*link);
    }
    return links;
}

struct Insert {
    uint32_t ToNode;
    uint16_t ToSlot;
    uint32_t Shift;
};
// Choose the compatible crossing nearest the main input.
std::optional<Insert> InsertTarget(const PageScreen &graph, uint32_t node) {
    const auto &view = graph.Page.View;
    const auto input = view.Authored ? MainSocket(view.Nodes[node].Kind, SocketDirection::In) : std::nullopt;
    if (!input) return {};
    const auto rect = RectOf(graph, node);
    const auto entry = SocketAt(graph, node, *input);
    std::optional<Insert> insert;
    float nearest = FLT_MAX;
    ForEachWire(graph, [&](Wire wire, NodeLink, uint32_t to_node, uint16_t slot) {
        if (!Crosses(wire, rect) || !Inserts(view, node, to_node, slot)) return;
        const float distance = ImLengthSqr(NearestOnWire(wire, entry) - entry);
        if (distance >= nearest) return;
        nearest = distance;
        const auto &box = graph.Page.Boxes[node], &reader = graph.Page.Boxes[to_node];
        const uint32_t clear = box.X + box.W;
        insert = Insert{to_node, slot, clear > reader.X ? clear - reader.X : 0u};
    });
    return insert;
}

struct Dock {
    uint32_t Node{NoNode};
    std::vector<std::pair<uint16_t, uint16_t>> Links;
};
// Target a compatible socket under the pointer or match outputs to the first free or insertable inputs.
Dock DockOf(const state::Registry &r, const PageScreen &graph, uint32_t held, ImVec2 mouse) {
    const auto &view = graph.Page.View;
    const auto cell = (mouse - graph.Origin) / graph.Step;
    if (cell.x < 0.f || cell.y < 0.f) return {};
    const auto x = uint32_t(cell.x), y = uint32_t(cell.y);
    const auto column = [&](uint32_t n) -> std::optional<bool> {
        const auto &box = graph.Page.Boxes[n];
        if (n == held || y < box.Y || y >= box.Y + HeightOf(graph, n)) return {};
        if (box.In && x == box.X) return true;
        if (box.Out && x + 1u == box.X + box.W) return false;
        return {};
    };
    // The expanded tray obscures underlying nodes.
    Dock dock;
    for (const auto n : graph.Shown) {
        if (column(n) && (dock.Node == NoNode || n == graph.Expanded)) dock.Node = n;
    }
    const auto node = dock.Node;
    if (node == NoNode) return dock;
    const bool input = *column(node);
    const auto from = input ? held : node, to = input ? node : held;
    if (view.Authored && Upstream(view.InputFirst, std::span{view.Wires}, from, [](uint32_t) { return true; })[to]) return dock;
    const auto inputs = InputsOf(view, node);
    std::optional<uint16_t> under;
    for (uint16_t s = input ? 0u : inputs; s < (input ? inputs : uint16_t(NodeSockets(view, node).size())); ++s) {
        if (!VisibleSocket(view, node, s)) continue;
        const bool in_closed_tray = input && node != graph.Expanded && InTray(view, node, s);
        if (!in_closed_tray && RowAt(graph, SocketAt(graph, node, s).y) == y) under = s;
    }
    const auto takes = [&](uint16_t i) {
        return LinksInto(view, to, i) == 0u || NodeSockets(view, to)[i].Multi || (input && view.Authored && Inserts(view, held, node, i));
    };
    // Restrict matching to `only` when specified, including occupied sockets.
    const auto pair_up = [&](std::optional<uint16_t> only) {
        std::vector<bool> paired(InputsOf(view, to));
        for (auto o = InputsOf(view, from); o < uint16_t(NodeSockets(view, from).size()); ++o) {
            for (uint16_t i = 0u; i < paired.size(); ++i) {
                if (only && (input ? i : o) != *only) continue;
                if (paired[i] || !(takes(i) || (only && input)) || !Accepts(r, view, from, o, to, i)) continue;
                paired[i] = true;
                dock.Links.push_back(input ? std::pair{i, o} : std::pair{o, i});
                break;
            }
        }
    };
    if (under) pair_up(under);
    if (dock.Links.empty()) pair_up({});
    return dock;
}
// Replace the staged move with connections and remove manual placement.
// Insert into a single incoming link or all compatible outgoing links.
void DropOnPorts(const PageScreen &graph, uint32_t held, const Dock &dock) {
    const auto &view = graph.Page.View;
    action::Cancel();
    if (!action::Begin(action::Phase::Record)) return;
    action::AddToGesture(action::nodes::UnplaceNode{view.Graph, view.Nodes[held].Item, OutputBoundary(view, held)});
    for (const auto [socket, held_socket] : dock.Links) {
        if (!view.Authored) {
            action::AddToGesture(AssignOf(view, held, held_socket, dock.Node, socket));
            continue;
        }
        // Connect both main sockets on the first insertion and redirect later readers to the same output.
        bool inserted = false;
        const auto insert = [&](uint32_t reader, uint16_t slot) {
            if (!Inserts(view, held, reader, slot)) return;
            if (!std::exchange(inserted, true)) return action::AddToGesture(InsertOf(view, held, reader, slot));
            const auto to = SlotSocket(view, reader, slot);
            action::AddToGesture(LinkOf(view, held, *MainSocket(view.Nodes[held].Kind, SocketDirection::Out), reader, to, SlotIndex(view, reader, slot)));
            // Insert the new link before removing the old one to preserve order.
            if (!NodeSockets(view, reader)[to].Multi) return;
            auto unlink = UnlinkOf(view, reader, slot);
            ++unlink.Index;
            action::AddToGesture(unlink);
        };
        if (socket >= InputsOf(view, dock.Node)) {
            for (const auto slot : std::span{graph.Page.Out}.subspan(graph.Page.OutFirst[dock.Node], graph.Page.OutFirst[dock.Node + 1u] - graph.Page.OutFirst[dock.Node])) {
                if (const auto reader = ReaderOf(view, slot); view.Wires[slot].FromSocket == socket) insert(reader, uint16_t(slot - view.InputFirst[reader]));
            }
        } else if (!NodeSockets(view, dock.Node)[socket].Multi) {
            insert(dock.Node, socket);
        }
        if (!inserted) action::AddToGesture(LinkOf(view, held, held_socket, dock.Node, socket));
    }
}

void Interact(const state::Registry &r, NodesPanel &panel, PageScreen &graph, const std::vector<uint32_t> &selected, const Hit &hit, const std::optional<Insert> &insert, const Dock &dock) {
    const auto &io = GetIO();
    const auto &view = graph.Page.View;
    const auto &nodes = view.Nodes;
    const auto active_node = ActiveIndex(r, view);
    const auto mouse = io.MousePos;
    const bool mouse_moved = io.MouseDelta.x != 0.f || io.MouseDelta.y != 0.f;
    // Preserve the active entity when the page supplies no active node.
    const auto select = [&](const std::vector<uint32_t> &selection, uint32_t active) {
        const auto active_item = active == NoNode ? state::Null : nodes[active].Item;
        if (view.Authored) action::Emit(action::nodes::SelectItems{view.Graph, active_item, ItemsOf(view, selection)});
        else action::Emit(action::selection::SelectNodes(r, ItemsOf(view, selection), active_item));
    };
    const auto open_add = [&](bool linking) {
        const auto cell = (mouse - graph.Origin) / graph.Step;
        panel.AddAt = {std::max(std::floor(cell.x), 0.f), std::max(std::floor(cell.y), 0.f)};
        panel.Linking = linking;
        OpenPopup("##AddNode");
    };
    // Stage the nearest free group placement for display in this frame.
    const auto follow = [&](bool first) {
        const auto &held = graph.Page.Boxes[panel.DragNode];
        const int64_t wanted_x = int64_t(panel.MoveStart.x) + std::lround((mouse.x - panel.Press.x) / graph.Step), wanted_y = int64_t(panel.MoveStart.y) + std::lround((mouse.y - panel.Press.y) / graph.Step);
        const auto [dx, dy] = Place(graph.Page.Boxes, graph.Page.Nodes, selected, wanted_x - int64_t(held.X), wanted_y - int64_t(held.Y), [&](uint32_t n) { return !std::ranges::binary_search(selected, n); });
        if (first || dx != 0 || dy != 0) {
            action::nodes::MoveNodes move{view.Graph, {}};
            for (const auto n : selected) {
                auto &box = graph.Page.Boxes[n];
                box.X = uint32_t(int64_t(box.X) + dx);
                box.Y = uint32_t(int64_t(box.Y) + dy);
                SetRows(graph.Page.Nodes, n, box);
                move.Positions.push_back({nodes[n].Item, {box.X, box.Y}, OutputBoundary(view, n)});
            }
            for (const auto n : selected) FileWires(graph.Page, n);
            action::Emit(std::move(move), action::Phase::Stage);
        }
    };
    const auto end_move = [&](bool commit) {
        if (panel.Moved && commit && !dock.Links.empty()) {
            DropOnPorts(graph, panel.DragNode, dock);
        } else if (panel.Moved && commit) {
            if (insert) action::Emit(InsertOf(view, panel.DragNode, insert->ToNode, insert->ToSlot, insert->Shift), action::Phase::Stage);
            action::Commit();
        } else if (panel.Moved) {
            action::Cancel();
        }
        panel.Drag = NodeDrag::None;
    };
    if (panel.Drag == NodeDrag::Grab) {
        if (panel.DragNode == NoNode) {
            if (nodes.size() <= panel.GrabAfter) {
                panel.Drag = NodeDrag::None;
                return;
            }
            panel.DragNode = active_node;
        }
        if (IsMouseClicked(ImGuiMouseButton_Left)) end_move(true);
        else if (IsKeyPressed(ImGuiKey_Escape) || IsMouseClicked(ImGuiMouseButton_Right)) end_move(false);
        else if (!panel.Moved || mouse_moved) {
            const bool first = !panel.Moved;
            panel.Moved = true;
            follow(first);
        }
        return;
    }
    if (panel.Drag == NodeDrag::None && panel.Hovered) {
        if (IsMouseClicked(ImGuiMouseButton_Left)) {
            panel.Press = vec2{mouse};
            if (hit.Type == HitType::Socket) {
                panel.Drag = NodeDrag::Wire;
                if (hit.Socket < InputsOf(view, hit.Node) && LinksInto(view, hit.Node, hit.Socket) > 0u) {
                    const auto slot = SlotOf(view, hit.Node, hit.Socket, hit.Index);
                    const auto link = view.Wires[view.InputFirst[hit.Node] + slot];
                    panel.DetachNode = hit.Node;
                    panel.DetachSlot = slot;
                    panel.DragNode = link.FromNode;
                    panel.DragSocket = link.FromSocket;
                } else {
                    panel.DetachNode = NoNode;
                    panel.DragNode = hit.Node;
                    panel.DragSocket = hit.Socket;
                }
            } else if (hit.Type == HitType::Node || hit.Type == HitType::Parameters) {
                if (IsMouseDoubleClicked(ImGuiMouseButton_Left) && nodes[hit.Node].Item != view.Graph && EnterNode(r, panel, nodes[hit.Node].Item)) {
                    return;
                }
                const bool is_selected = Selected(r, view, hit.Node), active = hit.Node == active_node;
                if (io.KeyShift && is_selected && active) {
                    auto remaining = selected;
                    std::erase(remaining, hit.Node);
                    select(remaining, NoNode);
                } else {
                    if (!io.KeyShift && !is_selected) {
                        select({hit.Node}, hit.Node);
                    } else if (!active) {
                        auto extended = selected;
                        if (!is_selected) extended.insert(std::ranges::lower_bound(extended, hit.Node), hit.Node);
                        select(extended, hit.Node);
                    }
                    panel.Drag = NodeDrag::Move;
                    panel.DragNode = hit.Node;
                    panel.Moved = false;
                }
            } else {
                panel.Drag = NodeDrag::Box;
            }
        } else if (IsMouseClicked(ImGuiMouseButton_Right)) {
            if (!view.Authored && (hit.Type == HitType::Node || hit.Type == HitType::Socket)) {
                panel.ContextNode = hit.Node;
                panel.ContextSocket = hit.Type == HitType::Socket ? hit.Socket : UINT16_MAX;
                OpenPopup("##NodeMenu");
            } else open_add(false);
        }
    }
    if (panel.Drag == NodeDrag::None && panel.Hovered) {
        constexpr auto Key{ImGuiInputFlags_RouteGlobal};
        if (Shortcut(ImGuiMod_Shift | ImGuiKey_A, Key)) {
            open_add(false);
        } else if (Shortcut(ImGuiKey_X, Key) || Shortcut(ImGuiKey_Delete, Key) || Shortcut(ImGuiKey_Backspace, Key)) {
            auto items = ItemsOf(view, selected);
            if (view.Authored) std::erase(items, view.Graph);
            if (items.empty()) {
            } else if (view.Authored) action::Emit(action::nodes::DeleteNodes{view.Graph, items});
            else if (!r.all_of<BoneIndex>(items.front())) {
                // Report failure to delete an in-use subgraph in a separate step.
                std::vector<state::Entity> deleted, used;
                for (const auto item : items) (item != state::Document && r.all_of<Subgraph, GraphNodes>(item) && SubgraphUsed(UsesOf(r, panel), item) ? used : deleted).push_back(item);
                if (!deleted.empty()) action::Emit(action::nodes::DeleteItems{std::move(deleted)});
                for (const auto subgraph : used) action::Post(action::nodes::DeleteSubgraph{subgraph});
            }
            // Delete bones in armature Edit mode as in the viewport.
            else if (IsBoneEditMode(r))
                action::Emit(action::bone::DeleteSelected{});
        } else if (const bool replace = Shortcut(ImGuiMod_Shift | ImGuiKey_J, Key); replace || Shortcut(ImGuiKey_J, Key)) {
            if (auto links = MakeLinks(graph.Page, selected, replace); !links.empty() && action::Begin(action::Phase::Record)) {
                for (auto &link : links) action::AddToGesture(std::move(link));
            }
        } else if (Shortcut(ImGuiMod_Shift | ImGuiKey_D, Key)) {
            auto copied = ItemsOf(view, selected);
            std::erase(copied, view.Graph);
            if (view.Authored && !copied.empty()) {
                // Use the original cell of the active copy as the drag origin.
                const auto &held = graph.Page.Boxes[std::ranges::binary_search(selected, active_node) ? active_node : selected.back()];
                action::Emit(action::nodes::DuplicateNodes{view.Graph, std::move(copied)});
                Grab(panel, uint32_t(nodes.size()), {held.X, held.Y});
            }
        } else if (Shortcut(ImGuiMod_Ctrl | ImGuiKey_G, Key)) {
            if (view.Authored) {
                auto collapsed = ItemsOf(view, selected);
                std::erase(collapsed, view.Graph);
                if (!collapsed.empty()) action::Emit(action::nodes::Collapse{view.Graph, std::move(collapsed)});
            } else if (!selected.empty()) action::Emit(action::nodes::Collapse{view.Graph, ItemsOf(view, selected)});
        } else if (Shortcut(ImGuiKey_G, Key)) {
            if (active_node != NoNode && Selected(r, view, active_node)) Grab(panel, uint32_t(nodes.size()) - 1u, {graph.Page.Boxes[active_node].X, graph.Page.Boxes[active_node].Y});
        } else if (Shortcut(ImGuiKey_A, Key)) {
            std::vector<uint32_t> all(nodes.size());
            std::ranges::iota(all, 0u);
            if (selected != all) select(all, NoNode);
        } else if (Shortcut(ImGuiMod_Alt | ImGuiKey_A, Key)) {
            if (!selected.empty()) select({}, NoNode);
        } else if (Shortcut(ImGuiKey_L, Key)) {
            if (r.all_of<GraphLayout>(view.Graph)) action::Emit(action::nodes::AutoLayout{view.Graph});
        }
    }
    if (panel.Drag == NodeDrag::Move) {
        if (!IsMouseDown(ImGuiMouseButton_Left)) end_move(true);
        else if (panel.Moved && IsKeyPressed(ImGuiKey_Escape)) end_move(false);
        else if (IsMouseDragging(ImGuiMouseButton_Left)) {
            const bool first = !panel.Moved;
            if (first && panel.DragNode == active_node) {
                panel.Moved = true;
                panel.MoveStart = {graph.Page.Boxes[panel.DragNode].X, graph.Page.Boxes[panel.DragNode].Y};
            }
            if (!panel.Moved) panel.Drag = NodeDrag::None;
            else if (first || mouse_moved) follow(first);
        }
    }
    if (panel.Drag == NodeDrag::Wire && IsKeyPressed(ImGuiKey_Escape)) {
        panel.Drag = NodeDrag::None;
        panel.DetachNode = NoNode;
    }
    if (panel.Drag == NodeDrag::Wire && !IsMouseDown(ImGuiMouseButton_Left)) {
        bool picking = false;
        if (hit.Type == HitType::Socket) {
            const bool dropping = graph.DropNode == hit.Node && graph.DropSocket == hit.Socket;
            if (Accepts(r, view, panel.DragNode, panel.DragSocket, hit.Node, hit.Socket)) Connect(r, panel, view, hit.Node, hit.Socket, dropping ? graph.DropIndex : UINT16_MAX);
        } else if (hit.Type == HitType::Parameters || hit.Type == HitType::Node) picking = DropOnNode(r, panel, graph, hit.Node, hit.Type == HitType::Parameters);
        else if (panel.DetachNode != NoNode) Disconnect(r, view, panel.DetachNode, panel.DetachSlot);
        else if (panel.Hovered && view.Authored) open_add(true);
        if (!picking) panel.DetachNode = NoNode;
        panel.Drag = NodeDrag::None;
    }
    if (panel.Drag == NodeDrag::Box && !IsMouseDown(ImGuiMouseButton_Left)) {
        const auto press = Im(panel.Press);
        if (ImLengthSqr(mouse - press) >= io.MouseDragThreshold * io.MouseDragThreshold) {
            const ImRect box{ImMin(press, mouse), ImMax(press, mouse)};
            std::vector<uint32_t> banded;
            ForEachIn(graph.Page.Nodes, RowAt(graph, box.Min.y), RowAt(graph, box.Max.y), [&](uint32_t n) {
                if (box.Overlaps(RectOf(graph, n))) banded.push_back(n);
            });
            if (io.KeyShift) banded.append_range(selected);
            SortUnique(banded);
            if (banded != selected) select(banded, NoNode);
        } else if (!io.KeyShift && !selected.empty()) {
            select({}, NoNode);
        }
        panel.Drag = NodeDrag::None;
    }
}

char Lower(char c) { return char(std::tolower(static_cast<unsigned char>(c))); }
bool Matches(std::string_view label, std::string_view text) { return text.empty() || !std::ranges::search(label, text, {}, Lower, Lower).empty(); }
bool StartsWith(std::string_view label, std::string_view text) { return std::ranges::starts_with(label, text, {}, Lower, Lower); }
// Index individual operations for search and group them by kind in the menu.
struct AddEntry {
    action::nodes::NodeSpec Node;
    std::string Title, Group, Groups;
    bool Operation{};
};
bool IsOp(const AddEntry &entry) { return std::holds_alternative<action::nodes::OpNode>(entry.Node); }
// Order definitions by group, with operations after each kind and built-ins before MaterialX nodes.
const std::vector<AddEntry> &FixedEntries() {
    static const auto entries = [] {
        std::vector<AddEntry> entries;
        const auto add = [&](action::nodes::NodeSpec node, std::string_view title, std::string_view group) { entries.push_back({std::move(node), std::string{title}, std::string{group}, std::format("{} >", group)}); };
        const auto add_ops = [&](const OpGroup &group) {
            for (const auto op : group.Ops) {
                if (ml::ModelNodesBuilt || !IsModelOp(Ops().Ops[op].Node)) add(action::nodes::OpNode{std::string{Ops().Ops[op].Node}}, Ops().Ops[op].Title, group.Title);
            }
        };
        for (uint8_t group = 0u; group < uint8_t(std::size(GroupNames)); ++group) {
            ForEachKind([&]<typename K> {
                if constexpr (Kind<K>.Added && (ml::ModelNodesBuilt || !Kind<K>.Model)) {
                    if (Kind<K>.Group != KindGroup(group)) return;
                    add(action::nodes::KindNode{KindOf<K>}, KindTitles[KindOf<K>], GroupNames[group]);
                    if constexpr (Operated<K>) {
                        for (const auto op : field::EnumValues<decltype(K::Operation)>) entries.push_back({action::nodes::KindNode{KindOf<K>, uint32_t(op)}, field::EnumLabel(op), GroupNames[group], std::format("{} > {} >", GroupNames[group], KindTitles[KindOf<K>]), true});
                    }
                }
            });
            for (uint16_t builtin = 0u; builtin < BuiltinSubgraphs.size(); ++builtin) {
                if (BuiltinSubgraphs[builtin].Group == KindGroup(group) && (ml::ModelNodesBuilt || !BuiltinSubgraphs[builtin].Model)) add(action::nodes::BuiltinSubgraphNode{BuiltinSubgraphId(builtin)}, BuiltinSubgraphs[builtin].Name, GroupNames[group]);
            }
            if (const auto ops = std::ranges::find(Ops().Groups, std::string_view{GroupNames[group]}, &OpGroup::Title); ops != Ops().Groups.end()) add_ops(*ops);
        }
        for (const auto &group : Ops().Groups) {
            if (!std::ranges::contains(GroupNames, group.Title, [](const char *name) { return std::string_view{name}; })) add_ops(group);
        }
        return entries;
    }();
    return entries;
}
// Exclude recursive subgraph choices and restrict null graphs to ops.
std::vector<const AddEntry *> AddableEntries(const state::Registry &r, state::Entity graph, std::vector<AddEntry> &own) {
    const bool ops = graph == state::Null, only_ops = !ops && TakesOnlyOps(r, graph), audio = !ops && r.all_of<AudioGraph>(graph);
    std::vector<const AddEntry *> entries;
    for (const auto &entry : FixedEntries())
        if (action::nodes::IsAudio(entry.Node) == audio && (!ops || IsOp(entry)) && (!only_ops || action::nodes::IsOps(r, entry.Node))) entries.push_back(&entry);
    if (ops || audio) return entries;
    for (const auto subgraph : SortedEntities(r.view<const Subgraph, const GraphNodes>())) {
        if (!Uses(r, subgraph, graph) && (!only_ops || HoldsOnlyOps({&r, subgraph}))) own.push_back({action::nodes::UserSubgraphNode{subgraph}, r.get<const Name>(subgraph).Value, "Subgraphs", "Subgraphs >"});
    }
    for (const auto &entry : own) entries.push_back(&entry);
    return entries;
}
// Match titles and MaterialX names case-insensitively and rank prefix matches first.
std::vector<const AddEntry *> SearchEntries(std::span<const AddEntry *const> entries, std::string_view text) {
    const auto node_of = [](const AddEntry &entry) { return IsOp(entry) ? std::string_view{std::get<action::nodes::OpNode>(entry.Node).Node} : std::string_view{}; };
    std::vector<const AddEntry *> found;
    for (const auto *entry : entries)
        if (Matches(entry->Title, text) || (IsOp(*entry) && Matches(node_of(*entry), text))) found.push_back(entry);
    std::ranges::stable_partition(found, [&](const AddEntry *entry) { return StartsWith(entry->Title, text) || (IsOp(*entry) && StartsWith(node_of(*entry), text)); });
    return found;
}

int MoveHighlight(ImGuiInputTextCallbackData *data) {
    *static_cast<int *>(data->UserData) += data->EventKey == ImGuiKey_DownArrow ? 1 : -1;
    return 0;
}
struct Search {
    std::string_view Text;
    int Previous;
    bool Enter;
};
Search SearchField(NodesPanel &panel) {
    if (IsWindowAppearing()) {
        panel.Search = {};
        panel.SearchHighlight = 0;
        SetKeyboardFocusHere();
    }
    const auto previous = panel.SearchHighlight;
    SetNextItemWidth(GetFontSize() * 14.f);
    const bool enter = InputTextWithHint("##Search", "Search", panel.Search.data(), panel.Search.size(), ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_CallbackHistory, MoveHighlight, &panel.SearchHighlight);
    if (IsItemEdited()) panel.SearchHighlight = 0;
    return {panel.Search.data(), previous, enter};
}

// Use port IDs for subgraphs and socket indices otherwise.
struct LinkingEntry {
    action::nodes::NodeSpec Node;
    uint16_t Socket;
    graph::Socket Shown;
    std::string Groups;
    const char *SocketName;
    std::string Label;
};
void AppendSockets(const state::Registry &r, const AddEntry &entry, std::vector<LinkingEntry> &sockets) {
    const auto add = [&](uint16_t socket, graph::Socket shown, const char *name) { sockets.push_back({entry.Node, socket, shown, entry.Title + " >", name, entry.Title + " " + name}); };
    const auto add_ports = [&](SubgraphRef subgraph) {
        for (const auto &port : subgraph.Registry->get<const SubgraphInterface>(subgraph.Entity).Ports) add(port.Id, PortSocket(*subgraph.Registry, subgraph.Entity, port, port.Direction), port.Name.c_str());
    };
    std::visit(
        overloaded{
            [&](const action::nodes::KindNode &node) {
                const auto kind_sockets = KindSockets(node.Kind);
                for (uint16_t s = 0u; s < uint16_t(kind_sockets.size()); ++s) add(s, kind_sockets[s], LabelOf(kind_sockets[s]));
            },
            [&](const action::nodes::OpNode &node) {
                const auto &op = *std::ranges::find(Ops().Ops, node.Node, &OpEntry::Node);
                const auto made = *MakeOp(node.Node);
                const auto &definition = *DefinitionOf(made.Node);
                const bool varies = OpVaries(definition, Op{}, [](uint16_t) { return OpInput::Unset; });
                for (uint16_t s = 0u; s < uint16_t(definition.Sockets.size()); ++s) {
                    auto socket = definition.Sockets[s];
                    if (s >= definition.Inputs) {
                        socket.Varies = varies;
                        if (made.Node != node.Node) socket.Types = TypeBit(*DataTypeOf(*made.Output));
                    }
                    add(s, socket, op.Labels[s].c_str());
                }
            },
            [&](const action::nodes::UserSubgraphNode &node) { add_ports({&r, node.SubgraphEntity}); },
            [&](const action::nodes::BuiltinSubgraphNode &node) { add_ports(BuiltinSubgraph(node.SubgraphId)); },
        },
        entry.Node
    );
}
const std::vector<LinkingEntry> &FixedSockets() {
    static const auto sockets = [] {
        std::vector<LinkingEntry> sockets;
        for (const auto &entry : FixedEntries())
            if (!entry.Operation) AppendSockets(BuiltinSubgraphRegistry(), entry, sockets);
        return sockets;
    }();
    return sockets;
}
constexpr int ResultRows{10};
// Return the clicked row or the highlighted row on Enter and close the popup.
std::optional<int> DrawResults(int count, float width, int &highlight, int previous, bool enter, auto &&texts) {
    highlight = std::max(0, std::min(highlight, count - 1));
    const float rows = float(std::min(count, ResultRows));
    BeginChild("##results", {width, rows > 0.f ? rows * GetTextLineHeightWithSpacing() : 1.f}, ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
    std::optional<int> picked;
    for (int i = 0; i < count; ++i) {
        PushID(i);
        const auto at = GetCursorScreenPos();
        if (Selectable("##entry", i == highlight)) picked = i;
        PopID();
        SetCursorScreenPos(at);
        const auto [groups, label] = texts(i);
        TextDisabled("%s", groups);
        SameLine();
        TextUnformatted(label);
        if (i == highlight && highlight != previous) SetScrollHereY();
    }
    EndChild();
    if (enter && count > 0) picked = highlight;
    if (picked) CloseCurrentPopup();
    return picked;
}
// List ops last within each group.
const AddEntry *DrawEntryMenus(std::span<const AddEntry *const> entries) {
    const AddEntry *picked = nullptr;
    for (size_t first = 0u; first < entries.size();) {
        const auto &group = entries[first]->Group;
        const auto last = size_t(std::ranges::find_if(entries.subspan(first), [&](const AddEntry *entry) { return entry->Group != group; }) - entries.begin());
        if (BeginMenu(group.c_str())) {
            bool others = false;
            for (size_t i = first; i < last; ++i) {
                const auto &entry = *entries[i];
                if (entry.Operation) continue;
                if (IsOp(entry) && std::exchange(others, false)) Separator();
                others = others || !IsOp(entry);
                PushID(int(i));
                if (MenuItem(entry.Title.c_str())) picked = &entry;
                PopID();
            }
            EndMenu();
        }
        first = last;
    }
    return picked;
}
const AddEntry *DrawEntryChoice(std::span<const AddEntry *const> entries, NodesPanel &panel) {
    const auto search = SearchField(panel);
    if (search.Text.empty()) return DrawEntryMenus(entries);
    const auto found = SearchEntries(entries, search.Text);
    const auto picked = DrawResults(int(found.size()), GetFontSize() * 22.f, panel.SearchHighlight, search.Previous, search.Enter, [&](int i) { return std::pair{found[i]->Groups.c_str(), found[i]->Title.c_str()}; });
    return picked ? found[size_t(*picked)] : nullptr;
}

void DrawAddMenu(const state::Registry &r, NodesPanel &panel, const NodeView &view, bool interactive) {
    if (!BeginPopup("##AddNode")) return;
    const auto graph = view.Graph;
    const auto count = uint32_t(view.Nodes.size());
    std::vector<AddEntry> own;
    const auto entries = AddableEntries(r, graph, own);
    if (panel.Linking && panel.DragNode < count) {
        const auto search = SearchField(panel);
        const bool only_ops = TakesOnlyOps(r, graph), audio = r.all_of<AudioGraph>(graph);
        const auto held = NodeSockets(view, panel.DragNode)[panel.DragSocket];
        std::vector<LinkingEntry> own_sockets;
        for (const auto &entry : own) AppendSockets(r, entry, own_sockets);
        std::vector<const LinkingEntry *> sockets;
        for (const auto *offered : {&FixedSockets(), &std::as_const(own_sockets)}) {
            for (const auto &socket : *offered) {
                if ((!only_ops || action::nodes::IsOps(r, socket.Node)) && action::nodes::IsAudio(socket.Node) == audio && Joins(held, socket.Shown) && Matches(socket.Label, search.Text)) sockets.push_back(&socket);
            }
        }
        float width = GetFontSize() * 14.f;
        for (const auto *socket : sockets) width = std::max(width, CalcTextSize(socket->Label.c_str()).x + GetFontSize() * 2.f);
        const auto picked = DrawResults(int(sockets.size()), width, panel.SearchHighlight, search.Previous, search.Enter, [&](int i) { return std::pair{sockets[i]->Groups.c_str(), sockets[i]->SocketName}; });
        if (picked && interactive) {
            const auto &socket = *sockets[*picked];
            action::Emit(action::nodes::AddNode{graph, socket.Node}, action::Phase::Stage);
            // Connect the newly active node on the next frame.
            const auto item = view.Nodes[panel.DragNode].Item;
            const auto held_id = SocketId(view, panel.DragNode, panel.DragSocket);
            panel.LinkingAdd = held.Direction == SocketDirection::Out ? action::nodes::Link{graph, item, held_id, state::Null, socket.Socket} : action::nodes::Link{graph, state::Null, socket.Socket, item, held_id};
            panel.LinkingActive = ActiveNodeOf(r, graph);
        }
    } else if (const auto *picked = DrawEntryChoice(entries, panel); picked && interactive) {
        action::Emit(action::nodes::AddNode{graph, picked->Node});
        Grab(panel, count, panel.AddAt);
    }
    if (IsKeyPressed(ImGuiKey_Escape)) CloseCurrentPopup();
    EndPopup();
}

void DrawPortPicker(const state::Registry &r, NodesPanel &panel, const PageScreen &graph, bool interactive) {
    if (panel.PickNode == NoNode) return;
    const auto &view = graph.Page.View;
    if (!BeginPopup("##PickPort")) {
        // Preserve the original link on cancellation.
        panel.PickNode = NoNode;
        if (panel.Drag != NodeDrag::Wire) panel.DetachNode = NoNode;
        return;
    }
    const auto node = panel.PickNode;
    if (node < view.Nodes.size() && panel.DragNode < view.Nodes.size()) {
        for (const auto s : LinkingSockets(r, graph, panel.DragNode, panel.DragSocket, node, panel.PickTray)) {
            if (MenuItem(LabelOf(view, node, s)) && interactive) Connect(r, panel, view, node, s);
        }
    } else {
        CloseCurrentPopup();
    }
    if (IsKeyPressed(ImGuiKey_Escape)) CloseCurrentPopup();
    EndPopup();
}

void RecordHover(const state::Registry &r, const NodesPanel &panel, const NodePage &page, const Hit &hit) {
    if (hit.Type == HitType::None) return;
    const auto &view = page.View;
    const auto &node = view.Nodes[hit.Node];
    const auto entity = node.Item;
    const auto kind = node.Kind;
    const auto *type = view.Authored ? node.Type : ItemLabel(r, node.Item);
    const auto *op = view.Authored && kind == KindOf<Op> ? &view.Authored->get<const Op>(entity) : nullptr;
    const auto declaration = op ? view.Declarations[hit.Node] : std::nullopt;
    if (hit.Type == HitType::Node) {
        const auto *error = view.Authored ? FaultOf(r, page, entity) : nullptr;
        static std::string status;
        const bool computing = !error && view.Authored && ComputingModelResults(r, PathOf(page, entity));
        if (error) status = FaultText(*view.Authored, entity, *error);
        else if (computing) status = ComputingText;
        const auto *use = view.Authored ? view.Authored->try_get<const SubgraphNode>(entity) : nullptr;
        const auto *builtin_subgraph = use ? std::get_if<BuiltinSubgraphId>(&use->SubgraphId) : nullptr;
        const auto *help = op ? OpDoc(op->Node, declaration) : builtin_subgraph ? BuiltinSubgraphs[size_t(*builtin_subgraph)].Help :
                                                                                  nullptr;
        ui::Hovered = {.Label = view.Authored ? OperationTitle(*view.Authored, entity, kind) : type, .Path = type, .Type = type, .Help = help ? help : view.Authored ? KindSpecs[kind].Help :
                                                                                                                                                                       nullptr,
                       .Status = error || computing ? status.c_str() : nullptr};
    } else if (hit.Type == HitType::Parameters) {
        ui::Hovered = {.Label = "Parameters", .Path = type, .Help = "Hover to show the sockets of the node's value parameters. Drop a wire here to link it to one of them."};
    } else {
        const auto socket = NodeSockets(view, hit.Node)[hit.Socket];
        const auto *label = LabelOf(view, hit.Node, hit.Socket);
        const bool held = panel.DragNode == hit.Node && panel.DragSocket == hit.Socket;
        const bool dimmed = panel.Drag == NodeDrag::Wire && !held && !Accepts(r, view, panel.DragNode, panel.DragSocket, hit.Node, hit.Socket);
        const bool linked = socket.Direction == SocketDirection::In && IsLinked(view, hit.Node, hit.Socket);
        const auto *port = op ? DeclaredPort(op->Node, declaration, socket.Name, socket.Direction == SocketDirection::In) : nullptr;
        ui::Hovered = {
            .Label = view.Authored || *label ? label : "Reference",
            .Path = type,
            .Type = SocketTypeText(socket),
            // Show link controls instead of help for an overridden parameter.
            .Help = !view.Authored ? "Reference to a document item" : socket.Multi ? "Accepts any number of links. They apply in order from top to bottom. Drag a link along the socket to reorder it." :
                linked                                                             ? "Drag to move this link to another input. Drop it on empty canvas to unlink." :
                kind == KindOf<SubgraphNode>                                       ? "Named subgraph interface port" :
                op                                                                 ? (port && !port->Doc.empty() ? port->Doc.c_str() : nullptr) :
                                                                                     SocketHelps[SocketFirst[kind] + hit.Socket],
            .Status = dimmed ? "Cannot link with the held wire" : linked ? "Linked" :
                                                                           nullptr,
        };
    }
}

void DrawCanvas(const state::Registry &r, FrameState &frame, NodesPanel &panel, const NodeTheme &theme, NodePage &page, bool interactive) {
    const auto &io = GetIO();
    const auto &view = page.View;
    const auto &nodes = view.Nodes;
    if ((panel.Drag == NodeDrag::Move || panel.Drag == NodeDrag::Wire || (panel.Drag == NodeDrag::Grab && panel.DragNode != NoNode)) && panel.DragNode >= nodes.size()) panel.Drag = NodeDrag::None;
    if (panel.DetachNode != NoNode && (panel.DetachNode >= nodes.size() || panel.DetachSlot >= SlotsOf(view, panel.DetachNode))) {
        panel.DetachNode = NoNode;
        if (panel.Drag == NodeDrag::Wire) panel.Drag = NodeDrag::None;
    }
    const auto origin = GetCursorScreenPos();
    const auto size = GetContentRegionAvail();
    InvisibleButton("##canvas", {std::max(size.x, 1.f), std::max(size.y, 1.f)}, ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
    const auto end = GetItemRectMax();
    const auto mouse = io.MousePos;
    panel.Hovered = IsItemHovered() || (IsItemActive() && ImRect{origin, end}.Contains(mouse));
    SetItemKeyOwner(ImGuiKey_MouseWheelY);
    auto &canvas = panel.Canvas;
    if (interactive) {
        if (panel.Hovered) {
            const auto wheel = std::exchange(frame.PreciseWheelDelta, vec2{0});
            const auto magnification = std::exchange(frame.Magnification, 0.f);
            const bool pan = frame.PreciseScrolling && !io.KeyCtrl && !io.KeySuper;
            if (pan) canvas.Offset = vec2{Im(canvas.Offset) + Im(wheel) * TrackpadPoints};
            const float steps = pan ? 0.f : wheel.y * (frame.PreciseScrolling ? TrackpadPoints / TrackpadStepPoints : 1.f);
            if (const auto zoom = std::clamp(canvas.Zoom * std::pow(ZoomStep, steps) * (1.f + magnification), MinZoom, MaxZoom); zoom != canvas.Zoom) {
                const auto at = (mouse - origin - Im(canvas.Offset)) / canvas.Zoom;
                canvas.Offset = vec2{mouse - origin - at * zoom};
                canvas.Zoom = zoom;
            }
        }
        if (panel.Drag == NodeDrag::None && panel.Hovered && IsMouseClicked(ImGuiMouseButton_Middle)) panel.Drag = NodeDrag::Pan;
        if (panel.Drag == NodeDrag::Pan) {
            if (IsMouseDown(ImGuiMouseButton_Middle)) canvas.Offset = vec2{Im(canvas.Offset) + io.MouseDelta};
            else panel.Drag = NodeDrag::None;
        }
    }
    canvas.Offset = {std::min(canvas.Offset.x, 0.f), std::min(canvas.Offset.y, 0.f)};
    const float cell = CellOf(theme);
    const float margin = CanvasMargin * cell * canvas.Zoom;
    const bool restyled = page.Theme != theme.Sizes || page.Cell != cell || page.Font != GetFontSize();
    const bool rebuilt = std::exchange(page.Rebuilt, false);
    const bool relaid = (rebuilt || restyled) && Measure(page, theme, cell, restyled);
    // Identical text and wires can belong to different graphs with different manual positions.
    if (const auto cells = r.Resources.get<const GraphChanges>().CellsRevision; relaid || rebuilt || page.Cells != cells) {
        Arrange(r, page, relaid);
        page.Cells = cells;
    }
    PageScreen graph{theme, origin + Im(canvas.Offset) + ImVec2{margin, margin}, cell * canvas.Zoom, canvas.Zoom, NoNode, page};
    if (panel.Expanded < nodes.size() && page.Rows[panel.Expanded].Tray > 0u) graph.Expanded = panel.Expanded;
    const auto top = RowAt(graph, origin.y), bottom = RowAt(graph, end.y);
    ForEachIn(page.Nodes, top, bottom, [&](uint32_t n) { graph.Shown.push_back(n); });
    if (graph.Expanded != NoNode) graph.Shown.push_back(graph.Expanded);
    SortUnique(graph.Shown);
    ForEachIn(page.Wires, top, bottom, [&](uint32_t slot) { graph.ShownWires.push_back(slot); });
    // Include wires to the expanded tray even below the measured box.
    if (graph.Expanded != NoNode) {
        for (auto slot = view.InputFirst[graph.Expanded]; slot < view.InputFirst[graph.Expanded + 1u]; ++slot) {
            if (view.Wires[slot].FromNode != NoNode) graph.ShownWires.push_back(slot);
        }
    }
    SortUnique(graph.ShownWires);
    const bool wiring = panel.Drag == NodeDrag::Wire;
    if (wiring || panel.PickNode != NoNode) {
        graph.DetachNode = panel.DetachNode;
        graph.DetachSlot = panel.DetachSlot;
    }
    const auto hit = panel.Hovered ? HitTest(graph, mouse) : Hit{};
    std::optional<ImVec2> drop_at;
    if (wiring && hit.Type == HitType::Socket && NodeSockets(view, hit.Node)[hit.Socket].Multi && Accepts(r, view, panel.DragNode, panel.DragSocket, hit.Node, hit.Socket)) {
        const auto at = SocketAt(graph, hit.Node, hit.Socket);
        const auto shown = ShownLinks(graph, hit.Node, hit.Socket);
        graph.DropNode = hit.Node;
        graph.DropSocket = hit.Socket;
        for (uint32_t k = 0u; k < shown; ++k) graph.DropIndex += MultiAt(graph, at, k, shown).y < mouse.y;
        drop_at = MultiAt(graph, at, graph.DropIndex, shown + 1u);
    }
    if (panel.Drag == NodeDrag::None || wiring) RecordHover(r, panel, page, hit);
    // Limit selection on read-only built-in pages to panel inspection.
    const bool editable = &AuthoredOf(r, view) == &r;
    const auto inspected = editable ? NoNode : NodeOf(view, panel.Canvas.Inspected);
    const auto selected = [&] {
        if (editable) return SelectedNodes(r, view);
        std::vector<uint32_t> nodes_of;
        for (uint32_t n = 0u; n < nodes.size(); ++n)
            if (panel.Canvas.Inspected != state::Null && nodes[n].Item == panel.Canvas.Inspected) nodes_of.push_back(n);
        return nodes_of;
    }();
    const bool holding = (panel.Drag == NodeDrag::Move && panel.Moved) || (panel.Drag == NodeDrag::Grab && panel.DragNode != NoNode);
    const bool holds_one = holding && selected == std::vector{panel.DragNode};
    const auto dock = holds_one && panel.Hovered ? DockOf(r, graph, panel.DragNode, mouse) : Dock{};
    const auto insert = holds_one && dock.Links.empty() ? InsertTarget(graph, panel.DragNode) : std::nullopt;
    if (interactive && editable) Interact(r, panel, graph, selected, hit, insert, dock);
    if (interactive && !editable && panel.Hovered && IsMouseClicked(ImGuiMouseButton_Left)) panel.Canvas.Inspected = hit.Type == HitType::Node || hit.Type == HitType::Parameters ? nodes[hit.Node].Item : state::Null;
    const bool stays_open = graph.Expanded != NoNode && (TrayRect(graph, graph.Expanded).Contains(mouse) || (wiring && panel.DragNode == graph.Expanded) || panel.PickNode == graph.Expanded);
    if (hit.Type == HitType::Parameters) panel.Expanded = hit.Node;
    else if (!stays_open) panel.Expanded = NoNode;
    const bool idle = panel.Drag == NodeDrag::None && !wiring;
    const auto target = panel.Drag == NodeDrag::None ? std::nullopt : insert;

    auto &draw = *GetWindowDrawList();
    const auto zoom = canvas.Zoom;
    const auto &colors = theme.Colors;
    const auto shown_types = [&](uint32_t n, uint16_t s) { return view.ShownTypes[view.SocketFirst[n] + s]; };
    draw.PushClipRect(origin, end, true);
    draw.AddRectFilled(origin, end, U32(colors.Background));
    const auto grid = U32(colors.Grid), coarse_grid = U32(colors.CoarseGrid);
    const auto coarse = int32_t(std::max<uint8_t>(theme.Sizes.CoarseGridCells, 1u));
    const auto grid_min = ImMax(origin, graph.Origin);
    for (auto i = std::max(0, int32_t(std::floor((origin.x - graph.Origin.x) / graph.Step))); graph.Origin.x + float(i) * graph.Step < end.x; ++i) {
        const float x = graph.Origin.x + float(i) * graph.Step;
        if (x >= origin.x) draw.AddLine({x, grid_min.y}, {x, end.y}, i % coarse == 0 ? coarse_grid : grid);
    }
    for (auto i = std::max(0, int32_t(std::floor((origin.y - graph.Origin.y) / graph.Step))); graph.Origin.y + float(i) * graph.Step < end.y; ++i) {
        const float y = graph.Origin.y + float(i) * graph.Step;
        if (y >= origin.y) draw.AddLine({grid_min.x, y}, {end.x, y}, i % coarse == 0 ? coarse_grid : grid);
    }
    const float thickness = std::max(theme.Sizes.WireWidth * zoom, 1.f);
    PushFont(nullptr, GetStyle().FontSizeBase * zoom);
    const auto font_size = GetFontSize();
    const float spacing = theme.Sizes.LabelSpacing * zoom, label_reach = float(theme.Sizes.MaxLabelCells) * graph.Step;
    const auto draw_label = [&](ImVec2 min, ImVec2 max, const char *text, vec4 color, bool right) {
        if (const float width = CalcTextSize(text).x; right && width <= max.x - min.x) min.x = max.x - width;
        PushStyleColor(ImGuiCol_Text, ImVec4{color.x, color.y, color.z, color.w});
        RenderTextEllipsis(&draw, min, max, max.x, text, nullptr, nullptr);
        PopStyleColor();
    };
    const auto active_node = editable ? ActiveIndex(r, view) : inspected;
    const auto draw_node = [&](uint32_t n) {
        const auto &node = nodes[n];
        const auto entity = node.Item;
        const auto kind = node.Kind;
        const auto [min, max] = RectOf(graph, n);
        const float labels_min = min.x + (graph.Page.Boxes[n].In ? graph.Step : 0.f), labels_max = max.x - (graph.Page.Boxes[n].Out ? graph.Step : 0.f);
        const auto &rows = graph.Page.Rows[n];
        const bool expanded = n == graph.Expanded;
        const float rounding = theme.Sizes.Rounding * zoom, pad = theme.Sizes.TitlePadding * zoom;
        draw.AddRectFilled(min, max, U32(expanded ? vec4{colors.Node.x, colors.Node.y, colors.Node.z, 1.f} : colors.Node), rounding);
        const float title_end = min.y + graph.Step - theme.Sizes.Margin * zoom;
        draw.AddRectFilled(min, {max.x, title_end}, U32(n == view.DisplayNode ? colors.DisplayedTitle : colors.*GroupColors[view.Authored ? uint8_t(KindSpecs[kind].Group) : uint8_t(KindGroup::Sources)]), rounding, ImDrawFlags_RoundTop);
        draw_label({min.x + pad, (min.y + title_end - font_size) * .5f}, {max.x - pad, (min.y + title_end + font_size) * .5f}, node.Title.c_str(), colors.Title, false);
        const auto sockets = NodeSockets(view, n);
        const auto inputs = InputsOf(view, n);
        const auto *fault = view.Authored ? FaultOf(r, page, entity) : nullptr;
        const bool erring = fault != nullptr;
        const bool is_selected = std::ranges::binary_search(selected, n), active = is_selected && active_node != NoNode && entity == nodes[active_node].Item;
        const auto fault_color = fault && *fault == NodeFault::NotFound ? colors.Warning : colors.Error;
        const bool computing = !erring && view.Authored && ComputingModelResults(r, PathOf(page, entity));
        const auto border = active ? colors.Active : is_selected ? colors.Selected :
            erring                                               ? fault_color :
            computing                                            ? colors.Warning :
                                                                   colors.Border;
        draw.AddRect(min, max, U32(border), rounding, erring || computing || active || is_selected ? theme.Sizes.HighlightBorderWidth : theme.Sizes.BorderWidth, ImDrawFlags_StrokeCenter);
        if (erring && (active || is_selected)) draw.AddRect(min + ImVec2{3.f, 3.f}, max - ImVec2{3.f, 3.f}, U32(fault_color), rounding, 1.f);
        if (expanded) {
            const auto tray = TrayRect(graph, n);
            draw.AddRectFilled(tray.Min, tray.Max, U32(colors.Tray), rounding);
            draw.AddRect(tray.Min, tray.Max, U32(colors.Outline), rounding, theme.Sizes.OutlineWidth);
        }
        for (uint16_t s = 0u; s < uint16_t(sockets.size()); ++s) {
            if (!VisibleSocket(view, n, s)) continue;
            const bool parameter = s < inputs && InTray(view, n, s);
            if (parameter && !expanded) continue;
            const auto at = SocketAt(graph, n, s);
            const bool held = wiring && panel.DragNode == n && panel.DragSocket == s;
            const bool dimmed = wiring && !held && !Accepts(r, view, panel.DragNode, panel.DragSocket, n, s);
            const bool hovered = hit.Type == HitType::Socket && hit.Node == n && hit.Socket == s && !dimmed;
            DrawSocket(draw, theme, at, theme.Sizes.SocketRadius * zoom, MultiHalf * graph.Step, sockets[s], dimmed ? colors.Dimmed : SocketColor(colors, shown_types(n, s)), hovered);
            const auto color = dimmed ? colors.DimmedLabel : parameter ? colors.ParameterLabel :
                                                                         colors.Label;
            const float top = at.y - font_size * .5f, bottom = at.y + font_size * .5f;
            if (s < inputs) draw_label({labels_min + spacing + (parameter ? theme.Sizes.ParameterIndent * zoom : 0.f), top}, {std::min(labels_min + label_reach, labels_max) - spacing, bottom}, LabelOf(view, n, s), color, false);
            else draw_label({std::max(labels_max - label_reach, labels_min) + spacing, top}, {labels_max - spacing, bottom}, LabelOf(view, n, s), color, true);
        }
        if (rows.Tray > 0u && !expanded) {
            const auto at = TrayAt(graph, n);
            const auto label = TrayLinks(view, n);
            const bool linked = !label.empty();
            const bool dimmed = wiring && LinkingSockets(r, graph, panel.DragNode, panel.DragSocket, n, true).empty();
            const bool hovered = hit.Type == HitType::Parameters && hit.Node == n && !dimmed;
            const auto color = dimmed ? colors.Dimmed : hovered ? colors.Hovered :
                linked                                          ? colors.ChevronLinked :
                                                                  colors.Chevron;
            const float chevron = theme.Sizes.SocketRadius * zoom;
            const ImVec2 a{at.x - chevron * .7f, at.y - chevron}, b{at.x - chevron * .7f, at.y + chevron}, c{at.x + chevron * .9f, at.y};
            draw.AddTriangleFilled(a, c, b, U32(color));
            draw.AddTriangle(a, c, b, U32(colors.Outline), theme.Sizes.OutlineWidth);
            draw_label({labels_min + spacing, at.y - font_size * .5f}, {std::min(labels_min + label_reach, labels_max) - spacing, at.y + font_size * .5f}, linked ? label.c_str() : UnlinkedTray, color, false);
        }
    };
    for (const auto n : graph.Shown) {
        if (n != graph.Expanded) draw_node(n);
    }
    if (graph.Expanded != NoNode) draw_node(graph.Expanded);
    PopFont();
    // Draw wires above nodes because ports lie inside their bounds.
    // Highlight insertion targets, detachable links and links from the hovered output.
    const bool over_input = idle && hit.Type == HitType::Socket && hit.Socket < InputsOf(view, hit.Node);
    const bool over_output = idle && hit.Type == HitType::Socket && !over_input;
    const auto hovered_slot = over_input ? SlotOf(view, hit.Node, hit.Socket, hit.Index) : uint16_t{};
    ForEachWire(graph, [&](Wire wire, NodeLink link, uint32_t node, uint16_t slot) {
        const bool lit = (target && target->ToNode == node && target->ToSlot == slot) || (over_input && hit.Node == node && hovered_slot == slot) || (over_output && link == NodeLink{hit.Node, hit.Socket});
        const auto from = shown_types(link.FromNode, link.FromSocket);
        const auto color = lit ? colors.WireHighlight : SocketColor(colors, from);
        DrawWire(draw, wire, U32(color), lit ? thickness * 1.5f : thickness);
        // Mark a converted link's end.
        const auto socket = SlotSocket(view, node, slot);
        if (NodeSockets(view, node)[socket].Converts & from) {
            const auto at = SlotAt(graph, node, slot);
            const float radius = theme.Sizes.SocketRadius * zoom;
            draw.AddCircleFilled(at, radius * .55f, U32(SocketColor(colors, from)));
            draw.AddCircle(at, radius * 1.5f, U32(SocketColor(colors, shown_types(node, socket))), 0, thickness);
        }
    });
    for (const auto &link : dock.Links) {
        if (panel.Drag == NodeDrag::None) break;
        const ImVec2 at = SocketAt(graph, dock.Node, link.first), half{graph.Step * .5f, graph.Step * .5f};
        draw.AddRectFilled(at - half, at + half, U32(colors.BoxSelect));
        draw.AddRect(at - half, at + half, U32(colors.BoxSelectBorder));
    }
    if (wiring) {
        const auto socket = SocketAt(graph, panel.DragNode, panel.DragSocket);
        const auto held = NodeSockets(view, panel.DragNode)[panel.DragSocket];
        const bool out = held.Direction == SocketDirection::Out;
        std::vector<ImVec2> wire{out ? socket : mouse};
        CurveTo(wire, out ? drop_at.value_or(mouse) : socket, theme.Sizes.WireCurving);
        DrawWire(draw, wire, U32(SocketColor(colors, shown_types(panel.DragNode, panel.DragSocket))), thickness);
    }
    if (panel.Drag == NodeDrag::Box) {
        const auto press = Im(panel.Press);
        const auto box_min = ImMin(press, mouse), box_max = ImMax(press, mouse);
        draw.AddRectFilled(box_min, box_max, U32(colors.BoxSelect));
        draw.AddRect(box_min, box_max, U32(colors.BoxSelectBorder));
    }
    draw.PopClipRect();
    if (view.Authored) {
        if (editable) DrawAddMenu(r, panel, view, interactive);
    } else {
        BeginDisabled(!interactive);
        if (BeginPopup("##AddNode")) {
            DrawSceneAddMenu(r, view.Graph);
            EndPopup();
        }
        if (BeginPopup("##NodeMenu")) {
            if (panel.ContextNode < nodes.size()) {
                if (panel.ContextSocket == UINT16_MAX) DrawSceneNodeMenu(r, panel, nodes[panel.ContextNode].Item);
                else if (panel.ContextSocket < NodeSockets(view, panel.ContextNode).size()) {
                    if (const auto *reference = std::get_if<SceneReference>(&BindingOf(view, panel.ContextNode, panel.ContextSocket))) DrawReferenceMenu(r, panel, *reference);
                }
            }
            EndPopup();
        }
        EndDisabled();
    }
    if (editable) DrawPortPicker(r, panel, graph, interactive);
}

template<typename K>
bool ObjectChoice(const state::Registry &r, const char *label, state::Entity &value) {
    bool changed = false;
    const auto current = r.valid(value) ? value : state::Null;
    const auto objects = [&] {
        std::vector<state::Entity> choices{state::Null};
        if constexpr (std::same_as<K, InstanceOnPoints>) {
            for (const auto e : SortedEntities(r.view<const SubgraphItems>()))
                if (IsSceneSubgraph(r, e)) choices.push_back(e);
        } else {
            for (const auto [e, geometry] : r.view<const ObjectGeometry>(state::Documents).each())
                if (DrawsMesh(r, geometry.Entity)) choices.push_back(e);
        }
        return choices;
    };
    const auto name = [&](state::Entity e) { return e == state::Null ? std::string{"None"} : GetName(r, e); };
    ui::ChoiceCombo(label, current, objects, name, [&](state::Entity e) {
        value = e;
        changed = true;
    });
    return changed;
}

// Commit the active text field on edit completion.
void TextField(NodesPanel &panel, const char *label, std::string_view text, auto &&emit) {
    const auto id = GetID(label);
    if (panel.NameEditId != id) {
        panel.NameEdit = {};
        text.copy(panel.NameEdit.data(), panel.NameEdit.size() - 1u);
    }
    InputText(label, panel.NameEdit.data(), panel.NameEdit.size());
    if (IsItemActive()) panel.NameEditId = id;
    if (!IsItemDeactivated()) return;
    panel.NameEditId = 0;
    if (IsItemDeactivatedAfterEdit()) emit(std::string{panel.NameEdit.data()});
}

template<auto M, auto... Nested>
bool ReadsLink(std::span<const Socket> linked) {
    const auto member = [] {
        if constexpr (sizeof...(Nested) == 0) return NoField;
        else return uint8_t(field::IndexOf<field::detail::First<Nested...>>);
    }();
    return std::ranges::any_of(linked, [&](Socket socket) { return socket.Carries(uint8_t(field::IndexOf<M>), member); });
}

template<typename F>
concept LeafParameter = std::same_as<F, AttributeName> || std::same_as<F, state::Entity> || std::same_as<F, mat3> || std::same_as<F, mat4> || TextParameter<F>;

template<typename K, auto... Prefix>
struct ParameterEdit : ui::FieldWidgets<Prefix...> {
    state::Registry &R;
    NodesPanel &Panel;
    state::Entity Node;
    const K &Value;
    const std::vector<Socket> &Linked;
    bool Interactive;
    const char *Status;

    template<auto... More>
    ParameterEdit<K, Prefix..., More...> Sub() const { return {{}, R, Panel, Node, Value, Linked, Interactive, nullptr}; }

    template<auto... Ms>
    auto Read() const { return field::Get<Prefix..., Ms...>(Value); }

    template<auto... Ms>
    bool Run(auto widget, bool delta_capable = false) {
        using F = action::detail::last_field<Prefix..., Ms...>;
        const bool reads_link = ReadsLink<Prefix..., Ms...>(Linked);
        Status = reads_link ? "Linked" : nullptr;
        BeginDisabled(reads_link);
        ChannelTarget target{};
        if constexpr (primitive::AnimatedShape<K>) {
            const auto offset = action::detail::FieldOffset<Prefix..., Ms...>();
            if constexpr (std::same_as<F, float> || std::same_as<F, std::optional<float>>) target = {state::Key<K>(), offset, 1};
            if constexpr (std::same_as<F, vec3> && std::same_as<K, primitive::Cube>) {
                const auto v = Read<Ms...>();
                if (v.x == v.y && v.x == v.z) target = {state::Key<K>(), offset, 1};
            }
            if constexpr (std::same_as<F, vec2> && std::same_as<K, primitive::Plane>) {
                bool changed = false;
                for (unsigned i = 0; i < 2; ++i) {
                    target = {state::Key<K>(), uint32_t(offset + i * sizeof(float)), 1};
                    changed |= ui::detail::RunField(R, Node, target, Read<Ms...>()[i], [&](float &v) { return DragFloat(primitive::PlaneDimensions[i], &v, .01f, primitive::MinSize, primitive::MaxSize, "%.3f m"); }, false, false, [&](action::Target, float v) {
                        auto next=Read<Ms...>();next[i]=v;
                        action::Emit(action::Update<vec2>{Node,state::Key<K>(),offset,next},action::Phase::Stage); });
                }
                EndDisabled();
                return changed;
            }
        }
        const bool changed = ui::detail::RunField(R, Node, target, Read<Ms...>(), widget, /*selection=*/false, delta_capable && action::DeltaField<F>, [&](action::Target, const F &v) {
            action::Emit(action::Update<action::UpdateValue<F>>{Node, state::Key<K>(), action::detail::FieldOffset<Prefix..., Ms...>(), action::ToUpdateValue(v)}, action::Phase::Stage);
        });
        EndDisabled();
        return changed;
    }

    template<auto M>
        requires LeafParameter<field::Type<M>>
    void Leaf() {
        using F = field::Type<M>;
        const char *label = field::ChainLabel<Prefix..., M>.c_str();
        if constexpr (std::same_as<F, mat3>) {
            for (unsigned i = 0; i < 3; ++i) {
                PushID(i);
                ui::detail::RunField(R, Node, ChannelTarget{}, Read<M>()[i], [&](vec3 &v) { return DragFloat3(i ? "##axis" : label, &v.x, .01f); }, false, false, [&](action::Target, const vec3 &v) { action::Emit(action::Update<vec3>{Node, state::Key<K>(), uint16_t(action::detail::FieldOffset<Prefix..., M>() + i * sizeof(vec3)), v}, action::Phase::Stage); });
                PopID();
            }
        } else if constexpr (std::same_as<F, mat4>) {
            Status = nullptr;
            const auto &m = field::Get<Prefix..., M>(Value);
            for (int row = 0; row < 4; ++row) {
                std::array values{m[0][row], m[1][row], m[2][row], m[3][row]};
                PushID(row);
                InputFloat4(row == 0 ? label : "##row", values.data(), "%.3f", ImGuiInputTextFlags_ReadOnly);
                PopID();
            }
        } else if constexpr (std::same_as<F, AttributeName> || TextParameter<F>) {
            static_assert(sizeof...(Prefix) == 0u, "A text parameter is a field of its node kind");
            const bool reads_link = ReadsLink<M>(Linked);
            Status = reads_link ? "Linked" : nullptr;
            BeginDisabled(reads_link);
            if constexpr (!std::same_as<F, std::filesystem::path>) {
                TextField(Panel, label, reads_link ? std::string_view{} : std::string_view{field::Get<M>(Value).data()}, [&](std::string edited) {
                    if (Interactive) action::Emit(action::nodes::SetTextParameter{Node, uint8_t(field::IndexOf<M>), std::move(edited)});
                });
            } else {
                static_assert(field::ChainSpecOf<M>.Files, "A file path parameter's spec names the picker's extensions");
                const auto &file = field::Get<M>(Value);
                BeginGroup();
                PushID(label);
                if (Button(reads_link ? "Linked" : file.empty() ? "Choose file..." :
                                                                  file.filename().c_str(),
                           {CalcItemWidth(), 0.f}) &&
                    Interactive) {
                    FileDialog::ShowOpen(field::ChainSpecOf<M>.Files, [node = Node](const std::filesystem::path &path) { action::Emit(action::nodes::TextParameterOf<M>(node, path)); });
                }
                PopID();
                SameLine(0.f, GetStyle().ItemInnerSpacing.x);
                TextUnformatted(label);
                EndGroup();
            }
            EndDisabled();
        } else {
            Run<M>([&](state::Entity &v) { return ObjectChoice<K>(R, label, v); });
        }
        if (IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ui::Hovered = {
                .Label = label,
                .Path = field::ChainPath<Prefix..., M>.c_str(),
                .Type = std::same_as<F, std::filesystem::path> ? "file path" : std::same_as<F, AttributeName> || TextParameter<F> ? "string" :
                                                                                                                                    field::TypeName<F>.c_str(),
                .Help = field::ChainSpecOf<Prefix..., M>.Help,
                .Status = Status,
            };
        }
    }
};

state::Entity ViewportObject(const state::Registry &r, state::Entity mesh) {
    const auto object = r.Resources.get<const PanelsState>().Nodes.Canvas.Object;
    if (const auto *geometry = r.try_get<const ObjectGeometry>(object); geometry && geometry->Entity == mesh) return object;
    for (const auto [e, geometry] : r.view<const ObjectGeometry>(state::Documents).each()) {
        if (geometry.Entity == mesh && InScene(r, e, FrameScene(r)) && !r.all_of<Hidden>(e)) return e;
    }
    return state::Null;
}

std::string SelectionText(const InlineSelection *selection) {
    if (!selection || selection->All) return "All elements";
    if (selection->Published) return "Published by the input";
    const std::array counts{selection->PointIds.empty() ? SelectedCount(selection->Vertices) : uint32_t(selection->PointIds.size()), SelectedCount(selection->Edges), SelectedCount(selection->Faces)};
    if (counts == std::array<uint32_t, 3>{}) return "No elements";
    return std::format("{} vertices, {} edges, {} faces", counts[0], counts[1], counts[2]);
}

// Show Done and Cancel during selection edits and return whether the start button appeared otherwise.
bool DrawSelectionTask(const state::Registry &r, action::nodes::EditSelection edit, auto &&ready, bool interactive) {
    const auto *task = r.try_get<const SelectionEditing>(state::Document);
    if (task && task->Node == edit.Node && task->Port == edit.Port) {
        if (Button("Done") && interactive) action::Emit(action::nodes::FinishSelection{});
        SameLine();
        if (Button("Cancel") && interactive) action::Cancel();
        return false;
    }
    BeginDisabled(edit.Object == state::Null || task || !ready());
    if (Button("Edit selection...") && interactive) action::Emit(std::move(edit));
    EndDisabled();
    ui::Describe("Edit selection...", "Select input vertices, edges or faces over the displayed result. Enter commits one undo step; Esc cancels.");
    SameLine();
    return true;
}
void DrawInlineSelection(const state::Registry &r, const NodePage &page, uint32_t node, bool interactive) {
    const auto &view = page.View;
    if (view.Nodes[node].Kind == KindOf<SubgraphNode>) return;
    const auto sockets = NodeSockets(view, node);
    const auto socket = std::ranges::find(sockets, true, &Socket::Selection);
    if (socket == sockets.end()) return;
    SeparatorText("Selection");
    const auto &a = AuthoredOf(r, view);
    const auto entity = view.Nodes[node].Item;
    const auto *selection = a.try_get<const InlineSelection>(entity);
    const bool linked = IsLinked(view, node, uint16_t(socket - sockets.begin()));
    if (&a != &r) return TextUnformatted(linked ? "Linked" : SelectionText(selection).c_str());
    if (linked) {
        TextDisabled("Linked");
        constexpr std::array Domains{Element::Vertex, Element::Edge, Element::Face};
        ui::ChoiceCombo("Domain", selection ? selection->Domain : NaturalDomainOf(r, entity), Domains, field::EnumLabel<Element>, [&](Element element) {
            auto changed = selection ? *selection : InlineSelection{.All = true};
            changed.Domain = element;
            if (interactive) action::Emit(action::nodes::SetInlineSelection{entity, std::make_unique<InlineSelection>(std::move(changed))});
        });
        ui::Describe("Domain", "Element domain the linked selection evaluates on, the elements the node acts on by default. A field of another domain converts to it.");
        return;
    }
    const bool every = !selection || selection->All;
    TextUnformatted(SelectionText(selection).c_str());
    const auto input_linked = [&] { return ResolveSocket(r, page.Path, InputOf(r, entity, 0u), true).Source.FromNode != state::Null; };
    if (!DrawSelectionTask(r, {entity, ViewportObject(r, page.Mesh), page.Path}, input_linked, interactive)) return;
    BeginDisabled(every);
    if (Button("All") && interactive) action::Emit(action::nodes::SetInlineSelection{entity, std::make_unique<InlineSelection>(InlineSelection{.Domain = selection->Domain, .All = true})});
    EndDisabled();
    ui::Describe("All", "Set the node's selection to all elements");
}

// Broadcast scalars, keep leading vector components and convert matrices through their diagonals or overlapping entries.
std::vector<uint32_t> ConvertLiteral(mx::Type from, std::span<const uint32_t> words, mx::Type to) {
    const auto columns = [](mx::Type type) {
        if (type == mx::Type::Matrix33) return 3u;
        if (type == mx::Type::Matrix44) return 4u;
        return 0u;
    };
    const auto read = [&](uint32_t i) {
        if (from == mx::Type::Integer) return double(std::bit_cast<int32_t>(words[i]));
        if (from == mx::Type::Boolean) return double(words[i]);
        return double(std::bit_cast<float>(words[i]));
    };
    const auto write = [&](double v) {
        if (to == mx::Type::Boolean) return uint32_t(v != 0.);
        if (to == mx::Type::Integer) return std::bit_cast<uint32_t>(std::isfinite(v) ? int32_t(std::clamp(v, double(INT32_MIN), double(INT32_MAX))) : 0);
        return std::bit_cast<uint32_t>(float(v));
    };
    const auto n = columns(from), m = columns(to);
    std::vector<double> components;
    for (uint32_t i = 0; i < (n ? n : uint32_t(words.size())); ++i) components.push_back(read(n ? i * n + i : i));
    // Default missing components to zero except alpha and diagonal entries, which default to one.
    const auto component = [&](uint32_t i) {
        if (components.size() == 1u) return components[0];
        if (i < components.size()) return components[i];
        return to == mx::Type::Color4 || m ? 1. : 0.;
    };
    std::vector<uint32_t> converted(mx::Words(to));
    if (!m) {
        for (uint32_t i = 0; i < converted.size(); ++i) converted[i] = write(component(i));
        return converted;
    }
    for (uint32_t row = 0; row < m; ++row) {
        for (uint32_t column = 0; column < m; ++column) {
            const bool shared = row < n && column < n;
            converted[row * m + column] = write(shared ? read(row * n + column) : row == column ? component(row) :
                                                                                                  0.);
        }
    }
    return converted;
}

FieldSpec PortSpec(mx::Type type, const mx::Port &port) {
    const bool described = port.Type == type;
    constexpr auto Infinity = std::numeric_limits<double>::infinity();
    const auto bound = [&](const std::optional<mx::Value> &value, double none) {
        const auto *bound_words = described && value ? std::get_if<std::vector<uint32_t>>(&*value) : nullptr;
        if (!bound_words || bound_words->empty()) return none;
        return type == mx::Type::Integer ? double(std::bit_cast<int32_t>(bound_words->front())) : double(std::bit_cast<float>(bound_words->front()));
    };
    const bool color = type == mx::Type::Color3 || type == mx::Type::Color4;
    return FieldSpec{
        .Min = bound(port.UiMin, -Infinity),
        .Max = bound(port.UiMax, Infinity),
        .SoftMin = bound(port.UiSoftMin, -Infinity),
        .SoftMax = bound(port.UiSoftMax, Infinity),
        .Speed = type == mx::Type::Integer ? 1.f : .01f,
        .Widget = color ? FieldWidget::Color : FieldWidget::Auto,
    };
}

// Return whether editing changed the literal's words.
bool DrawLiteral(const char *label, mx::Type type, std::span<uint32_t> words, const mx::Port &port) {
    const bool described = port.Type == type;
    if (described && !port.EnumNames.empty()) {
        const auto value = [&](size_t i) {
            std::vector<uint32_t> value(words.size());
            if (const auto *listed = i < port.EnumValues.size() ? std::get_if<std::vector<uint32_t>>(&port.EnumValues[i]) : nullptr) std::ranges::copy(*listed | std::views::take(value.size()), value.begin());
            else value[0] = uint32_t(i);
            return value;
        };
        size_t current = port.EnumNames.size();
        for (size_t i = 0; i < port.EnumNames.size(); ++i)
            if (std::ranges::equal(value(i), words)) current = i;
        bool changed = false;
        ui::ChoiceCombo(label, current, std::views::iota(size_t{0}, port.EnumNames.size()), [&](size_t i) { return i < port.EnumNames.size() ? port.EnumNames[i] : std::string{}; }, [&](size_t i) {
            std::ranges::copy(value(i), words.begin());
            changed = true; });
        return changed;
    }
    const auto spec = PortSpec(type, port);
    const auto edit = [&]<typename T> {
        T value;
        std::memcpy(&value, words.data(), sizeof(T));
        if (!ui::DrawField(label, value, spec)) return false;
        std::memcpy(words.data(), &value, sizeof(T));
        return true;
    };
    // Store matrices in row order.
    const auto edit_matrix = [&]<typename M, uint32_t N> {
        M value;
        for (uint32_t row = 0; row < N; ++row)
            for (uint32_t column = 0; column < N; ++column) value[column][row] = std::bit_cast<float>(words[row * N + column]);
        if (!ui::DrawField(label, value, spec)) return false;
        for (uint32_t row = 0; row < N; ++row)
            for (uint32_t column = 0; column < N; ++column) words[row * N + column] = std::bit_cast<uint32_t>(float(value[column][row]));
        return true;
    };
    switch (type) {
        case mx::Type::Boolean: {
            bool on = words[0] != 0u;
            if (!ui::DrawField(label, on, spec)) return false;
            words[0] = uint32_t(on);
            return true;
        }
        case mx::Type::Integer: return edit.template operator()<int32_t>();
        case mx::Type::Float: return edit.template operator()<float>();
        case mx::Type::Vector2: return edit.template operator()<vec2>();
        case mx::Type::Vector3:
        case mx::Type::Color3: return edit.template operator()<vec3>();
        case mx::Type::Vector4:
        case mx::Type::Color4: return edit.template operator()<vec4>();
        case mx::Type::Matrix33: return edit_matrix.template operator()<mat3, 3u>();
        case mx::Type::Matrix44: return edit_matrix.template operator()<mat4, 4u>();
        default: break;
    }
    std::unreachable(); // Numeric and matrix literals only
}

// The first key also authors an implicit socket default or a local override.
void DrawKeyedInput(const state::Registry &r, state::Entity e, ChannelTarget target, bool interactive, bool authored, auto widget, auto make) {
    if (!r.all_of<Animations>(state::Document)) {
        widget();
        return;
    }
    const auto key = animation::QueryChannel(r, {e, target}, animation::CurrentSeconds(r));
    ui::detail::RunWidget(key, widget, false, false, interactive, [&](auto) { action::Emit(make(), action::Phase::Stage); });
    ui::KeyDecorator(r, e, target, key, interactive, [&] {
        if (!authored) action::AddToGesture(make());
    });
}

void DrawOp(const state::Registry &r, NodesPanel &panel, const NodeView &view, uint32_t node, bool interactive) {
    using namespace action::nodes;
    const auto &lib = mx::Libraries();
    const auto entity = view.Nodes[node].Item;
    const auto &op = r.get<const Op>(entity);
    const auto &definition = *DefinitionOf(op.Node);
    const auto &entry = *FindOp(op.Node);
    const auto declaration = view.Declarations[node];
    const auto images = [&](bool none = true) {
        std::vector<state::Entity> choices(none, state::Null);
        AppendDocumentImages(r, choices, !definition.Filter);
        std::ranges::sort(choices.begin() + none, choices.end());
        return choices;
    };
    const auto set_input = [&](std::string_view input, OpInputValue value) { return SetOpInput{entity, std::string{input}, std::make_unique<OpInputValue>(std::move(value))}; };
    if (BeginCombo("Node", entry.Title.c_str(), ImGuiComboFlags_HeightLarge)) {
        std::vector<AddEntry> none;
        if (const auto *picked = DrawEntryChoice(AddableEntries(r, state::Null, none), panel); picked && interactive) action::Emit(ChangeOp{entity, std::get<action::nodes::OpNode>(picked->Node).Node});
        if (IsKeyPressed(ImGuiKey_Escape)) CloseCurrentPopup();
        EndCombo();
    }
    ui::Describe("Node", "MaterialX node to evaluate. The inputs and outputs it shares by name keep their links and values.");
    if (const auto *doc = OpDoc(op.Node, declaration)) TextWrapped("%s", doc);
    if (definition.StoresOutput && op.Output) {
        const auto types = [&] { return definition.OutputTypes | std::views::filter([](mx::Type type) { return DataTypeOf(type).has_value(); }) | std::ranges::to<std::vector>(); };
        ui::ChoiceCombo("Output type", *op.Output, types, TypeTitle, [&](mx::Type type) {
            if (interactive) action::Emit(SetOpOutputType{entity, type});
        });
        ui::Describe("Output type", "Value type of the output, which the input types leave open");
    }
    for (uint16_t s = 0; s < definition.Inputs; ++s) {
        const auto &socket = definition.Sockets[s];
        if (socket.Selection) continue;
        const std::string_view name{socket.Name};
        const auto *label = entry.Labels[s].c_str();
        const auto &port = *DeclaredPort(op.Node, declaration, name, true);
        const auto literal = op.Literals.find(name);
        const auto type = literal != op.Literals.end() ? literal->second : port.Type;
        // Prefer images to values on mixed inputs with assigned images.
        const bool image = socket.Types == TypeBit(DataType::Image) || ImageInputOf(r, op, name);
        const auto hovered = [&](const char *status) {
            if (IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ui::Hovered = {.Label = label, .Path = entry.Title.c_str(), .Type = image ? "Image" : TypeTitle(type), .Help = port.Doc.empty() ? nullptr : port.Doc.c_str(), .Status = status};
        };
        if (socket.Types == TypeBit(DataType::String) && !IsLinked(view, node, s)) continue;
        PushID(s);
        if (IsLinked(view, node, s)) {
            TextDisabled("%s", label);
            hovered("Linked");
        } else if (image) {
            const auto *held = ImageInputOf(r, op, name);
            const auto read = held ? *held : ImageRead{};
            const auto source = ChoiceSource(op, entity, name, s);
            const auto target = InputTarget(source.FromSocket, mx::Type::Filename);
            const auto key = animation::QueryChannel(r, {source.FromNode, target}, animation::CurrentSeconds(r));
            ui::KeyTint tint(key);
            ui::ChoiceCombo(label, read.ImageEntity, images, [&](state::Entity e) { return e == state::Null ? std::string{"None"} : ItemName(r, e); }, [&](state::Entity e) {
                if (interactive) action::Emit(set_input(name, ImageRead{e, read.Srgb,read.Auto})); });
            if (IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ui::Hovered = {.Label = label, .Path = entry.Title.c_str(), .Type = "Image", .Help = "Document image the input reads while unlinked. Without one, the node gives its default."};
            ui::KeyDecorator(r, source.FromNode, target, key, interactive, {});
            if (read.ImageEntity != state::Null) {
                if (op.Node != "UsdUVTexture") {
                    bool srgb = read.Srgb;
                    if (Checkbox("sRGB", &srgb) && interactive) action::Emit(set_input(name, ImageRead{read.ImageEntity, srgb}));
                    if (IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ui::Hovered = {.Label = "sRGB", .Path = label, .Help = "Decode the image's values from sRGB to linear."};
                }
                DrawUdim(r, read.ImageEntity, interactive);
                DrawSequence(r, read.ImageEntity, interactive, entity, s);
            }
        } else if (mx::Distribution(type)) {
            TextDisabled("%s (%s)", label, TypeTitle(type));
            hovered("Connect a distribution to this socket");
        } else if (literal == op.Literals.end() && port.DefaultGeomProp) {
            TextDisabled("%s: %s", label, lib.GeomProps[*port.DefaultGeomProp].Name.c_str());
            hovered("Reads this geometric property while unlinked");
        } else {
            std::vector<uint32_t> words(mx::Words(type));
            if (literal != op.Literals.end()) {
                std::ranges::copy(LiteralWords(r, entity, name, type), words.begin());
            } else if (const auto *value = std::get_if<std::vector<uint32_t>>(&port.Default); value && value->size() == words.size()) {
                words = *value;
            }
            const auto types = DataTypes(socket.Types & (NumericTypes | MatrixTypes));
            const bool typed = !std::has_single_bit(types);
            if (typed) {
                const float width = GetFontSize() * 6.f;
                SetNextItemWidth(width);
                const bool allows_images = socket.Types & TypeBit(DataType::Image);
                if (BeginCombo("##type", TypeTitle(type))) {
                    for (auto bits = uint32_t(types); bits != 0u; bits &= bits - 1u) {
                        const auto choice = ValueTypeOf(DataType(std::countr_zero(bits)));
                        if (Selectable(TypeTitle(choice), choice == type) && choice != type && interactive) action::Emit(set_input(name, OpLiteral{choice, ConvertLiteral(type, words, choice)}));
                    }
                    if (allows_images) {
                        const auto document_images = images(false);
                        if (Selectable("Image", false, document_images.empty() ? ImGuiSelectableFlags_Disabled : ImGuiSelectableFlags_None) && interactive) action::Emit(set_input(name, ImageRead{document_images.front()}));
                    }
                    EndCombo();
                }
                if (IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ui::Hovered = {.Label = "Type", .Path = label, .Help = allows_images ? "Value type of the input's literal, or Image to read an image of the document. Choosing another value type converts the value." : "Value type of the input's literal. Choosing another type converts the value."};
                SameLine();
                PushItemWidth(std::max(1.f, CalcItemWidth() - width - GetStyle().ItemSpacing.x));
            }
            DrawKeyedInput(r, entity, InputTarget(s, type), interactive, literal != op.Literals.end(), [&] {
                const bool changed = DrawLiteral(label, type, words, port);
                hovered(nullptr);
                return changed; }, [&] { return set_input(name, OpLiteral{type, words}); });
            if (typed) PopItemWidth();
        }
        PopID();
    }
    for (uint16_t t = 0; t < definition.Texts.size(); ++t) {
        const auto [name, type] = definition.Texts[t];
        if (const auto socket = InputSocket(definition, name); socket && IsLinked(view, node, *socket)) continue;
        const auto &port = *DeclaredPort(op.Node, declaration, name, true);
        const auto *label = entry.TextLabels[t].c_str();
        PushID(int(definition.Inputs + t));
        const auto source = ChoiceSource(op, entity, name, *ChoiceSocket(definition, name));
        const auto target = InputTarget(source.FromSocket, type);
        auto *held = TextInputOf(r, op, name);
        if (!held && name != "sourceColorSpace") held = std::get_if<std::string>(&port.Default);
        const auto fallback = held ? InputChoice{} : animation::ReadChoice(r, source.FromNode, target);
        const auto &text = held ? *held : std::get<std::string>(fallback);
        const auto key = animation::QueryChannel(r, {source.FromNode, target}, animation::CurrentSeconds(r));
        ui::KeyTint tint(key);
        const auto set = [&](std::string edited) {
            if (interactive) action::Emit(set_input(name, std::move(edited)));
        };
        if (port.EnumNames.empty()) TextField(panel, label, text, set);
        else ui::ChoiceCombo(label, text, port.EnumNames, std::identity{}, set);
        if (IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ui::Hovered = {.Label = label, .Path = entry.Title.c_str(), .Type = TypeTitle(type), .Help = port.Doc.empty() ? nullptr : port.Doc.c_str()};
        ui::KeyDecorator(r, source.FromNode, target, key, interactive, {});
        PopID();
    }
}

constexpr const char *BuiltinSubgraphText{"Built-in subgraph. Make unique to edit a copy."};
bool DrawPortValue(const char *label, NumericValue &value) {
    if (value.Type == DataType::Bool) {
        bool checked = value.Words[0] != 0u;
        if (!Checkbox(label, &checked)) return false;
        value.Words[0] = uint32_t(checked);
        return true;
    }
    return InputScalarN(label, value.Type == DataType::Int ? ImGuiDataType_U32 : ImGuiDataType_Float, value.Words.data(), int(AttributeComponents(StorageOf(value.Type))));
}
// `value_of` returns an optional value of a node's input socket, and the first reader of the port with one supplies it.
auto ExposedOf(const state::Registry &a, state::Entity subgraph, const SubgraphPort &port, auto &&value_of) {
    decltype(value_of(a, state::Null, uint16_t{})) value;
    for (const auto node : NodesOf(a, subgraph)) {
        ForEachInput(a, node, [&](uint16_t slot, SocketLink link) {
            if (!value && link == SocketLink{subgraph, port.Id}) value = value_of(a, node, SlotSocketOf(a, node, slot));
        });
    }
    return value;
}
NumericValue ExposedValue(const state::Registry &a, state::Entity subgraph, const SubgraphPort &port) {
    return ExposedOf(a, subgraph, port, ParameterDefault).value_or(NumericValue{{}, DataType(std::countr_zero(DataTypes(port.Types & NumericTypes)))});
}
std::optional<std::string> OpInputText(const state::Registry &a, state::Entity node, uint16_t socket) {
    const auto *op = a.try_get<const Op>(node);
    if (!op) return {};
    return std::string{TextOf(*op, SocketOf(a, node, socket).Name, mx::NodeDeclarations(mx::Libraries(), op->Node).front())};
}
void DrawSubgraphNode(state::Registry &r, NodesPanel &panel, const NodePage &page, state::Entity use, bool interactive) {
    using namespace action::nodes;
    const auto &node = r.get<const SubgraphNode>(use);
    const auto subgraph = SubgraphOf(r, use);
    const bool builtin_subgraph = subgraph.Registry != &r;
    const auto uses = UseCount(UsesOf(r, panel), node.SubgraphId);
    if (Button("Expand") && interactive) action::Emit(Expand{use});
    ui::Describe("Expand", "Replace this subgraph node with a copy of its subgraph's nodes.");
    SameLine();
    if (Button("Expand all levels") && interactive) action::Emit(Expand{use, true});
    ui::Describe("Expand all levels", "Also replace each subgraph node among the copies, at every depth.");
    SameLine();
    BeginDisabled(!builtin_subgraph && uses < 2u);
    if (Button("Make unique") && interactive) action::Emit(MakeUnique{use});
    EndDisabled();
    ui::Describe("Make unique", "Give this subgraph node its own copy of its subgraph, which its edits then change alone.");
    TextWrapped("%s", builtin_subgraph ? BuiltinSubgraphText : UsesText(uses).c_str());
    const auto object = ViewportObject(r, page.Mesh);
    for (const auto &port : InterfaceOf(r, use)->Ports) {
        PushID(int(port.Id));
        const auto *own = NodePortOf(r, use, port.Id);
        const auto clear = [&](const char *label, bool owned, const char *help) {
            BeginDisabled(!owned);
            if (Button(label) && interactive) action::Emit(ClearPortValue{use, port.Id});
            EndDisabled();
            ui::Describe(label, help);
        };
        if (port.Direction == SocketDirection::Out) {
            if (page.Mesh != state::Null && (port.Types & ResultTypes)) {
                SeparatorText(port.Name.c_str());
                if (Button("Display output") && interactive) action::Emit(SetDisplay{page.Mesh, use, port.Id, page.Path});
            }
            PopID();
            continue;
        }
        SeparatorText(port.Name.c_str());
        if (own && own->Source.FromNode != state::Null) {
            TextDisabled("Linked");
        } else if (port.Selection) {
            TextUnformatted(own && own->Selection ? SelectionText(&*own->Selection).c_str() : "Each reader's own selection");
            if (DrawSelectionTask(r, {use, object, page.Path, port.Id}, [] { return true; }, interactive)) {
                clear("Clear", own && own->Selection, "Pass each reader's own selection in place of this node's selection.");
            }
        } else if (ReadsDefault(port)) {
            auto value = own && own->Value ? *own->Value : port.Default ? *port.Default :
                                                                          ExposedValue(*subgraph.Registry, subgraph.Entity, port);
            DrawKeyedInput(r, use, PortTarget(port.Id, value.Type), interactive, own && own->Value, [&] { return DrawPortValue("Value", value); }, [&] { return SetPortValue{use, port.Id, value.Words}; });
            SameLine();
            clear("Reset", own && own->Value, "Read the subgraph's default in place of this node's own value.");
            TextDisabled("%s", own && own->Value ? "Own value" : port.Default ? "Subgraph default" :
                                                                                "Value of the exposed socket");
        } else if (ReadsText(port)) {
            const auto text = own && own->Text ? *own->Text : ExposedOf(*subgraph.Registry, subgraph.Entity, port, OpInputText).value_or("");
            const auto target = PortTarget(port.Id, DataType::String);
            const auto key = animation::QueryChannel(r, {use, target}, animation::CurrentSeconds(r));
            {
                const ui::KeyTint tint{key};
                TextField(panel, "Text", text, [&](std::string edited) {
                    if (interactive) action::Emit(SetPortText{use, port.Id, std::move(edited)});
                });
            }
            ui::KeyDecorator(r, use, target, key, interactive, [&] {
                if (!own || !own->Text) action::AddToGesture(SetPortText{use, port.Id, text});
            });
            SameLine();
            clear("Reset", own && own->Text, "Read the text of the exposed socket in place of this node's own text.");
            TextDisabled("%s", own && own->Text ? "Own text" : "Text of the exposed socket");
        }
        PopID();
    }
}

void DrawFault(const state::Registry &r, const state::Registry &a, const NodePage &page, state::Entity node, bool interactive) {
    const auto *error = FaultOf(r, page, node);
    if (!error) {
        if (ComputingModelResults(r, PathOf(page, node))) TextDisabled("%s", ComputingText);
        return;
    }
    const auto &colors = r.get<const NodeTheme>(state::Document).Colors;
    const auto color = *error == NodeFault::NotFound ? colors.Warning : colors.Error;
    PushStyleColor(ImGuiCol_Text, {color.x, color.y, color.z, color.w});
    TextWrapped("%s", FaultText(a, node, *error).c_str());
    PopStyleColor();
    auto path = PathOf(page, node);
    if (*error == NodeFault::Model && std::ranges::any_of(OccurrencesOf<HeldResult>(r), [&](const auto &held) { return !held.second.Failed.empty() && std::ranges::starts_with(held.first, path); })) {
        if (Button("Retry") && interactive) action::Emit(action::nodes::RetryModelResults{std::move(path)});
        ui::Describe("Retry", "Run the node's model again for the result that failed.");
    }
}
// Reserve scrollbar width even when hidden to prevent alternating frames from toggling it.
float ScrolledContentWidth() { return GetContentRegionAvail().x - (GetCurrentWindowRead()->ScrollbarY ? 0.f : GetStyle().ScrollbarSize); }

state::Entity ImageGraphOf(const state::Registry &r, const NodePage &page) {
    return page.Mesh != state::Null ? page.Mesh : r.all_of<MaterialGraph>(page.Root) ? page.Root :
                                                                                       state::Null;
}
void DrawNodeImages(state::Registry &r, NodesPanel &panel, const NodePage &page, state::Entity node, const char *status) {
    const auto path = PathOf(page, node);
    const auto graph = ImageGraphOf(r, page);
    const auto titles = SocketTitles(r, node);
    const auto inputs = InputCountOf(r, node);
    std::vector<std::shared_ptr<const void>> hold;
    std::vector<ImageTextures> images;
    for (uint32_t output = 0u; graph != state::Null && inputs + output < titles.size(); ++output) {
        auto image = OccurrenceImageOf(r, graph, path, output);
        if (!image) break;
        hold.push_back(image->Hold);
        images.push_back(std::move(*image));
    }
    if (images.empty()) {
        SeparatorText("Image");
        TextWrapped("%s", status);
        return;
    }
    HoldShownImage(r, panel.NodeImage, std::move(hold));
    const float width = ScrolledContentWidth();
    for (uint32_t output = 0u; output < images.size(); ++output) {
        SeparatorText(images.size() == 1u ? "Image" : titles[inputs + output].Label.c_str());
        ImGui::Image(ImTextureRef{mtl::ImGuiTextureId(images[output].Shown)}, {width, width * float(images[output].Height) / float(images[output].Width)});
    }
}
void DrawCache(state::Registry &r, NodesPanel &panel, state::Entity active, state::Entity mesh, bool interactive) {
    using Change = action::nodes::CacheChange;
    using Op = Change::Operation;
    const auto node = CacheController(r, active);
    const auto *link = r.try_get<const CacheLink>(node);
    const auto send = [&](Change change) {
        if (interactive) action::Emit(action::nodes::EditCache{node, std::make_unique<Change>(std::move(change))});
    };
    auto &draft = panel.CacheDraft;
    if (link) {
        TextWrapped("%s", link->File.c_str());
        TextUnformatted(link->Prim.c_str());
    }
    if ((!link || !link->File.empty()) && Button(link ? "Relink" : "Link File")) {
        draft = {.File = link ? link->File : "", .Prim = link ? link->Prim : ""};
        OpenPopup("Source File");
    }
    if (BeginPopup("Source File")) {
        InputText("File", &draft.File);
        SameLine();
        if (Button("Browse")) FileDialog::ShowOpen("usd;usda;usdc;usdz;vdb", [&draft](const auto &file) { draft.File = file.string(); });
        InputTextWithHint("Prim", "First geometry", &draft.Prim);
        if (Button("Link") && !draft.File.empty()) {
            send(draft);
            CloseCurrentPopup();
        }
        EndPopup();
    }
    if (!link) return;
    for (auto owner : link->ClipOwners)
        if (r.valid(owner)) ui::ValueClipProperties(r, owner, interactive);
    if (link->ClipOwners.empty()) {
        SameLine();
        if (Button("Reload")) send({Op::Reload});
    }
    const auto &errors = r.Resources.get<const CacheReaders>().Errors;
    const auto frame = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
    const double code = CodeAt(r, node, *link, frame);
    if (const auto status = CheckCache(r, *link, code); !status) TextWrapped("%s Showing the last pose.", status.error().c_str());
    else if (const auto it = errors.find(active); it != errors.end()) TextWrapped("%s", it->second.c_str());
    const auto &p = r.get<const GeometryCache>(node);
    if (!link->Times.empty()) Text("%g to %g at %g codes/s", link->Times.front(), link->Times.back(), link->Rate);
    Text("Current code %.9g", code);
    if (!p.UseSourceTime && p.Speed != 0 && !link->Times.empty()) {
        SameLine();
        if (Button("Fit Timeline") && interactive) {
            const double fps = r.get<const TimelineRange>(state::Document).Fps;
            const auto frame_of = [&](double t) { return std::clamp(link->FrameAt(p, t, fps), 1., double(INT_MAX)); };
            const double a = frame_of(link->Times.front()), b = frame_of(link->Times.back());
            action::Emit(action::Phase::Record, action::timeline::SetStartFrame{int(std::floor(std::min(a, b)))}, action::timeline::SetEndFrame{int(std::ceil(std::max(a, b)))});
        }
    }
    SeparatorText("Playback");
    bool manual = p.UseSourceTime;
    if (Checkbox("Use Source Time", &manual) && interactive) {
        const auto toggle = action::UpdateOf<&GeometryCache::UseSourceTime>(node, manual);
        if (manual && !r.all_of<AnimationClips>(node))
            action::Emit(action::Phase::Record, action::UpdateOf<&GeometryCache::SourceTime>(node, float((code - link->Origin) / link->Rate)), toggle);
        else action::Emit(toggle);
    }
    auto fields = ui::Edit{r, node};
    if (p.UseSourceTime) ui::DrawFields<GeometryCache, &GeometryCache::UseSourceTime, &GeometryCache::StartFrame, &GeometryCache::Speed, &GeometryCache::SourceOffset>(fields);
    else ui::DrawFields<GeometryCache, &GeometryCache::UseSourceTime, &GeometryCache::SourceTime>(fields);
    if (Button("Freeze")) send({Op::Freeze});
    SameLine();
    if (Button("Make Static")) send({Op::MakeStatic});
    if (link->Slot == UINT32_MAX) return;
    if (Button("Edit placement")) {
        draft = {.Op = Op::EditPlacement};
        const auto object = ViewportObject(r, mesh);
        if (const auto *selected = r.try_get<const PlacementSelection>(object)) {
            if (const auto *placements = r.try_get<const GraphPlacements>(mesh); placements && selected->Active < placements->SourceIds.size())
                draft.Placement.Id = placements->SourceIds[selected->Active];
        }
        OpenPopup("Placement");
    }
    if (BeginPopup("Placement")) {
        if (InputScalar("ID", ImGuiDataType_S64, &draft.Placement.Id) || IsWindowAppearing()) {
            const auto it = std::ranges::find(link->Edits, draft.Placement.Id, &PlacementEdit::Id);
            draft.Placement = it == link->Edits.end() ? PlacementEdit{draft.Placement.Id} : *it;
        }
        auto &delta = draft.Placement.Delta;
        DragFloat3("Offset", &delta.P.x, .01f);
        ui::RotationWidget("Rotation", delta.R);
        DragFloat3("Scale", &delta.S.x, .01f);
        InputInt("Prototype", &draft.Placement.Prototype);
        TextDisabled("-1 keeps the source prototype");
        int visible = int(draft.Placement.Visible);
        if (Combo("Visibility", &visible, "Original\0Hidden\0Shown\0Deleted\0")) draft.Placement.Visible = PlacementEdit::Visibility(visible);
        if (Button("Apply")) {
            send(draft);
            CloseCurrentPopup();
        }
        SameLine();
        if (Button("Reset")) {
            send({.Op = Op::ResetPlacement, .Placement = draft.Placement});
            CloseCurrentPopup();
        }
        EndPopup();
    }
}
void DrawNodeText(const std::string &text, const char *status) {
    SeparatorText("Text");
    TextWrapped("%s", text.empty() ? status : text.c_str());
}
void DrawParameters(state::Registry &r, NodesPanel &panel, const NodePage &page, uint32_t node, bool interactive) {
    const auto &view = page.View;
    const auto &a = AuthoredOf(r, view);
    const auto active = view.Nodes[node].Item;
    const auto kind = view.Nodes[node].Kind;
    const bool editable = &a == &r;
    PushID(int(state::Integral(active)));
    SeparatorText(kind == KindOf<SubgraphNode> ? SubgraphNodeName(r, active).c_str() : OperationTitle(a, active, kind));
    BeginDisabled(!editable);
    const auto linked = LinkedParameters(view, node);
    const bool displays = editable && page.Mesh != state::Null && ResultSocket(r, active);
    if (displays) {
        auto shown = page.Path;
        shown.push_back(active);
        ui::ActionField("Display", DisplayedPath(r.get<const GeometryGraph>(page.Mesh)) == shown, [&](bool displayed) { return displayed ? action::nodes::SetDisplay{page.Mesh, active, {}, page.Path} : action::nodes::SetDisplay{page.Mesh}; }, {.Help = "Display this node's result. Turn off to display no result."}, interactive);
    }
    if (editable && (BypassInput(kind) || kind == KindOf<SubgraphNode>)) {
        if (displays) SameLine();
        ui::ActionField("Bypass", r.all_of<NodeBypassed>(active), [&](bool bypassed) { return action::nodes::SetBypass{active, bypassed}; }, {.Help = "Pass the compatible input through without applying this node."}, interactive);
    }
    if (kind == KindOf<SubgraphNode>) DrawSubgraphNode(r, panel, page, active, interactive);
    if (editable && r.all_of<Subgraph>(view.Graph) && BeginMenu("Expose socket")) {
        for (uint16_t s = 0; s < NodeSockets(view, node).size(); ++s) {
            PushID(s);
            if (MenuItem(LabelOf(view, node, s)) && interactive) action::Emit(action::nodes::ExposeSocket{view.Graph, active, SocketId(view, node, s), {}});
            PopID();
        }
        EndMenu();
    }
    if (editable && std::ranges::any_of(HandleSpecs, [&](const auto &spec) { return spec.Kind == kind; })) {
        const auto object = ViewportObject(r, page.Mesh);
        BeginDisabled(object == state::Null);
        if (BeginMenu("Viewport handle")) {
            for (uint8_t i = 0; i < HandleSpecs.size(); ++i) {
                const auto &spec = HandleSpecs[i];
                if (spec.Kind != kind) continue;
                const bool wired = std::ranges::any_of(linked, [&](Socket socket) { return spec.Reads(socket); });
                if (MenuItem(spec.Label, nullptr, false, !wired) && interactive) action::Emit(action::nodes::SetOperationHandle{active, object, HandleParameter(i), page.Path});
            }
            EndMenu();
        }
        EndDisabled();
        if (const auto *handle = r.try_get<const OperationHandle>(state::Document); handle && handle->Node == active && handle->Path == page.Path) {
            SameLine();
            if (Button("Stop handle") && interactive) action::Emit(action::nodes::SetOperationHandle{});
        }
    }
    VisitKind(kind, [&]<typename K> {
        if constexpr (std::same_as<K, GeometryCache>) {
            if (editable) DrawCache(r, panel, active, page.Mesh, interactive);
        } else if constexpr (std::same_as<K, SubdivisionSurface>) {
            const auto &p = a.get<const K>(active);
            ParameterEdit<K> edit{{}, r, panel, active, p, linked, interactive && editable, nullptr};
            edit.template Draw<&K::Scheme>();
            const auto levels = [&]<auto M>(const char *fallback) {
                const auto label = field::ChainLabel<M>.c_str();
                edit.template Run<M>([&](uint32_t &v) {
                    const char *names[]{fallback, "0", "1", "2", "3", "4", "5", "6"};
                    int i = v == K::Auto ? 0 : int(v + 1);
                    if (!Combo(label, &i, names, 8)) return false;
                    v = i ? uint32_t(i - 1) : K::Auto;
                    return true;
                });
                ui::Describe(label, field::ChainSpecOf<M>.Help);
            };
            levels.template operator()<&K::Levels>("Auto");
            levels.template operator()<&K::RenderLevels>(p.Levels == K::Auto ? "Auto" : "Viewport");
            const auto *plan = r.try_get<const CookPlan>(page.Mesh);
            if (plan && TerminalSurface(*plan) == active) {
                edit.template Draw<&K::EditCage>();
                if (p.Levels == K::Auto)
                    if (auto n = SurfaceLevel(r, page.Mesh); n && !r.all_of<GraphPlacements>(page.Mesh))
                        TextDisabled(*n ? "Viewport level %u" : "Cage only (scene budget)", *n);
            }
            if (p.CacheRules || (plan && std::ranges::any_of(plan->Nodes, [](const auto &node) { return node.Kind == KindOf<GeometryCache>; }))) edit.template Draw<&K::CacheRules>();
            if (p.Scheme != SubdivisionScheme::Bilinear) {
                edit.template Draw<&K::Limit>();
                if (!p.CacheRules) {
                    edit.template Draw<&K::Boundary>();
                    edit.template Draw<&K::FaceVarying>();
                }
            }
            if (!p.CacheRules && p.Scheme == SubdivisionScheme::CatmullClark) edit.template Draw<&K::Triangles>();
        } else if constexpr (std::same_as<K, DefineShape>) {
            const auto &p = a.get<const K>(active);
            Text("%s %s", p.Remove ? "Remove" : "Define", p.Name.data());
            if (p.Parent && !p.Remove) Text("Threshold %.6g", p.Weight);
            TextDisabled("Manage shapes in Blend Shapes");
        } else if constexpr (std::same_as<K, TransformElements> || std::same_as<K, SetPosition>) {
            ParameterEdit<K> edit{{}, r, panel, active, a.get<const K>(active), linked, interactive && editable, nullptr};
            if (const auto *record = TryRecordOf(r, page.Mesh); record && (!record->Shapes.empty() || edit.Value.Shape)) {
                const auto *layer = FindLayer(record->Shapes, edit.Value.Shape);
                if (BeginCombo("Destination", layer ? layer->Name.c_str() : edit.Value.Shape ? "Missing shape" :
                                                                                               "Base")) {
                    const auto item = [&](const char *name, uint32_t id) {
                        PushID(int(id));
                        if (Selectable(name, id == edit.Value.Shape)) action::Emit(action::UpdateOf<&K::Shape>(active, id));
                        PopID();
                    };
                    item("Base", 0);
                    for (const auto &shape : record->Shapes) {
                        item(shape.Primary.Name.c_str(), shape.Primary.Id);
                        for (const auto &v : shape.Inbetweens) item((shape.Primary.Name + " / " + v.Name).c_str(), v.Id);
                    }
                    EndCombo();
                }
                ui::Describe("Destination", "Write positions to the base mesh or to one blend shape on its control mesh.");
            }
            if constexpr (std::same_as<K, SetPosition>) edit.template Draw<&K::Offset>();
            else {
                ui::DrawFields<K, &K::Shape, &K::AlignHandles>(edit);
                if (const auto id = DrawnStoreId(r, page.Mesh)) {
                    const auto &store = r.Resources.get<const MeshStore>();
                    const auto shape = store.Points(*id);
                    if (shape && shape->Basis == PointBasis::Bezier) edit.template Draw<&K::AlignHandles>();
                }
            }
        } else if constexpr (std::same_as<K, Clip>) {
            ParameterEdit<K> edit{{}, r, panel, active, a.get<const K>(active), linked, interactive && editable, nullptr};
            const float width = GetContentRegionAvail().x;
            const bool compact = width >= GetFontSize() * 26;
            const float labels = CalcTextSize("File").x + CalcTextSize("Level").x + 2 * GetStyle().ItemInnerSpacing.x;
            const float level = GetFontSize() * 6;
            if (compact) SetNextItemWidth(width - level - labels - GetStyle().ItemSpacing.x);
            edit.template Leaf<&K::File>();
            if (compact) {
                SameLine();
                SetNextItemWidth(level);
            }
            edit.template Draw<&K::Level>();
            if (editable) DrawClipEditor(r, active);
            else edit.template Draw<&K::Loop>();
        } else if constexpr (!std::is_empty_v<K> && !std::same_as<K, Op> && !std::same_as<K, SubgraphNode>) ui::DrawFields<K>(ParameterEdit<K>{{}, r, panel, active, a.get<const K>(active), linked, interactive && editable, nullptr});
    });
    if (kind == KindOf<Op>) DrawOp(a, panel, view, node, interactive && editable);
    if (editable && (kind == KindOf<TextToText> || kind == KindOf<SpeechToText>)) DrawNodeText(AudioNodeText(r, active), kind == KindOf<TextToText> ? "The answer appears once the node has a prompt or a context, and its model ends." : "The words appear once the node has a file or a clip, and its model ends.");
    if (editable && (kind == KindOf<TextToSpeech> || kind == KindOf<TextToMusic> || kind == KindOf<TextToSoundEffect> || kind == KindOf<SeparateStems>)) {
        SeparatorText(kind == KindOf<SeparateStems> ? "Stems" : "Clip");
        const bool exists = AudioNodeClipExists(r, active);
        TextWrapped("%s", kind == KindOf<SeparateStems> ? (exists ? "The drums, bass, other and vocals are separated. Each output gives one stem as a clip." : "The stems appear once the node has a file or a clip, and its model ends.") : exists ? "The model has made the clip. An audio input linked to the output plays it." :
                        kind == KindOf<TextToSpeech>                                                                                                                                                                                                ? "An audio input linked to the output plays the speech as the model speaks it. The clip is whole once the model ends." :
                                                                                                                                                                                                                                                      "The clip appears once the node has a description, and its model ends.");
    }
    if (editable && kind == KindOf<Bake>) DrawNodeImages(r, panel, page, active, "The image appears once the geometry and value bake.");
    const auto image_graph = ImageGraphOf(r, page);
    const auto *op = editable && kind == KindOf<Op> && image_graph != state::Null ? &r.get<const Op>(active) : nullptr;
    const auto *filter = op ? DefinitionOf(op->Node) : nullptr;
    const auto path = kind == KindOf<Op> ? PathOf(page, active) : page.Path;
    // A material's op previews its first output unless that is an image or text.
    const bool previews = editable && r.all_of<MaterialGraph>(page.Root) && (kind == KindOf<Surface> || (kind == KindOf<Op> && (!filter || !filter->Filter || HasPreviewValue(r, page.Root, path))));
    if (filter && filter->Filter && !previews) {
        if (filter->Sockets[filter->Inputs].Types == TypeBit(DataType::String)) {
            DrawNodeText(OccurrenceTextOf(r, image_graph, path).value_or(""), "The text appears once the node has a prompt, and its model ends.");
        } else DrawNodeImages(r, panel, page, active, op->Node == "blur" ? "The image appears once the node blurs an image, or a field that varies, by a size above zero." : TakesModelResult(op->Node) ? "The image appears once the node has its inputs and its model has made the image." :
                                                                                                                                                                                                          "The image appears once the node reads an image.");
    }
    if (previews) {
        // Distributions and matrices have no color to show, so their nodes preview the material.
        const auto *definition = kind == KindOf<Op> ? DefinitionOf(r.get<const Op>(active).Node) : nullptr;
        const bool whole = definition && !(definition->Sockets[definition->Inputs].Types & NumericTypes);
        DrawMaterialPreview(r, page.Root, whole ? NodePath{} : path);
        if (kind == KindOf<Surface>) DrawSurfaceInputs(r, panel, page.Root);
    }
    DrawInlineSelection(r, page, node, interactive);
    EndDisabled();
    DrawFault(r, a, page, active, interactive);
    PopID();
}
// Recover the innermost valid page after path changes, defaulting to the root.
void SettleCanvas(const state::Registry &r, NodesPanel &panel) {
    auto &canvas = panel.Canvas;
    if (canvas.Path.empty()) return;
    auto graph = canvas.Root;
    size_t kept = 0;
    for (; kept < canvas.Path.size() && graph != state::Null && r.valid(canvas.Path[kept]) && r.all_of<SubgraphNode, GraphNode>(canvas.Path[kept]) && GraphOf(r, canvas.Path[kept]) == graph; ++kept) {
        graph = UserSubgraph(r.get<const SubgraphNode>(canvas.Path[kept]).SubgraphId);
    }
    if (kept == canvas.Path.size()) return;
    canvas.Path.resize(kept);
    canvas.Inspected = state::Null;
    panel.Drag = NodeDrag::None;
    panel.Expanded = UINT32_MAX;
}
} // namespace

void DrawSurfaceInputs(state::Registry &r, NodesPanel &panel, state::Entity material) {
    auto edit = ui::MaterialEdit{r, material};
    const auto model = edit.Read<&PBRMaterial::Model>();
    const auto surface = r.all_of<MaterialGraph>(material) ? SurfaceNodeOf(r, material) : state::Null;
    const auto linked = [&](PbrInput input) { return surface == state::Null ? state::Null : InputOf(r, surface, uint16_t(input)).FromNode; };
    const bool custom = linked(PbrInput(detail::BsdfSocket)) != state::Null || linked(PbrInput(detail::EdfSocket)) != state::Null;
    const bool preview = model == SurfaceModel::UsdPreview;
    using M = PBRMaterial;
    if (!custom) {
        edit.Draw<&M::Model>([&](const char *, SurfaceModel &selected) {
            constexpr const char *names[]{"glTF PBR", "OpenPBR", "USD Preview Surface", "None"};
            bool changed = false;
            if (BeginCombo("Surface", names[size_t(selected)])) {
                for (uint32_t i = 0; i < std::size(names); ++i) {
                    const auto next = SurfaceModel(i);
                    bool allowed = true;
                    for (uint32_t j = 0; surface != state::Null && j < uint32_t(PbrInput::Count); ++j)
                        if (!SurfacePort(next, PbrInput(j)) && linked(PbrInput(j)) != state::Null) allowed = false;
                    if (Selectable(names[i], selected == next, allowed ? 0 : ImGuiSelectableFlags_Disabled)) {
                        selected = next;
                        changed = true;
                    }
                    if (!allowed) ui::Describe("Incompatible surface", "Disconnect inputs unavailable on this surface before changing the model.");
                }
                EndCombo();
            }
            return changed;
        });
        if (preview) edit.Draw<&M::SpecularWorkflow>();
    }
    const auto draw_source = [&](const char *label, PbrInput input, state::Entity from) {
        TextUnformatted(label);
        SameLine();
        if (SmallButton(NodeTitle(r, from).c_str())) {
            EnterGraph(panel, material);
            action::Emit(action::nodes::SelectItems{material, from, {from}});
        }
        ui::Describe("Source", "Select the node that supplies this input.");
        SameLine();
        if (SmallButton("X")) action::Emit(action::nodes::Unlink{material, surface, uint16_t(input)});
        ui::Describe("Disconnect", "Remove this connection and use the material's own value.");
    };
    std::vector<const ::Image *> images;
    const auto draw = [&](PbrInput input, const mx::Port &port) {
        const auto from = linked(input);
        const char *label = port.UiName.empty() ? port.Name.c_str() : port.UiName.c_str();
        if (from != state::Null) {
            draw_source(label, input, from);
            return;
        }
        if (input == PbrInput::Displacement) {
            edit.Draw<&M::Displacement>();
            edit.Draw<&M::DisplacementUV>();
            return;
        }
        const auto field = [&]<PbrInput Id, auto Value, auto Texture = nullptr, auto... Parent>() {
            if constexpr (Value == nullptr) TextDisabled("%s (geometry)", label);
            else {
                const auto draw_value = [&](auto &v) {
                    using T = std::remove_cvref_t<decltype(v)>;
                    if constexpr (std::same_as<T, vec2>) return ui::DrawField(label, v, field::ChainSpecOf<Parent..., Value>);
                    else if constexpr (Id == PbrInput::Alpha) return ui::DrawField(label, v.w, PortSpec(port.Type, port));
                    else if constexpr (Id == PbrInput::BaseColor) {
                        vec3 rgb{v};
                        if (!ui::DrawField(label, rgb, PortSpec(port.Type, port))) return false;
                        v = vec4{rgb, v.w};
                        return true;
                    } else return ui::DrawField(label, v, PortSpec(port.Type, port));
                };
                if constexpr (Id == PbrInput::BaseColor || Id == PbrInput::Alpha) {
                    // A packed RGBA track drives both controls. Independent RGB and opacity tracks retain their own keys.
                    auto target = animation::Target<&M::BaseColorFactor>();
                    if (const auto *clip = animation::ActiveClip(r, material); clip && !clip->Find(target) &&
                        std::ranges::any_of(clip->Channels, [&](const auto &ch) { return ch.Target.Offset - target.Offset < sizeof(vec4); })) target = animation::SurfaceTarget(Id);
                    edit.Run<Value>(draw_value, false, target);
                } else edit.Draw<Parent..., Value>([&](const char *, auto &v) { return draw_value(v); });
                if (!port.Doc.empty()) ui::Describe(label, port.Doc.c_str());
                if constexpr (Texture != nullptr) ui::DrawMaterialTexture(edit.Sub<Parent..., Texture>(), images);
            }
        };
        VisitSurfaceField(input, field);
    };
    struct Group {
        std::string Name;
        std::vector<PbrInput> Inputs;
    };
    static const auto groups = [] {
        std::array<std::vector<Group>, size_t(SurfaceModel::None) + 1> result;
        for (size_t m = 0; m < result.size(); ++m)
            for (uint32_t i = 0; i < uint32_t(PbrInput::Count); ++i) {
                const auto *port = SurfacePort(SurfaceModel(m), PbrInput(i));
                if (!port) continue;
                const auto name = PbrInput(i) == PbrInput::Displacement ? "Displacement" : port->UiFolder;
                auto it = std::ranges::find(result[m], name, &Group::Name);
                if (it == result[m].end()) it = result[m].insert(it, Group{name});
                it->Inputs.push_back(PbrInput(i));
            }
        return result;
    }();
    const auto visible = [custom](PbrInput input) { return !custom || input == PbrInput::Alpha || input == PbrInput::Displacement; };
    const auto &folders = groups[size_t(model)];
    for (const auto &group : folders) {
        if (std::ranges::none_of(group.Inputs, visible)) continue;
        if (!group.Name.empty() && !TreeNodeEx(group.Name.c_str(), &group == &folders.front() ? ImGuiTreeNodeFlags_DefaultOpen : 0)) continue;
        for (bool advanced : {false, true}) {
            bool opened = false;
            for (const auto input : group.Inputs) {
                if (!visible(input)) continue;
                const auto &port = *SurfacePort(model, input);
                if (port.Advanced != advanced) continue;
                if (preview && (input == PbrInput::Metallic || input == PbrInput::SpecularColor) && (input == PbrInput::Metallic) == bool(edit.Read<&M::SpecularWorkflow>())) continue;
                if (advanced && !opened && !(opened = TreeNode("Advanced"))) break;
                PushID(int(input));
                draw(input, port);
                if (input == PbrInput::Displacement) edit.Draw<&M::DisplacementScale>();
                PopID();
            }
            if (opened) TreePop();
        }
        if (!group.Name.empty()) TreePop();
    }
    if (preview) {
        edit.Draw<&M::AlphaCutoff>("Opacity threshold");
        BeginDisabled(edit.Read<&M::AlphaCutoff>() > 0.f);
        edit.Draw<&M::Presence>();
        EndDisabled();
    } else if (model == SurfaceModel::Gltf) {
        edit.Draw<&M::AlphaMode>();
        if (edit.Read<&M::AlphaMode>() == MaterialAlphaMode::Mask) edit.Draw<&M::AlphaCutoff>();
        if (!custom) {
            edit.Draw<&M::Iridescence, &Iridescence::ThicknessMinimum>();
            edit.Draw<&M::Volume, &Volume::Shape>();
            edit.Draw<&M::Unlit>();
        }
    } else if (model == SurfaceModel::OpenPbr) edit.Draw<&M::Volume, &Volume::ThicknessFactor>("Thickness");
    if (model != SurfaceModel::None || custom) edit.Draw<&M::DoubleSided>();
    constexpr const char *volume_help{"Scattering, absorption and emission inside a volume or a closed mesh."};
    if (const auto from = linked(PbrInput(detail::VolumeSocket)); from != state::Null) draw_source("Volume", PbrInput(detail::VolumeSocket), from);
    else {
        if (Button("Add volume")) {
            action::Emit(action::nodes::AddMaterialVolume{material});
            EnterGraph(panel, material);
        }
        ui::Describe("Volume", volume_help);
    }
}

void DrawMaterialPreview(state::Registry &r, state::Entity material, std::span<const state::Entity> path) {
    SeparatorText("Preview");
    if (!path.empty() && !HasPreviewValue(r, material, path)) {
        TextWrapped("The preview appears once the node computes a value.");
        return;
    }
    const float width = std::floor(std::min(ScrolledContentWidth(), GetFontSize() * 16.f));
    if (width < 1.f) return;
    if (const auto *image = ShowMaterialPreview(r, material, path, uvec2{uint32_t(width)})) {
        ImGui::Image(ImTextureRef{mtl::ImGuiTextureId(**image)}, {width, width});
    } else {
        const auto corner = GetCursorScreenPos();
        const float radius = GetTextLineHeight();
        SetCursorScreenPos(corner + ImVec2{width * .5f - radius, width * .5f - radius});
        ImSpinner::SpinnerRotateSegmentsPulsar("##preview", radius, 2.f, GetColorU32(ImGuiCol_Text), 1.1f, 3, 3);
        SetCursorScreenPos(corner);
        Dummy({width, width});
    }
    // Unlit previews ignore world lighting.
    if (path.empty()) ui::DrawFields<MaterialPreview>(ui::Edit{r, material});
    else ui::DrawFields<MaterialPreview, &MaterialPreview::World>(ui::Edit{r, material});
}
void HoldShownImage(const state::Registry &r, NodesPanel::ShownImage &shown, std::vector<std::shared_ptr<const void>> hold) {
    shown.Frame = GetFrameCount();
    if (shown.Hold == hold) return;
    // Retain textures until the previous UI frame finishes.
    (void)r.Resources.get<const mtl::Context>().Wait(r.Resources.get<const ViewportConsumerFence>().Value);
    shown.Hold = std::move(hold);
}

std::string UsesText(uint32_t uses) {
    if (uses == 0u) return "No subgraph node uses this subgraph.";
    if (uses == 1u) return "One subgraph node uses this subgraph.";
    return std::format("{} subgraph nodes use this subgraph. Edits change every use.", uses);
}
const UseCounts &UsesOf(const state::Registry &r, NodesPanel &panel) {
    if (const auto revision = r.Resources.get<const GraphChanges>().Revision; !panel.Uses || panel.UsesRevision != revision) {
        panel.Uses = std::make_shared<UseCounts>(CountSubgraphUses(r));
        panel.UsesRevision = revision;
    }
    return *panel.Uses;
}

void DrawSubgraphInterface(state::Registry &r, SubgraphRef subgraph, bool interactive) {
    using namespace action::nodes;
    const auto &a = *subgraph.Registry;
    const bool editable = &a == &r;
    const auto &ports = a.get<const SubgraphInterface>(subgraph.Entity).Ports;
    const auto *items = a.try_get<const SubgraphItems>(subgraph.Entity);
    if (ports.empty() && !items) TextWrapped("Expose a socket of a node inside to add a port.");
    PushID(int(state::Integral(subgraph.Entity)));
    BeginDisabled(!editable);
    for (auto direction : {SocketDirection::In, SocketDirection::Out}) {
        bool first = true;
        for (uint32_t i = 0; i < ports.size(); ++i) {
            const auto &port = ports[i];
            if (port.Direction != direction) continue;
            const bool input = direction == SocketDirection::In;
            if (std::exchange(first, false)) SeparatorText(input ? "Inputs" : "Outputs");
            PushID(int(port.Id));
            const auto *field = std::get_if<PromotedField>(&port.Binding);
            const bool numeric = !field && ReadsDefault(port);
            ui::ItemRow row{subgraph.Entity, input ? "InputPort" : "OutputPort", i};
            row.Begin(port.Name.c_str(), field || numeric);
            if (field) DrawPromotedField(r, port, field->Entity, interactive);
            else if (numeric) {
                auto value = port.Default ? *port.Default : ExposedValue(a, subgraph.Entity, port);
                DrawKeyedInput(a, subgraph.Entity, PortTarget(port.Id, value.Type), interactive && editable, port.Default.has_value(), [&] { const bool changed = DrawPortValue("##value", value);
                    ui::Describe("Default", port.Default ? "Used when this input is unlinked. Clear the default in port settings to use the exposed socket's value." : "Using the exposed socket's value. Edit to set a default for unlinked inputs.");
                    return changed; }, [&] { return SetPortValue{subgraph.Entity, port.Id, value.Words}; });
            }
            row.Buttons();
            if (ui::BeginEditPopup(r, "Edit port", "Edit this port on the shared subgraph.")) {
                auto name = port.Name;
                ui::Gesture(InputText("Name", &name, ImGuiInputTextFlags_AutoSelectAll) && interactive && !name.empty(), [&] { return RenamePort{subgraph.Entity, port.Id, name}; });
                if (field && items && a.all_of<SubgraphItems>(items->ParentEntity) && MenuItem("Expose on parent") && interactive)
                    action::Emit(ExposePort{items->ParentEntity, *field, std::make_unique<std::string>(port.Name)});
                if (numeric) {
                    if (MenuItem("Clear default", nullptr, false, port.Default.has_value()) && interactive) action::Emit(ClearPortValue{subgraph.Entity, port.Id});
                    ui::Describe("Clear default", "Use the exposed socket's value for unlinked inputs.");
                }
                EndPopup();
            }
            SameLine(0, GetStyle().ItemInnerSpacing.x);
            if (ui::RemoveButton("Remove port", "Remove this port from the subgraph and all its uses.") && interactive && editable) action::Emit(RemovePort{subgraph.Entity, port.Id});
            if (auto from = row.End(); from && *from < ports.size() && interactive && editable) action::Emit(MovePort{subgraph.Entity, ports[*from].Id, port.Id});
            PopID();
        }
    }
    EndDisabled();
    PopID();
}

void DrawNodesPanel(state::Registry &r, NodesPanel &panel, bool interactive) {
    if (panel.Epoch != r.Epoch) {
        panel.Epoch = r.Epoch;
        panel.UsersRevision = UINT64_MAX;
        panel.UsesRevision = UINT64_MAX;
        panel.Drag = NodeDrag::None;
        panel.LinkingAdd.reset();
    }
    SettleCanvas(r, panel);
    FollowActiveNode(r, panel);
    if (interactive && panel.LinkingAdd) {
        auto link = *std::exchange(panel.LinkingAdd, std::nullopt);
        if (const auto added = ActiveNodeOf(r, link.Graph); added != panel.LinkingActive) {
            (link.FromNode == state::Null ? link.FromNode : link.ToNode) = added;
            action::Emit(std::move(link), action::Phase::Stage);
        }
        action::Commit();
    }
    panel.Hovered = false;
    if (!panel.Visible) return;
    if (Begin(panel.Name, &panel.Visible)) {
        DrawGraphNavigation(r, panel);
        auto &page = PageOf(r, panel);
        const auto &view = page.View;
        const auto &a = AuthoredOf(r, view);
        SameLine();
        BeginDisabled(&a != &r || !r.all_of<GraphLayout>(view.Graph));
        if (Button("Auto-layout") && interactive) action::Emit(action::nodes::AutoLayout{view.Graph});
        EndDisabled();
        ui::Describe("Auto-layout", "Lay out every node on this page from its connections, removing the cells that nodes were placed at. Press L over the canvas to do the same.");
        if (view.Authored && a.all_of<Subgraph>(view.Graph)) {
            const auto use = page.Path.empty() ? state::Null : page.Path.back();
            const auto uses = &a == &r ? UseCount(UsesOf(r, panel), view.Graph) : 0u;
            AlignTextToFramePadding();
            TextUnformatted(&a == &r ? UsesText(uses).c_str() : BuiltinSubgraphText);
            if (use != state::Null && (&a != &r || uses > 1u)) {
                SameLine();
                if (Button("Make unique") && interactive) action::Emit(action::nodes::MakeUnique{use});
                ui::Describe("Make unique", "Give this page's subgraph node its own copy of the subgraph, which its edits then change alone.");
            }
        }
        PushStyleVar(ImGuiStyleVar_WindowPadding, {0.f, 0.f});
        BeginChild("Canvas", {0.f, 0.f}, ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoMove);
        PopStyleVar();
        DrawCanvas(r, r.Resources.get<FrameState>(), panel, r.get<const NodeTheme>(state::Document), page, interactive);
        EndChild();
    }
    End();
}

CanvasGeometry DrawnGeometry(const state::Registry &r, const NodesPanel &panel) {
    auto &page = *panel.Page;
    const auto &view = page.View;
    PageScreen graph{r.get<const NodeTheme>(state::Document), {0.f, 0.f}, 1.f, 1.f, NoNode, page};
    for (uint32_t slot = 0u; slot < view.Wires.size(); ++slot) {
        if (view.Wires[slot].FromNode != NoNode) graph.ShownWires.push_back(slot);
    }
    const auto rect = [](const Box &box) { return CanvasGeometry::Rect{{float(box.X), float(box.Y)}, {float(box.X + box.W), float(box.Y + box.H)}}; };
    CanvasGeometry geometry{page.Boxes | std::views::transform(rect) | std::ranges::to<std::vector>(), page.Lanes.Cells | std::views::transform(rect) | std::ranges::to<std::vector>(), {}};
    ForEachWire(graph, [&](Wire wire, NodeLink link, uint32_t node, uint16_t) {
        geometry.Wires.push_back({link.FromNode, node, wire | std::views::transform([](ImVec2 p) { return vec2{p.x, p.y}; }) | std::ranges::to<std::vector>()});
    });
    return geometry;
}

std::vector<action::nodes::Link> MakeLinksOf(const state::Registry &r, const NodesPanel &panel, bool replace) {
    return MakeLinks(*panel.Page, SelectedNodes(r, panel.Page->View), replace);
}

state::Entity DrawNodeParameters(state::Registry &r, NodesPanel &panel, bool interactive) {
    SettleCanvas(r, panel);
    const auto &page = PageOf(r, panel);
    const auto &view = page.View;
    if (!view.Authored) return state::Null;
    const auto &a = *view.Authored;
    const auto owner = view.Graph;
    if (a.all_of<Subgraph>(owner)) {
        PushID("Subgraph");
        auto name = GetName(a, owner);
        SeparatorText(name.c_str());
        if (&a == &r) ui::Gesture(InputText("Name", &name) && interactive, [&] { return action::nodes::RenameItem{owner, name}; });
        DrawSubgraphInterface(r, {&a, owner}, interactive);
        PopID();
    }
    const bool editable = &a == &r;
    const auto node = editable ? ActiveIndex(r, view) : NodeOf(view, panel.Canvas.Inspected);
    if (editable && node == NoNode) TextWrapped("Right click or press Shift+A to add a node.");
    // Both boundary nodes use the subgraph interface already visible in Properties.
    else if (node != NoNode && view.Nodes[node].Item != owner && (editable || view.Nodes[node].Kind != KindOf<SubgraphNode>)) DrawParameters(r, panel, page, node, interactive);
    return editable ? owner : page.Path.back();
}
void DrawEditor(auto &e, std::type_identity<CellSize>) {
    BeginDisabled(e.template Read<&CellSize::FollowFrameHeight>());
    e.template Draw<&CellSize::Points>();
    EndDisabled();
    SameLine();
    e.template Draw<&CellSize::FollowFrameHeight>();
}
void DrawNodeStyle(state::Registry &r) {
    if (Button("Reset")) action::Emit(action::view::ResetNodeTheme{});
    ui::DrawFields<NodeTheme>(ui::Edit{r, state::Document});
}
} // namespace graph
