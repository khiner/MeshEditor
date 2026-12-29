#include "graph/BuiltinSubgraphs.h"
#include "action/Nodes.h"
#include "graph/OpNodes.h"
#include "scene/Entity.h"
#include "state/Registry.h"

namespace graph {
namespace {
using action::nodes::Action, action::nodes::AddNode, action::nodes::ExposeSocket, action::nodes::Link, action::nodes::OpInputValue, action::nodes::OpLiteral, action::nodes::SetOpInput, action::nodes::SetOpOutputType;

state::Entity Inner(state::Registry &r, state::Entity subgraph, uint16_t kind) {
    action::nodes::Apply(r, Action{AddNode{subgraph, action::nodes::KindNode{kind}}});
    return r.get<const GraphNodes>(subgraph).Last;
}
uint16_t Expose(state::Registry &r, state::Entity subgraph, state::Entity node, uint16_t socket, const char *name) {
    action::nodes::Apply(r, Action{ExposeSocket{subgraph, node, socket, name}});
    return r.get<const SubgraphInterface>(subgraph).Ports.back().Id;
}
OpLiteral Numbers(std::initializer_list<float> values, mx::Type type = mx::Type::Float) {
    return {type, values | std::views::transform([](float value) { return std::bit_cast<uint32_t>(value); }) | std::ranges::to<std::vector>()};
}
state::Entity InnerOp(state::Registry &r, state::Entity subgraph, std::string node, std::initializer_list<std::pair<const char *, OpInputValue>> inputs = {}) {
    action::nodes::Apply(r, Action{AddNode{subgraph, action::nodes::OpNode{std::move(node)}}});
    const auto op = r.get<const GraphNodes>(subgraph).Last;
    for (const auto &[input, value] : inputs) action::nodes::Apply(r, Action{SetOpInput{op, input, std::make_unique<OpInputValue>(value)}});
    return op;
}
uint16_t OpInput(const state::Registry &r, state::Entity node, std::string_view name) { return *InputSocket(*DefinitionOf(r.get<const Op>(node).Node), name); }
uint16_t Out(const state::Registry &r, state::Entity node) { return InputCountOf(r, node); }
void Wire(state::Registry &r, state::Entity subgraph, state::Entity from, state::Entity to, uint16_t socket) {
    action::nodes::Apply(r, Action{Link{subgraph, from, Out(r, from), to, socket}});
}
void WirePort(state::Registry &r, state::Entity subgraph, uint16_t port, state::Entity to, uint16_t socket) {
    action::nodes::Apply(r, Action{Link{subgraph, subgraph, port, to, socket}});
}

void SplitBySolid(state::Registry &r, state::Entity subgraph) {
    const auto outside = Inner(r, subgraph, KindOf<Boolean>);
    const auto inside = Inner(r, subgraph, KindOf<Boolean>);
    r.replace<Boolean>(outside, Boolean{.Operation = BooleanOperation::Difference});
    r.replace<Boolean>(inside, Boolean{.Operation = BooleanOperation::Intersection});
    WirePort(r, subgraph, Expose(r, subgraph, outside, 0u, "Solid"), inside, 0u);
    WirePort(r, subgraph, Expose(r, subgraph, outside, 1u, "Cutter"), inside, 1u);
    Expose(r, subgraph, outside, Out(r, outside), "Outside");
    Expose(r, subgraph, inside, Out(r, inside), "Inside");
}
void HullOfObjects(state::Registry &r, state::Entity subgraph) {
    const auto join = Inner(r, subgraph, KindOf<Join>);
    const auto hull = Inner(r, subgraph, KindOf<action::mesh::ConvexHull>);
    Wire(r, subgraph, join, hull, 0u);
    Expose(r, subgraph, join, 0u, "Mesh 1");
    Expose(r, subgraph, join, 0u, "Mesh 2");
    Expose(r, subgraph, hull, Out(r, hull), "Hull");
}
// Cut each selected edge ring Cuts times and select the new loops.
state::Entity CutRings(state::Registry &r, state::Entity subgraph) {
    const auto selected = InnerOp(r, subgraph, "selection");
    const auto ring = InnerOp(r, subgraph, "edgering");
    const auto cut = Inner(r, subgraph, KindOf<action::mesh::Subdivide>);
    r.replace<action::mesh::Subdivide>(cut, action::mesh::Subdivide{.NewLoopsOnly = true});
    Wire(r, subgraph, selected, ring, 0u);
    Wire(r, subgraph, ring, cut, 1u);
    Expose(r, subgraph, cut, 0u, "Mesh");
    Expose(r, subgraph, selected, 0u, "Edges");
    Expose(r, subgraph, cut, ParameterSocket<&action::mesh::Subdivide::Cuts>, "Cuts");
    return cut;
}
void LoopCut(state::Registry &r, state::Entity subgraph) {
    const auto cut = CutRings(r, subgraph);
    Expose(r, subgraph, cut, Out(r, cut), "Mesh");
}
void LoopCutAndSlide(state::Registry &r, state::Entity subgraph) {
    const auto cut = CutRings(r, subgraph);
    const auto slide = Inner(r, subgraph, KindOf<EdgeSlide>);
    r.emplace<PublishSelection>(cut);
    r.emplace<InlineSelection>(slide, InlineSelection{.Domain = Element::Edge, .Published = true});
    r.replace<EdgeSlide>(slide, EdgeSlide{.Factor = 0.f});
    Wire(r, subgraph, cut, slide, 0u);
    Expose(r, subgraph, slide, ParameterSocket<&EdgeSlide::Factor>, "Factor");
    Expose(r, subgraph, slide, ParameterSocket<&EdgeSlide::Direction>, "Direction");
    Expose(r, subgraph, slide, ParameterSocket<&EdgeSlide::Reference>, "Reference");
    Expose(r, subgraph, slide, Out(r, slide), "Mesh");
}
void FillHoles(state::Registry &r, state::Entity subgraph) {
    const auto boundary = InnerOp(r, subgraph, "boundary");
    const auto fill = Inner(r, subgraph, KindOf<action::mesh::Fill>);
    r.replace<action::mesh::Fill>(fill, action::mesh::Fill{.Sides = 4u});
    Wire(r, subgraph, boundary, fill, 1u);
    Expose(r, subgraph, fill, 0u, "Mesh");
    Expose(r, subgraph, fill, ParameterSocket<&action::mesh::Fill::Sides>, "Sides");
    Expose(r, subgraph, fill, Out(r, fill), "Mesh");
}
// Cap the cut by filling boundary edges on the bisect plane.
struct Capped {
    state::Entity Bisect, Fill;
    uint16_t Point, Normal;
};
void LinkPlane(state::Registry &r, state::Entity subgraph, const Capped &capped, state::Entity side) {
    WirePort(r, subgraph, capped.Point, side, OpInput(r, side, "point"));
    WirePort(r, subgraph, capped.Normal, side, OpInput(r, side, "normal"));
}
Capped CappedBisect(state::Registry &r, state::Entity subgraph, const Bisect &parameters) {
    const auto bisect = Inner(r, subgraph, KindOf<Bisect>);
    const auto on = InnerOp(r, subgraph, "planeside");
    // Both endpoints must lie on the plane.
    const auto edges = InnerOp(r, subgraph, "convertdomain", {{"source", "vertex"}, {"target", "edge"}, {"mode", "all"}});
    const auto boundary = InnerOp(r, subgraph, "boundary");
    const auto both = InnerOp(r, subgraph, "and");
    const auto fill = Inner(r, subgraph, KindOf<action::mesh::Fill>);
    r.replace<Bisect>(bisect, parameters);
    Wire(r, subgraph, bisect, fill, 0u);
    Wire(r, subgraph, on, edges, 0u);
    Wire(r, subgraph, edges, both, 0u);
    Wire(r, subgraph, boundary, both, 1u);
    Wire(r, subgraph, both, fill, 1u);
    Expose(r, subgraph, bisect, 0u, "Mesh");
    const Capped capped{bisect, fill, Expose(r, subgraph, bisect, ParameterSocket<&Bisect::Point>, "Point"), Expose(r, subgraph, bisect, ParameterSocket<&Bisect::Normal>, "Normal")};
    LinkPlane(r, subgraph, capped, on);
    return capped;
}
void BisectFill(state::Registry &r, state::Entity subgraph) {
    const auto capped = CappedBisect(r, subgraph, Bisect{.ClearInner = true});
    Expose(r, subgraph, capped.Bisect, ParameterSocket<&Bisect::ClearInner>, "Clear Inner");
    Expose(r, subgraph, capped.Bisect, ParameterSocket<&Bisect::ClearOuter>, "Clear Outer");
    Expose(r, subgraph, capped.Fill, Out(r, capped.Fill), "Mesh");
    Expose(r, subgraph, capped.Fill, Out(r, capped.Fill) + 1u, "Fill");
}
// Cap the back half before deleting its off-plane vertices.
void CrossSection(state::Registry &r, state::Entity subgraph) {
    const auto capped = CappedBisect(r, subgraph, Bisect{.Normal = {0, 0, 1}, .ClearOuter = true});
    // Side 1 is behind the plane.
    const auto behind = InnerOp(r, subgraph, "planeside", {{"side", OpLiteral{mx::Type::Integer, {1u}}}});
    const auto clear = Inner(r, subgraph, KindOf<action::mesh::Delete>);
    LinkPlane(r, subgraph, capped, behind);
    Wire(r, subgraph, capped.Fill, clear, 0u);
    Wire(r, subgraph, behind, clear, 1u);
    Expose(r, subgraph, clear, Out(r, clear), "Section");
}
// Reflect the front half, reverse the winding and weld the halves on the plane.
void Symmetrize(state::Registry &r, state::Entity subgraph) {
    const auto bisect = Inner(r, subgraph, KindOf<Bisect>);
    const auto mirror = Inner(r, subgraph, KindOf<TransformElements>);
    const auto flip = Inner(r, subgraph, KindOf<action::mesh::FlipNormals>);
    const auto join = Inner(r, subgraph, KindOf<Join>);
    const auto weld = Inner(r, subgraph, KindOf<action::mesh::Merge>);
    r.replace<Bisect>(bisect, Bisect{.ClearInner = true});
    r.replace<TransformElements>(mirror, TransformElements{.Mirror = {1, 0, 0}});
    // Snap cut vertices to the plane to align them with their reflections within rounding error.
    r.replace<action::mesh::Merge>(weld, action::mesh::Merge{.Mode = action::mesh::MergeMode::ByDistance, .Distance = 1e-5f});
    Wire(r, subgraph, bisect, join, 0u);
    Wire(r, subgraph, bisect, mirror, 0u);
    Wire(r, subgraph, mirror, flip, 0u);
    Wire(r, subgraph, flip, join, 0u);
    Wire(r, subgraph, join, weld, 0u);
    Expose(r, subgraph, bisect, 0u, "Mesh");
    WirePort(r, subgraph, Expose(r, subgraph, bisect, ParameterSocket<&Bisect::Point>, "Point"), mirror, ParameterSocket<&TransformElements::Pivot>);
    WirePort(r, subgraph, Expose(r, subgraph, bisect, ParameterSocket<&Bisect::Normal>, "Normal"), mirror, ParameterSocket<&TransformElements::Mirror>);
    Expose(r, subgraph, weld, Out(r, weld), "Mesh");
}
// The model's mesh has several times the triangles an object needs and no texture coordinates.
void ImageToObject(state::Registry &r, state::Entity subgraph) {
    const auto made = Inner(r, subgraph, KindOf<ImageToMesh>);
    const auto boundary = InnerOp(r, subgraph, "boundary");
    const auto fill = Inner(r, subgraph, KindOf<action::mesh::Fill>);
    r.replace<action::mesh::Fill>(fill, action::mesh::Fill{.Sides = 16u});
    const auto simplify = Inner(r, subgraph, KindOf<action::mesh::Simplify>);
    r.replace<action::mesh::Simplify>(simplify, action::mesh::Simplify{.Triangles = 100'000u});
    r.emplace<InlineSelection>(simplify, InlineSelection{.Domain = Element::Edge, .All = true});
    // A part that collapses entirely leaves vertices and edges without a face.
    const auto loose = Inner(r, subgraph, KindOf<action::mesh::Delete>);
    r.replace<action::mesh::Delete>(loose, action::mesh::Delete{.Mode = action::mesh::DeleteMode::Loose});
    r.emplace<InlineSelection>(loose, InlineSelection{.Domain = Element::Vertex, .All = true});
    const auto unwrap = Inner(r, subgraph, KindOf<Unwrap>);
    // The model's per-vertex values are too coarse for textures.
    const auto paint = Inner(r, subgraph, KindOf<MeshToTexture>);
    auto from = made;
    for (const auto to : {fill, simplify, loose, unwrap, paint}) Wire(r, subgraph, std::exchange(from, to), to, 0u);
    Wire(r, subgraph, boundary, fill, 1u);
    const auto image = Expose(r, subgraph, made, 0u, "Image");
    const auto seed = Expose(r, subgraph, made, ParameterSocket<&ImageToMesh::Seed>, "Seed");
    WirePort(r, subgraph, image, paint, 1u);
    WirePort(r, subgraph, seed, paint, ParameterSocket<&MeshToTexture::Seed>);
    Expose(r, subgraph, simplify, ParameterSocket<&action::mesh::Simplify::Triangles>, "Triangles");
    Expose(r, subgraph, paint, Out(r, paint), "Mesh");
}
// The image has the shapes of the mesh seen from +Z, the side that the texture model takes it to show.
// The texture model's authors cut the subject out first.
void TextToTexture(state::Registry &r, state::Entity subgraph) {
    const auto view = Inner(r, subgraph, KindOf<MeshToImage>);
    const auto image = InnerOp(r, subgraph, "text2image");
    const auto subject = InnerOp(r, subgraph, "cutout");
    const auto paint = Inner(r, subgraph, KindOf<MeshToTexture>);
    Wire(r, subgraph, view, image, OpInput(r, image, "depth"));
    Wire(r, subgraph, image, subject, OpInput(r, subject, "in"));
    Wire(r, subgraph, subject, paint, 1u);
    WirePort(r, subgraph, Expose(r, subgraph, paint, 0u, "Mesh"), view, 0u);
    Expose(r, subgraph, image, OpInput(r, image, "prompt"), "Prompt");
    WirePort(r, subgraph, Expose(r, subgraph, image, OpInput(r, image, "seed"), "Seed"), paint, ParameterSocket<&MeshToTexture::Seed>);
    Expose(r, subgraph, paint, Out(r, paint), "Mesh");
}
void ToMaterial(state::Registry &r, state::Entity subgraph, const char *op, const char *input, const char *name) {
    const auto maps = InnerOp(r, subgraph, op);
    Expose(r, subgraph, maps, OpInput(r, maps, input), name);
    Expose(r, subgraph, maps, OpInput(r, maps, "seed"), "Seed");
    Expose(r, subgraph, maps, OpInput(r, maps, "tileable"), "Tileable");
    std::optional<uint16_t> tiling;
    const auto sampled = [&](uint16_t output, OpLiteral none) {
        const auto image = InnerOp(r, subgraph, "tiledimage", {{"default", std::move(none)}});
        action::nodes::Apply(r, Action{Link{subgraph, maps, uint16_t(Out(r, maps) + output), image, OpInput(r, image, "file")}});
        if (tiling) WirePort(r, subgraph, *tiling, image, OpInput(r, image, "uvtiling"));
        else tiling = Expose(r, subgraph, image, OpInput(r, image, "uvtiling"), "Tiling");
        return image;
    };
    const auto color = sampled(0u, Numbers({.5f, .5f, .5f}, mx::Type::Color3)), normal = sampled(1u, Numbers({.5f, .5f, 1.f}, mx::Type::Vector3));
    const auto height = sampled(2u, Numbers({.5f})), roughness = sampled(3u, Numbers({.5f})), metallic = sampled(4u, Numbers({0.f}));
    const auto with = [&](const char *op, state::Entity from, float value) {
        const auto node = InnerOp(r, subgraph, op, {{"in2", Numbers({value})}});
        Wire(r, subgraph, from, node, OpInput(r, node, "in1"));
        return node;
    };
    // The surface takes a signed tangent-space normal.
    const auto signed_normal = with("subtract", with("multiply", normal, 2.f), 1.f);
    const auto slope = InnerOp(r, subgraph, "combine3", {{"in1", Numbers({1.f})}, {"in2", Numbers({1.f})}, {"in3", Numbers({1.f})}}), scaled = InnerOp(r, subgraph, "multiply");
    action::nodes::Apply(r, Action{SetOpOutputType{slope, mx::Type::Vector3}});
    Wire(r, subgraph, signed_normal, scaled, OpInput(r, scaled, "in1"));
    Wire(r, subgraph, slope, scaled, OpInput(r, scaled, "in2"));
    const auto displacement = with("multiply", with("subtract", height, .5f), .05f);
    WirePort(r, subgraph, Expose(r, subgraph, slope, OpInput(r, slope, "in1"), "Normal Scale"), slope, OpInput(r, slope, "in2"));
    Expose(r, subgraph, displacement, OpInput(r, displacement, "in2"), "Displacement Scale");
    for (const auto &[node, title] : std::initializer_list<std::pair<state::Entity, const char *>>{{color, "Base Color"}, {metallic, "Metallic"}, {roughness, "Roughness"}, {scaled, "Normal"}, {displacement, "Displacement"}}) Expose(r, subgraph, node, Out(r, node), title);
}
void TextToMaterial(state::Registry &r, state::Entity subgraph) { ToMaterial(r, subgraph, "text2material", "prompt", "Prompt"); }
void ImageToMaterial(state::Registry &r, state::Entity subgraph) { ToMaterial(r, subgraph, "image2material", "in", "Image"); }
} // namespace

const std::array<BuiltinSubgraphSpec, BuiltinSubgraphCount> BuiltinSubgraphs{{
    {"Split by Solid", KindGroup::Combine, "Splits a closed mesh by a closed cutter into the part outside the cutter and the part inside it", SplitBySolid},
    {"Hull of Objects", KindGroup::Combine, "Builds the convex hull of two meshes together", HullOfObjects},
    {"Loop Cut", KindGroup::Operators, "Cuts the edge rings through the selected edges and selects the new loops", LoopCut},
    {"Loop Cut and Slide", KindGroup::Operators, "Cuts the edge rings through the selected edges and slides the new loops along their faces", LoopCutAndSlide},
    {"Fill Holes", KindGroup::Operators, "Fills each boundary loop of at most Sides edges", FillHoles},
    {"Bisect Fill", KindGroup::Operators, "Cuts the mesh along a plane, deletes the vertices on the cleared sides and fills the cut on the plane", BisectFill},
    {"Cross Section", KindGroup::Operators, "Leaves the region where a plane crosses the mesh", CrossSection},
    {"Symmetrize", KindGroup::Operators, "Replaces the side behind a plane with the reflection of the side in front, welded where the halves meet", Symmetrize},
    {"Image to Object", KindGroup::Generators, "Makes a mesh of the object an image shows, with a model, fills its small holes, simplifies it to Triangles triangles, deletes loose vertices and edges, unwraps it, and paints its textures from the image", ImageToObject, true},
    {"Text to Texture", KindGroup::Attributes, "Makes an image from a prompt, with a model, cuts out its subject, and gives the mesh a material with textures painted from it. The mesh needs texture coordinates, such as an Unwrap node's. Describe the object as seen from the front for the closest textures. Each seed makes another image and other textures.", TextToTexture, true},
    {"Text to Material", KindGroup::Materials, "Makes the inputs of a surface from a prompt, such as mossy cobblestones, with a model. Link each output to the Surface input of its name. Displacement moves the mesh's own vertices, so it needs a finely divided mesh. Each seed makes another material.", TextToMaterial, true},
    {"Image to Material", KindGroup::Materials, "Makes the inputs of a surface that resembles an image, with a model. It makes a new material, and does not separate the image itself into maps. Link each output to the Surface input of its name. Each seed makes another material.", ImageToMaterial, true},
}};

namespace {
struct Built {
    std::unique_ptr<state::Registry> Registry;
    std::array<state::Entity, BuiltinSubgraphCount> Subgraphs;
};
// Keep construction order fixed to reproduce node IDs across sessions.
const Built &BuiltSubgraphs() {
    static const Built built = [] {
        Built b{std::make_unique<state::Registry>(), {}};
        auto &r = *b.Registry;
        r.Resources.emplace<BuiltinSubgraphLiterals>();
        for (size_t i = 0; i < BuiltinSubgraphs.size(); ++i) {
            const auto subgraph = b.Subgraphs[i] = r.create();
            r.emplace<Subgraph>(subgraph);
            r.emplace<GraphNodes>(subgraph);
            r.emplace<SubgraphInterface>(subgraph);
            r.emplace<Name>(subgraph, BuiltinSubgraphs[i].Name);
            BuiltinSubgraphs[i].Define(r, subgraph);
        }
        r.clear<GraphActive>();
        return b;
    }();
    return built;
}
} // namespace

const state::Registry &BuiltinSubgraphRegistry() { return *BuiltSubgraphs().Registry; }
SubgraphRef BuiltinSubgraph(BuiltinSubgraphId id) { return {&BuiltinSubgraphRegistry(), BuiltSubgraphs().Subgraphs[size_t(id)]}; }
} // namespace graph
