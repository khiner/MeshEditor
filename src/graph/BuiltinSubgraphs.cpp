#include "graph/BuiltinSubgraphs.h"
#include "action/Nodes.h"
#include "graph/OpNodes.h"
#include "scene/Entity.h"
#include "state/Registry.h"

namespace graph {
using action::nodes::OpInputValue, action::nodes::OpLiteral;

struct SubgraphBuilder {
    state::Registry &R;
    state::Entity Subgraph;

    void Apply(const action::nodes::Action &action) const { action::nodes::Apply(R, action); }
    state::Entity AddNode(action::nodes::NodeSpec node) const {
        Apply(action::nodes::AddNode{Subgraph, std::move(node)});
        return R.get<const GraphNodes>(Subgraph).Last;
    }
    template<typename K> state::Entity Add(const K &parameters = {}) const {
        const auto node = AddNode(action::nodes::KindNode{KindOf<K>});
        R.replace<K>(node, parameters);
        return node;
    }
    state::Entity AddOp(std::string node, std::initializer_list<std::pair<const char *, OpInputValue>> inputs = {}) const {
        const auto op = AddNode(action::nodes::OpNode{std::move(node)});
        for (const auto &[input, value] : inputs) Apply(action::nodes::SetOpInput{op, input, std::make_unique<OpInputValue>(value)});
        return op;
    }
    uint16_t Out(state::Entity node, uint16_t output) const { return InputCountOf(R, node) + output; }
    uint16_t Socket(state::Entity, uint16_t socket) const { return socket; }
    uint16_t Socket(state::Entity op, std::string_view input) const { return *InputSocket(*DefinitionOf(R.get<const Op>(op).Node), input); }
    uint16_t Expose(state::Entity node, auto socket, const char *name) const {
        Apply(action::nodes::ExposeSocket{Subgraph, node, Socket(node, socket), name});
        return R.get<const SubgraphInterface>(Subgraph).Ports.back().Id;
    }
    template<auto Parameter> uint16_t Expose(state::Entity node, const char *name) const { return Expose(node, ParameterSocket<Parameter>, name); }
    void ExposeOut(state::Entity node, const char *name, uint16_t output = 0u) const { Expose(node, Out(node, output), name); }
    void Wire(state::Entity from, state::Entity to, auto socket, uint16_t output = 0u) const { Apply(action::nodes::Link{Subgraph, from, Out(from, output), to, Socket(to, socket)}); }
    void WirePort(uint16_t port, state::Entity to, auto socket) const { Apply(action::nodes::Link{Subgraph, Subgraph, port, to, Socket(to, socket)}); }
};

namespace {
OpLiteral Numbers(std::initializer_list<float> values, mx::Type type = mx::Type::Float) {
    return {type, values | std::views::transform([](float value) { return std::bit_cast<uint32_t>(value); }) | std::ranges::to<std::vector>()};
}

void SplitBySolid(const SubgraphBuilder &b) {
    const auto outside = b.Add(Boolean{.Operation = BooleanOperation::Difference});
    const auto inside = b.Add(Boolean{.Operation = BooleanOperation::Intersection});
    b.WirePort(b.Expose(outside, 0u, "Solid"), inside, 0u);
    b.WirePort(b.Expose(outside, 1u, "Cutter"), inside, 1u);
    b.ExposeOut(outside, "Outside");
    b.ExposeOut(inside, "Inside");
}
void HullOfObjects(const SubgraphBuilder &b) {
    const auto join = b.Add<Join>();
    const auto hull = b.Add<action::mesh::ConvexHull>();
    b.Wire(join, hull, 0u);
    b.Expose(join, 0u, "Mesh 1");
    b.Expose(join, 0u, "Mesh 2");
    b.ExposeOut(hull, "Hull");
}
// Cut each selected edge ring Cuts times and select the new loops.
state::Entity CutRings(const SubgraphBuilder &b) {
    const auto selected = b.AddOp("selection");
    const auto ring = b.AddOp("edgering");
    const auto cut = b.Add(action::mesh::Subdivide{.NewLoopsOnly = true});
    b.Wire(selected, ring, 0u);
    b.Wire(ring, cut, 1u);
    b.Expose(cut, 0u, "Mesh");
    b.Expose(selected, 0u, "Edges");
    b.Expose<&action::mesh::Subdivide::Cuts>(cut, "Cuts");
    return cut;
}
void LoopCut(const SubgraphBuilder &b) {
    b.ExposeOut(CutRings(b), "Mesh");
}
void LoopCutAndSlide(const SubgraphBuilder &b) {
    const auto cut = CutRings(b);
    const auto slide = b.Add(EdgeSlide{.Factor = 0.f});
    b.R.emplace<PublishSelection>(cut);
    b.R.emplace<InlineSelection>(slide, InlineSelection{.Domain = Element::Edge, .Published = true});
    b.Wire(cut, slide, 0u);
    b.Expose<&EdgeSlide::Factor>(slide, "Factor");
    b.Expose<&EdgeSlide::Direction>(slide, "Direction");
    b.Expose<&EdgeSlide::Reference>(slide, "Reference");
    b.ExposeOut(slide, "Mesh");
}
void FillHoles(const SubgraphBuilder &b) {
    const auto boundary = b.AddOp("boundary");
    const auto fill = b.Add(action::mesh::Fill{.Sides = 4u});
    b.Wire(boundary, fill, 1u);
    b.Expose(fill, 0u, "Mesh");
    b.Expose<&action::mesh::Fill::Sides>(fill, "Sides");
    b.ExposeOut(fill, "Mesh");
}
// Cap the cut by filling boundary edges on the bisect plane.
struct Capped {
    state::Entity Bisect, Fill;
    uint16_t Point, Normal;
};
void LinkPlane(const SubgraphBuilder &b, const Capped &capped, state::Entity side) {
    b.WirePort(capped.Point, side, "point");
    b.WirePort(capped.Normal, side, "normal");
}
Capped CappedBisect(const SubgraphBuilder &b, const Bisect &parameters) {
    const auto bisect = b.Add(parameters);
    const auto on = b.AddOp("planeside");
    // Both endpoints must lie on the plane.
    const auto edges = b.AddOp("convertdomain", {{"source", "vertex"}, {"target", "edge"}, {"mode", "all"}});
    const auto boundary = b.AddOp("boundary");
    const auto both = b.AddOp("and");
    const auto fill = b.Add<action::mesh::Fill>();
    b.Wire(bisect, fill, 0u);
    b.Wire(on, edges, 0u);
    b.Wire(edges, both, 0u);
    b.Wire(boundary, both, 1u);
    b.Wire(both, fill, 1u);
    b.Expose(bisect, 0u, "Mesh");
    const Capped capped{bisect, fill, b.Expose<&Bisect::Point>(bisect, "Point"), b.Expose<&Bisect::Normal>(bisect, "Normal")};
    LinkPlane(b, capped, on);
    return capped;
}
void BisectFill(const SubgraphBuilder &b) {
    const auto capped = CappedBisect(b, Bisect{.ClearInner = true});
    b.Expose<&Bisect::ClearInner>(capped.Bisect, "Clear Inner");
    b.Expose<&Bisect::ClearOuter>(capped.Bisect, "Clear Outer");
    b.ExposeOut(capped.Fill, "Mesh");
    b.ExposeOut(capped.Fill, "Fill", 1u);
}
// Cap the back half before deleting its off-plane vertices.
void CrossSection(const SubgraphBuilder &b) {
    const auto capped = CappedBisect(b, Bisect{.Normal = {0, 0, 1}, .ClearOuter = true});
    // Side 1 is behind the plane.
    const auto behind = b.AddOp("planeside", {{"side", OpLiteral{mx::Type::Integer, {1u}}}});
    const auto clear = b.Add<action::mesh::Delete>();
    LinkPlane(b, capped, behind);
    b.Wire(capped.Fill, clear, 0u);
    b.Wire(behind, clear, 1u);
    b.ExposeOut(clear, "Section");
}
// Reflect the front half, reverse the winding and weld the halves on the plane.
void Symmetrize(const SubgraphBuilder &b) {
    const auto bisect = b.Add(Bisect{.ClearInner = true});
    const auto mirror = b.Add(TransformElements{.Mirror = {1, 0, 0}});
    const auto flip = b.Add<action::mesh::FlipNormals>();
    const auto join = b.Add<Join>();
    // Snap cut vertices to the plane to align them with their reflections within rounding error.
    const auto weld = b.Add(action::mesh::Merge{.Mode = action::mesh::MergeMode::ByDistance, .Distance = 1e-5f});
    b.Wire(bisect, join, 0u);
    b.Wire(bisect, mirror, 0u);
    b.Wire(mirror, flip, 0u);
    b.Wire(flip, join, 0u);
    b.Wire(join, weld, 0u);
    b.Expose(bisect, 0u, "Mesh");
    b.WirePort(b.Expose<&Bisect::Point>(bisect, "Point"), mirror, ParameterSocket<&TransformElements::Pivot>);
    b.WirePort(b.Expose<&Bisect::Normal>(bisect, "Normal"), mirror, ParameterSocket<&TransformElements::Mirror>);
    b.ExposeOut(weld, "Mesh");
}
// The model's mesh has several times the triangles an object needs and no texture coordinates.
void ImageToObject(const SubgraphBuilder &b) {
    const auto made = b.Add<ImageToMesh>();
    const auto boundary = b.AddOp("boundary");
    const auto fill = b.Add(action::mesh::Fill{.Sides = 16u});
    const auto simplify = b.Add(action::mesh::Simplify{.Triangles = 100'000u});
    b.R.emplace<InlineSelection>(simplify, InlineSelection{.Domain = Element::Edge, .All = true});
    // A part that collapses entirely leaves vertices and edges without a face.
    const auto loose = b.Add(action::mesh::Delete{.Mode = action::mesh::DeleteMode::Loose});
    b.R.emplace<InlineSelection>(loose, InlineSelection{.Domain = Element::Vertex, .All = true});
    const auto unwrap = b.Add<Unwrap>();
    // The model's per-vertex values are too coarse for textures.
    const auto paint = b.Add<MeshToTexture>();
    auto from = made;
    for (const auto to : {fill, simplify, loose, unwrap, paint}) b.Wire(std::exchange(from, to), to, 0u);
    b.Wire(boundary, fill, 1u);
    const auto image = b.Expose(made, 0u, "Image");
    const auto seed = b.Expose<&ImageToMesh::Seed>(made, "Seed");
    b.WirePort(image, paint, 1u);
    b.WirePort(seed, paint, ParameterSocket<&MeshToTexture::Seed>);
    b.Expose<&action::mesh::Simplify::Triangles>(simplify, "Triangles");
    b.ExposeOut(paint, "Mesh");
}
// The image has the shapes of the mesh seen from +Z, the side that the texture model takes it to show.
// The texture model's authors cut the subject out first.
void TextToTexture(const SubgraphBuilder &b) {
    const auto view = b.Add<MeshToImage>();
    const auto image = b.AddOp("text2image");
    const auto subject = b.AddOp("cutout");
    const auto paint = b.Add<MeshToTexture>();
    b.Wire(view, image, "depth");
    b.Wire(image, subject, "in");
    b.Wire(subject, paint, 1u);
    b.WirePort(b.Expose(paint, 0u, "Mesh"), view, 0u);
    b.Expose(image, "prompt", "Prompt");
    b.WirePort(b.Expose(image, "seed", "Seed"), paint, ParameterSocket<&MeshToTexture::Seed>);
    b.ExposeOut(paint, "Mesh");
}
void ToMaterial(const SubgraphBuilder &b, const char *op, const char *input, const char *name) {
    const auto maps = b.AddOp(op);
    b.Expose(maps, input, name);
    b.Expose(maps, "seed", "Seed");
    b.Expose(maps, "tileable", "Tileable");
    std::optional<uint16_t> tiling;
    const auto sampled = [&](uint16_t output, OpLiteral none) {
        const auto image = b.AddOp("tiledimage", {{"default", std::move(none)}});
        b.Wire(maps, image, "file", output);
        if (tiling) b.WirePort(*tiling, image, "uvtiling");
        else tiling = b.Expose(image, "uvtiling", "Tiling");
        return image;
    };
    const auto color = sampled(0u, Numbers({.5f, .5f, .5f}, mx::Type::Color3)), normal = sampled(1u, Numbers({.5f, .5f, 1.f}, mx::Type::Vector3));
    const auto height = sampled(2u, Numbers({.5f})), roughness = sampled(3u, Numbers({.5f})), metallic = sampled(4u, Numbers({0.f}));
    const auto with = [&](const char *op, state::Entity from, float value) {
        const auto node = b.AddOp(op, {{"in2", Numbers({value})}});
        b.Wire(from, node, "in1");
        return node;
    };
    // The surface takes a signed tangent-space normal.
    const auto signed_normal = with("subtract", with("multiply", normal, 2.f), 1.f);
    const auto slope = b.AddOp("combine3", {{"in1", Numbers({1.f})}, {"in2", Numbers({1.f})}, {"in3", Numbers({1.f})}}), scaled = b.AddOp("multiply");
    b.Apply(action::nodes::SetOpOutputType{slope, mx::Type::Vector3});
    b.Wire(signed_normal, scaled, "in1");
    b.Wire(slope, scaled, "in2");
    const auto displacement = with("multiply", with("subtract", height, .5f), .05f);
    b.WirePort(b.Expose(slope, "in1", "Normal Scale"), slope, "in2");
    b.Expose(displacement, "in2", "Displacement Scale");
    for (const auto &[node, title] : std::initializer_list<std::pair<state::Entity, const char *>>{{color, "Base Color"}, {metallic, "Metallic"}, {roughness, "Roughness"}, {scaled, "Normal"}, {displacement, "Displacement"}}) b.ExposeOut(node, title);
}
void TextToMaterial(const SubgraphBuilder &b) { ToMaterial(b, "text2material", "prompt", "Prompt"); }
void ImageToMaterial(const SubgraphBuilder &b) { ToMaterial(b, "image2material", "in", "Image"); }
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
            BuiltinSubgraphs[i].Define({r, subgraph});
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
