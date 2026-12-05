#include "ops/TextureGraph.h"
#include "Variant.h"

#include <cmath>
#include <ranges>

namespace ops {
std::string_view AddressMode(TextureWrap wrap) {
    switch (wrap) {
        case TextureWrap::ClampToEdge: return "clamp";
        case TextureWrap::ClampToBlack: return "constant";
        case TextureWrap::MirroredRepeat: return "mirror";
        case TextureWrap::Repeat: return "periodic";
    }
    std::unreachable();
}

Graph TextureGraph(const mx::Library &lib, const TextureInfo &texture, mx::Type type, std::optional<uint32_t> channel) {
    Graph graph;
    std::vector<mx::Type> types; // By node, its output's type
    const auto type_of = [&](const Source &source) {
        return std::visit(overloaded{[](const Literal &l) { return l.Type; }, [](const Word &w) { return w.Type; }, [&](const Link &l) { return types[l.Node]; }, [](const Image &) { return mx::Type::Filename; }}, source);
    };
    const auto add = [&](std::string_view node, std::vector<Input> inputs, mx::Type output) -> Source {
        const auto typed = inputs | std::views::transform([&](const Input &input) { return mx::TypedInput{input.Name, type_of(input.Source)}; }) | std::ranges::to<std::vector>();
        graph.Nodes.push_back({.Op = Resolve(lib, node, typed, output)->Declaration, .Inputs = std::move(inputs)});
        types.push_back(output);
        return Link{uint32_t(graph.Nodes.size() - 1u), 0u};
    };
    const auto words = [](auto... values) { return mx::Value{std::vector<uint32_t>{std::bit_cast<uint32_t>(values)...}}; };
    auto coordinates = add("texcoord", {{"index", Literal{mx::Type::Integer, words(int32_t(texture.TexCoord))}}}, mx::Type::Vector2);
    if (texture.UvOffset != vec2{0} || texture.UvScale != vec2{1} || texture.UvRotation != 0.f) {
        // A material's coordinates (u, 1 - v) scale, rotate and offset, and the image reads the result with V flipped back.
        const float c = std::cos(texture.UvRotation), s = std::sin(texture.UvRotation);
        const float sx = texture.UvScale.x, sy = texture.UvScale.y, ox = texture.UvOffset.x, oy = texture.UvOffset.y;
        const auto row = [&](float wx, float wy, float bias) {
            const auto dot = add("dotproduct", {{"in1", coordinates}, {"in2", Literal{mx::Type::Vector2, words(wx, wy)}}}, mx::Type::Float);
            return add("add", {{"in1", dot}, {"in2", Literal{mx::Type::Float, words(bias)}}}, mx::Type::Float);
        };
        coordinates = add("combine2", {{"in1", row(c * sx, -s * sy, s * sy + ox)}, {"in2", row(s * sx, c * sy, 1.f - c * sy - oy)}}, mx::Type::Vector2);
    }
    const auto sampled = channel ? mx::Type::Color4 : type;
    const auto sampling = UnpackSampling(texture.Sampling);
    auto out = add("image", {{"file", Image{0u}}, {"texcoord", coordinates}, {"uaddressmode", Literal{mx::Type::String, std::string{AddressMode(sampling.WrapS)}}}, {"vaddressmode", Literal{mx::Type::String, std::string{AddressMode(sampling.WrapT)}}}}, sampled);
    if (channel) out = add("extract", {{"in", out}, {"index", Literal{mx::Type::Integer, words(int32_t(*channel))}}}, mx::Type::Float);
    graph.Outputs.push_back(std::get<Link>(out));
    return graph;
}
} // namespace ops
