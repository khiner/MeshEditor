#include "ops/TextureGraph.h"
#include "Variant.h"
#include "mesh/NamedAttribute.h"

#include <cmath>
#include <ranges>

namespace ops {
std::optional<UvTransform> UvTransformOf(const std::array<float, 6> &m) {
    const float sx = std::hypot(m[0], m[3]);
    if (sx == 0.f) return {};
    const float rotation = std::atan2(m[3], m[0]), c = std::cos(rotation), s = std::sin(rotation);
    const float sy = c * m[4] - s * m[1];
    if (std::abs(-s * sy - m[1]) > 1e-6f * std::max(1.f, std::abs(sy)) || std::abs(c * sy - m[4]) > 1e-6f * std::max(1.f, std::abs(sy))) return {};
    // Round each product separately to preserve the row offsets as exact float differences.
    const float shift = s * sy, lift = 1.f - c * sy;
    return UvTransform{.Offset = {m[2] - shift, lift - m[5]}, .Scale = {sx, sy}, .Rotation = rotation};
}

TextureSampling ImageSampling(std::string_view u, std::string_view v, std::string_view filter, bool srgb) {
    const auto wrap = [](std::string_view mode) {
        if (mode.empty()) return TextureWrap::Repeat;
        const auto it = std::ranges::find(AddressModes, mode);
        return it == AddressModes.end() ? TextureWrap::ClampToEdge : TextureWrap(it - AddressModes.begin());
    };
    const auto [mag, min, mip] = FiltertypeFilters(filter);
    return {wrap(u), wrap(v), mag, min, mip, srgb};
}

std::tuple<TextureFilter, TextureFilter, MipFilter> FiltertypeFilters(std::string_view filtertype) {
    if (filtertype == "closest") return {TextureFilter::Nearest, TextureFilter::Nearest, MipFilter::Nearest};
    return {TextureFilter::Linear, TextureFilter::Linear, MipFilter::Linear};
}

Graph TextureGraph(const mx::Library &lib, const TextureInfo &texture, std::string_view uv_name, mx::Type type, std::optional<uint32_t> channel, bool keyed, std::array<uint32_t, 3> *transform_nodes) {
    Graph graph;
    std::vector<mx::Type> types;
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
    const bool transform = keyed || texture.UvOffset != vec2{0} || texture.UvScale != vec2{1} || texture.UvRotation != 0.f;
    // An image reads the first coordinates by default.
    const bool explicit_uv = uv_name != UvSetName(0) || transform;
    Source coordinates;
    if (explicit_uv) coordinates = add("geompropvalue", {{"geomprop", Literal{mx::Type::String, std::string{uv_name}}}}, mx::Type::Vector2);
    if (transform) {
        const auto literal = [&](vec2 v) { return Literal{mx::Type::Vector2, words(v.x, v.y)}; };
        const auto binary = [&](std::string_view op, Source from, Source value) {
            return add(op, {{"in1", std::move(from)}, {"in2", std::move(value)}}, mx::Type::Vector2);
        };
        // Flip V on both sides of the V-down texture transform.
        const auto flip = [&](Source value) {
            return binary("add", binary("multiply", std::move(value), literal({1, -1})), literal({0, 1}));
        };
        const auto uv = flip(coordinates);
        if (transform_nodes) (*transform_nodes)[1] = uint32_t(graph.Nodes.size());
        const auto scaled = binary("multiply", uv, literal(texture.UvScale));
        if (transform_nodes) (*transform_nodes)[2] = uint32_t(graph.Nodes.size());
        const auto degrees = add("multiply", {{"in1", Literal{mx::Type::Float, words(texture.UvRotation)}}, {"in2", Literal{mx::Type::Float, words(DegreesPerRadian)}}}, mx::Type::Float);
        const auto rotated = add("rotate2d", {{"in", scaled}, {"amount", degrees}}, mx::Type::Vector2);
        if (transform_nodes) (*transform_nodes)[0] = uint32_t(graph.Nodes.size());
        coordinates = flip(binary("add", rotated, literal(texture.UvOffset)));
    }
    const auto sampling = UnpackSampling(texture.Sampling);
    std::vector<Input> inputs{{"file", Image{0u}}, {"uaddressmode", Literal{mx::Type::String, std::string{AddressMode(sampling.WrapS)}}}, {"vaddressmode", Literal{mx::Type::String, std::string{AddressMode(sampling.WrapT)}}}};
    if (explicit_uv) inputs.push_back({"texcoord", coordinates});
    // Select closest only when both filters use nearest sampling.
    if (sampling.MagFilter == TextureFilter::Nearest && sampling.MinFilter == TextureFilter::Nearest) inputs.push_back({"filtertype", Literal{mx::Type::String, std::string{"closest"}}});
    auto out = add("image", std::move(inputs), channel ? mx::Type::Color4 : type);
    if (channel) out = add("extract", {{"in", out}, {"index", Literal{mx::Type::Integer, words(int32_t(*channel))}}}, mx::Type::Float);
    graph.Outputs.push_back(std::get<Link>(out));
    return graph;
}
} // namespace ops
