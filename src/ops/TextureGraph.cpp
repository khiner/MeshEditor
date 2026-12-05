#include "ops/TextureGraph.h"
#include "Variant.h"

#include <cmath>
#include <numbers>
#include <ranges>

namespace ops {
std::optional<UvTransform> UvTransformOf(const std::array<float, 6> &m) {
    const float sx = std::hypot(m[0], m[3]);
    if (sx == 0.f) return {};
    const float rotation = std::atan2(m[3], m[0]), c = std::cos(rotation), s = std::sin(rotation);
    const float sy = c * m[4] - s * m[1];
    // A shear has no record transform.
    if (std::abs(-s * sy - m[1]) > 1e-6f * std::max(1.f, std::abs(sy)) || std::abs(c * sy - m[4]) > 1e-6f * std::max(1.f, std::abs(sy))) return {};
    // Each product rounds alone, so the offset is a difference of floats that the rows can hold exactly.
    const float shift = s * sy, lift = 1.f - c * sy;
    return UvTransform{.Offset = {m[2] - shift, lift - m[5]}, .Scale = {sx, sy}, .Rotation = rotation};
}

namespace {
float Step(float x, int ulps) {
    for (; ulps > 0; --ulps) x = std::nextafter(x, INFINITY);
    for (; ulps < 0; ++ulps) x = std::nextafter(x, -INFINITY);
    return x;
}

// The rows of the texture's transform, each pair of entries stepped through its nearest floats until the rows decompose into the texture's offset, scale and rotation.
// The rotation decomposes as the angle in [-pi, pi] that turns as it does.
std::array<float, 6> UvRowsOf(const TextureInfo &texture) {
    const float turn = float(std::remainder(double(texture.UvRotation), 2 * std::numbers::pi));
    const float c = std::cos(turn), s = std::sin(turn);
    const float sx = texture.UvScale.x, sy = texture.UvScale.y, ox = texture.UvOffset.x, oy = texture.UvOffset.y;
    const float shift = s * sy, lift = 1.f - c * sy;
    std::array<float, 6> m{c * sx, -s * sy, shift + ox, s * sx, c * sy, lift - oy};
    const auto settle = [&](uint32_t i, uint32_t j, auto &&reads_back) {
        const float x = m[i], y = m[j];
        for (const int reach : {0, 1, 2, 3}) {
            for (int dx = -reach; dx <= reach; ++dx) {
                for (int dy = -reach; dy <= reach; ++dy) {
                    if (std::max(std::abs(dx), std::abs(dy)) != reach) continue;
                    m[i] = Step(x, dx);
                    m[j] = Step(y, dy);
                    if (const auto t = UvTransformOf(m); t && reads_back(*t)) return;
                }
            }
        }
        m[i] = x;
        m[j] = y;
    };
    settle(0u, 3u, [&](const UvTransform &t) { return t.Scale.x == sx && t.Rotation == turn; });
    settle(1u, 4u, [&](const UvTransform &t) { return t.Scale.y == sy; });
    settle(2u, 5u, [&](const UvTransform &t) { return t.Offset.x == ox && t.Offset.y == oy; });
    return m;
}
} // namespace

std::string_view AddressMode(TextureWrap wrap) {
    switch (wrap) {
        case TextureWrap::ClampToEdge: return "clamp";
        case TextureWrap::ClampToBlack: return "constant";
        case TextureWrap::MirroredRepeat: return "mirror";
        case TextureWrap::Repeat: return "periodic";
    }
    std::unreachable();
}

std::tuple<TextureFilter, TextureFilter, MipFilter> FiltertypeFilters(std::string_view filtertype) {
    if (filtertype == "closest") return {TextureFilter::Nearest, TextureFilter::Nearest, MipFilter::Nearest};
    return {TextureFilter::Linear, TextureFilter::Linear, MipFilter::Linear};
}

Graph TextureGraph(const mx::Library &lib, const TextureInfo &texture, mx::Type type, std::optional<uint32_t> channel, bool keyed) {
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
    if (keyed || texture.UvOffset != vec2{0} || texture.UvScale != vec2{1} || texture.UvRotation != 0.f) {
        // A material's coordinates (u, 1 - v) scale, rotate and offset, and the image reads the result with V flipped back.
        const auto m = UvRowsOf(texture);
        const auto row = [&](float wx, float wy, float bias) {
            const auto dot = add("dotproduct", {{"in1", coordinates}, {"in2", Literal{mx::Type::Vector2, words(wx, wy)}}}, mx::Type::Float);
            return add("add", {{"in1", dot}, {"in2", Literal{mx::Type::Float, words(bias)}}}, mx::Type::Float);
        };
        coordinates = add("combine2", {{"in1", row(m[0], m[1], m[2])}, {"in2", row(m[3], m[4], m[5])}}, mx::Type::Vector2);
    }
    const auto sampled = channel ? mx::Type::Color4 : type;
    const auto sampling = UnpackSampling(texture.Sampling);
    std::vector<Input> inputs{{"file", Image{0u}}, {"texcoord", coordinates}, {"uaddressmode", Literal{mx::Type::String, std::string{AddressMode(sampling.WrapS)}}}, {"vaddressmode", Literal{mx::Type::String, std::string{AddressMode(sampling.WrapT)}}}};
    // MaterialX's one filter type is closest where both filters are nearest, and linear otherwise.
    if (sampling.MagFilter == TextureFilter::Nearest && sampling.MinFilter == TextureFilter::Nearest) inputs.push_back({"filtertype", Literal{mx::Type::String, std::string{"closest"}}});
    auto out = add("image", std::move(inputs), sampled);
    if (channel) out = add("extract", {{"in", out}, {"index", Literal{mx::Type::Integer, words(int32_t(*channel))}}}, mx::Type::Float);
    graph.Outputs.push_back(std::get<Link>(out));
    return graph;
}
} // namespace ops
