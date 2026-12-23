#pragma once

#include "gpu/TextureInfo.h"
#include "ops/Compile.h"

#include <numbers>

namespace ops {
inline constexpr float DegreesPerRadian = 180.f / std::numbers::pi_v<float>;
struct UvTransform {
    vec2 Offset, Scale;
    float Rotation;
    bool operator==(const UvTransform &) const = default;
};
// Decode rows (c sx, -s sy, s sy + ox, s sx, c sy, 1 - c sy - oy) with rotation cosine c and sine s.
// Return none for shear or zero scale.
std::optional<UvTransform> UvTransformOf(const std::array<float, 6> &rows);

inline constexpr std::array<std::string_view, 4> AddressModes{"clamp", "constant", "mirror", "periodic"};
constexpr std::string_view AddressMode(TextureWrap wrap) { return AddressModes[uint8_t(wrap)]; }
constexpr std::string_view AddressMode(std::string_view wrap) {
    if (wrap == "repeat") return "periodic";
    if (wrap == "black" || wrap == "useMetadata") return "constant";
    return wrap;
}
TextureSampling ImageSampling(std::string_view u, std::string_view v, std::string_view filter, bool srgb = false);
// Use nearest sampling within and across mip levels for closest and linear sampling otherwise.
std::tuple<TextureFilter, TextureFilter, MipFilter> FiltertypeFilters(std::string_view filtertype);
inline constexpr std::array<std::string_view, 2> TextureFilterNames{"nearest", "linear"};
inline constexpr std::array<std::string_view, 3> MipFilterNames{"none", "nearest", "linear"};
// Sample slot zero at the coordinates named `uv` with the material texture's transform and wrapping, returning `type` or `channel` as a float.
// Return offset, scale and rotation literal nodes in transform_nodes and retain identity transforms only when `keyed`.
Graph TextureGraph(const mx::Library &, const TextureInfo &, std::string_view uv, mx::Type type, std::optional<uint32_t> channel, bool keyed, std::array<uint32_t, 3> *transform_nodes = nullptr);
} // namespace ops
