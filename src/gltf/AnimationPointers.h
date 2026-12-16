#pragma once

#include "animation/AnimationData.h"
#include "gpu/Transform.h"

#include <fastgltf/types.hpp>

namespace gltf {
// Select the array indexed by an animation pointer.
enum class PointerSpace : uint8_t {
    Node,
    Material,
    Camera,
    Light,
    ImageLight,
};

struct PointerRow {
    std::string Template; // The pointer with "{}" in place of the index.
    PointerSpace Space;
    ChannelTarget Target; // Count is zero before mesh binding and one for a single weight.
};
const std::vector<PointerRow> &PointerRows();

const PointerRow &NodePathRow(fastgltf::AnimationPath);
fastgltf::AnimationPath NodePath(const PointerRow &);

struct ParsedPointer {
    const PointerRow *Row;
    uint32_t Index;
    std::optional<uint32_t> Element; // Second index for rows with two indices.
};
std::optional<ParsedPointer> ParsePointer(std::string_view pointer);

// Match bone pose deltas as node poses.
const PointerRow *RowOf(const ChannelTarget &, bool parallel = false);
} // namespace gltf
