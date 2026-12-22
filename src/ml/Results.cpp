#include "ml/Geometry.h"
#include "ml/Models.h"

// Also built without the models, for results stored in a document
namespace ml {
std::vector<uint32_t> PartLabels(std::span<const uint32_t> joins, uint32_t count) {
    const size_t faces = joins.size() / 2u + 1u;
    std::vector<uint32_t> part_of(2u * faces - 1u), number(part_of.size(), ~0u), labels(faces);
    std::ranges::iota(part_of, 0u);
    // Applying all but the last count - 1 joins leaves count parts.
    for (size_t join = faces - std::clamp<size_t>(count, 1u, faces); join-- > 0u;) part_of[joins[2u * join]] = part_of[joins[2u * join + 1u]] = part_of[faces + join];
    uint32_t next = 0u;
    for (uint32_t face = 0u; face < faces; ++face) {
        auto &part = number[part_of[face]];
        if (part == ~0u) part = next++;
        labels[face] = part;
    }
    return labels;
}
} // namespace ml
