#pragma once

#include "usd/Geom.h"

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace usd {
struct Scene;

struct SceneBinding {
    uint32_t Node, Slot;
    MaterialPurpose Purpose;
    std::optional<std::string> Material;
};
struct SceneVariantSet {
    uint32_t Owner, Order;
    std::string Name, Selection;
    std::vector<SceneBinding> Base;
    std::map<std::string, std::vector<SceneBinding>> Variants;
};
using SceneVariants = std::vector<SceneVariantSet>;

struct VariantPrim {
    Prim P;
    uint32_t Node;
    std::string ReadPath;
};
// Read listed material sets into scene variants and keep other variant names and selections on the node.
void ReadVariants(const Stage &, std::span<const VariantPrim>, Scene &);
// Import a material set only if variants differ exclusively in bindings.
// Supply a stage with selected active and an open callback for alternate selections, including an empty variant for none.
std::optional<SceneVariantSet> ReadMaterialVariantSet(const Scene &, uint32_t node, const std::string &path, uint32_t order, const std::string &set, std::span<const std::string> variants, const std::string &selected, const Stage &, const std::function<std::optional<Stage>(const std::string &variant)> &open);
} // namespace usd
