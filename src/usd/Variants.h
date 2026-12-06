#pragma once

#include "usd/Geom.h"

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

// A prim with variant sets and its scene node.
struct VariantPrim {
    Prim P;
    uint32_t Node;
    std::string ReadPath;
};
// Reads which variant sets of the prims differ only in material bindings into the scene's variants, by selecting each variant on a stage over the stage's layers.
// Every other variant set keeps its selection and the names of its variants on its node, with a problem naming it.
void ReadVariants(const Stage &, std::span<const VariantPrim>, Scene &);
} // namespace usd
