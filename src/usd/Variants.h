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

// A prim with variant sets and its scene node.
struct VariantPrim {
    Prim P;
    uint32_t Node;
    std::string ReadPath;
};
// Reads the sets MeshEditor's attribute lists as material variant sets into the scene's variants, by selecting each variant on a stage over the stage's layers.
// Every other variant set keeps its selection and the names of its variants on its node.
void ReadVariants(const Stage &, std::span<const VariantPrim>, Scene &);
// Reads the set of the prim at the path, whose node is the scene's node given, as a material variant set when its variants differ only in material bindings.
// The stage composes the set with `selected`, and `open` gives a stage composing it with another variant, or with none for an empty variant.
// The check reads each other variant in turn and stops at the first whose contents differ beyond bindings.
std::optional<SceneVariantSet> ReadMaterialVariantSet(const Scene &, uint32_t node, const std::string &path, uint32_t order, const std::string &set, std::span<const std::string> variants, const std::string &selected, const Stage &, const std::function<std::optional<Stage>(const std::string &variant)> &open);
} // namespace usd
