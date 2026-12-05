#pragma once

#include "usd/Stage.h"

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace usd {
struct Scene;

// The variants of the variant sets whose variants differ only in material bindings, named `set/variant`, as material variants of the scene's gprims.
struct SceneVariants {
    std::vector<std::string> Names{};
    // By gprim node, the Material prim path each material slot binds with each variant of its prim's sets, empty for none.
    std::map<uint32_t, std::vector<std::vector<std::optional<std::string>>>> Slots{};
};

// A prim with variant sets and its scene node.
struct VariantPrim {
    Prim P;
    uint32_t Node;
};
// Reads which variant sets of the prims differ only in material bindings into the scene's variants, by selecting each variant on a stage over the stage's layers.
// Every other variant set keeps its selection and the names of its variants on its node, with a problem naming it.
void ReadVariants(const Stage &, std::span<const VariantPrim>, Scene &);
} // namespace usd
