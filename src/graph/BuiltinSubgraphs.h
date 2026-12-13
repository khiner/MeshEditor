#pragma once

#include "state/Entity.h"

#include <array>
#include <variant>

namespace state {
struct Registry;
}

namespace graph {
enum class KindGroup : uint8_t;
// Define receives an empty subgraph in the built-in registry.
struct BuiltinSubgraphSpec {
    const char *Name;
    KindGroup Group;
    const char *Help;
    void (*Define)(state::Registry &, state::Entity subgraph);
};
enum class BuiltinSubgraphId : uint16_t { SplitBySolid,
                                          HullOfObjects,
                                          LoopCut,
                                          LoopCutAndSlide,
                                          FillHoles,
                                          BisectFill,
                                          CrossSection,
                                          Symmetrize };
inline constexpr size_t BuiltinSubgraphCount = size_t(BuiltinSubgraphId::Symmetrize) + 1u;
extern const std::array<BuiltinSubgraphSpec, BuiltinSubgraphCount> BuiltinSubgraphs;
// Use a document entity for user subgraphs and a built-in index otherwise.
using SubgraphId = std::variant<state::Entity, BuiltinSubgraphId>;
} // namespace graph
