#pragma once

#include "gpu/Transform.h"

namespace graph {
struct PlacementEdit {
    enum class Visibility : uint8_t { Original,
                                      Hidden,
                                      Shown,
                                      Deleted };
    int64_t Id{};
    Transform Delta{};
    int32_t Prototype{-1};
    Visibility Visible{};
    bool operator==(const PlacementEdit &) const = default;
};
} // namespace graph
