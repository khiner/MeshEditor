#pragma once

#include "state/Entity.h"

struct ImageRead {
    state::Entity ImageEntity{state::Null};
    bool Srgb{}, Auto{};
    bool operator==(const ImageRead &) const = default;
};

// A single occurrence may override the frame offset of a shared reader.
struct ImageInput {
    state::Entity Owner{state::Null};
    uint16_t Socket{};
    state::Entity Offset{state::Null};
    uint16_t OffsetSocket{};
    auto operator<=>(const ImageInput &) const = default;
};
