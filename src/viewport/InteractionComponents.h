#pragma once

#include "gpu/Element.h"
#include "gpu/InteractionMode.h"
#include "state/Entity.h"

struct ShapeTarget {
    state::Entity Mesh{state::Null};
    uint32_t Id{};
    bool operator==(const ShapeTarget &) const = default;
};

struct Interaction {
    InteractionMode Mode{InteractionMode::Object};
};

struct EditMode {
    Element Value{Element::Vertex};
};

struct OrbitToActive {
    bool Value{false};
    bool operator==(const OrbitToActive &) const = default;
};
