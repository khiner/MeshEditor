#pragma once

#include "animation/Fields.h"
#include "mesh/PrimitiveType.h"

namespace usd {
// Keep silhouette error below a pixel for shapes filling the viewport.
inline constexpr uint32_t ShapeSegments{96};

// Generator axes are local. Plane and box fields store half extents.
void ShapeFields(std::string_view type, auto field) {
    using namespace primitive;
    if (type == "Cube") field("size", ChannelTarget{state::Key<Cube>(), 0, 1}, .5);
    else if (type == "Plane") {
        field("width", ChannelTarget{state::Key<Plane>(), 0, 1}, .5);
        field("length", ChannelTarget{state::Key<Plane>(), sizeof(float), 1}, .5);
    } else if (type == "Sphere") field("radius", animation::Target<&UVSphere::Radius>(), 1.);
    else {
        const auto round = [&]<class T>() {
            field("height", animation::Target<&T::Height>(), 1.);
            const bool ends = type.ends_with("_1");
            field(ends ? "radiusBottom" : "radius", animation::Target<&T::Radius>(), 1.);
            if (ends) field("radiusTop", ChannelTarget{state::Key<T>(), offsetof(T, TopRadius), 1}, 1.);
        };
        if (type.starts_with("Capsule")) round.template operator()<Capsule>();
        else round.template operator()<Cylinder>();
    }
}
} // namespace usd
