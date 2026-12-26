#pragma once

#include "mesh/NamedAttribute.h"

namespace graph {
// Colors have three or four floats and matrices have no attribute storage.
enum class DataType : uint8_t { Float,
                                Vec2,
                                Vec3,
                                Vec4,
                                Color3,
                                Color4,
                                Matrix33,
                                Matrix44,
                                Int,
                                Bool,
                                Geometry,
                                Instances,
                                Image,
                                Reference,
                                Bsdf,
                                Edf,
                                Vdf,
                                VolumeShader,
                                String,
                                Audio,
                                Clip };
struct NumericValue {
    AttributeValue Words{};
    DataType Type{DataType::Float};
    bool operator==(const NumericValue &) const = default;
};
struct PortValue {
    uint16_t PortId{};
    NumericValue Value{};
    bool operator==(const PortValue &) const = default;
};
} // namespace graph
