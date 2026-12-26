#pragma once
#include "gpu/Types.h"

// Store each attribute type in a separate arena.
enum class AttributeType : uint32_t {
    Float,
    Vec2,
    Vec3,
    Vec4,
    Int,
    Bool,
};
GPU_CONSTANT uint32_t AttributeTypeCount = 6u;
inline uint32_t AttributeComponents(AttributeType type) {
    switch (type) {
        case AttributeType::Vec2: return 2u;
        case AttributeType::Vec3: return 3u;
        case AttributeType::Vec4: return 4u;
        case AttributeType::Float:
        case AttributeType::Int:
        case AttributeType::Bool: return 1u;
    }
    return 1u;
}

// Corner buffers can represent channels authored on coarser domains.
enum class SurfaceInterpolation : uint32_t { Automatic,
                                             Constant,
                                             Uniform,
                                             Vertex,
                                             Varying,
                                             FaceVarying };

enum class AttributeDomain : uint32_t {
    Vertex,
    Edge,
    Face,
    Corner,
    Voxel, // Of a volume, whose attributes are its grids
};

// Index values from handle zero in words for numeric attributes and bits for booleans.
struct NamedAttributeRef {
    uint32_t ValuesSlot DEFAULT(InvalidSlot);
    uint32_t Offset DEFAULT();
};

// One corner attribute whose values must agree for corners to merge.
struct CornerValuesRef {
    NamedAttributeRef Values DEFAULT();
    AttributeType Type DEFAULT();
};

// Use an absent slot for missing attributes and Default bits for output elements without a source value.
struct TopologyAttribute {
    AttributeType Type DEFAULT();
    NamedAttributeRef Source DEFAULT(), Destination DEFAULT();
    NamedAttributeRef Indices DEFAULT();
    uint32_t IsIndex DEFAULT();
    SurfaceInterpolation Interpolation DEFAULT();
    GpuArray<uint32_t, 4> Default DEFAULT();
};
