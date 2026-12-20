#pragma once

#include "Range.h"
#include "gpu/NamedAttributeRef.h"
#include "mesh/GeometrySelection.h"

#include <algorithm>

// A name fits Blender's 64-byte attribute name with its terminator.
using AttributeName = std::array<char, 64>;
inline AttributeName AttributeNameOf(std::string_view name) {
    AttributeName n{};
    std::ranges::copy(name, n.begin());
    return n;
}
// Zero unused component words.
using AttributeValue = std::array<uint32_t, 4>;
AttributeValue Words(auto value) {
    AttributeValue words{};
    std::memcpy(words.data(), &value, sizeof(value));
    return words;
}

template<typename T>
concept AttributeScalar = std::same_as<T, float> || std::same_as<T, vec2> || std::same_as<T, vec3> || std::same_as<T, vec4> || std::same_as<T, int32_t> || std::same_as<T, bool>;
template<AttributeScalar T>
constexpr AttributeType AttributeTypeOf = std::same_as<T, float> ? AttributeType::Float :
    std::same_as<T, vec2>                                        ? AttributeType::Vec2 :
    std::same_as<T, vec3>                                        ? AttributeType::Vec3 :
    std::same_as<T, vec4>                                        ? AttributeType::Vec4 :
    std::same_as<T, int32_t>                                     ? AttributeType::Int :
                                                                   AttributeType::Bool;
constexpr std::array AttributeTypes{AttributeType::Float, AttributeType::Vec2, AttributeType::Vec3, AttributeType::Vec4, AttributeType::Int, AttributeType::Bool};
decltype(auto) WithAttributeScalar(AttributeType type, auto &&fn) {
    switch (type) {
        case AttributeType::Float: return fn.template operator()<float>();
        case AttributeType::Vec2: return fn.template operator()<vec2>();
        case AttributeType::Vec3: return fn.template operator()<vec3>();
        case AttributeType::Vec4: return fn.template operator()<vec4>();
        case AttributeType::Int: return fn.template operator()<int32_t>();
        case AttributeType::Bool: return fn.template operator()<bool>();
    }
    std::unreachable();
}
template<AttributeScalar T> using AttributeBlock = std::conditional_t<std::same_as<T, bool>, SelectionBlock, std::array<T, MeshElementBlockSize>>;

// Use the store attribute table slot as the attribute ID.
struct NamedAttribute {
    uint32_t Record{InvalidOffset};
    AttributeDomain Domain{};
    AttributeType Type{};
    AttributeName Name{};
    Range Values{}; // Value blocks in local domain block order
    AttributeValue Default{};
    SurfaceInterpolation Interpolation{};
    NamedAttribute WithStorage(uint32_t record = InvalidOffset, Range values = {}) const {
        auto out = *this;
        out.Record = record;
        out.Values = values;
        return out;
    }
    bool PublicVertex() const { return Domain == AttributeDomain::Vertex && Name[0] != '.'; }
    std::string_view NameView() const { return {Name.data(), strnlen(Name.data(), Name.size())}; }
};

template<AttributeScalar T>
struct NamedAttributeView {
    std::span<const AttributeBlock<T>> Values;
    T operator[](uint32_t handle) const {
        const auto &block = Values[handle / MeshElementBlockSize];
        const auto slot = handle % MeshElementBlockSize;
        if constexpr (std::same_as<T, bool>) return (block[slot / 32u] >> (slot % 32u)) & 1u;
        else return block[slot];
    }
};
