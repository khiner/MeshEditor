#pragma once

#include "Range.h"
#include "gpu/NamedAttributeRef.h"
#include "mesh/GeometrySelection.h"

#include <algorithm>
#include <charconv>
#include <format>

// A name fits Blender's 64-byte attribute name with its terminator.
using AttributeName = std::array<char, 64>;
inline AttributeName AttributeNameOf(std::string_view name) {
    AttributeName n{};
    std::ranges::copy(name, n.begin());
    return n;
}
inline std::string_view NameView(const AttributeName &name) { return {name.data(), strnlen(name.data(), name.size())}; }
// Texture coordinates are Vec2 corner attributes with V up.
// Generators and indexed texture coordinate sets use these names.
inline std::string UvSetName(uint32_t index) { return index == 0u ? "st" : std::format("st{}", index); }
inline std::optional<uint32_t> UvSetIndex(std::string_view name) {
    uint32_t index = 0;
    if (name.starts_with("st")) std::from_chars(name.data() + 2, name.data() + name.size(), index);
    return UvSetName(index) == name ? std::optional{index} : std::nullopt;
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
    std::string_view NameView() const { return ::NameView(Name); }
};
// A Vec3 of linear RGB, a Float and a Vec4 of a direction and its handedness.
// Shading multiplies color and opacity, which read one where a mesh has none. A zero tangent selects a derived frame.
inline constexpr std::string_view ColorName{"displayColor"}, OpacityName{"displayOpacity"}, TangentName{"tangents"};
// A Vec2 per corner of polar and azimuth angles from the derived normal in the corner's frame. A negative polar angle selects the derived normal.
inline constexpr std::string_view CustomNormalName{".custom_normal"};
inline constexpr vec2 DerivedNormalOffset{-1.f, 0.f};
// An Int per face, or per vertex for points and wires, that indexes the mesh's PrimitiveMaterials. Every element of a mesh without one reads zero.
inline constexpr std::string_view FacePrimitiveName{".face_primitive"}, VertexPrimitiveName{".vertex_primitive"};
// A Bool per face with flat shading and a Bool per edge that splits its faces' smooth normals. A mesh without one is smooth.
inline constexpr std::string_view SharpFaceName{".sharp_face"}, SharpEdgeName{".sharp_edge"};
// The rotation quaternion, with its real part last, and the scale of an instance or splat at each point.
inline constexpr std::string_view RotationName{".orientations"}, ScaleName{".scales"};
// A Vec3 per splat that weighs one spherical harmonic of its color.
inline std::string HarmonicName(uint32_t index) { return std::format(".sh{}", index); }
// Clusters hold copies of these attributes' values.
inline bool IsClusterName(std::string_view name) { return name == FacePrimitiveName || name == VertexPrimitiveName || name == SharpFaceName || name == SharpEdgeName || name == CustomNormalName; }
inline bool IsDisplayName(std::string_view name) { return name == ColorName || name == OpacityName; }
// The value of elements a source leaves without one.
inline AttributeValue MissingValue(std::string_view name) {
    constexpr auto One = std::bit_cast<uint32_t>(1.f);
    if (name == RotationName) return {0u, 0u, 0u, One};
    return IsDisplayName(name) || name == ScaleName ? AttributeValue{One, One, One, One} : AttributeValue{};
}
inline bool IsTexcoord(const NamedAttribute &a) { return a.Domain == AttributeDomain::Corner && a.Type == AttributeType::Vec2 && a.Name[0] != '.'; }

template<AttributeScalar T>
struct NamedAttributeView {
    std::span<const AttributeBlock<T>> Values;
    bool empty() const { return Values.empty(); }
    T operator[](uint32_t handle) const {
        const auto &block = Values[handle / MeshElementBlockSize];
        const auto slot = handle % MeshElementBlockSize;
        if constexpr (std::same_as<T, bool>) return (block[slot / 32u] >> (slot % 32u)) & 1u;
        else return block[slot];
    }
    T GetOr(uint32_t handle, T fallback = {}) const { return handle / MeshElementBlockSize < Values.size() ? (*this)[handle] : fallback; }
};
