#pragma once

#include <cstdint>

// Each row specifies the storage tag, USD type name and crate type code (AOUSD Core §16.3).
// Flat arrays also specify the C++ element, scalar component, component count and OpenUSD type.
// clang-format off
#define USD_STORAGE_TYPES(Flat, Other)                                 \
    Flat(Bool, "bool", 1, bool, bool, 1, bool)                         \
    Flat(UChar, "uchar", 2, uint8_t, uint8_t, 1, uint8_t)              \
    Flat(Int, "int", 3, int32_t, int32_t, 1, int32_t)                  \
    Flat(UInt, "uint", 4, uint32_t, uint32_t, 1, uint32_t)             \
    Flat(Int64, "int64", 5, int64_t, int64_t, 1, int64_t)              \
    Flat(UInt64, "uint64", 6, uint64_t, uint64_t, 1, uint64_t)         \
    Flat(Half, "half", 7, Half, _Float16, 1, GfHalf)                   \
    Flat(Float, "float", 8, float, float, 1, float)                    \
    Flat(Double, "double", 9, double, double, 1, double)               \
    Other(TimeCode, "timecode", 56)                                    \
    Flat(Int2, "int2", 22, Int2, int32_t, 2, GfVec2i)                  \
    Flat(Int3, "int3", 26, Int3, int32_t, 3, GfVec3i)                  \
    Flat(Int4, "int4", 30, Int4, int32_t, 4, GfVec4i)                  \
    Flat(Half2, "half2", 21, Half2, _Float16, 2, GfVec2h)              \
    Flat(Half3, "half3", 25, Half3, _Float16, 3, GfVec3h)              \
    Flat(Half4, "half4", 29, Half4, _Float16, 4, GfVec4h)              \
    Flat(Float2, "float2", 20, Float2, float, 2, GfVec2f)              \
    Flat(Float3, "float3", 24, Float3, float, 3, GfVec3f)              \
    Flat(Float4, "float4", 28, Float4, float, 4, GfVec4f)              \
    Flat(Double2, "double2", 19, Double2, double, 2, GfVec2d)          \
    Flat(Double3, "double3", 23, Double3, double, 3, GfVec3d)          \
    Flat(Double4, "double4", 27, Double4, double, 4, GfVec4d)          \
    Flat(Quath, "quath", 18, Quath, _Float16, 4, GfQuath)              \
    Flat(Quatf, "quatf", 17, Quatf, float, 4, GfQuatf)                 \
    Flat(Quatd, "quatd", 16, Quatd, double, 4, GfQuatd)                \
    Flat(Matrix2d, "matrix2d", 13, Matrix2d, double, 4, GfMatrix2d)    \
    Flat(Matrix3d, "matrix3d", 14, Matrix3d, double, 9, GfMatrix3d)    \
    Flat(Matrix4d, "matrix4d", 15, Matrix4d, double, 16, GfMatrix4d)   \
    Other(String, "string", 10)                                        \
    Other(Token, "token", 11)                                          \
    Other(TokenList, "token", 41)                                      \
    Other(Asset, "asset", 12)                                          \
    Other(PathExpression, "pathExpression", 57)                        \
    Other(Dictionary, "dictionary", 31)                                \
    Other(Unsupported, "", 51)
// clang-format on

enum UsdStorage : int32_t {
#define USD_TAG(tag, ...) UsdStorage##tag,
    USD_STORAGE_TYPES(USD_TAG, USD_TAG)
#undef USD_TAG
};

#define USD_SKIP_STORAGE(...)
constexpr int32_t UsdStorageSize(UsdStorage storage) {
    switch (storage) {
#define USD_SIZE(tag, name, crate, type, scalar, count, ...) \
    case UsdStorage##tag: return sizeof(scalar) * count;
        USD_STORAGE_TYPES(USD_SIZE, USD_SKIP_STORAGE)
#undef USD_SIZE
        default: return 0;
    }
}

enum UsdObjectKind : int32_t {
    UsdObjectKindPrim,
    UsdObjectKindAttribute,
    UsdObjectKindRelationship,
};

enum UsdSpecifier : int32_t {
    UsdSpecifierDef,
    UsdSpecifierOver,
    UsdSpecifierClass,
};
