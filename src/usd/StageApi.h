#pragma once

// C interface to Stage.swift

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Each row specifies the storage tag, USD type name and crate type code (AOUSD Core §16.3).
// Flat arrays also specify the C++ element, scalar component and component count.
// Time codes and text cross the Swift interface as individual values.
// clang-format off
#define USD_STORAGE_TYPES(Flat, Other)                   \
    Flat(Bool, "bool", 1, bool, bool, 1)                 \
    Flat(UChar, "uchar", 2, uint8_t, uint8_t, 1)         \
    Flat(Int, "int", 3, int32_t, int32_t, 1)             \
    Flat(UInt, "uint", 4, uint32_t, uint32_t, 1)         \
    Flat(Int64, "int64", 5, int64_t, int64_t, 1)         \
    Flat(UInt64, "uint64", 6, uint64_t, uint64_t, 1)     \
    Flat(Half, "half", 7, Half, _Float16, 1)             \
    Flat(Float, "float", 8, float, float, 1)             \
    Flat(Double, "double", 9, double, double, 1)         \
    Other(TimeCode, "timecode", 56)                      \
    Flat(Int2, "int2", 22, Int2, int32_t, 2)             \
    Flat(Int3, "int3", 26, Int3, int32_t, 3)             \
    Flat(Int4, "int4", 30, Int4, int32_t, 4)             \
    Flat(Half2, "half2", 21, Half2, _Float16, 2)         \
    Flat(Half3, "half3", 25, Half3, _Float16, 3)         \
    Flat(Half4, "half4", 29, Half4, _Float16, 4)         \
    Flat(Float2, "float2", 20, Float2, float, 2)         \
    Flat(Float3, "float3", 24, Float3, float, 3)         \
    Flat(Float4, "float4", 28, Float4, float, 4)         \
    Flat(Double2, "double2", 19, Double2, double, 2)     \
    Flat(Double3, "double3", 23, Double3, double, 3)     \
    Flat(Double4, "double4", 27, Double4, double, 4)     \
    Flat(Quath, "quath", 18, Quath, _Float16, 4)         \
    Flat(Quatf, "quatf", 17, Quatf, float, 4)            \
    Flat(Quatd, "quatd", 16, Quatd, double, 4)           \
    Flat(Matrix2d, "matrix2d", 13, Matrix2d, double, 4)  \
    Flat(Matrix3d, "matrix3d", 14, Matrix3d, double, 9)  \
    Flat(Matrix4d, "matrix4d", 15, Matrix4d, double, 16) \
    Other(String, "string", 10)                          \
    Other(Token, "token", 11)                            \
    Other(TokenList, "token", 41)                        \
    Other(Asset, "asset", 12)                            \
    Other(PathExpression, "pathExpression", 57)          \
    Other(Dictionary, "dictionary", 31)                  \
    Other(Unsupported, "", 51)
// clang-format on

typedef enum __attribute__((enum_extensibility(closed))) UsdStorage : int32_t {
#define USD_TAG(tag, ...) UsdStorage##tag,
    USD_STORAGE_TYPES(USD_TAG, USD_TAG)
#undef USD_TAG
} UsdStorage;

#define USD_SKIP_STORAGE(...)
// Types passed one element at a time have no flat storage size.
#ifdef __cplusplus
#define USD_CONSTEXPR constexpr
#else
#define USD_CONSTEXPR
#endif
static inline USD_CONSTEXPR int32_t UsdStorageSize(UsdStorage storage) {
    switch (storage) {
#define USD_SIZE(tag, name, crate, type, scalar, count) \
    case UsdStorage##tag: return sizeof(scalar) * count;
        USD_STORAGE_TYPES(USD_SIZE, USD_SKIP_STORAGE)
#undef USD_SIZE
        default: return 0;
    }
}
#undef USD_CONSTEXPR

typedef enum __attribute__((enum_extensibility(closed))) UsdObjectKind : int32_t {
    UsdObjectKindPrim,
    UsdObjectKindAttribute,
    UsdObjectKindRelationship,
} UsdObjectKind;

typedef enum __attribute__((enum_extensibility(closed))) UsdSpecifier : int32_t {
    UsdSpecifierDef,
    UsdSpecifierOver,
    UsdSpecifierClass,
} UsdSpecifier;

typedef enum __attribute__((enum_extensibility(closed))) UsdValueEvent : int32_t {
    // Colon-separated key path for the next dictionary value.
    UsdValueEventKey,
    // `count` elements of a flat storage type, or one time code, at `data`.
    UsdValueEventElements,
    // One UTF-8 string element of `count` bytes at `data`.
    UsdValueEventString,
    // The resolved path of the asset element before it, empty when unresolved.
    UsdValueEventResolved,
} UsdValueEvent;

typedef void (*UsdStringSink)(void *context, const char *data, int64_t count);
typedef void (*UsdDoublesSink)(void *context, const double *data, int64_t count);
// Each event includes the storage type and array flag.
// Send flat arrays and empty arrays as one Elements event with the count, otherwise one event per element.
typedef void (*UsdValueSink)(void *context, UsdValueEvent event, UsdStorage storage, bool is_array, const void *data, int64_t count);

// Data remains valid until usd_array_release.
typedef struct UsdArrayView {
    void *Holder;
    const void *Data;
    int64_t Count;
} UsdArrayView;

// A UTF-8 string of `Count` bytes.
typedef struct UsdText {
    const char *Data;
    int64_t Count;
} UsdText;

// Use the stage thread for all calls except usd_array_release.
// Handles index stage-owned tables with negative indices for absence and the pseudo-root as the first prim.

// Return null on failure and apply session selections before composition as (prim path, set, variant, enclosing instance) records.
// An empty variant clears the selection.
void *usd_open(UsdText path, bool load_payloads, const UsdText *selections, int32_t selection_count);
// Open an in-memory root over the original root layer with overs at the specified prims before composition or return null.
void *usd_open_over(void *stage, const int32_t *prims, int32_t count);
void usd_release(void *stage);

void usd_up_axis(void *stage, void *context, UsdStringSink sink);
double usd_meters_per_unit(void *stage);
double usd_time_codes_per_second(void *stage);
bool usd_time_bounds(void *stage, double *range);
void usd_time_code_range(void *stage, double *range);
int32_t usd_default_prim(void *stage);

int32_t usd_prim_at(void *stage, UsdText path);
// Append table entries and return first index and count.
int32_t usd_children(void *stage, int32_t prim, int32_t *first);
// Appends every prim below `prim` in depth-first order.
int32_t usd_descendants(void *stage, int32_t prim, int32_t *first);
void usd_prim_path(void *stage, int32_t prim, void *context, UsdStringSink sink);
void usd_prim_type(void *stage, int32_t prim, void *context, UsdStringSink sink);
UsdSpecifier usd_prim_specifier(void *stage, int32_t prim);
bool usd_prim_active(void *stage, int32_t prim);
int32_t usd_prototype(void *stage, int32_t prim);
void usd_geometry_source(void *stage, UsdText path, void *context, UsdStringSink sink);
bool usd_is_schema(void *stage, int32_t prim, UsdText schema);
bool usd_has_api_schema(void *stage, int32_t prim, UsdText schema);
void usd_api_schemas(void *stage, int32_t prim, void *context, UsdStringSink sink);
void usd_property_names(void *stage, int32_t prim, void *context, UsdStringSink sink);
int32_t usd_attribute(void *stage, int32_t prim, UsdText name);
int32_t usd_relationship(void *stage, int32_t prim, UsdText name);
void usd_variant_sets(void *stage, int32_t prim, void *context, UsdStringSink sink);
void usd_variants(void *stage, int32_t prim, UsdText set, void *context, UsdStringSink sink);
bool usd_variant_selection(void *stage, int32_t prim, UsdText set, void *context, UsdStringSink sink);
// Writes the local transform as a row-major matrix of doubles.
bool usd_local_transform(void *stage, int32_t prim, double time, bool at_default, void *matrix);
bool usd_resets_transform_stack(void *stage, int32_t prim);

void usd_metadata_keys(void *stage, UsdObjectKind kind, int32_t object, void *context, UsdStringSink sink);
// Sends an authored metadata value, or returns false when it is absent or has no storage type.
bool usd_metadata(void *stage, UsdObjectKind kind, int32_t object, UsdText key, void *context, UsdValueSink sink);

void usd_attribute_type(void *stage, int32_t attribute, void *context, UsdStringSink sink);
bool usd_attribute_uniform(void *stage, int32_t attribute);
bool usd_property_custom(void *stage, UsdObjectKind kind, int32_t property);
bool usd_property_authored(void *stage, UsdObjectKind kind, int32_t property);
void usd_cache_layers(void *stage, void *context, UsdStringSink sink);
bool usd_reload(void *stage);
void usd_begin_sample(void *stage, bool held);
bool usd_brackets(void *stage, int32_t attribute, double time, double *lower, double *upper);
bool usd_has_default(void *stage, int32_t attribute);
bool usd_has_spline(void *stage, int32_t attribute);
void usd_time_samples(void *stage, int32_t attribute, void *context, UsdDoublesSink sink);
void usd_connections(void *stage, int32_t attribute, void *context, UsdStringSink sink);
void usd_targets(void *stage, int32_t relationship, void *context, UsdStringSink sink);

// Writes one element of a flat storage type, or returns false when the value is absent or of another type.
bool usd_get_scalar(void *stage, int32_t attribute, UsdStorage storage, double time, bool at_default, void *out);
bool usd_get_array(void *stage, int32_t attribute, UsdStorage storage, double time, bool at_default, UsdArrayView *out);
void usd_array_release(void *holder);
bool usd_get_text(void *stage, int32_t attribute, UsdStorage storage, bool is_array, double time, bool at_default, void *context, UsdValueSink sink);
// Resolve the default asset path against its authoring layer or return false when absent.
bool usd_anchored_asset(void *stage, int32_t attribute, void *context, UsdStringSink sink);

// Replace selections on an usd_open_over stage in one change or clear them with an empty set.
bool usd_set_variant_selection(void *stage, int32_t prim, UsdText set, UsdText variant, const UsdText *blocked, int32_t blocked_count);
bool usd_variant_reference(void *stage, UsdText owner, UsdText set, UsdText variant, void *context, UsdStringSink sink);
bool usd_authored_variant_target(void *stage, UsdText owner, UsdText set, UsdText variant, UsdText target, UsdText relationship, void *context, UsdStringSink sink);

#ifdef __cplusplus
}
#endif
