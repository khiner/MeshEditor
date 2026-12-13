#pragma once

// C interface to Stage.swift

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Treat token-list metadata such as primOrder as token arrays.
typedef enum __attribute__((enum_extensibility(closed))) UsdStorage : int32_t {
    UsdStorageBool,
    UsdStorageUChar,
    UsdStorageInt,
    UsdStorageUInt,
    UsdStorageInt64,
    UsdStorageUInt64,
    UsdStorageHalf,
    UsdStorageFloat,
    UsdStorageDouble,
    UsdStorageTimeCode,
    UsdStorageInt2,
    UsdStorageInt3,
    UsdStorageInt4,
    UsdStorageHalf2,
    UsdStorageHalf3,
    UsdStorageHalf4,
    UsdStorageFloat2,
    UsdStorageFloat3,
    UsdStorageFloat4,
    UsdStorageDouble2,
    UsdStorageDouble3,
    UsdStorageDouble4,
    UsdStorageQuath,
    UsdStorageQuatf,
    UsdStorageQuatd,
    UsdStorageMatrix2d,
    UsdStorageMatrix3d,
    UsdStorageMatrix4d,
    UsdStorageString,
    UsdStorageToken,
    UsdStorageTokenList,
    UsdStorageAsset,
    UsdStoragePathExpression,
    UsdStorageDictionary,
    UsdStorageUnsupported,
} UsdStorage;

#ifdef __cplusplus
#define USD_CONSTEXPR constexpr
#else
#define USD_CONSTEXPR
#endif

// Return zero bytes for types sent one element at a time.
static inline USD_CONSTEXPR int32_t UsdStorageSize(UsdStorage storage) {
    switch (storage) {
        case UsdStorageBool: return 1;
        case UsdStorageUChar: return 1;
        case UsdStorageInt: return 4;
        case UsdStorageUInt: return 4;
        case UsdStorageInt64: return 8;
        case UsdStorageUInt64: return 8;
        case UsdStorageHalf: return 2;
        case UsdStorageFloat: return 4;
        case UsdStorageDouble: return 8;
        case UsdStorageInt2: return 8;
        case UsdStorageInt3: return 12;
        case UsdStorageInt4: return 16;
        case UsdStorageHalf2: return 4;
        case UsdStorageHalf3: return 6;
        case UsdStorageHalf4: return 8;
        case UsdStorageFloat2: return 8;
        case UsdStorageFloat3: return 12;
        case UsdStorageFloat4: return 16;
        case UsdStorageDouble2: return 16;
        case UsdStorageDouble3: return 24;
        case UsdStorageDouble4: return 32;
        case UsdStorageQuath: return 8;
        case UsdStorageQuatf: return 16;
        case UsdStorageQuatd: return 32;
        case UsdStorageMatrix2d: return 32;
        case UsdStorageMatrix3d: return 72;
        case UsdStorageMatrix4d: return 128;
        default: return 0;
    }
}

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
