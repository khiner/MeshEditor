#pragma once

// The C interface of Stage.swift.
// Prims, attributes and relationships are indices into tables their stage owns.

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Storage types of USD values.
// A token list is the token vector of list metadata such as `primOrder`, read and written as an array of tokens.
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

// The element size in bytes of a storage type, or zero for a type sent one element at a time.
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
    // The `:` separated key path of the dictionary entry whose value follows.
    UsdValueEventKey,
    // `count` elements of a flat storage type, or one time code, at `data`.
    UsdValueEventElements,
    // One UTF-8 string element of `count` bytes at `data`.
    UsdValueEventString,
    // The resolved path of the asset element before it, empty when unresolved.
    UsdValueEventResolved,
} UsdValueEvent;

// Receives one UTF-8 string of `count` bytes.
typedef void (*UsdStringSink)(void *context, const char *data, int64_t count);
// Receives `count` doubles.
typedef void (*UsdDoublesSink)(void *context, const double *data, int64_t count);
// Receives a value as a stream of events, each with the value's storage type and whether it is an array.
// An array value of a flat type is one Elements event, an empty array of any type is one Elements event with a count of zero, and other arrays send one event per element.
typedef void (*UsdValueSink)(void *context, UsdValueEvent event, UsdStorage storage, bool is_array, const void *data, int64_t count);

// An array value held until `usd_array_release`, with `Count` elements at `Data`.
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

// A stage is an opaque pointer that owns tables of prims, attributes and relationships.
// Handles are indices into those tables, a negative handle marks absence, and the first prim is the pseudo-root.
// Every function runs on the thread that holds the stage, except `usd_array_release`.

// Opens a stage, or returns null.
// Each selection is three texts, a prim path, a variant set and a variant, which a session layer authors before the stage composes, with an empty variant selecting none.
void *usd_open(UsdText path, bool load_payloads, const UsdText *selections, int32_t selection_count);
// Opens a stage whose root layer is a new in-memory layer with the stage's root layer as its one sublayer, or returns null.
// The root layer holds an over at each of the stage's prims given, authored before the stage composes.
void *usd_open_over(void *stage, const int32_t *prims, int32_t count);
void usd_release(void *stage);

void usd_up_axis(void *stage, void *context, UsdStringSink sink);
double usd_meters_per_unit(void *stage);
double usd_time_codes_per_second(void *stage);
// Writes the start and end time codes.
void usd_time_code_range(void *stage, double *range);
int32_t usd_default_prim(void *stage);

int32_t usd_prim_at(void *stage, UsdText path);
// Appends the prims to the prim table and returns their count after their first index.
int32_t usd_children(void *stage, int32_t prim, int32_t *first);
// Appends every prim below `prim` in depth-first order.
int32_t usd_descendants(void *stage, int32_t prim, int32_t *first);
void usd_prim_path(void *stage, int32_t prim, void *context, UsdStringSink sink);
void usd_prim_type(void *stage, int32_t prim, void *context, UsdStringSink sink);
UsdSpecifier usd_prim_specifier(void *stage, int32_t prim);
bool usd_prim_active(void *stage, int32_t prim);
// Returns the prototype of an instance.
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

// Sends the authored metadata keys in order.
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
// Releases a held array on any thread.
void usd_array_release(void *holder);
// Sends a value of a text type or a time code.
bool usd_get_text(void *stage, int32_t attribute, UsdStorage storage, bool is_array, double time, bool at_default, void *context, UsdValueSink sink);
// Sends an attribute's default asset path anchored to the layer that authors it, or returns false when it has none.
bool usd_anchored_asset(void *stage, int32_t attribute, void *context, UsdStringSink sink);

// Replaces the variant selections a stage from `usd_open_over` authors at the prim with the one given, or with none for an empty set, in one change.
bool usd_set_variant_selection(void *stage, int32_t prim, UsdText set, UsdText variant, const UsdText *blocked, int32_t blocked_count);
bool usd_authored_variant_target(void *stage, UsdText owner, UsdText set, UsdText variant, UsdText target, UsdText relationship, void *context, UsdStringSink sink);

#ifdef __cplusplus
}
#endif
