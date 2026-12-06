#pragma once

#include "usd/Stage.h"
#include "usd/UsdSchema.h"

#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

// What a USD load does not map into MeshEditor's components, kept as the stage composes it so that an export writes it back.
namespace usd {
// An attribute or relationship of a prim.
struct KeptProperty {
    std::string TypeName; // The attribute's value type name such as `point3f[]`, empty for a relationship
    bool Custom{false}, Uniform{false};
    std::optional<Value> Default{};
    std::map<double, Value> Samples{};
    std::vector<std::string> Targets{}; // An attribute's connections or a relationship's targets
    std::map<std::string, Value> Metadata{}; // Authored metadata other than the fields above
    bool operator==(const KeptProperty &) const = default;
};
// A variant set the load selects one variant of, holding no variant's contents.
struct KeptVariantSet {
    std::string Selection;
    std::vector<std::string> Variants;
    bool operator==(const KeptVariantSet &) const = default;
};
// A prim's type with what its load keeps: the API schemas it does not interpret, its authored metadata other than composition and the fields it maps, the properties it does not map, and the variant sets it keeps.
struct KeptPrim {
    std::string Type; // Empty for a prim of no type
    std::vector<std::string> ApiSchemas{};
    std::map<std::string, Value> Metadata{};
    std::map<std::string, KeptProperty> Properties{};
    std::map<std::string, KeptVariantSet> VariantSets{};
    bool operator==(const KeptPrim &) const = default;
};
// The USD prims an entity was loaded from, by path, with what the load keeps of each.
// A native prototype's object holds the paths below the prototype, and targets in it, without a leading slash.
struct KeptPrims {
    std::map<std::string, KeptPrim> Prims;
    bool operator==(const KeptPrims &) const = default;
};

// The path of the prim an object loaded from, on an object whose parent's path and name give another.
// A native prototype's object holds its path below the prototype, without a leading slash.
struct PrimPath {
    std::string Value;
    bool operator==(const PrimPath &) const = default;
};
// The name as a prim name, with each character a prim name does not take replaced by an underscore.
std::string PrimName(std::string_view);

// The namespace of MeshEditor's own properties, all of which the load maps.
inline constexpr std::string_view MeshEditorNamespace{"mesheditor:"};
// MeshEditor's attribute marking a prim without a transform of its own as part of its parent prim's object: a gprim as its geometry, or a guide gprim as its collider.
inline constexpr std::string_view PartOfParentName{"mesheditor:partOfParent"};
// Relative keys for a material's surface shader and node graph in KeptPrims.
inline constexpr std::string_view SurfaceShaderKey{"Surface"};
inline constexpr std::string_view MaterialNodeGraphKey{"NodeGraph"};
// Whether the load maps the prim's property into MeshEditor's components, which leaves each other authored property to its kept data.
bool Mapped(Prim, std::string_view property);
// What the load keeps of the prim: its type, the API schemas and metadata it does not interpret, and each authored property `Mapped` leaves.
// The property names are the prim's.
// An unread prim, whose type's content the load leaves out, keeps the properties of that content too.
KeptPrim Keep(Prim, std::span<const std::string> property_names, bool unread = false);
// Whether a kept prim holds anything beyond its type.
bool HoldsData(const KeptPrim &);
} // namespace usd
