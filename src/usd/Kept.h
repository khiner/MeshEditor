#pragma once

#include "usd/Stage.h"
#include "usd/UsdSchema.h"

#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

// Preserve composed data outside MeshEditor's component model for export.
namespace usd {
struct KeptProperty {
    std::string TypeName; // USD value type such as point3f[] or empty for relationships.
    bool Custom{false}, Uniform{false};
    std::optional<Value> Default{};
    std::map<double, Value> Samples{};
    std::vector<std::string> Targets{}; // An attribute's connections or a relationship's targets
    std::map<std::string, Value> Metadata{};
    bool operator==(const KeptProperty &) const = default;
};
// Preserve variant names and selection only.
struct KeptVariantSet {
    std::string Selection;
    std::vector<std::string> Variants;
    bool operator==(const KeptVariantSet &) const = default;
};
// Preserve type, unmapped schemas, metadata, properties and retained variant sets outside composition.
struct KeptPrim {
    std::string Type;
    std::vector<std::string> ApiSchemas{};
    std::map<std::string, Value> Metadata{};
    std::map<std::string, KeptProperty> Properties{};
    std::map<std::string, KeptVariantSet> VariantSets{};
    bool operator==(const KeptPrim &) const = default;
};
// Key by source path and use relative paths for prims and targets inside native prototypes.
struct KeptPrims {
    std::map<std::string, KeptPrim> Prims;
    bool operator==(const KeptPrims &) const = default;
};

// Store source paths only when parent path and name imply a different path.
// Use relative paths inside native prototypes.
struct PrimPath {
    std::string Value;
    bool operator==(const PrimPath &) const = default;
};
// Substitute underscores for invalid prim-name characters.
std::string PrimName(std::string_view);

inline constexpr std::string_view MeshEditorNamespace{"mesheditor:"};
// Mark a transform-free child gprim as parent geometry or, for guides, a parent collider.
inline constexpr std::string_view PartOfParentName{"mesheditor:partOfParent"};
// Relative keys for a material's surface shader and node graph in KeptPrims.
inline constexpr std::string_view SurfaceShaderKey{"Surface"};
inline constexpr std::string_view MaterialNodeGraphKey{"NodeGraph"};
bool Mapped(Prim, std::string_view property);
// Preserve unmapped data and include all content properties for unread prims.
// Pass property names from this prim.
KeptPrim Keep(Prim, std::span<const std::string> property_names, bool unread = false);
bool HoldsData(const KeptPrim &);
} // namespace usd
