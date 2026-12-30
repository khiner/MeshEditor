#pragma once

#include "CameraTypes.h"
#include "scene/Collections.h"
#include "scene/TransformStack.h"
#include "usd/Stage.h"
#include "usd/UsdSchema.h"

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
// A newly read prim and a saved variant use the same editable local transform.
struct LocalTransformData {
    Transform Base;
    std::optional<TransformStack> Stack;
    bool Reset{};
    std::vector<AnimationClip> Clips;
    bool operator==(const LocalTransformData &) const = default;
};
struct ValueClips {
    std::string File, Prim;
    std::vector<VariantChoice> Choices;
    double Origin{1}, Rate{24};
    ClipSets Sets;
    uint32_t Animation{};
    struct Track {
        state::Entity Object;
        ChannelTarget Target;
        uint64_t Hash;
        bool operator==(const Track &) const = default;
    };
    struct Field {
        std::string Type;
        std::vector<Track> Tracks{}; // One attribute can drive several channels, e.g. the two camera clip distances.
        bool operator==(const Field &) const = default;
    };
    std::map<std::string, Field> Fields;
    bool Converted{};
    double Frame(double time, double fps) const { return 1 + (time - Origin) * fps / Rate; }
    double Time(double frame, double fps) const { return Origin + (frame - 1) * Rate / fps; }
    bool operator==(const ValueClips &) const = default;
};
ValueClips ReadClips(Prim, ClipSets, const StageTime &, bool converted);
// Dormant branches keep document objects out of the active scene. Common paths retain only varying fields.
struct VariantBranch {
    std::map<std::string, OutputDefinition> Outputs{};
    std::map<std::string, Collection> Collections{}; // Varying rules keyed by the original collection property path.
    std::map<std::string, LocalTransformData> Transforms{};
    std::map<std::string, bool> Visibility{};
    std::map<std::string, ValueClips> Clips{};
    std::map<std::string, state::Entity> Subgraphs{};
    state::Entity Prototype{state::Null};
    bool operator==(const VariantBranch &) const = default;
};
struct KeptVariantSet {
    std::string Selection;
    std::map<std::string, std::string, std::less<>> Variants; // Editable name to source name.
    std::map<std::string, VariantBranch> Inactive{}; // Key edits by source name so renaming only changes the label.
    std::vector<std::string> RemovedCollections{}; // Source definitions to omit on subsequent reads of this subtree.
    const std::string &Source(const std::string &choice) const {
        const auto found = Variants.find(choice);
        return found == Variants.end() ? choice : found->second;
    }
    bool operator==(const KeptVariantSet &) const = default;
};
// Preserve type, unmapped schemas, metadata, properties and retained variant sets outside composition.
struct KeptPrim {
    std::string Type;
    std::vector<std::string> ApiSchemas{};
    std::map<std::string, Value> Metadata{};
    std::map<std::string, KeptProperty> Properties{};
    std::map<std::string, KeptVariantSet> VariantSets{};
    void MakeTargetsRelative(std::string_view prefix) {
        for (auto &[_, property] : Properties)
            for (auto &target : property.Targets)
                if (target.starts_with(prefix)) target.erase(0, prefix.size());
    }
    bool operator==(const KeptPrim &) const = default;
};
// Key by source path and use relative paths for prims and targets inside native prototypes.
struct KeptPrims {
    std::map<std::string, KeptPrim> Prims;
    const KeptVariantSet *FindSet(const std::string &path, const std::string &name) const {
        const auto prim = Prims.find(path);
        if (prim == Prims.end()) return nullptr;
        const auto set = prim->second.VariantSets.find(name);
        return set == prim->second.VariantSets.end() ? nullptr : &set->second;
    }
    void ForEachBranch(this auto &self, auto &&visit) {
        for (auto &[path, prim] : self.Prims)
            for (auto &[_, set] : prim.VariantSets)
                for (auto &[_, branch] : set.Inactive) visit(path, branch);
    }
    bool operator==(const KeptPrims &) const = default;
};

// Store source paths only when parent path and name imply a different path.
// Use relative paths inside native prototypes.
struct PrimPath {
    std::string Value;
    uint64_t PrototypeMaterialHash{}; // A variant can change a network at the same instance-relative path.
    bool operator==(const PrimPath &) const = default;
};
// Substitute underscores for invalid prim-name characters.
std::string PrimName(std::string_view);
// Substitute underscores in a name that a property can't have.
std::string PropertyName(std::string_view);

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
// Separate geometry from placement and physics opinions when a branch retains an edited mesh.
inline bool GeometryProperty(std::string_view name) {
    return !name.starts_with("xformOp") && name != "visibility" && !name.starts_with("physics:");
}
// Include mapped properties when comparing alternate compositions on export.
KeptPrim ComposedPrim(Prim);
} // namespace usd
