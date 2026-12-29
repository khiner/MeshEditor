#pragma once

#include "action/Core.h"
#include "scene/Collections.h"

#include <filesystem>
#include <vector>

enum class BindingPurpose : uint8_t;

namespace action::scene {
// Limit scenes to MaxScenes.
struct Add {
    std::string Name;
};
// Preserve the last scene and objects shared with other scenes.
struct Remove {
    state::Entity Scene;
};
struct LinkSelected {
    state::Entity Scene;
    Target Target{OnSelected{}};
};
// Preserve membership in at least one scene per selected root.
struct UnlinkSelected {
    state::Entity Scene;
    Target Target{OnSelected{}};
};

// Translate a live proxy to a route of persistent objects for an action or captured list.
std::vector<state::Entity> CollectionRoute(const state::Registry &, state::Entity);
bool FrameGeometry(state::Registry &, state::Entity viewport, float aspect_ratio, const CollectionQuery *members = nullptr);

struct SetViewportVisibility {
    enum Op : uint8_t { Hide,
                        Show,
                        Isolate,
                        HideSelected,
                        HideUnselected,
                        RevealObjects,
                        ClearFilters } Operation;
    state::Entity Target{state::Null}; // An object or collection. Isolate with no target restores the collection filters.
    bool Children{};
};
struct AssignCollection {
    state::Entity To{state::Null}, From{state::Null};
    std::vector<state::Entity> Route; // Empty means the current object selection.
    state::Entity Link{state::Null};
};
std::string CheckAssignment(const state::Registry &, const AssignCollection &);
std::string_view TrimCollectionName(std::string_view);
struct OpenCollectionPicker {
    AssignCollection Target;
};
struct FilterCollectionPicker {
    std::string Text;
    int Choice;
    state::Entity To;
};
struct Browse {
    enum Op : uint8_t { Focus,
                        Reveal,
                        Rules,
                        Rename,
                        ShowObject,
                        OpenBranch,
                        Collections,
                        Objects,
                        Children,
                        CurrentScene,
                        Alphabetical,
                        Resize } Operation;
    state::Entity Target{state::Null};
    bool Enabled{};
    uint64_t Path{};
    float Rows{};
    int Row{};
    CollectionRole Role{};
    bool ShowRules{};
};
struct ExpandCollections {
    std::vector<uint64_t> Paths;
};
struct ExpandObject {
    state::Entity Owner;
    bool Open;
    uint32_t Node{UINT32_MAX}, Placement{};
};
CollectionQuery QueryPattern(const state::Registry &, CollectionKey, std::string_view);
struct BrowserText {
    enum Field : uint8_t { Search,
                           Name,
                           Pattern } Input;
    std::string Text;
    CollectionKey Preview{};
};
struct EditCollection {
    CollectionKey Key;
    enum Op : uint8_t { Root,
                        Set,
                        Selection,
                        Remove,
                        Share,
                        Include,
                        Earlier,
                        Later,
                        Expand,
                        Mode,
                        Local,
                        Reset,
                        Delete,
                        ReplaceUsers,
                        DetachUsers,
                        Duplicate,
                        Promote,
                        Capture,
                        UnlinkSelection,
                        Frame,
                        Select,
                        AddSelection,
                        Deselect } Operation;
    bool IncludeValue{};
    uint32_t Row{};
    std::vector<state::Entity> Route;
};
struct CollectionText {
    CollectionKey Key;
    std::string Text;
    enum Op : uint8_t { New,
                        FromSelection,
                        IncludePath,
                        ExcludePath,
                        Rename,
                        Expression } Operation;
    state::Entity Single{state::Null}; // Create from an unselected object row.
};
struct EditSiteBinding {
    state::Entity Owner;
    enum Op : uint8_t { Add,
                        Remove,
                        Earlier,
                        Later,
                        Strength,
                        Purpose,
                        Assign } Operation;
    uint32_t Row{};
    state::Entity Set{state::Null}, Material{state::Null};
    BindingPurpose PurposeValue{};
};
struct SetEnvironmentImage {
    state::Entity Scene;
    std::filesystem::path Path;
    bool Profile{};
};
struct SetEnvironmentColorSpace {
    state::Entity Scene;
    std::string ColorSpace;
};

struct NewVariant {
    std::string Set, Variant;
    state::Entity Subgraph{state::Null}; // Material choices have no subgraph.
};
struct DefineVariant {
    state::Entity Owner;
    std::unique_ptr<NewVariant> Name;
};
// Use an empty prim for editable material and instance sets. An empty variant clears the selection when supported.
struct VariantName {
    std::string Prim, Set, Variant;
};
struct SelectVariant {
    state::Entity Owner;
    std::unique_ptr<VariantName> Name;
};
struct VariantEdit {
    std::string Prim, Set, Variant;
    std::string Rename{}; // Empty to remove.
    std::string Replacement{}; // Select before removing the current variant.
};
struct EditVariant {
    state::Entity Owner;
    std::unique_ptr<VariantEdit> Edit;
};
struct BindVariantMaterial {
    state::Entity Owner, Object;
    std::unique_ptr<std::string> Set{std::make_unique<std::string>()}; // Empty for base bindings.
    uint32_t Slot;
    BindingPurpose Purpose;
    std::optional<state::Entity> Material;
};

using Action = std::variant<Add, Remove, LinkSelected, UnlinkSelected, Browse, ExpandCollections, ExpandObject, BrowserText, EditCollection, CollectionText, EditSiteBinding, SetEnvironmentImage, SetEnvironmentColorSpace, DefineVariant, SelectVariant, BindVariantMaterial, EditVariant, AssignCollection, OpenCollectionPicker, FilterCollectionPicker, SetViewportVisibility>;

void Apply(state::Registry &, const Action &);
} // namespace action::scene
namespace action {
void Append(Destination, scene::Action);
}
