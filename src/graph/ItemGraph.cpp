#include "graph/ItemGraph.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "action/Object.h"
#include "action/Scene.h"
#include "action/Selection.h"
#include "armature/ArmatureComponents.h"
#include "audio/ContactSurface.h"
#include "graph/Graph.h"
#include "mesh/MeshChanges.h"
#include "object/ObjectOps.h"
#include "physics/PhysicsTypes.h"
#include "render/GpuBufferOps.h"
#include "render/MaterialComponents.h"
#include "render/MaterialTextureSchema.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "selection/Selection.h"
#include "viewport/InteractionComponents.h"

#include <unordered_set>

namespace graph {
state::Entity ItemGraph(const state::Registry &r, state::Entity target) {
    if (const auto *subgraph = r.try_get<const SubgraphItems>(target)) return subgraph->ParentEntity;
    auto graph = state::Document;
    if (r.all_of<BoneIndex>(target)) {
        graph = FindArmatureObject(r, target);
    } else if (r.all_of<ObjectKind>(target)) {
        graph = FrameScene(r);
        if (!InScene(r, target, graph)) {
            for (const auto scene : SortedEntities(r.view<const Scene>()))
                if (InScene(r, target, scene)) {
                    graph = scene;
                    break;
                }
        }
    }
    for (;;) {
        const auto representative = GraphRepresentative(r, graph, target);
        if (representative == target || !r.all_of<SubgraphItems>(representative)) break;
        graph = representative;
    }
    return graph;
}

state::Entity GraphRoot(const state::Registry &r, state::Entity graph) {
    while (const auto *subgraph = r.try_get<const SubgraphItems>(graph)) graph = subgraph->ParentEntity;
    return graph;
}
namespace {
// Include scenes, shared items, referenced subgraphs and the objects of retained scene subgraphs on the document page.
using DocumentKinds = TypeList<Scene, Material, PhysicsMaterial, CollisionSystem, CollisionFilter, JointDescription>;
bool IsLeaf(const state::Registry &r, state::Entity root, state::Entity e) {
    if (!r.valid(e) || state::IsDerived(e)) return false;
    if (root == state::Document) {
        const auto shared = [&]<typename... Ks>(TypeList<Ks...>) { return r.any_of<Ks...>(e); };
        if (e == state::Document || shared(DocumentKinds{}) || IsDocumentImage(r, e, true) || r.all_of<Subgraph, GraphNodes>(e)) return true;
    }
    if (!r.all_of<ObjectKind>(e) || r.any_of<SubElementOf, BoneSubPartOf, BoneJoint>(e)) return false;
    // Objects outside scenes belong to retained subgraphs.
    if (root == state::Document) return !RootMembership(r, e) && SubgraphHolding(r, e) != state::Null;
    return InScene(r, e, root);
}
std::vector<state::Entity> CanonicalItems(const state::Registry &r, state::Entity graph) {
    std::vector<state::Entity> items;
    if (graph == state::Document) {
        items.push_back(state::Document);
        AppendDocumentImages(r, items, true);
        [&]<typename... Ks>(TypeList<Ks...>) { (items.append_range(r.view<const Ks>()), ...); }(DocumentKinds{});
        for (const auto e : r.view<const Subgraph, const GraphNodes>()) items.push_back(e);
        for (const auto [subgraph, held] : r.view<const SubgraphItems>().each())
            if (held.ParentEntity == state::Document) items.append_range(SubgraphObjects(r, subgraph));
    } else if (const auto *armature = state::IsDerived(graph) ? nullptr : r.try_get<const ArmatureObject>(graph)) {
        for (const auto e : armature->BoneEntities) items.push_back(e);
    } else if (r.all_of<Scene>(graph)) {
        for (const auto e : r.view<const ObjectKind>(state::Documents)) {
            if (IsLeaf(r, graph, e)) items.push_back(e);
        }
    }
    SortUnique(items);
    return items;
}
} // namespace
std::vector<state::Entity> GraphItems(const state::Registry &r, state::Entity graph) {
    const auto root = GraphRoot(r, graph);
    auto items = CanonicalItems(r, root);
    if (const auto *subgraph = r.try_get<const SubgraphItems>(graph)) {
        std::erase_if(items, [&](auto item) { return !std::ranges::binary_search(subgraph->Items, item); });
    }
    std::vector<state::Entity> contained;
    for (const auto [entity, subgraph] : r.view<const SubgraphItems>().each()) {
        if (subgraph.ParentEntity == graph) items.push_back(entity);
        if (graph == root ? GraphRoot(r, entity) == root : subgraph.ParentEntity == graph) contained.append_range(subgraph.Items);
    }
    SortUnique(contained);
    std::erase_if(items, [&](auto item) { return std::ranges::binary_search(contained, item); });
    SortUnique(items);
    return items;
}
bool ShowsItem(const state::Registry &r, state::Entity graph, state::Entity item) {
    if (r.all_of<GraphNodes>(graph)) {
        return r.valid(item) && (item == graph ? r.all_of<Subgraph>(graph) : r.all_of<GraphNode>(item) && GraphOf(r, item) == graph);
    }
    const auto root = GraphRoot(r, graph);
    // Test membership directly to avoid enumerating large scenes and documents.
    if (root != state::Document && !r.all_of<Scene>(root)) return std::ranges::binary_search(GraphItems(r, graph), item);
    if (r.valid(item) && r.all_of<SubgraphItems>(item)) return r.get<const SubgraphItems>(item).ParentEntity == graph;
    if (!IsLeaf(r, root, item)) return false;
    if (graph != root) return std::ranges::binary_search(r.get<const SubgraphItems>(graph).Items, item);
    for (const auto [subgraph, held] : r.view<const SubgraphItems>().each()) {
        if (GraphRoot(r, subgraph) == root && std::ranges::binary_search(held.Items, item)) return false;
    }
    return true;
}
state::Entity GraphRepresentative(const state::Registry &r, state::Entity graph, state::Entity item) {
    const auto root = GraphRoot(r, graph);
    for (const auto [entity, subgraph] : r.view<const SubgraphItems>().each()) {
        if (!std::ranges::binary_search(subgraph.Items, item) || GraphRoot(r, entity) != root) continue;
        for (auto group = entity; const auto *parent = r.try_get<const SubgraphItems>(group); group = parent->ParentEntity) {
            if (group == graph) return item;
            if (parent->ParentEntity == graph) return group;
        }
    }
    return item;
}
namespace {
auto CellKey(const GraphCell &cell) { return std::pair{cell.Item, cell.Output}; }
} // namespace
std::optional<numeric::uvec2> GraphPosition(const state::Registry &r, state::Entity graph, state::Entity item, bool output) {
    if (const auto *layout = r.try_get<const GraphLayout>(graph)) {
        const auto at = std::ranges::lower_bound(layout->Cells, std::pair{item, output}, {}, CellKey);
        if (at != layout->Cells.end() && CellKey(*at) == std::pair{item, output}) return at->Position;
    }
    return {};
}
void SetGraphPosition(state::Registry &r, state::Entity graph, state::Entity item, uvec2 position, bool output) {
    r.get_or_emplace<GraphLayout>(graph);
    r.patch<GraphLayout>(graph, [&](auto &layout) {
        const auto at = std::ranges::lower_bound(layout.Cells, std::pair{item, output}, {}, CellKey);
        if (at != layout.Cells.end() && CellKey(*at) == std::pair{item, output}) at->Position = position;
        else layout.Cells.insert(at, {item, position, output});
    });
}
void ClearGraphPosition(state::Registry &r, state::Entity graph, state::Entity item, bool output) {
    if (!GraphPosition(r, graph, item, output)) return;
    if (r.get<const GraphLayout>(graph).Cells.size() == 1u) r.remove<GraphLayout>(graph);
    else r.patch<GraphLayout>(graph, [&](auto &layout) { layout.Cells.erase(std::ranges::lower_bound(layout.Cells, std::pair{item, output}, {}, CellKey)); });
}
void PlaceInGraph(state::Registry &r, state::Entity graph, state::Entity object) {
    if (!r.all_of<SubgraphItems>(graph) || !InScene(r, object, GraphRoot(r, graph))) return;
    r.patch<SubgraphItems>(graph, [&](auto &subgraph) {
        const auto at = std::ranges::lower_bound(subgraph.Items, object);
        if (at == subgraph.Items.end() || *at != object) subgraph.Items.insert(at, object);
    });
}
state::Entity CreateSubgraphOfItems(state::Registry &r, state::Entity graph, std::vector<state::Entity> items, SubgraphInterface interface, std::string_view name) {
    const auto subgraph = r.create();
    r.emplace<Subgraph>(subgraph);
    r.emplace<SubgraphItems>(subgraph, graph, std::move(items));
    r.emplace<SubgraphInterface>(subgraph, std::move(interface));
    EmplaceUniqueName(r, subgraph, name);
    if (r.all_of<SubgraphItems>(graph)) r.patch<SubgraphItems>(graph, [&](auto &outer) { outer.Items.insert(std::ranges::lower_bound(outer.Items, subgraph), subgraph); });
    return subgraph;
}
void RemoveSubgraphs(state::Registry &r, state::Entity root) {
    std::vector<state::Entity> removed;
    for (const auto entity : r.view<const SubgraphItems>())
        if (GraphRoot(r, entity) == root) removed.push_back(entity);
    r.destroy(removed);
}
} // namespace graph

namespace action::nodes {
namespace {
using namespace graph;
bool ValidGraph(const state::Registry &r, state::Entity graph) {
    const auto root = GraphRoot(r, graph);
    return root == state::Document || (r.any_of<Scene, ArmatureObject>(root) && !state::IsDerived(root));
}
void EraseItems(state::Registry &r, state::Entity graph, std::span<const state::Entity> items) {
    if (r.all_of<SubgraphItems>(graph)) r.patch<SubgraphItems>(graph, [&](auto &subgraph) { std::erase_if(subgraph.Items, [&](auto item) { return std::ranges::contains(items, item); }); });
    for (const auto item : items) ClearGraphPosition(r, graph, item);
}
// Make the last selected item active.
void SelectNodes(state::Registry &r, std::span<const state::Entity> items) {
    selection::Apply(r, selection::SelectNodes(r, {items.begin(), items.end()}, items.empty() ? state::Null : items.back()));
}
void InsertItems(state::Registry &r, state::Entity graph, std::span<const state::Entity> items) {
    if (r.all_of<SubgraphItems>(graph)) r.patch<SubgraphItems>(graph, [&](auto &subgraph) { subgraph.Items.append_range(items); SortUnique(subgraph.Items); });
    for (const auto item : items) {
        if (r.all_of<SubgraphItems>(item)) r.patch<SubgraphItems>(item, [&](auto &subgraph) { subgraph.ParentEntity = graph; });
    }
}
// Clear all deleted images in one pass over readers. Only graph inputs can reference tiled sets.
void ReleaseImages(state::Registry &r, const std::unordered_set<state::Entity> &images) {
    const auto reads = [&](const auto &image) { return images.contains(image.second.ImageEntity); };
    for (const auto [e, op] : r.view<const Op>().each())
        if (std::ranges::any_of(op.Images, reads)) r.patch<Op>(e, [&](Op &edited) { std::erase_if(edited.Images, reads); });

    for (const auto [e, clips, _] : r.view<const AnimationClips, const Op>().each()) {
        const auto visit = [&](auto &data, auto fn) {
            for (auto &clip : data.Clips)
                for (auto &channel : clip.Channels)
                    if (channel.Target.Kind == ValueKind::Image)
                        for (auto &choice : channel.Choices())
                            if (auto *read = std::get_if<ImageRead>(&choice); read && images.contains(read->ImageEntity)) fn(*read);
        };
        bool used = false;
        visit(clips, [&](auto &) { used = true; });
        if (used) r.patch<AnimationClips>(e, [&](auto &data) { visit(data, [](ImageRead &read) { read = {}; }); });
    }
    std::unordered_set<uint32_t> slots;
    for (const auto e : images)
        if (const auto *image = r.try_get<const Image>(e)) slots.insert(image->Slot);
    if (slots.empty()) return;
    for (const auto [e, material] : r.view<const Material>().each())
        ForEachTextureSlot(GetMaterials(r)[material.Index], [&](uint32_t slot, uint16_t offset) {
            if (slots.contains(slot)) object::Apply(r, object::UpdateMaterial<uint32_t>{e, offset, InvalidSlot});
        });
    // Preserve animation indices when the referenced image is removed.
    const auto removed = [&](const LightTexture &image) { return images.contains(image.ImageEntity); };
    for (const auto [owner, assets] : r.view<const LightAssets>(state::Stored).each())
        if (std::ranges::any_of(assets.Images, removed))
            r.patch<LightAssets>(owner, [&](auto &refs) {
                for (auto &image : refs.Images)
                    if (removed(image)) image.ImageEntity = state::Null;
            });
    for (const auto [scene, light] : r.view<const ImageLight>().each()) {
        if (const auto *map = std::get_if<PrefilteredImageLight>(&light.Source)) {
            const auto deleted = [&](auto e) { return images.contains(e); };
            if (std::ranges::any_of(map->SpecularImagesByMip | std::views::join, deleted))
                r.patch<ImageLight>(scene, [&](ImageLight &l) { std::ranges::replace_if(std::get<PrefilteredImageLight>(l.Source).SpecularImagesByMip | std::views::join, deleted, state::Null); });
        } else if (const auto *texture = std::get_if<LightTexture>(&light.Source); texture && removed(*texture))
            r.patch<ImageLight>(scene, [](auto &l) { l.Source = std::monostate{}; });
    }
    for (const auto [node, surface] : r.view<const ContactSurface>(state::Stored).each())
        if (surface.NormalTexture && images.contains(surface.NormalTexture->ImageEntity)) r.patch<ContactSurface>(node, [](auto &edited) { edited.NormalTexture->ImageEntity = state::Null; });
}
} // namespace
void Apply(state::Registry &r, const DeleteItems &a) {
    if (std::ranges::any_of(a.Items, [&](state::Entity e) { return r.valid(e) && r.all_of<GraphNode>(e); })) return Fail(r, "A graph's nodes are not items");
    auto items = a.Items;
    // Keep instanced scene subgraphs and their contents in the document when deleting the parent.
    for (size_t i = 0; i < items.size(); ++i) {
        if (!r.valid(items[i]) || !r.all_of<SubgraphItems>(items[i])) continue;
        if (IsSceneSubgraph(r, items[i]) && SubgraphInstanced(r, items[i])) {
            if (GraphRoot(r, items[i]) != state::Document) UnplaceSubgraph(r, items[i]);
            items[i] = state::Null;
        } else items.append_range(GraphItems(r, items[i]));
    }
    SortUnique(items);
    // Preserve Pose mode as in viewport deletion.
    const bool pose = r.get<const Interaction>(state::Document).Mode == InteractionMode::Pose;
    std::vector<state::Entity> objects, destroyed;
    std::unordered_set<state::Entity> images;
    std::unordered_set<uint32_t> materials;
    for (const auto e : items) {
        if (e == state::Document || !r.valid(e) || r.all_of<BoneIndex>(e) || (pose && r.all_of<ObjectKind>(e))) continue;
        if (r.all_of<Subgraph, GraphNodes>(e)) {
            if (!SubgraphUsed(r, e)) Apply(r, DeleteSubgraph{e});
        } else if (r.all_of<Scene>(e)) {
            scene::Apply(r, scene::Remove{e});
        } else if (r.all_of<ObjectKind>(e)) {
            if (!r.all_of<SubElementOf>(e)) objects.push_back(e);
        } else {
            if (const auto *material = r.try_get<const Material>(e)) materials.insert(material->Index);
            if (r.all_of<MaterialGraph>(e)) destroyed.append_range(NodesOf(r, e));
            if (r.any_of<Image, Udim>(e)) images.insert(e);
            if (const auto *set = r.try_get<const Udim>(e)) destroyed.append_range(set->Tiles | std::views::values);
            destroyed.push_back(e);
        }
    }
    if (!images.empty()) ReleaseImages(r, images);
    if (!materials.empty()) {
        // Reset mesh slots referring to deleted material records to the default.
        auto &meshes = r.Resources.get<MeshStore>();
        const auto removed = [&](uint32_t index) { return materials.contains(index); };
        for (const auto mesh : SortedEntities(r.view<const GeometryGraph>())) {
            const auto id = DrawnStoreId(r, mesh);
            if (!id || !std::ranges::any_of(meshes.Arenas().PrimitiveMaterials.Get(meshes.Get(*id).PrimitiveMaterials), removed)) continue;
            std::ranges::replace_if(meshes.EditPrimitiveMaterials(*id), removed, 0u);
            r.Resources.get<MeshChanges>().Material.emplace(mesh);
        }
    }
    Destroy(r, objects);
    r.destroy(destroyed);
}
void CollapseItems(state::Registry &r, const Collapse &a) {
    auto items = a.Nodes;
    SortUnique(items);
    const auto visible = GraphItems(r, a.Graph);
    if (items.empty() || !ValidGraph(r, a.Graph) || !std::ranges::includes(visible, items)) return Fail(r, "Collapse items of one graph");
    const auto entity = CreateSubgraphOfItems(r, a.Graph, items, {}, "Subgraph");
    EraseItems(r, a.Graph, items);
    InsertItems(r, entity, items);
    DropUnreachablePorts(r, GraphRoot(r, a.Graph));
    SelectNodes(r, std::array{entity});
}
namespace {
// Expand a subgraph in place or copy its contents under an instancing object and append the replacements.
// Reject instanced subgraphs and objects without an instance or scene.
bool ExpandItem(state::Registry &r, state::Entity node, bool all_levels, std::vector<state::Entity> &expanded) {
    const bool instance = r.all_of<Instance>(node);
    if (!instance && SubgraphInstanced(r, node)) {
        Fail(r, "Make each instance of the subgraph unique before expanding it");
        return false;
    }
    const auto subgraph = instance ? MakeInstanceUnique(r, node) : node;
    if (subgraph == state::Null) return false;
    if (instance) expanded.push_back(node);
    const auto parent = r.get<const SubgraphItems>(subgraph).ParentEntity;
    const auto items = GraphItems(r, subgraph);
    EraseItems(r, parent, std::array{subgraph});
    InsertItems(r, parent, items);
    r.destroy(subgraph);
    for (const auto item : items) {
        if (all_levels && r.all_of<Instance>(item)) ExpandItem(r, item, true, expanded);
        else expanded.push_back(item);
    }
    return true;
}
} // namespace
void ExpandItems(state::Registry &r, const Expand &a) {
    std::vector<state::Entity> expanded;
    if (ExpandItem(r, a.Node, a.AllLevels, expanded)) SelectNodes(r, expanded);
}
void Apply(state::Registry &r, const MoveItems &a) {
    auto items = a.Items;
    SortUnique(items);
    if (a.Graph == a.Destination) return;
    const auto visible = GraphItems(r, a.Graph);
    if (!ValidGraph(r, a.Graph) || !ValidGraph(r, a.Destination) || GraphRoot(r, a.Graph) != GraphRoot(r, a.Destination) || !std::ranges::includes(visible, items)) return Fail(r, "Move items within the same scene or resource graph");
    for (auto parent = a.Destination; parent != state::Null;) {
        if (std::ranges::contains(items, parent)) return Fail(r, "A subgraph cannot contain itself");
        const auto *subgraph = r.try_get<const SubgraphItems>(parent);
        parent = subgraph ? subgraph->ParentEntity : state::Null;
    }
    for (const auto item : items) {
        const auto objects = r.all_of<SubgraphItems>(item) ? SubgraphObjects(r, item) : std::vector{item};
        for (const auto object : objects) {
            for (const auto used : UsedSubgraphs(r, object))
                if (UseRecurses(r, used, a.Destination)) return Fail(r, "A subgraph cannot hold an instance of itself");
            for (auto above = ParentOrNull(r, object); above != state::Null; above = ParentOrNull(r, above))
                for (const auto used : UsedSubgraphs(r, above))
                    if (UseRecurses(r, used, a.Destination)) return Fail(r, "A subgraph cannot hold an item below an object with an Instance of that subgraph");
        }
    }
    EraseItems(r, a.Graph, items);
    InsertItems(r, a.Destination, items);
    DropUnreachablePorts(r, GraphRoot(r, a.Destination));
    SelectNodes(r, items);
}
void Apply(state::Registry &r, const RenameItem &a) {
    auto e = a.Item;
    if (!r.valid(e)) return Fail(r, "The item does not exist");
    const auto renamed = [&]<typename T> {
        if (!r.all_of<T>(e)) return false;
        r.patch<T>(e, [&](auto &value) { value.Name = a.Name; });
        return true;
    };
    if ([&]<typename... Ts>(TypeList<Ts...>) { return (renamed.template operator()<Ts>() || ...); }(TypeList<Material, Image, Udim, PhysicsMaterial, CollisionSystem, CollisionFilter, JointDescription>{})) return;
    // Use the source subgraph name for its nodes and unique names for other items.
    if (const auto *subgraph = r.all_of<GraphNode>(e) ? r.try_get<const SubgraphNode>(e) : nullptr) {
        if (UserSubgraph(subgraph->SubgraphId) == state::Null) return Fail(r, "A built-in subgraph's name does not change");
        e = UserSubgraph(subgraph->SubgraphId);
    }
    if (!r.any_of<ObjectKind, Scene, Subgraph, graph::GeometryGraph>(e) || r.any_of<SubElementOf, BoneIndex>(e)) return Fail(r, "The item has no name to change");
    r.remove<Name>(e);
    EmplaceUniqueName(r, e, a.Name);
}
} // namespace action::nodes
