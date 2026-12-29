#pragma once

#include "Compress.h"
#include "MeshChecks.h"
#include "TestGpu.h"
#include "TestPaths.h"
#include "TransformMath.h"
#include "WorkspaceState.h"
#include "action/Build.h"
#include "action/Errors.h"
#include "animation/MorphWeights.h"
#include "armature/ArmatureComponents.h"
#include "editor/Engine.h"
#include "graph/Cook.h"
#include "graph/NodeView.h"
#include "graph/OpNodes.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshCreate.h"
#include "mesh/NormalDeriveGpu.h"
#include "object/ObjectOps.h"
#include "project/ProjectActions.h"
#include "render/GpuBufferOps.h"
#include "render/GpuBuffers.h"
#include "render/GpuSceneState.h"
#include "render/MaterialComponents.h"
#include "render/MaterialPatterns.h"
#include "render/ObjectGeometry.h"
#include "render/SceneUpdates.h"
#include "render/Textures.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "selection/Selection.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionGpu.h"
#include "snapshot/Workspace.h"
#include "viewport/InteractionComponents.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/Viewport.h"
#include "viewport/ViewportComponents.h"
#include "volume/MeshVolume.h"
#include "volume/VolumeStore.h"

#include <numeric>

inline bool Render{true};
inline std::array<uint32_t, 2> WalkSeeds{3u, 3u};

inline const std::filesystem::path SourceDir{MESHEDITOR_SOURCE_DIR}, Fixtures{SourceDir / "tests/fixtures"}, SampleModels{SourceDir / "external/glTF-Sample-Assets/Models"};
inline const auto RiggedSimple = SampleModels / "RiggedSimple/glTF/RiggedSimple.gltf";

using Corner = std::array<float, 3>;
struct Shape {
    std::vector<Corner> Vertices;
    std::vector<std::array<Corner, 2>> Edges;
    std::vector<std::vector<Corner>> Faces;
    std::vector<std::tuple<std::string, store::Hash128, numeric::Matrix4>> Grids; // Names, contents and transforms
    bool operator==(const Shape &) const = default;
};
inline Shape Describe(const MeshStore &meshes, uint32_t id, const GeometrySelection &elements) {
    const Mesh mesh{meshes, id};
    const auto point = [&](he::VH v) {
        const auto p = test::Position(mesh, v);
        return Corner{p.x, p.y, p.z};
    };
    Shape shape;
    for (const auto v : elements.Vertices) shape.Vertices.push_back(point(he::VH{v}));
    for (const auto e : elements.Edges) {
        const auto [a, b] = test::EdgeVertices(mesh, he::EH{e});
        const auto from = point(a), to = point(b);
        shape.Edges.push_back({std::min(from, to), std::max(from, to)});
    }
    for (const auto f : elements.Faces) {
        auto &corners = shape.Faces.emplace_back();
        for (const auto v : test::FaceVertices(mesh, he::FH{f})) corners.push_back(point(v));
        std::ranges::sort(corners);
    }
    for (const auto &grid : meshes.Get(id).Grids) shape.Grids.emplace_back(grid.Name, grid.Content, grid.Transform);
    std::ranges::sort(shape.Vertices);
    std::ranges::sort(shape.Edges);
    std::ranges::sort(shape.Faces);
    return shape;
}
inline Shape Describe(const MeshStore &meshes, uint32_t id) { return Describe(meshes, id, AllHandles(Mesh{meshes, id})); }

// Only model tests run models, so no other test depends on when a computation ends.
inline void HideModels() { setenv("MESHML_NODES", "/var/empty/nodes", 1); }

inline state::Entity EntityNamed(const state::Registry &r, std::string_view name) {
    for (const auto [e, n] : r.view<const Name>().each())
        if (n.Value == name) return e;
    return state::Null;
}

// Start each scenario in a scratch project and audit after every action and commit.
struct Fixture : Engine {
    // Run after actions, commits and navigation with a flag indicating whether the current node supports action replay.
    std::function<void(bool replays)> Step;
    Fixture() : Engine{*TestGpu, true} {}
    void Begin(const std::filesystem::path &dir) {
        Step = {};
        R.Resources.get<action::Errors>().Messages.clear();
        boost::ut::expect(P->New(dir));
        R.replace<ViewportPanel>(FirstViewport(R), ViewportPanel{.Extent = {64, 64}});
    }
    void Audit() {
        std::string why;
        const bool valid = P->Audit(why);
        if (!valid) std::println("audit: {}", why);
        boost::ut::expect(valid);
        for (const auto &message : R.Resources.get<action::Errors>().Messages) std::println("error: {}", message);
        boost::ut::expect(R.Resources.get<action::Errors>().Messages.empty());
    }
    void ValidateReplay() {
        const auto node = P->History.Present.value();
        const auto why = P->History.ValidateReplay();
        if (!why.empty()) std::println("replay of node {} ({}) differs in {}", node, P->History.Nodes[node].Label, why);
        boost::ut::expect(why.empty());
    }
    uint32_t Do(auto a) {
        const auto node = project::Do(*P, action::MakeAction(std::move(a)));
        Audit();
        if (Step) Step(true);
        return node.value();
    }
    void DefineVariant(state::Entity owner, const std::string &set, const std::string &choice, state::Entity graph = state::Null) {
        Do(action::scene::DefineVariant{owner, std::make_unique<action::scene::NewVariant>(set, choice, graph)});
    }
    void SelectVariant(state::Entity owner, const std::string &set, const std::string &choice, const std::string &prim = {}) {
        Do(action::scene::SelectVariant{owner, std::make_unique<action::scene::VariantName>(prim, set, choice)});
    }
    // Direct scene writes produce a single history node without replay actions.
    void Commit(std::string label) {
        P->Settle();
        P->Commit(std::move(label));
        Audit();
        if (Step) Step(false);
    }
    void Stage(auto... actions) {
        action::Emit(action::Phase::Stage, std::move(actions)...);
        P->Frame();
        boost::ut::expect(R.Resources.get<action::Errors>().Messages.empty());
    }
    void Emit(auto action) {
        action::Emit(std::move(action));
        P->Frame();
    }
    void CommitGesture() {
        action::Commit();
        P->Frame();
        boost::ut::expect(!P->HasStaged());
        Audit();
        if (Step) Step(true);
    }
    // Stage each action in its own frame, then commit them as one step.
    void Gesture(this auto &self, auto... actions) {
        (self.Stage(std::move(actions)), ...);
        self.CommitGesture();
    }
    void EnterEdit(Element element) {
        Do(action::view::SetInteractionMode{InteractionMode::Edit});
        Do(action::view::SetEditMode{.Mode = element});
    }
    void EditAll(Element element) {
        EnterEdit(element);
        Do(action::selection::SelectAll{});
    }
    void Undo() {
        P->Undo();
        if (Step) Step(true);
    }
    void Redo() {
        P->Redo();
        if (Step) Step(true);
    }
    void Navigate(uint32_t node) {
        P->Navigate(node);
        if (Step) Step(true);
    }
    state::Entity Add(auto a) {
        Do(std::move(a));
        return FindActiveEntity(R);
    }
    // Return the only entity with a matching component that an action creates.
    template<typename C> state::Entity Created(auto a, auto &&matches) {
        const auto before = SortedEntities(R.view<const C>());
        Do(std::move(a));
        auto created = SortedEntities(R.view<const C>());
        std::erase_if(created, [&](state::Entity e) { return std::ranges::binary_search(before, e) || !matches(R.get<const C>(e)); });
        boost::ut::expect(boost::ut::fatal(created.size() == 1u)) << created.size();
        return created.front();
    }
    template<typename C> state::Entity Created(auto a) {
        return Created<C>(std::move(a), [](const auto &) { return true; });
    }
    // Save as glTF or USD, by the extension.
    void Export(const std::filesystem::path &file) {
        if (file.extension().string().starts_with(".gl")) Do(action::io::SaveGltf{.Path = file});
        else Do(action::io::SaveUsd{.Path = file});
    }
    state::Entity AddCube() { return Add(action::object::AddMeshPrimitive{primitive::Cube{}, std::make_unique<MeshObjectCreateInfo>()}); }
    std::pair<state::Entity, state::Entity> AddSourced(MeshSource source, const Transform &world = {}) {
        const auto added = ::AddMesh(R, CreateMesh(R, std::move(source)).StoreId, MeshObjectCreateInfo{.Transform = world});
        Commit("Add mesh");
        return added;
    }
    // Return the node of the subgraph.
    state::Entity Collapse(std::vector<state::Entity> items) {
        Do(action::nodes::Collapse{FrameScene(R), std::move(items)});
        return FindActiveNode(R);
    }
    state::Entity CollapseHierarchy(state::Entity root) {
        auto items = graph::GraphItems(R, FrameScene(R));
        std::erase_if(items, [&, closure = ObjectClosure(R, root)](state::Entity e) { return !std::ranges::binary_search(closure, e); });
        return Collapse(std::move(items));
    }
    state::Entity Instantiate(state::Entity root) { return Add(action::object::Instantiate{CollapseHierarchy(root)}); }
    state::Entity AddEmpty(std::string name) {
        return Add(action::object::AddEmpty{std::make_unique<ObjectCreateInfo>(ObjectCreateInfo{.Name = std::move(name)})});
    }
    state::Entity AddImage(const std::filesystem::path &file) {
        Do(action::object::AddImage{file});
        return FindActiveNode(R);
    }
    void ShadeWithoutOverlays(state::Entity viewport, ViewportShadingMode mode) {
        Do(action::view::SetViewportShading{viewport, mode});
        Do(action::UpdateOf<&ViewportDisplay::ShowOverlays>(viewport, false));
    }
    void LookFrom(state::Entity viewport, vec3 position, vec3 target = {}) {
        R.patch<ViewCameraState>(viewport, [&](auto &view) { view.Active = ViewCamera{position, target, view.Active.Data}; });
    }
    MeshStore &Store() { return R.Resources.get<MeshStore>(); }
    std::vector<std::byte> Image(uvec2 extent = {64, 64}) {
        // Keep an unchanged panel so that repeated images cull against the depth pyramid as in the app.
        if (const auto viewport = FirstViewport(R); R.get<const ViewportPanel>(viewport).Extent != extent) R.replace<ViewportPanel>(viewport, ViewportPanel{.Extent = extent});
        // Process pending restore and workspace changes before rendering as in the app.
        P->Settle();
        SubmitViewports(R);
        WaitForRender(R);
        ConvergeViewportImages(R);
        const auto &image = R.get<const Viewport>(FirstViewport(R)).Targets.Screen->FinalColorImage;
        return ReadbackImageRgba8(R.Resources.get<const mtl::Context>(), image, 0, 0, image.Extent);
    }
};

inline void SelectOrdinals(Fixture &f, state::Entity mesh, std::span<const uint32_t> ordinals, Element domain) {
    const auto drawn = AllHandles(Mesh{f.Store(), *DrawnStoreId(f.R, mesh)});
    const auto handles = ordinals | std::views::transform([&](uint32_t i) { return drawn.Get(domain).at(i); }) | std::ranges::to<std::vector>();
    ApplyEditSelectionLists(f.R, std::array{std::pair{mesh, std::span<const uint32_t>{handles}}}, domain);
    f.Commit("Select elements");
}

inline uint64_t Cooks(const state::Registry &r) { return r.Resources.get<const CookCount>().Value; }

// Recompute layouts from records, users and interaction mode and check disjoint bounds ranges and topology and sharp-edge counts.
inline void CheckLayout(Fixture &f) {
    auto &r = f.R;
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto &render = meshes.Render();
    const auto materials = GetMaterials(r);
    const auto displacements = DisplacementRecords(r.Resources.get<const MaterialPatterns>());
    const bool edit = r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit;
    const auto fail = [&](std::string_view what) {
        std::println("layout at node {}: {}", f.P->History.Present.value(), what);
        boost::ut::expect(false);
    };
    boost::ut::expect(r.view<const MeshLayoutDirty>().empty());
    std::array<std::vector<Range>, 3> runs;
    std::array<uint32_t, 3> topology_meshes{};
    uint32_t sharp_meshes = 0u;
    for (const auto [entity, models] : r.view<const ModelsBuffer>().each()) {
        const auto *record = TryRecordOf(r, entity);
        if (!record) continue;
        const auto visible = [&](state::Entity scene) {
            const auto states = r.get<const SceneBuffers>(scene).States.GetSpan<uint8_t>({models.InstanceRange.Offset, models.InstanceCount});
            return std::ranges::any_of(states, [](uint8_t state) { return (state & InstanceStateHidden) == 0u; });
        };
        if (record->MeshletData.Count && std::ranges::any_of(r.view<const SceneBuffers>(), visible)) {
            for (uint32_t topology = 0u; topology < 3u; ++topology) topology_meshes[topology] += (record->RenderTopologies >> topology) & 1u;
            const auto flags = record->RenderTopologies ? render.MeshRecords.Get({record->StoreId, 1u})[0].Display.Flags : 0u;
            if ((flags & uint32_t(MeshletInstanceFlag::EditOverlay)) && meshes.HasSharpEdges(record->StoreId)) ++sharp_meshes;
        }
        if (!HasMesh(r, entity)) continue;
        const auto *volume = r.try_get<const MeshVolume>(entity);
        if ((volume && !volume->Inside) != IsFog(*record)) fail("a mesh has the layout of a volume, or a volume without a surface lacks it");
        if (!std::ranges::all_of(record->Grids, [&](const VoxelGrid &grid) { return FindGrid(r.Resources.get<const VolumeStore>(), grid.Content); })) fail("a volume lacks voxels");
        if (IsFog(*record)) continue;
        const auto *run = r.try_get<const BoundsRun>(entity);
        if (!run) {
            fail("a mesh that objects draw has no bounds run");
            continue;
        }
        const auto &target = r.get<const ShapeTarget>(state::Document);
        const auto records = buffers.Instances.RecordBuffer.GetSpan<InstanceRecord>();
        bool deformed = edit && target.Mesh == entity && FindLayer(record->Shapes, target.Id);
        bool displaced = false;
        if (!edit) {
            for (const auto &instance : records.subspan(models.InstanceRange.Offset, models.InstanceCount)) {
                ForEachTriangleMaterial(meshes, buffers, *record, instance.MaterialOffset, [&](uint32_t i) {
                    if (i >= materials.size() || materials[i].DisplacementScale == 0.f) return;
                    displaced |= (i < displacements.size() && displacements[i].Program.Index != InvalidOffset) || HasDisplacementValue(materials[i]);
                });
            }
            deformed = displaced;
            for (const auto object : std::span{buffers.Instances.Owners}.subspan(models.InstanceRange.Offset, models.InstanceCount)) {
                const auto *modifier = record->SkinGroups ? r.try_get<const ArmatureModifier>(object) : nullptr;
                const auto *pose_state = modifier ? r.try_get<const ArmaturePoseState>(modifier->ArmatureObjectEntity) : nullptr;
                deformed |= pose_state && pose_state->Palette(*modifier).Count;
                deformed |= record->MorphTargetCount && r.all_of<MorphWeightRange>(object);
            }
        }
        deformed &= record->Vertices.Count > 0u;
        // Displacement that varies by instance also separates poses, which their first positions identify.
        const auto *displacement = r.try_get<const MeshDisplacement>(entity);
        const auto pose_of = [&](const InstanceRecord &instance) {
            return std::array{instance.ArmatureDeformOffset, instance.MorphWeightsOffset, displacement && displacement->PerInstance ? instance.FirstPosition : InvalidOffset};
        };
        std::map<std::array<uint32_t, 3>, std::vector<uint32_t>> groups;
        for (uint32_t i = 0; i < models.InstanceCount; ++i) {
            const auto slot = models.InstanceRange.Offset + i;
            groups[pose_of(records[slot])].push_back(slot);
        }
        const uint32_t count = deformed ? uint32_t(groups.size()) : 1u;
        if (run->Entries.Count != count) fail("entry count");
        if (run->Posed() != deformed || r.all_of<PosedLayout>(entity) != deformed) fail("posedness");
        const auto entries = buffers.BoundsReduceEntries.Get(run->Entries);
        for (uint32_t i = 0u; i < entries.size(); ++i) {
            if (deformed) {
                const auto &slots = groups.at(pose_of(records[entries[i].FirstInstance]));
                if (entries[i].FirstInstance != slots.front() || entries[i].InstanceCount != slots.size()) fail("entry instances");
            } else if (entries[i].FirstInstance != models.InstanceRange.Offset || entries[i].InstanceCount != models.InstanceCount) fail("entry instances");
        }
        runs[0].push_back(run->Entries);
        runs[1].push_back(run->DeriveEntries);
        runs[2].push_back(run->Tiles);
        if (!deformed) {
            if (run->DeriveEntries.Count || run->Tiles.Count) fail("a static run holds derive entries or tile words");
            continue;
        }
        const auto blocks_of = [](const MeshElements &elements) { return elements.Blocks.Values.Count; };
        const bool authored_morph = !displaced && record->MorphShadingAuthored && std::ranges::any_of(groups, [](const auto &g) { return g.first[1] != InvalidOffset; });
        const bool derive = !authored_morph && MakeDeriveEntryInputs(meshes, record->StoreId).has_value();
        std::vector<Range> cluster_runs;
        render.Meshlets.ForEach(record->MeshletData, [&](ElementHandle meshlet, uint32_t address) {
            if (render.Meshlets.Get({address, 1u})[0].RefinedGroup != InvalidOffset) return;
            const auto first = meshlet.Value / RenderBlockSize * RenderBlockSize;
            if (cluster_runs.empty() || cluster_runs.back().Offset + cluster_runs.back().Count <= first) AppendRange(cluster_runs, {first, RenderBlockSize});
        });
        const auto vertex_blocks = blocks_of(record->Vertices);
        const auto normal_blocks = vertex_blocks + (derive ? blocks_of(record->FaceData) + (record->NormalSectors.Count ? blocks_of(record->FaceCorners) : 0u) : 0u);
        if (run->DeriveEntries.Count != (derive ? count : 0u)) fail("derive entry count");
        if (run->Positions.Count != count * vertex_blocks) fail("posed position blocks");
        if (run->Normals.Count != (derive || authored_morph ? count * normal_blocks : 0u)) fail("posed normal blocks");
        if (run->MeshletJobs != cluster_runs.size()) fail("posed meshlet jobs");
        if (run->Tiles.Count != 2u * run->MeshletJobs + (entries.front().Instances.Slot != InvalidSlot ? models.InstanceCount : 0u)) fail("tile words");
    }
    for (auto &ranges : runs) {
        std::erase_if(ranges, [](Range range) { return range.Count == 0u; });
        std::ranges::sort(ranges, {}, &Range::Offset);
        for (uint32_t i = 1u; i < ranges.size(); ++i) {
            if (ranges[i - 1u].Offset + ranges[i - 1u].Count > ranges[i].Offset) fail("overlapping runs");
        }
    }
    if (buffers.TopologyMeshes != topology_meshes) fail("topology tallies");
    if (buffers.SharpEditMeshes != sharp_meshes) fail("sharp-edge tally");
}

// Restoring lays op values out again, so each block must already hold the values of its graph.
inline void CheckOpValues(Fixture &f) {
    const auto &r = f.R;
    const auto &values = r.Resources.get<const GpuBuffers>().OpValues;
    for (const auto [owner, block] : r.view<const graph::OpValueBlock>().each()) {
        if (r.all_of<graph::Subgraph>(owner)) continue;
        const auto plan = graph::Compile(r, owner);
        for (const auto &slot : graph::LayoutOf(r, plan).Slots) {
            const auto *held = graph::FindOpSlot(block, graph::PathOf(plan, slot.Node), slot.Input, slot.Type, slot.Kind);
            const bool current = held && (slot.Kind == graph::OpSlotKind::Literal || std::ranges::equal(values.Get({block.Block.Offset + held->Offset, mx::Words(slot.Type)}), slot.Values(r, plan)));
            if (!current) std::println("graph {} at node {} holds a stale value of input {}", state::Index(owner), f.P->History.Present.value(), slot.Input);
            boost::ut::expect(current);
        }
    }
}

// Pair block entities with their sources in block order.
inline std::vector<std::pair<state::Entity, state::Entity>> PlacedPairs(const state::Registry &r, state::Entity object) {
    std::vector<std::pair<state::Entity, state::Entity>> pairs;
    if (const auto *placed = r.try_get<const PlacedEntities>(object)) {
        const auto &block = r.BlockAt(placed->First);
        for (uint32_t k = 0; k < block.Bases.size(); ++k) {
            for (uint32_t p = 0; p < block.Count; ++p) pairs.push_back({block.Bases[k], r.BlockEntity(block, k, p)});
        }
    }
    return pairs;
}
inline std::vector<state::Entity> AllPlaced(const state::Registry &r) {
    std::vector<state::Entity> placed;
    for (const auto &block : r.Blocks) {
        for (uint32_t k = 0; k < block.Bases.size(); ++k) {
            for (uint32_t p = 0; p < block.Count; ++p) placed.push_back(r.BlockEntity(block, k, p));
        }
    }
    std::ranges::sort(placed);
    return placed;
}

// Expand meshes, nested subgraphs and graph placements directly from the scene for an independent reference.
// Use block values for overrides and compose under the parent member or the placement frame.
// Visibility depends on the source, placement and instancer, independently of the member's parent.
struct NaiveExpansion {
    struct Drawn {
        state::Entity Mesh, Source, Shown;
        mat4 World;
        bool Hidden;
        uint32_t Placement;
    };
    // Identify a subgraph occurrence by the enclosing block, placing node and placement.
    struct Scope {
        const PlacedEntities *Placed{};
        uint32_t Placement{0}, Node{InvalidOffset};
        // Use InvalidOffset for the source itself and no scope for missing block nodes.
        Scope Below(state::Entity source, uint32_t at = InvalidOffset) const {
            if (!Placed) return {};
            for (uint32_t k = 0; k < Placed->Nodes.size(); ++k) {
                const auto &node = Placed->Nodes[k];
                if (node.Placer == Node && node.Source == source && node.At == at) return {Placed, Placement, k};
            }
            return {};
        }
    };
    const state::Registry &R;
    state::Entity Object;
    std::vector<Drawn> Out{};
    std::vector<state::Entity> Walking{};

    bool SourceHidden(state::Entity e) const { return R.all_of<::Hidden>(e) || (R.BaseOf(e) != state::Null && R.all_of<::Hidden>(R.BaseOf(e))); }
    // Apply the world transform and propagate hidden state through Instance and graph placements within scope.
    void Entity(state::Entity e, state::Entity shown, const Scope &scope, const mat4 &world, bool hidden, uint32_t placement) {
        if (const auto *geometry = R.try_get<const ObjectGeometry>(shown)) Out.push_back({geometry->Entity, e, shown, world, hidden, placement});
        if (const auto *instance = R.try_get<const Instance>(e)) instance->ForEachPlacement([&](auto graph) { Subgraph(graph, scope, world, hidden, placement); });
        const auto *placements = PlacementsOf(R, shown);
        for (uint32_t i = 0; placements && i < placements->Transforms.size(); ++i) {
            const auto frame = world * ToMatrix(placements->Transforms[i]);
            const auto at = e == Object ? i : placement;
            const auto placed = e == Object ? Scope{scope.Placed, i, InvalidOffset}.Below(e, OwnPlacement) : Scope{scope.Placed, scope.Placement, scope.Placed ? scope.Placed->Nodes[scope.Node].Placer : InvalidOffset}.Below(e, i);
            if (placements->Subgraph != state::Null) Subgraph(placements->Subgraph, placed, frame, hidden, at);
            else Out.push_back({placements->MeshEntity, e, shown, frame, hidden, at});
        }
    }
    void Subgraph(state::Entity subgraph, const Scope &scope, const mat4 &frame, bool placed_hidden, uint32_t placement) {
        if (!R.valid(subgraph) || !R.all_of<graph::SubgraphItems>(subgraph) || std::ranges::contains(Walking, subgraph)) return;
        Walking.push_back(subgraph);
        const auto members = SubgraphClosure(R, subgraph);
        for (const auto m : members) {
            if (!std::ranges::binary_search(members, ParentOrNull(R, m))) Member(m, members, scope, frame, placed_hidden, placement);
        }
        Walking.pop_back();
    }
    void Member(state::Entity m, std::span<const state::Entity> members, const Scope &scope, const mat4 &parent, bool placed_hidden, uint32_t placement) {
        const auto node = scope.Below(m);
        const auto *block = node.Placed ? &R.BlockAt(node.Placed->First) : nullptr;
        const auto shown = block ? R.BlockEntity(*block, node.Node, node.Placement) : m;
        const auto local = LocalAffine(R, shown);
        const auto world = local ? (R.all_of<ResetTransform>(shown) ? I4 : parent) * ToMatrix(*local) : parent;
        Entity(m, shown, node, world, placed_hidden || SourceHidden(shown), placement);
        for (const auto child : Children{&R, m}) {
            if (std::ranges::binary_search(members, child)) Member(child, members, scope, world, placed_hidden, placement);
        }
    }
};

// Compare slots with NaiveExpansion and verify ownership, contiguous placement order, reverse base references and per-mesh counts.
// Selection and activity belong to objects or placement indices, never to placed entities.
// Check one draw per slot in descending object, placement and node order for blocks, then descending ID for document entities.
inline void CheckInstances(Fixture &f) {
    const auto &r = f.R;
    const auto &buffers = r.Resources.get<const GpuBuffers>();
    const auto records = buffers.Instances.RecordBuffer.GetSpan<InstanceRecord>();
    const auto transforms = buffers.Instances.TransformBuffer.GetSpan<Affine>();
    const auto &owners = buffers.Instances.Owners;
    const auto fail = [&](state::Entity e, std::string_view what) {
        std::println("object {} at node {}: {}", state::Index(e), f.P->History.Present.value(), what);
        boost::ut::expect(false);
    };
    for (const auto e : r.view<const Selected>()) {
        if (state::IsDerived(e)) fail(e, "a placed entity is selected");
    }
    for (const auto e : r.view<const Active>()) {
        if (state::IsDerived(e)) fail(e, "a placed entity is active");
    }
    struct Drawer {
        state::Entity Entity, Mesh, Source;
    };
    std::vector<Drawer> drawers;
    for (const auto [e, geometry] : r.view<const ObjectGeometry>(state::Documents).each()) drawers.push_back({e, geometry.Entity, e});
    size_t places = 0;
    for (const auto &block : r.Blocks) {
        const auto *placed = r.try_get<const PlacedEntities>(block.Owner);
        if (!placed || placed->First != block.First) {
            fail(block.Owner, "holds no block at its first slot");
            continue;
        }
        for (uint32_t k = 0; k < placed->Nodes.size(); ++k) {
            const auto &node = placed->Nodes[k];
            if (block.Bases[k] != state::Null) {
                ++places;
                const auto *held = r.Places.at<const std::vector<state::Place>>(block.Bases[k]);
                if (!held || !std::ranges::contains(*held, state::Place{block.First, k})) fail(block.Owner, "a base lists no place of its node");
            }
            const auto first = r.BlockEntity(block, k, 0);
            const auto *geometry = r.try_get<const ObjectGeometry>(first);
            if (node.At == InvalidOffset && node.MeshEntity != (geometry ? geometry->Entity : state::Null)) fail(block.Owner, "a node draws other than its entities' geometry");
            if (node.MeshEntity == state::Null) continue;
            const auto *run = r.try_get<const RenderInstance>(first);
            for (uint32_t p = 0; p < block.Count; ++p) {
                const auto e = r.BlockEntity(block, k, p);
                const auto *render = r.try_get<const RenderInstance>(e);
                if (!run || !render || render->BufferIndex != run->BufferIndex + p) fail(block.Owner, "a drawing node's entities hold no run of slots in placement order");
                drawers.push_back({e, node.MeshEntity, node.At == InvalidOffset ? node.Source : block.Owner});
            }
        }
    }
    size_t listed_places = 0;
    for (uint32_t page = 0; page < r.Places.pages(); ++page) {
        for (auto mask = r.Places.mask(page); mask; mask &= mask - 1u) listed_places += r.Places.at<const std::vector<state::Place>>(r.Places.entity(page, uint32_t(std::countr_zero(mask))))->size();
    }
    if (listed_places != places) fail(state::Document, "the bases list places of no block");
    boost::ut::expect(r.view<const RenderInstance>().size() == drawers.size()) << "render instances";
    // Check only visibility for bones and their parts because the bone display pass sets their other states and transforms.
    struct Drawn {
        state::Entity Mesh;
        std::vector<uint8_t> States;
        mat4 World;
    };
    std::map<state::Entity, std::vector<Drawn>> actual, expected;
    std::vector<state::Entity> scenes;
    for (const auto scene : r.view<const SceneBuffers>()) scenes.push_back(scene);
    const auto bone = [&](state::Entity source) { return r.any_of<BoneIndex, BoneSubPartOf>(source); };
    // Attribute placed slots to the block owner.
    const auto object_of = [&](state::Entity e) {
        const auto at = PlacedAtOf(r, e);
        return at ? at->Owner : e;
    };
    std::map<state::Entity, uint32_t> counts;
    std::vector<uint32_t> live;
    for (const auto &[e, mesh, source] : drawers) {
        const auto *render = r.try_get<const RenderInstance>(e);
        const auto *models = r.try_get<const ModelsBuffer>(mesh);
        const auto slot = render ? render->BufferIndex : UINT32_MAX;
        if (!render || render->Entity != mesh || !models || slot < models->InstanceRange.Offset || slot >= models->InstanceRange.Offset + models->InstanceCount || owners[slot] != e || records[slot].ObjectId != ObjectId(object_of(e))) {
            fail(e, "not placed in its mesh's instance range");
            continue;
        }
        ++counts[mesh];
        live.push_back(slot);
        const uint8_t kept = bone(source) ? InstanceStateHidden : 0xffu;
        auto states = scenes | std::views::transform([&](state::Entity scene) { return uint8_t(r.get<const SceneBuffers>(scene).States.GetSpan<uint8_t>()[slot] & kept); }) | std::ranges::to<std::vector>();
        actual[object_of(e)].push_back({mesh, std::move(states), bone(source) ? mat4{1.f} : ToMatrix(transforms[slot])});
    }
    std::vector<state::Entity> objects{std::from_range, r.view<const ObjectKind>(state::Documents)};
    objects.append_range(r.view<const ObjectGeometry>(state::Documents));
    SortUnique(objects);
    for (const auto e : objects) {
        NaiveExpansion expansion{r, e};
        const auto *world = WorldTransformOf(r, e);
        expansion.Entity(e, e, {r.try_get<const PlacedEntities>(e)}, world ? ToMatrix(*world) : mat4{1.f}, expansion.SourceHidden(e), InvalidOffset);
        const auto *placements = r.try_get<const PlacementSelection>(e);
        for (const auto &drawn : expansion.Out) {
            const bool bone_part = bone(drawn.Source);
            const bool selected = !bone_part && (r.all_of<Selected>(e) || (placements && placements->Placements.contains(drawn.Placement)));
            const bool active = !bone_part && (r.all_of<Active>(e) || (placements && drawn.Placement != InvalidOffset && placements->Active == drawn.Placement));
            const auto bits = uint8_t((selected ? ElementStateSelected : 0) | (active ? ElementStateActive : 0) | (drawn.Hidden ? InstanceStateHidden : 0));
            auto states = scenes | std::views::transform([&](state::Entity scene) { return uint8_t(bits | (InScene(r, e, scene) && !r.get<const SceneBuffers>(scene).Filtered(r, drawn.Shown) ? 0u : InstanceStateHidden)); }) | std::ranges::to<std::vector>();
            expected[e].push_back({drawn.Mesh, std::move(states), bone_part ? mat4{1.f} : drawn.World});
        }
    }
    // Match unused entries by mesh and state within transform tolerance, narrowing the search by x translation.
    const auto near = [](float a, float b) { return std::abs(a - b) <= 1e-3f * std::max({1.f, std::abs(a), std::abs(b)}); };
    for (auto &[object, wanted] : expected) {
        auto &drawn = actual[object];
        std::ranges::sort(wanted, {}, [](const Drawn &d) { return d.World[3][0]; });
        std::vector<uint8_t> matched(wanted.size(), 0u);
        uint32_t unmatched = 0;
        for (const auto &d : drawn) {
            const auto x = d.World[3][0], tolerance = 1e-3f * std::max(1.f, std::abs(x));
            bool found = false;
            for (auto it = std::ranges::lower_bound(wanted, x - tolerance, {}, [](const Drawn &w) { return w.World[3][0]; }); !found && it != wanted.end() && it->World[3][0] <= x + tolerance; ++it) {
                auto &taken = matched[size_t(it - wanted.begin())];
                found = !taken && it->Mesh == d.Mesh && it->States == d.States && std::ranges::all_of(std::views::iota(0, 16), [&](int k) { return near(it->World[k / 4][k % 4], d.World[k / 4][k % 4]); });
                if (found) taken = 1u;
            }
            unmatched += found ? 0u : 1u;
        }
        if (unmatched > 0u || drawn.size() != wanted.size()) fail(object, std::format("draws {} slots where its expansion draws {}, {} unmatched", drawn.size(), wanted.size(), unmatched));
    }
    for (const auto &[object, drawn] : actual) {
        if (!expected.contains(object)) fail(object, "draws slots outside any expansion");
    }
    uint32_t count = 0;
    for (const auto [mesh, models] : r.view<const ModelsBuffer>().each()) {
        if (const auto it = counts.find(mesh); models.InstanceCount != (it != counts.end() ? it->second : 0u)) fail(mesh, "instance count");
        count += models.InstanceCount;
    }
    const auto order = buffers.GpuInstanceSlots.GetSpan<uint32_t>();
    auto listed = order | std::ranges::to<std::vector>();
    std::ranges::sort(listed);
    std::ranges::sort(live);
    const auto key = [&](uint32_t slot) {
        const auto at = PlacedAtOf(r, owners[slot]);
        return at ? std::tuple{1u, ObjectId(at->Owner), at->Placement, at->Node} : std::tuple{0u, ObjectId(owners[slot]), 0u, 0u};
    };
    boost::ut::expect(order.size() == count && listed == live && std::ranges::is_sorted(order, std::ranges::greater_equal{}, key) && std::ranges::adjacent_find(order, {}, key) == order.end()) << "drawing order";
}

// Compare document and mesh records at every node.
// Compare workspace and viewport only at the current node because navigation preserves the view.
struct Live {
    std::vector<std::byte> Image, Document, Workspace, Actions;
    std::map<state::Entity, Shape> Outputs;
    // Process frame updates even under --no-render.
    static std::vector<std::byte> Frame(Fixture &f) {
        if (Render) return f.Image();
        f.P->Settle();
        return {};
    }
    explicit Live(Fixture &f)
        : Image(Frame(f)), Document(f.P->History.MaterializeLive()), Workspace(snapshot::SerializeWorkspace(f.R)),
          Actions(std::from_range, f.P->History.ActionsOf(f.P->History.Nodes[*f.P->History.Present])), Outputs(DrawnShapes(f)) {
        CheckRecords(f, Render);
    }
    static std::map<state::Entity, uint32_t> DrawnRecords(const Fixture &f) {
        std::map<state::Entity, uint32_t> records;
        for (const auto e : f.R.view<const EvaluatedMesh>()) records.emplace(e, *DrawnStoreId(f.R, e));
        for (const auto e : f.R.view<const MeshHandle>()) records.emplace(e, *DrawnStoreId(f.R, e));
        return records;
    }
    static std::map<state::Entity, Shape> DrawnShapes(Fixture &f) {
        std::map<state::Entity, Shape> shapes;
        for (const auto [e, id] : DrawnRecords(f)) shapes.emplace(e, Describe(f.Store(), id));
        return shapes;
    }
    // Check tessellation, display layouts, instance slots and Edit mode selection against the mesh elements.
    // After rendering outside Edit mode, compare skinning without morphs to weighted joint transforms of rest vertices.
    static void CheckRecords(Fixture &f, bool framed) {
        const auto &meshes = f.Store();
        const auto drawn = DrawnRecords(f) | std::views::values | std::ranges::to<std::set>();
        for (const auto id : drawn) {
            const Mesh mesh{meshes, id};
            test::ExpectPolygonTessellation(meshes, mesh);
            if (Render && meshes.Get(id).RenderTopologies) test::ExpectRenderedGeometry(meshes, mesh);
        }
        CheckLayout(f);
        CheckInstances(f);
        CheckOpValues(f);
        const bool edit = f.R.get<const Interaction>(state::Document).Mode == InteractionMode::Edit;
        if (framed && !edit) {
            const auto &buffers = f.R.Resources.get<const GpuBuffers>();
            const auto instances = buffers.Instances.RecordBuffer.GetSpan<InstanceRecord>();
            const auto matrices = buffers.ArmatureDeformBuffer.Buffer.GetSpan<mat4>();
            for (const auto [entity, models] : f.R.view<const ModelsBuffer>().each()) {
                const auto *record = TryRecordOf(f.R, entity);
                if (!record || !record->SkinGroups || record->MorphTargetCount) continue;
                // Subdivision skins the cage before refining. Per-vertex LBS only applies to ordinary polygon results.
                SurfacePose surface;
                if (SurfacePoseOf(f.R, entity, surface)) continue;
                const Mesh mesh{meshes, record->StoreId};
                for (const auto &instance : instances.subspan(models.InstanceRange.Offset, models.InstanceCount)) {
                    const auto root = instance.FirstPosition;
                    if ((instance.ArmatureDeformOffset & DualQuaternionBit) || root == InvalidOffset) continue;
                    for (const auto v : mesh.vertices()) {
                        const auto position = test::Position(mesh, v);
                        vec3 expected{0};
                        for (uint32_t g = 0; g < record->SkinGroups; ++g) {
                            const auto &deform = meshes.Arenas().Skin.Get(record->Skin, *v, g, record->SkinGroups);
                            for (uint32_t k = 0; k < 4; ++k) {
                                const auto &m = matrices[instance.ArmatureDeformOffset + deform.Joints[k]];
                                expected += deform.Weights[k] * vec3{m[0] * position.x + m[1] * position.y + m[2] * position.z + m[3]};
                            }
                        }
                        const auto actual = buffers.PosedPositions.Buffer.GetSpan<vec3>()[root + *v];
                        boost::ut::expect(numeric::Length(actual - expected) <= 1e-4f * std::max(1.f, numeric::Length(expected)));
                    }
                }
            }
        }
        if (!edit) return;
        const auto mode = f.R.get<const EditMode>(state::Document).Value;
        const auto *task = f.R.try_get<const graph::SelectionEditing>(state::Document);
        for (const auto [e, geometry] : f.R.view<const Selected, const ObjectGeometry>().each()) {
            const auto id = DrawnStoreId(f.R, geometry.Entity);
            if (!id) continue;
            test::ExpectSelectionIndex(meshes, *id);
            // A node's selection edit leaves the other meshes in their element mode.
            if (mode == Element::None || (task && task->Mesh != geometry.Entity)) continue;
            const bool selectable = Mesh{meshes, *id}.ElementCount(mode) > 0u && meshes.Get(*id).Grids.empty();
            boost::ut::expect(!selectable || GetElementSelectionSummary(f.R, geometry.Entity, mode)) << "a selected mesh lacks a selection in the element mode";
        }
    }
    void Check(Fixture &f, bool present) const {
        if (present) {
            const auto image = Frame(f);
            if (Render && !RayTracingActive(f.R.get<const Viewport>(FirstViewport(f.R)))) boost::ut::expect(image == Image);
        }
        boost::ut::expect(f.P->History.MaterializeLive() == Document);
        if (present) boost::ut::expect(snapshot::SerializeWorkspace(f.R) == Workspace);
        boost::ut::expect(DrawnShapes(f) == Outputs);
        CheckRecords(f, present && Render);
        f.Audit();
    }
};

// Apply a stored workspace as the app does, which enters the acting scene in the next frame.
inline void ApplyLiveWorkspace(Fixture &f, std::span<const std::byte> workspace) {
    snapshot::ApplyWorkspace(f.R, workspace);
    f.P->Frame();
}

// Require cached and cold restores to reuse graph results.
// Check replay and reopening of action archives and saved projects with the workspace applied.
// Compare document and evaluation count after replay from the parent, cold open and history clearing.
inline void CheckHistory(Fixture &f, Fixture &other, const std::map<uint32_t, Live> &nodes, const std::set<uint32_t> &direct, const TestDir &dir) {
    using boost::ut::expect;
    auto &p = *f.P;
    const auto present = p.History.Present.value();
    for (const auto &[node, live] : nodes) {
        const auto cooks = Cooks(f.R);
        p.Navigate(node);
        expect(Cooks(f.R) == cooks);
        live.Check(f, node == present);
        if (!direct.contains(node)) f.ValidateReplay();
    }
    const auto cap = std::exchange(p.MemoryCap, 0);
    for (const auto &[node, live] : nodes) {
        p.Navigate(node);
        live.Check(f, node == present);
    }
    p.MemoryCap = cap;
    p.Navigate(present);
    const auto &live = nodes.at(present);
    if (direct.empty()) {
        expect(p.Replay());
        live.Check(f, true);
        const TestDir archives{(dir.Path.string() + "-archive").c_str()}, opened{(dir.Path.string() + "-opened").c_str()};
        const auto archive = archives.Path / "Scene.actions";
        expect(p.SaveArchive(archive, project::ArchiveForm::Actions, live.Workspace));
        expect(ReadArchiveMetadata(archive).value() == live.Workspace);
        expect(Decompress(archive, opened.Path));
        expect(other.P->Open(opened));
        expect(other.P->History.Present == present);
        ApplyLiveWorkspace(other, live.Workspace);
        for (const auto &[node, node_live] : nodes) {
            other.P->Navigate(node);
            node_live.Check(other, node == present);
        }
    }
    const auto parent = p.History.Nodes[present].Parent;
    const bool replays = parent && !direct.contains(present);
    const auto actions = p.History.ActionsOf(p.History.Nodes[present]) | std::ranges::to<std::vector>();
    const auto workspaces = p.History.WorkspacesOf(p.History.Nodes[present]) | std::ranges::to<std::vector>();
    uint64_t replay_cooks = 0u;
    if (replays) {
        p.Navigate(*parent);
        const auto cooks = Cooks(f.R);
        expect(p.History.Callbacks.Replay(p.History, actions, workspaces).has_value());
        replay_cooks = Cooks(f.R) - cooks;
        p.Navigate(present);
    }
    const TestDir projects{(dir.Path.string() + "-saved").c_str()};
    const auto saved = projects.Path / "Scene";
    const auto bytes = workspace::Serialize(workspace::Capture(f.R, f.R.Resources.emplace<PanelsState>()));
    expect(p.SaveAs(saved, bytes));
    expect(p.Close());
    expect(other.P->Open(saved / "working", saved / "Saved.project"));
    expect(other.P->History.Present == present);
    expect(other.P->RestoredWorkspace == bytes);
    ApplyLiveWorkspace(other, live.Workspace);
    live.Check(other, true);
    if (!replays) return;
    for (const bool clear : {false, true}) {
        other.P->Navigate(*parent);
        if (clear) expect(other.P->ClearHistory());
        const auto cooks = Cooks(other.R);
        expect(other.P->History.Callbacks.Replay(other.P->History, actions, workspaces).has_value());
        expect(other.P->History.MaterializeLive() == live.Document);
        expect(Cooks(other.R) - cooks == replay_cooks);
        other.Audit();
    }
}

// Include item titles, socket labels and incoming connections for every document, scene and subgraph page.
inline std::string GraphPages(const state::Registry &r) {
    std::vector<state::Entity> graphs{state::Document};
    graphs.append_range(SortedEntities(r.view<const Scene>()));
    graphs.append_range(SortedEntities(r.view<const graph::SubgraphItems>()));
    std::string text;
    for (const auto graph : graphs) {
        const auto view = graph::ProjectItemGraph(r, graph);
        text += std::format("page {}\n", state::Integral(graph));
        for (uint32_t n = 0; n < view.Nodes.size(); ++n) {
            const auto item = view.Nodes[n].Item;
            text += std::format("{} {}\n", state::Integral(item), view.Nodes[n].Title);
            for (auto s = view.SocketFirst[n]; s < view.SocketFirst[n + 1]; ++s) text += std::format(" {}\n", view.Labels[s]);
            for (auto i = view.InputFirst[n]; i < view.InputFirst[n + 1]; ++i) text += std::format(" < {} {}\n", view.Wires[i].FromNode, view.Wires[i].FromSocket);
        }
    }
    return text;
}

// Record each checked history node in f and validate the history independently in other.
template<typename F> void Scenario(F &f, Fixture &other, std::string name, auto &&script) {
    boost::ut::test(name) = [&] {
        const TestDir dir{std::format("/tmp/mesheditor-scratch/{}", name).c_str()};
        f.Begin(dir.Path);
        std::map<uint32_t, Live> nodes;
        std::set<uint32_t> direct;
        uint32_t last = 0;
        std::string pages;
        uint64_t revision = 0;
        f.Step = [&](bool replays) {
            if constexpr (requires { f.CheckStep(); }) f.CheckStep();
            // Check stored nodes against their entities and require a revision increase on page changes.
            boost::ut::expect(graph::NodesSettled(f.R)) << name << "stores a stale node";
            boost::ut::expect(BlocksSettled(f.R)) << name << "has a block that differs from what its object places";
            const auto revised = f.R.Resources.template get<const graph::GraphChanges>().Revision;
            auto shown = GraphPages(f.R);
            boost::ut::expect(shown == pages || revised != revision) << name << "changed a page at one revision";
            pages = std::move(shown);
            revision = revised;
            const auto previous = std::exchange(last, f.P->History.Present.value());
            // A node holds one document until its actions are recorded again in place, which happens only while it is present.
            // Navigation preserves the live workspace.
            Live now{f};
            if (const auto old = nodes.find(last); old != nodes.end() && (last != previous || old->second.Actions == now.Actions)) {
                boost::ut::expect(old->second.Document == now.Document) << name << "changed the document of" << last;
                boost::ut::expect(old->second.Outputs == now.Outputs) << name << "changed geometry on return to" << last;
                if (old->second.Workspace == now.Workspace && Render && !RayTracingActive(f.R.template get<const Viewport>(FirstViewport(f.R))))
                    boost::ut::expect(old->second.Image == now.Image) << name << "changed raster on return to" << last;
            }
            nodes.insert_or_assign(last, std::move(now));
            // Direct commits prevent full replay of subsequent nodes because they lack reproducing actions.
            if (!replays) direct.insert(last);
        };
        script(f);
        f.Step = {};
        if constexpr (requires { f.CheckEnd(); }) {
            if (!f.EveryStep) f.CheckEnd();
        }
        // Return to the last checked node after unrecorded operations such as releasing a reference.
        f.P->Navigate(last);
        CheckHistory(f, other, nodes, direct, dir);
    };
}
