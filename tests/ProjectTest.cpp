#include "Paths.h"
#include "ProjectFixture.h"
#include "RunSuites.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "armature/Armature.h"
#include "gltf/GltfScene.h"
#include "graph/GeometryCache.h"
#include "image/ImageEncode.h"
#include "materialx/Library.h"
#include "mesh/Neighborhood.h"
#include "project/Assets.h"
#include "render/GpuBufferOps.h"
#include "render/MaterialComponents.h"
#include "selection/SelectionState.h"
#include "usd/SceneExport.h"
#include "viewport/FrameState.h"
#include "viewport/ViewCameraOps.h"

using boost::ut::expect;

void TestRayTracing();
// Generate native documents for script/BenchmarkRayTracing.
void WriteRayTracingBenchmarks(const std::filesystem::path &dir);

namespace {
void WriteFile(const std::filesystem::path &path, std::string_view text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream{path, std::ios::binary} << text;
}

void WriteTriangle(const std::filesystem::path &path, float x) {
    const std::array<vec3, 3> positions{vec3{0, 0, 0}, vec3{x, 0, 0}, vec3{0, 1, 0}};
    WriteFile(path, {reinterpret_cast<const char *>(positions.data()), sizeof(positions)});
}

void UnkeyedPoseAuthoring(Fixture &f) {
    auto &r = f.R;
    const auto cube = f.AddCube();
    const auto viewport = FirstViewport(r);
    f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::MaterialPreview});
    f.Do(action::animation::AddAnimation{"Translation"});
    f.Do(action::timeline::SetFrame{1});
    f.Do(action::animation::InsertKey{{cube, animation::Target<&Transform::P>()}});
    f.Do(action::timeline::SetFrame{25});
    f.Do(action::UpdateOf<&PosedLocal::Value, &Transform::P>(cube, vec3{2, 0, 0}));
    expect(WorldTransformOf(r, cube)->P == vec3{2, 0, 0});
    expect(r.get<const Transform>(cube).P == vec3{});
    using Edit = action::view::EditOp;
    const auto original = f.P->History.Present;
    f.Do(Edit{cube, 0, Edit::Pivot});
    expect(r.all_of<Transform, TransformStack, UnkeyedPose>(cube));
    f.Do(Edit{cube, 0, Edit::RemovePair});
    expect(f.P->History.Present == original);
    const auto edited_image = f.Image();
    for (const auto method : {MotionBlurMethod::Fast, MotionBlurMethod::FullSampling}) {
        f.Do(action::UpdateOf<&ViewportDisplay::MotionBlur>(viewport, std::optional{MotionBlur{.Shutter = 2.f, .Steps = 4, .Method = method}}));
        const auto document = f.P->History.MaterializeLive();
        r.Resources.get<FrameState>().Capturing = true;
        RequestFrame(r, viewport);
        f.Image();
        r.Resources.get<FrameState>().Capturing = false;
        expect(r.get<const Viewport>(viewport).RecordedPhase == (method == MotionBlurMethod::Fast ? RenderPhase::BlurFast : RenderPhase::BlurAccumulate));
        expect(f.P->History.MaterializeLive() == document);
        expect(WorldTransformOf(r, cube)->P == vec3{2, 0, 0});
        expect(r.all_of<UnkeyedPose>(cube));
    }
    f.Do(action::UpdateOf<&ViewportDisplay::MotionBlur>(viewport, std::optional<MotionBlur>{}));
    f.Do(action::timeline::SetFrame{13});
    expect(WorldTransformOf(r, cube)->P == vec3{});
    expect(!r.all_of<UnkeyedPose>(cube));
    f.Undo();
    expect(WorldTransformOf(r, cube)->P == vec3{2, 0, 0});
    expect(f.Image() == edited_image);
    f.Do(action::UpdateOf<&PosedLocal::Value, &Transform::S>(cube, vec3{1.5f}));
    expect(r.get<const Transform>(cube).S == vec3{1.5f});
    expect(WorldTransformOf(r, cube)->P == vec3{2, 0, 0});
    f.Do(action::animation::InsertKey{{cube, animation::Target<&Transform::P>()}});
    f.Do(action::timeline::SetFrame{13});
    expect(std::abs(WorldTransformOf(r, cube)->P.x - 1.f) < 1e-5f);
    expect(!r.all_of<UnkeyedPose>(cube));
    f.Do(action::UpdateOf<&Animations::Record>(state::Document, true));
    f.Do(action::UpdateOf<&PosedLocal::Value, &Transform::P>(cube, vec3{1.25f, 0, 0}));
    expect(WorldTransformOf(r, cube)->P == vec3{1.25f, 0, 0});
    f.Do(action::animation::AddAnimation{"Other"});
    expect(WorldTransformOf(r, cube)->P == vec3{});
    f.Undo();
    expect(WorldTransformOf(r, cube)->P == vec3{1.25f, 0, 0});

    f.Do(action::UpdateOf<&Animations::Record>(state::Document, false));
    f.Do(action::timeline::SetFrame{1});
    f.Do(action::UpdateOf<&PosedLocal::Value, &Transform::S>(cube, vec3{1.f}));
    f.Do(action::animation::InsertKey{{cube, animation::Target<&Transform::S>()}});
    f.Do(action::timeline::SetFrame{25});
    f.Do(action::UpdateOf<&PosedLocal::Value, &Transform::S>(cube, vec3{3.f}));
    f.Do(action::animation::InsertKey{{cube, animation::Target<&Transform::S>()}});
    f.Do(action::timeline::SetFrame{13});
    f.Do(action::UpdateOf<&PosedLocal::Value, &Transform::P>(cube, vec3{1.5f, 0, 0}));
    const auto document = f.P->History.MaterializeLive();
    for (const float frame : {6.5f, 19.5f}) {
        r.edit<PlaybackFrame>(state::Document).Value = frame;
        ProcessComponentEvents(r, EventPass::Sample);
        expect(WorldTransformOf(r, cube)->P == vec3{1.5f, 0, 0});
        expect(std::abs(AxisScale(*WorldTransformOf(r, cube)).x - (1.f + (frame - 1.f) / 12.f)) < 1e-5f);
        expect(f.P->History.MaterializeLive() == document);
    }
    ProcessComponentEvents(r, EventPass::Render);
    expect(std::abs(AxisScale(*WorldTransformOf(r, cube)).x - 2.f) < 1e-5f);
    f.Do(action::UpdateOf<&PosedLocal::Value, &Transform::S>(cube, vec3{2.5f}));
    const auto combined_image = f.Image();
    f.Do(action::object::Delete{});
    expect(!r.valid(cube));
    f.Undo();
    expect(WorldTransformOf(r, cube)->P == vec3{1.5f, 0, 0});
    expect(AxisScale(*WorldTransformOf(r, cube)) == vec3{2.5f});
    expect(f.Image() == combined_image);
}

void RenderInstanceDerivation(Fixture &f) {
    auto &r = f.R;
    const auto entity = f.AddCube();
    const auto slot = [&] { return r.get<const RenderInstance>(entity).BufferIndex; };
    const auto placed = slot();
    f.Do(action::object::SetVisible{false});
    expect(slot() == placed);
    f.Do(action::object::SetVisible{true});
    expect(slot() == placed);
    f.Do(action::object::SetVisible{false});
    f.Undo();
    f.Redo();
    expect(slot() == placed);
    const auto duplicate = f.Add(action::object::Duplicate{});
    expect(r.all_of<Hidden>(duplicate));
    f.Do(action::object::SetVisible{true});
    const auto other_mesh = r.get<const ObjectGeometry>(f.AddCube()).Entity;
    r.replace<ObjectGeometry>(duplicate, other_mesh);
    f.Commit("Retarget duplicate");
}

void HiddenObjectEscapesPick(Fixture &f) {
    auto &r = f.R;
    const auto cube = f.AddCube();
    const auto viewport = FirstViewport(r);
    f.Image();
    const auto boxed = RunBoxSelect(r, viewport, {uvec2{24, 24}, uvec2{40, 40}});
    f.Do(action::selection::DeselectAll{});
    SyncViewportRenderResources(r, viewport, {96, 80});
    f.Do(action::selection::ApplyBoxSelect{{vec2{.375f}, vec2{.625f}}, false});
    expect(std::ranges::equal(r.view<const Selected>(), boxed));
    const auto pick = [&] { f.Do(action::selection::Pick{false, PickObject(r, viewport, {32, 32})}); };
    f.Do(action::selection::DeselectAll{});
    pick();
    expect(r.all_of<Selected>(cube));
    f.Do(action::object::SetVisible{false});
    f.Do(action::selection::DeselectAll{});
    pick();
    expect(r.view<const Selected>().empty());
}

void ExtrudedClosedRegionVisibility(Fixture &f) {
    auto &r = f.R;
    const auto cube = f.AddCube(), viewport = FirstViewport(r);
    f.Do(action::UpdateOf<&ViewportDisplay::ShowOverlays>(viewport, false));
    const std::array directions{vec3{1, .2f, .3f}, vec3{-1, .2f, .3f}, vec3{.2f, 1, .3f}, vec3{.2f, -1, .3f}, vec3{.2f, .3f, 1}, vec3{.2f, .3f, -1}};
    const auto image = [&](vec3 direction) {
        r.patch<ViewCameraState>(viewport, [&](auto &v) { v.Active = ViewCamera{8.f * Normalize(direction), vec3{}, v.Active.Data}; });
        return f.Image();
    };
    const std::array modes{ViewportShadingMode::Solid, ViewportShadingMode::MaterialPreview, ViewportShadingMode::Rendered};
    std::array<std::array<std::vector<std::byte>, directions.size()>, modes.size()> before;
    for (size_t mode = 0; mode < modes.size(); ++mode) {
        f.Do(action::view::SetViewportShading{viewport, modes[mode]});
        for (size_t i = 0; i < directions.size(); ++i) before[mode][i] = image(directions[i]);
    }
    f.EnterEdit(Element::Face);
    f.Do(action::selection::SelectAll{});
    f.Stage(action::mesh::Extrude{});
    f.Stage(action::view::TransformElements{{.P = {50, 50, 50}}});
    f.CommitGesture();
    expect(GetMesh(r, cube).FaceCount() == 12u);
    for (size_t mode = 0; mode < modes.size(); ++mode) {
        f.Do(action::view::SetViewportShading{viewport, modes[mode]});
        f.Do(action::view::SetInteractionMode{InteractionMode::Object});
        for (size_t i = 0; i < directions.size(); ++i) expect(image(directions[i]) == before[mode][i]);
        f.Do(action::view::SetInteractionMode{InteractionMode::Edit});
        for (const auto direction : directions) {
            image(direction);
            const auto hit = RunEditElementPick(r, viewport, Element::Face, {32, 32});
            expect(hit.has_value());
            if (!hit) continue;
            expect(Dot(test::Centroid(GetMesh(r, cube), he::FH{hit->Handle}), direction) > 0.f);
        }
    }
    f.Do(action::view::SetInteractionMode{InteractionMode::Object});
}

// Reopening allocates sampler slots for viewport targets before textures.
void TexturesReopenWithTwoViewports(Fixture &f) {
    auto &r = f.R;
    f.Do(action::io::LoadGltf{std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "external/glTF-Sample-Assets/Models/BoxTextured/glTF/BoxTextured.gltf"});
    f.Do(action::view::AddViewport{});
    const auto viewport = FirstViewport(r);
    f.Do(action::UpdateOf<&ViewportDisplay::ShowOverlays>(viewport, false));
    r.patch<ViewCameraState>(viewport, [](auto &v) { v.Active = ViewCamera{vec3{1, 1, 1.5f}, vec3{}, v.Active.Data}; });
    f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::MaterialPreview});
}

// Use each scene's image light or the empty world for scenes without one.
void SceneImageLights(Fixture &f, std::string_view fixture, std::array<std::string_view, 2> worlds) {
    auto &r = f.R;
    f.Do(action::io::LoadGltf{std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "tests/fixtures" / fixture / std::format("{}.gltf", fixture)});
    const auto viewport = FirstViewport(r);
    f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::Rendered});
    // Fill the frame with the floor to isolate each scene's lighting.
    f.Do(action::UpdateOf<&ViewportDisplay::ShowOverlays>(viewport, false));
    r.patch<ViewCameraState>(viewport, [](auto &v) { v.Active = ViewCamera{vec3{0, 1, .5f}, vec3{}, v.Active.Data}; });
    std::array<std::vector<std::byte>, 2> images;
    for (const auto scene : SortedEntities(r.view<const Scene>())) {
        const auto index = r.get<const SourceIndex>(scene).Value;
        f.Do(action::view::SetViewportScene{viewport, scene});
        images[index] = f.Image();
        expect(SceneWorld(r.Resources.get<const EnvironmentStore>(), r.try_get<const ImageLight>(scene)).Name == worlds[index]) << fixture << "scene" << index;
    }
    expect(images[0] != images[1]) << fixture;
}

void ImageFormats(Fixture &f) {
    auto &r = f.R;
    const auto dir = std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "tests/fixtures/ImageFormats";
    // Reference each image as a normal map to trigger upload.
    f.Do(action::object::AddMaterial{});
    const auto material = FindActiveNode(r);
    const auto uploaded = [&](state::Entity image) {
        f.Do(action::object::UpdateMaterial<uint32_t>{material, uint16_t(offsetof(PBRMaterial, NormalTexture) + offsetof(TextureInfo, Slot)), r.get<const Image>(image).Slot});
        auto *texture = TextureOf(r.Resources.get<const TextureStore>(), {image});
        const mtl::Extent2D extent{uint32_t(texture->width()), uint32_t(texture->height())};
        const auto region = MTL::Region::Make2D(0, 0, extent.Width, extent.Height);
        std::vector<float> values(size_t(extent.Width) * extent.Height * 4);
        if (texture->pixelFormat() == MTL::PixelFormatRGBA16Float) {
            std::vector<_Float16> halves(values.size());
            texture->getBytes(halves.data(), extent.Width * 4 * sizeof(_Float16), region, 0);
            std::ranges::copy(halves, values.begin());
        } else {
            std::vector<uint8_t> bytes(values.size());
            texture->getBytes(bytes.data(), extent.Width * 4, region, 0);
            std::ranges::transform(bytes, values.begin(), [](uint8_t b) { return b / 255.f; });
        }
        return std::pair{extent, std::move(values)};
    };
    std::optional<std::pair<mtl::Extent2D, std::vector<float>>> png;
    for (const auto *file : {"Picture.png", "Picture.exr", "Picture.avif", "Picture.hdr"}) {
        f.Do(action::object::AddImage{dir / file});
        const auto [extent, texels] = uploaded(FindActiveNode(r));
        if (!png) png.emplace(extent, texels);
        expect(extent == png->first) << file;
        // Radiance uses a shared exponent with eight truncated bits per color and implicit alpha one.
        const bool radiance = std::string_view{file} == "Picture.hdr";
        expect(texels.size() == png->second.size()) << file;
        for (size_t i = 0; i < texels.size() && i < png->second.size(); ++i) {
            expect(std::abs(texels[i] - (radiance && i % 4 == 3 ? 1.f : png->second[i])) <= (radiance ? 2.f : .5f) / 255) << file << i;
        }
    }

    f.Add(action::object::AddMeshPrimitive{primitive::UVSphere{}, std::make_unique<MeshObjectCreateInfo>()});
    const auto viewport = FirstViewport(r);
    f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::Rendered});
    f.Do(action::UpdateOf<&ViewportDisplay::ShowOverlays>(viewport, false));
    const auto scene = FrameScene(r);
    const auto unlit = f.Image();
    f.Do(action::scene::SetEnvironmentImage{scene, dir / "Equirectangular.exr"});
    expect(SceneWorld(r.Resources.get<const EnvironmentStore>(), r.try_get<const ImageLight>(scene)).Name == "Equirectangular.exr");
    expect(f.Image() != unlit);
}

// Drawing and object/face picking agree on visibility across viewport and material culling policies.
void ViewportBackfacePolicy(Fixture &f) {
    auto &r = f.R;
    f.Add(action::object::AddMeshPrimitive{primitive::Plane{}, std::make_unique<MeshObjectCreateInfo>()});
    const auto viewport = FirstViewport(r);
    f.Do(action::UpdateOf<&ViewportDisplay::ShowOverlays>(viewport, false));
    f.Do(action::UpdateOf<&ViewportDisplay::XRayWireframe>(viewport, false));
    r.patch<ViewCameraState>(viewport, [](auto &v) { v.Active = ViewCamera{vec3{0, -5, .1f}, vec3{}, v.Active.Data}; });
    f.Do(action::object::AddMaterial{0u});
    const auto material = SortedEntities(r.view<const Material>()).back();
    for (const auto mode : {ViewportShadingMode::Solid, ViewportShadingMode::Wireframe, ViewportShadingMode::MaterialPreview, ViewportShadingMode::Rendered}) {
        f.Do(action::view::SetViewportShading{viewport, mode});
        for (const bool cull : {false, true}) {
            f.Do(action::UpdateOf<&ViewportDisplay::BackfaceCulling>(viewport, cull));
            for (const auto double_sided : {0u, 1u}) {
                f.Do(action::object::UpdateMaterial<uint32_t>{material, offsetof(PBRMaterial, DoubleSided), double_sided});
                f.Do(action::view::SetInteractionMode{InteractionMode::Object});
                f.Do(action::object::SetVisible{false});
                const auto empty = f.Image();
                f.Do(action::object::SetVisible{true});
                const bool visible = mode == ViewportShadingMode::Wireframe || (mode == ViewportShadingMode::Solid ? !cull : double_sided != 0u);
                expect((f.Image() != empty) == visible);
                expect(PickObject(r, viewport, {32, 32}).has_value() == visible);
                f.Do(action::view::SetInteractionMode{InteractionMode::Edit});
                f.Image();
                expect(RunEditElementPick(r, viewport, Element::Face, {32, 32}).has_value() == visible);
            }
        }
    }
}

void ObjectHierarchy(Fixture &f) {
    auto &r = f.R;
    const auto a = f.AddEmpty("A"), b = f.AddEmpty("B"), c = f.AddEmpty("C");
    f.Do(action::object::SetParent{b, a});
    f.Do(action::object::SetParent{c, b});
    f.Do(action::selection::Select{c});
    f.Do(action::selection::ExtendActive{a});
    expect(r.get<const TransformRoots>(state::Document).Roots == std::vector{a});
    f.Do(action::view::TransformSelection{Transform{.P = {1, 0, 0}}});
    expect(std::abs(WorldTransformOf(r, a)->P.x - 1.f) < 1e-4f);
    expect(std::abs(WorldTransformOf(r, c)->P.x - 1.f) < 1e-4f);
}
// Preserve file order on load and append new and reparented objects after existing siblings.
// Name sorting applies Blender order per level without changing the document.
void SceneOrderRows(Fixture &f, const std::filesystem::path &file) {
    auto &r = f.R;
    const auto rows = [&] {
        auto &outliner = r.edit<OutlinerRows>(state::Document);
        for (const auto e : r.view<const SceneChildren>()) outliner.Open.insert(e);
        BuildOutlinerRows(r, outliner);
        return outliner.Rows | std::views::transform(&OutlinerRows::Row::Entity) | std::ranges::to<std::vector>();
    };
    const auto before = rows();
    f.Do(action::io::Load{file});
    const auto named = [&](std::string_view name) {
        for (const auto [e, n] : r.view<const Name>().each())
            if (n.Value == name) return e;
        return state::Null;
    };
    const auto zed = named("Zed"), group = named("Group"), item10 = named("item10"), item2 = named("Item2");
    std::map<state::Entity, std::vector<state::Entity>> below{{state::Null, {zed, group}}, {group, {item10, item2}}};
    const auto expect_rows = [&] {
        auto expected = before;
        const auto walk = [&](this const auto &self, state::Entity parent) -> void {
            for (const auto e : below[parent]) {
                expected.push_back(e);
                self(e);
            }
        };
        walk(state::Null);
        expect(rows() == expected) << file.string();
    };
    const auto move = [&](state::Entity e, state::Entity parent) {
        for (auto &[_, children] : below) std::erase(children, e);
        below[parent].push_back(e);
    };
    expect_rows();
    move(f.AddEmpty("Added"), state::Null);
    expect_rows();
    f.Do(action::selection::Select{item10});
    move(f.Add(action::object::Duplicate{}), group);
    expect_rows();
    f.Do(action::object::SetParent{zed, group});
    move(zed, group);
    expect_rows();
    f.Do(action::object::ClearParent{item10});
    move(item10, state::Null);
    expect_rows();
    const auto document = f.P->History.MaterializeLive();
    r.edit<OutlinerRows>(state::Document).Sort = OutlinerRows::SortKind::Alphabetical;
    const auto sorted = rows() | std::views::drop(before.size()) | std::views::transform([&](state::Entity e) { return GetName(r, e); }) | std::ranges::to<std::vector>();
    expect(sorted == std::vector<std::string>{"Added", "Group", "Item2", "item10_1", "Zed", "item10"}) << file.string();
    expect(f.P->History.MaterializeLive() == document);
    r.edit<OutlinerRows>(state::Document).Sort = OutlinerRows::SortKind::SceneOrder;
    expect_rows();
}

void InstanceLifecycleRendersBack(Fixture &f) {
    auto &r = f.R;
    const auto first = f.AddCube();
    f.Do(action::view::TransformSelection{Transform{.P = {-2, 0, 0}}});
    const auto linked = f.Add(action::object::DuplicateLinked{});
    f.Do(action::view::TransformSelection{Transform{.P = {2, 0, 0}}});
    expect(r.get<const ObjectGeometry>(linked).Entity == r.get<const ObjectGeometry>(first).Entity);
    const auto renders_back = [&](state::Entity e, auto a) {
        f.Do(action::selection::Select{e});
        const auto before = Render ? f.Image() : std::vector<std::byte>{};
        f.Do(std::move(a));
        f.Undo();
        if (Render) expect(f.Image() == before);
    };
    renders_back(first, action::object::SetVisible{false});
    renders_back(linked, action::object::Delete{});
}

// Require separate storage with equal hashes and shared Source states for unlinked duplicates.
void DuplicateDrawsAsItsSource(Fixture &f) {
    auto &r = f.R;
    const auto &meshes = r.Resources.get<const MeshStore>();
    const auto render_owner = [&](state::Entity e) -> const MeshStore::Record & {
        return meshes.Get(*DrawnStoreId(r, r.get<const ObjectGeometry>(e).Entity));
    };
    const auto duplicate = [&](state::Entity source) {
        f.Do(action::selection::Select{source});
        const auto copy = f.Add(action::object::Duplicate{});
        expect(render_owner(copy).StoreId != render_owner(source).StoreId);
        const auto states = [&](state::Entity object) {
            std::vector<graph::SourceState> found;
            for (const auto &node : r.get<const graph::CookPlan>(r.get<const ObjectGeometry>(object).Entity).Nodes) {
                if (const auto *source = r.try_get<const graph::SourceState>(node.Entity)) found.push_back(*source);
            }
            return found;
        };
        expect(states(copy) == states(source));
        expect(meshes.CanonicalHash(render_owner(copy).StoreId) == meshes.CanonicalHash(render_owner(source).StoreId));
        return copy;
    };
    const auto fragment = [&](state::Entity object, std::span<const uint32_t> selected) {
        f.Do(action::selection::Select{object});
        f.EnterEdit(Element::Vertex);
        SelectOrdinals(f, r.get<const ObjectGeometry>(object).Entity, selected, Element::Vertex);
        f.Do(action::mesh::Delete{action::mesh::DeleteMode::Vertices});
        f.Do(action::view::SetInteractionMode{InteractionMode::Object});
    };
    MeshSource points;
    for (uint32_t i = 0u; i < 770u; ++i) points.Data.Positions.push_back({float(i) * .001f, float(i % 7u) * .1f, 0.f});
    const auto point_source = f.AddSourced(std::move(points)).second;
    std::vector<uint32_t> removed;
    for (uint32_t i = 0u; i < 256u; ++i) removed.push_back(i);
    removed.push_back(512u);
    fragment(point_source, removed);
    expect(render_owner(duplicate(point_source)).RenderTopologies == 4u);
    MeshSource lines;
    for (uint32_t i = 0u; i < 520u; ++i) {
        lines.Data.Positions.push_back({float(i) * .001f, float(i % 3u) * .1f, 0.f});
        if (i) lines.Data.Edges.push_back({i - 1u, i});
    }
    const auto line_source = f.AddSourced(std::move(lines)).second;
    fragment(line_source, std::array{255u, 300u});
    expect(render_owner(duplicate(line_source)).RenderTopologies == 2u);

    // Use 128-face polar fans and enough triangles for a cluster hierarchy.
    const auto source = f.Add(action::object::AddMeshPrimitive{primitive::UVSphere{.Slices = 128u, .Stacks = 64u}, std::make_unique<MeshObjectCreateInfo>()});
    expect(meshes.ClusterGroupCount(render_owner(source)) > 0u);
    f.EnterEdit(Element::Face);
    SelectOrdinals(f, r.get<const ObjectGeometry>(source).Entity, std::array{2000u, 3000u}, Element::Face);
    f.Do(action::mesh::Subdivide{2u});
    f.Do(action::view::SetInteractionMode{InteractionMode::Object});
    f.Do(action::selection::SelectAll{});
    f.Do(action::object::SetVisible{false});
    f.Do(action::selection::Select{source});
    f.Do(action::object::SetVisible{true});
    const auto before = f.Image();
    const auto copy = duplicate(source);
    f.Do(action::selection::Select{source});
    f.Do(action::view::SetInteractionMode{InteractionMode::Edit});
    f.Do(action::selection::SelectAll{});
    f.Stage(action::view::TransformElements{{.R = AngleAxis(std::numbers::pi_v<float> / 2.f, vec3{1.f, 0.f, 0.f})}});
    f.CommitGesture();
    f.Do(action::view::SetInteractionMode{InteractionMode::Object});
    f.Do(action::object::SetVisible{false});
    f.Do(action::selection::Select{copy});
    if (Render) expect(f.Image() == before);
    f.Do(action::selection::Select{point_source});
    f.Do(action::selection::ExtendActive{line_source});
    f.Do(action::selection::ExtendActive{copy});
    const auto mesh_count = r.view<const graph::GeometryGraph>().size();
    f.Do(action::object::Duplicate{});
    expect(r.view<const graph::GeometryGraph>().size() == mesh_count + 3u);
}

void IncrementalLayout(Fixture &f) {
    auto &r = f.R;
    f.Do(action::io::LoadGltf{RiggedSimple});
    expect(!r.view<const PosedLayout>().empty());
    const auto skinned = *r.view<const ArmatureModifier>().begin();
    f.Do(action::selection::Select{skinned});
    f.Add(action::object::DuplicateLinked{});
    expect(r.get<const BoundsRun>(r.get<const ObjectGeometry>(skinned).Entity).Entries.Count == 1u);
    const auto cube = f.AddCube();
    f.Add(action::object::Duplicate{});
    f.Do(action::object::SetVisible{false});
    f.Do(action::object::Delete{});
    f.Undo();
    f.Do(action::selection::Select{cube});
    f.EnterEdit(Element::Face);
    f.Do(action::selection::SelectAll{});
    const auto mesh_entity = r.get<const ObjectGeometry>(cube).Entity;
    f.Stage(action::view::TransformElements{{.P = {0.f, 1.f, 0.f}}});
    expect(r.all_of<graph::TransformElements>(r.get<const graph::GraphNodes>(mesh_entity).Last));
    CheckLayout(f);
    f.CommitGesture();
    SelectOrdinals(f, mesh_entity, std::array{0u, 1u}, Element::Face);
    const auto mesh_count = r.view<const graph::GeometryGraph>().size();
    f.Do(action::mesh::Separate{});
    expect(r.view<const graph::GeometryGraph>().size() == mesh_count + 1u);
    expect(r.all_of<action::mesh::Delete>(r.get<const graph::GraphNodes>(mesh_entity).Last));
    f.Do(action::view::SetInteractionMode{InteractionMode::Object});
    f.Do(action::object::ShadeSelected{graph::ShadeMode::Smooth});
    f.Do(action::view::SetViewportShading{FirstViewport(f.R), ViewportShadingMode::Wireframe});
}

void ArmatureAuthoring(Fixture &f) {
    auto &r = f.R;
    const auto armature = f.Add(action::object::AddArmature{std::make_unique<ObjectCreateInfo>()});
    f.Do(action::view::SetInteractionMode{InteractionMode::Edit});
    const auto bones = [&] { return r.get<const ArmatureObject>(armature).BoneEntities; };
    const auto drawn = [&] {
        return std::ranges::all_of(bones(), [&](state::Entity bone) {
            const auto &joints = r.get<const BoneJointEntities>(bone);
            return r.all_of<RenderInstance>(bone) && r.all_of<RenderInstance>(joints.Head) && r.all_of<RenderInstance>(joints.Tail);
        });
    };
    f.Do(action::bone::Add{});
    expect(bones().size() == 1u && drawn());
    f.Do(action::selection::SelectBone{bones().front()});
    f.Do(action::bone::DeleteSelected{});
    expect(bones().empty());
    f.Do(action::bone::Add{});
    f.Do(action::bone::Extrude{});
    expect(bones().size() == 2u && drawn());
    if (Render) {
        const auto viewport = FirstViewport(r);
        const auto with_bones = f.Image();
        f.Do(action::UpdateOf<&ViewportDisplay::Overlays, &ViewportOverlays::Bones>(viewport, false));
        expect(f.Image() != with_bones);
        f.Do(action::UpdateOf<&ViewportDisplay::Overlays, &ViewportOverlays::Bones>(viewport, true));
    }

    const auto keys = [&] { return r.get<const SelectedKeyframes>(state::Document).Frames; };
    const auto first = bones()[0], second = bones()[1];
    f.Do(action::view::SetInteractionMode{InteractionMode::Pose});
    f.Do(action::animation::AddAnimation{"Pose"});
    for (const auto [bone, frame] : {std::pair{first, 4}, {second, 9}, {first, 15}}) {
        f.Do(action::timeline::SetFrame{double(frame)});
        f.Do(action::animation::InsertKey{{bone}});
    }
    f.Do(action::selection::SelectBone{first});
    expect(keys() == std::vector{4., 15.});
    f.Do(action::selection::SelectBone{second});
    expect(keys() == std::vector{9.});
    f.Do(action::timeline::SetFrame{1});
    f.Do(action::timeline::JumpKeyframe{true});
    expect(r.get<const TimelinePlayback>(state::Document).CurrentFrame == 9);
    f.Do(action::view::SetInteractionMode{InteractionMode::Object});
    expect(keys() == std::vector{4., 9., 15.});
}

// Grow the chain after deleting a bone, so its bone entities reuse the deleted slots and sort before their parents'.
void BoneDuplicate(Fixture &f) {
    auto &r = f.R;
    const auto armature = f.Add(action::object::AddArmature{std::make_unique<ObjectCreateInfo>()});
    const auto bone_entities = [&] { return r.get<const ArmatureObject>(armature).BoneEntities; };
    f.Do(action::view::SetInteractionMode{InteractionMode::Edit});
    f.Do(action::bone::Add{});
    f.Do(action::bone::Add{});
    f.Do(action::selection::SelectBone{bone_entities()[0]});
    f.Do(action::bone::DeleteSelected{});
    f.Do(action::selection::SelectBone{bone_entities()[0]});
    for (uint32_t i = 0; i < 2u; ++i) f.Do(action::bone::Extrude{});
    const auto chain = bone_entities();
    f.Do(action::selection::SelectBone{chain[0], BoneSel::Body});
    for (const auto bone : {chain[1], chain[2]}) f.Do(action::selection::ExtendBoneActive{bone, BoneSel::Body, true});
    f.Do(action::bone::DuplicateSelected{});
    const auto &bones = r.get<const Armature>(r.get<const ArmatureObject>(armature).Entity).Bones;
    expect(bones.size() == 6u);
    for (uint32_t i = 0; i < bones.size(); ++i) expect(bones[i].ParentIndex == InvalidBoneIndex || bones[i].ParentIndex < i);
    for (uint32_t i = 0; i < 3u; ++i) {
        const auto copy = std::ranges::find(bones, bones[i].Name + ".001", &ArmatureBone::Name);
        expect(copy != bones.end() && copy->RestWorld == bones[i].RestWorld);
    }
}

// Reports remain unread until the next committed action.
// Failed actions must preserve the document and history.
void ActionReports(Fixture &f) {
    const auto &reports = f.R.Resources.get<const action::Reports>();
    const auto &errors = f.R.Resources.get<const action::Errors>();
    const auto usd = std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "tests/fixtures/usd";
    action::AppendReports(f.R);
    const auto cube = f.AddCube();
    std::vector<action::Action> actions;
    actions.push_back(action::MakeAction(action::io::Load{"/nonexistent/Missing.gltf"}));
    actions.push_back(action::MakeAction(action::io::Load{usd / "value_clips_a.usda"}));
    actions.push_back(action::MakeAction(action::scene::Remove{FrameScene(f.R)}));
    actions.push_back(action::MakeAction(action::mesh::Boolean{}));
    actions.push_back(action::MakeAction(action::io::Load{usd / "primvars.usda"}));
    actions.push_back(action::MakeAction(action::io::Load{usd / "material_variants.usda"}));
    for (uint32_t i = 0; i < actions.size(); ++i) {
        const auto document = f.P->History.MaterializeLive();
        const auto nodes = f.P->History.Nodes.size();
        (void)project::Do(*f.P, std::move(actions[i]));
        const bool failed = !errors.Messages.empty();
        std::vector<action::Report> pending;
        for (const auto &warning : errors.Warnings) pending.emplace_back(action::Severity::Warning, warning);
        for (const auto &message : errors.Messages) pending.emplace_back(action::Severity::Error, message);
        expect(!pending.empty());
        action::AppendReports(f.R);
        expect(std::ranges::equal(std::span{reports.Log}.last(pending.size()), pending));
        expect(reports.Read == reports.Log.size() - pending.size());
        if (failed) {
            expect(f.P->History.MaterializeLive() == document && f.P->History.Nodes.size() == nodes);
        } else {
            f.Audit();
            if (f.Step) f.Step(true);
        }
        f.Do(action::UpdateOf<&Transform::P>(cube, vec3{float(i + 1), 0, 0}));
        expect(reports.Read == reports.Log.size());
    }
}

// Prefer the first mesh-drawing block entity over the object itself.
state::Entity Drawer(const state::Registry &r, state::Entity object) {
    if (const auto *placed = r.try_get<const PlacedEntities>(object)) {
        const auto &block = r.BlockAt(placed->First);
        for (uint32_t k = 0; k < placed->Nodes.size(); ++k) {
            if (placed->Nodes[k].MeshEntity != state::Null) return r.BlockEntity(block, k, 0);
        }
    }
    return object;
}

const InstanceRecord &PlacedInstance(const Fixture &f, state::Entity object) {
    const auto &gpu = f.R.Resources.get<const GpuBuffers>();
    return gpu.Instances.RecordBuffer.GetSpan<InstanceRecord>()[f.R.get<const RenderInstance>(Drawer(f.R, object)).BufferIndex];
}

uint32_t PlacedMaterial(Fixture &f, state::Entity object) {
    const auto &record = PlacedInstance(f, object);
    const auto &gpu = f.R.Resources.get<const GpuBuffers>();
    return InstancePrimitiveMaterials(f.Store(), gpu, f.Store().Get(record.Mesh).PrimitiveMaterials, record.MaterialOffset).front();
}

auto SaveAndOpenUsd(Fixture &f, const std::filesystem::path &file) {
    (void)project::Do(*f.P, action::MakeAction(action::io::SaveUsd{.Path = file}));
    f.Audit();
    return usd::Open(file);
}

float FlagCornerX(Fixture &f, state::Entity mesh) {
    return VertexPositions(f.Store(), f.R.get<const EvaluatedMesh>(mesh).StoreId, std::array{2u}).front().x;
}

void SkinningMethods(Fixture &f, const std::filesystem::path &dir) {
    WriteFile(dir / "skin.usda", R"(#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def SkelRoot "Rig" (prepend apiSchemas = ["SkelBindingAPI"]) {
    rel skel:skeleton = </Rig/Skel>
    uniform token primvars:skel:skinningMethod = "dualQuaternion"
    def Skeleton "Skel" {
        uniform token[] joints = ["A", "B"]
        uniform matrix4d[] bindTransforms = [((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1)),((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1))]
        uniform matrix4d[] restTransforms = [((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1)),((0,1,0,0),(-2,0,0,0),(0,0,1,0),(0,0,0,1))]
    }
    def Mesh "Tri" (prepend apiSchemas = ["SkelBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0,1,2]
        point3f[] points = [(0,0,0),(1,0,0),(0,1,0)]
        uniform token subdivisionScheme = "none"
        uniform token[] skel:joints = ["B","A"]
        matrix4d primvars:skel:geomBindTransform = ((1,0,0,0),(0,1,0,0),(0,0,1,0),(1,0,0,1))
        int[] primvars:skel:jointIndices = [0,1,0,1,1] (
            elementSize = 5
            interpolation = "constant"
        )
        float[] primvars:skel:jointWeights = [0.25,0.125,0.25,0.125,0.25] (
            elementSize = 5
            interpolation = "constant"
        )
    }
}
)");
    f.Do(action::io::Load{dir / "skin.usda"});
    const auto object = f.R.view<const ArmatureModifier>().front();
    if (!expect(object != state::Null)) return;
    const auto mesh = f.R.get<const ObjectGeometry>(object).Entity;
    // OpenUSD ComputeSkinnedPoints on the last vertex, including the geometry bind and scaled joint.
    const auto check = [&](bool dual, vec3 expected) {
        expect(f.R.get<const ArmatureModifier>(object).DualQuaternion == dual);
        if (!Render) return;
        f.Image();
        const auto &record = RecordOf(f.R, mesh);
        const auto &buffers = f.R.Resources.get<const GpuBuffers>();
        const auto root = buffers.Instances.RecordBuffer.GetSpan<InstanceRecord>()[f.R.get<const RenderInstance>(object).BufferIndex].PositionNamespace;
        const auto actual = buffers.PosedPositions.View(root)[f.Store().Arenas().Vertices.Address(record.Vertices, ElementHandle{2}).Value()];
        expect(numeric::Length(actual - expected) < 1e-5f) << actual.x << actual.y;
    };
    check(true, {-.35355338f, 1.767767f, 0});
    f.Do(action::UpdateOf<&ArmatureModifier::DualQuaternion>(object, false));
    check(false, {-.5f, 1, 0});
    f.Undo();
    check(true, {-.35355338f, 1.767767f, 0});
    f.Do(action::selection::Select{object});
    f.Add(action::object::DuplicateLinked{});
    f.Do(action::UpdateOf<&ArmatureModifier::DualQuaternion>(object, false));
    expect(f.R.get<const BoundsRun>(mesh).Entries.Count == 2u);
}

void ShapeEditing(Fixture &f, const std::filesystem::path &dir) {
    const auto object = f.AddCube(), mesh = f.R.get<const ObjectGeometry>(object).Entity;
    const auto record = [&]() -> const auto & { return RecordOf(f.R, mesh); };
    const auto add = [&](uint32_t parent, std::string name, float weight) {
        const auto id = record().NextShape;
        f.Do(action::animation::EditShape{mesh, 0, parent, std::make_unique<std::string>(name), weight});
        return id;
    };
    const auto primary = add(0, "Jaw", 1);
    f.Do(action::animation::SculptShape{mesh, primary});
    f.Do(action::selection::SelectAll{});
    f.Stage(action::view::TransformElements{{.P = {0, 1, 0}}});
    f.CommitGesture();
    expect(std::abs(EditSelectionCenter(f.R).y - 1.f) < 1e-5f);
    f.Do(action::view::SetInteractionMode{InteractionMode::Object});
    const auto round = add(primary, "Round", .5f);
    const auto delta = [&](uint32_t l) { return f.Store().Arenas().Morph.Get(record().Morph, 0, l, record().MorphTargetCount).PositionDelta.y; };
    if (!expect(record().MorphTargetCount == 2u)) return;
    expect(delta(0) == 1.f && delta(1) == .5f);
    f.Do(action::animation::SetWeight{object, 0, .5f});
    add(0, "Blink", 1);
    f.Do(action::animation::InsertKey{{object, animation::WeightsTarget(f.R, object)}});
    f.Do(action::timeline::SetFrame{2});
    f.Do(action::animation::SetWeight{object, 0, .75f});
    f.Do(action::animation::RecordChanged{});
    const auto *clip = animation::ActiveClip(f.R, object);
    if (!expect(clip && clip->Find(WeightTarget(0)) && clip->Find(WeightTarget(1)))) return;
    expect(clip->Find(WeightTarget(0))->Times.size() == 2u && clip->Find(WeightTarget(1))->Times.size() == 1u);
    f.Do(action::animation::InsertKey{{object, animation::WeightsTarget(f.R, object)}});
    expect(animation::ActiveClip(f.R, object)->Channels.size() == 2u);
    f.Do(action::animation::EditShape{mesh, primary, 0, std::make_unique<std::string>(), 0, true});
    expect(record().MorphTargetCount == 1 && record().Shapes.front().Primary.Name == "Blink");
    expect(animation::ActiveClip(f.R, object)->Find(WeightTarget(0))->Times.size() == 2u);
    f.Undo();
    f.Do(action::animation::EditShape{mesh, round, primary, std::make_unique<std::string>(), 0, true});
    expect(record().MorphTargetCount == 2u);
    f.Undo();
    expect(record().MorphTargetCount == 3u && delta(1) == .5f);
    const auto source = f.R.get<const graph::GeometryGraph>(mesh).DisplayNode;
    f.Do(action::nodes::AddNode{mesh, action::nodes::KindNode{graph::KindOf<graph::SubdivisionSurface>}});
    const auto sub = graph::NodesOf(f.R, mesh).back();
    f.Do(action::nodes::Link{mesh, source, *graph::ResultSocket(f.R, source), sub, 0});
    f.Do(action::nodes::SetDisplay{mesh, sub});
    expect(record().CageDeform && !record().Morph.Count);
    f.Do(action::animation::EditShape{mesh, round, primary, std::make_unique<std::string>("Round"), .6f});
    expect(record().Shapes[0].Inbetweens[0].Weight == .6f);
    f.Do(action::animation::SculptShape{mesh, round});
    expect(!record().CageDeform && delta(1) == .5f);
    const auto previewY = [&] {
        const auto preview = GetMesh(f.R, f.R.get<const graph::GraphPlacements>(mesh).MeshEntity);
        float sum = 0;
        for (const auto v : preview.vertices()) sum += test::Position(preview, v).y;
        return sum / preview.VertexCount();
    };
    expect(std::abs(previewY() - .5f) < 1e-5f);
    f.Do(action::selection::SelectAll{});
    f.Stage(action::view::TransformElements{{.P = {0, .125f, 0}}});
    f.Stage(action::view::TransformElements{{.P = {0, .25f, 0}}});
    expect(std::abs(previewY() - .75f) < 1e-5f);
    f.CommitGesture();
    expect(gltf::SaveGltf(dir / "editing.glb", f.R).has_value());
    const auto vertices = GetMesh(f.R, f.R.get<const graph::GraphPlacements>(mesh).MeshEntity).VertexCount();
    f.Do(action::nodes::FreezeGraph{mesh});
    expect(!f.R.all_of<graph::GraphPlacements>(mesh) && GetMesh(f.R, mesh).VertexCount() == vertices && record().Morph.Count);
    f.Undo();
    f.Do(action::view::SetInteractionMode{InteractionMode::Object});
    expect(gltf::SaveGltf(dir / "shape.glb", f.R).has_value());
    f.Do(action::nodes::FreezeGraph{mesh});
    expect(!record().CageDeform && record().Morph.Count && std::abs(delta(0) - 1.f) < 1e-5f);
    f.Undo();
    const auto stage = SaveAndOpenUsd(f, dir / "jaw.usda");
    if (!expect(stage.has_value())) return;
    f.Do(action::io::Load{dir / "jaw.usda"});
    for (const auto [e, weights, geometry] : f.R.view<const MorphWeightRange, const ObjectGeometry>().each()) {
        if (e == object) continue;
        const auto &shapes = RecordOf(f.R, geometry.Entity).Shapes;
        if (!expect(weights.Weights.Count == 2 && shapes.size() == 2 && shapes[0].Inbetweens.size() == 1)) return;
        expect(shapes[0].Inbetweens[0].Name == "Round");
        return;
    }
    expect(false);
}

void ImageSequence(Fixture &f, const std::filesystem::path &dir) {
    WriteFile(dir / "sequence.usda", R"(#usda 1.0
(
    metersPerUnit = 1
    timeCodesPerSecond = 48
    framesPerSecond = 24
    startTimeCode = 204
    endTimeCode = 220
)
def Cube "Box" (prepend apiSchemas=["MaterialBindingAPI"]) {
    double size = 2
    rel material:binding = </Look>
}
def Material "Look" (prepend references = @mat.usda@</Look> (offset=2)) {
    token outputs:surface.connect = </Look/Surface.outputs:surface>
    def Shader "Surface" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor.connect = </Look/T.outputs:rgb>
        color3f inputs:emissiveColor.connect = </Look/S.outputs:rgb>
        token outputs:surface
    }
}
)");
    WriteFile(dir / "mat.usda", R"(#usda 1.0
(
    timeCodesPerSecond = 24
)
def Material "Look" {
    asset inputs:file.timeSamples = {
        101: @a.png@,
        103.5: @b.<UDIM>.png@,
        106: None,
        108: @c.{04frame}.<UDIM>.png@
    }
    def Shader "S" {
        uniform token info:id = "UsdUVTexture"
        float2 inputs:st = (0.5,0.5)
        float4 inputs:fallback = (1,0,1,1)
        float3 outputs:rgb
        asset inputs:file.connect = </Look.inputs:file>
        token inputs:wrapS.timeSamples = { 101: "clamp", 103.5: "repeat" }
        token inputs:sourceColorSpace.timeSamples = { 101: "raw", 103.5: "sRGB", 108: "auto" }
    }
    def Shader "T" {
        uniform token info:id = "UsdUVTexture"
        float2 inputs:st = (0.25,0.25)
        float3 outputs:rgb
        asset inputs:file.connect = </Look.inputs:file>
    }
}
)");
    const auto write = [&](const char *name, uint32_t rgba) {
        const auto png = EncodeImagePngRgba8(std::as_bytes(std::span{&rgba, 1}), 1, 1, name).value();
        WriteFile(dir / name, {reinterpret_cast<const char *>(png.data()), png.size()});
    };
    write("a.png", 0xff0000ff);
    write("b.1001.png", 0xff00ff00);
    write("c.0008.1001.png", 0xffff0000);
    write("c.0009.1001.png", 0xff00ffff);
    f.Do(action::io::Load{dir / "sequence.usda"});
    if (!expect(bool(SaveAndOpenUsd(f, dir / "sequence.usdz")))) return;
    f.Undo();
    f.Do(action::io::Load{dir / "sequence.usdz"});
    f.Do(action::view::SetViewportShading{FirstViewport(f.R), ViewportShadingMode::Rendered});
    f.Do(action::UpdateOf<&ViewportDisplay::ShowOverlays>(FirstViewport(f.R), false));
    const auto rgb = [&](double frame) {
        f.Do(action::timeline::SetFrame{frame});
        const auto bytes = f.Image();
        const auto *p = bytes.data() + (64 * 32 + 32) * 4;
        return (int(p[2]) > 128) * 4 + (int(p[1]) > 128) * 2 + (int(p[0]) > 128);
    };
    expect(rgb(3.49) == 4);
    expect(rgb(3.5) == 2);
    expect(rgb(6) == 5);
    expect(rgb(8) == 1);
    expect(rgb(9) == 6);
    expect(rgb(3.5) == 2);
    expect(std::ranges::any_of(f.R.view<const graph::Op>(), [&](auto node) { return !f.R.get<const graph::Op>(node).Shared.empty(); }));
}

void AnimatedPrimitive(Fixture &f, const std::filesystem::path &dir) {
    WriteFile(dir / "piston.usda", R"(#usda 1.0
(
    metersPerUnit = 1
    timeCodesPerSecond = 24
)
def Capsule_1 "Piston" {
    double radiusBottom.spline = { bezier, 1: 0.5; post held, 3: 0.625; post held, }
    double radiusTop = 0.25
    double height.spline = {
        bezier,
        1: 1; pre (0, 0); post curve (1, 0),
        6: 5; pre (1, 0); post held,
    }
}
)");
    f.Do(action::io::Load{dir / "piston.usda"});
    const auto keys = f.R.view<const primitive::Capsule>();
    if (!expect(!keys.empty())) return;
    const auto e = *keys.begin();
    const auto mesh = f.R.get<const graph::GraphNode>(e).Graph;
    const auto original = GetMesh(f.R, mesh).GetStoreId();
    f.Do(action::timeline::SetFrame{3});
    expect(f.R.get<const primitive::Capsule>(e).Radius == .625f);
    f.Do(action::timeline::SetFrame{3.5});
    expect(original == GetMesh(f.R, mesh).GetStoreId());
    expect(std::abs(f.R.get<const primitive::Capsule>(e).Height - 3) < 1e-5);
    auto target = animation::Target<&primitive::Capsule::Height>();
    f.Do(action::animation::InsertKey{{e, target}});
    for (auto ext : {"stage.usda", "stage.usdc", "stage.usdz"}) {
        auto stage = SaveAndOpenUsd(f, dir / ext);
        if (!expect(bool(stage))) return;
        auto prim = usd::PrimAt(*stage, "/Piston");
        if (!expect(bool(prim))) return;
        auto a = usd::AttributeOf(*prim, "height");
        if (!expect(a && usd::HasSpline(*a))) return;
        expect(usd::CurveTimes(usd::ReadCurve(*a, 0, 1)).size() == 3);
        expect(usd::Get<double>(*prim, "radiusTop") == .25);
    }
}

void CameraShot(Fixture &f, const std::filesystem::path &dir) {
    WriteFile(dir / "shot.usda", R"(#usda 1.0
(
    renderSettingsPrimPath = "/Shot"
    metersPerUnit = 0.01
    timeCodesPerSecond = 24
    framesPerSecond = 24
    startTimeCode = 10
    endTimeCode = 12
)
def Xform "Subject" {
    double3 xformOp:translate.timeSamples = { 10: (0, 0, -200), 12: (100, 0, -600) }
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
def Camera "Lens" {
    token projection.timeSamples = { 10: "perspective", 12: "orthographic" }
    float focalLength.timeSamples = { 10: 24, 12: 96 }
    double shutter:open.timeSamples = { 10: -0.123456789, 12: 0 }
    float horizontalApertureOffset = 3
}
def RenderSettings "Shot" {
    rel camera = </Lens>
    rel products = </Crop>
    uniform bool disableMotionBlur = true
    uniform int2 resolution = (320, 180)
}
def RenderProduct "Crop" {
    uniform bool disableMotionBlur = false
    uniform float4 dataWindowNDC = (0.25, 0, 0.75, 1)
}
)");
    f.Do(action::io::Load{dir / "shot.usda"});
    const auto image = ResolveOutput(f.R, {"/Shot", "/Crop"});
    const auto e = image.Fields.Camera;
    if (!expect(image.Valid && e != state::Null)) return;
    expect(image.Extent == uvec2{160, 180} && image.Fields.Shutter == ShutterMode::Camera);
    f.Do(action::timeline::SetFrame{2});
    for (auto [subject, name] : f.R.view<const Name>().each())
        if (name.Value == "Subject") f.Do(action::UpdateOf<&CameraOptics::FocusTarget>(e, subject));
    const auto &lens = f.R.get<const CameraOptics>(e);
    expect(!lens.Parallel && std::abs(lens.FocalLength() - .06f) < 1e-6f && std::abs(FocusDepth(f.R, e, lens) - 4.f) < 1.e-5f);
    f.Do(action::view::SetLookThroughCamera{FirstViewport(f.R), e, std::make_unique<OutputChoice>("/Shot", "/Crop", true)});
    expect(ExactOutput(f.R, FirstViewport(f.R)));
    f.Do(action::animation::InsertKey{{e, animation::Target<&CameraOptics::Open>()}});
    f.Do(action::object::EditPlanes{e, action::object::EditPlanes::Add});
    f.Do(action::object::EditPlanes{e, action::object::EditPlanes::ToggleKey});
    f.Do(action::UpdateOf<&CameraOptics::ShiftX>(e, .004f));
    f.Undo();
    f.Redo();
    const auto saved = SaveAndOpenUsd(f, dir / "camera.usdc");
    if (!expect(saved.has_value())) return;
    const auto camera = usd::PrimAt(*saved, "/Lens");
    if (!expect(camera.has_value())) return;
    expect(std::abs(usd::Get<float>(*camera, "focusDistance", 2).value_or(0) - 4.f) < 1e-5f);
    expect(std::abs(usd::Get<float>(*camera, "horizontalApertureOffset").value_or(0) - .04f) < 1e-6f);
    expect(std::abs(usd::Get<double>(*camera, "shutter:open", 1).value_or(0) + .123456789) < 1e-10);
    expect(usd::MetadataToken(usd::Root(*saved), "renderSettingsPrimPath") == "/Shot");
}

void Strands(Fixture &f, const std::filesystem::path &file) {
    f.Do(action::io::Load{std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "tests/fixtures/usd/strands.usda"});
    f.Do(action::timeline::SetFrame{2});
    for (auto mesh : f.R.view<const graph::GeometryGraph>()) {
        const auto source = f.R.get<const graph::GeometryGraph>(mesh).DisplayNode;
        if (!f.R.all_of<graph::Source>(source)) continue;
        f.Do(action::nodes::AddNode{mesh, action::nodes::KindNode{graph::KindOf<graph::SubdivideCurve>}});
        const auto split = graph::NodesOf(f.R, mesh).back();
        f.Do(action::nodes::Link{mesh, source, 0, split, 0});
        f.Do(action::nodes::SetDisplay{mesh, split});
        f.Undo();
        f.Redo();
        break;
    }
    const auto saved = SaveAndOpenUsd(f, file);
    if (!expect(saved.has_value())) return;
    const auto cable = usd::PrimAt(*saved, "/Cable"), drops = usd::PrimAt(*saved, "/Drops"), ribbon = usd::PrimAt(*saved, "/Ribbon");
    if (!expect(cable && drops && ribbon)) return;
    expect(usd::GetArray<int32_t>(*cable, "curveVertexCounts")->Elements[0] == 7);
    expect(usd::GetArray<float>(*cable, "widths")->Elements.size() == 3u);
    expect(usd::GetArray<int64_t>(*drops, "ids", 2)->Elements[1] == 4294967297);
    expect(usd::GetArray<usd::Float3>(*ribbon, "points", 1)->Elements.empty());
    expect(usd::GetArray<usd::Float3>(*ribbon, "points", 2)->Elements.size() == 2u);
}

void TransformOperations(Fixture &f, const std::filesystem::path &file) {
    const auto source = file.parent_path() / "motion.usda";
    WriteFile(source, R"(#usda 1.0
(
    metersPerUnit = 1
    startTimeCode = 1
    endTimeCode = 5
    timeCodesPerSecond = 24
)
def Xform "Base" {
    double xformOp:translateX.timeSamples = {1: 3, 5: 7}
    uniform token[] xformOpOrder = ["xformOp:translateX"]
    def Cube "Lever" {
        double3 xformOp:translate:pivot = (1, 0, 0)
        double xformOp:rotateZ:hinge.timeSamples = {1: 0, 5: 360}
        uniform token[] xformOpOrder = ["!resetXformStack!", "xformOp:translate:pivot", "xformOp:rotateZ:hinge", "!invert!xformOp:translate:pivot"]
    }
    def Cube "Rotor" {
        double3 xformOp:rotateXYZ = (20, 0, 45)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }
    def Cube "Skew" {
        matrix4d xformOp:transform = ((1,0,0,0),(0.5,1,0,0),(0,0,1,0),(0,0,0,1))
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }
}
)");
    auto &r = f.R;
    const auto find = [&](std::string_view name) {
        for (auto e : r.view<const ObjectKind>())
            if (GetName(r, e) == name) return e;
        return state::Null;
    };
    f.Do(action::io::Load{source});
    f.Do(action::timeline::SetFrame{2});
    const auto lever = find("Lever"), skew = find("Skew");
    if (!expect(lever != state::Null && skew != state::Null)) return;
    expect(Length(WorldTransformOf(r, lever)->P - vec3{1, -1, 0}) < 1.e-6f);
    expect(WorldTransformOf(r, skew)->P.x == 4 && WorldTransformOf(r, skew)->Linear[1].x == .5f);
    const auto rotor = find("Rotor");
    f.Do(action::selection::Select{rotor});
    f.Do(action::view::RotateSelection{{0, 0, 1}, -4.f * std::numbers::pi_v<float>});
    expect(std::abs(r.get<const TransformStack>(rotor).Values.front().Default[2] + 675.) < 1.e-4);
    auto op = r.get<const TransformStack>(lever).Values[1];
    f.Do(action::selection::Select{lever});
    f.Do(action::view::RotateSelection{{0, 0, 1}, 2.5f * std::numbers::pi_v<float>});
    expect(Length(WorldTransformOf(r, lever)->P - vec3{2, 0, 0}) < 1.e-5f);
    f.Do(action::animation::InsertKey{{lever, OpTarget(op)}});
    f.Do(action::view::RenameOp{lever, 1, "wheel"});
    const auto saved = SaveAndOpenUsd(f, file);
    if (!expect(saved.has_value())) return;
    const auto prim = usd::PrimAt(*saved, "/Base/Lever");
    if (!expect(prim && usd::ResetsTransformStack(*prim))) return;
    expect(std::abs(usd::Get<double>(*prim, "xformOp:rotateZ:wheel", 2).value_or(0.) - 540.) < 1.e-4);
    f.Do(action::io::Load{file});
    f.Do(action::timeline::SetFrame{2});
    expect(Length(WorldTransformOf(r, find("Lever"))->P - vec3{2, 0, 0}) < 1.e-6f);
}

void AnimatedSurface(Fixture &f, const std::filesystem::path &dir) {
    WriteFile(dir / "surface.usda", R"(#usda 1.0
(
    metersPerUnit = 1
    startTimeCode = 1
    endTimeCode = 3
)
def Mesh "Sheet" {
    uniform token subdivisionScheme = "loop"
    float[] primvars:heat = [0,0,1] (interpolation = "varying")
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0,1,2]
    point3f[] points.timeSamples = {
        1: [(0,0,0),(1,0,0),(0,1,0)],
        3: [(0,0,0),(1,0,0),(0,1,2)]
    }
}
)");
    f.Do(action::io::Load{dir / "surface.usda"});
    const auto nodes = f.R.view<const graph::SubdivisionSurface>();
    if (!expect(nodes.size() == 1u)) return;
    const auto surface = *nodes.begin(), mesh = f.R.get<const graph::GraphNode>(surface).Graph;
    const auto faces = [&] { return GetMesh(f.R, mesh).FaceCount(); };
    expect(faces() == 4u);
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(surface, 0u));
    f.Do(action::timeline::SetFrame{3});
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(surface, 1u));
    const auto raised = GetMesh(f.R, mesh);
    for (auto v : raised.vertices()) {
        const auto p = test::Position(raised, v);
        expect(std::abs(p.z - 2.f * p.y) < 1.e-5f);
    }
    // A fifth split crosses the first partially occupied block and leaves a gap in the handles.
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(surface, 5u));
    const auto cooked = f.R.Resources.get<const CookCount>().Nodes;
    f.Do(action::timeline::SetFrame{2});
    expect(f.R.Resources.get<const CookCount>().Nodes == cooked);
    const auto sheet = GetMesh(f.R, mesh);
    expect(sheet.VertexCount() == 561u);
    const auto heat = f.Store().FindAttribute(sheet.GetStoreId(), "heat");
    expect(f.Store().GetAttribute(heat).Domain == AttributeDomain::Vertex && f.Store().AttributeView<float>(heat)[2] == 1.f);
    for (const auto v : sheet.vertices()) {
        const auto p = test::Position(sheet, v);
        expect(std::abs(p.z - p.y) < 1.e-5f);
    }
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(surface, 1u));
    f.Do(action::selection::SelectAll{});
    f.EnterEdit(Element::Face);
    expect(faces() == 1u);
    const auto *preview = f.R.try_get<const graph::GraphPlacements>(mesh);
    expect(preview && preview->SurfacePreview && GetMesh(f.R, preview->MeshEntity).FaceCount() == 4u);
    f.Do(action::selection::SelectAll{});
    const auto preview_mesh = preview->MeshEntity;
    f.Stage(action::view::TransformElements{{.P = {0.f, 0.f, 1.f}}});
    f.Stage(action::view::TransformElements{{.P = {0.f, 0.f, 2.f}}});
    const auto moved = GetMesh(f.R, preview_mesh);
    for (auto v : moved.vertices()) expect(std::abs(test::Position(moved, v).z - test::Position(moved, v).y - 2.f) < 1.e-5f);
    f.CommitGesture();
    f.Do(action::mesh::Extrude{});
    expect(f.R.get<const graph::GeometryGraph>(mesh).DisplayNode == surface);
    expect(faces() == 5u);
    f.Do(action::view::SetInteractionMode{InteractionMode::Object});
    // Extrusion creates quads. Switching to Catmull-Clark makes the cage valid again.
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Scheme>(surface, SubdivisionScheme::CatmullClark));
    expect(faces() == 18u);
}

void AnimatedGeometry(Fixture &f, const std::filesystem::path &file) {
    f.Do(action::io::Load{std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "tests/fixtures/usd/animated_geometry.usda"});
    state::Entity source = state::Null;
    for (const auto [node, link] : f.R.view<const graph::CacheLink>().each())
        if (link.Prim == "/Flag") source = node;
    if (!expect(source != state::Null)) return;
    const auto mesh = f.R.get<const graph::GraphNode>(source).Graph;
    const auto corner = [&] { return FlagCornerX(f, mesh); };
    const auto visible = [&] {
        size_t count = 0;
        for (const auto [_, group] : f.R.view<const graph::GraphPlacements>().each()) count += group.Transforms.size();
        return count;
    };
    const auto record = f.R.get<const EvaluatedMesh>(mesh).StoreId;
    expect(corner() == -1 && visible() == 2u);
    f.Do(action::timeline::SetFrame{2});
    expect(corner() == 0 && visible() == 1u);
    expect(f.R.get<const EvaluatedMesh>(mesh).StoreId == record);
    f.Do(action::timeline::SetFrame{3});
    expect(corner() == 1 && visible() == 2u);
    f.Do(action::UpdateOf<&graph::GeometryCache::Speed>(source, .5f));
    expect(corner() == 0);
    using Change = action::nodes::CacheChange;
    const auto apply = [&](state::Entity node, Change change) {
        f.Do(action::nodes::EditCache{node, std::make_unique<Change>(std::move(change))});
    };
    for (const auto [node, link] : f.R.view<const graph::CacheLink>().each())
        if (link.Slot == 0) {
            apply(node, {.Op = Change::Operation::EditPlacement, .Placement = {.Id = 4294967297, .Delta = {.P = {1, 0, 0}}}});
            break;
        }
    const auto saved = SaveAndOpenUsd(f, file);
    if (!expect(saved.has_value())) return;
    const auto flag = usd::PrimAt(*saved, "/Flag"), crowd = usd::PrimAt(*saved, "/Crowd");
    if (!expect(flag && crowd)) return;
    expect(usd::GetArray<usd::Float3>(*flag, "points", 2)->Elements[2][0] == -.5f);
    expect(usd::TimeSamples(*usd::AttributeOf(*flag, "faceVertexIndices")).empty());
    expect(usd::GetArray<int32_t>(*crowd, "protoIndices", 3)->Elements[0] == 1);
    expect(usd::GetArray<int64_t>(*crowd, "ids", 2)->Elements[1] == 4294967297);
    expect(usd::GetArray<usd::Float3>(*crowd, "positions", 2)->Elements[1][0] == 3);
    // The hidden placement switches prototype and index at frame three. Only the values interpolate.
    const auto wear = [&](double t) { return usd::GetArray<float>(*crowd, "primvars:wear", t); };
    expect(wear(2)->Elements[0] == .625f);
    expect(std::abs(wear(2.5)->Elements[0] - .4375f) < 1.e-5f);
    expect(wear(3)->Elements[0] == .5f && wear(3)->Elements[1] == .25f);
    apply(source, {Change::Operation::Freeze});
    f.Do(action::timeline::SetFrame{1});
    expect(corner() == 0);
    const auto key = [&] { f.Do(action::animation::InsertKey{{source, animation::Target<&graph::GeometryCache::SourceTime>()}}); };
    key();
    f.Do(action::timeline::SetFrame{3});
    f.Do(action::UpdateOf<&graph::GeometryCache::SourceTime>(source, 0.f));
    key();
    f.Do(action::timeline::SetFrame{2});
    expect(corner() == -.5f);
    f.Do(action::nodes::AddNode{mesh, action::nodes::KindNode{graph::KindOf<graph::TransformElements>}});
    const auto transform = graph::NodesOf(f.R, mesh).back();
    f.Do(action::nodes::Link{mesh, source, 0, transform, 0});
    f.Do(action::nodes::SetDisplay{mesh, transform});
    f.Do(action::UpdateOf<&graph::TransformElements::Delta, &Transform::P>(transform, vec3{1, 0, 0}));
    expect(corner() == .5f);
    apply(source, {Change::Operation::MakeStatic});
    expect(f.R.all_of<graph::Source>(source) && corner() == .5f);

    // Replace one branch with generated points. The other still follows the cache.
    const auto part = f.R.get<const graph::GraphNode>(*f.R.view<const graph::CacheLink>().begin()).Graph;
    const auto place = f.R.get<const graph::GeometryGraph>(part).DisplayNode;
    f.Do(action::nodes::AddNode{part, action::nodes::KindNode{graph::KindOf<primitive::Plane>}});
    f.Do(action::nodes::Link{part, graph::NodesOf(f.R, part).back(), 0, place, 0});
    const auto split = file.parent_path() / "split.usda";
    (void)project::Do(*f.P, action::MakeAction(action::io::SaveUsd{.Path = split}));
    auto &messages = f.R.Resources.get<action::Errors>().Messages;
    expect(messages.size() == 1 && messages.front().contains("separate instancers"));
    messages.clear();
    const auto stamp = std::filesystem::last_write_time(split);
    f.R.Resources.emplace<usd::ExportReview>(+[](const std::filesystem::path &, std::span<const std::string> losses) {
        expect(losses.front().contains("separate instancers"));
        return false;
    });
    (void)project::Do(*f.P, action::MakeAction(action::io::SaveUsd{.Path = split}));
    f.R.Resources.erase<usd::ExportReview>();
    expect(messages.empty() && std::filesystem::last_write_time(split) == stamp);
    const auto reopened = usd::Open(split);
    if (!expect(reopened.has_value())) return;
    const auto parent = usd::PrimAt(*reopened, "/Crowd");
    if (expect(parent.has_value())) expect(std::ranges::count(usd::Children(*parent), "PointInstancer", [](auto child) { return usd::TypeName(child); }) == 2);
}

void AnimatedClip(Fixture &f, const std::filesystem::path &file) {
    const auto folder = std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "tests/fixtures/usd";
    f.Do(action::io::Load{folder / "animated_clip.usda"});
    const auto sources = f.R.view<const graph::CacheLink>();
    if (!expect(!sources.empty())) return;
    expect(f.R.get<const graph::CacheLink>(*sources.begin()).Revision.size() == 3u);
    const auto flag = [&] { return *f.R.view<const ObjectGeometry, const usd::KeptPrims>().begin(); };
    const auto mesh = [&] { return f.R.get<const ObjectGeometry>(flag()).Entity; };
    const auto corner = [&] { return FlagCornerX(f, mesh()); };
    const auto original = f.R.get<const EvaluatedMesh>(mesh()).StoreId;
    f.Do(action::timeline::SetFrame{2});
    expect(corner() == .5f && f.R.get<const EvaluatedMesh>(mesh()).StoreId == original);
    f.Do(action::timeline::SetFrame{3});
    expect(corner() == 2);
    using Change = action::nodes::CacheChange;
    const auto node = graph::NodesOf(f.R, mesh()).front();
    f.Do(action::nodes::EditCache{node, std::make_unique<Change>(Change{Change::Operation::Link, (folder / "animated_geometry.usda").string(), "/Flag"})});
    expect(corner() == 1);
    f.Undo();
    expect(corner() == 2);
    auto sets = f.R.get<const usd::ValueClips>(flag()).Sets;
    sets.front().Active.back()[0] = 4;
    f.Do(action::animation::EditValueClips{flag(), std::move(sets)});
    expect(corner() == 1);
    f.SelectVariant(flag(), "take", "still", "/Flag");
    expect(corner() == 0);
    f.SelectVariant(flag(), "take", "wind", "/Flag");
    expect(corner() == 1);
    const auto saved = SaveAndOpenUsd(f, file);
    if (!expect(saved.has_value())) return;
    const auto prim = usd::PrimAt(*saved, "/Flag");
    if (!expect(prim.has_value())) return;
    expect(!usd::ClipSetsOf(*prim).empty());
    expect(usd::GetArray<usd::Float3>(*prim, "points", 3)->Elements[2][0] == 1);
    expect(usd::GetArray<int32_t>(*prim, "primvars:st:indices", 4)->Elements[0] == 1);
}

void AnimatedTopology(Fixture &f, const std::filesystem::path &file) {
    const auto source = file.parent_path() / "source.usda";
    std::filesystem::copy_file(std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "tests/fixtures/usd/animated_topology.usda", source, std::filesystem::copy_options::overwrite_existing);
    f.Do(action::io::Load{source});
    const auto sources = f.R.view<const graph::CacheLink>();
    if (!expect(!sources.empty())) return;
    const auto mesh = f.R.get<const graph::GraphNode>(*sources.begin()).Graph;
    for (int frame : {4, 7, 6, 2}) {
        f.Do(action::timeline::SetFrame{double(frame)});
        const auto record = f.R.get<const EvaluatedMesh>(mesh).StoreId;
        expect(Mesh{f.Store(), record}.FaceCount() == uint32_t(frame >= 4 && frame < 7));
    }
    const auto saved = SaveAndOpenUsd(f, file);
    if (!expect(saved.has_value())) return;
    const auto sheet = usd::PrimAt(*saved, "/Sheet");
    if (!expect(sheet.has_value())) return;
    for (const auto name : {"points", "faceVertexCounts", "faceVertexIndices", "normals"}) {
        const auto attr = usd::AttributeOf(*sheet, name);
        if (expect(attr.has_value())) expect(usd::TimeSamples(*attr) == std::vector<double>{3, 4, 6, 7});
    }
    const auto stamp = std::filesystem::last_write_time(file);
    std::filesystem::rename(source, source.string() + ".offline");
    (void)project::Do(*f.P, action::MakeAction(action::io::SaveUsd{.Path = file}));
    std::filesystem::rename(source.string() + ".offline", source);
    auto &errors = f.R.Resources.get<action::Errors>().Messages;
    expect(!errors.empty() && errors.front().contains("Missing cache"));
    errors.clear();
    expect(std::filesystem::last_write_time(file) == stamp);
    f.Audit();
}

void SceneBranches(Fixture &f, const std::filesystem::path &file) {
    const auto chair = f.Instantiate(f.AddCube());
    const auto part = [&](float height) {
        const auto cube = f.AddCube();
        f.Do(action::view::TransformSelection{Transform{.P = {0, height, 0}}});
        return f.CollapseHierarchy(cube);
    };
    f.DefineVariant(chair, "style", "short", f.R.get<const Instance>(chair).Primary().Subgraph);
    f.DefineVariant(chair, "style", "tall", part(3));
    f.DefineVariant(chair, "back", "flat", part(1));
    f.DefineVariant(chair, "back", "curved", part(2));
    f.SelectVariant(chair, "style", "tall");

    (void)project::Do(*f.P, action::MakeAction(action::io::SaveUsd{.Path = file}));
    f.Audit();
    f.Do(action::io::Load{file});
    auto copy = state::Null;
    for (const auto [e, instance] : f.R.view<const Instance>().each())
        if (e != chair && instance.Sets.size() == 2) copy = e;
    if (!expect(copy != state::Null)) return;

    const auto heights = [&](state::Entity e) {
        const auto &nodes = f.R.get<const PlacedEntities>(e).Nodes;
        return vec2{f.R.get<const Transform>(nodes.at(0).Source).P.y, f.R.get<const Transform>(nodes.at(1).Source).P.y};
    };
    f.SelectVariant(copy, "back", "curved");
    expect(heights(copy) == vec2{3, 2} && heights(chair) == vec2{3, 1});
    f.Do(action::scene::EditVariant{copy, std::make_unique<action::scene::VariantEdit>("", "style", "tall", "", "short")});
    expect(heights(copy) == vec2{0, 2});
    f.Undo();
    expect(heights(copy) == vec2{3, 2});
}

void CheckMaterialOwnership(Fixture &f) {
    const auto objects = f.R.view<const Name, const ObjectKind>();
    const auto named = [&](std::string_view name) {
        const auto path = std::format("/World/{}", name);
        const auto found = std::ranges::find_if(objects, [&](state::Entity e) {
            if (const auto *prim = f.R.try_get<const usd::PrimPath>(e)) return prim->Value == path;
            return f.R.get<const Name>(e).Value == name;
        });
        return found == objects.end() ? state::Null : *found;
    };
    const auto first_owner = named("ChairA"), second_owner = named("ChairB"), third_owner = named("ChairC");
    if (!expect(first_owner != state::Null && second_owner != state::Null && third_owner != state::Null)) return;
    // Target the seat child or the instancing chair because actions must reference document entities.
    const auto seat = [&](state::Entity owner) {
        const Children children{&f.R, owner};
        const auto found = std::ranges::find_if(children, [&](auto child) { return !state::IsDerived(child) && f.R.all_of<ObjectGeometry>(child); });
        return found != children.end() ? *found : Drawer(f.R, owner) != owner ? owner :
                                                                                state::Null;
    };
    const auto a = seat(first_owner), b = seat(second_owner), c = seat(third_owner);
    if (!expect(a != state::Null && b != state::Null && c != state::Null)) return;
    const auto geometry = [&](state::Entity object) { return f.R.get<const RenderInstance>(Drawer(f.R, object)).Entity; };
    expect(geometry(a) == geometry(b) && geometry(a) != geometry(c));
    const auto material = [&](state::Entity object) { return PlacedMaterial(f, object); };
    const auto bind = [&](state::Entity owner, state::Entity object, BindingPurpose purpose, std::optional<uint32_t> index, std::string_view set = {}) {
        const auto value = index ? std::optional{MaterialAt(f.R, *index)} : std::nullopt;
        f.Do(action::scene::BindVariantMaterial{owner, object, std::make_unique<std::string>(set), 0u, purpose, value});
    };

    const auto plain_mesh = named("SampleRed"), other_mesh = named("SampleBlue");
    if (!expect(plain_mesh != state::Null && other_mesh != state::Null)) return;
    expect(geometry(plain_mesh) == geometry(other_mesh));
    const auto original_plain_material = material(plain_mesh), alternate_plain_material = material(other_mesh);
    expect(original_plain_material != alternate_plain_material);
    bind(plain_mesh, plain_mesh, BindingPurpose::All, alternate_plain_material);
    expect(material(plain_mesh) == alternate_plain_material);
    bind(plain_mesh, plain_mesh, BindingPurpose::All, std::nullopt);
    expect(material(plain_mesh) == original_plain_material);
    if (Render) {
        const auto camera = f.Add(action::object::AddCamera{std::make_unique<ObjectCreateInfo>(ObjectCreateInfo{.Name = "Finish View", .Transform = Transform{.P = {0.f, 2.f, 7.f}}})});
        const auto viewport = FirstViewport(f.R);
        f.Do(action::view::SetLookThroughCamera{viewport, camera});
        f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::MaterialPreview});
    }
    const auto red_chair_image = Render ? f.Image() : std::vector<std::byte>{};
    const auto red = material(a), blue = material(b);
    expect(red != 0u && blue != 0u && red != blue);
    f.SelectVariant(first_owner, "finish", "Blue", "/World/ChairA");
    expect(PlacedInstance(f, a).MaterialLodPinned == 0u);
    expect(material(a) == blue && material(b) == blue);
    if (Render) expect(f.Image() != red_chair_image);
    f.SelectVariant(first_owner, "finish", "Red");
    expect(material(a) == red && material(b) == blue);
    f.Undo();
    expect(material(a) == blue && material(b) == blue);
    f.Redo();
    expect(material(a) == red && material(b) == blue);

    f.DefineVariant(first_owner, "finish", "Custom");
    f.SelectVariant(first_owner, "finish", "Custom");
    bind(first_owner, a, BindingPurpose::Full, red, "finish");
    expect(material(a) == red && material(b) == blue);
    f.SelectVariant(first_owner, "finish", "Blue");
    bind(a, a, BindingPurpose::Full, red);
    expect(material(a) == red);
    bind(a, a, BindingPurpose::Full, std::nullopt);
    expect(material(a) == blue);

    f.Do(action::selection::Select{a});
    f.EnterEdit(Element::Face);
    SelectOrdinals(f, geometry(a), std::array{0u}, Element::Face);
    f.Do(action::mesh::Subdivide{2u});
    f.Do(action::view::SetInteractionMode{InteractionMode::Object});
    expect(geometry(a) == geometry(b) && geometry(a) != geometry(c));
    expect(material(a) == blue && material(b) == blue);

    // Preserve strength order across deletion even when lexical order differs.
    for (const auto *set : {"discarded", "alternate"}) f.DefineVariant(first_owner, set, "Red");
    f.SelectVariant(first_owner, "alternate", "Red");
    bind(first_owner, a, BindingPurpose::Full, red, "alternate");
    f.Do(action::scene::EditVariant{first_owner, std::make_unique<action::scene::VariantEdit>("", "discarded", "Red")});
    expect(material(a) == blue);
    f.DefineVariant(first_owner, "unbound", "Plain");

    // Keep the selected instance when exchanging its shared prototype.
    f.Do(action::selection::Select{second_owner});
    f.SelectVariant(second_owner, "finish", "Red", "/World/ChairB");
    expect(f.R.all_of<Active>(second_owner) && f.R.view<const Active>().size() == 1u);
    expect(material(seat(second_owner)) == red);
    f.Undo();
    expect(material(b) == blue);
    f.Redo();

    // An inherited color change recomposes the branch while its mesh stays shared.
    const auto piece = named("Piece"), body = geometry(seat(piece));
    f.SelectVariant(piece, "shadingVariant", "Blue", "/World/Piece");
    expect(geometry(seat(piece)) == body);
    expect(material(seat(piece)) == blue);
    f.Undo();

    // Keep the child choice and camera while switching away from an edited parent variant.
    const auto prop = named("Prop"), viewport = FirstViewport(f.R);
    f.SelectVariant(named("Box"), "shape", "tall", "/World/Prop/Box");
    f.Do(action::view::SetLookThroughCamera{viewport, named("View")});
    f.Do(action::selection::Select{prop});
    f.Do(action::view::TransformSelection{Transform{.P = {5, 0, 0}}});
    f.Do(action::scene::EditVariant{prop, std::make_unique<action::scene::VariantEdit>("/World/Prop", "size", "small", "compact")});
    f.SelectVariant(prop, "size", "large", "/World/Prop");
    const auto large = LocalAffine(f.R, prop).value();
    expect(large.Linear[0].x == 2.f && large.P.x == 0.f);
    expect(LocalAffine(f.R, named("Box"))->Linear[1].y == 3.f);
    expect(named("View") != state::Null && LookThroughCamera(f.R, viewport) == named("View"));
    f.Undo();
    expect(LocalAffine(f.R, prop)->P.x == 5.f);
    f.Redo();
}

void CheckLoadedLighting(Fixture &f) {
    const auto dome = *f.R.view<const LightAssets>().begin();
    const auto sky_blue = [&]() {
        const auto &assets = f.R.get<const LightAssets>(dome);
        const ImageLight sky{.Source = assets.Images.front()};
        const auto &world = SceneWorld(f.R.Resources.get<const EnvironmentStore>(), &sky);
        expect(world.Name == "package_texture.png");
        const auto &cube = world.SpecularEnv.Image;
        const auto &ctx = f.R.Resources.get<const mtl::Context>();
        mtl::ResidentBuffer texel{ctx, 256};
        expect(mtl::CopyTextureRegion(ctx, cube, cube.Extent.Width / 2, cube.Extent.Height / 2, {1, 1}, *texel, 256));
        return float(reinterpret_cast<const _Float16 *>(texel.Contents().data())[2]);
    };
    const auto &assets = f.R.get<const LightAssets>(dome);
    if (expect(assets.Images.front().ColorSpace == mx::SrgbTexture)) {
        expect(std::holds_alternative<std::string>(f.R.get<const Image>(assets.Images.front().ImageEntity).Source));
        const auto check_blue = [&](float value) { expect(std::abs(sky_blue() - value) < .0005f); };
        constexpr float decoded_blue = 0.2158605f, stored_blue = 128.f / 255.f;
        check_blue(decoded_blue);
        f.Do(action::scene::SetEnvironmentColorSpace{dome, "lin_rec709"});
        check_blue(stored_blue);
        f.Undo();
        check_blue(decoded_blue);
        f.Redo();
        check_blue(stored_blue);
    }
    const auto lights = f.R.view<const SceneLight, const AnimationClips>();
    const auto bulb = std::ranges::find_if(lights, [&](state::Entity e) { return GetName(f.R, e) == "Bulb"; });
    const auto distant = std::ranges::find_if(lights, [&](state::Entity e) { return GetName(f.R, e) == "Distant"; });
    if (!expect(bulb != lights.end() && distant != lights.end())) return;
    const auto bulb_entity = *bulb, distant_entity = *distant;
    const auto spot = [&]() -> const SceneLight & { return f.R.get<const SceneLight>(bulb_entity); };
    const auto sun = [&]() -> const SceneLight & { return f.R.get<const SceneLight>(distant_entity); };
    f.Do(action::animation::SelectAnimation{f.R.get<const AnimationClips>(bulb_entity).Clips.back().Animation});
    f.Do(action::timeline::SetFrame{1});
    expect(spot().Type == LightType::Spot && spot().Radius == .1f && sun().AngularDiameter == 10.f);
    expect(std::abs(spot().Color.x - .21404114f) < 1e-6f);
    expect(spot().Intensity == 5.f && spot().Exposure == 1.f && sun().Intensity == 5.f);
    f.Do(action::timeline::SetFrame{25});
    expect(spot().Radius == .2f && sun().AngularDiameter == 240.f);
    expect(spot().Gain() == 10.f && sun().Intensity == 5.f);
    f.Do(action::UpdateOf<&SceneLight::Radius>(bulb_entity, .3f));
    f.Do(action::animation::InsertKey{{bulb_entity, animation::Target<&SceneLight::Radius>()}});
    f.Do(action::timeline::SetFrame{1});
    expect(spot().Radius == .1f);
    f.Do(action::timeline::SetFrame{25});
    expect(spot().Radius == .3f);
}

// Retain the package for replay and cold restore.
void LoadedDocuments(Fixture &f, const std::filesystem::path &package, bool material_ownership = false) {
    const std::filesystem::path source{MESHEDITOR_SOURCE_DIR};
    if (material_ownership) {
        f.Do(action::io::Load{source / "tests/fixtures/usd/material_variants.usda"});
        CheckMaterialOwnership(f);
    } else {
        for (const auto &file : UsdDocumentStages(source)) {
            f.Do(action::io::Load{file});
            if (file.filename() == "mesheditor_attributes.usda") CheckLoadedLighting(f);
        }
        f.Do(action::io::Load{source / "external/glTF_Physics/samples/Robot_skinned/Robot_skinned.gltf"});
        f.Do(action::io::Load{source / "external/glTF-Sample-Assets/Models/RecursiveSkeletons/glTF/RecursiveSkeletons.gltf"});
    }
    // Clear approximation reports before the next audit and require an error-free save.
    (void)project::Do(*f.P, action::MakeAction(action::io::SaveUsd{.Path = package}));
    auto &errors = f.R.Resources.get<action::Errors>().Messages;
    expect(std::ranges::none_of(errors, [](const std::string &e) { return e.starts_with("Error"); }));
    errors.clear();
    if (material_ownership) {
        std::vector<std::vector<usd::Token>> listed;
        const std::array choices{usd::VariantChoice{"/World/Prop", "size", "compact"}};
        if (const auto stage = usd::Open(package, true, choices); expect(stage.has_value())) {
            if (const auto prop = usd::PrimAt(*stage, "/World/Prop"); expect(prop.has_value())) {
                const auto pose = usd::LocalTransform(*prop);
                expect(pose && pose->Rows[12] == 5. && pose->Rows[5] == .5);
            }
            for (const auto prim : usd::Descendants(usd::Root(*stage))) {
                if (auto sets = usd::GetArray<usd::Token>(prim, "mesheditor:materialVariantSets")) listed.push_back(std::move(*sets));
            }
        }
        expect(listed == std::vector<std::vector<usd::Token>>{{usd::Token{"finish"}, usd::Token{"alternate"}, usd::Token{"unbound"}}});
    }
    const auto original_owners = SortedEntities(f.R.view<const ObjectMaterialVariants>());
    f.Do(action::io::Load{package});
    if (material_ownership) {
        for (const auto [owner, materials] : f.R.view<const ObjectMaterialVariants>().each()) {
            if (std::ranges::binary_search(original_owners, owner)) continue;
            const auto &sets = materials.Sets;
            if (sets.size() != 3u || sets[0].Name != "finish" || sets[1].Name != "alternate" || sets[2].Name != "unbound") continue;
            expect(sets[0].Selection == "Blue" && sets[1].Selection == "Red" && sets[2].Selection.empty());
            // Use mesheditor:materialVariantSets to reload sets without any material bindings.
            const auto plain = sets[2].Variants.find("Plain");
            expect(plain != sets[2].Variants.end() && plain->second.empty());
            const auto variant = sets[1].Variants.find("Red");
            if (!expect(variant != sets[1].Variants.end() && variant->second.size() == 1u)) return;
            const auto [slot, red] = *variant->second.begin();
            const auto stronger = sets[0].Variants.find("Blue");
            if (!expect(stronger != sets[0].Variants.end() && stronger->second.contains(slot))) return;
            const auto blue_index = MaterialIndexOf(f.R, stronger->second.at(slot)), red_index = MaterialIndexOf(f.R, red);
            expect(blue_index != 0u && red_index != 0u && blue_index != red_index);
            expect(PlacedMaterial(f, slot.Object) == blue_index);
            f.SelectVariant(owner, "finish", "");
            expect(PlacedMaterial(f, slot.Object) == red_index);
            return;
        }
        expect(false) << "Missing roundtripped owner with its three material sets";
    }
}

void TestProject() {
    Fixture f, other;
    const TestDir source{"/tmp/mesheditor-scratch/project-external-source"};
    const auto gltf = source.Path / "Triangle.gltf", buffer = source.Path / "Triangle.bin";
    WriteFile(gltf, R"({
  "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
  "nodes": [{"mesh": 0}], "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
  "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [2, 1, 0]}],
  "bufferViews": [{"buffer": 0, "byteLength": 36}], "buffers": [{"byteLength": 36, "uri": "Triangle.bin"}]
})");
    WriteTriangle(buffer, 1.f);
    Scenario(f, other, "external references", [&](Fixture &f) {
        const auto max_x = [&] {
            expect(f.R.view<const graph::GeometryGraph>().size() == 1u);
            const auto mesh = GetMesh(f.R, *f.R.view<const graph::GeometryGraph>().begin());
            float largest = 0;
            for (uint32_t i = 0; i < mesh.VertexCount(); ++i) largest = std::max(largest, test::Position(mesh, mesh.VertexAt(i)).x);
            return largest;
        };
        f.Do(action::io::LoadGltf{gltf});
        const auto &actions = project::DraftOf(*f.P, *f.P->History.Present).RecordedActions;
        const auto &path = std::get<action::io::LoadGltf>(std::get<action::io::Action>(actions.front())).Path;
        expect(path == gltf && path.is_absolute());
        expect(max_x() == 1.f);
        expect(!std::filesystem::exists(f.P->History.Dir / project::Assets::DirectoryName));
        // Replay reads the external buffer again.
        // Changes must produce a mismatch and missing data must fail without replacing the document.
        const auto document = f.P->History.MaterializeLive();
        auto &errors = f.R.Resources.get<action::Errors>().Messages;
        for (const bool missing : {false, true}) {
            if (missing) std::filesystem::remove(buffer);
            else WriteTriangle(buffer, 2.f);
            expect(!f.P->Replay());
            expect(f.P->History.MaterializeLive() == document);
            expect(!errors.empty());
            action::AppendReports(f.R);
            expect(f.R.Resources.get<const action::Reports>().Log.back().Severity == action::Severity::DocumentError);
        }
        WriteTriangle(buffer, 1.f);
    });
    Scenario(f, other, "render instance derivation", RenderInstanceDerivation);
    Scenario(f, other, "hidden object escapes pick", HiddenObjectEscapesPick);
    if (Render) {
        Scenario(f, other, "unkeyed animated pose", UnkeyedPoseAuthoring);
        Scenario(f, other, "extruded closed region visibility", ExtrudedClosedRegionVisibility);
        Scenario(f, other, "viewport backface policy", ViewportBackfacePolicy);
        Scenario(f, other, "textures reopen with two viewports", TexturesReopenWithTwoViewports);
        Scenario(f, other, "image light on another scene", [](Fixture &f) { SceneImageLights(f, "ImageLightOtherScene", {"EmptySceneWorld", "Warm"}); });
        Scenario(f, other, "image light on the default scene", [](Fixture &f) { SceneImageLights(f, "ImageLightDefaultScene", {"Warm", "EmptySceneWorld"}); });
        Scenario(f, other, "image light per scene", [](Fixture &f) { SceneImageLights(f, "ImageLightPerScene", {"Warm", "Cool"}); });
        Scenario(f, other, "image formats", ImageFormats);
        // Compare the first stored OpenEXR level with ImageIO and check header dimensions and alpha.
        boost::ut::test("openexr header and stored level") = [] {
            const auto root = std::filesystem::path{MESHEDITOR_SOURCE_DIR};
            uint32_t files = 0;
            for (const auto *dir : {"tests/fixtures/ImageFormats", "external/usd-museum", "lib/basis_universal/test_files"}) {
                for (const auto &entry : std::filesystem::recursive_directory_iterator{root / dir}) {
                    if (entry.path().extension() != ".exr") continue;
                    ++files;
                    const auto bytes = *File::Read(entry.path());
                    const auto decoded = DecodeImageRgba16f(bytes, "exr");
                    const auto header = ReadImageFileHeader(entry.path(), "exr");
                    const auto level = DecodeExrLevelRgba16f(bytes, 0);
                    expect(decoded && header && level) << entry.path().string();
                    if (!decoded || !header || !level) continue;
                    expect(header->Width == decoded->Width && header->Height == decoded->Height) << entry.path().string();
                    bool opaque = true;
                    for (size_t i = 3; i < decoded->Pixels.size(); i += 4u) opaque &= decoded->Pixels[i] == _Float16(1);
                    expect(header->Alpha || opaque) << entry.path().string();
                    expect(level->Width == decoded->Width && level->Height == decoded->Height && std::ranges::equal(level->Pixels, decoded->Pixels, [](_Float16 a, _Float16 b) { return std::bit_cast<uint16_t>(a) == std::bit_cast<uint16_t>(b); })) << entry.path().string();
                }
            }
            expect(files > 2u);
        };
        TestRayTracing();
    }
    Scenario(f, other, "object hierarchy", ObjectHierarchy);
    {
        // Use object order distinct from both name order and glTF node order.
        const TestDir order{"/tmp/mesheditor-scratch/scene-order-source"};
        WriteFile(order.Path / "Order.gltf", R"({
  "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [2, 1]}],
  "nodes": [{"name": "Item2"}, {"name": "Group", "children": [3, 0]}, {"name": "Zed"}, {"name": "item10"}]
})");
        WriteFile(order.Path / "Order.usda", R"(#usda 1.0
def Xform "Zed" {}
def Xform "Group" {
    def Xform "item10" {}
    def Xform "Item2" {}
}
)");
        for (const auto *name : {"Order.gltf", "Order.usda"}) Scenario(f, other, std::format("scene order {}", name), [&](Fixture &f) { SceneOrderRows(f, order.Path / name); });
    }
    {
        const TestDir package{"/tmp/mesheditor-scratch/loaded-documents"};
        std::filesystem::create_directories(package.Path);
        Scenario(f, other, "skinning methods", [&](Fixture &f) { SkinningMethods(f, package.Path); });
        Scenario(f, other, "shape editing", [&](Fixture &f) { ShapeEditing(f, package.Path); });
        Scenario(f, other, "image sequence", [&](Fixture &f) { ImageSequence(f, package.Path); });
        Scenario(f, other, "animated primitive", [&](Fixture &f) { AnimatedPrimitive(f, package.Path); });
        Scenario(f, other, "camera shot", [&](Fixture &f) { CameraShot(f, package.Path); });
        Scenario(f, other, "strands", [&](Fixture &f) { Strands(f, package.Path / "strands.usdc"); });
        Scenario(f, other, "transform operations", [&](Fixture &f) { TransformOperations(f, package.Path / "operations.usdc"); });
        Scenario(f, other, "animated surface", [&](Fixture &f) { AnimatedSurface(f, package.Path); });
        Scenario(f, other, "animated geometry", [&](Fixture &f) { AnimatedGeometry(f, package.Path / "animated.usdc"); });
        Scenario(f, other, "animated clip", [&](Fixture &f) { AnimatedClip(f, package.Path / "clip.usdz"); });
        Scenario(f, other, "animated topology", [&](Fixture &f) { AnimatedTopology(f, package.Path / "topology.usda"); });
        Scenario(f, other, "independent scene variants", [&](Fixture &f) { SceneBranches(f, package.Path / "branches.usdz"); });
        Scenario(f, other, "loaded documents", [&](Fixture &f) { LoadedDocuments(f, package.Path / "scene.usdz"); });
        Scenario(f, other, "loaded documents material ownership", [&](Fixture &f) { LoadedDocuments(f, package.Path / "finish.usdz", true); });
    }
    Scenario(f, other, "action reports", ActionReports);
    Scenario(f, other, "instance lifecycle renders back", InstanceLifecycleRendersBack);
    Scenario(f, other, "duplicate draws as its source", DuplicateDrawsAsItsSource);
    Scenario(f, other, "incremental layout", IncrementalLayout);
    Scenario(f, other, "armature authoring", ArmatureAuthoring);
    Scenario(f, other, "bone duplicate", BoneDuplicate);
}
} // namespace

void TestGraphs();
void TestHistory();
void TestMaterialGraphs();

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::filesystem::path benchmarks;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view{argv[i]} == "--no-render") Render = false;
        else if (std::string_view{argv[i]} == "--ray-tracing-benchmarks" && i + 1 < argc) benchmarks = argv[++i];
        else if (std::string_view{argv[i]} == "--walk-seeds" && i + 2 < argc) {
            WalkSeeds = {uint32_t(std::stoul(argv[i + 1])), uint32_t(std::stoul(argv[i + 2]))};
            i += 2;
        } else if (argv[i][0] == '-') {
            std::println(stderr, "Usage: {} [--no-render] [--walk-seeds <first> <last>] [--ray-tracing-benchmarks <directory>] [test name filter]", argv[0]);
            return 1;
        } else boost::ut::cfg<boost::ut::override> = {.filter = argv[i]};
    }

    if (!Render) std::println("Skipping rendered-image comparisons (--no-render).");
    Paths::Init(MESHEDITOR_BUILD_DIR, MESHEDITOR_BUILD_DIR);
    HideModels();
    mtl::Gpu gpu;
    TestGpu = &gpu;
    if (!benchmarks.empty()) {
        WriteRayTracingBenchmarks(benchmarks);
        return RunSuites();
    }
    mx::AddLibraryFolder(MESHEDITOR_SOURCE_DIR "/tests/nodes");
    TestProject();
    TestGraphs();
    TestHistory();
    TestMaterialGraphs();
    return RunSuites();
}
