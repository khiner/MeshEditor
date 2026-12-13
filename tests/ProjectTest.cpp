#include "Paths.h"
#include "ProjectFixture.h"
#include "RunSuites.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "gltf/GltfScene.h"
#include "graph/Graph.h"
#include "image/ImageDecode.h"
#include "materialx/Library.h"
#include "project/Assets.h"
#include "render/GpuBufferOps.h"
#include "render/Image.h"
#include "render/LightComponents.h"
#include "render/MaterialComponents.h"
#include "render/Textures.h"
#include "scene/SceneGraph.h"

#include "selection/SelectionState.h"
#include "usd/Kept.h"
#include "viewport/FrameState.h"
#include "viewport/ViewCameraOps.h"

#include <numbers>

using boost::ut::expect;

void TestRayTracing();
// Writes the native documents of script/BenchmarkRayTracing to `dir`.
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
    expect(r.get<const UnkeyedPose>(cube).Components == animation::TranslationBit);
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
        expect(std::abs(WorldTransformOf(r, cube)->S.x - (1.f + (frame - 1.f) / 12.f)) < 1e-5f);
        expect(r.get<const UnkeyedPose>(cube).Components == animation::TranslationBit);
        expect(f.P->History.MaterializeLive() == document);
    }
    ProcessComponentEvents(r, EventPass::Render);
    expect(std::abs(WorldTransformOf(r, cube)->S.x - 2.f) < 1e-5f);
    f.Do(action::UpdateOf<&PosedLocal::Value, &Transform::S>(cube, vec3{2.5f}));
    expect(r.get<const UnkeyedPose>(cube).Components == (animation::TranslationBit | animation::ScaleBit));
    const auto combined_image = f.Image();
    f.Do(action::object::Delete{});
    expect(!r.valid(cube));
    f.Undo();
    expect(WorldTransformOf(r, cube)->P == vec3{1.5f, 0, 0});
    expect(WorldTransformOf(r, cube)->S == vec3{2.5f});
    expect(f.Image() == combined_image);
}

// Hiding and showing an object keeps its slot, through undo and redo, and a duplicate of a hidden object is hidden.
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

// A reopened document creates each of its viewports, whose targets take sampler slots, before its textures take theirs again.
void TexturesReopenWithTwoViewports(Fixture &f) {
    auto &r = f.R;
    f.Do(action::io::LoadGltf{std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "external/glTF-Sample-Assets/Models/BoxTextured/glTF/BoxTextured.gltf"});
    f.Do(action::view::AddViewport{});
    const auto viewport = FirstViewport(r);
    f.Do(action::UpdateOf<&ViewportDisplay::ShowOverlays>(viewport, false));
    r.patch<ViewCameraState>(viewport, [](auto &v) { v.Active = ViewCamera{vec3{1, 1, 1.5f}, vec3{}, v.Active.Data}; });
    f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::MaterialPreview});
}

// Each scene draws with the world of its own image light, and a scene without one with the empty world.
void SceneImageLights(Fixture &f, std::string_view fixture, std::array<std::string_view, 2> worlds) {
    auto &r = f.R;
    f.Do(action::io::LoadGltf{std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "tests/fixtures" / fixture / std::format("{}.gltf", fixture)});
    const auto viewport = FirstViewport(r);
    f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::Rendered});
    // The floor fills the frame, so each image shows the light its scene's world casts.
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

// Each format of one picture uploads its size and texels, and an equirectangular OpenEXR image lights its scene as the scene's image light.
void ImageFormats(Fixture &f) {
    auto &r = f.R;
    const auto dir = std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "tests/fixtures/ImageFormats";
    // A material's normal map reads each image, which uploads it.
    f.Do(action::object::AddMaterial{});
    const auto material = FindActiveNode(r);
    // The uploaded texture's size and each texel component as a fraction of its range.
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
        // A Radiance picture holds no alpha, which reads as one, and eight truncated bits of each color under a shared exponent.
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
// A load lists the file's objects in the outliner in the file's order, and an object added, duplicated, parented or unparented lists last among its new siblings.
// Sorting by name orders each level of the rows by Blender's name rule and leaves the document as it is.
void SceneOrderRows(Fixture &f, const std::filesystem::path &file) {
    auto &r = f.R;
    // The rows with every subtree open.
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
    // The loaded objects below each parent in order, with the loaded roots below null.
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

// A linked duplicate shares its source's mesh, and hiding one object or deleting the other, each undone, renders the scene as before.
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

// An unlinked duplicate copies its source's drawn record onto storage of its own, which hashes equal to its source's, and keeps its source's Source states.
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

    // Enough triangles to take a cluster hierarchy, with 128-face fans at the poles.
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

// Mesh layouts follow scene load, linked skinned duplicates, history, edit-mode drags, separation and shading, which the per-step layout check verifies.
void IncrementalLayout(Fixture &f) {
    auto &r = f.R;
    f.Do(action::io::LoadGltf{RiggedSimple});
    expect(!r.view<const PosedLayout>().empty());
    const auto skinned = *r.view<const ArmatureModifier>().begin();
    f.Do(action::selection::Select{skinned});
    f.Add(action::object::DuplicateLinked{});
    expect(r.get<const BoundsRun>(r.get<const ObjectGeometry>(skinned).Entity).Entries.Count == 2u);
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

// A new armature draws every bone added to it, and the timeline shows the keys of the bones the mode selects.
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
        f.Do(action::timeline::SetFrame{frame});
        f.Do(action::animation::InsertKey{{bone}});
    }
    f.Do(action::selection::SelectBone{first});
    expect(keys() == std::vector{4.f, 15.f});
    f.Do(action::selection::SelectBone{second});
    expect(keys() == std::vector{9.f});
    f.Do(action::timeline::SetFrame{1});
    f.Do(action::timeline::JumpKeyframe{true});
    expect(r.get<const TimelinePlayback>(state::Document).CurrentFrame == 9);
    f.Do(action::view::SetInteractionMode{InteractionMode::Object});
    expect(keys() == std::vector{4.f, 9.f, 15.f});
}

// Each failing action reports its failures as errors and each warning action its warnings, which stay unread until the next committed action.
// A failing action leaves the document and the history as they were.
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

// The entity drawing for the object: the first entity of its block whose node draws a mesh, or else the object.
state::Entity Drawer(const state::Registry &r, state::Entity object) {
    if (const auto *placed = r.try_get<const PlacedEntities>(object)) {
        const auto &block = r.BlockAt(placed->First);
        for (uint32_t k = 0; k < placed->Nodes.size(); ++k) {
            if (placed->Nodes[k].MeshEntity != state::Null) return r.BlockEntity(block, k, 0);
        }
    }
    return object;
}

// The record of the slot of the object's drawer.
const InstanceRecord &PlacedInstance(const Fixture &f, state::Entity object) {
    const auto &gpu = f.R.Resources.get<const GpuBuffers>();
    return gpu.Instances.RecordBuffer.GetSpan<InstanceRecord>()[f.R.get<const RenderInstance>(Drawer(f.R, object)).BufferIndex];
}

uint32_t PlacedMaterial(Fixture &f, state::Entity object) {
    const auto &record = PlacedInstance(f, object);
    const auto &gpu = f.R.Resources.get<const GpuBuffers>();
    return InstancePrimitiveMaterials(f.Store(), gpu, f.Store().Get(record.Mesh).PrimitiveMaterials, record.MaterialOffset).front();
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
    // A chair's seat is its own child that draws a mesh, or else the chair, whose Instance places the seat in its block, since an action names no entity of a block.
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
    const auto switch_set = [&](state::Entity owner, std::string prim, std::string set, std::string variant) {
        f.Do(action::scene::SelectVariant{owner, std::make_unique<action::scene::VariantName>(std::move(prim), std::move(set), std::move(variant))});
    };
    const auto select = [&](state::Entity owner, std::string selection, std::string set = "finish") { switch_set(owner, "", std::move(set), std::move(selection)); };
    const auto kept_selection = [&](state::Entity owner, const std::string &prim, const std::string &set) -> std::optional<std::string> {
        const auto *kept = f.R.try_get<const usd::KeptPrims>(owner);
        const auto found = kept ? kept->Prims.find(prim) : decltype(kept->Prims.end()){};
        if (!kept || found == kept->Prims.end() || !found->second.VariantSets.contains(set)) return {};
        return found->second.VariantSets.at(set).Selection;
    };
    // A set's first switch makes a set whose variants differ only in material bindings a material variant set of its prim's object, which stays.
    expect(kept_selection(first_owner, "/World/ChairA", "finish") == "Red");
    switch_set(first_owner, "/World/ChairA", "finish", "Blue");
    expect(f.R.valid(first_owner) && f.R.valid(a) && !kept_selection(first_owner, "/World/ChairA", "finish"));
    const auto *converted = f.R.try_get<const ObjectMaterialVariants>(first_owner);
    expect(converted && converted->Sets.size() == 1u && converted->Sets[0].Name == "finish" && converted->Sets[0].Selection == "Blue");
    expect(PlacedInstance(f, a).MaterialLodPinned == 0u);
    expect(material(a) == blue && material(b) == blue);
    if (Render) expect(f.Image() != red_chair_image);
    select(first_owner, "Red");
    expect(material(a) == red && material(b) == blue);
    f.Undo();
    expect(material(a) == blue && material(b) == blue);
    f.Redo();
    expect(material(a) == red && material(b) == blue);

    f.Do(action::scene::DefineMaterialVariant{first_owner, std::make_unique<action::scene::MaterialVariantName>("finish", "Custom")});
    select(first_owner, "Custom");
    bind(first_owner, a, BindingPurpose::Full, red, "finish");
    expect(material(a) == red && material(b) == blue);
    select(first_owner, "Blue");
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

    // Deleting a set between two others preserves their strength, even when name order disagrees.
    for (const auto *set : {"discarded", "alternate"}) {
        f.Do(action::scene::DefineMaterialVariant{first_owner, std::make_unique<action::scene::MaterialVariantName>(set, "Red")});
    }
    select(first_owner, "Red", "alternate");
    bind(first_owner, a, BindingPurpose::Full, red, "alternate");
    f.Do(action::scene::DefineMaterialVariant{first_owner, std::make_unique<action::scene::MaterialVariantName>("discarded", "Red"), true});
    expect(material(a) == blue);
    f.Do(action::scene::DefineMaterialVariant{first_owner, std::make_unique<action::scene::MaterialVariantName>("unbound", "Plain")});

    // An instance's prims belong to the prototype its instances share, so a switch on an instance reads it again in place of its objects.
    // The object of the active object's prim stays the only active object.
    f.Do(action::selection::Select{second_owner});
    switch_set(second_owner, "/World/ChairB", "finish", "Red");
    const auto switched_chair = named("ChairB");
    expect(!f.R.valid(second_owner) && switched_chair != state::Null && kept_selection(switched_chair, "/World/ChairB", "finish") == "Red");
    expect(f.R.all_of<Active>(switched_chair) && f.R.view<const Active>().size() == 1u);
    expect(switched_chair != state::Null && material(seat(switched_chair)) == red);
    f.Undo();
    expect(f.R.valid(second_owner) && material(b) == blue);
    f.Redo();

    // A geometry variant's switch reads the prim's objects again, and a nested prim keeps its selection through its parent's switch.
    const auto prop = named("Prop");
    const auto box_size = [&] { return f.R.get<const Transform>(named("Prop")).S.x; };
    expect(box_size() == .5f);
    const auto box = [&] { return named("Box"); };
    switch_set(box(), "/World/Prop/Box", "shape", "tall");
    expect(f.R.valid(prop) && kept_selection(box(), "/World/Prop/Box", "shape") == "tall");
    // A viewport looking through a camera the switch reads again looks through the camera of the same prim.
    const auto viewport = FirstViewport(f.R);
    f.Do(action::view::SetLookThroughCamera{viewport, named("View")});
    switch_set(prop, "/World/Prop", "size", "large");
    expect(!f.R.valid(prop) && box_size() == 2.f && kept_selection(box(), "/World/Prop/Box", "shape") == "tall");
    expect(named("View") != state::Null && LookThroughCamera(f.R, viewport) == named("View"));
    f.Undo();
    expect(f.R.valid(prop) && box_size() == .5f);
    f.Redo();
}

void CheckLoadedLighting(Fixture &f) {
    const auto scene = FrameScene(f.R);
    const auto sky_blue = [&]() {
        const auto &world = SceneWorld(f.R.Resources.get<const EnvironmentStore>(), f.R.try_get<const ImageLight>(scene));
        expect(world.Name == "package_texture.png");
        const auto &cube = world.SpecularEnv.Image;
        const auto &ctx = f.R.Resources.get<const mtl::Context>();
        mtl::ResidentBuffer texel{ctx, 256};
        expect(mtl::CopyTextureRegion(ctx, cube, cube.Extent.Width / 2, cube.Extent.Height / 2, {1, 1}, *texel, 256));
        return float(reinterpret_cast<const _Float16 *>(texel.Contents().data())[2]);
    };
    const auto *image_light = f.R.try_get<const ImageLight>(scene);
    const auto *source_light = image_light ? std::get_if<EquirectangularImageLight>(&image_light->Source) : nullptr;
    if (expect(source_light && source_light->ColorSpace == mx::SrgbTexture)) {
        expect(std::holds_alternative<std::string>(f.R.get<const Image>(source_light->ImageEntity).Source));
        const auto check_blue = [&](float value) { expect(std::abs(sky_blue() - value) < .0005f); };
        constexpr float decoded_blue = 0.2158605f, stored_blue = 128.f / 255.f;
        check_blue(decoded_blue);
        f.Do(action::scene::SetEnvironmentColorSpace{scene, "lin_rec709"});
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
    expect(std::abs(spot().Intensity - float(10 * std::numbers::pi * .2 * .2)) < 1e-6f);
    expect(std::abs(sun().Intensity - float(5 * std::numbers::pi * std::pow(std::sin(std::numbers::pi / 36), 2))) < 1e-6f);
    f.Do(action::timeline::SetFrame{25});
    expect(spot().Radius == .2f && sun().AngularDiameter == 240.f);
    expect(std::abs(spot().Intensity - float(10 * std::numbers::pi * .4 * .4)) < 1e-6f);
    expect(std::abs(sun().Intensity - float(6.25 * std::numbers::pi)) < 2e-6f);
    f.Do(action::UpdateOf<&SceneLight::Radius>(bulb_entity, .3f));
    f.Do(action::animation::InsertKey{{bulb_entity, animation::Target<&SceneLight::Radius>()}});
    f.Do(action::timeline::SetFrame{1});
    expect(spot().Radius == .1f);
    f.Do(action::timeline::SetFrame{25});
    expect(spot().Radius == .3f);
}

// The package outlives the scenario, so replay and cold restore can read it.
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
    std::filesystem::create_directories(package.parent_path());
    // The save reports no error, and its report of approximate content is cleared before the next action's audit.
    (void)project::Do(*f.P, action::MakeAction(action::io::SaveUsd{.Path = package}));
    auto &errors = f.R.Resources.get<action::Errors>().Messages;
    expect(std::ranges::none_of(errors, [](const std::string &e) { return e.starts_with("Error"); }));
    errors.clear();
    if (material_ownership) {
        // The save lists every material variant set, which a load reads as one.
        std::vector<std::vector<usd::Token>> listed;
        if (const auto stage = usd::Open(package); expect(stage.has_value())) {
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
            // A set none of whose variants binds a material loads from its listing in mesheditor:materialVariantSets.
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
            f.Do(action::scene::SelectVariant{owner, std::make_unique<action::scene::VariantName>("", "finish", "")});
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
        // Replay reads the buffer's current contents, so a changed buffer makes the replay differ and a missing one fails it, each leaving the document.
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
        // An OpenEXR file's header holds its extent and holds alpha where its pixels do, and its first stored level decodes as ImageIO decodes the file.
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
        // Two files of the same objects in an order that is neither their names' nor, in the glTF file, their nodes'.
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
        Scenario(f, other, "loaded documents", [&](Fixture &f) { LoadedDocuments(f, package.Path / "scene.usdz"); });
        Scenario(f, other, "loaded documents material ownership", [&](Fixture &f) { LoadedDocuments(f, package.Path / "finish.usdz", true); });
    }
    Scenario(f, other, "action reports", ActionReports);
    Scenario(f, other, "instance lifecycle renders back", InstanceLifecycleRendersBack);
    Scenario(f, other, "duplicate draws as its source", DuplicateDrawsAsItsSource);
    Scenario(f, other, "incremental layout", IncrementalLayout);
    Scenario(f, other, "armature authoring", ArmatureAuthoring);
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
