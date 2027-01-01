#include "GraphFixture.h"
#include "Paths.h"
#include "RunSuites.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "armature/Armature.h"
#include "gltf/GltfScene.h"
#include "gpu/SplatList.h"
#include "gpu/WideTree.h"
#include "graph/GeometryCache.h"
#include "graph/MaterialGraphs.h"
#include "graph/MaterialImport.h"
#include "image/ImageEncode.h"
#include "materialx/Library.h"
#include "mesh/Neighborhood.h"
#include "ml/Models.h"
#include "physics/PhysicsSystem.h"
#include "project/Assets.h"
#include "render/ClusterLod.h"
#include "render/GpuBufferOps.h"
#include "render/GpuBuffers.h"
#include "render/MaterialComponents.h"
#include "render/RayTracingScene.h"
#include "render/SceneUpdates.h"
#include "selection/SelectionState.h"
#include "usd/LightFields.h"
#include "usd/Scene.h"
#include "usd/SceneExport.h"
#include "usd/SceneImport.h"
#include "usd/ShapeFields.h"
#include "viewport/FrameState.h"
#include "viewport/Products.h"
#include "viewport/SurfaceFrame.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/ViewportComponents.h"
#include "volume/VolumeStore.h"

#include <numeric>
#include <random>

using boost::ut::expect, boost::ut::fatal;

void TestRayTracing();
// Generate native documents for script/BenchmarkRayTracing.
void WriteRayTracingBenchmarks(const std::filesystem::path &dir);

namespace {
const auto UsdFixtures = Fixtures / "usd";

// An image of the whole shutter, as in a capture.
std::vector<std::byte> CapturedImage(Fixture &f, state::Entity viewport) {
    auto &frame = f.R.Resources.get<FrameState>();
    frame.Capturing = true;
    RequestFrame(f.R, viewport);
    auto image = f.Image();
    frame.Capturing = false;
    return image;
}

void WriteTriangle(const std::filesystem::path &path, float x) {
    const std::array<vec3, 3> positions{vec3{0, 0, 0}, vec3{x, 0, 0}, vec3{0, 1, 0}};
    WriteFile(path, "", std::as_bytes(std::span{positions}));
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
        CapturedImage(f, viewport);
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
    for (const auto [frame, scale] : {std::pair{1., 1.f}, {25., 3.f}}) {
        f.Do(action::timeline::SetFrame{frame});
        f.Do(action::UpdateOf<&PosedLocal::Value, &Transform::S>(cube, vec3{scale}));
        f.Do(action::animation::InsertKey{{cube, animation::Target<&Transform::S>()}});
    }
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
    using Eye = action::scene::SetViewportVisibility;
    f.Do(Eye{Eye::Hide, cube});
    f.Do(Eye{Eye::Show, cube});
    f.Undo();
    expect(!VisibleInViewport(r, cube));
    f.Redo();
    expect(VisibleInViewport(r, cube));
    f.Undo();
    expect(r.all_of<Selected>(cube) && !r.any_of<Hidden, Visibility>(cube));
    expect(r.get<const TransformRoots>(state::Document).Roots.empty() && !CanDelete(r));
    f.Do(action::view::SetInteractionMode{InteractionMode::Edit});
    expect(r.get<const Interaction>(state::Document).Mode == InteractionMode::Object);
    f.Do(action::selection::SelectAll{});
    expect(!r.all_of<Selected>(cube));
    pick();
    expect(r.view<const Selected>().empty());
    f.Do(Eye{Eye::RevealObjects});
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
        f.LookFrom(viewport, 8.f * Normalize(direction));
        return f.Image();
    };
    const std::array modes{ViewportShadingMode::Solid, ViewportShadingMode::MaterialPreview, ViewportShadingMode::Rendered};
    std::array<std::array<std::vector<std::byte>, directions.size()>, modes.size()> before;
    for (size_t mode = 0; mode < modes.size(); ++mode) {
        f.Do(action::view::SetViewportShading{viewport, modes[mode]});
        for (size_t i = 0; i < directions.size(); ++i) before[mode][i] = image(directions[i]);
    }
    f.EditAll(Element::Face);
    f.Gesture(action::mesh::Extrude{}, action::view::TransformElements{{.P = {50, 50, 50}}});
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
    f.Do(action::io::LoadGltf{SampleModels / "BoxTextured/glTF/BoxTextured.gltf"});
    f.Do(action::view::AddViewport{});
    const auto viewport = FirstViewport(r);
    // The last action stores the camera.
    f.LookFrom(viewport, {1, 1, 1.5f});
    f.ShadeWithoutOverlays(viewport, ViewportShadingMode::MaterialPreview);
}

// Use each scene's image light or the empty world for scenes without one.
void SceneImageLights(Fixture &f, std::string_view fixture, std::array<std::string_view, 2> worlds) {
    auto &r = f.R;
    f.Do(action::io::LoadGltf{Fixtures / fixture / std::format("{}.gltf", fixture)});
    const auto viewport = FirstViewport(r);
    f.ShadeWithoutOverlays(viewport, ViewportShadingMode::Rendered);
    // Fill the frame with the floor to isolate each scene's lighting.
    f.LookFrom(viewport, {0, 1, .5f});
    std::array<std::vector<std::byte>, 2> images;
    for (const auto scene : SortedEntities(r.view<const Scene>())) {
        const auto index = r.get<const SourceIndex>(scene).Value;
        f.Do(action::view::SetViewportScene{viewport, scene});
        images[index] = f.Image();
        expect(SceneWorld(r.Resources.get<const EnvironmentStore>(), r.try_get<const ImageLight>(scene)).Name == worlds[index]) << fixture << "scene" << index;
    }
    expect(images[0] != images[1]) << fixture;
}

const auto ImageFixtures = Fixtures / "ImageFormats";

// Reference the image as the material's normal map to trigger its upload.
DecodedImageF32 UploadedImage(Fixture &f, state::Entity material, state::Entity image) {
    f.Do(action::object::UpdateMaterial<uint32_t>{material, uint16_t(offsetof(PBRMaterial, NormalTexture) + offsetof(TextureInfo, Slot)), f.R.get<const Image>(image).Slot});
    auto *texture = TextureOf(f.R.Resources.get<const TextureStore>(), {image});
    DecodedImageF32 read{.Width = uint32_t(texture->width()), .Height = uint32_t(texture->height())};
    const auto region = MTL::Region::Make2D(0, 0, read.Width, read.Height);
    read.Pixels.resize(size_t(read.Width) * read.Height * 4);
    if (texture->pixelFormat() == MTL::PixelFormatRGBA16Float) {
        std::vector<_Float16> halves(read.Pixels.size());
        texture->getBytes(halves.data(), read.Width * 4 * sizeof(_Float16), region, 0);
        std::ranges::copy(halves, read.Pixels.begin());
    } else {
        std::vector<uint8_t> bytes(read.Pixels.size());
        texture->getBytes(bytes.data(), read.Width * 4, region, 0);
        std::ranges::transform(bytes, read.Pixels.begin(), [](uint8_t b) { return b / 255.f; });
    }
    return read;
}

void ImageFormats(Fixture &f) {
    auto &r = f.R;
    const auto material = f.Created<Material>(action::object::AddMaterial{});
    std::optional<DecodedImageF32> png;
    for (const auto *file : {"Picture.png", "Picture.exr", "Picture.avif", "Picture.hdr"}) {
        const auto image = UploadedImage(f, material, f.AddImage(ImageFixtures / file));
        if (!png) png = image;
        expect(image.Width == png->Width && image.Height == png->Height) << file;
        // Radiance uses a shared exponent with eight truncated bits per color and implicit alpha one.
        const bool radiance = std::string_view{file} == "Picture.hdr";
        expect(image.Pixels.size() == png->Pixels.size()) << file;
        for (size_t i = 0; i < image.Pixels.size() && i < png->Pixels.size(); ++i) {
            expect(std::abs(image.Pixels[i] - (radiance && i % 4 == 3 ? 1.f : png->Pixels[i])) <= (radiance ? 2.f : .5f) / 255) << file << i;
        }
    }

    f.Add(action::object::AddMeshPrimitive{primitive::UVSphere{}, std::make_unique<MeshObjectCreateInfo>()});
    const auto viewport = FirstViewport(r);
    f.ShadeWithoutOverlays(viewport, ViewportShadingMode::Rendered);
    const auto scene = FrameScene(r);
    const auto unlit = f.Image();
    f.Do(action::scene::SetEnvironmentImage{scene, ImageFixtures / "Equirectangular.exr"});
    expect(SceneWorld(r.Resources.get<const EnvironmentStore>(), r.try_get<const ImageLight>(scene)).Name == "Equirectangular.exr");
    expect(f.Image() != unlit);
}

// Each file stores one picture, three blocks of color above three others, for another orientation.
bool ShowsPicture(const DecodedImageF32 &image) {
    constexpr std::array<std::array<int, 3>, 6> Blocks{{{220, 40, 40}, {40, 200, 60}, {50, 80, 220}, {230, 210, 40}, {200, 60, 200}, {240, 240, 240}}};
    if (image.Width != 24u || image.Height != 16u) return false;
    return std::ranges::all_of(std::views::iota(0u, 6u), [&](uint32_t i) {
        const auto *center = &image.Pixels[((i / 3 * 8 + 4) * 24 + i % 3 * 8 + 4) * 4];
        return std::ranges::all_of(std::views::iota(0u, 3u), [&](uint32_t c) { return std::abs(center[c] * 255.f - Blocks[i][c]) < 8.f; });
    });
}
// An opened picture is upright, and so are the files that an export writes for it. An image of a glTF file keeps its stored rows.
void PictureOrientation(Fixture &f, const std::filesystem::path &dir) {
    auto &r = f.R;
    f.Add(action::object::AddMeshPrimitive{primitive::Plane{}, std::make_unique<MeshObjectCreateInfo>()});
    const auto material = f.Created<Material>(action::object::AddMaterial{0u});
    for (const auto *file : {"Orientation1.jpg", "Orientation2.jpg", "Orientation3.jpg", "Orientation4.jpg", "Orientation5.jpg", "Orientation6.jpg", "Orientation7.jpg", "Orientation8.jpg", "Orientation6.hif", "Orientation6.heic"}) {
        const auto image = f.AddImage(ImageFixtures / file);
        expect(ShowsPicture(UploadedImage(f, material, image))) << file;
        const auto &store = r.Resources.get<const TextureStore>();
        expect(std::abs(store.Textures[store.Index.at(image)].FieldOfView - 2.f * std::atan(12.f / 26.f)) < 1e-5f) << file;
    }
    // A name that the document holds already has a number before its extension.
    const auto imported = [&](const std::filesystem::path &file, std::string_view stem, std::string_view extension) {
        return UploadedImage(f, material, f.Created<Image>(action::io::Load{file}, [&](const Image &image) { return image.Name.starts_with(stem) && image.Name.ends_with(extension); }));
    };
    constexpr std::array Exports{"Picture.gltf", "Picture.glb", "Picture.usda", "Picture.usdz"};
    for (const auto *name : Exports) f.Export(dir / name);
    for (const auto *name : Exports) expect(ShowsPicture(imported(dir / name, "Orientation6", ".heic"))) << name;
    std::filesystem::copy_file(ImageFixtures / "Orientation8.jpg", dir / "Orientation8.jpg");
    WriteFile(dir / "Stored.gltf", R"({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{}], "images": [{"uri": "Orientation8.jpg", "name": "Orientation8"}]})");
    const auto stored = imported(dir / "Stored.gltf", "Orientation8", "");
    expect(stored.Width == 16u && stored.Height == 24u);

    std::filesystem::create_directories(dir / "written");
    std::filesystem::copy_file(ImageFixtures / "Orientation1.jpg", dir / "Frame_1.jpg");
    std::filesystem::copy_file(ImageFixtures / "Orientation6.jpg", dir / "Frame_2.jpg");
    f.Do(action::object::AddImage{dir / "Frame_1.jpg", state::Null, true});
    graph::ImageExport images{dir / "written"};
    const auto written = images.WriteImage(r, FindActiveNode(r));
    expect(written == "./Frame_{frame}.png");
    for (const int frame : {1, 2}) {
        const auto file = dir / "written" / std::format("Frame_{}.png", frame);
        const auto decoded = File::Read(file).and_then([&](const auto &bytes) { return DecodeImageRgba32f(bytes, file.string(), FloatImageSamples::Stored); });
        expect(decoded && ShowsPicture(*decoded)) << frame;
    }
}

// Drawing and object/face picking agree on visibility across viewport and material culling policies.
void ViewportBackfacePolicy(Fixture &f) {
    auto &r = f.R;
    f.Add(action::object::AddMeshPrimitive{primitive::Plane{}, std::make_unique<MeshObjectCreateInfo>()});
    const auto viewport = FirstViewport(r);
    f.Do(action::UpdateOf<&ViewportDisplay::ShowOverlays>(viewport, false));
    f.Do(action::UpdateOf<&ViewportDisplay::XRayWireframe>(viewport, false));
    f.LookFrom(viewport, {0, -5, .1f});
    const auto material = f.Created<Material>(action::object::AddMaterial{0u});
    const auto scene = FrameScene(r);
    f.Do(action::scene::CollectionText{{}, "Plane", action::scene::CollectionText::FromSelection});
    const auto original = f.Image();
    using Eye = action::scene::SetViewportVisibility;
    f.Do(Eye{Eye::Hide, r.get<const CollectionView>(scene).Focus});
    expect(f.Image() != original && !PickObject(r, viewport, {32, 32}));
    f.Undo();
    expect(f.Image() == original && PickObject(r, viewport, {32, 32}));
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
    const auto zed = EntityNamed(r, "Zed"), group = EntityNamed(r, "Group"), item10 = EntityNamed(r, "item10"), item2 = EntityNamed(r, "Item2");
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
    {
        auto &tree = r.edit<OutlinerRows>(state::Document);
        std::vector<uint32_t> order;
        std::array members{group, item2};
        std::ranges::sort(members);
        state::IndexSet grouped;
        for (auto e : members) grouped.emplace(e);
        const auto branch = CollectionObjectRows(r, tree, members, order);
        expect(branch.size() == 3 && branch[1].Entity == item10 && branch[2].Entity == item2 && branch[2].Depth == 1);
        tree.Open.erase(group);
        const auto loose = UngroupedObjectRows(r, tree, grouped);
        expect(loose.size() == before.size() + 2 && loose.back().Entity == item10 && !loose.back().Depth);
        tree.ShowChildren = false;
        const auto flat = CollectionObjectRows(r, tree, members, order);
        expect(flat.size() == 2 && flat.back().Entity == item2 && !flat.back().Depth);
        tree.ShowChildren = true;
    }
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
    r.edit<OutlinerRows>(state::Document).Alphabetical = true;
    const auto sorted = rows() | std::views::drop(before.size()) | std::views::transform([&](state::Entity e) { return GetName(r, e); }) | std::ranges::to<std::vector>();
    expect(sorted == std::vector<std::string>{"Added", "Group", "Item2", "item10_1", "Zed", "item10"}) << file.string();
    expect(f.P->History.MaterializeLive() == document);
    r.edit<OutlinerRows>(state::Document).Alphabetical = false;
    expect_rows();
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
    expect(render_owner(source).GroupData.Count > 0u);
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
    f.Gesture(action::view::TransformElements{{.R = AngleAxis(std::numbers::pi_v<float> / 2.f, vec3{1.f, 0.f, 0.f})}});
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
    const auto linked = f.Add(action::object::DuplicateLinked{});
    expect(r.get<const ObjectGeometry>(linked).Entity == r.get<const ObjectGeometry>(skinned).Entity);
    expect(r.get<const BoundsRun>(r.get<const ObjectGeometry>(skinned).Entity).Entries.Count == 1u);
    f.Do(action::view::TransformSelection{Transform{.P = {2, 0, 0}}});
    f.Do(action::selection::Select{skinned});
    f.Do(action::view::PinObject{linked});
    expect(f.P->Replay());
    f.Do(action::object::SetVisible{false});
    f.Undo();
    expect(r.get<const WorkspaceFocus>(state::Document).PinnedObject == linked);
    f.Do(action::selection::Select{linked});
    f.Do(action::object::Delete{});
    expect(r.get<const WorkspaceFocus>(state::Document).PinnedObject == state::Null);
    f.Undo();
    const auto cube = f.AddCube();
    f.Do(action::object::SetVisible{false});
    const auto copy = f.Add(action::object::Duplicate{});
    expect(r.all_of<Hidden, Visibility>(copy));
    f.Do(action::object::SetParent{copy, cube});
    f.Do(action::object::SetVisible{true, copy});
    expect(r.all_of<Hidden>(copy) && r.get<const Visibility>(copy).Visible);
    f.Do(action::object::ClearParent{copy});
    expect(!r.all_of<Hidden>(copy));
    f.Do(action::object::Delete{});
    f.Undo();
    f.Do(action::selection::Select{cube});
    f.Do(action::object::SetVisible{true});
    f.EditAll(Element::Face);
    const auto mesh_entity = r.get<const ObjectGeometry>(cube).Entity;
    f.Stage(action::view::TransformElements{{.P = {0.f, 1.f, 0.f}}});
    expect(r.all_of<graph::TransformElements>(r.get<const graph::GraphNodes>(mesh_entity).Last));
    CheckLayout(f);
    f.CommitGesture();
    for (uint32_t i : {0u, 1u}) f.Do(action::selection::ApplyEditElementClick{i != 0, ElementHit{mesh_entity, *GetMesh(r, mesh_entity).FaceAt(i)}});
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

    // Reuse the first bone's slots for its neighbour's children so entity order differs from parent order.
    f.Undo();
    f.Do(action::bone::Add{});
    f.Do(action::selection::SelectBone{bones().front()});
    f.Do(action::bone::DeleteSelected{});
    f.Do(action::selection::SelectBone{bones().front()});
    for (uint32_t i = 0; i < 2u; ++i) f.Do(action::bone::Extrude{});
    const auto chain = bones();
    f.Do(action::selection::SelectBone{chain.front(), BoneSel::Body});
    for (const auto bone : chain | std::views::drop(1)) f.Do(action::selection::ExtendBoneActive{bone, BoneSel::Body, true});
    f.Do(action::bone::DuplicateSelected{});
    const auto &rig = r.get<const Armature>(r.get<const ArmatureObject>(armature).Entity).Bones;
    expect(boost::ut::fatal(chain.size() == 3u && rig.size() == 2u * chain.size() && drawn()));
    for (uint32_t i = 0; i < rig.size(); ++i) {
        expect(rig[i].ParentIndex == (i % chain.size() ? i - 1u : InvalidBoneIndex));
        expect(rig[i].RestWorld == rig[i % chain.size()].RestWorld);
    }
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

// Reports remain unread until the next committed action.
// Failed actions must preserve the document and history.
void ActionReports(Fixture &f) {
    const auto &reports = f.R.Resources.get<const action::Reports>();
    const auto &errors = f.R.Resources.get<const action::Errors>();
    action::AppendReports(f.R);
    const auto cube = f.AddCube();
    std::vector<action::Action> actions;
    actions.push_back(action::MakeAction(action::io::Load{"/nonexistent/Missing.gltf"}));
    actions.push_back(action::MakeAction(action::io::Load{UsdFixtures / "value_clips_a.usda"}));
    actions.push_back(action::MakeAction(action::scene::Remove{FrameScene(f.R)}));
    actions.push_back(action::MakeAction(action::mesh::Boolean{}));
    actions.push_back(action::MakeAction(action::io::Load{UsdFixtures / "primvars.usda"}));
    actions.push_back(action::MakeAction(action::io::Load{UsdFixtures / "material_variants.usda"}));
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

uint32_t PlacedMaterial(Fixture &f, state::Entity object, uint32_t slot = 0) {
    const auto &record = PlacedInstance(f, object);
    const auto &gpu = f.R.Resources.get<const GpuBuffers>();
    return InstancePrimitiveMaterials(f.Store(), gpu, f.Store().Get(record.Mesh).PrimitiveMaterials, record.MaterialOffset)[slot];
}

// Leave the reports of the save for the caller.
void SaveReporting(Fixture &f, const std::filesystem::path &file) { (void)project::Do(*f.P, action::MakeAction(action::io::SaveUsd{.Path = file})); }

auto SaveAndOpenUsd(Fixture &f, const std::filesystem::path &file) {
    SaveReporting(f, file);
    f.Audit();
    auto stage = usd::Open(file);
    expect(fatal(stage.has_value())) << file.string();
    return std::move(*stage);
}

// Return a bit for each channel above one half at the center of the image: 1 for blue, 2 for green and 4 for red.
int CenterColor(Fixture &f) {
    const auto bytes = f.Image();
    const auto *p = bytes.data() + (64 * 32 + 32) * 4;
    return (int(p[2]) > 128) * 4 + (int(p[1]) > 128) * 2 + (int(p[0]) > 128);
}

// Sample in playback order and across jumps, including a return to an earlier frame.
void CheckFrames(Fixture &f, std::initializer_list<std::pair<double, double>> samples, auto value) {
    for (const auto &[frame, expected] : samples) {
        f.Do(action::timeline::SetFrame{frame});
        const double actual = value();
        expect(std::abs(actual - expected) < 1e-5) << "frame" << frame << "expected" << expected << "got" << actual;
    }
}

state::Entity AddSubdivision(GraphFixture &f, state::Entity mesh) {
    const auto source = f.R.get<const graph::GeometryGraph>(mesh).DisplayNode;
    const auto sub = f.Append(mesh, graph::KindOf<graph::SubdivisionSurface>);
    f.Route(mesh, {source, sub});
    return sub;
}

const SurfaceFrame &AdaptiveFrame(Fixture &f) {
    const auto &frame = f.R.get<const Viewport>(FirstViewport(f.R)).Surfaces;
    expect(fatal(frame && !frame->Fixed && frame->ExtraMeshlets && frame->ExtraNodes));
    for (const auto &[key, draw] : frame->Draws) {
        const auto &geometry = frame->Geometry(draw);
        const auto *record = frame->Records.Find<MeshRecord>(draw.RecordId);
        expect(fatal(record && geometry.Meshlets.Count && frame->Sampled(draw.RecordId, key.Mesh) == &geometry));
        const auto &display = record->Display;
        expect(display.Bases.SurfaceSlot == frame->Output.Streams.Slot && display.Bases.Meshlets == geometry.Meshlets.Offset && display.LodNodes == geometry.FirstNode);
        for (auto slot : draw.Slots) expect(frame->DrawId(slot, draw.Input->StoreId) == draw.RecordId);
    }
    return *frame;
}

state::Entity SurfaceObject(Fixture &f, state::Entity mesh) {
    for (const auto [object, geometry] : f.R.view<const ObjectGeometry>().each())
        if (geometry.Entity == mesh) return object;
    throw std::runtime_error("Missing surface object");
}

// A physical reader keeps polygons while the shaded placement still uses its cage.
void WithSurfaceCollider(Fixture &f, state::Entity mesh, auto &&check) {
    using Motion = action::physics::SetMotionType;
    const auto faces = GetMesh(f.R, mesh).FaceCount();
    const auto object = SurfaceObject(f, mesh);
    // Set the mesh shape before the first physics update. These fixtures include flat patches.
    f.R.emplace<ColliderShape>(object, ColliderShape{physics::TriangleMesh{}, mesh});
    f.R.emplace<ColliderPolicy>(object, ColliderPolicy{.LockedKind = true});
    f.Commit("Add surface collider");
    if (Render) {
        const auto &evaluated = f.R.get<const EvaluatedMesh>(mesh);
        expect(evaluated.Deferred.Shared() && !RecordOf(f.R, mesh).MeshletData.Count && !RecordOf(f.R, mesh).GroupData.Count);
        expect(SurfaceMesh(f.R, mesh) != mesh && GetMesh(f.R, SurfaceMesh(f.R, mesh)).FaceCount() == faces);
        check();
    }
    f.Do(Motion{Motion::Type::None, object});
    expect(GetMesh(f.R, mesh).FaceCount() == faces);
}

void SkinningMethods(GraphFixture &f, const std::filesystem::path &dir) {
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
        color3f[] primvars:displayColor = [(1,0,0),(0,1,0),(0,0,1)] (interpolation = "varying")
        uniform token[] skel:joints = ["B","A"]
        normal3f[] normals = [(0.6,0,0.8),(0.6,0,0.8),(0.6,0,0.8)] (interpolation = "faceVarying")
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
        const auto &buffers = f.R.Resources.get<const GpuBuffers>();
        const auto root = buffers.Instances.RecordBuffer.GetSpan<InstanceRecord>()[f.R.get<const RenderInstance>(object).BufferIndex].FirstPosition;
        const auto actual = buffers.PosedPositions.Buffer.GetSpan<vec3>()[root + 2u];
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
    const auto sub = AddSubdivision(f, mesh);
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Boundary>(sub, BoundaryInterpolation::EdgeAndCorner));
    const auto vp = FirstViewport(f.R);
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(sub, 1u));
    const auto fixed = Live::Frame(f);
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(sub, graph::SubdivisionSurface::Auto));
    expect(f.R.get<const EvaluatedMesh>(mesh).Deferred.Levels == 1u);
    const auto check_poses = [&](bool shared) {
        if (!Render) return;
        const auto &frame = AdaptiveFrame(f);
        expect(fatal(frame.Draws.size() == (shared ? 1u : 2u)));
        if (shared) {
            expect(frame.Draws.at(mesh).Slots.size() == 2u);
            return;
        }
        expect(frame.Draws.begin()->second.RecordId != frame.Draws.rbegin()->second.RecordId);
        const auto original = f.R.Resources.get<const GpuBuffers>().Instances.RecordBuffer.GetSpan<InstanceRecord>();
        for (const auto &[key, draw] : frame.Draws) {
            expect(fatal(draw.Slots.size() == 1u));
            const auto slot = draw.Slots.front();
            const auto *instance = frame.Instances.Find<InstanceRecord>(slot);
            expect(instance && instance->FirstPosition == InvalidOffset && instance->ArmatureDeformOffset == InvalidOffset);
            const vec3 target = original[slot].ArmatureDeformOffset & DualQuaternionBit ? vec3{-.35355338f, 1.767767f, 0} : vec3{-.5f, 1, 0};
            const auto corners = frame.Output.Corners.GetSpan<uint32_t>(draw.Corners);
            const auto positions = frame.Output.Positions.GetSpan<vec3>();
            expect(std::ranges::any_of(corners, [&](auto v) { return Length(positions[v] - target) < 1e-5f; }));
            const auto *row = frame.Rows.Find<OpAttributeRef>(draw.RecordId);
            expect(fatal(row && row[ColorColumn].Values.ValuesSlot == frame.Output.Values.Slot));
            const auto colors = frame.Output.Values.GetSpan<vec3>({row[ColorColumn].Values.Offset + draw.Corners.Offset, draw.Corners.Count});
            expect(std::ranges::any_of(colors, [](vec3 c) { return c.z > .99f; }));
            // Both poses rotate the authored positive X component toward Y.
            const auto normals = frame.Output.Normals.GetSpan<vec3>(draw.Corners);
            expect(std::ranges::all_of(normals, [](vec3 n) { return n.x > .2f && n.y > .2f && n.z > .6f; })) << normals.front().x << normals.front().y << normals.front().z;
        }
    };
    check_poses(false);
    WithSurfaceCollider(f, mesh, [&] {
        check_poses(false);
        f.Do(action::UpdateOf<&ArmatureModifier::DualQuaternion>(object, true));
        check_poses(true);
        f.Undo();
        check_poses(false);
    });
    f.Do(action::UpdateOf<&ViewportDisplay::LodErrorPixels>(vp, 0.f));
    if (Render) expect(f.Image() == fixed);
    f.Do(action::UpdateOf<&ViewportDisplay::LodErrorPixels>(vp, 1.f));
    f.Do(action::UpdateOf<&ArmatureModifier::DualQuaternion>(object, true));
    check_poses(true);
}

void ShapeEditing(GraphFixture &f, const std::filesystem::path &dir) {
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
    f.Gesture(action::view::TransformElements{{.P = {0, 1, 0}}});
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
    const auto sub = AddSubdivision(f, mesh);
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(sub, 1u));
    expect(record().CageDeform && !record().Morph.Count);
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(sub, graph::SubdivisionSurface::Auto));
    const auto checkPose = [&](float expected) {
        if (!Render) return;
        const auto &frame = AdaptiveFrame(f);
        expect(frame.Draws.at(mesh).FirstPosition != InvalidOffset);
        const auto points = frame.Output.Positions.GetSpan<vec3>();
        const auto [lo, hi] = std::ranges::minmax(points, {}, [](auto v) { return v.y; });
        expect(std::abs(.5f * (hi.y + lo.y) - expected) < 1e-5f) << expected << lo.y << hi.y;
    };
    checkPose(.75f);
    f.Do(action::timeline::SetFrame{1});
    checkPose(.5f);
    f.Do(action::timeline::SetFrame{2});
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(sub, 1u));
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
    SaveAndOpenUsd(f, dir / "jaw.usda");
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

// The numbers of a sequence have as many digits as its shortest one, whichever file is chosen.
void SequencePatterns(const std::filesystem::path &dir) {
    std::filesystem::create_directories(dir);
    for (int i = 1; i <= 12; ++i)
        for (const auto &file : {std::format("a.{}.vdb", i), std::format("b{:03}_v2.png", i), std::format("c{:03}.png", i), std::format("d.{}.1002.png", i)}) WriteFile(dir / file, "");
    for (const auto &[file, pattern] : {std::pair{"a.1.vdb", "a.{frame}.vdb"}, std::pair{"a.10.vdb", "a.{frame}.vdb"}, std::pair{"b010_v2.png", "b010_v{frame}.png"}, std::pair{"c012.png", "c{03frame}.png"}, std::pair{"d.12.1002.png", "d.{frame}.<UDIM>.png"}})
        expect(graph::SequencePattern(dir / file, std::string_view{pattern}.contains("UDIM")).value().filename() == pattern) << file;
}

// A file made here stands in for the model's.
void FaceAnimation(Fixture &f, const std::filesystem::path &dir) {
    const auto object = f.AddCube(), other = f.AddCube(), plain = f.AddCube(), dotted = f.AddCube();
    const auto mesh = f.R.get<const ObjectGeometry>(object).Entity;
    const auto edit = [&](state::Entity e, uint32_t id, std::string name, bool remove = false) {
        f.Do(action::animation::EditShape{f.R.get<const ObjectGeometry>(e).Entity, id, 0, std::make_unique<std::string>(name), 1, remove});
    };
    for (const auto *name : {"chin", "Jaw_Open", "eyeLookUpLeft", "EYE BLINK LEFT"}) edit(object, 0, name);
    edit(other, 0, "face|blendShape1.mouthSmile_R");
    edit(plain, 0, "jawOpenWide");
    edit(dotted, 0, "Head.eyeBlink.L");
    const auto shape_of = [](std::string_view name) { return uint32_t(std::ranges::find(ml::FaceShapes, name) - ml::FaceShapes.begin()); };
    using Targets = std::vector<std::pair<uint32_t, uint32_t>>;
    expect(action::animation::FaceTargets(f.R, object) == Targets{{shape_of("jawOpen"), 1}, {shape_of("eyeBlinkLeft"), 3}});
    expect(action::animation::FaceTargets(f.R, other) == Targets{{shape_of("mouthSmileRight"), 0}});
    expect(action::animation::FaceTargets(f.R, plain).empty());
    expect(action::animation::FaceTargets(f.R, dotted) == Targets{{shape_of("eyeBlinkLeft"), 0}});
    f.Do(action::animation::SetWeight{object, 1, .25f});

    constexpr size_t Keys{4};
    std::vector<float> weights(Keys * ml::FaceShapes.size());
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = float(i) / 1024;
    const auto value = [&](size_t key, std::string_view shape) { return weights[key * ml::FaceShapes.size() + shape_of(shape)]; };
    const auto file = dir / "speech.face";
    expect(File::WriteAtomic(file, std::as_bytes(std::span{weights})).has_value());
    const auto apply = [&] { f.Do(action::animation::ApplyFace{std::make_unique<std::vector<state::Entity>>(std::vector{object, other, plain}), file, std::make_unique<std::string>("Hello")}); };
    const auto keys = [&](state::Entity e, uint32_t target, std::string_view shape) {
        const auto *clip = animation::ActiveClip(f.R, e);
        const auto *channel = clip ? clip->Find(WeightTarget(target)) : nullptr;
        if (!expect(channel && channel->Times.size() == Keys)) return;
        for (size_t key = 0; key < Keys; ++key) {
            expect(channel->Values()[key] == value(key, shape));
            expect(channel->Times[key] == double(key) / ml::FaceRate);
        }
    };
    apply();
    keys(object, 1, "jawOpen");
    keys(object, 3, "eyeBlinkLeft");
    keys(other, 0, "mouthSmileRight");
    expect(animation::ActiveClip(f.R, object)->Channels.size() == 2u && !animation::ActiveClip(f.R, plain));
    expect(f.R.get<const Animations>(state::Document).Names.back() == "Hello");
    // The weight set before the first animation stays the rest of the second.
    const auto rest = [&] { return animation::ActiveClip(f.R, object)->Find(WeightTarget(1))->Rest; };
    apply();
    expect(rest() == std::vector{.25f});
    // A new animation starts from the rest, and a weight set under it is the rest of the animation applied next.
    const auto weight = [&] { return f.R.Resources.get<const GpuBuffers>().MorphWeightBuffer.Get(f.R.get<const MorphWeightRange>(object).Weights)[1]; };
    f.Do(action::timeline::SetFrame{2});
    expect(weight() != .25f);
    f.Do(action::animation::AddAnimation{"Other"});
    expect(weight() == .25f);
    f.Do(action::animation::SetWeight{object, 1, .5f});
    apply();
    expect(rest() == std::vector{.5f});
    for (int i = 0; i < 4; ++i) f.Undo();

    // Between a request and its result, one target loses its name, another gains one, and an object is deleted.
    const auto id = [&](uint32_t target) { return RecordOf(f.R, mesh).Shapes[target].Primary.Id; };
    edit(object, id(1), "mouth");
    edit(object, id(0), "jawOpen");
    f.Do(action::nodes::DeleteItems{{other}});
    apply();
    keys(object, 0, "jawOpen");
    keys(object, 3, "eyeBlinkLeft");
    expect(!animation::ActiveClip(f.R, object)->Find(WeightTarget(1)));

    // glTF keeps the names, and holds the keys in its own channel for weights.
    std::vector<float> packed;
    for (size_t key = 0; key < Keys; ++key) packed.append_range(std::array{value(key, "jawOpen"), .25f, 0.f, value(key, "eyeBlinkLeft")});
    expect(gltf::SaveGltf(dir / "face.glb", f.R).has_value());
    f.Do(action::io::LoadGltf{dir / "face.glb"});
    bool found = false;
    for (const auto [e, geometry] : f.R.view<const ObjectGeometry>().each()) {
        const auto &shapes = RecordOf(f.R, geometry.Entity).Shapes;
        if (geometry.Entity == mesh || shapes.size() != 4) continue;
        found = true;
        expect(std::ranges::equal(shapes, std::array{"jawOpen", "mouth", "eyeLookUpLeft", "EYE BLINK LEFT"}, {}, [](const BlendShape &shape) { return std::string_view{shape.Primary.Name}; }));
        const auto &clips = f.R.get<const AnimationClips>(e).Clips;
        expect(!clips.empty() && clips.back().Channels.size() == 1u && clips.back().Channels[0].Values() == packed);
    }
    expect(found);
}

// Return a cube with a shape, its material, a light and a camera.
std::array<state::Entity, 4> AddAnimated(Fixture &f) {
    const auto cube = f.AddCube(), mesh = f.R.get<const ObjectGeometry>(cube).Entity;
    f.Do(action::animation::EditShape{mesh, 0, 0, std::make_unique<std::string>("Smile"), 1, false});
    const auto material = f.Created<Material>(action::object::AddMaterial{0u, mesh});
    const auto light = f.Add(action::object::AddLight{std::make_unique<ObjectCreateInfo>()});
    return {cube, material, light, f.Add(action::object::AddCamera{std::make_unique<ObjectCreateInfo>()})};
}

// A value changed under one animation is exported, although another animation keys the field from an older value.
void ExportedRest(Fixture &f, const std::filesystem::path &dir) {
    auto &r = f.R;
    const auto [cube, material, light, camera] = AddAnimated(f);
    struct Field {
        const char *Name;
        state::Entity Owner;
        ChannelTarget Target;
        std::function<void(float)> Set;
        float Value;
    };
    const std::vector<Field> fields{
        {"weight", cube, WeightTarget(0), [&](float v) { f.Do(action::animation::SetWeight{cube, 0, v}); }, .5f},
        {"material", material, animation::Target<&PBRMaterial::MetallicFactor>(), [&](float v) { f.Do(action::object::UpdateMaterial<float>{material, uint16_t(offsetof(PBRMaterial, MetallicFactor)), v}); }, .25f},
        {"light", light, animation::Target<&SceneLight::Range>(), [&](float v) { f.Do(action::UpdateOf<&SceneLight::Range>(light, v)); }, 7.f},
        {"camera", camera, animation::Target<&CameraOptics::NearClip>(), [&](float v) { f.Do(action::UpdateOf<&CameraOptics::NearClip>(camera, v)); }, .75f},
        {"visibility", camera, animation::Target<&Visibility::Visible>(), [&](float v) { f.Do(action::object::SetVisible{v == 1.f, camera}); }, 0.f},
    };
    const auto read = [&](state::Entity owner, const ChannelTarget &target) {
        float value = -1.f;
        animation::ReadField(r, owner, target, {&value, 1});
        return value;
    };
    f.Do(action::animation::AddAnimation{"First"});
    for (const auto &field : fields) f.Do(action::animation::InsertKey{{field.Owner, field.Target}});
    f.Do(action::animation::AddAnimation{"Second"});
    for (const auto &field : fields) {
        expect(read(field.Owner, field.Target) != field.Value) << field.Name;
        field.Set(field.Value);
        expect(read(field.Owner, field.Target) == field.Value) << field.Name;
    }
    const std::set<state::Entity> before{std::from_range, r.view<const AnimationClips>()};
    expect(gltf::SaveGltf(dir / "rest.glb", r).has_value());
    f.Do(action::io::LoadGltf{dir / "rest.glb"});
    for (const auto &field : fields) {
        bool found = false;
        for (const auto [e, clips] : r.view<const AnimationClips>().each()) {
            if (before.contains(e) || !std::ranges::any_of(clips.Clips, [&](const auto &clip) { return clip.Find(field.Target); })) continue;
            found = true;
            expect(read(e, field.Target) == field.Value) << field.Name << read(e, field.Target);
        }
        expect(found) << field.Name;
    }
}

// A USD attribute has its keys, and its default is its rest, wherever the playhead is.
void ExportedUsdRest(Fixture &f, const std::filesystem::path &dir) {
    auto &r = f.R;
    const auto [cube, material, light, camera] = AddAnimated(f);
    f.Add(action::object::AddMeshPrimitive{primitive::UVSphere{.Slices = usd::ShapeSegments, .Stacks = usd::ShapeSegments / 2u}, std::make_unique<MeshObjectCreateInfo>()});
    const auto sphere = *r.view<const primitive::UVSphere>().begin();
    const auto scene = *r.view<const Scene>().begin();
    f.Do(action::scene::SetEnvironmentImage{scene, UsdFixtures / "package_texture.png"});
    struct Field {
        std::string_view Type, Name;
        state::Entity Owner;
        ChannelTarget Target;
        std::function<void(float)> Set;
    };
    const std::vector<Field> fields{
        {"SkelAnimation", "blendShapeWeights", cube, WeightTarget(0), [&](float v) { f.Do(action::animation::SetWeight{cube, 0, v}); }},
        {"Shader", "inputs:metallic", material, animation::Target<&PBRMaterial::MetallicFactor>(), [&](float v) { f.Do(action::object::UpdateMaterial<float>{material, uint16_t(offsetof(PBRMaterial, MetallicFactor)), v}); }},
        {"SphereLight", "inputs:specular", light, animation::Target<&SceneLight::Specular>(), [&](float v) { f.Do(action::UpdateOf<&SceneLight::Specular>(light, v)); }},
        {"Camera", "fStop", camera, animation::Target<&CameraOptics::FStop>(), [&](float v) { f.Do(action::UpdateOf<&CameraOptics::FStop>(camera, v)); }},
        {"Sphere", "radius", sphere, animation::Target<&primitive::UVSphere::Radius>(), [&](float v) { f.Do(action::UpdateOf<&primitive::UVSphere::Radius>(sphere, v)); }},
        {"Camera", "visibility", camera, animation::Target<&Visibility::Visible>(), [&](float v) { f.Do(action::object::SetVisible{v == 1.f, camera}); }},
        // The rest is the object's transform. An edit of it leaves the keyed pose.
        {"Camera", "xformOp:translate", camera, animation::Target<&Transform::P>(), [&](float v) { f.Do(action::UpdateOf<&Transform::P>(camera, vec3{v == 1.f ? 0.f : 1.f, 0.f, 0.f})); }},
        {"DomeLight", "inputs:intensity", scene, animation::Target<&ImageLight::Intensity>(), [&](float v) { f.Do(action::UpdateOf<&ImageLight::Intensity>(scene, v)); }},
        {"DomeLight", "inputs:color", scene, animation::Target<&ImageLight::Tint>(), [&](float v) { f.Do(action::UpdateOf<&ImageLight::Tint>(scene, vec3{v})); }},
        {"DomeLight", "xformOp:orient", scene, animation::Target<&ImageLight::Rotation>(), [&](float v) { f.Do(action::UpdateOf<&ImageLight::Rotation>(scene, AngleAxis(1.f - v, vec3{0, 1, 0}))); }},
    };
    const auto key = [&](double frame, float value) {
        f.Do(action::timeline::SetFrame{frame});
        for (const auto &field : fields) {
            field.Set(value);
            f.Do(action::animation::InsertKey{{field.Owner, field.Target}});
        }
    };
    // The first key's value becomes the rest.
    key(1, 1.f);
    key(11, .5f);
    for (const auto &field : fields) {
        std::vector<float> now(field.Target.Count);
        expect(animation::ReadField(r, field.Owner, field.Target, now) && now.front() != 1.f) << field.Name;
    }
    const auto stage = SaveAndOpenUsd(f, dir / "rest.usda");
    const auto read = [&](const Field &field) {
        for (const auto prim : usd::Descendants(usd::Root(stage))) {
            const auto at = usd::TypeName(prim) == field.Type ? usd::AttributeOf(prim, field.Name) : std::nullopt;
            if (!at || !usd::IsAuthored(*at)) continue;
            expect(usd::TimeSamples(*at).size() == 2u) << field.Type << field.Name;
            if (const auto v = usd::Get<float>(*at)) return *v;
            if (const auto v = usd::Get<double>(*at)) return float(*v);
            if (const auto v = usd::Get<usd::Float3>(*at)) return (*v)[0];
            if (const auto v = usd::Get<usd::Double3>(*at)) return float((*v)[0]);
            if (const auto v = usd::Get<usd::Token>(*at)) return v->Text == "inherited" ? 1.f : 0.f;
            if (const auto v = usd::GetArray<float>(*at)) return v->Elements.front();
            // An environment at rest has the orientation of a dome light.
            if (const auto v = usd::Get<usd::Quatd>(*at)) return std::abs(Dot(quat{float(v->Real), float(v->Imaginary[0]), float(v->Imaginary[1]), float(v->Imaginary[2])}, ToQuat(usd::DomeToImage))) > 1.f - 1e-5f ? 1.f : 0.f;
        }
        return -1.f;
    };
    for (const auto &field : fields) expect(read(field) == 1.f) << field.Type << field.Name << read(field);
}

// Write a box whose material reads the shaders S and T of a second stage: S for its emission and T for its color.
void WriteLookStage(const std::filesystem::path &dir, std::string_view shaders) {
    WriteFile(dir / "mat.usda", shaders);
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
}

void ImageSequence(Fixture &f, const std::filesystem::path &dir) {
    SequencePatterns(dir / "patterns");
    WriteLookStage(dir, R"(#usda 1.0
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
        WriteFile(dir / name, "", png);
    };
    write("a.png", 0xff0000ff);
    write("b.1001.png", 0xff00ff00);
    write("c.0008.1001.png", 0xffff0000);
    write("c.0009.1001.png", 0xff00ffff);
    const auto start = *f.P->History.Present;
    f.Do(action::io::Load{dir / "sequence.usda"});
    const auto check = [&] {
        f.ShadeWithoutOverlays(FirstViewport(f.R), ViewportShadingMode::Rendered);
        CheckFrames(f, {{3.49, 4}, {3.5, 2}, {6, 5}, {8, 1}, {9, 6}, {3.5, 2}}, [&] { return CenterColor(f); });
    };
    check();
    SaveAndOpenUsd(f, dir / "sequence.usdz");
    f.Navigate(start);
    f.Do(action::io::Load{dir / "sequence.usdz"});
    check();
}

// Frame 2 stores its rows turned. The box has the color of the upper left block, which is red in the picture and blue in those rows.
void SequenceOrientation(Fixture &f, const std::filesystem::path &dir) {
    auto &r = f.R;
    std::filesystem::copy_file(ImageFixtures / "Orientation1.jpg", dir / "Frame_1.jpg");
    std::filesystem::copy_file(ImageFixtures / "Orientation6.jpg", dir / "Frame_2.jpg");
    WriteLookStage(dir, R"(#usda 1.0
def Material "Look" {
    def Shader "S" {
        uniform token info:id = "UsdUVTexture"
        float2 inputs:st = (0.1, 0.9)
        asset inputs:file = @Frame_{frame}.jpg@
        float3 outputs:rgb
    }
}
)");
    const auto image = f.Created<Image>(action::io::Load{dir / "sequence.usda"});
    f.ShadeWithoutOverlays(FirstViewport(r), ViewportShadingMode::Rendered);
    const auto color = [&] { return CenterColor(f); };
    CheckFrames(f, {{1, 4}, {2, 1}}, color);
    f.Do(action::object::AddImage{dir / "Frame_1.jpg", image, true});
    CheckFrames(f, {{1, 4}, {2, 4}}, color);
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
    CheckFrames(f, {{3, .625}, {2.99, .5}, {3.5, .625}}, [&] { return f.R.get<const primitive::Capsule>(e).Radius; });
    expect(std::abs(f.R.get<const primitive::Capsule>(e).Height - 3) < 1e-5);
    auto target = animation::Target<&primitive::Capsule::Height>();
    f.Do(action::animation::InsertKey{{e, target}});
    for (auto ext : {"stage.usda", "stage.usdc", "stage.usdz"}) {
        auto stage = SaveAndOpenUsd(f, dir / ext);
        auto prim = usd::PrimAt(stage, "/Piston");
        if (!expect(bool(prim))) return;
        auto a = usd::AttributeOf(*prim, "height");
        if (!expect(a && usd::HasSpline(*a))) return;
        expect(usd::CurveTimes(usd::ReadCurve(*a, 0, 1)).size() == 3);
        expect(usd::Get<double>(*prim, "radiusTop") == .25);
    }
}

// The start of a layer of four frames in metres with Y up.
constexpr std::string_view UsdHeader = "#usda 1.0\n(\n    endTimeCode = 4\n    metersPerUnit = 1\n    startTimeCode = 1\n    timeCodesPerSecond = 24\n    upAxis = \"Y\"\n)\n";
std::string ShaderPrim(std::string_view name, std::string_view type, std::string_view node, std::initializer_list<std::string> inputs) {
    auto text = std::format("    def Shader \"{}\" {{\n        uniform token info:id = \"ND_{}\"\n        {} outputs:out\n", name, node, type);
    for (const auto &input : inputs) text += "        " + input + '\n';
    return text + "    }\n";
}
// A material with the shaders named Surface and Volume as its outputs.
std::string MaterialPrim(std::string_view name, std::string_view shaders) {
    auto text = std::format("def Material \"{}\" {{\n", name);
    for (const auto &[output, shader] : {std::pair{"surface", "Surface"}, std::pair{"volume", "Volume"}})
        if (shaders.contains(std::format("Shader \"{}\"", shader))) text += std::format("    token outputs:mtlx:{}.connect = </{}/{}.outputs:out>\n", output, name, shader);
    return text.append(shaders) + "}\n";
}

void EditOutput(Fixture &f, const std::string &path, auto change) {
    auto next = std::make_unique<OutputDefinition>(*OutputAt(f.R, path));
    change(*next);
    f.Do(action::object::EditOutput{path, std::move(next)});
}

bool WriteOutput(Fixture &f, state::Entity viewport, const ProductRequest &job) {
    const auto result = WriteProducts(f.R, viewport, job);
    expect(result.has_value()) << (result ? "" : result.error());
    return result.has_value();
}

void OutputVariants(Fixture &f, const std::filesystem::path &dir) {
    WriteFile(dir / "variants.usda", R"(#usda 1.0
def Camera "A" {}
def Camera "B" {}
def RenderSettings "Source" {
    rel camera = </A>
}
def RenderSettings "Linked" {
    rel camera = </Source.camera>
}
def Xform "Render" (
    variants = { string take = "A" }
    prepend variantSets = "take"
) {
    def RenderProduct "Film" {}
    variantSet "take" = {
        "A" {
            over "Film" {
                token productName = "A.exr"
            }
        }
        "B" {
            over "Film" {
                token productName = "B.exr"
            }
            def RenderVar "Z" {
                uniform string sourceName = "cameraDepth"
                uniform token dataType = "float"
            }
        }
    }
}
)");
    f.Do(action::io::Load{dir / "variants.usda"});
    auto &r = f.R;
    const auto linked = [&] { return ResolveOutput(r, SelectOutput(r, "/Linked")).Fields.Camera; };
    expect(linked() == EntityNamed(r, "A"));
    EditOutput(f, "/Source", [&](auto &source) {
        source.Fields.Camera = EntityNamed(r, "B");
        source.Camera.reset();
    });
    expect(linked() == EntityNamed(r, "B"));
    f.Undo();
    expect(linked() == EntityNamed(r, "A"));
    f.Redo();
    expect(linked() == EntityNamed(r, "B"));
    const auto id = OutputId(r, "/Render/Film");
    const auto set = [&](const char *choice) {
        for (auto e : r.view<const ObjectKind, const usd::KeptPrims>())
            if (r.get<const usd::KeptPrims>(e).FindSet("/Render", "take")) {
                f.SelectVariant(e, "take", choice, "/Render");
                return;
            }
        expect(false);
    };
    EditOutput(f, "/Render/Film", [](auto &copy) { copy.ProductName = "editedA.exr"; });
    set("B");
    expect(r.get<const OutputDefinition>(id).ProductName == "B.exr" && OutputAt(r, "/Render/Z"));
    EditOutput(f, "/Render/Film", [](auto &copy) { copy.ProductName = "editedB.exr"; });
    set("A");
    expect(r.get<const OutputDefinition>(id).ProductName == "editedA.exr" && !OutputAt(r, "/Render/Z"));
    const auto to = dir / "takes.usda";
    const auto stage = SaveAndOpenUsd(f, to);
    for (const auto *choice : {"A", "B"}) {
        const auto saved = usd::Open(to, true, std::array{usd::VariantChoice{"/Render", "take", choice}});
        if (!expect(saved.has_value())) continue;
        const auto product = usd::PrimAt(*saved, "/Render/Film");
        if (expect(product.has_value())) expect(usd::Get<usd::Token>(*product, "productName")->Text == std::format("edited{}.exr", choice));
    }
}
void OutputJobs(Fixture &f, const std::filesystem::path &dir) {
    auto &r = f.R;
    f.Do(action::io::Load{UsdFixtures / "render_outputs.usda"});
    const auto vp = FirstViewport(r);
    const auto variables = [&] { return OutputTargets(r, OutputAt(r, "/Render/Film")->Links); };
    expect(variables() == std::vector<std::string>{"/Render/Beauty", "/Render/Z", "/Render/N", "/Render/ID"});
    expect(!ProductSettings(r, {.Pass = "/Render/OutsideJob"}));
    const auto cam = ResolveOutput(r, SelectOutput(r, "/Render/Shot", "/Render/Film")).Fields.Camera;
    f.Do(action::view::SetViewportShading{vp, ViewportShadingMode::Rendered});
    f.Do(action::view::SetLookThroughCamera{vp, cam, SelectOutput(r, "/Render/Shot", "/Render/Film", "/Render/Second", "/Render/Z")});
    if (Render) {
        const auto &image = r.get<const Viewport>(vp).OutputPixels;
        if (expect(image && image->UsedSize == 160 * 90 * 4)) {
            const auto z = image->GetSpan<float>();
            expect(std::isinf(z.front()) && std::abs(z[45 * 160 + 80] - 5.f) < .0001f);
        }
    }
    f.Do(action::view::AddViewport{});
    for (auto e : r.view<const ViewCameraState>())
        if (e != vp) {
            f.Do(action::view::SetLookThroughCamera{e, cam, SelectOutput(r, "/Render/Shot", "/Render/Film", "/Render/First")});
            if (Render) expect(&ViewBuffers(r, vp) != &ViewBuffers(r, e));
            break;
        }
    EditOutput(f, "/Render/Z", [](auto &v) { v.Path = "/Render/Depth"; });
    expect(variables()[1] == "/Render/Depth");
    expect(r.get<const ViewCameraState>(vp).Output.Variable == OutputId(r, "/Render/Depth") && PreviewField(r, vp).Source == OutputChannel::Depth);
    f.Undo();
    expect(variables()[1] == "/Render/Z");
    f.Redo();
    EditOutput(f, "/Render/Film", [](auto &p) { p.Names.back().Value = "last.exr"; });
    f.Do(action::object::AddOutput{"/Render/Film", OutputKind::Variable, OutputChannel::Alpha});
    expect(variables().back() == "/Render/alpha");
    const ProductRequest job{.Directory = dir / "frames", .Pass = "/Render/Second", .Frames = std::array{1, 2}};
    expect(!WriteProducts(r, vp, job, [](const auto &) { return false; }) && !std::filesystem::exists(job.Directory));
    EditOutput(f, "/Render/Utility", [](auto &p) { p.Links = std::vector<std::string>{"/Render/Outside"}; });
    expect(!DescribeProducts(r, vp, job));
    expect(DescribeProducts(r, vp, {.Settings = "active", .Product = "/Render/Film"}).has_value());
    f.Undo();
    for (auto name : {"f1.exr/file", "../file", "image.png", "f1.exr"}) {
        EditOutput(f, "/Render/Film", [&](auto &p) { p.Names.back().Value = name; });
        expect(!WriteProducts(r, vp, job) && !std::filesystem::exists(job.Directory));
        f.Undo();
    }
    EditOutput(f, "/Render/First", [](auto &p) { p.Links = std::vector<std::string>{"/Render/Second"}; });
    expect(!WriteProducts(r, vp, job) && !std::filesystem::exists(job.Directory));
    f.Undo();
    if (Render) {
        const auto original = f.P->History.Present;
        const auto choice = r.get<const ViewCameraState>(vp).Output;
        WriteOutput(f, vp, job);
        expect(f.P->History.Present == original && choice == r.get<const ViewCameraState>(vp).Output);
        expect(r.get<const TimelinePlayback>(state::Document).CurrentFrame == 1);
        const auto header = ReadImageFileHeader(job.Directory / "Render/Second/utility.0001.exr", "exr");
        expect(header && header->Width == 160 && header->Height == 54);
        for (const auto *pass : {"Render/First", "Render/Second"}) {
            for (auto name : {"f1.exr", "last.exr", "utility.0001.exr", "utility.0002.exr"})
                expect(std::filesystem::file_size(job.Directory / pass / name) > 0u);
            const auto rgb = DecodeExrLevelRgba16f(*File::Read(job.Directory / pass / "f1.exr"), 0, "Beauty");
            if (expect(rgb && rgb->Width == 160 && rgb->Height == 90))
                expect((rgb->Pixels[(45 * 160 + 80) * 4] > 0) == (std::string_view{pass} == "Render/Second"));
        }
        expect(!WriteProducts(r, vp, job));

        // The only animation is the filename. Each frame must start with the same ray samples.
        f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::RefinementFrames>(vp, 4u));
        f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(vp, true));
        const ProductRequest traced{.Directory = dir / "traced", .Settings = "active", .Product = "/Render/Film", .Frames = job.Frames};
        if (WriteOutput(f, vp, traced)) {
            const auto first = File::Read(traced.Directory / "f1.exr");
            expect(first && first == File::Read(traced.Directory / "last.exr"));
        }
    }
    const auto saved = SaveAndOpenUsd(f, dir / "outputs.usdc");
    const auto film = usd::PrimAt(saved, "/Render/Film");
    if (!expect(film.has_value())) return;
    expect(usd::Get<usd::Token>(*film, "productName", 2)->Text == "last.exr");
    expect(usd::Targets(*usd::RelationshipOf(*film, "orderedVars")) == variables());
    expect(usd::MetadataToken(usd::Root(saved), "renderSettingsPrimPath") == "/Render/Shot");
}

enum class SurfaceMovement { Rigid,
                             Deform,
                             Displace };

// The same camera and animated quad exercise polygon and adaptive RenderVars.
std::string OutputScene(std::optional<SurfaceMovement> motion = {}) {
    std::string scene = R"(#usda 1.0
(
    defaultPrim = "World"
    renderSettingsPrimPath = "/Render/Shot"
    metersPerUnit = 1
    startTimeCode = 1
    endTimeCode = 2
    timeCodesPerSecond = 24
    framesPerSecond = 24
    upAxis = "Y"
)
def Xform "World" {
    def Camera "Cam" {
        float focusDistance = 5
)";
    scene += motion ? "        float fStop = 4\n        double shutter:open = 0\n        double shutter:close = 0.5\n" : "        float fStop = 2\n";
    scene += R"(    }
    def Mesh "Actor" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0,1,2,3]
        float[] primvars:weight = [2,4,6,4] (interpolation = "vertex")
)";
    if (motion) scene += "        uniform token subdivisionScheme = \"catmullClark\"\n";
    else scene += R"(        uniform token subdivisionScheme = "none"
        rel material:binding = </World/Red>
        texCoord2f[] primvars:st = [(0,0),(1,0),(1,1),(0,1)] (interpolation = "faceVarying")
        int[] primvars:group = [16777217] (interpolation = "uniform")
)";
    if (motion == SurfaceMovement::Deform) scene += R"(        point3f[] points.timeSamples = {
            1: [(-1,-1,-5),(1,-1,-5),(1,1,-5),(-1,1,-5)],
            1.5: [(-1,-1,-5),(1,-1,-5),(1,1,-2),(-1,1,-5)],
            2: [(-1,-1,-5),(1,-1,-5),(1.2,1,-5),(-0.8,1,-5)]
        }
)";
    else scene += "        point3f[] points = [(-1,-1,-5), (1,-1,-5), (1,1,-5), (-1,1,-5)]\n";
    if (!motion || motion == SurfaceMovement::Rigid) scene += R"(        double3 xformOp:translate.timeSamples = {1:(0,0,0), 2:(0.1,0,0)}
        uniform token[] xformOpOrder = ["xformOp:translate"]
)";
    if (motion == SurfaceMovement::Displace) scene += R"(        rel material:binding = </World/Offset>
    }
    def Material "Offset" {
        token outputs:surface.connect = </World/Offset/Shader.outputs:surface>
        token outputs:displacement.connect = </World/Offset/Shader.outputs:displacement>
        def Shader "Shader" {
            uniform token info:id = "UsdPreviewSurface"
            float inputs:displacement.timeSamples = {1:0, 2:0.4}
            token outputs:surface
            token outputs:displacement
        }
)";
    scene += "    }\n";
    if (!motion) scene += R"(    def Points "Dots" {
        point3f[] points = [(2,2,-3), (0.4,0.3,-3)]
        float[] widths = [0.1,0.1]
        float[] primvars:weight = [7,9] (interpolation = "vertex")
        int[] primvars:group = [11,12] (interpolation = "vertex")
    }
    def BasisCurves "Strand" {
        uniform token type = "linear"
        int[] curveVertexCounts = [2]
        point3f[] points = [(-0.6,-0.2,-3), (-0.2,-0.2,-3)]
        float[] widths = [0.1,0.1]
        float[] primvars:weight = [10,14] (interpolation = "vertex")
        int[] primvars:group = [15,19] (interpolation = "vertex")
    }
    def Material "Red" {
        token outputs:surface.connect = </World/Red/P.outputs:surface>
        def Shader "P" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.8,0.2,0.1)
            color3f inputs:emissiveColor = (0.02,0.03,0.04)
            float inputs:roughness = 0.38
            float inputs:metallic = 0.27
            token outputs:surface
        }
    }
    def DistantLight "Light" {
        float inputs:intensity = 2
    }
)";
    scene += std::format(R"(}}
def Scope "Render" {{
    def RenderSettings "Shot" {{
        rel camera = </World/Cam>
        uniform int2 resolution = {}
        rel products = [</Render/Film>{}]
    }}
    def RenderProduct "Film" {{
        token productName = "{}.exr"
        rel orderedVars = [)",
                         motion ? "(161, 91)" : "(384, 197)", motion ? "" : ", </Render/png>, </Render/jpg>, </Render/webp>", motion ? "patch" : "all");
    std::string vars;
    const auto channel = [&](std::string_view leaf, std::string_view source, std::string_view type, bool primvar) {
        if (!vars.empty()) scene += ", ";
        scene += std::format("</Render/{}>", leaf);
        vars += std::format(R"(    def RenderVar "{}" {{
        uniform string sourceName = "{}"
        uniform token dataType = "{}"
        uniform token sourceType = "{}"
    }}
)",
                            leaf, source, type, primvar ? "primvar" : "raw");
    };
    channel("weight", "primvars:weight", "float", true);
    if (motion) {
        channel("Beauty", "Ci", "color3f", false);
        channel("motion", "motion", "vector3f", false);
    } else {
        channel("group", "group", "int", true);
        for (const auto &info : RenderVarPresets) channel(info.Leaf, info.Source, info.Type, info.Source == std::string_view{"st"});
    }
    scene += "]\n    }\n";
    if (!motion)
        for (std::string_view ext : {"png", "jpg", "webp"})
            scene += std::format(R"(    def RenderProduct "{0}" {{
        token productName = "image.{0}"
        rel orderedVars = [</Render/color>{1}]
    }}
)",
                                 ext, ext == "jpg" ? "" : ", </Render/alpha>");
    return scene + vars + "}\n";
}

void OutputChannelsTest(Fixture &f, const std::filesystem::path &dir) {
    WriteFile(dir / "channels.usda", OutputScene());
    auto &r = f.R;
    f.Do(action::io::Load{dir / "channels.usda"});
    const auto vp = FirstViewport(r);
    const ProductRequest job{.Directory = dir / "channels", .Settings = "active"};
    const auto description = DescribeProducts(r, vp, job);
    expect(description.has_value()) << (description ? "" : description.error());
    if (!description || !Render || !WriteOutput(f, vp, job)) return;

    // The many channels span multiple ZIP batches and a partial last block.
    auto bytes = File::Read(job.Directory / "all.exr");
    if (!expect(bytes.has_value())) return;
    const auto read = [&](const char *layer) {
        auto image = DecodeExrLevelRgba16f(*bytes, 0, layer);
        if (!expect(image && image->Width == 384 && image->Height == 197)) return 0.f;
        return float(image->Pixels[(98 * 384 + 192) * 4]);
    };
    const float direct = read("directDiffuse"), specular = read("directSpecular");
    expect(direct > 0 && specular > 0);
    expect(std::abs(read("baseColor") - .8f) < .001f);
    expect(std::abs(read(nullptr) - direct - specular - read("emission") - read("remainder")) < .001f);
    const auto load = [&](const char *name) {
        const auto bytes = File::Read(job.Directory / name);
        return DecodeImageRgba8(bytes ? std::span<const std::byte>{*bytes} : std::span<const std::byte>{}, name);
    };
    auto png = load("image.png"), webp = load("image.webp"), jpeg = load("image.jpg");
    expect(png && webp && jpeg && png->Pixels == webp->Pixels && jpeg->Width == 384 && jpeg->Height == 197);

    // A ray frame jitters its view separately from the sharp direct-light sample.
    f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::RefinementFrames>(vp, 2u));
    f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(vp, true));
    const ProductRequest traced{.Directory = dir / "lit", .Settings = "active", .Product = "/Render/Film"};
    if (WriteOutput(f, vp, traced)) {
        bytes = File::Read(traced.Directory / "all.exr");
        if (expect(bytes.has_value())) expect(read("directDiffuse") > 0);
    }
    f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(vp, false));
    const auto cam = ResolveOutput(r, SelectOutput(r, "/Render/Shot", "/Render/Film")).Fields.Camera;
    f.Do(action::view::SetViewportShading{vp, ViewportShadingMode::Rendered});
    for (const auto &[name, count, expected] : std::array<std::tuple<const char *, uint32_t, float>, 5>{{{"st", 2, .5f}, {"weight", 1, 4.f}, {"tangent", 3, 1.f}, {"motion", 3, 12.88f}, {"group", 1, 0.f}}}) {
        f.Do(action::view::SetLookThroughCamera{vp, cam, SelectOutput(r, "/Render/Shot", "/Render/Film", "", std::string{"/Render/"} + name)});
        const auto &buffer = r.get<const Viewport>(vp).OutputPixels;
        if (!expect(buffer && buffer->UsedSize == count * 384 * 197 * sizeof(float))) continue;
        const auto index = count * (98 * 384 + 192);
        if (name == std::string_view{"group"}) {
            const auto values = buffer->GetSpan<uint32_t>();
            expect(values[index] == 16777217u);
            expect(values[34 * 384 + 278] == 12u);
            expect(values[141 * 384 + 90] == 15u && values[141 * 384 + 126] == 19u);
        } else {
            const auto values = buffer->GetSpan<float>();
            expect(std::abs(values[index] - expected) < .02f) << name << values[index];
            if (name == std::string_view{"weight"}) {
                expect(std::abs(values[34 * 384 + 278] - 9.f) < .001f);
                expect(std::abs(values[141 * 384 + 105] - 12.f) < .1f);
            }
        }
    }
}

void OutputMattes(Fixture &f, const std::filesystem::path &dir) {
    std::string scene{UsdHeader};
    scene += MaterialPrim("Look", ShaderPrim("Volume", "token", "standard_volume", {"float inputs:density = 0.5"}));
    scene += R"(def Camera "Cam" {}
def Camera "Lens" {
    float fStop = 8
    float focusDistance = 2
}
def Cube "Front" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    double size = 0.5
    rel material:binding = </Surface>
    double3 xformOp:translate = (0, 0, -1.5)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
def Material "Surface" {
    token outputs:surface.connect = </Surface/P.outputs:surface>
    def Shader "P" {
        uniform token info:id = "UsdPreviewSurface"
        float inputs:opacity = 0.5
        uniform token inputs:opacityMode = "presence"
        token outputs:surface
    }
}
def Cube "Plate" {
    double size = 0.35
    double3 xformOp:translate = (0, 0, -6)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
def ParticleField3DGaussianSplat "Cloud" {
    point3f[] positions = [(0, 0, -1.5)]
    float3[] scales = [(0.1,0.1,0.1)]
    quatf[] orientations = [(1,0,0,0)]
    float[] opacities = [0.5]
    float3[] radiance:sphericalHarmonicsCoefficients = [(0,0,0)]
    uniform int radiance:sphericalHarmonicsDegree = 0
}
def Cube "Fog" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    rel material:binding = </Look>
    double size = 2
    double3 xformOp:translate = (0, 0, -3)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
def RenderSettings "Shot" {
    rel camera = </Cam>
    uniform int2 resolution = (101, 51)
    rel products = </Image>
}
def RenderProduct "Image" {
    token productName = "plate.png"
    rel orderedVars = [</color>, </alpha>]
}
def RenderVar "color" {
    uniform string sourceName = "Ci"
}
def RenderVar "alpha" {
    uniform token dataType = "float"
    uniform string sourceName = "a"
}
)";
    // Two meters of fog at extinction 0.5 transmit this fraction of the plate.
    const float through = std::exp(-1.f);
    struct Pass {
        const char *Name, *Prune, *Matte, *Hide;
        float Alpha;
    };
    const Pass passes[]{
        {"Mattes", "</Front>", "[</Fog>, </Cloud>]", "", .5f * through},
        {"Clear", "[</Fog>, </Front>]", "", "", 1.f},
        {"Near", "[</Fog>, </Cloud>]", "</Front>", "", .5f},
        {"Far", "[</Fog>, </Cloud>]", "</Plate>", "", .5f},
        {"Hidden", "[</Fog>, </Cloud>]", "", "</Plate>", .5f},
        {"ThroughFog", "</Cloud>", "</Fog>", "", .5f + .5f * through},
        {"HiddenFog", "[</Cloud>, </Plate>]", "", "</Fog>", .5f},
        {"Solid", "[</Fog>, </Cloud>]", "</Plate>", "</Front>", 0.f},
    };
    for (const auto &pass : passes) {
        const auto schema = pass.Name == std::string_view{"Mattes"} ? R"( (prepend apiSchemas = ["CollectionAPI:matte"]))" : "";
        scene += std::format("def RenderPass \"{}\"{} {{\n    rel renderSource = </Shot>\n    rel collection:prune:includes = {}\n", pass.Name, schema, pass.Prune);
        if (*pass.Matte) scene += std::format("    rel collection:matte:includes = {}\n", pass.Matte);
        if (*pass.Hide) scene += std::format("    rel collection:cameraVisibility:excludes = {}\n", pass.Hide);
        scene += "}\n";
    }
    WriteFile(dir / "mattes.usda", scene);
    f.Do(action::io::Load{dir / "mattes.usda"});
    if (!Render) return;
    const auto vp = FirstViewport(f.R);
    const auto check = [&](std::string pass, float center, state::Entity camera = state::Null) {
        const ProductRequest job{.Directory = dir / "mattes", .Pass = "/" + pass, .Camera = camera, .Overwrite = true};
        if (!WriteOutput(f, vp, job)) return;
        const auto bytes = File::Read(job.Directory / pass / "plate.png");
        if (!expect(bytes.has_value())) return;
        const auto image = DecodeImageRgba8(*bytes, "plate.png");
        if (!expect(image && image->Width == 101 && image->Height == 51)) return;
        const auto alpha = [&](int x, int y) { return uint8_t(image->Pixels[(y * 101 + x) * 4 + 3]); };
        if (camera == state::Null) expect(std::abs(alpha(50, 25) - 255.f * center) < 1.5f) << pass << int(alpha(50, 25));
        if (pass == "Clear") {
            expect(alpha(0, 0) == 0) << int(alpha(0, 0));
            expect(alpha(25, 25) > 0 && alpha(25, 25) < 64);
        }
        if (pass == "Solid") expect(alpha(0, 0) == 255);
        if (pass == "Near" || pass == "Far") expect(uint8_t(image->Pixels[(25 * 101 + 50) * 4]) > 0);
    };
    check("Clear", 1.f, EntityNamed(f.R, "Lens"));
    f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::RefinementFrames>(vp, 4u));
    for (bool traced : {false, true}) {
        f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(vp, traced));
        for (const auto &pass : passes) {
            const bool solid = pass.Name == std::string_view{"Solid"};
            if (solid) f.Do(action::UpdateOf<&RenderedLighting::Value, &PBRViewportLighting::WorldOpacity>(vp, 1.f));
            check(pass.Name, pass.Alpha);
            if (solid) f.Do(action::UpdateOf<&RenderedLighting::Value, &PBRViewportLighting::WorldOpacity>(vp, 0.f));
        }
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
    const auto image = ResolveOutput(f.R, SelectOutput(f.R, "/Shot", "/Crop"));
    const auto e = image.Fields.Camera;
    if (!expect(image.Valid && e != state::Null)) return;
    expect(image.Extent == uvec2{160, 180} && image.Fields.Shutter == ShutterMode::Camera);
    f.Do(action::timeline::SetFrame{2});
    for (auto [subject, name] : f.R.view<const Name>().each())
        if (name.Value == "Subject") f.Do(action::UpdateOf<&CameraOptics::FocusTarget>(e, subject));
    const auto &lens = f.R.get<const CameraOptics>(e);
    expect(!lens.Parallel && std::abs(lens.FocalLength() - .06f) < 1e-6f && std::abs(FocusDepth(f.R, e, lens) - 4.f) < 1.e-5f);
    f.Do(action::view::SetLookThroughCamera{FirstViewport(f.R), e, SelectOutput(f.R, "/Shot", "/Crop")});
    expect(ExactOutput(f.R, FirstViewport(f.R)));
    f.Do(action::animation::InsertKey{{e, animation::Target<&CameraOptics::Open>()}});
    f.Do(action::object::EditPlanes{e, action::object::EditPlanes::Add});
    f.Do(action::object::EditPlanes{e, action::object::EditPlanes::ToggleKey});
    f.Do(action::UpdateOf<&CameraOptics::ShiftX>(e, .004f));
    f.Undo();
    f.Redo();
    const auto saved = SaveAndOpenUsd(f, dir / "camera.usdc");
    const auto camera = usd::PrimAt(saved, "/Lens");
    if (!expect(camera.has_value())) return;
    expect(std::abs(usd::Get<float>(*camera, "focusDistance", 2).value_or(0) - 4.f) < 1e-5f);
    expect(std::abs(usd::Get<float>(*camera, "horizontalApertureOffset").value_or(0) - .04f) < 1e-6f);
    expect(std::abs(usd::Get<double>(*camera, "shutter:open", 1).value_or(0) + .123456789) < 1e-10);
    expect(usd::MetadataToken(usd::Root(saved), "renderSettingsPrimPath") == "/Shot");
}

void Strands(GraphFixture &f, const std::filesystem::path &file) {
    f.Do(action::io::Load{UsdFixtures / "strands.usda"});
    f.Do(action::timeline::SetFrame{2});
    for (auto mesh : f.R.view<const graph::GeometryGraph>()) {
        const auto source = f.R.get<const graph::GeometryGraph>(mesh).DisplayNode;
        if (!f.R.all_of<graph::Source>(source)) continue;
        f.Do(action::nodes::SetDisplay{mesh, f.Append(mesh, graph::KindOf<graph::SubdivideCurve>, {From(0u, source)})});
        f.Undo();
        f.Redo();
        break;
    }
    const auto saved = SaveAndOpenUsd(f, file);
    const auto cable = usd::PrimAt(saved, "/Cable"), drops = usd::PrimAt(saved, "/Drops"), ribbon = usd::PrimAt(saved, "/Ribbon");
    if (!expect(cable && drops && ribbon)) return;
    expect(usd::GetArray<int32_t>(*cable, "curveVertexCounts")->Elements[0] == 7);
    expect(usd::GetArray<float>(*cable, "widths")->Elements.size() == 3u);
    expect(usd::GetArray<int64_t>(*drops, "ids", 2)->Elements[1] == 4294967297);
    expect(usd::GetArray<usd::Float3>(*ribbon, "points", 1)->Elements.empty());
    expect(usd::GetArray<usd::Float3>(*ribbon, "points", 2)->Elements.size() == 2u);
}

// Splats behind a surface leave the drawn list once its depth is known, which changes no pixel.
void SplatViews(GraphFixture &f, const std::filesystem::path &file) {
    constexpr std::array Properties{"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"};
    constexpr uint32_t Before = 3000, Behind = 200, Count = Before + Behind;
    std::vector<std::array<float, Properties.size()>> splats(Count + 2 * Properties.size());
    std::mt19937 random{1};
    for (uint32_t i = 0; i < splats.size(); ++i) {
        std::array<float, 9> unit;
        for (auto &value : unit) value = float(random()) / float(random.max());
        const float x = unit[0] - .5f, z = unit[1] - .5f, depth = unit[2];
        // One group fits behind the plane in parallel and the farther one in perspective.
        const bool behind = i >= Before, far = behind && i % 2;
        const float y = far ? -500.f - 400.f * depth : behind ? -100.f - 300.f * depth :
                                                                .3f + .3f * depth;
        const float spread = far ? .12f * (8.f - y) : behind ? 1.2f :
                                                               3.f,
                    size = far ? std::log(.004f * (8.f - y)) : behind ? -3.f :
                                                                        -2.2f;
        splats[i] = {x * spread, y, z * spread, 3 * unit[3] - 1.5f, 3 * unit[4] - 1.5f, 3 * unit[5] - 1.5f, 4 * unit[6] - 1.f, size, size - .4f, size - .2f, 1.f, unit[7], unit[8], 0.f};
        // The last splats each have one undefined or infinite value.
        if (i >= Count) splats[i][(i - Count) / 2] = i % 2 ? NAN : INFINITY;
    }
    // An infinite value before the sigmoid is full opacity.
    splats[Count + 12] = splats[Count + 13];
    const auto write = [&](const std::filesystem::path &to, size_t count) {
        std::string text = std::format("ply\nformat binary_little_endian 1.0\nelement vertex {}\n", count);
        for (const auto *name : Properties) text += std::format("property float {}\n", name);
        WriteFile(to, text + "end_header\n", std::as_bytes(std::span{splats}.first(count)));
    };
    write(file, splats.size());

    auto &r = f.R;
    const auto cloud = f.Add(action::object::ImportMesh{file, std::make_unique<MeshObjectCreateInfo>()});
    const auto mesh = r.get<const ObjectGeometry>(cloud).Entity;
    expect(GetMesh(r, mesh).VertexCount() == Count);
    f.Add(action::object::AddMeshPrimitive{primitive::Plane{}, std::make_unique<MeshObjectCreateInfo>()});
    const auto viewport = FirstViewport(r);
    constexpr uvec2 Size{256, 256};
    for (const CameraLens &lens : {CameraLens{Perspective{.FieldOfViewRad = .6f, .FarClip = INFINITY, .NearClip = .01f}}, CameraLens{Orthographic{.Mag = {2, 2}, .FarClip = 450, .NearClip = 0}}}) {
        r.patch<ViewCameraState>(viewport, [&](auto &v) { v.Active = ViewCamera{vec3{0, 8, .001f}, vec3{}, lens}; });
        for (const bool selected : {false, true}) {
            if (selected) f.Do(action::selection::Select{cloud});
            else f.Do(action::selection::DeselectAll{});
            for (const auto mode : {ViewportShadingMode::Solid, ViewportShadingMode::MaterialPreview, ViewportShadingMode::Rendered}) {
                f.Do(action::view::SetViewportShading{viewport, mode});
                f.Image();
                const auto listed = [&] { return reinterpret_cast<const SplatListState *>(r.Resources.get<const GpuBuffers>().Splats->State.Contents().data())->Splats; };
                const auto image = f.Image(Size);
                const auto all = listed();
                r.edit<Viewport>(viewport).RenderRequested = true;
                expect(f.Image(Size) == image) << selected << int(mode);
                expect(selected || mode == ViewportShadingMode::Rendered || listed() < all) << int(mode) << listed() << all;
            }
        }
    }
    // Deleting the selected copies leaves the values of the originals.
    const auto values = [&] {
        const auto &meshes = f.Store();
        const auto id = GetMesh(r, mesh).GetStoreId();
        const auto rotations = meshes.VertexAttribute<vec4>(id, RotationName);
        const auto scales = meshes.VertexAttribute<vec3>(id, ScaleName), colors = meshes.VertexAttribute<vec3>(id, HarmonicName(0));
        return std::views::iota(0u, meshes.Get(id).Vertices.Count) | std::views::transform([&](uint32_t i) { return std::tuple{rotations[i], scales[i], colors[i]}; }) | std::ranges::to<std::vector>();
    };
    const auto original = values();
    f.EditAll(Element::Vertex);
    f.Do(action::mesh::Duplicate{});
    expect(values().size() == 2 * Count);
    f.Do(action::mesh::Delete{});
    expect(values() == original);

    // Undoing an opacity computed from the old one draws the old one again, without levels of detail to rebuild.
    f.Do(action::view::SetInteractionMode{InteractionMode::Object});
    const auto few = file.parent_path() / "few.ply";
    write(few, 600);
    const auto small = r.get<const ObjectGeometry>(f.Add(action::object::ImportMesh{few, std::make_unique<MeshObjectCreateInfo>()})).Entity;
    const auto shown = f.Image(Size);
    const auto start = *f.P->History.Present;
    const auto read = f.Append(small, "geompropvalue", {Text("geomprop", std::string{OpacityName}), Literal("default", 0.f)});
    f.AppendShown(small, graph::KindOf<graph::StoreNamedAttribute>, {Named(std::string{OpacityName}), From(1u, f.Append(small, "invert", {From("in", read)}))});
    const auto inverted = f.Image(Size);
    expect(inverted != shown);
    const auto end = *f.P->History.Present;
    f.Navigate(start);
    expect(f.Image(Size) == shown);
    f.Navigate(end);
    expect(f.Image(Size) == inverted);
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
    const auto prim = usd::PrimAt(saved, "/Base/Lever");
    if (!expect(prim && usd::ResetsTransformStack(*prim))) return;
    expect(std::abs(usd::Get<double>(*prim, "xformOp:rotateZ:wheel", 2).value_or(0.) - 540.) < 1.e-4);
    f.Do(action::io::Load{file});
    f.Do(action::timeline::SetFrame{2});
    expect(Length(WorldTransformOf(r, find("Lever"))->P - vec3{2, 0, 0}) < 1.e-6f);
}

constexpr std::string_view PatchHeader = "#usda 1.0\n(\n    metersPerUnit = 1\n    upAxis = \"Z\"\n)\n";

auto LoadSurface(Fixture &f, const std::filesystem::path &file, std::string_view source) {
    WriteFile(file, source);
    f.Do(action::io::Load{file});
    const auto nodes = f.R.view<const graph::SubdivisionSurface>();
    expect(fatal(nodes.size() == 1u));
    return std::pair{nodes.front(), f.R.get<const graph::GraphNode>(nodes.front()).Graph};
}

void AdaptiveViewport(Fixture &f, const std::filesystem::path &dir) {
    const auto [surface, mesh] = LoadSurface(f, dir / "patch.usda", std::string{PatchHeader} + R"(def Mesh "Patch" {
    uniform token subdivisionScheme = "catmullClark"
    int[] faceVertexCounts = [4,4,4,4]
    int[] faceVertexIndices = [0,1,4,3, 1,2,5,4, 3,4,7,6, 4,5,8,7]
    point3f[] points = [(-1,-1,0),(0,-1,0),(1,-1,0), (-1,0,0),(0,0,2),(1,0,0), (-1,1,0),(0,1,0),(1,1,0)]
}
)");
    const auto viewport = FirstViewport(f.R);
    const auto frame = [&] { return f.R.get<const Viewport>(viewport).Surfaces; };
    const auto inspect = [&](bool adaptive) {
        const auto indicators = [&](bool enable) {
            f.Do(action::UpdateOf<&ViewportDisplay::Selection, &SelectionOverlays::VertexNormals>(viewport, enable));
            f.Do(action::UpdateOf<&ViewportDisplay::Selection, &SelectionOverlays::FaceNormals>(viewport, enable));
        };
        indicators(true);
        auto normals = Live::Frame(f);
        if (Render && adaptive) expect(frame() && frame()->Indicators.Count<vec3>() == 2u * (25u + 16u));
        indicators(false);
        f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::Wireframe});
        auto wires = Live::Frame(f);
        if (Render) {
            const auto &cull = f.R.Resources.get<const GpuBuffers>().SceneCull;
            const auto &routes = cull.Routes.GetSpan<MeshletRouteState>({0, 1}).front();
            expect(routes.Counts[uint32_t(MeshletRoute::Wire)] && routes.Offsets.back() + routes.Counts.back() <= cull.Visible.Count<VisibleMeshlet>());
        }
        f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::Solid});
        return std::pair{std::move(normals), std::move(wires)};
    };
    f.Do(action::selection::SelectAll{});
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(surface, 1u));
    const auto [indicators, wires] = inspect(false);
    const auto before = Live::Frame(f);
    const auto faces = [&] { return GetMesh(f.R, mesh).FaceCount(); };
    expect(!frame() && faces() == 16u);
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(surface, graph::SubdivisionSurface::Auto));
    expect(faces() == 4u);
    expect(f.R.get<const EvaluatedMesh>(mesh).Deferred.Levels == 1u && SurfaceLevel(f.R, mesh) == 1u);
    expect(!RecordOf(f.R, mesh).GroupData.Count);
    // A much smaller copy needs fewer triangles, whether linked or independent.
    if (Render)
        for (bool linked : {true, false}) {
            const auto copy = linked ? f.Add(action::object::DuplicateLinked{}) : f.Add(action::object::Duplicate{});
            f.Do(action::UpdateOf<&Transform::S>(copy, vec3{.01f}));
            const auto &split = AdaptiveFrame(f);
            expect(fatal(split.Draws.size() == 2u));
            const auto &small = split.Draws.at(f.R.get<const ObjectGeometry>(copy).Entity);
            const auto &large = linked ? split.Draws.rbegin()->second : split.Draws.at(mesh);
            expect(small.Triangles.Count < large.Triangles.Count && small.Triangles.Count > 0u);
            f.Undo();
            f.Undo();
        }
    auto &capture = f.R.Resources.get<FrameState>().RenderingStill;
    for (uint32_t levels : {graph::SubdivisionSurface::Auto, 2u}) {
        if (levels == 2u) f.Do(action::UpdateOf<&graph::SubdivisionSurface::RenderLevels>(surface, levels));
        project::RenderSnapshot snapshot{*f.P};
        capture = true;
        Live::Frame(f);
        const bool deferred = levels == graph::SubdivisionSurface::Auto;
        expect(faces() == (deferred ? 4u : 64u));
        if (deferred) expect(f.R.get<const EvaluatedMesh>(mesh).Deferred.Levels == 2u);
        if (Render) expect(deferred ? frame() && !frame()->Fixed && frame()->Error == .25f && frame()->ExtraMeshlets : !frame());
        if (Render && deferred) {
            f.R.patch<ViewportDisplay>(viewport, [](auto &v) { v.ViewportShading = ViewportShadingMode::Wireframe; });
            Live::Frame(f);
            expect(frame() && frame()->Fixed && frame()->Output.Triangles.Count<uvec3>() == 128u);
        }
        capture = false;
        expect(snapshot.Restore().has_value());
    }
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::RenderLevels>(surface, graph::SubdivisionSurface::Auto));
    if (Render) {
        expect(frame() && frame()->ExtraMeshlets && frame()->ExtraNodes && f.Image() != before);
        const auto [normals, wireframe] = inspect(true);
        // Allow one quantization step for differences in stroke coverage at the edges.
        expect(indicators != before && std::ranges::equal(normals, indicators, [](auto x, auto y) { return std::abs(int(x) - int(y)) <= 1; }));
        expect(wireframe == wires);
    }
    const auto check_exact = [&](const char *name, uint32_t count) {
        expect(gltf::SaveGltf(dir / name, f.R).has_value());
        f.Do(action::UpdateOf<&ViewportDisplay::LodErrorPixels>(viewport, 0.f));
        expect(faces() == count);
        if (Render) {
            expect(frame() && frame()->Fixed && frame()->Output.Triangles.Count<uvec3>() == 32u);
            expect(f.Image() == before) << name;
        }
        f.Do(action::UpdateOf<&ViewportDisplay::LodErrorPixels>(viewport, 1.f));
    };
    check_exact("patch.glb", 4u);
    WithSurfaceCollider(f, mesh, [&] { check_exact("retained.glb", 16u); });
    f.Do(action::selection::SelectAll{});
    f.EnterEdit(Element::Face);
    expect(SurfaceMesh(f.R, mesh) != mesh && GetMesh(f.R, SurfaceMesh(f.R, mesh)).FaceCount() == 4u);
    if (Render) expect(frame() && frame()->ExtraMeshlets);
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::EditCage>(surface, false));
    expect(SurfaceMesh(f.R, mesh) == mesh && faces() == 16u);
    f.Do(action::view::SetInteractionMode{InteractionMode::Object});
    expect(faces() == 4u);
    f.Do(action::nodes::FreezeGraph{mesh});
    expect(faces() == 16u);
    f.Undo();
    expect(faces() == 4u);
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(surface, 1u));
    expect(!frame() && faces() == 16u);
    if (Render) expect(f.Image() == before);
}

void AdaptiveProduct(Fixture &f, const std::filesystem::path &dir, SurfaceMovement movement) {
    const bool deform = movement == SurfaceMovement::Deform, displaced = movement == SurfaceMovement::Displace;
    const auto name = deform ? "deform" : (displaced ? "displaced" : "surface");
    const auto [node, mesh] = LoadSurface(f, dir / std::format("{}-product.usda", name), OutputScene(movement));
    auto &r = f.R;
    const auto vp = FirstViewport(r);
    const auto camera = ResolveOutput(r, SelectOutput(r, "/Render/Shot", "/Render/Film")).Fields.Camera;
    const auto preview = [&](const char *name) {
        f.Do(action::view::SetLookThroughCamera{vp, camera, SelectOutput(r, "/Render/Shot", "/Render/Film", "", std::string{"/Render/"} + name)});
    };
    f.Do(action::view::SetViewportShading{vp, ViewportShadingMode::Rendered});
    const auto shutter = [&](float duration) {
        f.Do(action::UpdateOf<&ViewportDisplay::MotionBlur>(vp, std::optional{MotionBlur{.Shutter = duration, .Steps = 3}}));
    };
    shutter(deform || displaced ? .5f : 0.f);
    preview("weight");
    if (!Render) return;
    const auto live = [&]() -> const Viewport & { return r.get<const Viewport>(vp); };
    expect(fatal(live().OutputPixels && live().OutputPixels->UsedSize == 161 * 91 * sizeof(float)));
    const float weight = live().OutputPixels->GetSpan<float>()[45 * 161 + 80];
    expect(std::abs(weight - 4.f) < .02f) << weight;
    expect(AdaptiveFrame(f).Error <= .25f && live().Surfaces->Draws.at(mesh).Tiles.Count);
    // The primvar preview disables depth of field. Use Beauty for the aperture and shutter.
    preview("Beauty");
    const auto &frame = AdaptiveFrame(f);
    if (deform || displaced) expect(frame.ShutterSamples == 4u) << frame.ShutterSamples;
    if (deform) {
        // Only the intermediate pose bends.
        const auto swept = frame.Draws.at(mesh).Triangles.Count;
        shutter(0.f);
        const auto &sharp = AdaptiveFrame(f);
        expect(swept > sharp.Draws.at(mesh).Triangles.Count && !sharp.ShutterSamples);
        shutter(.5f);
    } else if (!displaced) {
        const auto eyes = frame.Output.Clips.GetSpan<mat4>(frame.Draws.at(mesh).Clips);
        expect(eyes.size() == 4u) << eyes.size();
        for (uint32_t i = 1; i < eyes.size(); ++i) {
            const auto &eye = *reinterpret_cast<const SceneViewUBO *>(live().SceneViewUBO.Contents().data() + GpuBuffers::SceneViewUboOffset(i));
            expect(eyes[i] != eyes[0] && eye.SurfaceMeshes == frame.Records.Slot());
        }
    }
    preview("motion");
    expect(fatal(live().Motion && live().Surfaces && !live().Surfaces->Fixed && live().OutputPixels && live().OutputPixels->UsedSize == 161 * 91 * 3 * sizeof(float)));
    const auto velocity = [&](uint32_t row) { return live().OutputPixels->GetSpan<float>()[3 * (row * 161 + (displaced ? 110 : 80))]; };
    const float pixels = velocity(45);
    expect((SurfaceMotionSlot(live()) != InvalidSlot) == (deform || displaced));
    if (deform || displaced) {
        if (deform) expect(velocity(25) > pixels + 1.f && velocity(65) < pixels - 1.f) << velocity(25) << pixels << velocity(65);
        else expect(std::abs(pixels - 30.f * .4f / 4.6f) < .01f) << pixels;
        expect(GetMesh(r, mesh).FaceCount() == 1u);
        f.Do(action::UpdateOf<&ViewportDisplay::LodErrorPixels>(vp, 0.f));
        expect(live().Surfaces && live().Surfaces->Fixed && std::abs(velocity(45) - pixels) < .001f) << velocity(45) << pixels;
        f.Do(action::UpdateOf<&ViewportDisplay::LodErrorPixels>(vp, 1.f));
    }
    if (!displaced) {
        f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(node, 1u));
        const float fixed = velocity(45);
        expect(fixed > 5.f && std::abs(pixels - fixed) < .001f) << pixels << fixed;
        f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(node, graph::SubdivisionSurface::Auto));
    }
    const ProductRequest job{.Directory = dir / name, .Settings = "active"};
    if (!WriteOutput(f, vp, job)) return;
    const auto bytes = File::Read(job.Directory / "patch.exr");
    if (!expect(bytes.has_value())) return;
    const auto image = DecodeExrLevelRgba16f(*bytes, 0, "Beauty");
    if (expect(image && image->Width == 161 && image->Height == 91)) {
        const auto center = float(image->Pixels[(45 * 161 + 80) * 4]);
        expect(std::isfinite(center) && center > 0 && center != float(image->Pixels.front())) << center;
    }
    expect(r.get<const EvaluatedMesh>(mesh).Deferred.Levels == 1u);
    if (deform) {
        // The sharp time is planar. A failure at the intermediate pose must
        // prevent publication of the product and still restore the playhead.
        const auto frame = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
        f.Do(action::UpdateOf<&ViewportDisplay::LodErrorPixels>(vp, 1.e-10f));
        const ProductRequest strict{.Directory = dir / "strict", .Settings = "active"};
        const auto failed = WriteProducts(r, vp, strict);
        expect(!failed && failed.error().contains("Render Levels") && !std::filesystem::exists(strict.Directory / "patch.exr"));
        expect(!r.Resources.get<const FrameState>().RenderingStill && frame == r.get<const TimelinePlayback>(state::Document).CurrentFrame);
        f.Do(action::UpdateOf<&ViewportDisplay::LodErrorPixels>(vp, 1.f));
    }
}

// Use the same UV texture as an emissive checker or a green-channel displacement ramp.
void AdaptiveTexture(GraphFixture &f, const std::filesystem::path &dir, bool displacement) {
    const auto file = dir / (displacement ? "height.usda" : "field-patch.usda");
    const auto name = file.stem().string() + ".png";
    // Only green is used for height. Red and blue perturb the checker independently.
    const std::array pixels{0xff1000ffu, 0xff10ff10u, 0xffff0010u, 0xffe0ffe0u};
    const auto png = EncodeImagePngRgba8(std::as_bytes(std::span{pixels}), 2, 2, name).value();
    WriteFile(dir / name, {reinterpret_cast<const char *>(png.data()), png.size()});
    const auto geometry = displacement ? R"(    uniform token subdivisionScheme = "catmullClark"
    uniform token interpolateBoundary = "edgeAndCorner"
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
    point3f[] points = [(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0)])" :
                                         R"(    uniform token subdivisionScheme = "none"
    int[] faceVertexCounts = [4,4]
    int[] faceVertexIndices = [0,1,4,3, 1,2,5,4]
    point3f[] points = [(-1,-1,0),(0,-1,0),(1,-1,0),(-1,1,0),(0,1,0),(1,1,0)]
    color3f[] primvars:displayColor = [(1,0,0),(0,0,1)] (interpolation = "uniform")
    float[] primvars:displayOpacity = [1,1] (interpolation = "uniform")
    int[] primvars:st:indices = [0,1,2,3, 0,1,2,3]
    normal3f[] normals = [(0.6,0,0.8),(0.6,0,0.8),(0.6,0,0.8),(0.6,0,0.8),
                         (-0.6,0,0.8),(-0.6,0,0.8),(-0.6,0,0.8),(-0.6,0,0.8)] (interpolation = "faceVarying"))";
    const auto output = displacement ? "token outputs:displacement.connect = </Paint/Pbr.outputs:displacement>" : "";
    const auto input = displacement ? "float inputs:displacement.connect = </Paint/Image.outputs:g>" : "color3f inputs:emissiveColor.connect = </Paint/Image.outputs:rgb>";
    WriteFile(file, std::string{PatchHeader} + std::format(R"(def Material "Paint" {{
    token outputs:surface.connect = </Paint/Pbr.outputs:surface>
    {}
    def Shader "Pbr" {{
        uniform token info:id = "UsdPreviewSurface"
        token outputs:surface
        token outputs:displacement
        {}
    }}
    def Shader "Image" {{
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @{}@
        float2 inputs:st.connect = </Paint/Uv.outputs:result>
        float3 outputs:rgb
        float outputs:g
        token inputs:sourceColorSpace = "raw"
        float4 inputs:scale = (1,0.2,1,1)
        float4 inputs:bias = (0,-0.05,0,0)
    }}
    def Shader "Uv" {{
        uniform token info:id = "UsdPrimvarReader_float2"
        string inputs:varname = "st"
        float2 outputs:result
    }}
}}
def Mesh "Sheet" (prepend apiSchemas=["MaterialBindingAPI"]) {{
    rel material:binding = </Paint>
    texCoord2f[] primvars:st = [(0,0),(1,0),(1,1),(0,1)] (interpolation = "faceVarying")
{}
}}
)",
                                                           output, input, name, geometry));
    f.Do(action::io::Load{file});
    const auto mesh = f.R.view<const EvaluatedMesh>().front();
    if (displacement) {
        if (!Render) return;
        const auto &out = AdaptiveFrame(f).Output;
        expect(out.Heights.UsedSize && !out.Offsets.UsedSize) << SurfaceDisplayStatus(f.R, mesh);
        const auto points = out.Positions.GetSpan<vec3>();
        const auto normal = f.Store().GetCornerNormalView(RecordOf(f.R, mesh).StoreId).FaceNormals[0];
        float error = 0.f;
        for (const auto p : points)
            error = std::max(error, std::abs(Dot(p, normal) - (.2f * std::clamp(p.x + .5f, 0.f, 1.f) - .05f)));
        expect(points.size() > 4u && error < 1e-5f) << points.size() << error;
        return;
    }
    const auto surface = AddSubdivision(f, mesh);
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Boundary>(surface, BoundaryInterpolation::EdgeAndCorner));
    const auto vp = FirstViewport(f.R);
    f.Do(action::UpdateOf<&ViewportDisplay::ShowOverlays>(vp, false));
    const auto frame = [&] { return f.R.get<const Viewport>(vp).Surfaces; };
    const auto show = [&](ViewportShadingMode mode, DebugChannel channel = DebugChannel::None) {
        f.Do(action::view::SetViewportShading{vp, mode});
        f.Do(action::UpdateOf<&ViewportDisplay::DebugChannel>(vp, channel));
        return Live::Frame(f);
    };
    using enum ViewportShadingMode;
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(surface, 1u));
    const auto reference = show(Rendered, DebugChannel::UvCoords0);
    const auto painted = show(Rendered);
    const auto solid = show(Solid);
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(surface, graph::SubdivisionSurface::Auto));
    expect(GetMesh(f.R, mesh).FaceCount() == 2u && f.R.get<const EvaluatedMesh>(mesh).Deferred.Levels == 1u);
    if (!Render) return;
    const auto adaptive = f.Image();
    expect(frame() && !frame()->Fixed && !frame()->Output.Values.UsedSize && solid != reference);
    expect(show(Rendered, DebugChannel::UvCoords0) == reference);
    expect(frame() && !frame()->Fixed && frame()->Output.Values.UsedSize >= 8u * sizeof(vec2));
    const auto sampled = show(Rendered);
    // A different perimeter tessellation can change one pixel of silhouette coverage.
    // Require the same checker color wherever the two images both cover the sheet.
    uint32_t coverage = 0;
    int error = 0;
    const auto clear = [](const auto &image, size_t i) { return std::equal(image.begin(), image.begin() + 3, image.begin() + i); };
    for (size_t i = 0; i < sampled.size(); i += 4) {
        if (clear(sampled, i) != clear(painted, i)) ++coverage;
        else
            for (uint32_t c = 0; c < 3; ++c) error = std::max(error, std::abs(int(sampled[i + c]) - int(painted[i + c])));
    }
    expect(coverage <= 1u && error <= 1 && painted != reference);
    // Both the authored normals and the UVs must stay split on the shared edge.
    expect(fatal(frame() && !frame()->Fixed && frame()->NormalInputs.UsedSize));
    const auto &out = frame()->Output;
    const auto normals = f.Store().GetCornerNormalView(RecordOf(f.R, mesh).StoreId);
    const auto expected = [&](uint32_t face) { return normals[normals.Connectivity.FaceRange(face).x]; };
    const auto points = out.Positions.GetSpan<vec3>();
    const auto corners = out.Corners.GetSpan<uint32_t>();
    const auto values = out.Values.GetSpan<vec2>();
    expect(fatal(values.size() == corners.size() && out.Normals.Count<vec3>() == corners.size() && out.CornerFaces.Count<uint32_t>() == corners.size()));
    uint32_t sides = 0;
    for (auto [v, face, uv, n] : std::views::zip(corners, out.CornerFaces.GetSpan<uint32_t>(), values, out.Normals.GetSpan<vec3>())) {
        expect(Length(n - expected(face)) < 1e-4f);
        if (std::abs(points[v].x) > 1.e-6f) continue;
        expect(std::abs(uv.x - float(1u - face)) < 1.e-6f);
        sides |= 1u << face;
    }
    expect(sides == 3u && Length(expected(0) - expected(1)) > 1.f);
    WithSurfaceCollider(f, mesh, [&] { expect(f.Image() == sampled && frame() && frame()->Output.Values.UsedSize); });
    expect(show(Solid) == adaptive && frame() && !frame()->Fixed);
    f.Do(action::UpdateOf<&ViewportDisplay::LodErrorPixels>(vp, 0.f));
    expect(f.Image() == solid);
}

void AdaptiveBatch(Fixture &f, const std::filesystem::path &dir) {
    const auto file = dir / "patches.usda";
    std::string stage = "#usda 1.0\n(metersPerUnit = 1)\n";
    stage += R"(def Material "Paint" {
    token outputs:surface.connect = </Paint/Surface.outputs:surface>
    def Shader "Surface" {
        uniform token info:id = "UsdPreviewSurface"
        float inputs:roughness.connect = </Paint/Reader.outputs:result>
        token outputs:surface
    }
    def Shader "Reader" {
        uniform token info:id = "UsdPrimvarReader_float"
        string inputs:varname = "crease_vert"
        float outputs:result
    }
}
)";
    constexpr std::array properties{
        "point3f[] points.timeSamples = {1: [(-1,-1,0),(0,-1,0),(0,1,0),(-1,1,0)], 2: [(-1,-1,0),(0,-1,0),(0,1,1),(-1,1,0)]}",
        "int[] cornerIndices = [0]\n    float[] cornerSharpnesses = [2.0]",
        "",
    };
    for (int i = 0; i < 3; ++i) {
        stage += std::format(R"(def Mesh "Sheet{1}" (prepend apiSchemas=["MaterialBindingAPI"]) {{
    rel material:binding = </Paint>
    {3}
    uniform token subdivisionScheme = "catmullClark"
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
    point3f[] points = [({0},-1,0),({1},-1,0),({1},1,{2}),({0},1,0)]
    color3f[] primvars:displayColor = [({2},0,0),({2},1,0),({2},1,1),({2},0,1)] (interpolation = "vertex")
    float[] primvars:displayOpacity = [1,0.75,1,0.75] (interpolation = "varying")
}}
)",
                             i - 1, i, i * 0.5, properties[i]);
    }
    WriteFile(file, stage);
    f.Do(action::io::Load{file});
    const auto nodes = f.R.view<const graph::SubdivisionSurface>() | std::ranges::to<std::vector>();
    if (!expect(nodes.size() == 3u)) return;
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(nodes.back(), 1u));
    if (!Render) return;
    const auto &frame = AdaptiveFrame(f);
    expect(fatal(frame.Draws.size() == 2u));
    uint32_t tile = 0, node = 0;
    for (const auto &[mesh, draw] : frame.Draws) {
        expect(draw.Meshlets.Offset == tile && draw.FirstNode == node);
        // Visibility uses draw-relative triangle IDs. The payload uses absolute buffer offsets.
        for (const auto &m : frame.Output.Meshlets.GetSpan<MeshletRecord>(draw.Meshlets)) {
            expect(m.LocalTriangleOffset == draw.Triangles.Offset + m.TriangleOffset && m.TriangleOffset + m.TriangleCount <= draw.Triangles.Count);
            expect(m.VertexOffset >= draw.Corners.Offset && m.VertexOffset + m.VertexCount <= draw.Corners.Offset + draw.Corners.Count);
        }
        const auto *row = frame.Rows.Find<OpAttributeRef>(draw.RecordId);
        expect(fatal(row && draw.Corners.Count));
        const auto field = [&](uint32_t column) { return Range{row[column].Values.Offset + draw.Corners.Offset, draw.Corners.Count}; };
        const auto red = f.Store().AttributeView<vec3>(f.Store().FindAttribute(draw.Input->StoreId, ColorName))[0].x;
        for (auto v : frame.Output.Values.GetSpan<vec3>(field(ColorColumn))) expect(std::abs(v.x - red) < 1.e-6f);
        const auto [lo, hi] = std::ranges::minmax(frame.Output.Values.GetSpan<float>(field(OpacityColumn)));
        expect(lo == .75f && hi == 1.f);
        tile += draw.Meshlets.Count;
        node += TreeNodeCount(draw.Meshlets.Count);
    }
    expect(tile == frame.Output.Meshlets.Count<MeshletRecord>() && node == frame.Output.Nodes.Count<LodNode>());
    const auto plain = f.R.get<const graph::GraphNode>(nodes.back()).Graph;
    expect(!frame.Records.Find<MeshRecord>(RecordOf(f.R, plain).StoreId));
    const auto viewport = FirstViewport(f.R);
    f.Do(action::timeline::SetFrame{2});
    f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::Wireframe});
    // Resolving the polygon wires must preserve display state on neighboring meshes too.
    const auto &wires = f.R.get<const Viewport>(viewport).Surfaces->Records;
    for (auto node : nodes) {
        const auto id = RecordOf(f.R, f.R.get<const graph::GraphNode>(node).Graph).StoreId;
        const auto *record = wires.Find<MeshRecord>(id);
        expect(bool(record) == (node != nodes.back()));
        const auto &display = (record ? *record : f.Store().Render().MeshRecords.Get({id, 1u})[0]).Display;
        expect(display.MeshletCount && (display.Flags & uint32_t(MeshletInstanceFlag::Wire)));
    }
    const auto emitter = f.R.get<const graph::GraphNode>(nodes[1]).Graph;
    f.Do(action::object::SetMeshLight{true, SurfaceObject(f, emitter)});
    f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::Rendered});
    f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(viewport, true));
    const auto &lit = f.R.get<const Viewport>(viewport);
    expect(lit.Rays && lit.Rays->InstanceCount() > 0u && lit.Surfaces && lit.Surfaces->Trace);
    if (expect(lit.Surfaces && !lit.Targets.MeshLightTrees.empty() && bool(lit.Targets.MeshLightTrees[0]))) {
        const auto tree = lit.Targets.MeshLightTrees[0]->GetSpan<MeshLightTree>()[1];
        const auto *light = lit.Surfaces->Sampled(RecordOf(f.R, emitter).StoreId, emitter);
        expect(light && tree.Count == light->Triangles.Count && tree.Area > 0.f);
        const auto &geometry = lit.Surfaces->Output;
        const auto grid = geometry.FiniteValues.GetSpan<uint32_t>();
        expect(fatal(!lit.Surfaces->Fixed && grid.size() == 20u && grid[0] == geometry.Values.Slot));
        expect(std::ranges::count(grid.subspan(4), std::bit_cast<uint32_t>(1.f)) == 1);
        expect(lit.Surfaces->Published.size() == 2u);
        for (const auto &[key, draw] : lit.Surfaces->Draws) {
            const auto triangles = lit.Surfaces->Geometry(draw).Triangles;
            const auto rays = geometry.RayIndices.GetSpan<uvec3>(triangles);
            const auto corners = geometry.Corners.GetSpan<uint32_t>();
            for (auto [tri, ray] : std::views::zip(geometry.Triangles.GetSpan<uvec3>(triangles), rays))
                expect(ray == uvec3{corners[tri.x], corners[tri.y], corners[tri.z]});
        }
    }
    f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(viewport, false));
    f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::Solid});
}

void AdaptiveMotion(Fixture &f, const std::filesystem::path &dir, bool animate_rules, bool rays) {
    const auto path = dir / (animate_rules ? "animated-rules.usda" : (rays ? "ray-patch.usda" : "animated-patch.usda"));
    const std::string boundary = animate_rules ? R"(token interpolateBoundary.timeSamples = {1: "edgeAndCorner", 3: "edgeOnly"})" : R"(uniform token interpolateBoundary = "edgeAndCorner")";
    std::string source{UsdHeader};
    source += R"(def Mesh "Patch" {
    uniform token subdivisionScheme = "catmullClark"
    )" + boundary +
        R"(
    normal3f[] normals (interpolation = "constant")
    normal3f[] normals.timeSamples = {1: [(1,0,0)], 3: [(-1,0,0)]}
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
    point3f[] points.timeSamples = {
        1: [(0,0,0),(1,0,0),(1,1,0),(0,1,0)],
        3: [(0,0,0),(1,0,0),(1,1,2),(0,1,2)]
    }
)";
    if (!rays) source += R"(    color3f[] primvars:displayColor (interpolation = "varying")
    color3f[] primvars:displayColor.timeSamples = {
        1: [(0,0,0),(0,1,0),(0,1,1),(0,0,1)],
        3: [(0,0,0),(0,1,0),(1,1,1),(0,0,1)]
    }
)";
    const auto [surface, mesh] = LoadSurface(f, path, source + "}\n");
    expect(f.R.get<const graph::SubdivisionSurface>(surface).CacheRules == animate_rules);
    const auto viewport = FirstViewport(f.R);
    if (rays) {
        f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::MaterialPreview});
        f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(viewport, true));
    }
    const auto plane = [](const SurfaceFrame &frame, double rise) {
        const auto points = frame.Output.Positions.GetSpan<vec3>();
        expect(!points.empty() && std::ranges::all_of(points, [&](vec3 p) { return std::abs(p.z - p.y * rise) < 1.e-5; })) << rise;
        return points;
    };
    uint64_t blas = 0, version = 0;
    store::Hash128 initial{};
    for (const double frame : {1., 3., 2., 1.}) {
        f.Do(action::timeline::SetFrame{frame});
        expect(GetMesh(f.R, mesh).FaceCount() == 1u);
        const bool round = animate_rules && frame == 3.;
        const auto &deferred = f.R.get<const EvaluatedMesh>(mesh).Deferred;
        expect(deferred.Levels && deferred.Rules.Boundary == (round ? BoundaryInterpolation::EdgeOnly : BoundaryInterpolation::EdgeAndCorner));
        if (!Render) continue;
        const auto &surface_frame = AdaptiveFrame(f);
        const auto &draw = surface_frame.Draws.at(mesh);
        if (initial == store::Hash128{}) initial = draw.Input->Topology;
        expect((draw.Input->Topology != initial) == round);
        const auto &out = surface_frame.Output;
        const auto points = plane(surface_frame, frame - 1.);
        if (round) expect(points.size() > 4u && std::ranges::all_of(points, [](vec3 p) { return p.x + p.y > .3f; }));
        else expect((points.size() == 4u) == (rays || frame == 1.));

        // USD subdivision ignores the animated authored normals. Only points
        // affect this planar sheet, and its BLAS survives the motion.
        if (rays) {
            expect(draw.Input->NormalChannel == InvalidOffset);
            const auto &view = f.R.get<const Viewport>(viewport);
            if (!expect(view.Rays && surface_frame.Trace)) continue;
            const auto id = std::bit_cast<uint64_t>(view.Rays->StructureOf(draw.Slots.front()));
            expect(id && (!blas || id == blas) && draw.GeometryVersion > version && draw.Triangles.Count == 2u)
                << frame << id << blas << draw.GeometryVersion << version << draw.Triangles.Count;
            blas = id;
            version = draw.GeometryVersion;
            continue;
        }
        const auto colors = out.Values.GetSpan<vec3>();
        expect(colors.size() == out.Corners.Count<uint32_t>());
        for (const auto &[v, color] : std::views::zip(out.Corners.GetSpan<uint32_t>(), colors)) {
            expect(std::abs(color.x - color.y * color.z * (frame - 1.) * .5) < 1.e-5) << frame;
            if (!round) expect(std::abs(color.y - points[v].x) < 1.e-5 && std::abs(color.z - points[v].y) < 1.e-5);
        }
    }
    if (!Render || animate_rules) return;
    if (rays) f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(viewport, false));
    f.Do(action::timeline::SetFrame{2});
    f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::MaterialPreview});
    f.Do(action::UpdateOf<&ViewportDisplay::MotionBlur>(viewport, std::optional{MotionBlur{.Shutter = 1.f, .Method = MotionBlurMethod::Fast}}));
    project::RenderSnapshot snapshot{*f.P};
    CapturedImage(f, viewport);
    const auto &view = f.R.get<const Viewport>(viewport);
    expect(view.RecordedPhase == RenderPhase::BlurFast);
    const auto count = plane(*view.Surfaces, 1.).size();
    for (auto [i, sample] : std::views::enumerate(view.BlurSurfaces))
        expect(sample && sample->MotionSlot() != InvalidSlot && plane(*sample, .5 + i).size() == count);
    expect(snapshot.Restore().has_value());
}

void AnimatedSurface(Fixture &f, const std::filesystem::path &dir) {
    const auto [surface, mesh] = LoadSurface(f, dir / "surface.usda", std::string{UsdHeader} + R"(def Mesh "Sheet" {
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
    const auto faces = [&] { return GetMesh(f.R, mesh).FaceCount(); };
    expect(faces() == 4u);
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(surface, 0u));
    f.Do(action::timeline::SetFrame{3});
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(surface, 1u));
    const auto check_plane = [&](state::Entity entity, float rise, float offset = 0.f) {
        const auto sheet = GetMesh(f.R, entity);
        for (const auto v : sheet.vertices()) {
            const auto p = test::Position(sheet, v);
            expect(std::abs(p.z - rise * p.y - offset) < 1.e-5f);
        }
    };
    check_plane(mesh, 2.f);
    // A fifth split crosses the first partially occupied block and leaves a gap in the handles.
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(surface, 5u));
    const auto cooked = f.R.Resources.get<const CookCount>().Nodes;
    for (const double frame : {2., 1., 2.5, 2.}) {
        f.Do(action::timeline::SetFrame{frame});
        check_plane(mesh, float(frame - 1));
    }
    expect(f.R.Resources.get<const CookCount>().Nodes == cooked);
    const auto sheet = GetMesh(f.R, mesh);
    expect(sheet.VertexCount() == 561u);
    const auto heat = f.Store().FindAttribute(sheet.GetStoreId(), "heat");
    expect(f.Store().GetAttribute(heat).Domain == AttributeDomain::Vertex && f.Store().AttributeView<float>(heat)[2] == 1.f);
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(surface, 1u));
    f.Do(action::selection::SelectAll{});
    f.EnterEdit(Element::Face);
    expect(faces() == 1u);
    const auto *preview = f.R.try_get<const graph::GraphPlacements>(mesh);
    expect(preview && preview->SurfacePreview && GetMesh(f.R, preview->MeshEntity).FaceCount() == 4u);
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(surface, 5u));
    {
        const auto &record = RecordOf(f.R, SurfaceMesh(f.R, mesh));
        expect(record.FaceData.Count == 1024u && record.Level0Count > ClusterLodPartitionSize);
        expect(record.MeshletData.Count == record.Level0Count && !record.GroupData.Count && record.LodNodes.Count);
    }
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Levels>(surface, 1u));
    f.Do(action::selection::SelectAll{});
    const auto preview_mesh = SurfaceMesh(f.R, mesh);
    f.Stage(action::view::TransformElements{{.P = {0.f, 0.f, 1.f}}});
    f.Stage(action::view::TransformElements{{.P = {0.f, 0.f, 2.f}}});
    check_plane(preview_mesh, 1.f, 2.f);
    f.CommitGesture();
    f.Do(action::mesh::Extrude{});
    expect(f.R.get<const graph::GeometryGraph>(mesh).DisplayNode == surface);
    expect(faces() == 5u);
    f.Do(action::view::SetInteractionMode{InteractionMode::Object});
    // Extrusion creates quads. Switching to Catmull-Clark makes the cage valid again.
    f.Do(action::UpdateOf<&graph::SubdivisionSurface::Scheme>(surface, SubdivisionScheme::CatmullClark));
    expect(faces() == 18u);
}

float FlagCornerX(Fixture &f) {
    // Switching the take can replace the mesh.
    for (const auto [e, geometry] : f.R.view<const ObjectGeometry>().each()) {
        if (GetName(f.R, e) == "Flag") return VertexPositions(f.Store(), GetMesh(f.R, geometry.Entity).GetStoreId(), std::array{2u}).front().x;
    }
    throw std::runtime_error("Missing flag");
}

void AnimatedGeometry(GraphFixture &f, const std::filesystem::path &file, state::Entity source) {
    const auto mesh = f.R.get<const graph::GraphNode>(source).Graph;
    CheckFrames(f, {{1, 2}, {2, 1}, {3, 2}}, [&] {
        size_t count = 0;
        for (const auto [_, group] : f.R.view<const graph::GraphPlacements>().each()) count += group.Transforms.size();
        return count;
    });
    f.Do(action::UpdateOf<&graph::GeometryCache::Speed>(source, .5f));
    expect(FlagCornerX(f) == 0);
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
    const auto flag = usd::PrimAt(saved, "/Flag"), crowd = usd::PrimAt(saved, "/Crowd");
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
    expect(FlagCornerX(f) == 0);
    const auto key = [&] { f.Do(action::animation::InsertKey{{source, animation::Target<&graph::GeometryCache::SourceTime>()}}); };
    key();
    f.Do(action::timeline::SetFrame{3});
    f.Do(action::UpdateOf<&graph::GeometryCache::SourceTime>(source, 0.f));
    key();
    f.Do(action::timeline::SetFrame{2});
    expect(FlagCornerX(f) == -.5f);
    f.Do(action::nodes::SetDisplay{mesh, f.Append(mesh, graph::KindOf<graph::TransformElements>, {From(0u, source), Set<&graph::TransformElements::Delta, &Transform::P>(vec3{1, 0, 0})})});
    expect(FlagCornerX(f) == .5f);
    apply(source, {Change::Operation::MakeStatic});
    expect(f.R.all_of<graph::Source>(source) && FlagCornerX(f) == .5f);

    // Replace one branch with generated points. The other still follows the cache.
    const auto part = f.R.get<const graph::GraphNode>(*f.R.view<const graph::CacheLink>().begin()).Graph;
    const auto place = f.R.get<const graph::GeometryGraph>(part).DisplayNode;
    From(0u, f.Append(part, graph::KindOf<primitive::Plane>))(f, place);
    const auto split = file.parent_path() / "split.usda";
    SaveReporting(f, split);
    auto &messages = f.R.Resources.get<action::Errors>().Messages;
    expect(messages.size() == 1 && messages.front().contains("separate instancers"));
    messages.clear();
    const auto stamp = std::filesystem::last_write_time(split);
    f.R.Resources.emplace<usd::ExportReview>(+[](const std::filesystem::path &, std::span<const std::string> losses) {
        expect(losses.front().contains("separate instancers"));
        return false;
    });
    SaveReporting(f, split);
    f.R.Resources.erase<usd::ExportReview>();
    expect(messages.empty() && std::filesystem::last_write_time(split) == stamp);
    const auto reopened = usd::Open(split);
    if (!expect(reopened.has_value())) return;
    const auto parent = usd::PrimAt(*reopened, "/Crowd");
    if (expect(parent.has_value())) expect(std::ranges::count(usd::Children(*parent), "PointInstancer", [](auto child) { return usd::TypeName(child); }) == 2);
}

void AnimatedClip(Fixture &f, const std::filesystem::path &file, state::Entity node) {
    const auto flag = [&] { return *f.R.view<const ObjectGeometry, const usd::KeptPrims>().begin(); };
    using Change = action::nodes::CacheChange;
    f.Do(action::nodes::EditCache{node, std::make_unique<Change>(Change{Change::Operation::Link, (UsdFixtures / "animated_geometry.usda").string(), "/Flag"})});
    expect(FlagCornerX(f) == 1);
    f.Undo();
    expect(FlagCornerX(f) == 2);
    auto sets = f.R.get<const usd::ValueClips>(flag()).Sets;
    sets.front().Active.back()[0] = 4;
    f.Do(action::animation::EditValueClips{flag(), std::move(sets)});
    expect(FlagCornerX(f) == 1);
    f.SelectVariant(flag(), "take", "still", "/Flag");
    expect(FlagCornerX(f) == 0);
    f.SelectVariant(flag(), "take", "wind", "/Flag");
    expect(FlagCornerX(f) == 1);
    const auto saved = SaveAndOpenUsd(f, file);
    const auto prim = usd::PrimAt(saved, "/Flag");
    if (!expect(prim.has_value())) return;
    expect(!usd::ClipSetsOf(*prim).empty());
    expect(usd::GetArray<usd::Float3>(*prim, "points", 3)->Elements[2][0] == 1);
    expect(usd::GetArray<int32_t>(*prim, "primvars:st:indices", 4)->Elements[0] == 1);
}

void AnimatedTopology(Fixture &f, const std::filesystem::path &file) {
    const auto source = file.parent_path() / "source.usda";
    std::filesystem::copy_file(UsdFixtures / "animated_topology.usda", source, std::filesystem::copy_options::overwrite_existing);
    f.Do(action::io::Load{source});
    const auto sources = f.R.view<const graph::CacheLink>();
    if (!expect(!sources.empty())) return;
    const auto mesh = f.R.get<const graph::GraphNode>(*sources.begin()).Graph;
    CheckFrames(f, {{4, 1}, {7, 0}, {6, 1}, {2, 0}, {4, 1}}, [&] { return GetMesh(f.R, mesh).FaceCount(); });
    const auto saved = SaveAndOpenUsd(f, file);
    const auto sheet = usd::PrimAt(saved, "/Sheet");
    if (!expect(sheet.has_value())) return;
    for (const auto name : {"points", "faceVertexCounts", "faceVertexIndices", "normals"}) {
        const auto attr = usd::AttributeOf(*sheet, name);
        if (expect(attr.has_value())) expect(usd::TimeSamples(*attr) == std::vector<double>{3, 4, 6, 7});
    }
    const auto stamp = std::filesystem::last_write_time(file);
    std::filesystem::rename(source, source.string() + ".offline");
    SaveReporting(f, file);
    std::filesystem::rename(source.string() + ".offline", source);
    auto &errors = f.R.Resources.get<action::Errors>().Messages;
    expect(!errors.empty() && errors.front().contains("Missing cache"));
    errors.clear();
    expect(std::filesystem::last_write_time(file) == stamp);
    f.Audit();
}

vdb::Topology FilledBricks(std::vector<vdb::Coord> origins) {
    const auto count = origins.size();
    return {.Bricks = std::move(origins), .Active = std::vector(count, vdb::FullBrick)};
}
void WriteVdb(const std::filesystem::path &file, std::span<const vdb::Topology> topologies, std::span<const vdb::Grid> grids, const auto &...values) {
    const auto words = [](const auto &grid) { return std::span{reinterpret_cast<const uint32_t *>(grid.data()), std::as_bytes(std::span{grid}).size() / sizeof(uint32_t)}; };
    expect(bool(File::WriteAtomic(file, vdb::Write(topologies, grids, std::array<std::span<const uint32_t>, sizeof...(values)>{words(values)...}).value())));
}

// A field that reads the grid of its name.
std::string FieldPrim(std::string_view name, std::string_view file) {
    return std::format("    def OpenVDBAsset \"{0}\" {{\n        asset filePath = @./{1}@\n        token fieldName = \"{0}\"\n    }}\n", name, file);
}
// Mean brightness of each 8x8 pixel block of a 64x64 image.
using PixelBlocks = std::array<float, 64>;
PixelBlocks BlocksOf(const std::vector<std::byte> &image) {
    PixelBlocks means{};
    for (uint32_t i = 0; i < 64 * 64; ++i) means[(i % 64) / 8 + i / 512 * 8] += float(image[i * 4 + 1]) / 64.f;
    return means;
}
float Apart(const PixelBlocks &a, const PixelBlocks &b) {
    float most = 0.f;
    for (size_t i = 0; i < a.size(); ++i) most = std::max(most, std::abs(a[i] - b[i]));
    return most;
}

// A cloud grows over its frames, until its cache holds one of them.
void VolumeSequence(Fixture &f) {
    auto &r = f.R;
    f.Do(action::io::Load{SourceDir / "external/usd-museum/geometry/volumes/volumes/volumes.usda"});
    const auto voxels = [&](double frame) {
        f.Do(action::timeline::SetFrame{frame});
        uint64_t sum = 0;
        const auto &store = r.Resources.get<const VolumeStore>();
        for (const auto [_, evaluated] : r.view<const EvaluatedMesh>().each())
            for (const auto &grid : f.Store().Get(evaluated.StoreId).Grids) sum += store.Lattices[FindGrid(store, grid.Content)->Lattice].ActiveVoxels;
        return sum;
    };
    const auto first = voxels(1), last = voxels(96), middle = voxels(49);
    expect(0 < first && first < middle && middle < last && voxels(1) == first) << first << middle << last;
    using Change = action::nodes::CacheChange;
    f.Do(action::timeline::SetFrame{49});
    for (const auto cache : SortedEntities(r.view<const graph::CacheLink>())) f.Do(action::nodes::EditCache{cache, std::make_unique<Change>(Change{Change::Operation::MakeStatic})});
    expect(voxels(1) == middle && voxels(96) == middle);
}

struct VolumeCoefficients {
    vec3 Extinction{}, Scattering{}, Emission{}, Phase{};
};
// Volumes of two bricks, whose materials scale grids directly or evaluate their coefficients per voxel.
void VolumeMaterials(Fixture &f, const std::filesystem::path &dir) {
    struct Voxel {
        float Density, Temperature;
    };
    constexpr std::array voxels{Voxel{.5f, .5f}, Voxel{.25f, 1.f}};
    std::array<std::vector<float>, 2> values;
    for (const auto &voxel : voxels) {
        values[0].insert(values[0].end(), vdb::BrickVoxels, voxel.Density);
        values[1].insert(values[1].end(), vdb::BrickVoxels, voxel.Temperature);
    }
    WriteVdb(dir / "fields.vdb", std::array{FilledBricks({{0, 0, 0}, {8, 0, 0}})}, std::array{vdb::Grid{{.Name = "density", .Class = vdb::GridClass::Fog}}, vdb::Grid{{.Name = "temperature", .Class = vdb::GridClass::Fog}}}, values[0], values[1]);
    struct Row {
        std::string Shaders; // Without shaders the volume has no material
        uint32_t Computed; // Grids evaluated per voxel
        VolumeCoefficients (*Expected)(const Voxel &);
    };
    const auto Temperature = ShaderPrim("Temperature", "float", "geompropvalue_float", {"string inputs:geomprop = \"temperature\""});
    const auto Square = Temperature + ShaderPrim("Square", "float", "multiply_float", {"float inputs:in1.connect = <../Temperature.outputs:out>", "float inputs:in2.connect = <../Temperature.outputs:out>"});
    const auto rows = std::to_array<Row>({
        {{}, 0, [](const Voxel &v) { return VolumeCoefficients{.Extinction = vec3{v.Density}, .Scattering = vec3{.18f * v.Density}}; }},
        {ShaderPrim("Volume", "token", "standard_volume", {"float inputs:density = 2", "color3f inputs:color = (.5, .25, 1)", "float inputs:anisotropy = .3", "float inputs:emission = 3", "string inputs:emission_field = \"temperature\""}),
         0, [](const Voxel &v) {
             const auto scattering = vec3{.5f, .25f, 1.f} * (2.f * v.Density);
             return VolumeCoefficients{vec3{2.f * v.Density}, scattering, vec3{3.f * v.Temperature}, scattering * .3f};
         }},
        // The temperature mixes a volume that absorbs with one that scatters, which need a grid per coefficient.
        {Square + ShaderPrim("Volume", "token", "volume", {"token inputs:vdf.connect = <../Mix.outputs:out>", "token inputs:edf.connect = <../Glow.outputs:out>"}) + ShaderPrim("Density", "float", "geompropvalue_float", {"string inputs:geomprop = \"density\""}) + ShaderPrim("Mix", "token", "mix_vdf", {"token inputs:fg.connect = <../Absorb.outputs:out>", "token inputs:bg.connect = <../Scatter.outputs:out>", "float inputs:mix.connect = <../Square.outputs:out>"}) + ShaderPrim("Absorb", "token", "absorption_vdf", {"vector3f inputs:absorption = (1, 2, 3)"}) + ShaderPrim("Scatter", "token", "anisotropic_vdf", {"vector3f inputs:scattering = (4, 2, 0)", "float inputs:anisotropy = -.5"}) + ShaderPrim("Color", "color3f", "convert_float_color3", {"float inputs:in.connect = <../Density.outputs:out>"}) + ShaderPrim("Glow", "token", "uniform_edf", {"color3f inputs:color.connect = <../Color.outputs:out>"}), 3, [](const Voxel &v) {
             const auto mix = v.Temperature * v.Temperature;
             const auto scattering = vec3{4.f, 2.f, 0.f} * (1.f - mix);
             return VolumeCoefficients{vec3{1.f, 2.f, 3.f} * mix + scattering, scattering, vec3{v.Density}, scattering * -.5f};
         }},
        // Every coefficient is a multiple of the density, so they share a grid.
        {Square + ShaderPrim("Volume", "token", "standard_volume", {"float inputs:density.connect = <../Square.outputs:out>", "color3f inputs:color = (0.25, 0.5, 1)", "float inputs:anisotropy = 0.5"}), 1, [](const Voxel &v) {
             const auto density = v.Density * v.Temperature * v.Temperature;
             const auto scattering = vec3{.25f, .5f, 1.f} * density;
             return VolumeCoefficients{vec3{density}, scattering, {}, scattering * .5f};
         }},
    });
    std::string text{UsdHeader};
    for (size_t i = 0; i < rows.size(); ++i) {
        text += std::format(R"(def Volume "V{0}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    double3 xformOp:translate = (0, {1}, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    {2}
    rel field:density = </V{0}/density>
    rel field:temperature = </V{0}/temperature>
)",
                            i, 20 * i, rows[i].Shaders.empty() ? "" : std::format("rel material:binding = </M{}>", i));
        for (const auto *field : {"density", "temperature"}) text += FieldPrim(field, "fields.vdb");
        text += "}\n" + (rows[i].Shaders.empty() ? "" : MaterialPrim(std::format("M{}", i), rows[i].Shaders));
    }
    WriteFile(dir / "materials.usda", text);
    f.Do(action::io::Load{dir / "materials.usda"});
    auto &r = f.R;
    const auto &store = r.Resources.get<const VolumeStore>();
    const auto fill_of = [&](size_t i) -> const VolumeFill & { return r.get<const MeshVolume>(r.get<const ObjectGeometry>(EntityNamed(r, std::format("V{}", i))).Entity).Fills.begin()->second; };
    // The coefficients of a row at a voxel, whose brick has one value.
    const auto coefficients = [&](size_t i, size_t voxel) {
        VolumeCoefficients sum;
        for (const auto &term : fill_of(i).Terms) {
            vec3 value{1.f};
            if (term.Grid != InvalidOffset) {
                const auto &grid = store.Grids[term.Grid];
                const auto topology = TopologyOf(store, grid.Lattice);
                const auto brick = std::ranges::find(topology.Bricks, vdb::Coord{8 * int(voxel), 0, 0}) - topology.Bricks.begin();
                value = ReadAs(grid.Type, BrickValue(grid, BrickValues(store, grid), brick * vdb::BrickVoxels));
            }
            sum.Extinction += value * term.Extinction;
            sum.Scattering += value * term.Scattering;
            sum.Emission += value * term.Emission;
            sum.Phase += value * term.Phase;
        }
        return sum;
    };
    const auto near = [](vec3 a, vec3 b) { return Length(a - b) <= 2e-3f * std::max(Length(b), .01f); };
    for (size_t i = 0; i < rows.size(); ++i) {
        expect(std::ranges::count_if(fill_of(i).Terms, [&](const auto &term) { return term.Grid != InvalidOffset && !store.Grids[term.Grid].Multiples.empty(); }) == rows[i].Computed) << i;
        for (size_t v = 0; v < voxels.size(); ++v) {
            const auto actual = coefficients(i, v), wanted = rows[i].Expected(voxels[v]);
            expect(near(actual.Extinction, wanted.Extinction) && near(actual.Scattering, wanted.Scattering) && near(actual.Emission, wanted.Emission) && near(actual.Phase, wanted.Phase)) << i << v;
        }
    }

    // Clicks and boxes select a volume where it is visible.
    const auto viewport = FirstViewport(r);
    f.Do(action::view::SetViewportShading{viewport, ViewportShadingMode::Rendered});
    f.LookFrom(viewport, {8, 24, 40}, {8, 24, 0});
    f.Image();
    const auto object = EntityNamed(r, "V1");
    expect(RunBoxSelect(r, viewport, {uvec2{2, 30}, uvec2{6, 34}}).empty() && RunBoxSelect(r, viewport, {uvec2{30, 30}, uvec2{34, 34}}) == std::vector{object});
    f.Do(action::selection::Pick{false, PickObject(r, viewport, uvec2{32, 32})});
    expect(r.all_of<Selected>(object));

    // The volume of an edited material changes with it.
    const auto material = *std::ranges::find_if(r.view<const graph::MaterialProgram>(), [&](state::Entity e) { return r.get<const Material>(e).Name == "M3"; });
    const auto surface = graph::SurfaceNodeOf(r, material);
    f.Do(action::nodes::Unlink{material, surface, graph::detail::VolumeSocket});
    expect(near(coefficients(3, 0).Scattering, vec3{.09f}));
    f.Do(action::nodes::AddMaterialVolume{material});
    f.Do(action::nodes::SetOpInput{graph::InputOf(r, surface, graph::detail::VolumeSocket).FromNode, "density", std::make_unique<action::nodes::OpInputValue>(action::nodes::OpLiteral{mx::Type::Float, {std::bit_cast<uint32_t>(4.f)}})});
    expect(near(coefficients(3, 0).Extinction, vec3{2.f}));
}

// Pairs of stages draw the same fog, still and through a shutter.
void VolumePairs(Fixture &f, const std::filesystem::path &dir) {
    std::vector<vdb::Coord> around;
    for (int i = 0; i < 27; ++i) around.push_back({8 * (i % 3 - 1), 8 * (i / 3 % 3 - 1), 8 * (i / 9 - 1)});
    // Eight metres per frame.
    WriteVdb(dir / "puff.vdb", std::array{FilledBricks({{0, 0, 0}}), FilledBricks(around)}, std::array{vdb::Grid{{.Name = "density", .Class = vdb::GridClass::Fog}}, vdb::Grid{{.Name = "vel", .Type = AttributeType::Vec3}, 1}}, std::vector(vdb::BrickVoxels, 1.f), std::vector(around.size() * vdb::BrickVoxels, vec3{192.f, 0.f, 0.f}));
    constexpr std::string_view Puff = R"(def Volume "Puff" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    rel material:binding = </Glow>
    rel field:density = </Puff/density>
    {}
{}{}}}
)";
    constexpr std::string_view Cube = R"({}
def Cube "Fog" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    rel material:binding = </Look>
    double size = 16
}}
)";
    const auto Glow = MaterialPrim("Glow", ShaderPrim("Volume", "token", "standard_volume", {"float inputs:density = .05", "string inputs:emission_field = \"density\"", "float inputs:emission = .1"}));
    const auto puff = [&](std::string_view motion) { return Glow + std::format(Puff, motion, FieldPrim("density", "puff.vdb"), FieldPrim("vel", "puff.vdb")); };
    const auto cube = [&](std::string_view light, std::string_view shaders) { return std::format(Cube, light) + MaterialPrim("Look", shaders); };
    const auto dome = [](float specular) { return std::format("def DomeLight \"Sky\" {{\n    float inputs:specular = {}\n}}", specular); };
    const auto Fog = ShaderPrim("Volume", "token", "standard_volume", {"float inputs:density = .1"});
    const auto Thin = ShaderPrim("Surface", "token", "open_pbr_surface_surfaceshader", {"float inputs:transmission_weight = 1", "bool inputs:geometry_thin_walled = true"});
    const std::array rows{
        // A velocity grid blurs a volume like a placement that moves as fast.
        std::array{puff("rel field:vel = </Puff/vel>"), puff("double3 xformOp:translate.timeSamples = {1: (0, 0, 0), 4: (24, 0, 0)}\n    uniform token[] xformOpOrder = [\"xformOp:translate\"]")},
        // Fog scatters the diffuse light of a dome.
        std::array{cube(dome(0.f), Fog), cube(dome(4.f), Fog)},
        // A thin wall has no interior to fill.
        std::array{cube(dome(1.f), Thin + Fog), cube(dome(1.f), Thin)},
    };
    const auto viewport = FirstViewport(f.R);
    const auto empty = f.P->History.Present.value();
    for (size_t i = 0; i < rows.size(); ++i) {
        std::array<std::vector<PixelBlocks>, 2> images; // Still, and with each method
        for (const size_t s : {0, 1}) {
            const auto file = dir / std::format("pair{}{}.usda", i, s);
            WriteFile(file, UsdHeader + rows[i][s]);
            f.Navigate(empty);
            f.Do(action::io::Load{file});
            f.ShadeWithoutOverlays(viewport, ViewportShadingMode::Rendered);
            f.LookFrom(viewport, {8, 4, 30}, {8, 4, 0});
            images[s].push_back(BlocksOf(f.Image()));
            for (const auto method : {MotionBlurMethod::Fast, MotionBlurMethod::FullSampling}) {
                f.Do(action::UpdateOf<&ViewportDisplay::MotionBlur>(viewport, std::optional{MotionBlur{.Shutter = 2.f, .Steps = 16, .Method = method}}));
                images[s].push_back(BlocksOf(CapturedImage(f, viewport)));
                if (!i) expect(Apart(images[s].back(), images[s][0]) > 20.f) << s << Apart(images[s].back(), images[s][0]);
            }
        }
        for (size_t k = 0; k < images[0].size(); ++k) expect(Apart(images[0][k], images[1][k]) < (k ? 4.f : .5f)) << i << k << Apart(images[0][k], images[1][k]);
    }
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

    SaveReporting(f, file);
    f.Audit();
    const auto copy = f.Created<Instance>(action::io::Load{file}, [](const Instance &instance) { return instance.Sets.size() == 2; });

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
    f.Do(action::selection::ApplyEditElementClick{false, ElementHit{geometry(a), *GetMesh(f.R, geometry(a)).FaceAt(0u)}});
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
    using Text = action::scene::CollectionText;
    f.Do(action::selection::Select{named("View")});
    f.Do(Text{{}, "Cameras", Text::FromSelection});
    const auto cameras = *f.R.view<const SceneCollection>().begin();
    f.Do(action::view::SetLookThroughCamera{viewport, named("View")});
    f.Do(action::selection::Select{prop});
    f.Do(action::view::TransformSelection{Transform{.P = {5, 0, 0}}});
    f.Do(action::scene::EditVariant{prop, std::make_unique<action::scene::VariantEdit>("/World/Prop", "size", "small", "compact")});
    f.SelectVariant(prop, "size", "large", "/World/Prop");
    const auto large = LocalAffine(f.R, prop).value();
    expect(large.Linear[0].x == 2.f && large.P.x == 0.f);
    expect(LocalAffine(f.R, named("Box"))->Linear[1].y == 3.f);
    expect(named("View") != state::Null && LookThroughCamera(f.R, viewport) == named("View"));
    expect(ResolveCollection(f.R, {cameras}).Contains(f.R, named("View")));
    f.Undo();
    expect(LocalAffine(f.R, prop)->P.x == 5.f);
    f.Redo();
}

void BoundCollection(Fixture &f, const std::filesystem::path &dir) {
    f.Do(action::io::Load{std::filesystem::path{MESHEDITOR_SOURCE_DIR} / "external/usd-museum/materials/binding/binding/parts/bowl.usda"});
    const auto apple = EntityNamed(f.R, "Apple2"), bowl = EntityNamed(f.R, "Bowl");
    expect(fatal(apple != state::Null && f.R.all_of<ObjectMaterialVariants>(bowl)));
    const auto &bindings = f.R.get<const ObjectMaterialVariants>(bowl).Site;
    expect(fatal(!bindings.empty() && bindings.front().Set != state::Null));
    const CollectionKey fruit{bindings.front().Set};
    state::Entity body = state::Null;
    for (auto e : Children{&f.R, apple})
        if (f.R.all_of<RenderInstance>(e)) {
            body = e;
            break;
        }
    expect(fatal(body != state::Null));
    const auto orange = PlacedMaterial(f, body);
    using Edit = action::scene::EditCollection;
    f.Do(Edit{fruit, Edit::Set, false, 0, {apple}});
    const auto red = PlacedMaterial(f, body);
    expect(red != orange);
    f.Undo();
    expect(PlacedMaterial(f, body) == orange);
    f.Redo();
    expect(PlacedMaterial(f, body) == red);
    f.Do(Edit{fruit, Edit::Remove, false});
    expect(PlacedMaterial(f, body) == orange);
    const auto stage = SaveAndOpenUsd(f, dir / "fruit.usda");
    const auto path = usd::PrimPathOf(f.R, body);
    const auto material = usd::BoundMaterial(stage, path, usd::MaterialPurpose::All);
    expect(material && usd::Path(*material).ends_with("/Orange")) << path;
}

void Collections(Fixture &f, const std::filesystem::path &dir) {
    const auto file = dir / "sets.usda";
    WriteFile(file, R"(#usda 1.0
def Scope "Sets" (prepend apiSchemas = ["CollectionAPI:windows", "CollectionAPI:exact", "CollectionAPI:trees", "CollectionAPI:watch", "CollectionAPI:later"]) {
    rel collection:later:includes = </Rack.collection:onlyRight>
    uniform pathExpression collection:watch:membershipExpression = "/Rack{variant(side=left)}//{hasAPI(CollectionAPI, instanceName=lightLink)}"
    rel collection:windows:includes = [</Sets.collection:trees>, </Sets.collection:exact>]
    uniform token collection:exact:expansionRule = "explicitOnly"
    rel collection:exact:includes = [</World/Pane>, </Future>]
    rel collection:trees:includes = [</World/Pane>, </Left/Glass>]
}
def Xform "Unit" {
    def Cube "Glass" {}
}
def Xform "Left" (
    instanceable = true
    references = </Unit>
) {}
def Xform "Right" (
    instanceable = true
    references = </Unit>
) {}
def PhysicsCollisionGroup "Windows" {
    rel collection:colliders:includes = </Sets.collection:windows>
    rel physics:filteredGroups = </Windows>
}
def Material "Blue" {
    token outputs:surface.connect = </Blue/Surface.outputs:surface>
    def Shader "Surface" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0, 0, 1)
        token outputs:surface
    }
}
def Mesh "Sheet" (prepend apiSchemas = ["CollectionAPI:paint", "MaterialBindingAPI"]) {
    point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
    int[] faceVertexCounts = [3,3]
    int[] faceVertexIndices = [0,1,2, 0,2,3]
    rel collection:paint:includes = </Sheet/Patch>
    rel material:binding:collection:paint = [</Sheet.collection:paint>, </Blue>]
    def GeomSubset "Patch" {
        uniform token familyName = "materialBind"
        uniform token elementType = "face"
        int[] indices = [1]
    }
}
def Xform "Rack" (
    prepend apiSchemas = ["CollectionAPI:lit"]
    prepend variantSets = "side"
    variants = {string side = "left"}
) {
    def Cube "PanelA" {}
    def Cube "PanelB" {}
    def SphereLight "Lamp" {
        uniform bool collection:lightLink:includeRoot = false
    }
    variantSet "side" = {
        "left" (prepend apiSchemas = ["CollectionAPI:onlyLeft"]) {
            rel collection:onlyLeft:includes = </Rack/PanelB>
            rel collection:lit:includes = </Rack/PanelA>
            over "Lamp" {
                token visibility = "inherited"
                rel collection:lightLink:includes = </Rack.collection:lit>
            }
        }
        "right" (prepend apiSchemas = ["CollectionAPI:onlyRight"]) {
            rel collection:onlyRight:includes = </Rack/PanelA>
            rel collection:lit:includes = </Rack/PanelB>
            over "Lamp" {
                rel collection:lightLink:includes = </Rack/PanelB>
            }
        }
    }
}
def Xform "World" (kind = "assembly") {
    def Xform "Pane" (kind = "component") {
        def Cube "Frame" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {}
    }
    def SphereLight "Key" {
        uniform bool collection:lightLink:includeRoot = false
        rel collection:lightLink:includes = </Sets.collection:windows>
    }
}
)");
    f.Do(action::io::Load{file});
    const auto pane = EntityNamed(f.R, "Pane"), frame = EntityNamed(f.R, "Frame");
    const CollectionKey key{EntityNamed(f.R, "Key"), CollectionRole::Receivers};
    const auto *link = DefinitionOf(f.R, key);
    expect(fatal(link && link->Includes.size() == 1u));
    const auto windows = link->Includes.front().Set;
    expect(fatal(windows.Owner != state::Null && CollectionLabel(f.R, windows) == "windows"));
    const auto check = [&](bool child, bool collider) {
        const auto query = ResolveCollection(f.R, key);
        expect(query.Contains(f.R, pane) && query.Contains(f.R, frame) == child);
        auto groups = f.R.view<const CollisionFilter>();
        expect(fatal(!groups.empty()));
        expect(physics::DoesFilterAllow(f.R, *groups.begin(), frame) != collider);
    };
    using Edit = action::scene::EditCollection;
    using Text = action::scene::CollectionText;
    const auto sheet = EntityNamed(f.R, "Sheet");
    const auto &materials = f.R.get<const ObjectMaterialVariants>(sheet);
    expect(fatal(MaterialSubsetsOf(f.R, sheet).Path(1) == "/Patch" && !materials.Site.empty()));
    const CollectionKey paint{materials.Site.front().Set};
    const auto blue = PlacedMaterial(f, sheet, 1), plain = PlacedMaterial(f, sheet);
    expect(blue != plain && ResolveCollection(f.R, paint).Members(f.R, FrameScene(f.R)).empty());
    f.Do(action::selection::Select{sheet});
    f.Do(Text{paint, "/Patch", Text::ExcludePath});
    expect(PlacedMaterial(f, sheet, 1) == plain);
    f.Undo();
    f.Do(Edit{paint, Edit::Expand, false, uint32_t(Expansion::Properties)});
    f.Do(Text{paint, ".points", Text::IncludePath});
    const auto painted = ResolveCollection(f.R, paint);
    expect(painted.Contains(f.R, sheet, ".points") && painted.Contains(f.R, sheet, "/Patch.indices") && !painted.Contains(f.R, sheet, ".extent"));
    f.Do(Text{paint, "//{isa:GeomSubset}", Text::Expression});
    expect(PlacedMaterial(f, sheet, 1) == blue && PlacedMaterial(f, sheet) == plain);
    f.Undo();
    check(false, false);
    const auto visible = ResolveCollection(f.R, key).Members(f.R, FrameScene(f.R));
    const auto proxy = std::ranges::find_if(visible, state::IsDerived);
    expect(fatal(proxy != visible.end() && std::ranges::count_if(visible, state::IsDerived) == 1));
    const auto route = action::scene::CollectionRoute(f.R, *proxy);
    expect(route.size() == 2u && usd::PrimPathOf(f.R, route.front()) == "/Left") << route.size() << usd::PrimPathOf(f.R, *proxy);
    expect(usd::PrimPathOf(f.R, *proxy) == "/Left/Glass") << usd::PrimPathOf(f.R, *proxy);
    const auto future = f.AddEmpty("Future");
    expect(ResolveCollection(f.R, key).Contains(f.R, future));
    f.Do(Edit{windows, Edit::Later});
    check(true, true);
    f.Undo();
    check(false, false);
    f.Redo();
    f.Do(Edit{windows, Edit::Select});
    expect(f.R.all_of<Selected>(pane) && f.R.all_of<Selected>(frame));
    f.Do(Text{{}, "  3 Red Lights  ", Text::FromSelection});
    const CollectionKey lights{f.R.get<const CollectionView>(FrameScene(f.R)).Focus};
    f.Do(Text{{}, {}, Text::New});
    const CollectionKey empty{f.R.get<const CollectionView>(FrameScene(f.R)).Focus};
    expect(CollectionLabel(f.R, empty) == "Collection");
    f.Do(Text{empty, "3 Red Lights", Text::Rename});
    expect(CollectionLabel(f.R, empty) == "3 Red Lights_1" && ResolveCollection(f.R, lights).Contains(f.R, frame));
    f.Undo();
    f.Undo();
    f.Do(Text{windows, "glass", Text::Rename});
    for (const auto ext : {"usda", "usdc", "usdz"}) {
        const auto stage = SaveAndOpenUsd(f, dir / (std::string{"nested."} + ext));
        const auto labels = usd::CollectionsOf(*usd::PrimAt(stage, "/Collections"));
        expect(labels.at("/Collections.collection:_3_Red_Lights").DisplayName == "3 Red Lights");
        const auto light = *usd::PrimAt(stage, "/World/Key");
        const auto includes = usd::MembershipOf(light, "lightLink");
        const auto patch = usd::BoundMaterial(stage, "/Sheet/Patch", usd::MaterialPurpose::All);
        expect(patch && usd::Path(*patch).ends_with("/Blue"));
        const auto paintSet = usd::MembershipOf(*usd::PrimAt(stage, "/Sheet"), "paint");
        for (const auto suffix : {".points", "/Patch", "/Patch.indices", ".extent", ""})
            expect(usd::Includes(paintSet, std::string{"/Sheet"} + suffix) == painted.Contains(f.R, sheet, suffix)) << suffix;
        expect(usd::Includes(includes, "/World/Pane/Frame"));
        expect(usd::Includes(includes, "/Left/Glass") && !usd::Includes(includes, "/Right/Glass"));
        expect(usd::Includes(usd::MembershipOf(*usd::PrimAt(stage, "/Windows"), "colliders"), "/World/Pane/Frame"));
        expect(usd::CollectionsOf(light).at("/World/Key.collection:lightLink").Includes.front() == "/Sets.collection:glass");
    }
    f.Do(Text{windows, "//{model and not group}", Text::Expression});
    expect(ResolveCollection(f.R, windows).Members(f.R, FrameScene(f.R)) == std::vector{pane});
    f.Do(Text{windows, "//{hasAPI:PhysicsCollisionAPI and isa:Mesh,Cube}", Text::Expression});
    expect(ResolveCollection(f.R, windows).Members(f.R, FrameScene(f.R)) == std::vector{frame});
    f.Do(Text{windows, "/World//Pane*", Text::Expression});
    f.Do(Edit{key, Edit::Share, true, 0, {windows.Owner}});
    check(false, true);
    expect(!ResolveCollection(f.R, windows).Contains(f.R, future));
    f.Do(Edit{windows, Edit::Mode, false, uint32_t(CollectionMode::Relationship)});
    expect(ResolveCollection(f.R, windows).Contains(f.R, future));
    check(false, true); // An expression reference reads the expression independently of the source's mode.
    f.Do(Text{windows, "/World//Pane*//", Text::Expression});
    check(true, true);
    const auto stage = SaveAndOpenUsd(f, dir / "pattern.usdc");
    const auto light = *usd::PrimAt(stage, "/World/Key");
    expect(usd::Includes(usd::MembershipOf(light, "lightLink"), "/World/Pane/Frame"));
    const auto before = SortedEntities(f.R.view<const SceneCollection>());
    f.Do(Edit{windows, Edit::Duplicate});
    const auto sets = f.R.view<const SceneCollection>();
    const auto created = std::ranges::find_if(sets, [&](auto id) { return !std::ranges::contains(before, id); });
    expect(fatal(created != sets.end()));
    const auto copy = *created;
    f.Do(Edit{windows, Edit::ReplaceUsers, false, 0, {copy}});
    check(true, true);
    f.Do(Edit{{copy}, Edit::DetachUsers});
    expect(ResolveCollection(f.R, key).Root);
    f.Undo();
    check(true, true);

    const auto lamp = [&] { return CollectionKey{EntityNamed(f.R, "Lamp"), CollectionRole::Receivers}; };
    const auto lit = DefinitionOf(f.R, lamp())->Includes.at(0).Set;
    const auto select = [&](const char *side) { f.SelectVariant(EntityNamed(f.R, "Rack"), "side", side, "/Rack"); };
    const auto matches = [&](CollectionKey k, const char *panel) { return ResolveCollection(f.R, k).Contains(f.R, EntityNamed(f.R, panel)); };
    const auto find = [&](const char *name) {
        const auto it = std::ranges::find_if(sets, [&](auto id) { return CollectionLabel(f.R, {id}) == name; });
        expect(fatal(it != sets.end())) << name;
        return CollectionKey{*it};
    };
    const auto watch = find("watch"), left = find("onlyLeft"), later = find("later");
    const auto scene = FrameScene(f.R);
    const auto hidden = [&](state::Entity e) { return HiddenIn(f.R, e, scene); };
    expect(!matches(later, "PanelA"));
    expect(matches(watch, "Lamp") && matches(left, "PanelB"));
    f.Do(Text{lit, "rackLit", Text::Rename});
    const auto choices = dir / "choices.usdc";
    SaveAndOpenUsd(f, choices);
    {
        const auto unseen = usd::Open(choices, true, std::array{usd::VariantChoice{"/Rack", "side", "right"}});
        expect(fatal(bool(unseen)));
        const auto members = usd::MembershipOf(*usd::PrimAt(*unseen, "/Rack"), "rackLit");
        expect(!usd::Includes(members, "/Rack/PanelA") && usd::Includes(members, "/Rack/PanelB"));
    }
    f.Do(Edit{lit, Edit::Set, true, 0, {EntityNamed(f.R, "PanelB")}});
    using Eye = action::scene::SetViewportVisibility;
    f.Do(Eye{Eye::Isolate, left.Owner});
    expect(hidden(sheet) && !hidden(EntityNamed(f.R, "PanelB")));
    select("right");
    expect(!f.R.all_of<Visibility>(lamp().Owner));
    expect(!hidden(sheet));
    expect(!matches(watch, "Lamp") && !DefinitionOf(f.R, left) && matches(later, "PanelA"));
    expect(!matches(lit, "PanelA") && matches(lit, "PanelB"));
    f.Do(Text{lit, "/Rack/PanelA", Text::Expression});
    f.Do(Edit{lamp(), Edit::Share, true, 0, {lit.Owner}});
    select("left");
    expect(hidden(sheet));
    f.Do(Eye{Eye::Isolate});
    expect(matches(watch, "Lamp") && matches(left, "PanelB"));
    expect(matches(lamp(), "PanelA") && matches(lamp(), "PanelB") && !matches(later, "PanelA"));
    const auto visited = dir / "visited.usdc";
    SaveAndOpenUsd(f, visited);
    for (const auto side : {"left", "right"}) {
        const auto saved = usd::Open(visited, true, std::array{usd::VariantChoice{"/Rack", "side", side}});
        expect(fatal(bool(saved)));
        const bool selected = std::string_view{side} == "left";
        expect(usd::CollectionsOf(*usd::PrimAt(*saved, "/Rack")).contains("/Rack.collection:onlyLeft") == selected) << side;
        expect(usd::Includes(usd::MembershipOf(*usd::PrimAt(*saved, "/Sets"), "watch"), "/Rack/Lamp") == selected) << side;
        const auto light = *usd::PrimAt(*saved, "/Rack/Lamp");
        expect(usd::IsAuthored(*usd::AttributeOf(light, "visibility")) == selected) << side;
        const auto members = usd::MembershipOf(light, "lightLink");
        expect(usd::Includes(members, "/Rack/PanelA") && usd::Includes(members, "/Rack/PanelB") == (std::string_view{side} == "left")) << side;
    }
    select("right");
    expect(matches(lamp(), "PanelA") && !matches(lamp(), "PanelB"));
    expect(!CollectionUsers(f.R, lit).Inactive.empty());
    f.Do(Edit{lit, Edit::DetachUsers});
    select("left");
    expect(ResolveCollection(f.R, lamp()).Root);
    expect(std::ranges::none_of(sets, [&](auto id) { return CollectionLabel(f.R, {id}) == "lit"; }));

    const auto filter = *f.R.view<const CollisionFilter>().begin();
    f.Do(action::UpdateOf<&ColliderMaterial::CollisionFilterEntity>(frame, filter));
    f.Do(Text{{filter, CollectionRole::Colliders}, "/World/Pane", Text::Expression});
    const auto mixed = SaveAndOpenUsd(f, dir / "mixed.usdc");
    expect(usd::Includes(usd::MembershipOf(*usd::PrimAt(mixed, "/Rack/Lamp"), "lightLink"), "/Sheet"));
    const auto direct = usd::PrimAt(mixed, "/Windows/Direct");
    expect(fatal(bool(direct)));
    expect(usd::Includes(usd::MembershipOf(*direct, "colliders"), "/World/Pane/Frame"));
    expect(!usd::Includes(usd::MembershipOf(*usd::PrimAt(mixed, "/Windows"), "colliders"), "/World/Pane/Frame"));
    const auto read = usd::ReadScene(mixed);
    expect(fatal(read && read->Physics.Filters.size() == 1u && !read->Physics.Colliders.empty()));
    expect(read->Physics.Colliders.front().Filter == 0u);

    // An included empty list leaves automatic mode on the expression.
    f.Do(Text{{}, "EmptySet", Text::New});
    f.Do(Text{watch, "/World/Pane", Text::Expression});
    f.Do(Edit{watch, Edit::Include, true, 0, {find("EmptySet").Owner}});
    f.Do(Edit{watch, Edit::Mode, false, uint32_t(CollectionMode::Automatic)});
    f.Do(Edit{key, Edit::Share, true, 0, {watch.Owner}});
    expect(matches(watch, "Pane") && matches(key, "Pane"));
    f.Do(Edit{key, Edit::Include, true, 0, {watch.Owner}});
    f.Do(Edit{watch, Edit::Mode, false, uint32_t(CollectionMode::Relationship)});
    f.Do(Edit{key, Edit::Local});
    expect(!matches(watch, "Pane") && matches(key, "Pane"));
    f.Do(Text{watch, "%/World/Key:lightLink + /Rack/PanelB", Text::Expression});
    expect(matches(watch, "Pane") && matches(watch, "PanelB"));
    f.Do(action::selection::Select{key.Owner});
    f.Do(action::object::Delete{});
    expect(!f.R.valid(key.Owner) && DefinitionOf(f.R, watch)->References.empty() && matches(watch, "PanelB"));
    f.Undo();
    expect(matches(watch, "Pane"));

    using Assign = action::scene::AssignCollection;
    const auto west = find("EmptySet").Owner;
    f.Do(action::selection::Select{sheet});
    // A fresh branch may reuse the exact ID of a collection whose creation was undone.
    f.Do(Text{{}, "Discarded", Text::FromSelection});
    f.Do(Eye{Eye::Hide, find("Discarded").Owner});
    expect(hidden(sheet));
    f.Undo();
    expect(!hidden(sheet));
    f.Undo();
    f.Do(Text{{}, "Upper", Text::FromSelection});
    const auto upper = find("Upper").Owner;
    expect(!hidden(sheet));
    expect(f.R.get<const CollectionView>(scene).Focus == upper);
    f.Do(Assign{west});
    f.Do(Assign{west, state::Null, {pane}});
    f.Do(Edit{{west}, Edit::UnlinkSelection});
    expect(!matches({west}, "Sheet") && matches({west}, "Pane"));
    f.Undo();
    f.Do(Eye{Eye::Hide, west});
    f.Do(Eye{Eye::Hide, upper});
    expect(hidden(sheet) && !f.R.all_of<Hidden>(sheet) && f.R.all_of<Selected>(sheet));
    f.Undo();
    expect(hidden(sheet));
    f.Do(Assign{upper, west, {sheet}});
    expect(!hidden(sheet) && matches({upper}, "Sheet"));
    f.Undo();
    expect(hidden(sheet));
    f.Do(Assign{west, state::Null, route});
    auto glass = CollectionObject(f.R, {route});
    expect(hidden(glass) && !hidden(route.front()));
    f.Do(Eye{Eye::Isolate, upper});
    expect(!hidden(sheet) && hidden(glass) && !f.R.get<const SceneBuffers>(scene).Lights.Count);
    f.Do(Eye{Eye::ClearFilters});
    expect(!hidden(sheet) && !hidden(glass));
    f.Undo();
    f.Do(Eye{Eye::Hide, route.front()});
    f.Do(Eye{Eye::Hide, sheet});
    expect(hidden(sheet) && hidden(glass));
    f.Do(Eye{Eye::Isolate});
    f.Do(Eye{Eye::Show, west});
    expect(hidden(route.front()) && hidden(glass) && hidden(sheet));
    f.Do(Eye{Eye::RevealObjects});
    f.Do(Assign{.To = upper, .Link = west});
    expect(!action::scene::CheckAssignment(f.R, Assign{.To = west, .Link = upper}).empty());
    // A parent reads the child's stored list even when its visible result is an expression.
    f.Do(Text{{west}, "/Sheet", Text::Expression});
    expect(matches({upper}, "Pane") && !matches({west}, "Pane"));
    expect(!action::scene::CheckAssignment(f.R, Assign{upper, state::Null, {frame}}).empty());
    f.Undo();
    f.Do(Eye{Eye::Hide, west});
    f.Do(Eye{Eye::Isolate, upper});
    f.Do(Edit{{upper}, Edit::Delete});
    expect(hidden(sheet) && !hidden(frame));
    f.Undo();
    expect(!hidden(sheet) && hidden(frame));
    f.Do(action::scene::Add{"Shared"});
    const auto other = EntityNamed(f.R, "Shared");
    f.Do(action::scene::LinkSelected{other});
    f.Do(Eye{Eye::Isolate});
    f.Do(Eye{Eye::Hide, upper});
    f.Do(action::view::AddViewport{});
    f.Do(action::view::SetViewportScene{FindActiveViewport(f.R), other});
    expect(hidden(sheet) && !HiddenIn(f.R, sheet, other));
}

void MeshLights(Fixture &f, const std::filesystem::path &dir) {
    // Give the same animated panel both schema orders and exercise a split mesh on import.
    const auto file = dir / "panels.usda";
    WriteFile(file, std::format(R"(#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
    subLayers = [@{}@]
)
over "World" {{
    over "Card" {{
        float inputs:intensity = 2
    }}
    over "Panel" (append apiSchemas = ["LightAPI"]) {{}}
    def Xform "Split" {{
        def Mesh "Surface" (
            inherits = </World/Panel>
            apiSchemas = ["LightAPI", "MeshLightAPI"]
        ) {{
            custom bool mesheditor:partOfParent = true
        }}
    }}
}}
)",
                                (UsdFixtures / "mesh_light.usda").string()));
    f.Do(action::io::Load{file});
    const auto panel = EntityNamed(f.R, "Panel"), card = EntityNamed(f.R, "Card");
    const auto stage = SaveAndOpenUsd(f, dir / "panels.usdc");
    for (const auto &[name, mode] : {std::pair{"Panel", MaterialSync::TintByMaterialGlow}, std::pair{"Split", MaterialSync::LightOnly}}) {
        const auto e = EntityNamed(f.R, name);
        expect(fatal(f.R.all_of<SceneLight, ObjectGeometry>(e)));
        expect(f.R.get<const SceneLight>(e).Sync == mode);
        const auto mesh = usd::PrimAt(stage, std::format("/World/{}", name));
        expect(fatal(mesh && usd::TypeName(*mesh) == "Mesh" && usd::HasApiSchema(*mesh, "MeshLightAPI")));
        expect(!usd::IsAuthored(*usd::AttributeOf(*mesh, "light:materialSyncMode")));
        expect(usd::Get<usd::Token>(*mesh, "light:materialSyncMode")->Text == usd::SyncModes[uint32_t(mode)]);
        expect(usd::TimeSamples(*usd::AttributeOf(*mesh, "inputs:exposure")).size() == 2u);
    }
    CheckFrames(f, {{1, 4}, {25, 8}, {1, 4}}, [&] { return f.R.get<const SceneLight>(panel).Gain(); });
    expect(!f.R.all_of<SceneLight>(card));
    f.Do(action::object::SetMeshLight{true, card});
    expect(f.R.get<const SceneLight>(card).Sync == MaterialSync::Independent);
    f.Undo();

    // A linked copy keeps its own light when the original loses its light and keys.
    f.Do(action::selection::Select{panel});
    const auto copy = f.Add(action::object::DuplicateLinked{});
    f.Do(action::object::SetMeshLight{false, panel});
    expect(!f.R.all_of<SceneLight>(panel) && f.R.all_of<SceneLight, AnimationClips>(copy));
    const auto edited = SaveAndOpenUsd(f, dir / "removed.usda");
    const auto original = usd::PrimAt(edited, "/World/Panel");
    expect(fatal(original.has_value()));
    expect(!usd::HasApiSchema(*original, "LightAPI") && !usd::AttributeOf(*original, "inputs:exposure") && usd::AttributeOf(*original, "artist").has_value());
    f.Undo();
    expect(f.R.all_of<SceneLight, AnimationClips>(panel));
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
void SavePackage(Fixture &f, const std::filesystem::path &package) {
    // Clear approximation reports before the next audit and require an error-free save.
    SaveReporting(f, package);
    auto &errors = f.R.Resources.get<action::Errors>().Messages;
    expect(std::ranges::none_of(errors, [](const std::string &e) { return e.starts_with("Error"); }));
    errors.clear();
}

void LoadedDocuments(Fixture &f, const std::filesystem::path &package) {
    for (const auto &file : UsdDocumentStages(SourceDir)) {
        f.Do(action::io::Load{file});
        if (file.filename() == "mesheditor_attributes.usda") CheckLoadedLighting(f);
    }
    f.Do(action::io::Load{SourceDir / "external/glTF_Physics/samples/Robot_skinned/Robot_skinned.gltf"});
    f.Do(action::io::Load{SampleModels / "RecursiveSkeletons/glTF/RecursiveSkeletons.gltf"});
    SavePackage(f, package);
    f.Do(action::io::Load{package});
}

// Faces outside every bound subset read displayColor from the mesh, or from the instancer when the mesh has none.
void UnboundFaces(Fixture &f, const std::filesystem::path &dir) {
    WriteFile(dir / "instanced.usda", R"(#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "World"
{
    def PointInstancer "Placed"
    {
        point3f[] positions = [(0, 2, 0), (0, 4, 0)]
        int[] protoIndices = [0, 0]
        rel prototypes = [</World/Placed/Part>]
        color3f[] primvars:displayColor = [(0.9, 0.05, 0.05), (0.05, 0.9, 0.05)] (
            interpolation = "vertex"
        )

        def Mesh "Part"
        {
            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [4, 4]
            int[] faceVertexIndices = [0, 1, 4, 3, 1, 2, 5, 4]
            point3f[] points = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0), (1, 1, 0), (2, 1, 0)]

            def GeomSubset "Bound" (
                prepend apiSchemas = ["MaterialBindingAPI"]
            )
            {
                uniform token elementType = "face"
                uniform token familyName = "materialBind"
                int[] indices = [0]
                rel material:binding = </World/Blue>
            }
        }
    }

    def Material "Blue"
    {
        token outputs:surface.connect = </World/Blue/Surface.outputs:surface>

        def Shader "Surface"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.05, 0.05, 0.9)
            token outputs:surface
        }
    }
}
)");
    const auto unbound = [&](const std::filesystem::path &file) {
        return f.Created<Material>(action::io::Load{file}, [](const Material &material) { return material.Name != "Blue"; });
    };
    const auto mesh_colored = unbound(UsdFixtures / "unbound_faces.usda");
    const auto &record = GetMaterials(f.R)[f.R.get<const Material>(mesh_colored).Index];
    expect(record.DisplayFallback && record.MeshColor && record.BaseColorFactor == vec4{1});
    f.Do(action::nodes::AddMaterialGraph{mesh_colored});
    expect(!GetMaterials(f.R)[f.R.get<const Material>(mesh_colored).Index].DisplayFallback);
    f.Undo();
    expect(GetMaterials(f.R)[f.R.get<const Material>(mesh_colored).Index].DisplayFallback);
    expect(f.R.all_of<graph::MaterialGraph>(unbound(dir / "instanced.usda")));
}

void MaterialVariants(Fixture &f, const std::filesystem::path &package) {
    f.Do(action::io::Load{UsdFixtures / "material_variants.usda"});
    CheckMaterialOwnership(f);
    SavePackage(f, package);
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
    const auto original_owners = SortedEntities(f.R.view<const ObjectMaterialVariants>());
    f.Do(action::io::Load{package});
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

void TestProject() {
    GraphFixture f;
    Fixture other;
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
    Scenario(f, other, "hidden object escapes pick", HiddenObjectEscapesPick);
    if (Render) {
        Scenario(f, other, "unkeyed animated pose", UnkeyedPoseAuthoring);
        Scenario(f, other, "extruded closed region visibility", ExtrudedClosedRegionVisibility);
        Scenario(f, other, "viewport backface policy", ViewportBackfacePolicy);
        Scenario(f, other, "solid grazing normals", [](Fixture &f) {
            MeshSource quad{.Data = {{{-1, 0, 1}, {1, 0, 1}, {1, 0, -1}, {-1, 0, -1}}, {{0, 1, 2, 3}}}};
            quad.Attrs.Normals = SourceNormals{std::vector<vec3>(4, {.6f, .8f, 0})};
            auto created = CreateMesh(f.R, std::move(quad));
            const auto mesh = ::AddMesh(f.R, created.StoreId, {}).first;
            f.R.emplace<AuthoredCornerNormals>(mesh, std::move(created.AuthoredCornerNormals));
            f.Commit("Add quad");
            const auto vp = FirstViewport(f.R);
            f.Do(action::UpdateOf<&ViewportDisplay::ShowOverlays>(vp, false));
            // The center ray is tangent to the shading normal. Lighting must stay continuous across it.
            const auto camera = f.R.get<const ViewCameraState>(vp);
            f.R.patch<ViewCameraState>(vp, [](auto &v) { v.Active = ViewCamera{vec3{-4, 3, 0}, vec3{}, v.Active.Data}; });
            const auto image = f.Image();
            f.R.replace<ViewCameraState>(vp, camera);
            const auto red = [&](int y) { return int(image[4 * (y * 64 + 32)]); };
            expect(red(31) != int(image[0]) && std::abs(red(31) - red(32)) <= 3) << red(31) << red(32);
        });
        Scenario(f, other, "textures reopen with two viewports", TexturesReopenWithTwoViewports);
        Scenario(f, other, "image light on another scene", [](Fixture &f) { SceneImageLights(f, "ImageLightOtherScene", {"EmptySceneWorld", "Warm"}); });
        Scenario(f, other, "image light on the default scene", [](Fixture &f) { SceneImageLights(f, "ImageLightDefaultScene", {"Warm", "EmptySceneWorld"}); });
        Scenario(f, other, "image light per scene", [](Fixture &f) { SceneImageLights(f, "ImageLightPerScene", {"Warm", "Cool"}); });
        Scenario(f, other, "image formats", ImageFormats);
        {
            const TestDir pictures{"/tmp/mesheditor-scratch/picture-orientation"};
            Scenario(f, other, "picture orientation", [&](Fixture &f) { PictureOrientation(f, pictures.Path); });
        }
        // Compare the first stored OpenEXR level with ImageIO and check header dimensions and alpha.
        boost::ut::test("openexr header and stored level") = [] {
            uint32_t files = 0;
            for (const auto *dir : {"tests/fixtures/ImageFormats", "external/usd-museum", "lib/basis_universal/test_files"}) {
                for (const auto &entry : std::filesystem::recursive_directory_iterator{SourceDir / dir}) {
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
        // The film of a 3:2 photo is 24 mm high. A picture that has another shape than its metadata states has no field of view, nor does one without metadata.
        boost::ut::test("photo field of view") = [] {
            for (const auto &[file, expected] : {std::pair{"Photo.jpg", 2.f * std::atan(12.f / 26.f)}, {"CroppedPhoto.jpg", 0.f}, {"Picture.png", 0.f}}) {
                const auto held = ReadImageFileHeader(ImageFixtures / file, file), embedded = ReadImageHeader(*File::Read(ImageFixtures / file), file);
                expect(held && embedded && std::abs(held->FieldOfView - expected) < 1e-5f && held->FieldOfView == embedded->FieldOfView) << file;
            }
        };
        // The image source outputs black for pixels that it can't decode.
        boost::ut::test("incomplete photo") = [] {
            for (const auto *file : {"Orientation6.hif", "Orientation6.heic"}) {
                const auto bytes = *File::Read(ImageFixtures / file);
                expect(DecodeImageRgba8(bytes, file).has_value() && !DecodeImageRgba8(std::span{bytes}.first(bytes.size() - 40u), file)) << file;
            }
        };
        boost::ut::test("webp and ktx2 floats") = [] {
            const auto floats = [](const std::expected<std::vector<std::byte>, std::string> &encoded, std::string_view name) {
                const auto decoded = encoded.and_then([&](const auto &bytes) { return DecodeImageRgba32f(bytes, name); });
                expect(decoded.has_value()) << name;
                return decoded ? decoded->Pixels : std::vector<float>{};
            };
            std::vector<std::byte> ramp(256u * 4u, std::byte{255});
            for (uint32_t i = 0; i < 256u * 3u; ++i) ramp[i / 3u * 4u + i % 3u] = std::byte(i / 3u);
            const auto png = floats(EncodeImagePngRgba8(ramp, 256u, 1u, "ramp"), "ramp.png"), webp = floats(EncodeImageWebpRgba8(ramp, 256u, 1u, "ramp"), "ramp.webp");
            expect(std::ranges::equal(webp, png, [](float a, float b) { return std::abs(a - b) < .01f; }));
            // The KTX2 file is a lossy copy of the PNG file.
            const auto watch = SampleModels / "ChronographWatch";
            const auto stored = floats(File::Read(watch / "glTF/dgg_basecolor.png"), "dgg_basecolor.png"), ktx2 = floats(File::Read(watch / "glTF-KTX-BasisU/dgg_basecolor.ktx2"), "dgg_basecolor.ktx2");
            expect(fatal(!stored.empty() && ktx2.size() == stored.size()));
            const auto difference = std::transform_reduce(stored.begin(), stored.end(), ktx2.begin(), 0.f, std::plus{}, [](float a, float b) { return std::abs(a - b); }) / float(stored.size());
            expect(difference < .02f) << difference;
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
        const std::tuple<const char *, std::function<void(GraphFixture &, const std::filesystem::path &)>, const char *> files[]{
            {"skinning methods", SkinningMethods, ""},
            {"shape editing", ShapeEditing, ""},
            {"face animation", FaceAnimation, ""},
            {"exported rest", ExportedRest, ""},
            {"exported USD rest", ExportedUsdRest, ""},
            {"image sequence", ImageSequence, ""},
            {"sequence orientation", SequenceOrientation, ""},
            {"output variants", OutputVariants, ""},
            {"render outputs", OutputJobs, ""},
            {"output mattes", OutputMattes, ""},
            {"output channels", OutputChannelsTest, ""},
            {"camera shot", CameraShot, ""},
            {"splat views", SplatViews, "splats.ply"},
            {"strands", Strands, "strands.usdc"},
            {"transform operations", TransformOperations, "operations.usdc"},
            {"adaptive motion", std::bind_back(AdaptiveMotion, false, false), ""},
            {"adaptive ray refit", std::bind_back(AdaptiveMotion, false, true), ""},
            {"adaptive animated rules", std::bind_back(AdaptiveMotion, true, false), ""},
            {"adaptive product", std::bind_back(AdaptiveProduct, SurfaceMovement::Rigid), ""},
            {"adaptive product motion", std::bind_back(AdaptiveProduct, SurfaceMovement::Deform), ""},
            {"adaptive product displacement", std::bind_back(AdaptiveProduct, SurfaceMovement::Displace), ""},
            {"adaptive texture", std::bind_back(AdaptiveTexture, true), ""},
            {"adaptive fields and normals", std::bind_back(AdaptiveTexture, false), ""},
            {"adaptive batch", AdaptiveBatch, ""},
            {"adaptive viewport", AdaptiveViewport, ""},
            {"animated surface", AnimatedSurface, ""},
            {"animated topology", AnimatedTopology, "topology.usda"},
            {"volume materials", VolumeMaterials, ""},
            {"volume pairs", VolumePairs, ""},
            {"independent scene variants", SceneBranches, "branches.usdz"},
            {"unbound faces", UnboundFaces, ""},
            {"editable collections", Collections, ""},
            {"mesh lights", MeshLights, ""},
            {"loaded documents", LoadedDocuments, "scene.usdz"},
            {"loaded documents material ownership", MaterialVariants, "finish.usdz"},
        };
        for (const auto &[name, script, file] : files) Scenario(f, other, name, [&](GraphFixture &f) { script(f, package.Path / file); });
        // Resizing a drawn primitive on the GPU rounds differently from a fresh evaluation, which GraphFixture compares exactly.
        Scenario(static_cast<Fixture &>(f), other, "animated primitive", [&](Fixture &f) { AnimatedPrimitive(f, package.Path); });
        for (const bool clip : {false, true}) {
            Scenario(f, other, clip ? "animated clip" : "animated geometry", [&](GraphFixture &f) {
                f.Do(action::io::Load{UsdFixtures / (clip ? "animated_clip.usda" : "animated_geometry.usda")});
                const auto sources = f.R.view<const graph::CacheLink>();
                const auto flag = std::ranges::find_if(sources, [&](auto e) { return f.R.get<const graph::CacheLink>(e).Prim == "/Flag"; });
                if (!expect(flag != sources.end())) return;
                CheckFrames(f, {{1, -1}, {2, clip ? .5 : 0.}, {1, -1}, {3, clip ? 2. : 1.}}, [&] { return FlagCornerX(f); });
                if (clip) AnimatedClip(f, package.Path / "clip.usdz", *flag);
                else AnimatedGeometry(f, package.Path / "animated.usdc", *flag);
            });
        }
        boost::ut::test("bound collection") = [&] {
            const TestDir project{"/tmp/mesheditor-scratch/bound-collection"};
            f.Begin(project.Path);
            BoundCollection(f, package.Path);
            f.Audit();
        };
    }
    Scenario(f, other, "volume sequence", VolumeSequence);
    Scenario(f, other, "action reports", ActionReports);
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
