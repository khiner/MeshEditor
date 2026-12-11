#include "File.h"
#include "GraphFixture.h"
#include "animation/Fields.h"
#include "gltf/GltfScene.h"
#include "image/ImageDecode.h"
#include "image/ImageEncode.h"
#include "render/MaterialComponents.h"
#include "scene/CameraLens.h"

#include <cmath>

namespace {
namespace fs = std::filesystem;

constexpr mtl::Extent2D Preview{512, 320};
const fs::path Source{MESHEDITOR_SOURCE_DIR};
const auto References = Source / "tests/fixtures/ray-tracing/reference";

enum class FixtureScene { Studio,
                          Vase,
                          Glass,
                          MixedGlass,
                          Lights64,
                          Blocker,
                          Emitter,
                          Skin,
                          Patterns,
                          Features,
                          NormalTangent };
constexpr auto StudioPath = "res/examples/RayTracing/RayTracing.gltf", GlassPath = "res/examples/RayTracingGlass/RayTracingGlass.gltf", AreaPath = "tests/fixtures/RayTracingArea.gltf";
// The views a scene row checks after its first image, in this order.
struct Then {
    // The first image again, from its first sample, with fragment lists that start holding one fragment.
    bool OneFragment{};
    bool Diffuse{}, Raster{}, MoveGlass{}, Pose{};
};
struct SceneRow {
    FixtureScene Scene;
    const char *Path, *Image;
    Then Next{};
    // The material that computes its base color, if any.
    const char *Computed{};
};
constexpr SceneRow Scenes[]{
    // The copper surface is blended at full coverage, which lights it as the same material marked opaque.
    {FixtureScene::Studio, StudioPath, "studio", {.Diffuse = true}},
    {FixtureScene::Vase, "tests/fixtures/ray-tracing/vase.gltf", "vase"},
    // The blended glass shows the orange squares of the checker, whose base color a pattern computes, while it reads its data inputs.
    {FixtureScene::MixedGlass, GlassPath, "glass", {.OneFragment = true, .MoveGlass = true}, "Material3"},
    {FixtureScene::Skin, "tests/fixtures/ray-tracing/MovingReflection.gltf", "skin", {.Pose = true}},
    // Every light's shadow links exclude the left cube, so it shadows no surface, and the lamp's light link excludes the right cube, which only the sun and the sky light.
    // Two planes whose opacity a UDIM texture computes cast the sun's shadow through it: the blended one by its opacity, the masked one where it passes the cutoff.
    // A quad emits its texture at texture coordinates from -0.5 to 1.5, which read transparent black outside the unit square, since the texture clamps to black.
    {FixtureScene::Features, "tests/fixtures/usd/ray_features.usda", "ray-features", {.Diffuse = true, .Raster = true}},
    // The model's normal maps shade in the frames its texture coordinates give, since its meshes hold no tangents, rasterized.
    {FixtureScene::NormalTangent, "external/glTF-Sample-Assets/Models/NormalTangentTest/glTF/NormalTangentTest.gltf", "normal-tangent"},
};
// The native documents of script/BenchmarkRayTracing, by case name.
constexpr std::tuple<FixtureScene, const char *, const char *> BenchmarkScenes[]{
    {FixtureScene::Glass, GlassPath, "glass"},
    {FixtureScene::MixedGlass, GlassPath, "mixed"},
    {FixtureScene::Lights64, AreaPath, "lights-64"},
    {FixtureScene::Blocker, AreaPath, "blocker"},
    {FixtureScene::Emitter, AreaPath, "emitter"},
    {FixtureScene::Patterns, StudioPath, "patterns"},
};

state::Entity NamedMaterial(const Fixture &f, std::string_view name) {
    for (const auto [entity, material] : f.R.view<const Material>().each())
        if (material.Name == name) return entity;
    throw std::runtime_error(std::format("Missing material {}", name));
}
void SetBlend(Fixture &f, state::Entity material, MaterialAlphaMode mode, vec4 base_color) {
    f.Do(action::object::UpdateMaterial<MaterialAlphaMode>{material, offsetof(PBRMaterial, AlphaMode), mode});
    f.Do(action::object::UpdateMaterial<vec4>{material, offsetof(PBRMaterial, BaseColorFactor), base_color});
}

state::Entity Node(const Fixture &f, uint32_t index) {
    for (const auto [entity, node] : f.R.view<const GltfNode>().each())
        if (node.Index == index) return entity;
    throw std::runtime_error(std::format("Missing glTF node {}", index));
}

void Load(Fixture &f, FixtureScene scene, const char *path, mtl::Extent2D extent) {
    if (fs::path{path}.extension() == ".usda") f.Do(action::io::Load{Source / path});
    else f.Do(action::io::LoadGltf{Source / path});
    const auto viewport = FirstViewport(f.R);
    f.R.replace<ViewportPanel>(viewport, ViewportPanel{.Extent = {extent.Width, extent.Height}});
    for (const auto [entity, node] : f.R.view<const GltfNode>().each())
        if (node.CameraName == "Camera") f.Do(action::view::SetLookThroughCamera{viewport, entity});
    for (const auto [entity, name] : f.R.view<const Name>().each())
        if (name.Value == "Camera" && HasLens(f.R, entity) && !f.R.all_of<GltfNode>(entity)) f.Do(action::view::SetLookThroughCamera{viewport, entity});
    f.Do(action::view::SetViewportShading{viewport, scene == FixtureScene::Vase || scene == FixtureScene::Studio || scene == FixtureScene::NormalTangent ? ViewportShadingMode::MaterialPreview : ViewportShadingMode::Rendered});
    f.Do(action::UpdateOf<&ViewportDisplay::ShowOverlays>(viewport, false));
    f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(viewport, true));
    if (scene == FixtureScene::Studio) {
        // Behind the camera, the blue object is visible only in the studio mirror.
        f.Do(action::UpdateOf<&Transform::P>(Node(f, 2), vec3{2, 2, 11}));
        SetBlend(f, NamedMaterial(f, "Copper"), MaterialAlphaMode::Blend, {.9f, .32f, .12f, 1.f});
    } else if (scene == FixtureScene::Glass || scene == FixtureScene::MixedGlass) {
        const auto light = *f.R.view<const SceneLight>().begin();
        f.Do(action::object::SetLightType{LightType::Rectangle, light});
        f.Do(action::UpdateOf<&SceneLight::Size>(light, vec2{2.5f, 1.5f}));
        f.Do(action::UpdateOf<&SceneLight::Intensity>(light, 500.f));
        f.Do(action::UpdateOf<&ViewportDisplay::Shadows, &ShadowSettings::Samples>(viewport, 4u));
        if (scene == FixtureScene::MixedGlass) {
            const auto glass = NamedMaterial(f, "Clear glass");
            f.Do(action::object::UpdateMaterial<float>{glass, offsetof(PBRMaterial, Transmission) + offsetof(Transmission, Factor), 0.f});
            SetBlend(f, glass, MaterialAlphaMode::Blend, {.6f, .9f, 1.f, .4f});
        }
    } else if (scene == FixtureScene::Lights64 || scene == FixtureScene::Blocker || scene == FixtureScene::Emitter) {
        // One square area light, with the studio environment off.
        const auto light = *f.R.view<const SceneLight>().begin();
        f.Do(action::object::SetLightType{LightType::Rectangle, light});
        f.Do(action::UpdateOf<&SceneLight::Size>(light, vec2{2.f, 2.f}));
        f.Do(action::UpdateOf<&RenderedLighting::Value, &PBRViewportLighting::EnvIntensity>(viewport, 0.f));
        if (scene == FixtureScene::Lights64) {
            // 64 coincident copies split the light's power.
            f.Do(action::UpdateOf<&SceneLight::Intensity>(light, 100.f / 64));
            f.Do(action::selection::Select{light});
            for (int i = 1; i < 64; ++i) f.Do(action::object::Duplicate{});
        } else {
            // The blocker or the emitter moves 2.4 units along x over frames 1 to 49.
            const auto target = scene == FixtureScene::Blocker ? Node(f, 1) : light;
            const auto p = f.R.get<const Transform>(target).P;
            f.Do(action::animation::AddAnimation{scene == FixtureScene::Blocker ? "Blocker translation" : "Emitter translation"});
            f.Do(action::UpdateOf<&Transform::P>(target, p - vec3{1.2f, 0, 0}));
            f.Do(action::animation::InsertKey{{target, animation::Target<&Transform::P>()}});
            f.Do(action::timeline::SetFrame{49});
            f.Do(action::UpdateOf<&PosedLocal::Value, &Transform::P>(target, p + vec3{1.2f, 0, 0}));
            f.Do(action::animation::InsertKey{{target, animation::Target<&Transform::P>()}});
            f.Do(action::timeline::SetFrame{1});
        }
    } else if (scene == FixtureScene::Skin) {
        f.Do(action::animation::SelectAnimation{0});
        f.Do(action::timeline::SetFrame{1});
    } else if (scene == FixtureScene::NormalTangent) {
        // The rasterized view faces the model's front from near.
        f.Do(action::view::OrbitViewCamera{viewport, {1.15f, -.46f}});
        f.Do(action::view::ZoomViewCamera{viewport, .2f});
        f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(viewport, false));
    }
}

// Gives the material a graph that computes its base color from the surface position.
void ComputeBaseColor(GraphFixture &f, state::Entity material) {
    f.Do(action::nodes::AddMaterialGraph{material});
    const auto scaled = f.Append(material, "multiply", {From("in1", f.Append(material, "position")), Literal("in2", .25f)});
    const auto color = f.Append(material, "add", {From("in1", scaled), Literal("in2", .5f)});
    f.Do(action::nodes::Link{material, color, f.Out(color), graph::SurfaceNodeOf(f.R, material), uint16_t(PbrInput::BaseColor)});
}
// Computes every material's base color, so the surfaces in view and the ones their rays hit read computed inputs.
void ComputeBaseColors(GraphFixture &f) {
    for (const auto material : SortedEntities(f.R.view<const Material>())) ComputeBaseColor(f, material);
}

void SaveImage(const fs::path &path, const ViewportImageRgba8 &image) {
    fs::create_directories(path.parent_path());
    const auto png = EncodeImagePngRgba8(image.Pixels, image.Width, image.Height, path.string());
    if (!png) throw std::runtime_error(png.error());
    if (const auto saved = File::WriteAtomic(path, *png); !saved) throw std::runtime_error(saved.error());
}

ViewportImageRgba8 CaptureImage(Fixture &f, unsigned frames) {
    Draw(f, frames);
    ConvergeViewportImages(f.R);
    auto image = ReadbackViewportImage(f.R, FirstViewport(f.R));
    if (!image) throw std::runtime_error(image.error());
    return std::move(*image);
}

void CheckImage(Fixture &f, std::string_view name, unsigned frames = 64) {
    auto image = CaptureImage(f, frames);
    const auto &actual = image.Pixels;
    const auto filename = std::format("{}.png", name);
    const auto output = fs::path{MESHEDITOR_BUILD_DIR} / "ray-tracing-failures";
    const auto expected = File::Read(References / filename).and_then([&](const auto &bytes) { return DecodeImageRgba8(bytes, filename); });
    if (!expected || expected->Width != image.Width || expected->Height != image.Height || actual.size() != expected->Pixels.size()) {
        SaveImage(output / filename, image);
        boost::ut::expect(false) << "Missing or invalid reference" << filename << "capture" << output.string();
        return;
    }
    std::vector<std::byte> diff(actual.size());
    size_t changed{};
    for (size_t i = 0; i < actual.size(); i += 4) {
        int peak{};
        for (size_t c = 0; c < 4; ++c) {
            const int delta = std::abs(int(expected->Pixels[i + c]) - int(actual[i + c]));
            peak = std::max(peak, delta);
            diff[i + c] = std::byte(std::min(255, delta * 8));
        }
        diff[i + 3] = std::byte{255};
        changed += peak > 3;
    }
    if (changed > image.Width * image.Height / 2000) {
        SaveImage(output / filename, image);
        image.Pixels = std::move(diff);
        SaveImage(output / std::format("{}-diff.png", name), image);
        boost::ut::expect(false) << filename << changed << "pixels differ by more than 3/255; images in" << output.string();
    }
}

void CheckStability(Fixture &f, const char *path, mtl::Extent2D extent) {
    const auto &ctx = f.R.Resources.get<const mtl::Context>();
    const size_t channels = size_t(extent.Width) * extent.Height * 4;
    mtl::ResidentBuffer readback{ctx, channels * sizeof(_Float16)};
    std::vector<_Float16> first;
    for (unsigned frame = 0; frame < 32; ++frame) {
        const auto &image = Draw(f, 1).Targets.Screen->SceneColorImage;
        if (image.Extent != extent || !mtl::CopyTextureRegion(ctx, image, 0, 0, extent, *readback, extent.Width * 4 * sizeof(_Float16)))
            throw std::runtime_error(std::format("Cannot read HDR frame for {}", path));
        const std::span pixels{reinterpret_cast<const _Float16 *>(readback.Contents().data()), channels};
        if (first.empty()) first.assign(pixels.begin(), pixels.end());
        for (size_t i = 0; i < channels; ++i) {
            const float value = pixels[i], reference = first[i];
            if (!std::isfinite(value) || std::abs(value - reference) > .002f * (1.f + std::abs(reference))) {
                boost::ut::expect(false) << std::format("{} frame {}, pixel ({}, {}), channel {}: {} vs {}", path, frame, i / 4 % extent.Width, i / 4 / extent.Width, i % 4, value, reference);
                return;
            }
        }
    }
}
} // namespace

void TestRayTracing() {
    boost::ut::test("ray tracing viewport images") = [] {
        GraphFixture f;
        for (const auto &row : Scenes) {
            const TestDir dir{"ray-viewport"};
            f.Begin(dir);
            Load(f, row.Scene, row.Path, Preview);
            if (row.Computed) ComputeBaseColor(f, NamedMaterial(f, row.Computed));
            CheckImage(f, row.Image);
            const auto viewport = FirstViewport(f.R);
            if (row.Next.OneFragment) {
                // The frame that overflows the lists adds no samples, so 65 frames accumulate as many as the first image's 64.
                auto &targets = f.R.edit<Viewport>(viewport).Targets;
                targets.Patterns->FragmentCapacity = 1u;
                auto &rays = *targets.RayTracing;
                rays.Frames = rays.SampleIndex = rays.JitterIndex = 0u;
                CheckImage(f, row.Image, 65);
            }
            if (row.Next.Diffuse) {
                f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Diffuse>(viewport, DiffuseLighting::RayTraced));
                CheckImage(f, std::format("{}-diffuse", row.Image));
            }
            if (row.Next.Raster) {
                f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(viewport, false));
                CheckImage(f, std::format("{}-raster", row.Image), 1);
            }
            if (row.Scene == FixtureScene::Features) {
                f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(viewport, true));
                f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Denoise>(viewport, false));
                f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Diffuse>(viewport, DiffuseLighting::Environment));
                f.Do(action::UpdateOf<&ViewportDisplay::Shadows, &ShadowSettings::Samples>(viewport, 16u));
                const auto soft = CaptureImage(f, 1).Pixels;
                for (const auto e : SortedEntities(f.R.view<const SceneLight>())) {
                    const auto light = f.R.get<const SceneLight>(e);
                    if (light.Type == LightType::Directional) f.Do(action::UpdateOf<&SceneLight::AngularDiameter>(e, 0.f));
                    else f.Do(action::UpdateOf<&SceneLight::Radius>(e, 0.f));
                    const auto hard = CaptureImage(f, 1).Pixels;
                    size_t changed = 0;
                    for (size_t i = 0; i < soft.size(); i += 4) {
                        if (std::abs(int(soft[i]) - int(hard[i])) > 3) ++changed;
                    }
                    // A light with shadows off has no shadows to soften.
                    const auto *links = f.R.try_get<const LightLinks>(e);
                    if (links && links->Shadow == LinkCollection{.IncludeRoot = false}) boost::ut::expect(changed == 0u) << GetName(f.R, e) << "changed shadow pixels" << changed;
                    else boost::ut::expect(changed > 20u) << GetName(f.R, e) << "changed shadow pixels" << changed;
                    if (light.Type == LightType::Directional) f.Do(action::UpdateOf<&SceneLight::AngularDiameter>(e, light.AngularDiameter));
                    else f.Do(action::UpdateOf<&SceneLight::Radius>(e, light.Radius));
                }
            }
            if (row.Next.MoveGlass) {
                f.Do(action::UpdateOf<&Transform::P>(Node(f, 1), vec3{.8f, 2.f, 0.f}));
                CheckImage(f, "glass-moving", 1);
                CheckImage(f, "glass-settled");
            }
            if (row.Next.Pose) {
                f.Do(action::timeline::SetFrame{13});
                CheckImage(f, "skin-posed");
            }
            boost::ut::expect(f.P->Close());
        }
    };
    // Two viewports trace the bottom-level structures one cache holds, and after an edit moves a cube's vertices each shows the shadows the other shows.
    boost::ut::test("ray tracing shared geometry") = [] {
        GraphFixture f;
        const TestDir dir{"ray-shared"};
        f.Begin(dir);
        Load(f, FixtureScene::Features, "tests/fixtures/usd/ray_features.usda", Preview);
        const auto first = FirstViewport(f.R);
        f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Enabled>(first, false));
        f.Do(action::view::AddViewport{});
        const auto viewports = SortedEntities(f.R.view<const Viewport>());
        const auto second = *std::ranges::find_if(viewports, [&](state::Entity e) { return e != first; });
        f.R.replace<ViewportPanel>(second, ViewportPanel{.Extent = {Preview.Width, Preview.Height}});
        for (const auto [entity, name] : f.R.view<const Name>().each())
            if (name.Value == "Camera" && HasLens(f.R, entity)) f.Do(action::view::SetLookThroughCamera{second, entity});
        f.Do(action::view::SetViewportShading{second, ViewportShadingMode::Rendered});
        f.Do(action::UpdateOf<&ViewportDisplay::ShowOverlays>(second, false));
        f.Do(action::UpdateOf<&RenderedLighting::Value, &PBRViewportLighting::WorldOpacity>(second, f.R.get<const RenderedLighting>(first).Value.WorldOpacity));
        const auto images = [&] {
            f.P->Settle();
            for (const auto viewport : {first, second}) f.R.edit<Viewport>(viewport).RenderRequested = true;
            SubmitViewports(f.R);
            WaitForRender(f.R);
            ConvergeViewportImages(f.R);
            std::array<std::vector<std::byte>, 2> pixels;
            for (const auto [i, viewport] : std::views::enumerate(std::array{first, second})) {
                auto image = ReadbackViewportImage(f.R, viewport);
                if (!image) throw std::runtime_error(image.error());
                pixels[i] = std::move(image->Pixels);
            }
            return pixels;
        };
        const auto before = images();
        boost::ut::expect(before[0] == before[1]);
        state::Entity cube{};
        for (const auto [entity, name] : f.R.view<const Name>().each())
            if (name.Value == "Plain") cube = entity;
        f.Do(action::selection::Select{cube});
        f.Do(action::view::SetInteractionMode{InteractionMode::Edit});
        f.Do(action::selection::SelectAll{});
        f.Do(action::view::TransformSelection{Transform{.P = {0, .5f, 0}}});
        f.Do(action::view::SetInteractionMode{InteractionMode::Object});
        const auto after = images();
        boost::ut::expect(after[0] == after[1]);
        boost::ut::expect(after[0] != before[0]);
        boost::ut::expect(f.P->Close());
    };
    boost::ut::test("ray tracing fixed-input stability") = [] {
        Fixture f;
        for (const auto &row : Scenes) {
            const TestDir dir{"ray-stability"};
            f.Begin(dir);
            const auto extent = row.Scene == FixtureScene::MixedGlass ? mtl::Extent2D{2560, 1600} : Preview;
            Load(f, row.Scene, row.Path, extent);
            f.Do(action::UpdateOf<&ViewportDisplay::RayTracing, &RayTracingSettings::Denoise>(FirstViewport(f.R), false));
            CheckStability(f, row.Path, extent);
            boost::ut::expect(f.P->Close());
        }
    };
}

void WriteRayTracingBenchmarks(const fs::path &dir) {
    boost::ut::test("ray tracing benchmark documents") = [&] {
        GraphFixture f;
        fs::create_directories(dir);
        for (const auto &[scene, path, name] : BenchmarkScenes) {
            const TestDir project{"ray-benchmark"};
            f.Begin(project);
            Load(f, scene, path, {1280, 800});
            if (scene == FixtureScene::Patterns) ComputeBaseColors(f);
            const auto workspace = workspace::Serialize(workspace::Capture(f.R, PanelsState{}));
            boost::ut::expect(f.P->SaveArchive(dir / std::format("{}.actions", name), project::ArchiveForm::Actions, workspace));
            boost::ut::expect(f.P->Close());
        }
    };
}
