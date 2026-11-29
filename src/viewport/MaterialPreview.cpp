#include "viewport/MaterialPreview.h"

#include "Paths.h"
#include "ProcessEvents.h"
#include "action/Io.h"
#include "assets/MeshImport.h"
#include "gpu/PBRMaterial.h"
#include "graph/MaterialGraphs.h"
#include "mesh/Mesh.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshCreate.h"
#include "mesh/MeshStore.h"
#include "metal/Gpu.h"
#include "metal/PassChain.h"
#include "metal/RenderTarget.h"
#include "numeric/Angles.h"
#include "numeric/QuaternionMath.h"
#include "object/ObjectOps.h"
#include "render/GpuBuffers.h"
#include "render/Pipelines.h"
#include "render/SceneUpdates.h"
#include "state/Registry.h"
#include "viewport/FrameState.h"
#include "viewport/RenderExtent.h"
#include "viewport/ViewCamera.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/Viewport.h"
#include "viewport/ViewportComponents.h"
#include "viewport/ViewportDisplay.h"

#include <format>

namespace {
using numeric::Radians;

// The scene's measurements are those of Blender's preview.blend, in its Z-up frame with negative Y forward.
constexpr vec3 YUp(vec3 v) { return {v.x, v.z, -v.y}; }
quat YUpRotation(vec3 euler_degrees) { return AngleAxis(-std::numbers::pi_v<float> / 2.f, vec3{1, 0, 0}) * FromEulerAngles(Radians(euler_degrees)); }

// The material of a shape file whose faces draw the previewed material.
constexpr std::string_view SubjectMaterial{"Preview"};

// A two meter floor of twenty checks a side, each a face with its color at its corners, as the checker texture of Blender's floor colors it.
MeshSource Floor() {
    constexpr uint32_t Checks = 20u;
    constexpr float Check = 2.f / Checks;
    constexpr std::array Colors{vec4{.1329f, .1329f, .1329f, 1.f}, vec4{.0331f, .0331f, .0331f, 1.f}};
    MeshSource floor{.FlatShaded = true};
    auto &colors = floor.Attrs.Colors0.emplace();
    floor.Attrs.Colors0ComponentCount = 3;
    for (uint32_t y = 0; y < Checks; ++y) {
        for (uint32_t x = 0; x < Checks; ++x) {
            const float x0 = -1.f + Check * float(x), y0 = -1.f + Check * float(y);
            const auto first = uint32_t(floor.Data.Positions.size());
            for (const auto corner : {vec3{x0, y0, 0}, vec3{x0 + Check, y0, 0}, vec3{x0 + Check, y0 + Check, 0}, vec3{x0, y0 + Check, 0}}) floor.Data.Positions.push_back(YUp(corner));
            floor.Data.AddFace(std::array{first, first + 1u, first + 2u, first + 3u});
            colors.insert(colors.end(), 4u, Colors[(x + y) % 2u]);
        }
    }
    return floor;
}

// Loads the shape's file as one object.
// Its faces of the subject material draw the previewed material, and each other face draws its material's color on the default record.
MaterialPreviewScene::ShapeObject LoadShape(state::Registry &b, PreviewShape shape, state::Entity scene) {
    // A shape's file has the name of its label without spaces.
    std::string name{field::EnumLabel(shape)};
    std::erase(name, ' ');
    auto file = ReadMeshFile(Paths::Res() / "preview" / (name + ".obj"));
    if (!file) throw std::runtime_error(std::format("Preview shape '{}': {}", name, file.error()));
    MaterialPreviewScene::ShapeObject object{.Shape = shape};
    auto &primitives = file->Primitives;
    const auto subject = [&](uint32_t primitive) { return file->Materials[primitives.MaterialIndices[primitive]].Name == SubjectMaterial; };
    auto &colors = file->Attrs.Colors0.emplace(file->Mesh.Positions.size(), vec4{1.f});
    file->Attrs.Colors0ComponentCount = 3;
    for (uint32_t face = 0; face < file->Mesh.FaceCount(); ++face) {
        const auto primitive = primitives.ElementPrimitiveIndices[face];
        if (subject(primitive)) continue;
        for (const auto vertex : file->Mesh.Face(face)) colors[vertex] = file->Materials[primitives.MaterialIndices[primitive]].BaseColorFactor;
    }
    for (uint32_t primitive = 0; primitive < primitives.MaterialIndices.size(); ++primitive) {
        if (subject(primitive)) object.Subject.push_back(primitive);
    }
    std::ranges::fill(primitives.MaterialIndices, 0u);
    auto created = CreateMesh(b, {.Data = std::move(file->Mesh), .Attrs = std::move(file->Attrs), .Primitives = std::move(primitives)});
    std::tie(object.Mesh, object.Object) = AddMesh(b, created.StoreId, {.Name = name, .Select = MeshObjectCreateInfo::SelectBehavior::None, .Scene = scene});
    if (!created.AuthoredCornerNormals.empty()) b.emplace<AuthoredCornerNormals>(object.Mesh, std::move(created.AuthoredCornerNormals));
    return object;
}

// Builds the preview registry with the floor, the lights and the view of Blender's preview scene.
void Build(state::Registry &r, MaterialPreviewScene &preview) {
    preview.R.reset(new state::Registry);
    auto &b = *preview.R;
    b.Resources.borrow(r.Resources.get<mtl::Gpu>());
    InitEngine(b, &r);
    SetupDocument(b);
    action::io::Apply(b, action::io::LoadEmptyScene{});
    ProcessComponentEvents(b);
    preview.Viewport = FirstViewport(b);
    // A preview draws no overlay, outline or wire.
    b.edit<Viewport>(preview.Viewport).Overlays = false;
    const auto scene = SceneOf(b, preview.Viewport);
    constexpr auto Unselected = MeshObjectCreateInfo::SelectBehavior::None;
    preview.Floor = AddMesh(b, CreateMesh(b, Floor()).StoreId, {.Name = "Floor", .Select = Unselected, .Scene = scene}).second;
    // Blender's watts of an area light are this renderer's lumens, since both divide the flux by pi times the area.
    AddLight(b, {.Name = "SquaredLight", .Transform = {.P = YUp(vec3{-1.0845f, -.5092f, .466f}), .R = YUpRotation(vec3{-9.86f, -76.24f, 35.11f})}, .Select = Unselected, .Scene = scene}, SceneLight{.Intensity = 8.f, .Type = LightType::Rectangle, .Size = {.4f, .4f}});
    AddLight(b, {.Name = "CircularLight", .Transform = {.P = YUp(vec3{.9256f, -1.1602f, 1.0034f}), .R = YUpRotation(vec3{22.21f, 55.36f, -23.f})}, .Select = Unselected, .Scene = scene}, SceneLight{.Intensity = 54.978f, .Type = LightType::Ellipse, .Size = {.33f, .33f}});
    // A 100 mm lens on a 32 mm sensor.
    const vec3 eye = YUp(vec3{.9236f, .0009f, .7248f}), toward = YUp(vec3{-.8367f, 0, -.5477f});
    b.patch<ViewCameraState>(preview.Viewport, [&](ViewCameraState &view) {
        view.Active = ViewCamera{eye, eye + toward * 1.1f, Perspective{.FieldOfViewRad = 2.f * std::atan(16.f / 100.f), .FarClip = 4.f, .NearClip = .01f}};
    });
    b.patch<ViewportDisplay>(preview.Viewport, [](ViewportDisplay &display) {
        display.ViewportShading = display.FillMode = ViewportShadingMode::Rendered;
        display.ShowOverlays = false;
        display.RayTracing.Enabled = true;
        // A traced diffuse bounce carries the floor's light to the faces the lights do not reach.
        display.RayTracing.Diffuse = DiffuseLighting::RayTraced;
    });
}

// Replaces the scene's shape with the one asked for.
void SetShape(MaterialPreviewScene &preview, PreviewShape shape) {
    if (preview.Shape && preview.Shape->Shape == shape) return;
    auto &b = *preview.R;
    if (preview.Shape) Destroy(b, preview.Shape->Object);
    preview.Shape = LoadShape(b, shape, SceneOf(b, preview.Viewport));
}
} // namespace

void MaterialPreviewScene::Close::operator()(state::Registry *b) const {
    WaitForRender(*b);
    DeinitViewport(*b);
    delete b;
}
void Reset(MaterialPreviewScene &preview, state::Registry &) { preview = {}; }

const mtl::Texture *ShowMaterialPreview(state::Registry &r, state::Entity material, std::span<const state::Entity> path, uvec2 extent) {
    auto *preview = r.Resources.find<MaterialPreviewScene>();
    if (!preview) preview = &r.Resources.emplace<MaterialPreviewScene>();
    if (!preview->R) Build(r, *preview);
    auto &b = *preview->R;
    b.Resources.get<FrameState>().DisplayFramebufferScale = r.Resources.get<const FrameState>().DisplayFramebufferScale;
    if (b.get<const ViewportPanel>(preview->Viewport).Extent != extent) b.patch<ViewportPanel>(preview->Viewport, [&](ViewportPanel &panel) { panel.Extent = extent; });
    // The image the UI draws this frame holds its size from here on, and the frame's submission fills it.
    const bool sized = SyncViewportRenderResources(b, preview->Viewport, RenderExtentPx(b, preview->Viewport));
    preview->Asked = MaterialPreviewScene::Subject{material, {path.begin(), path.end()}};
    const auto &viewport = b.get<const Viewport>(preview->Viewport);
    const auto &image = viewport.Targets.Screen->FinalColorImage;
    // A viewport that changes its display records nothing for a frame, and a new image then shows as empty.
    if (sized) {
        const auto &ctx = b.Resources.get<const mtl::Context>();
        auto command = ctx.Begin();
        {
            mtl::PassChain chain{command};
            const std::array colors{mtl::ClearColor(*image)};
            const auto pass = mtl::MakePassDescriptor(colors);
            chain.BeginRender(pass.get(), "MaterialPreviewClear");
        }
        ctx.Commit(std::move(command));
    }
    // Another display is the lit material in place of a node's value, or Solid, which is no preview of the subject.
    // A compile that has ended by the frame after it began shows no spinner.
    const bool waits = viewport.Compiling && viewport.Shading.Display != b.get<const ViewportDisplay>(preview->Viewport);
    return waits && GetPipelines(b).Main.Compiler.Compiling() ? nullptr : &image;
}

void SubmitMaterialPreview(state::Registry &r) {
    auto *preview = r.Resources.find<MaterialPreviewScene>();
    if (!preview) return;
    auto subject = std::exchange(preview->Asked, std::nullopt);
    if (!subject || !r.valid(subject->Material) || !r.all_of<Material>(subject->Material)) {
        // A preview no frame shows holds no ray tracing targets, and draws its subject anew when a frame next shows it.
        if (std::exchange(preview->Shown, std::nullopt)) {
            auto &b = *preview->R;
            WaitForRender(b);
            auto &viewport = b.edit<Viewport>(preview->Viewport);
            viewport.Rays.reset();
            viewport.Targets.RayTracing.reset();
        }
        return;
    }
    auto &b = *preview->R;
    const auto settings = r.get<const MaterialPreview>(subject->Material);
    const auto active = FindActiveViewport(r);
    const auto *world = settings.World && active != state::Null ? r.try_get<const ImageLight>(SceneOf(r, active)) : nullptr;
    MaterialPreviewScene::Drawn drawn{std::move(*subject), settings, world ? std::optional{*world} : std::nullopt, graph::MaterialsRevision(r)};
    if (preview->Shown != drawn) {
        // A node's value draws alone as the default record's base color, without lighting.
        const bool value = !drawn.Subject.Path.empty();
        SetShape(*preview, drawn.Settings.Shape);
        if (value) Hide(b, preview->Floor);
        else Show(b, preview->Floor);
        b.patch<ViewportDisplay>(preview->Viewport, [&](ViewportDisplay &display) { display.DebugChannel = value ? DebugChannel::BaseColor : DebugChannel::None; });
        graph::ShowNodeValue(r, b, drawn.Subject.Material, drawn.Subject.Path);
        if (const auto scene = SceneOf(b, preview->Viewport); drawn.World) b.emplace_or_replace<ImageLight>(scene, *drawn.World);
        else b.remove<ImageLight>(scene);
        // A mesh draws once the event pass derives its record.
        ProcessComponentEvents(b);
        const auto &shape = *preview->Shape;
        const auto record = value ? 0u : r.get<const Material>(drawn.Subject.Material).Index;
        auto materials = b.Resources.get<MeshStore>().EditPrimitiveMaterials(*DrawnStoreId(b, shape.Mesh));
        for (const auto primitive : shape.Subject) materials[primitive] = record;
        b.emplace_or_replace<PbrMeshFeatures>(shape.Mesh, PbrFeaturesOf(r.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>(), std::array{record}));
        RequestFrame(b, preview->Viewport);
        preview->Shown = std::move(drawn);
    }
    ProcessComponentEvents(b);
    SubmitViewports(b);
}

bool MaterialPreviewInProgress(const state::Registry &r) {
    const auto *preview = r.Resources.find<MaterialPreviewScene>();
    if (!preview || !preview->Shown) return false;
    const auto &viewport = preview->R->get<const Viewport>(preview->Viewport);
    return viewport.Compiling || RayTracingActive(viewport);
}
