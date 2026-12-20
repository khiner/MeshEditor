#include "viewport/MaterialPreview.h"

#include "Paths.h"
#include "ProcessEvents.h"
#include "action/Io.h"
#include "assets/MeshImport.h"
#include "gpu/PBRMaterial.h"
#include "graph/MaterialGraphs.h"
#include "mesh/Mesh.h"
#include "mesh/MeshChanges.h"
#include "mesh/MeshComponents.h"
#include "mesh/MeshCreate.h"
#include "mesh/MeshStore.h"
#include "metal/Gpu.h"
#include "metal/PassChain.h"
#include "metal/RenderTarget.h"
#include "numeric/Angles.h"
#include "numeric/QuaternionMath.h"
#include "object/ObjectOps.h"
#include "render/GpuBufferOps.h"
#include "render/Pipelines.h"
#include "render/SceneUpdates.h"
#include "state/Registry.h"
#include "timeline/Timeline.h"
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

// Match Blender preview.blend measurements in Z-up coordinates with negative Y forward.
constexpr vec3 YUp(vec3 v) { return {v.x, v.z, -v.y}; }
quat YUpRotation(vec3 euler_degrees) { return AngleAxis(-std::numbers::pi_v<float> / 2.f, vec3{1, 0, 0}) * FromEulerAngles(Radians(euler_degrees)); }

constexpr std::string_view SubjectMaterial{"Preview"};

// Match Blender's two-meter floor with 20 checks per side and per-corner colors.
MeshSource Floor() {
    constexpr uint32_t Checks = 20u;
    constexpr float Check = 2.f / Checks;
    constexpr std::array Colors{vec4{.1329f, .1329f, .1329f, 1.f}, vec4{.0331f, .0331f, .0331f, 1.f}};
    MeshSource floor{.FlatShaded = true};
    auto &colors = floor.Attrs.Colors0.emplace().Values;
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

// Use the preview material on subject faces and the default record with face colors elsewhere.
MaterialPreviewScene::ShapeObject LoadShape(state::Registry &b, PreviewShape shape, state::Entity scene) {
    // A shape's file has the name of its label without spaces.
    std::string name{field::EnumLabel(shape)};
    std::erase(name, ' ');
    auto file = ReadMeshFile(Paths::Res() / "preview" / (name + ".obj"));
    if (!file) throw std::runtime_error(std::format("Preview shape '{}': {}", name, file.error()));
    MaterialPreviewScene::ShapeObject object{.Shape = shape};
    auto &primitives = file->Primitives;
    const auto subject = [&](uint32_t primitive) { return file->Materials[primitives.MaterialIndices[primitive]].Name == SubjectMaterial; };
    auto &colors = file->Attrs.Colors0.emplace(std::vector<vec4>(file->Mesh.FaceCount(), vec4{1.f}), AttributeDomain::Face).Values;
    file->Attrs.Colors0ComponentCount = 3;
    for (uint32_t face = 0; face < file->Mesh.FaceCount(); ++face) {
        const auto primitive = primitives.ElementPrimitiveIndices[face];
        if (!subject(primitive)) colors[face] = file->Materials[primitives.MaterialIndices[primitive]].BaseColorFactor;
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

void Build(state::Registry &r, MaterialPreviewScene &preview) {
    preview.R.reset(new state::Registry);
    auto &b = *preview.R;
    b.Resources.borrow(r.Resources.get<mtl::Gpu>());
    InitEngine(b, &r);
    SetupDocument(b);
    action::io::Apply(b, action::io::LoadEmptyScene{});
    ProcessComponentEvents(b);
    preview.Viewport = FirstViewport(b);
    b.edit<Viewport>(preview.Viewport).Overlays = false;
    const auto scene = SceneOf(b, preview.Viewport);
    constexpr auto Unselected = MeshObjectCreateInfo::SelectBehavior::None;
    preview.Floor = AddMesh(b, CreateMesh(b, Floor()).StoreId, {.Name = "Floor", .Select = Unselected, .Scene = scene}).second;
    // Use Blender area light watts as lumens here because both renderers divide flux by π times area.
    AddLight(b, {.Name = "SquaredLight", .Transform = {.P = YUp(vec3{-1.0845f, -.5092f, .466f}), .R = YUpRotation(vec3{-9.86f, -76.24f, 35.11f})}, .Select = Unselected, .Scene = scene}, SceneLight{.Intensity = 8.f / std::numbers::pi_v<float>, .Type = LightType::Rectangle, .Width = .4f, .Height = .4f});
    AddLight(b, {.Name = "CircularLight", .Transform = {.P = YUp(vec3{.9256f, -1.1602f, 1.0034f}), .R = YUpRotation(vec3{22.21f, 55.36f, -23.f})}, .Select = Unselected, .Scene = scene}, SceneLight{.Intensity = 54.978f / std::numbers::pi_v<float>, .Type = LightType::Ellipse, .Width = .33f, .Height = .33f});
    // A 100 mm lens on a 32 mm sensor.
    const vec3 eye = YUp(vec3{.9236f, .0009f, .7248f}), toward = YUp(vec3{-.8367f, 0, -.5477f});
    b.patch<ViewCameraState>(preview.Viewport, [&](ViewCameraState &view) {
        view.Active = ViewCamera{eye, eye + toward * 1.1f, Perspective{.FieldOfViewRad = 2.f * std::atan(16.f / 100.f), .FarClip = 4.f, .NearClip = .01f}};
    });
    b.patch<ViewportDisplay>(preview.Viewport, [](ViewportDisplay &display) {
        display.ViewportShading = display.FillMode = ViewportShadingMode::Rendered;
        display.ShowOverlays = false;
        display.RayTracing.Enabled = true;
        // Trace a diffuse bounce to illuminate unlit faces from the floor.
        display.RayTracing.Diffuse = DiffuseLighting::RayTraced;
    });
}

// Append the active scene's evaluated domes after the preview rig. The two registries
// share texture and distribution slots, but instance indices and light links are local.
void SyncDomes(const state::Registry &r, MaterialPreviewScene &preview, const SceneBuffers *world) {
    auto &b = *preview.R;
    auto &scene = b.edit<SceneBuffers>(SceneOf(b, preview.Viewport));
    const auto &owner = r.Resources.get<const GpuBuffers>();
    const auto domes = owner.LightBindings.GetSpan<LightBinding>(world ? world->VisibleLights(false, true) : Range{});
    const auto count = uint32_t(domes.size());
    auto &slots = preview.DomeTransforms;
    const bool has_dome = world && world->HasDome;
    const bool layout = slots.Count != count || scene.Lights.Count != scene.DomeStart + count;
    bool changed = layout || scene.HasDome != has_dome;
    if (!changed && !count) return;
    auto &buffers = b.Resources.get<GpuBuffers>();
    const auto first = uint32_t(buffers.LightIndices.size());
    if (slots.Count != count) {
        if (slots.Count) FreeInstances(b, slots);
        slots = AllocateInstances(b, count);
    }
    if (layout) {
        scene.Lights.Count = scene.DomeStart + count;
        auto lights = buffers.LightBindings.SetCount<LightBinding>(scene.Lights.Count).subspan(scene.DomeStart);
        buffers.LightSources.SetCount<LightSource>(first + count);
        for (uint32_t i = 0; i < count; ++i) lights[i] = {slots.Offset + i, first + i};
    }

    const auto sources = owner.LightSources.GetSpan<LightSource>();
    const auto transforms = owner.Instances.TransformBuffer.GetSpan<Affine>();
    auto values = buffers.LightSources.GetMutableSpan<LightSource>({first, count});
    auto models = buffers.Instances.TransformBuffer.GetMutableSpan<Affine>(slots);
    for (uint32_t i = 0; i < count; ++i) {
        const auto &source = sources[domes[i].Source];
        const auto &model = transforms[domes[i].Transform];
        if (!layout && models[i] == model && std::ranges::equal(BytesOf(values[i]), BytesOf(source))) continue;
        values[i] = source;
        models[i] = model;
        changed = true;
    }
    scene.HasDome = has_dome;
    if (changed) RequestFrame(b, preview.Viewport);
}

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
    // Fix the preview size before this frame's submission renders the UI image.
    const bool sized = SyncViewportRenderResources(b, preview->Viewport, RenderExtentPx(b, preview->Viewport));
    preview->Asked = MaterialPreviewScene::Subject{material, {path.begin(), path.end()}};
    const auto &viewport = b.get<const Viewport>(preview->Viewport);
    const auto &image = viewport.Targets.Screen->FinalColorImage;
    // A display change skips one frame and would leave a new image empty.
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
    // Avoid substituting a lit material or Solid view for the selected node.
    // Skip the spinner if compilation finishes by the following frame.
    const bool waits = viewport.Compiling && viewport.Shading.Display != b.get<const ViewportDisplay>(preview->Viewport);
    return waits && GetPipelines(b).Main.Compiler.Compiling() ? nullptr : &image;
}

void SubmitMaterialPreview(state::Registry &r) {
    auto *preview = r.Resources.find<MaterialPreviewScene>();
    if (!preview) return;
    auto subject = std::exchange(preview->Asked, std::nullopt);
    if (!subject || !r.valid(subject->Material) || !r.all_of<Material>(subject->Material)) {
        // Release ray targets for hidden previews and redraw on next display.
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
    const auto source = settings.World && active != state::Null ? SceneOf(r, active) : state::Null;
    const auto *world = source != state::Null ? r.try_get<const ImageLight>(source) : nullptr;
    MaterialPreviewScene::Drawn drawn{std::move(*subject), settings, world ? std::optional{*world} : std::nullopt, graph::MaterialsRevision(r)};
    if (preview->Shown != drawn) {
        // Show node output as unlit base color on the default record.
        const bool value = !drawn.Subject.Path.empty();
        SetShape(*preview, drawn.Settings.Shape);
        if (value) Hide(b, preview->Floor);
        else Show(b, preview->Floor);
        b.patch<ViewportDisplay>(preview->Viewport, [&](ViewportDisplay &display) { display.DebugChannel = value ? DebugChannel::BaseColor : DebugChannel::None; });
        graph::ShowNodeValue(r, b, drawn.Subject.Material, drawn.Subject.Path);
        if (const auto scene = SceneOf(b, preview->Viewport); drawn.World) b.emplace_or_replace<ImageLight>(scene, *drawn.World);
        else b.remove<ImageLight>(scene);
        const auto &shape = *preview->Shape;
        if (!b.all_of<EvaluatedMesh>(shape.Mesh)) ProcessComponentEvents(b);
        const auto record = value ? 0u : r.get<const Material>(drawn.Subject.Material).Index;
        auto materials = b.Resources.get<MeshStore>().EditPrimitiveMaterials(*DrawnStoreId(b, shape.Mesh));
        for (const auto primitive : shape.Subject) materials[primitive] = record;
        // Publish the assignment through the same displacement, layout and shading updates as document meshes.
        b.Resources.get<MeshChanges>().Material.emplace(shape.Mesh);
        RequestFrame(b, preview->Viewport);
        preview->Shown = std::move(drawn);
    }
    const auto &shown = preview->Shown->Subject;
    const auto *program = r.try_get<const graph::MaterialProgram>(shown.Material);
    if (!shown.Path.empty() || (program && ((program->Needs | (program->Displacement ? program->Displacement->Needs : 0u)) & OpNeedsTime))) {
        b.edit<TimelinePlayback>(state::Document).CurrentFrame = r.get<const TimelinePlayback>(state::Document).CurrentFrame;
        const auto fps = r.get<const TimelineRange>(state::Document).Fps;
        if (b.get<const TimelineRange>(state::Document).Fps != fps) b.patch<TimelineRange>(state::Document, [&](auto &range) { range.Fps = fps; });
    }
    ProcessComponentEvents(b);
    SyncDomes(r, *preview, source != state::Null ? r.try_get<const SceneBuffers>(source) : nullptr);
    SubmitViewports(b);
}

bool MaterialPreviewInProgress(const state::Registry &r) {
    const auto *preview = r.Resources.find<MaterialPreviewScene>();
    if (!preview || !preview->Shown) return false;
    const auto &viewport = preview->R->get<const Viewport>(preview->Viewport);
    return viewport.Compiling || RayTracingActive(viewport);
}
