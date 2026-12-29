#include "action/Io.h"
#include "editor/AudioIntegration.h"
#include "state/Registry.h"
#include "viewport/ViewportScene.h"

#include "File.h"
#include "Profile.h"
#include "Variant.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "animation/Fields.h"
#include "audio/AcousticMaterial.h"
#include "audio/RealImpact.h"
#include "audio/RealImpactComponents.h"
#include "gltf/GltfScene.h"
#include "graph/BuiltinSubgraphs.h"
#include "graph/Graph.h"
#include "graph/MaterialGraphs.h"
#include "graph/MaterialImport.h"
#include "image/ImageDecode.h"
#include "mesh/Neighborhood.h"
#include "mesh/Primitives.h"
#include "ml/Models.h"
#include "numeric/Angles.h"
#include "object/ObjectOps.h"
#include "render/GpuBuffers.h"
#include "render/MaterialComponents.h"
#include "scene/Defaults.h"
#include "timeline/Timeline.h"
#include "usd/SceneExport.h"
#include "usd/SceneImport.h"
#include "viewport/Viewport.h"
#include "viewport/ViewportEvents.h"

using numeric::Radians;

namespace action::io {
namespace {
void LoadGltfFile(state::Registry &r, const std::filesystem::path &path) {
    const profile::CpuScope scope{"LoadGltfFile"};
    auto result = gltf::LoadGltf(path, r);
    if (!result) {
        Fail(r, std::format("Error loading glTF file '{}': {}", path.string(), result.error().Message), result.error().UnsupportedExtensions);
        return;
    }

    // Group unassigned face images in a document subgraph named after their prefiltered light.
    for (const auto scene : SortedEntities(r.view<const ImageLight>())) {
        const auto *light = std::get_if<PrefilteredImageLight>(&r.get<const ImageLight>(scene).Source);
        if (!light) continue;
        auto faces = std::ranges::to<std::vector>(std::views::join(light->SpecularImagesByMip));
        std::erase(faces, state::Null);
        SortUnique(faces);
        const auto held = [&](state::Entity face) { return std::ranges::any_of(r.view<const graph::SubgraphItems>().each(), [&](const auto &entry) { return std::ranges::binary_search(std::get<1>(entry).Items, face); }); };
        if (!faces.empty() && std::ranges::none_of(faces, held)) graph::CreateSubgraphOfItems(r, state::Document, std::move(faces), {}, light->Name);
    }
    // On live loads, switch the active viewport to the first camera next frame.
    if (result->FirstCameraObject != state::Null) r.get_or_emplace<PendingViewSetup>(state::Document).LookThroughEntity = result->FirstCameraObject;
    if (result->ImportedAnimation) {
        JumpToStartFrame(r);
        r.edit<LastEvaluatedFrame>(state::Document).Value = -1;
    }
}
void LoadUsdFile(state::Registry &r, const std::filesystem::path &path) {
    const profile::CpuScope scope{"LoadUsdFile"};
    const auto camera = usd::LoadStage(r, path);
    if (!camera) return Fail(r, std::format("Error loading USD file '{}': {}", path.string(), camera.error()));
    if (*camera != state::Null) r.get_or_emplace<PendingViewSetup>(state::Document).LookThroughEntity = *camera;
}
void LoadImageFile(state::Registry &r, const std::filesystem::path &path, bool splats) {
    using namespace graph;
    if (!ml::Installed(splats ? "image2splats" : "image2mesh")) return Fail(r, std::format("No model that makes {} of an image is installed", splats ? "splats" : "a mesh"));
    const auto added = AddImageFile(r, path);
    if (!added) return Fail(r, added.error());
    const auto mesh = r.create(), image = r.create();
    r.emplace<Op>(image, Op{.Node = "documentimage", .Images = {{"in", ImageRead{*added, true}}}});
    RootGraph(r, mesh, image, KindOf<Op>);
    state::Entity made;
    uint16_t input{};
    std::optional<uint16_t> output;
    if (splats) {
        action::nodes::Apply(r, action::nodes::AddNode{mesh, action::nodes::KindNode{KindOf<ImageToSplats>}});
        made = r.get<const GraphNodes>(mesh).Last;
    } else {
        made = CreateSubgraphNode(r, mesh, BuiltinSubgraphId::ImageToObject);
        const auto &ports = InterfaceOf(r, made)->Ports;
        input = ports.front().Id;
        output = ports.back().Id;
    }
    action::nodes::Apply(r, action::nodes::Link{mesh, image, InputCountOf(r, image), made, input});
    action::nodes::Apply(r, action::nodes::SetDisplay{mesh, made, output});
    AddMeshObject(r, mesh, MeshObjectCreateInfo{.Name = path.stem().string()});
}
} // namespace

void Apply(state::Registry &r, const Action &action) {
    const auto add_scene = [&] {
        const auto scene = r.create();
        r.emplace<Scene>(scene);
        EmplaceUniqueName(r, scene, "Scene");
        const auto viewport = r.create();
        r.emplace<ViewportScene>(viewport, scene);
        EmplaceUniqueName(r, viewport, "Viewport");
    };
    std::visit(
        overloaded{
            [&](const LoadDefaultScene &) { add_scene(); AddDefaultSceneContent(r); },
            [&](const LoadEmptyScene &) { add_scene(); },
            [&](const Load &a) {
                const auto &path = a.Path;
                auto ext = path.extension().string();
                std::ranges::transform(ext, ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
                if (ext == ".gltf" || ext == ".glb") LoadGltfFile(r, a.Path);
                else if (std::ranges::contains(usd::StageExtensions, ext)) LoadUsdFile(r, a.Path);
                else if (ext == ".obj" || ext == ".ply") RequestImportMesh(r, path, MeshObjectCreateInfo{.Name = path.stem().string()});
                else if (ext.size() > 1 && std::format(";{};", ImageFileExtensions).contains(std::format(";{};", ext.substr(1)))) LoadImageFile(r, path, a.Splats);
                else if (ext == ".mtlx") {
                    if (const auto imported = graph::ImportMaterialX(r, path); !imported) Fail(r, std::format("Error loading MaterialX file '{}': {}", path.string(), imported.error()));
                } else Fail(r, std::format("Unsupported file format: '{}'", ext));
            },
            [&](const SaveGltf &a) {
                const auto bake = graph::BakeMaterialInputs(r, a.BakeSize);
                std::vector<std::string> warnings;
                if (auto save = gltf::SaveGltf(a.Path, r, {.Baked = bake.Materials, .Warnings = &warnings}); !save) {
                    return Fail(r, std::format("Error saving glTF file '{}': {}", a.Path.string(), save.error()));
                }
                for (auto &warning : warnings) Warn(r, std::move(warning));
                if (!r.view<const ObjectMaterialVariants>().empty()) Warn(r, "glTF saves the mesh materials and document material variants. Object material bindings and variant sets require USD.");
                for (const auto &unbaked : bake.Unbaked) Fail(r, std::format("Saved glTF file '{}': {}", a.Path.string(), unbaked));
                const auto records = r.Resources.get<const MaterialRecords>().GetSpan<PBRMaterial>();
                for (const auto [entity, material] : r.view<const Material>().each()) {
                    const auto &m = records[material.Index];
                    const auto *program = r.try_get<const graph::MaterialProgram>(entity);
                    const auto *clips = r.try_get<const AnimationClips>(entity);
                    const bool keyed = clips && std::ranges::any_of(clips->Clips, [](const auto &clip) {
                                           return clip.Find(animation::Target<&PBRMaterial::Displacement>()) || clip.Find(animation::Target<&PBRMaterial::DisplacementUV>());
                                       });
                    if (keyed || HasDisplacementValue(m) || (program && program->Displacement))
                        Fail(r, std::format("Saved glTF file '{}'. Material '{}' lost its displacement, which glTF does not hold", a.Path.string(), material.Name));
                    for (const auto &input : GltfModelOf(m).Lost) Fail(r, std::format("Saved glTF file '{}': material '{}' has input '{}', which glTF can't hold exactly", a.Path.string(), material.Name, input));
                }
            },
            [&](const SaveUsd &a) {
                const auto save = usd::SaveStage(a.Path, r, a.SamplesPerFrame, a.PreviewSize);
                if (!save) return Fail(r, std::format("Error saving USD file '{}': {}", a.Path.string(), save.error()));
                for (const auto &problem : *save) Fail(r, std::format("Saved USD file '{}': {}", a.Path.string(), problem));
            },
            [&](const SaveMaterialX &a) {
                if (!r.valid(a.Material) || !r.all_of<Material>(a.Material)) return Fail(r, "The entity is not a material");
                graph::ImageExport images{a.Path.parent_path()};
                const auto saved = graph::WriteMaterialX(r, a.Material, &images).and_then([&](const std::string &text) { return File::WriteAtomic(a.Path, std::as_bytes(std::span{text})); });
                if (!saved) return Fail(r, std::format("Error saving MaterialX file '{}': {}", a.Path.string(), saved.error()));
                if (images.Animated) Warn(r, std::format("Standalone MaterialX saves the material at frame {}. Save USD to keep the keyframes.", r.get<const TimelinePlayback>(state::Document).CurrentFrame));
                images.Created.clear();
            },
            [&](const LoadGltf &a) { LoadGltfFile(r, a.Path); },
            [&](const LoadRealImpact &a) {
                auto source = RealImpact::LoadSource(r, a.Path);
                if (!source) {
                    Fail(r, std::move(source.error()));
                    return;
                }

                ClearMeshes(r);
                // Replace document materials and textures along with objects.
                r.destroy(SortedEntities(r.view<const Material>()));
                r.destroy(SortedEntities(r.view<const Udim>()));
                r.destroy(SortedEntities(r.view<const Image>()));
                const auto imported = ImportMesh(
                    r,
                    source->Mesh,
                    MeshObjectCreateInfo{.Name = std::move(source->Name), .Transform = {.R = RealImpact::ObjectRotationToYUp}},
                    true
                );

                if (!imported) {
                    Fail(r, imported.error());
                    return;
                }
                const auto [mesh_entity, object_entity] = *imported;

                // Match by position because npy indices use the original OBJ numbering.
                auto vertex_indices = NearestVertexOrdinals(r.Resources.get<const MeshStore>(), GetMeshPipelines(r), std::array{RecordPoints{GetMesh(r, mesh_entity).GetStoreId(), source->Positions}}).front();

                const auto mesh = GetMesh(r, mesh_entity);
                for (auto &v : vertex_indices) v = *mesh.VertexAt(v);
                const auto &listener_points = source->Listeners;
                const auto created = CreateMesh(r, primitive::CreateMesh(primitive::Cylinder{0.5f * RealImpact::MicWidthMm / 1000.f, RealImpact::MicLengthMm / 1000.f}));
                const auto listener_mesh_entity = AddMeshData(r, created.StoreId);
                for (const auto &listener_point : listener_points) {
                    static const auto rot_z = AngleAxis(std::numbers::pi_v<float> / 2.f, vec3{0, 0, 1}); // The cylinder's axis is Y.
                    const auto listener_object_entity = ::AddMeshObject(
                        r, listener_mesh_entity,
                        {
                            .Name = std::format("RealImpact Microphone: {}", listener_point.Index),
                            .Transform = {
                                .P = listener_point.GetPosition(Defaults::WorldUp, true),
                                .R = AngleAxis(Radians(float(listener_point.AngleDeg)), Defaults::WorldUp) * rot_z,
                            },
                            .Select = MeshObjectCreateInfo::SelectBehavior::None,
                        }
                    );
                    r.emplace<RealImpactMicrophone>(listener_object_entity, listener_point.Index);

                    if (listener_point.Index == RealImpact::CenteredListenerIndex) {
                        if (const auto material_name = RealImpact::FindMaterialName(r.get<Name>(object_entity).Value)) {
                            if (const auto *material = materials::acoustic::Find(*material_name)) r.emplace<AcousticMaterial>(object_entity, *material);
                        }
                        r.emplace<ScaleLocked>(object_entity);
                        r.emplace<RealImpactVertices>(object_entity, vertex_indices, source->Samples);
                        SetImpactMicrophone(r, object_entity, listener_object_entity);
                    }
                }
            },
        },
        action
    );
}
} // namespace action::io
