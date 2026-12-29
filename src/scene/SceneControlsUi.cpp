#include "scene/SceneControlsUi.h"
#include "Camera.h"
#include "FileDialog.h"
#include "Path.h"
#include "TransformMath.h"
#include "VideoReader.h"
#include "action/Animation.h"
#include "action/Audio.h"
#include "action/Bone.h"
#include "action/Errors.h"
#include "action/Object.h"
#include "action/Scene.h"
#include "action/View.h"
#include "animation/MorphWeights.h"
#include "armature/Armature.h"
#include "armature/ArmatureComponents.h"
#include "audio/AudioUi.h"
#include "audio/ModalModes.h"
#include "audio/ScenePlayback.h"
#include "gltf/GltfScene.h"
#include "graph/AudioGraphs.h"
#include "graph/Graph.h"
#include "graph/ModelResults.h"
#include "graph/NodeEditor.h"
#include "image/ImageDecode.h"
#include "materialx/Library.h"
#include "mesh/MeshStore.h"
#include "ml/Models.h"
#include "physics/PhysicsUi.h"
#include "project/Assets.h"
#include "project/Project.h"
#include "render/GpuBufferOps.h"
#include "render/MaterialComponents.h"
#include "render/ObjectGeometry.h"
#include "render/ViewportSubmission.h"
#include "scene/Collections.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "selection/SelectionComponents.h"
#include "selection/SelectionState.h"
#include "timeline/Timeline.h"
#include "timeline/TimelineUi.h"
#include "ui/ChoiceCombo.h"
#include "ui/Context.h"
#include "ui/GoTo.h"
#include "ui/InterfaceUi.h"
#include "ui/ItemList.h"
#include "usd/SceneImport.h"
#include "viewport/InteractionComponents.h"
#include "viewport/RenderExtent.h"
#include "viewport/ViewCameraOps.h"
#include "viewport/Viewport.h"
#include "viewport/ViewportComponents.h"
#include "viewport/ViewportIcons.h"
#include "viewport/ViewportInteractionState.h"
#include "viewport/ViewportOps.h"
#include "volume/MeshVolume.h"
#include "volume/VolumeStore.h"
#include <imgui_stdlib.h>

using numeric::Degrees;

using namespace ImGui;
using EyeAction = action::scene::SetViewportVisibility;

namespace {

using namespace he;

template<auto Member> bool ClipSlider(const char *label, float &v, float min, float max) {
    return SliderFloat(label, &v, min, max, ui::NumberFormat<float>(field::SpecOf<Member>).data(), ImGuiSliderFlags_Logarithmic);
}

void RenderPerspectiveFields(auto &&fields, const Perspective &perspective) {
    const float far_max = std::max(perspective.NearClip + MinNearFarDelta, MaxFarClip);
    const float near_max = perspective.HasFarClip() ? std::clamp(perspective.FarClip - MinNearFarDelta, MinNearClip, MaxNearClip) : MaxNearClip;
    fields.template Draw<&Perspective::FieldOfViewRad>();
    fields.template Draw<&Perspective::NearClip>([&](const char *label, float &v) { return ClipSlider<&Perspective::NearClip>(label, v, MinNearClip, near_max); });
    bool infinite_far = !perspective.HasFarClip();
    if (Checkbox("Infinite far clip", &infinite_far)) fields.template Set<&Perspective::FarClip>(infinite_far ? std::numeric_limits<float>::infinity() : far_max);
    if (perspective.HasFarClip()) {
        fields.template Draw<&Perspective::FarClip>([&](const char *label, float &v) { return ClipSlider<&Perspective::FarClip>(label, v, perspective.NearClip + MinNearFarDelta, far_max); });
    }
}
void RenderOrthographicFields(auto &&fields, const Orthographic &orthographic) {
    fields.template Draw<&Orthographic::Mag, &vec2::x>("X Mag");
    fields.template Draw<&Orthographic::Mag, &vec2::y>("Y Mag");
    // Use the view depth range for lenses without far clipping.
    if (!orthographic.HasFarClip()) return;
    const float near_max = std::clamp(orthographic.FarClip - MinNearFarDelta, MinNearClip, MaxNearClip);
    const float far_min = orthographic.NearClip + MinNearFarDelta;
    fields.template Draw<&Orthographic::NearClip>([&](const char *label, float &v) { return ClipSlider<&Orthographic::NearClip>(label, v, MinNearClip, near_max); });
    fields.template Draw<&Orthographic::FarClip>([&](const char *label, float &v) { return ClipSlider<&Orthographic::FarClip>(label, v, far_min, std::max(far_min, MaxFarClip)); });
}

bool RenderCameraLensEditor(CameraLens &camera, float distance, float viewport_aspect) {
    bool changed = false;
    int proj_i = std::holds_alternative<Orthographic>(camera) ? 1 : 0;
    const char *const proj_names[]{"Perspective", "Orthographic"};
    if (Combo("Projection", &proj_i, proj_names, IM_ARRAYSIZE(proj_names)) && proj_i != int(camera.index())) {
        if (proj_i == 0) camera = PerspectiveFromOrthographic(std::get<Orthographic>(camera), distance);
        else camera = OrthographicFromPerspective(std::get<Perspective>(camera), distance, viewport_aspect);
        changed = true;
    }
    if (auto *perspective = std::get_if<Perspective>(&camera)) RenderPerspectiveFields(ui::ValueEdit{*perspective, changed}, *perspective);
    else RenderOrthographicFields(ui::ValueEdit{std::get<Orthographic>(camera), changed}, std::get<Orthographic>(camera));
    return changed;
}

auto ScaledFloat(float factor, const char *format, float min = 0.f) {
    return [=](const char *name, float &v) {
        float displayed = v * factor;
        if (!DragFloat(name, &displayed, .05f, min, FLT_MAX, format, ImGuiSliderFlags_AlwaysClamp)) return false;
        v = displayed / factor;
        return true;
    };
}

void RenderCameraLensFields(ui::Edit<> fields, state::Entity entity) {
    auto &r = fields.R;
    using C = CameraOptics;
    const auto &camera = r.get<const C>(entity);
    ui::KeyedRow(r, entity, animation::Target<&C::Parallel>(), "Projection", [&](const char *label) {
        int mode = int(camera.Parallel);
        if (Combo(label, &mode, "Perspective\0Orthographic\0")) action::Emit(action::object::SetProjection{mode == 1, fields.Recorded()});
        ui::Describe("Projection", "Use perspective or parallel viewing rays. A projection key changes the projection without resizing the gate.");
    });
    if (camera.Parallel) {
        if (camera.Angular) fields.Draw<&C::Horizontal>("Aspect ratio");
        else fields.Draw<&C::Horizontal>(ScaledFloat(1, "%.5g m", 1.e-8f), "X Mag");
        fields.Draw<&C::HalfHeight>(ScaledFloat(1, "%.5g m", 1.e-8f), "Y Mag");
    } else {
        fields.Draw<&C::Lens>([&](const char *label, float &v) {
            auto degrees = Degrees(camera.Angle());
            if (!DragFloat(label, &degrees, .1f, .001f, 179.999f, "%.3f°", ImGuiSliderFlags_AlwaysClamp)) return false;
            v = camera.Angular ? Radians(degrees) : camera.HalfHeight / std::tan(Radians(degrees) * .5f);
            return true;
        },
                              "Field of view");
        bool automatic = !camera.Horizontal;
        if (ui::PropertyRow row{"Viewport aspect ratio"}; row && Checkbox(row.Label, &automatic)) fields.Set<&C::Horizontal>(automatic ? 0.f : camera.Angular ? DefaultAspectRatio :
                                                                                                                                                                camera.HalfHeight * DefaultAspectRatio);
        if (!automatic && camera.Angular) fields.Draw<&C::Horizontal>("Aspect ratio");
    }
    if (ui::PropertyGroup group{"Lens"}) {
        fields.Draw<&C::Lens>([&](const char *label, float &v) {
            float f = camera.FocalLength();
            if (!ScaledFloat(1000, "%.5g mm", .001f)(label, f)) return false;
            v = camera.Angular ? 2.f * std::atan(camera.HalfHeight / f) : f;
            return true;
        },
                              "Focal length");
        if (!camera.Parallel) {
            if (camera.Horizontal) fields.Draw<&C::Horizontal>(ScaledFloat(camera.Angular ? 2000 * camera.HalfHeight : 2000, "%.5g mm", .001f), "Gate width");
            fields.Draw<&C::HalfHeight>(ScaledFloat(2000, "%.5g mm", .001f), "Gate height");
        }
        fields.Draw<&C::ShiftX>(ScaledFloat(1000, "%.5g mm", -FLT_MAX), "Horizontal offset");
        fields.Draw<&C::ShiftY>(ScaledFloat(1000, "%.5g mm", -FLT_MAX), "Vertical offset");
    }
    if (ui::PropertyGroup group{"Clipping"}) {
        fields.Draw<&C::NearClip>();
        bool infinite = !std::isfinite(camera.FarClip);
        if (ui::PropertyRow row{"Infinite far clip"}; row && Checkbox(row.Label, &infinite)) fields.Set<&C::FarClip>(infinite ? std::numeric_limits<float>::infinity() : MaxFarClip);
        if (!infinite) fields.Draw<&C::FarClip>();
        if (ui::PropertyMatches("Add plane remove plane key planes clipping plane")) {
            const auto *planes = r.try_get<const CameraPlanes>(entity);
            const double time = animation::CurrentSeconds(r);
            using Edit = action::object::EditPlanes;
            if (planes) {
                const auto sample = planes->At(time);
                for (uint32_t i = 0; i < sample.A.size(); ++i) {
                    ui::ScopedID planeID{int(i)};
                    auto plane = sample[i];
                    ui::Gesture(DragFloat4("##plane", &plane.x, .01f), [&] { return Edit{entity, Edit::Set, i, plane}; });
                    ui::Describe("Clipping plane", "Camera-space normal X, Y, Z and distance in meters. Points on the negative side are clipped.");
                    SameLine();
                    if (ui::RemoveButton("Remove plane", "Remove this camera clipping plane.")) action::Emit(Edit{entity, Edit::Remove, i});
                }
            }
            if (Button("Add plane")) action::Emit(Edit{entity, Edit::Add});
            if (planes) {
                SameLine();
                if (Button(planes->Keys.contains(time) ? "Remove plane key" : "Key planes")) action::Emit(Edit{entity, Edit::ToggleKey});
            }
        }
    }
    if (ui::PropertyGroup group{"Focus"}) {
        fields.DrawEach<&C::FStop, &C::FocusDistance>();
        const auto targets = [&] {
            std::vector<state::Entity> v{state::Null};
            for (auto e : r.view<const ObjectKind>(state::Stored))
                if (e != entity && !r.any_of<SubElementOf>(e)) v.push_back(e);
            for (auto bone : r.view<const BoneIndex>(state::Stored)) v.push_back(bone);
            return v;
        };
        const auto label = [&](auto e) {
            if (e == state::Null) return std::string{"None"};
            return r.valid(e) ? GetName(r, e) : std::string{"Missing"};
        };
        if (ui::PropertyRow row{"Focus target"}) {
            ui::ChoiceCombo(row.Label, camera.FocusTarget, targets, label, [&](auto e) { fields.Set<&C::FocusTarget>(e); });
            ui::Describe("Focus target", "Track an object or bone, falling back to the focus distance. Shift + Option + click in camera view sets focus.");
        }
        auto target = camera;
        target.FocusDistance = 0;
        if (camera.FocusTarget != state::Null && FocusDepth(r, entity, target) <= 0 && ui::PropertyMatches("Focus target")) TextDisabled("Target missing or behind camera. Using focus distance.");
        if (camera.FStop > 0 && FocusDepth(r, entity, camera) <= 0 && ui::PropertyMatches("Focus distance")) TextDisabled("Set a positive focus distance to enable blur.");
    }
    if (ui::PropertyGroup group{"Exposure"}) {
        fields.DrawEach<&C::Exposure, &C::ISO, &C::ExposureTime, &C::ExposureFStop, &C::Responsivity>();
    }
    if (ui::PropertyGroup group{"Shutter"}) {
        fields.DrawEach<&C::Open, &C::Close>();
        if (camera.Close < camera.Open && ui::PropertyMatches("Shutter")) TextDisabled("Shutter closes before opening. The image is black.");
    }
}

std::string NamedOr(const std::string &name, std::string_view fallback, uint32_t i) {
    return name.empty() ? std::format("{}{}", fallback, i) : name;
}

std::string AttributeFlagsString(uint32_t flags) {
    std::string s;
    const auto add = [&](std::string_view tag) {
        if (!s.empty()) s += '|';
        s += tag;
    };
    add("POS");
    if (flags & MeshAttributeBit_Normal) add("NRM");
    if (flags & MeshAttributeBit_Tangent) add("TAN");
    if (flags & MeshAttributeBit_Color0) add("COL0");
    for (uint32_t set = 0; gltf::TexcoordBit(set); ++set) {
        if (flags & gltf::TexcoordBit(set)) add(std::format("UV{}", set));
    }
    return s;
}

void RenderJsonBlock(const char *label, std::string_view json) {
    SeparatorText(label);
    ui::ScopedID blockID{label};
    const float row_h = GetTextLineHeightWithSpacing();
    InputTextMultiline(
        "##json", const_cast<char *>(json.data()), json.size() + 1,
        ImVec2{-FLT_MIN, row_h * 6.f}, ImGuiInputTextFlags_ReadOnly
    );
    if (Button("Copy")) SetClipboardText(std::string{json}.c_str());
}

constexpr auto MetadataTableFlags = ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp;

void MetaTable(const char *id, std::initializer_list<const char *> cols, size_t rows, auto &&per_row) {
    if (!BeginTable(id, int(cols.size()), MetadataTableFlags)) return;
    for (const auto *col : cols) TableSetupColumn(col);
    TableHeadersRow();
    for (size_t i = 0; i < rows; ++i) {
        TableNextRow();
        per_row(i);
    }
    EndTable();
}
void RenderBindings(const state::Registry &r, state::Entity owner, const std::string &set, const MaterialBindings *bindings) {
    const auto *instance = r.try_get<const Instance>(owner);
    std::vector<state::Entity> targets = ObjectClosure(r, owner);
    if (instance) instance->ForEachPlacement([&](auto graph) { targets.append_range(SubgraphClosure(r, graph)); });
    SortUnique(targets);
    std::erase_if(targets, [&](state::Entity e) {
        const auto *geometry = r.try_get<const ObjectGeometry>(e);
        return !geometry || !HasMesh(r, geometry->Entity);
    });
    const auto &mesh_store = r.Resources.get<const MeshStore>();
    std::vector<std::optional<state::Entity>> choices{std::nullopt, state::Null};
    for (const auto material : MaterialsByIndex(r))
        if (material != state::Null) choices.emplace_back(material);
    const auto label = [&](std::optional<state::Entity> material) {
        if (!material) return std::string{"Inherit"};
        if (*material == state::Null) return std::string{"Unbound"};
        return r.valid(*material) ? r.get<const Material>(*material).Name : std::string{"Deleted"};
    };
    struct PurposeControl {
        BindingPurpose Purpose;
        const char *Name, *Help;
    };
    constexpr PurposeControl controls[]{
        {BindingPurpose::All, "All purposes", "Fallback binding for every purpose. Inherit removes this opinion. Unbound uses the default surface."},
        {BindingPurpose::Full, "Full", "Binding the viewport uses. Inherit removes this opinion. Unbound uses the all-purpose fallback."},
        {BindingPurpose::Preview, "Preview", "Binding exported for USD preview-purpose consumers. Inherit removes this opinion. Unbound uses the all-purpose fallback."},
    };
    for (const auto object : targets) {
        ui::ScopedID objectID{int(state::Index(object))};
        if (TreeNode(GetName(r, object).c_str())) {
            const auto mesh = GetMesh(r, r.get<const ObjectGeometry>(object).Entity).GetStoreId();
            const auto slots = mesh_store.Get(mesh).PrimitiveMaterials.Count;
            for (uint32_t slot = 0; slot < slots; ++slot) {
                ui::ScopedID slotID{int(slot)};
                Text("Slot %u", slot);
                for (const auto &[purpose, purpose_name, help] : controls) {
                    std::optional<state::Entity> current;
                    if (bindings) {
                        if (const auto found = bindings->find({object, slot, purpose}); found != bindings->end()) current = found->second;
                    }
                    ui::ChoiceCombo(purpose_name, current, choices, label, [&](std::optional<state::Entity> material) {
                        action::Emit(action::scene::BindVariantMaterial{owner, object, std::make_unique<std::string>(set), slot, purpose, material});
                    });
                    ui::Describe(purpose_name, help);
                }
            }
            TreePop();
        }
    }
}
void RenderObjectVariants(const state::Registry &r, state::Entity owner, bool edits_materials) {
    const auto *instance = r.try_get<const Instance>(owner);
    const auto *data = r.try_get<const ObjectMaterialVariants>(owner);
    auto sets = usd::ObjectVariantSets(r, owner);
    if ((!edits_materials && sets.empty()) || !ui::PropertySection("Variants", false)) return;
    ui::ScopedID ownerID{int(state::Index(owner))};
    const auto define = [&](const std::string &set, const std::string &choice, state::Entity source = state::Null) {
        action::scene::DefineVariant add{owner, std::make_unique<action::scene::NewVariant>(set, choice, source)};
        if (source != state::Null) action::Emit(std::move(add));
        else action::Emit(action::Phase::Record, std::move(add), action::scene::SelectVariant{owner, std::make_unique<action::scene::VariantName>("", set, choice)});
    };
    const auto subgraph = [&](const char *label) {
        auto selected = state::Null;
        if (!BeginMenu(label)) return selected;
        for (const auto source : graph::ReferenceCandidates(r, {owner, graph::ReferenceKind::InstanceSubgraph})) {
            ui::ScopedID sourceID{int(state::Index(source))};
            if (MenuItem(GetName(r, source).c_str())) selected = source;
        }
        EndMenu();
        return selected;
    };
    auto &drafts = ui::Context::Current();
    const auto add_set = [&](ui::Context::VariantSetDraft &draft, const char *title, const char *first_label, const char *terms, auto &&create) {
        ui::PropertyGroup group{title, terms};
        if (!group) return;
        auto &[set, first] = draft;
        if (ui::PropertyRow row{"Set name"}) InputText(row.Label, &set);
        if (ui::PropertyRow row{first_label}) InputText(row.Label, &first);
        const bool taken = std::ranges::contains(sets, set, &usd::ObjectVariantSet::Name);
        if (taken) TextDisabled("This set name is already in use.");
        BeginDisabled(set.empty() || first.empty() || taken);
        if (create(set, first)) {
            set.clear();
            first.clear();
        }
        EndDisabled();
    };
    // Keep the selector in the same place when a set becomes editable as material bindings.
    const auto owner_path = usd::PrimPathOf(r, owner);
    std::ranges::stable_sort(sets, {}, &usd::ObjectVariantSet::Name);
    for (auto &set : sets) {
        ui::ScopedID primID{set.PrimPath.c_str()};
        ui::ScopedID setID{set.Name.c_str()};
        const bool branch = set.Kind == usd::VariantKind::Subgraph;
        auto &choices = set.Variants;
        const bool material = edits_materials && set.Kind == usd::VariantKind::Material;
        if (!branch) choices.insert(choices.begin(), "");
        const auto label = set.PrimPath == owner_path ? set.Name : std::format("{} ({})", set.Name, set.PrimPath.substr(set.PrimPath.rfind('/') + 1u));
        if (ui::PropertyRow row{label.c_str(), ui::PropertyRow::WithButton, "Edit variants"}) {
            ui::ChoiceCombo(row.Label, set.Selection, choices, [](const std::string &v) { return v.empty() ? std::string{"None"} : v; }, [&](const std::string &v) { action::Emit(action::scene::SelectVariant{owner, std::make_unique<action::scene::VariantName>(set.Prim, set.Name, v)}); });
            SameLine(0, GetStyle().ItemInnerSpacing.x);
            if (ui::BeginEditPopup(r, "Edit variants", "Rename the current variant, add a choice, or remove a variant from this set.")) {
                const auto edit = [&](const std::string &variant, const std::string &rename = {}, const std::string &replacement = {}) {
                    action::Emit(action::scene::EditVariant{owner, std::make_unique<action::scene::VariantEdit>(set.Prim, set.Name, variant, rename, replacement)});
                };
                auto &[name, added] = drafts.Variant;
                if (IsWindowAppearing()) {
                    name = set.Selection;
                    added.clear();
                }
                const auto available = [&](const auto &v) { return !v.empty() && !std::ranges::contains(choices, v); };
                if (!set.Selection.empty()) {
                    const bool enter = InputText("Name", &name, ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
                    BeginDisabled(!available(name));
                    if (Button("Rename") || (enter && available(name))) {
                        edit(set.Selection, name);
                        CloseCurrentPopup();
                    }
                    EndDisabled();
                }
                if (branch || material) {
                    Separator();
                    InputText("New variant", &added);
                    BeginDisabled(!available(added));
                    if (branch) {
                        if (const auto source = subgraph("Add from subgraph"); source != state::Null) define(set.Name, added, source);
                    } else if (Button("Add material variant")) {
                        define(set.Name, added);
                        CloseCurrentPopup();
                    }
                    EndDisabled();
                }
                Separator();
                if (branch && choices.size() == 1) {
                    if (MenuItem("Remove branch set")) edit(set.Selection);
                } else if (BeginMenu("Remove variant")) {
                    for (const auto &v : choices) {
                        if (v.empty()) continue;
                        if (v != set.Selection) {
                            if (MenuItem(v.c_str())) edit(v);
                        } else if (BeginMenu(v.c_str())) {
                            TextDisabled("After removal");
                            for (const auto &next : choices) {
                                if (next == v) continue;
                                if (MenuItem(next.empty() ? "Clear selection" : std::format("Switch to {}", next).c_str())) edit(v, {}, next);
                            }
                            EndMenu();
                        }
                    }
                    EndMenu();
                }
                EndPopup();
            }
        }
        if (material && !set.Selection.empty()) {
            if (ui::PropertyGroup group{"Bindings", ""}) {
                const auto it = std::ranges::find(data->Sets, set.Name, &MaterialVariantSet::Name);
                if (const auto selected = it->Variants.find(set.Selection); selected != it->Variants.end()) RenderBindings(r, owner, set.Name, &selected->second);
            }
        }
    }
    if (instance) {
        const bool current = instance->Sets.empty();
        add_set(drafts.SceneSet, "Add scene set", current ? "Current branch" : "First branch", current ? "Set name name current branch" : "Set name first branch place from subgraph", [&](const auto &set, const auto &first) {
            if (current && !Button("Name current branch")) return false;
            const auto source = current ? instance->Base.Subgraph : subgraph("Place from subgraph");
            if (source != state::Null) define(set, first, source);
            return source != state::Null;
        });
    }
    if (!edits_materials) {
        return;
    }
    ui::ScopedID materialsID{"materials"};
    if (ui::PropertyGroup group{"Base bindings", ""}) {
        RenderBindings(r, owner, "", data ? &data->Base : nullptr);
    }
    add_set(drafts.MaterialSet, "Add material set", "First variant", "Set name first variant create material set", [&](const auto &set, const auto &first) {
        if (!Button("Create material set")) return false;
        define(set, first);
        return true;
    });
}
void DrawGrids(const VolumeStore &store, std::span<const VoxelGrid> grids) {
    for (const auto &grid : grids) {
        const auto *stored = FindGrid(store, grid.Content);
        if (!stored) continue;
        const auto transform = numeric::Multiply(grid.Transform, stored->Transform);
        const auto size = [&](int axis) { return std::hypot(transform[axis * 4], transform[axis * 4 + 1], transform[axis * 4 + 2]); };
        const bool uniform = std::abs(size(1) - size(0)) <= 1e-6 * size(0) && std::abs(size(2) - size(0)) <= 1e-6 * size(0);
        const auto voxel = uniform ? std::format("{:.4g}", size(0)) : std::format("{:.4g} × {:.4g} × {:.4g}", size(0), size(1), size(2));
        TextWrapped("%s   ·   %s   ·   %s%s", grid.Name.c_str(), field::EnumLabel(stored->Class), field::EnumLabel(stored->Type), stored->Half ? " (half)" : "");
        TextWrapped("%s", std::format("{:L} active voxels   ·   Voxel size {}", store.Lattices[stored->Lattice].ActiveVoxels, voxel).c_str());
    }
}
} // namespace

std::string SceneLabel(const state::Registry &r, state::Entity scene) {
    const auto *index = r.try_get<const SourceIndex>(scene);
    return NamedOr(r.get<const Name>(scene).Value, "Scene ", index ? index->Value : 0u);
}

void RenderTransformOptions(const state::Registry &r, state::Entity e) {
    using Edit = action::view::EditOp;
    static constexpr const char *Labels[]{
        "Translate", "Translate X", "Translate Y", "Translate Z",
        "Scale", "Scale X", "Scale Y", "Scale Z",
        "Rotate X", "Rotate Y", "Rotate Z",
        "Rotate XYZ", "Rotate XZY", "Rotate YXZ", "Rotate YZX", "Rotate ZXY", "Rotate ZYX",
        "Rotate (Quaternion)", "Matrix"
    };
    bool inherit = !r.all_of<ResetTransform>(e);
    if (ui::PropertyRow row{"Inherit parent transform"}) {
        if (Checkbox(row.Label, &inherit)) action::Emit(Edit{e, 0, Edit::Reset});
        ui::Describe("Inherit parent transform", "Move, rotate, and scale with the parent. Turn off to keep the object in the hierarchy while ignoring the parent's transform.");
    }

    auto *stack = r.try_get<const TransformStack>(e);
    ui::PropertyGroup operations{"Additional operations", stack ? "pivot translate scale rotate orientation matrix add operation inverse" : "add operation", stack != nullptr};
    if (!operations) return;
    if (auto *pose = r.try_get<const StackPose>(e); pose && pose->SingularInverse)
        TextWrapped("An inverse operation is undefined at this frame. Its source is singular, so the inverse is skipped.");
    if (stack) {
        const auto seconds = animation::CurrentSeconds(r);
        const auto layout = CommonLayout(*stack);
        for (uint32_t i = 0; i < stack->Order.size(); ++i) {
            const auto ref = stack->Order[i];
            const auto &op = stack->At(ref);
            const bool pivot = layout && layout->Pivot == &op;
            const bool paired = stack->Paired(ref);
            std::string label = pivot ? "Pivot" : Labels[int(op.Kind)];
            if (op.Kind == OpKind::Orient) label = "Quaternion";
            if (!op.Suffix.empty() && !(pivot && op.Suffix == "pivot")) label += " (" + op.Suffix + ")";
            if (ref.Inverse) label = "Inverse of " + label;
            ui::ScopedID opID{int(i)};
            const bool editable = !ref.Inverse || !paired;
            ui::ItemRow row{e, "TransformOp", i};
            const float value_width = row.Begin(label.c_str(), editable, true);
            if (editable) {
                const auto target = OpTarget(op);
                const auto key = animation::QueryChannel(r, {e, target}, seconds);
                auto value = OpValue(r, e, op, seconds);
                BeginGroup();
                if (value.empty()) {
                    TextDisabled("No value");
                    value = IdentityValue(op.Kind);
                }
                const bool matrix = op.Kind == OpKind::Matrix;
                const int n = matrix ? int(value.size() / 4) : int(value.size());
                bool changed = false;
                const ui::KeyTint tint{key};
                if (op.Kind == OpKind::Orient) {
                    auto angles = Degrees(EulerAngles(quat{float(value[3]), float(value[0]), float(value[1]), float(value[2])}));
                    if (DragFloat3("##rotation", &angles.x, .5f, 0, 0, value_width < 13 * GetFontSize() ? "%.3g°" : "%.3f°", ImGuiSliderFlags_NoRoundToFormat)) {
                        const auto q = FromEulerAngles(Radians(angles));
                        value = {q.x, q.y, q.z, q.w};
                        changed = true;
                    }
                } else
                    for (int j = 0; j < (matrix ? 4 : 1); ++j) {
                        ui::ScopedID axisID{j};
                        changed |= DragScalarN("##value", ImGuiDataType_Double, value.data() + j * n, n, IsAngle(op.Kind) ? 1.f : .01f, nullptr, nullptr, "%.9g", ImGuiSliderFlags_NoRoundToFormat);
                    }
                EndGroup();
                if (IsItemHovered()) ui::Hovered = {.Label = Labels[int(op.Kind)], .Key = key};
                ui::Gesture(changed, [&] { return Edit{e, op.Id, Edit::Value, {}, std::move(value)}; });
                ui::KeyDecorator(r, e, target, key);
            }
            row.Buttons();
            if (ui::BeginEditPopup(r, "Edit operation", "Edit the operation name, linked inverse, or Euler order.")) {
                auto name = op.Suffix;
                if (InputTextWithHint("Name", "Optional", &name, ImGuiInputTextFlags_EnterReturnsTrue)) {
                    action::Emit(action::view::RenameOp{e, i, name});
                    CloseCurrentPopup();
                }
                ui::Describe("Name", "Distinguish operations of the same type. This becomes the USD property suffix. Press Enter to apply.");
                if (!paired) {
                    const char *add = ref.Inverse ? "Add linked forward operation" : "Add linked inverse";
                    if (MenuItem(add)) action::Emit(Edit{e, i, Edit::Inverse});
                    ui::Describe(add, "Add the opposite operation using the same value and keyframes. Drag it to place other operations between the two.");
                }
                if (HasEulerOrder(op.Kind) && BeginMenu("Euler order")) {
                    TextDisabled("Keep the keyed angles");
                    for (int k = int(OpKind::RotateXYZ); k <= int(OpKind::RotateZYX); ++k) {
                        const bool taken = stack->Contains(OpKind(k), op.Suffix);
                        if (MenuItem(OpNames[k].data() + 6, nullptr, op.Kind == OpKind(k), !taken)) action::Emit(Edit{e, i, Edit::EulerOrder, OpKind(k)});
                    }
                    EndMenu();
                }
                if (pivot && MenuItem("Remove pivot pair")) action::Emit(Edit{e, i, Edit::RemovePair});
                EndPopup();
            }
            SameLine(0, GetStyle().ItemInnerSpacing.x);
            if (ui::RemoveButton("Remove operation", paired ? "Remove only this entry. The linked operation keeps its value and keyframes." : "Remove this operation and its keyframes.")) action::Emit(Edit{e, i, Edit::Remove});
            if (auto from = row.End(); from && *from < stack->Order.size()) action::Emit(action::view::MoveOp{e, *from, i});
        }
    }
    SetNextItemWidth(-FLT_MIN);
    if (BeginCombo("##operations", "Add operation")) {
        const auto add = [&](OpKind kind, const char *help) {
            const char *label = kind == OpKind::RotateXYZ ? "Rotate (Euler)" : Labels[int(kind)];
            if (Selectable(label)) action::Emit(Edit{e, 0, Edit::Add, kind});
            ui::Describe(label, help);
        };
        add(OpKind::Translate, "Move along X, Y, and Z. Leave an axis at zero to keep it fixed.");
        add(OpKind::RotateXYZ, "Rotate in degrees, including full turns. Change the XYZ order in the operation menu.");
        add(OpKind::Orient, "Interpolate between orientations along the shortest arc.");
        add(OpKind::Scale, "Scale along X, Y, and Z. Leave an axis at one to keep its size.");
        if (Selectable("Pivot")) action::Emit(Edit{e, 0, Edit::Pivot});
        ui::Describe("Pivot", "Set the center for rotations and scales between the pivot and its inverse.");
        add(OpKind::Matrix, "Edit an affine transform directly, including shear.");
        constexpr auto axis_help = "Give one axis its own keyframes and position in the operation order.";
        if (BeginMenu("Single axis")) {
            for (auto first : {OpKind::TranslateX, OpKind::RotateX, OpKind::ScaleX})
                for (int i = 0; i < 3; ++i) add(OpKind(int(first) + i), axis_help);
            EndMenu();
        }
        ui::Describe("Single axis", axis_help);
        EndCombo();
    } else ui::Describe("Add operation", "Add a transform to the list. The order of operations affects the result.");
}

void DrawLightMenu(std::unique_ptr<ObjectCreateInfo> info) {
    for (auto type : field::EnumValues<LightType>)
        if (type != LightType::Mesh && MenuItem(field::EnumLabel(type))) action::Emit(action::object::AddLight{std::move(info), type});
}

void DrawLightColorSpace(state::Entity owner, const std::string &current) {
    if (ui::PropertyRow row{"Source color space"}; row && BeginCombo(row.Label, current.empty() ? "Automatic" : current.c_str())) {
        for (const auto space : mx::LinearRec709Spaces())
            if (space != "none" && Selectable(space.empty() ? "Automatic" : space.data(), current == space))
                action::Emit(action::scene::SetEnvironmentColorSpace{owner, std::string{space}});
        EndCombo();
    }
    ui::Describe("Source color space", "Decode the image from its source color space before filtering its lighting.");
}

void RenderBlendShapes(const state::Registry &r, state::Entity object, state::Entity mesh) {
    using namespace action::animation;
    const auto *record = TryRecordOf(r, mesh);
    if (!record || !r.all_of<graph::GeometryGraph>(mesh) || !ui::PropertySection("Blend Shapes", false, "shape weight inbetween")) return;
    const auto *range = r.try_get<const MorphWeightRange>(object);
    const auto values = range ? r.Resources.get<const GpuBuffers>().MorphWeightBuffer.Get(range->Weights) : std::span<const float>{record->DefaultMorphWeights};
    const auto channels = ::animation::WeightChannels(r, object, values);
    const auto &current = r.get<const ShapeTarget>(state::Document);
    const auto edit = [&](uint32_t id, uint32_t parent, std::string name, float weight = 1) {
        action::Emit(EditShape{mesh, id, parent, std::make_unique<std::string>(std::move(name)), weight});
    };
    const auto next_name = [&](std::string_view base, const auto &layers) {
        for (auto i = record->NextShape;; ++i) {
            auto name = std::format("{}{}", base, i);
            if (!std::ranges::contains(layers, name, &ShapeLayer::Name)) return name;
        }
    };
    const auto buttons = [&](const ShapeLayer &l, uint32_t parent) {
        SameLine();
        if (ui::BeginEditPopup(r, "Edit shape", "Edit this shape on the shared control mesh, or change its name.")) {
            auto &[name, w] = ui::Context::Current().Shape;
            if (IsWindowAppearing()) {
                name = l.Name;
                w = l.Weight;
            }
            const bool enter = InputText("Name", &name, ImGuiInputTextFlags_EnterReturnsTrue);
            if (parent) DragFloat("Threshold", &w, .005f);
            BeginDisabled(name.empty());
            if (Button("Apply") || (enter && !name.empty())) {
                edit(l.Id, parent, name, w);
                CloseCurrentPopup();
            }
            EndDisabled();
            if (!parent && MenuItem("Reset weight")) {
                const auto i = std::ranges::find_if(record->Shapes, [&](const auto &s) { return s.Primary.Id == l.Id; }) - record->Shapes.begin();
                action::Emit(SetWeight{object, uint32_t(i), record->DefaultMorphWeights[i]});
            }
            if (MenuItem("Edit on cage")) action::Emit(SculptShape{mesh, l.Id});
            ui::Describe("Edit on cage", "Isolate this shape in Edit mode. Vertex transforms change its offsets on every object using this mesh.");
            EndPopup();
        }
        SameLine();
        if (ui::RemoveButton("Remove shape", "Remove this target from the shared mesh. Removing a primary also removes its inbetweens and keys.")) action::Emit(EditShape{mesh, l.Id, parent, std::make_unique<std::string>(), 1, true});
    };
    if (current.Mesh == mesh)
        if (const auto *l = FindLayer(record->Shapes, current.Id)) {
            AlignTextToFramePadding();
            Text("Editing %s", l->Name.c_str());
            SameLine();
            if (Button("Edit base")) action::Emit(SculptShape{mesh, 0});
        }
    for (uint32_t i = 0; i < record->Shapes.size() && i < values.size(); ++i) {
        const auto &shape = record->Shapes[i];
        const auto &main = shape.Primary;
        ui::ScopedID shapeID{int(main.Id)};
        const bool open = TreeNodeEx("##details", ImGuiTreeNodeFlags_SpanLabelWidth | ImGuiTreeNodeFlags_FramePadding, "%s", main.Name.c_str());
        SameLine();
        const auto target = WeightTarget(i);
        const auto key = channels[i];
        {
            ui::KeyTint tint{key};
            auto w = values[i];
            SetNextItemWidth(std::max(45.f, GetContentRegionAvail().x - 4 * GetFrameHeight()));
            const bool changed = DragFloat("##weight", &w, .005f, 0, 0, "%.4g", ImGuiSliderFlags_NoRoundToFormat);
            ui::Describe("Weight", "Set the object's blend shape weight. Zero is neutral. One applies the primary shape.");
            ui::Gesture(changed, [&] { return SetWeight{object, i, w}; });
        }
        ui::KeyDecorator(r, object, target, key);
        buttons(main, 0);
        if (open) {
            for (const auto &l : shape.Inbetweens) {
                ui::ScopedID targetID{int(l.Id)};
                AlignTextToFramePadding();
                Text("%s   %.6g", l.Name.c_str(), l.Weight);
                buttons(l, main.Id);
            }
            if (Button("Add inbetween")) {
                float w = values[i];
                if (!shape.CanInsert(w)) {
                    w = .5f;
                    while (!shape.CanInsert(w)) w += .125f;
                }
                edit(0, main.Id, next_name("Inbetween", shape.Inbetweens), w);
            }
            ui::Describe("Add inbetween", "Start from the interpolated shape at the current weight, or an unused threshold if that weight is taken.");
            TreePop();
        }
    }
    if (Button("Add shape")) edit(0, 0, next_name("Shape", record->Shapes | std::views::transform(&BlendShape::Primary)));
    ui::Describe("Add shape", "Add a neutral target to the shared mesh. Use its pencil to edit vertices on the cage.");
}

void RenderEntityControls(state::Registry &r, state::Entity active_entity) {
    // Edit the active object or the whole selection with Alt in the viewport scene.
    const bool explicit_target = r.get<const WorkspaceFocus>(state::Document).PinnedObject != state::Null || FindActiveEntity(r) != active_entity;
    const auto active_bone_entity = explicit_target ? state::Null : FindActiveBone(r);
    ui::Edit fields{r, explicit_target ? std::optional{active_entity} : std::nullopt};
    const auto &meshes = r.Resources.get<MeshStore>();

    ui::ScopedID panelID{"EntityControls"};
    const auto *active_geometry = r.try_get<ObjectGeometry>(active_entity);
    const bool is_mesh_object = active_geometry && HasMesh(r, active_geometry->Entity);
    const bool is_bone_edit = r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit && active_bone_entity != state::Null && r.all_of<BoneDisplayScale>(active_bone_entity);
    if ((is_bone_edit || r.all_of<Transform>(active_entity)) && ui::PropertySection("Transform", false)) {
        if (is_bone_edit) {
            const auto wt = ToTransform(*WorldTransformOf(r, active_bone_entity));
            const float bone_length = r.get<BoneDisplayScale>(active_bone_entity).Value;

            vec3 head = wt.P;
            vec3 tail = head + Rotate(wt.R, vec3{0, bone_length, 0});
            vec3 dir;
            float roll;
            BoneMat3ToVecRoll(ToMat3(wt.R), dir, roll);
            float roll_deg = Degrees(roll);
            float length = bone_length;

            bool changed = false;
            if (ui::PropertyRow row{"Head"}) changed |= ui::DrawField(row.Label, head, {.Speed = .01f});
            if (ui::PropertyRow row{"Tail"}) changed |= ui::DrawField(row.Label, tail, {.Speed = .01f});
            if (ui::PropertyRow row{"Roll"}; row && ui::DragFloat(row.Label, &roll_deg, 1.f)) {
                roll = Radians(roll_deg);
                changed = true;
            }
            if (ui::PropertyRow row{"Length"}; row && ui::DragFloat(row.Label, &length, 0.01f, 0.001f, 0.f)) {
                tail = head + Normalize(tail - head) * std::max(length, 1e-4f);
                changed = true;
            }

            if (changed) {
                const auto new_dir = tail - head;
                if (const auto new_length = Length(new_dir); new_length > 1e-6f) {
                    const auto new_rot = ToQuat(BoneVecRollToMat3(new_dir, roll));
                    const auto pd = ToTransform(ParentWorld(r, active_bone_entity));
                    action::Emit(action::bone::SetEditHeadTailRoll{
                        .LocalP = Conjugate(pd.R) * ((head - pd.P) / pd.S),
                        .LocalR = Conjugate(pd.R) * new_rot,
                        .DisplayScale = new_length,
                    });
                }
            }
        } else {
            const bool is_pose_bone = r.get<const Interaction>(state::Document).Mode == InteractionMode::Pose && active_bone_entity != state::Null;
            const auto transform_entity = is_pose_bone ? active_bone_entity : active_entity;
            const bool scale_locked = r.all_of<ScaleLocked>(transform_entity);
            const auto draw = [&](auto edit) {
                ui::DrawFields<Transform, &Transform::S>(edit);
                if (scale_locked) BeginDisabled();
                edit.template Draw<&Transform::S>(scale_locked ? "Scale (frozen)" : nullptr);
                if (scale_locked) EndDisabled();
            };
            if (r.all_of<BoneDelta>(transform_entity)) draw(fields.Sub<&BoneDelta::Value>());
            else if (r.all_of<PosedLocal>(transform_entity)) draw(fields.Sub<&PosedLocal::Value>());
            else draw(fields);
            if (!is_pose_bone) RenderTransformOptions(r, transform_entity);
        }
        if (ui::PropertyGroup group{"Gizmo"}) {
            ui::Edit gizmo_edit{r, state::Document};
            gizmo_edit.Draw<&TransformGizmoState::Mode>();
            ui::DrawFields<TransformGizmo::Config, &TransformGizmo::Config::Type>(gizmo_edit.Sub<&TransformGizmoState::Config>());
        }
        if (ui::PropertyGroup world{"World transform", "position rotation scale shear"}) {
            const auto &wt = *WorldTransformOf(r, active_entity);
            TextWrapped("Position: %.3f, %.3f, %.3f", wt.P.x, wt.P.y, wt.P.z);
            // Factor the world axes into rotation, upper triangular shear and signed scale.
            auto t = ToTransform(wt);
            vec3 shear{};
            if (Invertible(wt)) {
                const auto &m = wt.Linear;
                const vec3 x = m[0] / t.S.x, z = Normalize(Cross(x, m[1])), y = Cross(z, x);
                t.R = Normalize(ToQuat(mat3{x, y, z}));
                t.S.y = Dot(y, m[1]);
                t.S.z = Dot(z, m[2]);
                shear = {Dot(x, m[1]) / t.S.y, Dot(x, m[2]) / t.S.z, Dot(y, m[2]) / t.S.z};
            }
            TextWrapped("Rotation: %.3f, %.3f, %.3f, %.3f", t.R.x, t.R.y, t.R.z, t.R.w);
            TextWrapped("Scale: %.3f, %.3f, %.3f", t.S.x, t.S.y, t.S.z);
            if (Length2(shear) > 1.e-12f) TextWrapped("Shear (XY, XZ, YZ): %.6g, %.6g, %.6g", shear.x, shear.y, shear.z);
        }
    }
    const bool volume_object = is_mesh_object && !RecordOf(r, active_geometry->Entity).Grids.empty();
    if (is_mesh_object && ui::PropertySection(volume_object ? "Volume" : "Mesh", true)) {
        const auto active_mesh_entity = active_geometry->Entity;
        const auto drawers = graph::GeometryUsers(r, active_entity);
        const auto users = drawers.size();
        if (ui::PropertyMatches("Geometry name") || (users > 1 && ui::PropertyMatches("Users make unique"))) {
            const auto *data = r.try_get<const Name>(active_mesh_entity);
            const graph::SceneReference reference{active_entity, graph::ReferenceKind::Geometry, 0};
            const auto first = drawers.empty() ? active_entity : drawers.front().second;
            auto name = data && !data->Value.empty() ? data->Value : GetName(r, first) + (volume_object ? " volume" : " mesh");
            const auto count = std::to_string(users);
            const float width = std::max(GetFrameHeight(), CalcTextSize(count.c_str()).x + GetStyle().FramePadding.x * 2);
            SetNextItemWidth(users > 1 ? -width - GetStyle().ItemSpacing.x : -FLT_MIN);
            ui::ScopedID meshID{active_mesh_entity};
            ui::Gesture(InputText("##geometry", &name, ImGuiInputTextFlags_AutoSelectAll), [&] { return action::nodes::RenameItem{active_mesh_entity, name}; });
            ui::Describe("Geometry name", "Rename this geometry for every object that shares it.");
            if (users > 1) {
                SameLine();
                if (Button(count.c_str(), {width, 0})) action::Emit(action::nodes::AssignReference{reference, state::Null});
                ui::Describe("Make unique", "Number of objects sharing this geometry. Click to give this object a separate copy of the mesh and its node graph.");
            }
        }
        const auto active_mesh = GetMesh(r, active_mesh_entity);
        if (const auto &grids = RecordOf(r, active_mesh_entity).Grids; !grids.empty()) {
            if (ui::PropertyMatches("Voxel grids")) DrawGrids(r.Resources.get<const VolumeStore>(), grids);
        } else if (ui::PropertyMatches("Vertices edges faces")) TextWrapped("%s", std::format("{:L} vertices   ·   {:L} edges   ·   {:L} faces", active_mesh.VertexCount(), active_mesh.EdgeCount(), active_mesh.FaceCount()).c_str());
        if (const auto *volume = r.try_get<const MeshVolume>(active_mesh_entity); volume && volume->Inside) {
            const auto *voxels = r.try_get<const FogVoxels>(active_entity);
            const FogVoxels current = voxels ? *voxels : FogVoxels{};
            ui::PatchEdit<FogVoxels>{current, active_entity}.Draw<&FogVoxels::Size>();
        }
        if (r.BaseOf(active_entity) == state::Null && !r.all_of<SceneLight>(active_entity) && active_mesh.FaceCount() && ui::PropertyMatches("Add mesh light")) {
            if (Button("Add mesh light")) action::Emit(action::object::SetMeshLight{true, fields.Recorded()});
            ui::Describe("Add mesh light", "Use this object's evaluated surface to light the scene, keeping its geometry and material.");
        }
    }
    if (const auto *armature_object = r.try_get<ArmatureObject>(active_entity); armature_object && ui::PropertySection("Armature", true, "bones")) {
        const auto &armature = r.get<const Armature>(armature_object->Entity);
        Text("Bones: %zu", armature.Bones.size());
    }
    if (r.all_of<CameraOptics>(active_entity) && ui::PropertySection("Camera", true)) {
        RenderCameraLensFields(fields, active_entity);
        BeginDisabled(!InScene(r, active_entity, FrameScene(r)));
        const auto viewport = FindActiveViewport(r);
        if (ui::PropertyMatches("Look through exit camera view")) {
            if (LookThroughCamera(r, viewport) == active_entity) {
                if (Button("Exit camera view")) action::Emit(action::view::ExitLookThroughCamera{viewport});
            } else {
                if (Button("Look through")) action::Emit(action::view::EnterLookThroughCamera{viewport, active_entity});
            }
        }
        EndDisabled();
    }
    if (r.all_of<SceneLight>(active_entity) &&
        ui::PropertySection("Light", true)) {
        const auto &light = r.get<const SceneLight>(active_entity);
        using L = SceneLight;
        if (light.Type == LightType::Mesh) {
            if (ui::PropertyMatches("Remove mesh light")) {
                if (Button("Remove mesh light")) action::Emit(action::object::SetMeshLight{false, fields.Recorded()});
                ui::Describe("Remove mesh light", "Remove this object's light controls, links and light keys. Keep its material.");
            }
            fields.Draw<&L::Sync>();
        } else if (ui::PropertyRow row{"Type"}; row && BeginCombo(row.Label, field::EnumLabel(light.Type))) {
            for (auto type : field::EnumValues<LightType>)
                if (type != LightType::Mesh && Selectable(field::EnumLabel(type), type == light.Type))
                    action::Emit(action::object::SetLightType{type, fields.Recorded()});
            EndCombo();
        }
        fields.DrawEach<&L::Color, &L::UseTemperature>();
        if (light.UseTemperature) {
            fields.Draw<&L::Temperature>();
            const auto c = light.Tint();
            if (ui::PropertyMatches("temperature tint")) ColorButton("##tint", {c.x, c.y, c.z, 1}, ImGuiColorEditFlags_NoTooltip);
        }
        const auto type = light.Type;
        const bool dome = type == LightType::Dome, sun = type == LightType::Directional;
        const bool point = type == LightType::Point || type == LightType::Spot;
        const bool ideal = (point || type == LightType::Cylinder) && (light.Ideal || light.Radius == 0);
        if (light.Normalize && !sun && !ideal && !dome) fields.Draw<&L::Intensity>(ScaledFloat(std::numbers::pi_v<float>, "%.5g lm"), "Power");
        else fields.Draw<&L::Intensity>(dome ? "Intensity" : sun && (light.Normalize || light.AngularDiameter == 0) ? "Intensity (lux)" :
                                            ideal                                                                   ? "Intensity (cd)" :
                                                                                                                      "Luminance (cd/m²)");
        fields.Draw<&L::Exposure>();
        if (!dome) fields.Draw<&L::Normalize>();
        if (type == LightType::Ellipse) fields.Draw<&L::Circular>();
        if (light.UsesDimensions()) {
            fields.DrawEach<&L::Width, &L::Height>();
        } else if (sun) fields.Draw<&L::AngularDiameter>();
        else if (!dome && type != LightType::Mesh) {
            if (type == LightType::Cylinder) fields.Draw<&L::Length>();
            if (type != LightType::Ellipse) fields.Draw<&L::Ideal>(point ? "Treat as point" : "Treat as line");
            fields.Draw<&L::Radius>();
        }
        if (!dome && !sun) fields.Draw<&L::Range>();
        const auto *assets = r.try_get<const LightAssets>(active_entity);
        const auto file = [&]<auto M>(const char *label) {
            constexpr bool profile = M == &L::Profile;
            const uint32_t count = !assets ? 0u : uint32_t(profile ? assets->Profiles.size() : assets->Images.size());
            const auto name = [&](uint32_t i) -> std::string {
                if (i == count + 1) return "Open file…";
                if (!i || i > count) return "None";
                if constexpr (profile) return std::filesystem::path{assets->Profiles[i - 1]}.filename().string();
                const auto e = assets->Images[i - 1].ImageEntity;
                return e == state::Null ? "None" : graph::ItemName(r, e);
            };
            const auto choices = [&] {
                std::vector<uint32_t> options{0};
                for (uint32_t i = 1; i <= count; ++i)
                    if (profile || assets->Images[i - 1].ImageEntity != state::Null) options.push_back(i);
                options.push_back(count + 1);
                return options;
            };
            ui::Edit{r, active_entity}.Draw<M>([&](const char *field, uint32_t &v) {
                const auto before = v;
                ui::ChoiceCombo(field, v, choices, name, [&](uint32_t i) {
                    if (i <= count) v = i;
                    else FileDialog::ShowOpen(profile ? "ies" : ImageFileExtensions, [owner = active_entity](const auto &path) { action::Emit(action::scene::SetEnvironmentImage{owner, path, profile}); });
                });
                return v != before;
            },
                                               label);
        };
        if (light.UsesImage()) {
            file.operator()<&L::Map>("Image");
            if (light.Map && assets && light.Map <= assets->Images.size() && assets->Images[light.Map - 1].ImageEntity != state::Null) {
                DrawLightColorSpace(active_entity, assets->Images[light.Map - 1].ColorSpace);
                if (dome) fields.Draw<&L::Mapping>([](const char *label, uint32_t &v) {
                    static constexpr const char *names[]{"Automatic", "Latitude / longitude", "Mirrored ball", "Angular", "Vertical cross"};
                    return ui::DrawChoice(label, v, std::array{0u, 1u, 2u, 3u, 4u}, names);
                });
            }
            if (dome) fields.Draw<&L::Pole>();
        }
        if (ui::PropertyGroup group{"Shaping"}) {
            if (!point) fields.Draw<&L::Cone>();
            if (light.HasCone()) {
                fields.DrawEach<&L::OuterConeAngle, &L::SmoothCone>();
                if (light.SmoothCone) fields.Draw<&L::Softness>();
                else fields.Draw<&L::InnerConeAngle>();
            }
            fields.DrawEach<&L::Focus, &L::FocusTint>();
            file.operator()<&L::Profile>("IES profile");
            if (light.Profile) {
                fields.DrawEach<&L::AngleScale, &L::NormalizeProfile>();
            }
        }
        const auto *pending = PendingCollectionControl(r);
        const bool reveal = pending && pending->Owner == active_entity;
        if (reveal) SetNextItemOpen(true);
        if (ui::PropertyGroup group{"Influence"}) {
            fields.DrawEach<&L::Diffuse, &L::Specular>();
            for (bool casters : {false, true}) {
                const CollectionKey key{active_entity, casters ? CollectionRole::Casters : CollectionRole::Receivers};
                if (reveal && *pending == key) SetNextItemOpen(true);
                if (ui::PropertyGroup links{casters ? "Shadow casters" : "Receivers", ""}) {
                    CollectionEditor(r, key);
                }
            }
        }
        fields.Draw<&L::Shadows>();
        if (light.Shadows)
            if (ui::PropertyGroup shadow{"Shadow settings"}) {
                fields.DrawEach<&L::ShadowColor, &L::ShadowDistance, &L::Falloff, &L::FalloffGamma>();
            }
    }
    if (r.all_of<Instance>(active_entity) && ui::PropertySection("Instance", true)) graph::DrawInstance(r, active_entity);
    const auto *kind = r.try_get<const ObjectKind>(active_entity);
    const bool empty = !kind || kind->Value == ObjectType::Empty;
    const bool sound = empty && r.all_of<AudioEmitter>(active_entity);
    if (sound && ui::PropertySection("Sound", true)) DrawEmitterEditor(r, active_entity);
    if (is_mesh_object) {
        const auto active_mesh_entity = active_geometry->Entity;
        if (ui::PropertySection("Material", false, "slots assigned material new material")) {
            const auto target = explicit_target ? action::Target{active_mesh_entity} : ui::TargetFromAlt();
            const auto &active_mesh = GetMesh(r, active_mesh_entity);
            const std::span<const uint32_t> primitive_materials = meshes.Arenas().PrimitiveMaterials.Get(meshes.Get(active_mesh.GetStoreId()).PrimitiveMaterials);
            // Material slot zero uses the default record.
            auto materials = MaterialsByIndex(r);
            const auto at = [&](uint32_t index) { return index < materials.size() ? materials[index] : state::Null; };
            const auto name = [&](state::Entity e) -> std::string_view { return e == state::Null ? "None" : std::string_view{r.get<const Material>(e).Name}; };
            if (primitive_materials.empty()) {
                TextUnformatted("No material slots on this mesh.");
            } else {
                const auto *existing_slot = r.try_get<const MeshMaterialSlotSelection>(active_mesh_entity);
                uint32_t slot_primitive = std::min(existing_slot ? existing_slot->PrimitiveIndex : 0u, uint32_t(primitive_materials.size() - 1));

                BeginChild("MaterialSlots", ImVec2(0, 110), true);
                ui::ClippedRows(primitive_materials, [&](uint32_t index, uint32_t row) {
                    const auto label = std::format("Slot {:L}: {}", row, name(at(index)));
                    if (Selectable(label.c_str(), slot_primitive == row) && slot_primitive != row) {
                        slot_primitive = row;
                        action::Emit(action::object::SetMaterialSlotSelection{slot_primitive, target});
                    }
                });
                EndChild();

                if (ui::PropertyRow row{"Assigned material", ui::PropertyRow::WithButton}) {
                    const auto *pending = r.try_get<const MeshMaterialAssignment>(active_mesh_entity);
                    const auto material = pending && pending->PrimitiveIndex == slot_primitive ? pending->Material : at(primitive_materials[slot_primitive]);
                    const auto choices = [&] {
                        auto gaps = std::ranges::remove(materials | std::views::drop(1), state::Null);
                        materials.erase(gaps.begin(), gaps.end());
                        return std::move(materials);
                    };
                    ui::ChoiceCombo(row.Label, material, choices, name, [&](state::Entity e) { action::Emit(action::object::SetMaterialAssignment{slot_primitive, e, target}); });
                    const auto *icons = r.Resources.find<ViewportIcons>();
                    ui::GoToButton(icons ? &icons->GoTo : nullptr, "Material", material);
                }
                if (Button("New material")) action::Emit(action::object::AddMaterial{slot_primitive, target});
                ui::Describe("New material", "Add a material and assign it to this slot.");
            }
        }
    }
    if (is_mesh_object && !volume_object) RenderBlendShapes(r, active_entity, active_geometry->Entity);
    if (active_bone_entity != state::Null && ui::PropertySection("Bone Constraints", false, "add copy transforms add child of target set inverse clear inverse influence")) {
        ui::ScopedID constraintsID{"BoneConstraints"};
        const auto *constraints = r.try_get<const BoneConstraints>(active_bone_entity);
        const auto deleted = ui::ItemList(
            constraints ? constraints->Stack.size() : 0,
            [&](uint32_t i) {
                return std::visit([]<typename T>(const T &) {
                    if constexpr (std::same_as<T, CopyTransformsData>) return "Copy Transforms";
                    else if constexpr (std::same_as<T, ChildOfData>) return "Child Of";
                    else return "?";
                },
                                  constraints->Stack[i].Data);
            },
            [&](uint32_t i) {
                const auto &c = constraints->Stack[i];
                const auto targets = [&] {
                    std::vector<state::Entity> objects{state::Null};
                    for (const auto te : r.view<const ObjectKind, const Name>(state::Documents)) {
                        if (!r.any_of<BoneIndex, BoneSubPartOf, BoneJoint, SubElementOf>(te)) objects.push_back(te);
                    }
                    return objects;
                };
                const auto target_name = [&](state::Entity e) {
                    const auto *name = e != state::Null && r.valid(e) ? r.try_get<const Name>(e) : nullptr;
                    return e == state::Null ? std::string{"None"} : name && !name->Value.empty() ? name->Value :
                                                                                                   IdString(e);
                };
                if (ui::PropertyRow row{"Target"}) ui::ChoiceCombo(row.Label, c.TargetEntity, targets, target_name, [&](state::Entity te) { action::Emit(action::bone::SetConstraintTarget{i, te}); });
                if (std::holds_alternative<ChildOfData>(c.Data)) {
                    if (Button("Set Inverse") && c.TargetEntity != state::Null && r.valid(c.TargetEntity)) {
                        action::Emit(action::bone::BakeConstraintChildOfInverse{i});
                    }
                    SameLine();
                    if (Button("Clear Inverse")) {
                        action::Emit(action::bone::ClearConstraintChildOfInverse{i});
                    }
                }
                float influence = c.Influence;
                if (ui::PropertyRow row{"Influence"}; row && SliderFloat(row.Label, &influence, 0.f, 1.f)) {
                    action::Emit(action::bone::SetConstraintInfluence{i, influence});
                }
            }
        );
        if (deleted) action::Emit(action::bone::DeleteConstraint{*deleted});
        if (Button("Add Copy Transforms")) action::Emit(action::bone::AddConstraint{action::bone::BoneConstraintKind::CopyTransforms});
        SameLine();
        if (Button("Add Child Of")) action::Emit(action::bone::AddConstraint{action::bone::BoneConstraintKind::ChildOf});
    }
    if (r.all_of<ObjectKind>(active_entity) && !r.any_of<SubElementOf, BoneIndex>(active_entity)) {
        if (ui::PropertySection("Relations")) {
            if (ui::PropertyRow row{"Parent"}) graph::DrawReferenceCombo(r, {active_entity, graph::ReferenceKind::Parent}, row.Label, ParentOrNull(r, active_entity));
            if (const auto *membership = RootMembership(r, active_entity); membership && r.view<const Scene>().size() > 1)
                if (ui::PropertyGroup scenes{"Scenes", ""}) {
                    const auto root = MembershipRoot(r, active_entity);
                    if (root != active_entity) Text("Membership of %s", GetName(r, root).c_str());
                    for (const auto scene : SortedEntities(r.view<const Scene>())) {
                        bool included = std::ranges::contains(membership->Scenes, scene);
                        BeginDisabled(included && membership->Scenes.size() == 1);
                        ui::ScopedID sceneID{scene};
                        if (Checkbox(SceneLabel(r, scene).c_str(), &included)) {
                            if (included) action::Emit(action::scene::LinkSelected{scene, active_entity});
                            else action::Emit(action::scene::UnlinkSelected{scene, active_entity});
                        }
                        EndDisabled();
                    }
                }
            if (const auto *armature_modifier = r.try_get<ArmatureModifier>(active_entity)) {
                int method = armature_modifier->DualQuaternion;
                if (ui::PropertyRow row{"Skinning"}) {
                    if (Combo(row.Label, &method, "Linear\0Dual Quaternion\0")) action::Emit(action::UpdateOf<&ArmatureModifier::DualQuaternion>(active_entity, bool(method)));
                    if (IsItemHovered()) ui::Hovered = {.Label = "Skinning", .Help = "Dual Quaternion reduces volume loss when bones twist. Linear blends joint matrices."};
                }
                if (armature_modifier->ArmatureObjectEntity != state::Null && ui::PropertyMatches("Armature object")) {
                    Text("Armature object: %s", GetName(r, armature_modifier->ArmatureObjectEntity).c_str());
                }
            }
        }
        if (ui::PropertySection("Collections", false, "membership add to collection remove from collection")) {
            if (InScene(r, active_entity, FrameScene(r))) CollectionSummary(r, active_entity, explicit_target);
            else TextDisabled("Outside the current scene");
        }
        if (ui::PropertySection("Visibility", false, "inherited invisible")) {
            ui::KeyedRow(r, active_entity, animation::Target<&Visibility::Visible>(), "Visibility", [&](const char *label) {
                int local = !LocallyVisible(r, active_entity);
                if (Combo(label, &local, "Inherited\0Invisible\0")) action::Emit(action::object::SetVisible{!local, fields.Recorded()});
                ui::Describe("Visibility", "Inherited follows the parent. Invisible hides the object and its children in the scene, animation and exports. The viewport eye is independent.");
            });
        }
    }
    physics_ui::RenderEntityProperties(fields, active_entity);
    if (!sound && ui::PropertySection("Audio", r.any_of<VertexSamples, ModalModes, RealImpactMicrophone, AudioEmitter>(active_entity))) {
        DrawEmitterEditor(r, active_entity);
        if (const auto *geometry = r.try_get<ObjectGeometry>(active_entity); geometry && HasMesh(r, geometry->Entity)) {
            DrawObjectAudioControls(r, active_entity, geometry->Entity);
            if (const auto *active_mic = r.try_get<RealImpactActiveMicrophone>(active_entity); active_mic && ui::PropertyMatches("Select microphone entity")) {
                SeparatorText("Microphone");
                Text("Active: %s", GetName(r, active_mic->Entity).c_str());
                if (Button("Select microphone entity")) action::Emit(action::selection::Select{active_mic->Entity});
            }
        } else if (const auto *mic = r.try_get<const RealImpactMicrophone>(active_entity); mic && ui::PropertyMatches("Microphone index set as active select mesh")) {
            Text("Microphone index: %u", mic->Index);
            auto target = state::Entity{state::Null};
            for (const auto &[e, active] : r.view<const RealImpactActiveMicrophone>().each()) {
                if (active.Entity == active_entity) {
                    target = e;
                    break;
                }
            }
            if (target == state::Null) {
                for (const auto [e, _, inst] : r.view<const RealImpactVertices, const ObjectGeometry>(state::Documents).each()) {
                    if (r.all_of<Path>(inst.Entity)) {
                        target = e;
                        break;
                    }
                }
            }
            if (target == state::Null) {
                TextUnformatted("No matching RealImpact mesh found.");
            } else {
                const auto target_name = GetName(r, target);
                const auto *active = r.try_get<const RealImpactActiveMicrophone>(target);
                const bool is_active = active && active->Entity == active_entity;
                if (is_active) {
                    Text("Active for: %s", target_name.c_str());
                } else if (Button(std::format("Set as active for {}", target_name).c_str())) {
                    action::Emit(action::audio::ActivateRealImpactMicrophone{target, active_entity});
                }
                if (Button("Select mesh")) action::Emit(action::selection::Select{target});
            }
        }
    }
    RenderObjectVariants(r, active_entity, is_mesh_object || empty);
    ui::ValueClipProperties(r, active_entity);
    if (const auto *sa = r.try_get<const gltf::SourceAssets>(state::Document)) {
        const auto mesh_entity = active_geometry ? active_geometry->Entity : state::Null;
        const auto *mesh_layout = mesh_entity != state::Null ? r.try_get<const MeshSourceLayout>(mesh_entity) : nullptr;
        const auto *node = r.try_get<const GltfNode>(active_entity);
        const auto extras = [&](std::optional<uint32_t> index, uint32_t category) -> std::optional<std::string_view> {
            return index ? gltf::GetExtras(*sa, category, *index) : std::nullopt;
        };
        const std::pair<const char *, std::optional<std::string_view>> sections[]{
            {"Extras (Node)", extras(node ? node->Index : std::nullopt, gltf::ExtrasNodes)},
            {"Extras (Mesh)", extras(mesh_layout ? std::optional{mesh_layout->Index} : std::nullopt, gltf::ExtrasMeshes)},
            {"Extras (Camera)", extras(node ? node->Camera : std::nullopt, gltf::ExtrasCameras)},
            {"Extras (Light)", extras(node ? node->Light : std::nullopt, gltf::ExtrasLights)},
        };
        const bool any_extras = std::ranges::any_of(sections, [](const auto &s) { return s.second.has_value(); });
        if ((any_extras || mesh_layout) && ui::PropertySection("glTF Metadata", false, "extras mesh source layout primitives")) {
            for (const auto &[label, json] : sections) {
                if (json) RenderJsonBlock(label, *json);
            }
            if (mesh_layout && !mesh_layout->AttributeFlags.empty()) {
                SeparatorText("Mesh source layout");
                Text("Primitives: %zu", mesh_layout->AttributeFlags.size());
                for (size_t i = 0; i < mesh_layout->AttributeFlags.size(); ++i) {
                    const bool indexed = i < mesh_layout->HasSourceIndices.size() && mesh_layout->HasSourceIndices[i];
                    Text("[%zu]%s attrs:%s", i, indexed ? "" : " (non-indexed)", AttributeFlagsString(mesh_layout->AttributeFlags[i]).c_str());
                }
                if (!mesh_layout->MorphTangentDeltas.empty()) {
                    Text("Morph tangent deltas: %zu", mesh_layout->MorphTangentDeltas.size());
                }
            }
        }
    }
}

void DrawObjectMenu(state::Registry &r) {
    const auto item = [](const char *label, bool enabled) { return MenuItem(label, nullptr, false, enabled); };
    const bool selected = HasSelectedIn(r), meshes = !r.get<const SelectionFlags>(state::Document).Meshes.empty();
    const bool hasObjects = selected || HasSelectedPlacements(r);
    if (MenuItem("Collections...", "M", false, hasObjects)) RequestCollectionPicker(r);
    if (item("Duplicate Objects", CanDuplicate(r))) Duplicate(r);
    if (item("Duplicate Linked", CanDuplicateLinked(r))) action::Emit(action::object::DuplicateLinked{.VisibleOnly = true}, action::Phase::Stage);
    Separator();
    if (BeginMenu("Link to Scene", selected && r.view<const Scene>().size() > 1)) {
        for (const auto e : gltf::OrderedScenes(r)) {
            if (e != FrameScene(r) && MenuItem(SceneLabel(r, e).c_str())) action::Emit(action::scene::LinkSelected{e});
        }
        EndMenu();
    }
    if (BeginMenu("Unlink from Scene", selected)) {
        std::vector<state::Entity> unlinkable;
        for (const auto e : SelectedIn(r)) {
            if (const auto &scenes = RootMembership(r, e)->Scenes; scenes.size() > 1) unlinkable.append_range(scenes);
        }
        SortUnique(unlinkable);
        if (unlinkable.empty()) TextDisabled("Every selected object is in one scene");
        for (const auto e : gltf::OrderedScenes(r)) {
            if (std::ranges::binary_search(unlinkable, e) && MenuItem(SceneLabel(r, e).c_str())) action::Emit(action::scene::UnlinkSelected{e});
        }
        EndMenu();
    }
    Separator();
    if (item("Shade Smooth", meshes)) action::Emit(action::object::ShadeSelected{graph::ShadeMode::Smooth});
    if (item("Shade Auto Smooth", meshes)) action::Emit(action::object::ShadeSelected{graph::ShadeMode::ByAngle, graph::Shade{}.Angle});
    if (item("Shade Flat", meshes)) action::Emit(action::object::ShadeSelected{graph::ShadeMode::Flat});
    if (ml::ModelNodesBuilt) {
        Separator();
        const auto active = FindActiveEntity(r);
        if (item("Rig", graph::CanRig(r, active))) action::Post(action::object::RequestRig{});
        ui::Describe("Rig", "Add an armature that a model makes for the active mesh's shape, in about half a minute, and bind the mesh to it. The armature is added as its own history step.");
        const auto selectedObjects = SelectedIn(r);
        if (item("Skin to Armature", std::ranges::any_of(selectedObjects, [&](state::Entity e) { return graph::CanSkin(r, e, active); }))) action::Post(action::object::RequestSkin{});
        ui::Describe("Skin to Armature", "Bind each selected mesh to the active armature with vertex weights from a model. The bones stay in place, the mesh becomes the armature's child, and its graph gains a Skin node, as its own history step once the model ends.");
        if (item("Texture from Image...", graph::CanPaint(r, active))) {
            FileDialog::ShowOpen(ImageFileExtensions, [active](const std::filesystem::path &path) { action::Emit(action::object::PaintFromImage{active, path}); });
        }
        ui::Describe("Texture from Image...", "Add a Mesh to Texture node to the active mesh's graph, which gives the mesh a material with base color, metallic and roughness textures painted from an image of the object. A mesh without texture coordinates gets an Unwrap node first. A model computes the textures in a few seconds, and the material is added as its own history step once it ends.");
        if (BeginMenu("Animate", graph::CanAnimate(r, active, "text2motion"))) {
            auto &[prompt, seconds, seed] = ui::Context::Current().Motion;
            SetNextItemWidth(GetFontSize() * 20.f);
            InputTextWithHint("##MotionPrompt", "A person walks forward and waves", &prompt);
            SetNextItemWidth(GetFontSize() * 8.f);
            SliderFloat("Seconds", &seconds, ml::MinTextMotionSeconds, ml::MaxTextMotionSeconds, "%.1f");
            SetNextItemWidth(GetFontSize() * 8.f);
            InputInt("Seed", &seed);
            BeginDisabled(prompt.empty());
            if (Button("Generate")) {
                action::Post(action::animation::RequestMotion{prompt, seconds, uint32_t(std::max(seed, 0))});
                CloseCurrentPopup();
            }
            EndDisabled();
            EndMenu();
        }
        ui::Describe("Animate", "Animate the active object's armature from a description of a human motion, with a model. The animation is added as its own history step once the model ends. The armature's bones need a human's layout: a trunk, two arms and two legs.");
        if (BeginMenu("Animate from Video...", graph::CanAnimate(r, active, "video2motion"))) {
            auto &motion = ui::Context::Current().VideoMotion;
            bool changed = false;
            PushItemWidth(GetFontSize() * 12.f);
            ui::DrawFields<ml::VideoMotion>(ui::ValueEdit{motion, changed});
            PopItemWidth();
            if (Button("Generate from File...")) {
                FileDialog::ShowOpen(VideoFileExtensions, [&r, epoch = r.Epoch, motion = motion](const std::filesystem::path &path) {
                    if (epoch == r.Epoch) action::Post(action::animation::RequestVideoMotion{motion, path});
                });
                CloseCurrentPopup();
            }
            EndMenu();
        }
        ui::Describe("Animate from Video...", "Animate the active object's armature with the motion of a person in a video, with a model. It follows the person who takes up the most of the picture, and the camera may move. The animation is added as its own history step once the model ends, usually in less time than the video plays. The armature's bones need a human's layout: a trunk, two arms and two legs.");
        if (BeginMenu("Animate Face", ml::Installed("speech2face") && !graph::FacesIn(r, selectedObjects).empty())) {
            auto &[style, clip] = ui::Context::Current().Face;
            bool changed = false;
            PushItemWidth(GetFontSize() * 12.f);
            ui::DrawFields<ml::FaceStyle>(ui::ValueEdit{style, changed});
            if (ChooseClip(r, clip, true)) {
                ui::Describe("Clip", "A clip of the audio graph, such as the output of a Text to Speech node.");
                const bool missing = r.Resources.get<const AudioSamples>().Output(clip.Node, clip.Socket).File.empty();
                BeginDisabled(missing);
                if (Button("Generate from Clip")) {
                    action::Post(action::animation::RequestFace{style, {clip.Node, clip.Socket}});
                    CloseCurrentPopup();
                }
                EndDisabled();
                if (missing) TextDisabled("The clip is empty, or its model has not ended.");
            }
            if (Button("Generate from File...")) {
                FileDialog::ShowOpen(AudioFileExtensions, [&r, epoch = r.Epoch, style = style](const std::filesystem::path &path) {
                    if (epoch == r.Epoch) action::Post(action::animation::RequestFaceFile{style, path});
                });
                CloseCurrentPopup();
            }
            PopItemWidth();
            EndMenu();
        }
        ui::Describe("Animate Face", "Animate the selected objects' faces from a recording of speech, with a model. It keys the morph targets that have the names of ARKit's blend shapes, such as jawOpen, and leaves the others. The animation is added as its own history step once the model ends.");
    }
    Separator();
    if (BeginMenu("Show/Hide")) {
        if (MenuItem("Hide Selected", "H", false, hasObjects)) action::Emit(EyeAction{EyeAction::HideSelected});
        if (MenuItem("Hide Unselected", "Shift H", false, hasObjects)) action::Emit(EyeAction{EyeAction::HideUnselected});
        if (MenuItem("Reveal Hidden Objects", "Alt H")) action::Emit(EyeAction{EyeAction::RevealObjects});
        EndMenu();
    }
    Separator();
    if (item("Delete", CanDelete(r))) Delete(r);
}

namespace {
void RenderOutputControls(state::Registry &r, state::Entity viewport) {
    if (!CollapsingHeader("Camera outputs")) return;
    if (Button("Add settings")) action::Emit(action::object::AddOutput{});
    const auto *outputs = r.try_get<const RenderOutputs>(state::Document);
    if (!outputs) return;
    const auto inputPair = [](const char *label, int a, int b) {
        auto &storage = *GetStateStorage();
        const auto id = GetID(label);
        std::array pair{storage.GetInt(id, a), storage.GetInt(id + 1, b)};
        if (InputInt2(label, pair.data())) {
            storage.SetInt(id, pair[0]);
            storage.SetInt(id + 1, pair[1]);
        }
        return pair;
    };
    const auto &shown = r.get<const ViewCameraState>(viewport).Output;
    if (shown.Settings != state::Null) {
        SameLine();
        if (Button("Exit output")) action::Emit(action::view::ExitLookThroughCamera{viewport});
    }
    if (const auto field = PreviewField(r, viewport)) {
        const auto &live = r.get<const Viewport>(viewport);
        const auto c = field.Source;
        TextUnformatted(r.get<const OutputDefinition>(shown.Variable).Path.c_str());
        if (c == OutputChannel::Depth) {
            float range[]{shown.Near, shown.Far};
            if (DragFloat2("Display range (m)", range, .1f, 0.f, 1.e8f) && range[1] > range[0]) {
                auto next = shown;
                next.Near = range[0];
                next.Far = range[1];
                action::Emit(action::view::SetLookThroughCamera{viewport, LookThroughCamera(r, viewport), next});
            }
        }
        const auto &frame = live.FrameView.Output;
        const auto [w, h] = frame.Extent;
        if (c >= OutputChannel::Depth)
            TextDisabled("Pixel center at %s, opacity >= 0.5", frame.Fields.Shutter == ShutterMode::Open ? "shutter open" : "current frame");
        if (live.OutputPixels && !live.Writing && w && h && frame.Valid && !live.RenderRequested && !r.Resources.get<const ViewportRenderResources>().RenderPending) {
            const auto xy = inputPair("Pixel (top left)", w / 2, h / 2);
            if (unsigned(xy[0]) < w && unsigned(xy[1]) < h) {
                const size_t i = size_t(xy[1]) * w + xy[0];
                const auto &buffer = *live.OutputPixels;
                const auto words = buffer.GetSpan<uint32_t>();
                if (c <= OutputChannel::Alpha && buffer.UsedSize == uint64_t(w) * h * 8) {
                    auto v = buffer.GetSpan<_Float16>().subspan(i * 4, 4);
                    if (c == OutputChannel::Color) Text("Linear RGB   %.6g  %.6g  %.6g", float(v[0]), float(v[1]), float(v[2]));
                    else Text("Alpha   %.6g", float(v[3]));
                } else if (c == OutputChannel::Depth && words.size() == w * h) Text("Depth   %.6g m", std::bit_cast<float>(words[i]));
                else if (c == OutputChannel::Id && words.size() == w * h) {
                    auto id = words[i];
                    const auto entity = id && id <= r.EntityCapacity() ? r.EntityAt(id - 1) : state::Null;
                    Text("ID   %u   %s", id, r.valid(entity) ? GetName(r, entity).c_str() : "Background");
                } else if (const auto count = AttributeComponents(field.Type); c >= OutputChannel::Depth && words.size() == size_t(w) * h * count) {
                    TextUnformatted(c == OutputChannel::Normal ? "World XYZ" : RenderVarPresets[size_t(c)].Label);
                    for (const auto word : words.subspan(i * count, count)) {
                        SameLine();
                        if (field.Type == AttributeType::Int || field.Type == AttributeType::Bool) Text("%d", int32_t(word));
                        else Text("%.6g", std::bit_cast<float>(word));
                    }
                }
            }
        }
    }
    const auto edit = [](const OutputDefinition &def, auto change, action::Phase phase = action::Phase::Record) {
        auto next = std::make_unique<OutputDefinition>(def);
        change(*next);
        action::Emit(action::object::EditOutput{def.Path, std::move(next)}, phase);
    };
    const auto clearOpinion = [](bool authored) {
        if (!authored) return false;
        SameLine();
        return ui::RemoveButton("Clear override", "Resume the inherited setting or schema default.");
    };
    const auto editor = [&](OutputChoice choice, const OutputDefinition &def) {
        const bool product = choice.Product != state::Null;
        const auto resolved = ResolveOutput(r, choice);
        const auto &f = def.Fields;
        const auto camera = resolved.Fields.Camera;
        const bool valid = resolved.Valid && camera != state::Null && r.all_of<CameraOptics>(camera);
        BeginDisabled(!valid);
        const bool preview = Button("Preview");
        SameLine();
        choice.Exact = Button("Output size");
        if (preview || choice.Exact) action::Emit(action::view::SetLookThroughCamera{viewport, camera, choice});
        ui::Describe("Output size", "Use this output's pixel dimensions for stills and recording. Exit output to resume viewport framing.");
        EndDisabled();
        if (!valid) TextDisabled("Choose a valid camera, resolution and window.");
        else TextDisabled("%u × %u px", resolved.Extent.x, resolved.Extent.y);
        const auto cameras = [&] {
            std::vector<state::Entity> values{state::Null};
            values.append_range(r.view<const CameraOptics>(state::Stored));
            return values;
        };
        const auto label = [&](auto e) {
            if (e == state::Null) return std::string{product ? "Inherit" : "None"};
            return r.valid(e) ? GetName(r, e) : std::string{"Missing"};
        };
        const bool inherit = product && f.Camera == state::Null && (!def.Camera || def.Camera->empty());
        ui::ChoiceCombo("Camera", inherit ? state::Null : camera, cameras, label, [&](auto e) {
            edit(def, [&](auto &entry) {
                entry.Fields.Camera = e;
                entry.Camera.reset();
            });
        });
        ui::Describe("Camera", "Products inherit the settings camera unless they select their own.");
        const auto field = [&](auto member, const char *key, auto fallback, const char *help, auto draw) {
            ui::ScopedID optionID{key};
            auto value = (resolved.Fields.*member).value_or(fallback);
            constexpr bool shutter = std::same_as<decltype(value), ShutterMode>;
            const bool changed = draw(value);
            const auto phase = IsItemActive() ? action::Phase::Stage : action::Phase::Record;
            ui::Describe(key, help);
            const bool commit = IsItemDeactivatedAfterEdit();
            const bool clear = clearOpinion(f.*member || (shutter && def.Instantaneous));
            if (changed || clear) edit(def, [&](auto &entry) {
                entry.Fields.*member = clear ? std::nullopt : std::optional{value};
                if constexpr (shutter) entry.Instantaneous.reset();
                if (!clear) std::erase_if(entry.Blocks, [&](const auto &b) { return b.Name == key || (shutter && b.Name == "instantaneousShutter"); });
            }, phase);
            if (commit) action::Commit();
        };
        const auto options = [](const char *label, const char *items) {
            return [=]<typename T>(T &v) {
                int index = int(v);
                if (!Combo(label, &index, items)) return false;
                v = T(index);
                return true;
            };
        };
        field(&OutputFields::Resolution, "resolution", std::array{2048, 1080}, "Full frame in pixels before cropping or overscan.", [](auto &s) { return InputInt2("Resolution", s.data()); });
        field(&OutputFields::PixelAspect, "pixelAspectRatio", 1.f, "Width of each pixel divided by its height.", [](float &v) { return DragFloat("Pixel aspect", &v, .01f, .001f, 100.f); });
        field(&OutputFields::Policy, "aspectRatioConformPolicy", Conform::Expand, "Fit the camera gate to the output by adjusting its width, height or pixel aspect.", options("Conform", "Expand\0Crop\0Adjust width\0Adjust height\0Adjust pixel aspect\0"));
        field(&OutputFields::Window, "dataWindowNDC", vec4{0, 0, 1, 1}, "Left, bottom, right and top in full-frame coordinates. Values outside zero to one include overscan.", [](vec4 &w) { return DragFloat4("Data window", &w.x, .005f); });
        field(&OutputFields::Shutter, "disableMotionBlur", ShutterMode::Camera, "Integrate the camera interval or capture one instant at the current frame or shutter opening.", options("Shutter", "Camera\0Current frame\0At open\0"));
        field(&OutputFields::DisableDof, "disableDepthOfField", false, "Keep the entire shot sharp without changing the camera aperture.", [](bool &v) { return Checkbox("Disable depth of field", &v); });
    };
    std::map<std::string, const OutputDefinition *> definitions;
    for (const auto [_, out] : r.view<const OutputDefinition>().each()) definitions.emplace(out.Path, &out);
    const auto lookup = [&](const std::string &path) {
        auto it = definitions.find(path);
        return it == definitions.end() ? nullptr : it->second;
    };
    const auto seconds = (r.get<const TimelinePlayback>(state::Document).CurrentFrame - 1) / r.get<const TimelineRange>(state::Document).Fps;
    const auto editText = [&](const OutputDefinition &def, const char *label, auto field, const char *key, const char *fallback = "") {
        ui::ScopedID optionID{key};
        auto value = (def.*field).value_or(fallback);
        const bool changed = InputText(label, &value, ImGuiInputTextFlags_EnterReturnsTrue);
        const auto matches = [&](const auto &b) { return b.Name == key; };
        const bool clear = clearOpinion(def.*field || std::ranges::any_of(def.Blocks, matches));
        if (changed || clear) edit(def, [&](auto &next) {
            next.*field = clear ? std::nullopt : std::optional{std::move(value)};
            std::erase_if(next.Blocks, matches);
        });
    };
    const auto links = [&](const OutputDefinition &def, OutputKind kind, const char *label) {
        auto paths = OutputTargets(r, def.Links);
        const auto set = [&] { edit(def, [&](auto &entry) { entry.Links = paths; }); };
        for (int i = 0; i < int(paths.size()); ++i) {
            ui::ScopedID index{i};
            const auto path = paths[i];
            const auto *item = lookup(path);
            TextUnformatted(path.c_str());
            if (i && SmallButton("Up")) {
                std::swap(paths[i], paths[i - 1]);
                set();
            }
            if (i) SameLine();
            if (SmallButton("Unlink")) {
                paths.erase(paths.begin() + i);
                set();
                break;
            }
            if (item && kind == OutputKind::Variable) {
                SameLine();
                if (SmallButton("Make unique")) action::Emit(action::object::AddOutput{def.Path, kind, {}, OutputId(r, path)});
                if (!item->Field()) TextDisabled("Unsupported source or type");
            } else if (!item) TextDisabled("Missing target");
        }
        if (BeginCombo(label, "Link existing")) {
            for (const auto &[path, item] : definitions)
                if (item->Kind == kind && path != def.Path && !std::ranges::contains(paths, path) && Selectable(path.c_str())) {
                    paths.push_back(path);
                    set();
                }
            EndCombo();
        }
    };
    const auto write = [&](ProductRequest request) {
        if (Button("Write products...")) OpenPopup("Write products");
        if (!BeginPopup("Write products")) return;
        const auto &range = r.get<const TimelineRange>(state::Document);
        auto &storage = *GetStateStorage();
        auto *sequence = storage.GetBoolRef(GetID("sequence"), false);
        Checkbox("Frame range", sequence);
        if (*sequence) request.Frames = inputPair("First and last", range.StartFrame, range.EndFrame);
        auto *overwrite = storage.GetBoolRef(GetID("overwrite"), false);
        Checkbox("Replace existing files", overwrite);
        request.Overwrite = *overwrite;
        const auto description = DescribeProducts(r, viewport, request);
        TextWrapped("%s", description ? description->c_str() : description.error().c_str());
        TextDisabled("Press Esc to cancel while writing.");
        BeginDisabled(!description);
        if (Button("Choose output folder")) {
            FileDialog::ShowPickFolder([&r, viewport, epoch = r.Epoch, request](const auto &folder) mutable {
                if (r.Epoch != epoch || !r.valid(viewport)) return;
                request.Directory = folder;
                project::Session(r).RequestProducts(viewport, std::move(request));
            });
            CloseCurrentPopup();
        }
        EndDisabled();
        EndPopup();
    };
    const auto preview = [&](OutputChoice choice) {
        const auto frame = ResolveOutput(r, choice);
        if (!frame.Valid || frame.Fields.Camera == state::Null) return;
        action::Emit(action::Phase::Record, action::view::SetViewportShading{viewport, ViewportShadingMode::Rendered}, action::view::SetLookThroughCamera{viewport, frame.Fields.Camera, choice});
    };
    const auto inspect = [&](const std::string &settings, const OutputDefinition &product, const std::string &pass = {}) {
        for (const auto &path : OutputTargets(r, product.Links)) {
            const auto *var = lookup(path);
            if (var && var->Field() && SmallButton(("Inspect " + path).c_str())) preview(SelectOutput(r, settings, product.Path, pass, path));
        }
    };
    for (const auto &[name, ptr] : definitions) {
        const auto &def = *ptr;
        if (!TreeNode(name.c_str())) continue;
        auto leaf = name.substr(name.rfind('/') + 1);
        if (InputText("Name", &leaf, ImGuiInputTextFlags_EnterReturnsTrue)) edit(def, [&](auto &x) { x.Path = name.substr(0, name.rfind('/') + 1) + leaf; });
        for (const auto &[path, parent] : definitions)
            if (TargetsOutput(r, parent->Links, name) || TargetsOutput(r, parent->Source, name))
                TextDisabled("Used by %s", path.c_str());
        if (def.Kind == OutputKind::Settings) {
            bool active = outputs->Active == name;
            if (Checkbox("Active on export", &active)) action::Emit(action::object::SetActiveOutput{active ? name : ""});
            editor(SelectOutput(r, name), def);
            write({.Settings = name});
            links(def, OutputKind::Product, "Products");
            if (Button("Add product")) action::Emit(action::object::AddOutput{name, OutputKind::Product});
            SameLine();
            if (Button("Add pass")) action::Emit(action::object::AddOutput{name, OutputKind::Pass});
        } else if (def.Kind == OutputKind::Product) {
            for (const auto &[path, parent] : definitions)
                if (parent->Kind == OutputKind::Settings && TargetsOutput(r, parent->Links, name)) {
                    ui::ScopedID id{path.c_str()};
                    TextDisabled("From %s", path.c_str());
                    editor(SelectOutput(r, path, name), def);
                    write({.Settings = path, .Product = name});
                    inspect(path, def);
                }
            editText(def, "Product type", &OutputDefinition::ProductType, "productType", "raster");
            editText(def, "Filename", &OutputDefinition::ProductName, "productName");
            auto key = def.NameAt(seconds);
            if (InputText("Name at frame", &key, ImGuiInputTextFlags_EnterReturnsTrue)) edit(def, [&](auto &x) {
                auto it = std::ranges::lower_bound(x.Names, seconds, {}, &OutputDefinition::Key::Time);
                if (it != x.Names.end() && it->Time == seconds) it->Value = key;
                else x.Names.insert(it, {seconds, key});
            });
            for (const auto &k : def.Names)
                if (SmallButton(std::format("Remove {:.4g}s  {}", k.Time, k.Value.value_or("(blocked)")).c_str()))
                    edit(def, [&](auto &x) { std::erase(x.Names, k); });
            links(def, OutputKind::Variable, "Channels");
            if (BeginCombo("Add channel", "Choose source")) {
                for (unsigned i = 0; i < std::size(RenderVarPresets); ++i)
                    if (Selectable(RenderVarPresets[i].Label))
                        action::Emit(action::object::AddOutput{name, OutputKind::Variable, OutputChannel(i)});
                EndCombo();
            }
        } else if (def.Kind == OutputKind::Variable) {
            editText(def, "Source type", &OutputDefinition::SourceType, "sourceType", "raw");
            editText(def, "Source name", &OutputDefinition::SourceName, "sourceName");
            editText(def, "Data type", &OutputDefinition::DataType, "dataType", "color3f");
            if (!def.Field()) TextDisabled("Unsupported for local rendering");
        } else {
            const auto source = OutputTargets(r, def.Source);
            if (BeginCombo("Render source", source.empty() ? "None" : source.front().c_str())) {
                if (Selectable("None")) edit(def, [](auto &x) { x.Source.reset(); });
                for (const auto &[path, settings] : definitions)
                    if (settings->Kind == OutputKind::Settings && Selectable(path.c_str()))
                        edit(def, [&](auto &x) { x.Source = std::vector{path}; });
                EndCombo();
            }
            editText(def, "Pass type", &OutputDefinition::PassType, "passType");
            editText(def, "Job file", &OutputDefinition::File, "fileName");
            if (SmallButton("Choose job file")) FileDialog::ShowOpen(nullptr, [&r, name, edit, epoch = r.Epoch](const auto &file) {
                if (r.Epoch != epoch) return;
                const auto *pass = OutputAt(r, name);
                if (!pass || pass->Kind != OutputKind::Pass) return;
                edit(*pass, [&](auto &next) {
                    next.File = project::AssetReference(r, file).string();
                    std::erase_if(next.Blocks, [](const auto &b) { return b.Name == "fileName"; });
                });
            });
            if (def.Command)
                for (size_t i = 0; i < def.Command->size(); ++i) {
                    ui::ScopedID id{int(i)};
                    auto text = def.Command->at(i);
                    if (InputText("Argument", &text, ImGuiInputTextFlags_EnterReturnsTrue)) edit(def, [&](auto &x) { x.Command->at(i) = text; });
                    SameLine();
                    if (SmallButton("Remove")) edit(def, [&](auto &x) { x.Command->erase(x.Command->begin() + i); });
                }
            if (SmallButton("Add command argument")) edit(def, [](auto &x) {
                if (!x.Command) x.Command.emplace();
                x.Command->emplace_back();
                std::erase_if(x.Blocks, [](const auto &b) { return b.Name == "command"; });
            });
            links(def, OutputKind::Pass, "Input passes");
            const auto pass = OutputId(r, name);
            for (auto role : PassRoles)
                if (TreeNode(PassRoleNames[PassIndex(role)].data())) {
                    CollectionEditor(r, {pass, role});
                    TreePop();
                }
            if (def.External()) TextDisabled("External job (exchange only)");
            else if (source.size() == 1)
                if (const auto *shot = lookup(source.front())) {
                    write({.Pass = name});
                    auto products = OutputTargets(r, shot->Links);
                    if (products.empty()) products.emplace_back();
                    for (const auto &product : products) {
                        ui::ScopedID id{product.c_str()};
                        if (Button(("Preview pass " + product).c_str())) preview(SelectOutput(r, shot->Path, product, name));
                        if (const auto *p = lookup(product)) {
                            if (products.size() > 1) write({.Product = product, .Pass = name});
                            inspect(shot->Path, *p, name);
                        }
                    }
                }
        }
        if (Button("Delete definition")) action::Emit(action::object::EditOutput{name, {}});
        TreePop();
    }
}
} // namespace

void RenderControls(state::Registry &r) {
    if (BeginTabBar("Scene controls")) {
        if (BeginTabItem("Scene")) {
            if (const auto scenes = gltf::OrderedScenes(r); scenes.size() > 1) {
                const auto viewport = FindActiveViewport(r);
                ui::ChoiceCombo("Scene", FrameScene(r), scenes, [&](state::Entity e) { return SceneLabel(r, e); }, [viewport](state::Entity e) { action::Emit(action::view::SetViewportScene{viewport, e}); });
            }
            SceneBrowser(r);
            EndTabItem();
        }

        if (BeginTabItem("Render")) {
            const auto viewport = FindActiveViewport(r);
            ui::Edit f{r, viewport};
            const auto &settings = r.get<const ViewportDisplay>(viewport);
            if (r.view<const Viewport>().size() > 1) Text("Active viewport: %s", GetName(r, viewport).c_str());
            if (WorkbenchShading(settings.ViewportShading)) TextWrapped("Use Material Preview or Rendered shading to see ray tracing and shadows.");

            RenderOutputControls(r, viewport);
            auto rays = f.Sub<&ViewportDisplay::RayTracing>();
            rays.Draw<&RayTracingSettings::Enabled>("##RayTracing");
            SameLine();
            if (TreeNodeEx("Ray tracing", ImGuiTreeNodeFlags_Framed)) {
                ui::DrawFields<RayTracingSettings, &RayTracingSettings::Enabled, &RayTracingSettings::FastGiDistance, &RayTracingSettings::FastGiThickness, &RayTracingSettings::FastGiResolution, &RayTracingSettings::RefinementFrames>(rays);
                if (settings.RayTracing.Denoise) rays.Draw<&RayTracingSettings::RefinementFrames>();
                if (settings.RayTracing.Diffuse == DiffuseLighting::FastGI) {
                    rays.DrawEach<&RayTracingSettings::FastGiResolution, &RayTracingSettings::FastGiDistance, &RayTracingSettings::FastGiThickness>();
                }
                TreePop();
            }

            auto shadows = f.Sub<&ViewportDisplay::Shadows>();
            shadows.Draw<&ShadowSettings::Enabled>("##Shadows");
            SameLine();
            if (TreeNodeEx("Shadows", ImGuiTreeNodeFlags_Framed)) {
                ui::DrawFields<ShadowSettings, &ShadowSettings::Enabled>(shadows);
                TreePop();
            }

            f.Draw<&ViewportDisplay::SampleCamera>();
            if (bool enabled = settings.MotionBlur.has_value(); Checkbox("##MotionBlur", &enabled)) {
                f.Set<&ViewportDisplay::MotionBlur>(enabled ? std::optional{MotionBlur{}} : std::optional<MotionBlur>{});
            }
            SameLine();
            if (TreeNodeEx("Motion blur", ImGuiTreeNodeFlags_Framed)) {
                BeginDisabled(!settings.MotionBlur);
                auto mb = settings.MotionBlur.value_or(MotionBlur{});
                bool changed = false;
                ui::DrawFields<MotionBlur>(ui::ValueEdit{mb, changed});
                if (changed) f.Set<&ViewportDisplay::MotionBlur>(std::optional{mb});
                EndDisabled();
                TreePop();
            }
            EndTabItem();
        }

        if (BeginTabItem("Camera")) {
            const auto viewport = FindActiveViewport(r);
            const auto camera = ViewCameraOf(r, viewport);
            const float viewport_aspect = AspectRatio(r.get<const ViewportPanel>(viewport).Extent);
            if (Button("Reset##Camera")) action::Emit(action::view::ResetViewCamera{viewport});
            {
                vec3 target = camera.Target;
                ui::Gesture(SliderFloat3("Target", &target.x, -10, 10), [&] { return action::view::SetViewCameraTarget{viewport, target}; });
            }
            {
                CameraLens lens = camera.Data;
                ui::Gesture(RenderCameraLensEditor(lens, camera.Distance, viewport_aspect), [&] { return action::view::SetViewCameraLens{viewport, lens}; });
            }
            ui::Edit{r, viewport}.Draw<&OrbitToActive::Value>("Orbit to active");
            EndTabItem();
        }

        if (BeginTabItem("Audio")) {
            DrawAudioDeviceControls(r);
            EndTabItem();
        }
        EndTabBar();
    }
}

void RenderDocumentControls(state::Registry &r) {
    if (CollapsingHeader("Simulation", ImGuiTreeNodeFlags_DefaultOpen)) physics_ui::RenderSimulation(r);
    DrawGlobalSynthControls(r);
    if (CollapsingHeader("Render")) ui::Edit{r, state::Document}.Draw<&AnisotropicFilter::Value>();
    if (const auto *mv = r.try_get<MaterialVariants>(state::Document); mv && !mv->Names.empty() && CollapsingHeader("Material variants")) {
        std::vector<std::optional<uint32_t>> variants{std::nullopt};
        for (uint32_t i = 0; i < mv->Names.size(); ++i) variants.emplace_back(i);
        ui::ChoiceCombo(
            "Active variant", mv->Active, variants,
            [&](std::optional<uint32_t> v) { return v ? NamedOr(mv->Names[*v], "Variant ", *v) : std::string{"Default"}; },
            [&](std::optional<uint32_t> v) { action::Emit(action::UpdateOf<&MaterialVariants::Active>(state::Document, v)); }
        );
    }
    if (const auto *sa = r.try_get<const gltf::SourceAssets>(state::Document)) {
        const bool has_asset = !sa->Generator.empty() || !sa->Copyright.empty() || !sa->MinVersion.empty() || !sa->AssetExtras.empty() || !sa->AssetExtensions.empty();
        if (has_asset && CollapsingHeader("Asset", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (!sa->Generator.empty()) Text("Generator: %s", sa->Generator.c_str());
            if (!sa->Copyright.empty()) Text("Copyright: %s", sa->Copyright.c_str());
            if (!sa->MinVersion.empty()) Text("Min version: %s", sa->MinVersion.c_str());
            if (!sa->AssetExtras.empty()) RenderJsonBlock("asset.extras", sa->AssetExtras);
            if (!sa->AssetExtensions.empty()) RenderJsonBlock("asset.extensions", sa->AssetExtensions);
        }
        if (!sa->ExtensionsRequired.empty() && CollapsingHeader("Extensions required", ImGuiTreeNodeFlags_DefaultOpen)) {
            for (const auto &e : sa->ExtensionsRequired) BulletText("%s", e.c_str());
        }
    }
    std::vector<state::Entity> images{std::from_range, r.view<const ::Image>()};
    std::ranges::sort(images, {}, [&](state::Entity e) { return r.get<const ::Image>(e).Slot; });
    const auto image_name = [&](state::Entity e) {
        const auto *image = r.valid(e) ? r.try_get<const ::Image>(e) : nullptr;
        return !image ? std::string{"Deleted"} : image->Name.empty() ? std::format("Image {}", image->Slot) :
                                                                       image->Name;
    };
    if (!images.empty() && CollapsingHeader("Images")) {
        MetaTable("Images", {"Slot", "Name", "Mime", "Source", "Bytes"}, images.size(), [&](size_t i) {
            const auto &image = r.get<const ::Image>(images[i]);
            const auto *file = std::get_if<std::string>(&image.Source);
            TableNextColumn();
            Text("%u", image.Slot);
            TableNextColumn();
            TextUnformatted(image.Name.c_str());
            TableNextColumn();
            TextUnformatted(image.MimeType == MimeType::None ? "None" : FormatOf(image.MimeType).Mime.data());
            TableNextColumn();
            TextUnformatted(file ? file->c_str() : "embedded");
            TableNextColumn();
            if (file) TextUnformatted("external");
            else Text("%zu", std::get<std::vector<std::byte>>(image.Source).size());
        });
    }
    const auto *sa = r.try_get<const gltf::SourceAssets>(state::Document);
    if (sa && !sa->Textures.empty() && CollapsingHeader("glTF textures")) {
        MetaTable("Textures", {"#", "Name", "Sampler", "Images"}, sa->Textures.size(), [&](size_t i) {
            const auto &t = sa->Textures[i];
            TableNextColumn();
            Text("%zu", i);
            TableNextColumn();
            TextUnformatted(t.Name.c_str());
            TableNextColumn();
            TextUnformatted(t.Sampler ? std::format("{}", *t.Sampler).c_str() : "None");
            TableNextColumn();
            TextUnformatted(t.Images.empty() ? "None" : std::format("{}", t.Images | std::views::transform(image_name)).c_str());
        });
    }
    if (sa && !sa->Samplers.empty() && CollapsingHeader("glTF samplers")) {
        MetaTable("Samplers", {"#", "Name", "Mag", "Min", "Wrap S/T"}, sa->Samplers.size(), [&](size_t i) {
            const auto &s = sa->Samplers[i];
            TableNextColumn();
            Text("%zu", i);
            TableNextColumn();
            TextUnformatted(s.Name.c_str());
            TableNextColumn();
            TextUnformatted(s.MagFilter ? field::EnumLabel(*s.MagFilter) : "None");
            TableNextColumn();
            TextUnformatted(s.MinFilter ? field::EnumLabel(*s.MinFilter) : "None");
            TableNextColumn();
            Text("%s / %s", field::EnumLabel(s.WrapS), field::EnumLabel(s.WrapT));
        });
    }
}

void DrawViewportStyle(state::Registry &r) {
    if (Button("Reset")) action::Emit(action::view::ResetViewportTheme{});
    ui::DrawFields<ViewportTheme>(ui::Edit{r, state::Document});
}
