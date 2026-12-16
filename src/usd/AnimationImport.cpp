#include "usd/AnimationImport.h"

#include "CameraTypes.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "animation/MorphWeights.h"
#include "armature/Armature.h"
#include "armature/ArmatureComponents.h"
#include "numeric/MatrixMath.h"
#include "object/ObjectOps.h"
#include "render/GpuBuffers.h"
#include "render/LightComponents.h"
#include "render/ObjectGeometry.h"
#include "scene/SceneGraph.h"
#include "scene/SceneGraphOps.h"
#include "state/Registry.h"
#include "timeline/Timeline.h"

#include <cmath>
#include <format>
#include <map>
#include <ranges>

namespace usd {
namespace {
// Assign one slot per combination of geomBindTransform, joint list and inverse bind matrices, retaining its first skin.
std::pair<std::vector<uint32_t>, std::vector<const SceneSkin *>> SkinSlots(const SceneAnimation &animation, uint32_t skeleton) {
    std::vector<uint32_t> slots(animation.Skins.size(), NoIndex);
    std::vector<const SceneSkin *> firsts;
    for (uint32_t k = 0; k < animation.Skins.size(); ++k) {
        const auto &skin = animation.Skins[k];
        if (skin.Skeleton != skeleton) continue;
        auto found = std::ranges::find_if(firsts, [&](const SceneSkin *first) { return first->GeomBind == skin.GeomBind && first->Joints == skin.Joints && first->InverseBinds == skin.InverseBinds; });
        if (found == firsts.end()) found = firsts.insert(firsts.end(), &skin);
        slots[k] = uint32_t(found - firsts.begin());
    }
    return {std::move(slots), std::move(firsts)};
}

std::multimap<uint32_t, state::Entity> ObjectsByMesh(const Scene &scene, std::span<const state::Entity> objects) {
    std::multimap<uint32_t, state::Entity> by_mesh;
    for (uint32_t n = 0; n < scene.Nodes.size(); ++n) {
        if (const auto *mesh = std::get_if<uint32_t>(&scene.Nodes[n].Content); mesh && objects[n] != state::Null) by_mesh.emplace(*mesh, objects[n]);
    }
    return by_mesh;
}
std::vector<state::Entity> ObjectsOf(const std::multimap<uint32_t, state::Entity> &by_mesh, uint32_t mesh) {
    const auto [first, last] = by_mesh.equal_range(mesh);
    return std::ranges::subrange(first, last) | std::views::values | std::ranges::to<std::vector>();
}
} // namespace

void AttachDeform(Scene &scene, uint32_t mesh, MeshSource &source) {
    auto &animation = scene.Animation;
    const auto &m = scene.Meshes[mesh];
    if (m.Skin != NoIndex) source.Deform = std::move(animation.Skins[m.Skin].Deform);
    if (m.BlendShapes != NoIndex) {
        auto &targets = animation.BlendShapes[m.BlendShapes].Targets;
        source.Morph = MorphTargetData{.TargetCount = targets.TargetCount, .PositionDeltas = std::move(targets.PositionDeltas), .NormalDeltas = std::move(targets.NormalDeltas), .DefaultWeights = targets.DefaultWeights};
    }
}

state::Entity AddSkeleton(state::Registry &r, const SceneAnimation &animation, uint32_t s, const ObjectCreateInfo &info, std::string_view prim_name) {
    const auto &skeleton = animation.Skeletons[s];
    const auto data_entity = r.create();
    auto &armature = r.emplace<Armature>(data_entity);
    std::vector<BoneId> bones;
    for (uint32_t j = 0; j < skeleton.Joints.size(); ++j) {
        const auto parent = skeleton.Parents[j];
        bones.push_back(armature.AddBone(skeleton.Names[j], parent == NoIndex ? std::nullopt : std::optional{bones[parent]}, skeleton.Rest[j], j));
    }
    // Apply geomBindTransform after the indexed skin bind transform unless explicit inverse bind matrices override it.
    const auto [_, firsts] = SkinSlots(animation, s);
    for (uint32_t b = 0; b < firsts.size(); ++b) {
        const auto &first = *firsts[b];
        ArmatureImportedSkin skin{.SkinIndex = b, .Name = firsts.size() > 1 ? std::format("{} {}", prim_name, b) : std::string{prim_name}};
        const auto joints = first.Joints.empty() ? uint32_t(skeleton.Joints.size()) : uint32_t(first.Joints.size());
        for (uint32_t k = 0; k < joints; ++k) {
            const auto joint = first.Joints.empty() ? int32_t(k) : first.Joints[k];
            skin.OrderedJointNodeIndices.push_back(joint < 0 ? NoIndex : uint32_t(joint));
            skin.InverseBindMatrices.push_back(ToMat4(!first.InverseBinds.empty() ? first.InverseBinds[k] : joint < 0 ? Identity4 :
                                                                                                                        Multiply(InverseAffine(skeleton.Bind[joint]), first.GeomBind)));
        }
        armature.Skins.push_back(std::move(skin));
    }
    armature.FinalizeStructure();
    return AddArmature(r, data_entity, info);
}

void SkinMeshes(state::Registry &r, const Scene &scene, std::span<const state::Entity> objects) {
    const auto &animation = scene.Animation;
    const auto by_mesh = ObjectsByMesh(scene, objects);
    for (uint32_t s = 0; s < animation.Skeletons.size(); ++s) {
        const auto armature_object = objects[animation.Skeletons[s].Node];
        const auto *armature = armature_object == state::Null ? nullptr : r.try_get<const ArmatureObject>(armature_object);
        if (!armature) continue;
        const auto data_entity = armature->Entity;
        const auto [slots, _] = SkinSlots(animation, s);
        // Skinned points use skeleton space.
        std::vector<state::Entity> skinned;
        for (uint32_t k = 0; k < animation.Skins.size(); ++k) {
            const auto object = objects[animation.Skins[k].Node];
            if (slots[k] == NoIndex || object == state::Null) continue;
            r.emplace_or_replace<ArmatureModifier>(object, data_entity, armature_object, slots[k]);
            r.emplace_or_replace<Transform>(object, Transform{});
            skinned.push_back(object);
        }
        for (const auto object : skinned) {
            if (ParentOrNull(r, object) != armature_object) SetParent(r, object, armature_object);
        }
        const auto &bones = r.get<const Armature>(data_entity).Bones;
        for (const auto &constraint : animation.Skeletons[s].Constraints) {
            const auto bone = std::ranges::find(bones, std::optional{constraint.Joint}, &ArmatureBone::JointNodeIndex);
            if (bone == bones.end()) continue;
            const auto target = std::ranges::find(scene.Nodes, constraint.Target, &SceneNode::Path);
            BoneConstraint added{.TargetEntity = target == scene.Nodes.end() ? state::Null : objects[target - scene.Nodes.begin()], .Influence = constraint.Influence};
            if (constraint.Inverse) added.Data = ChildOfData{ToMat4(*constraint.Inverse)};
            const auto e = armature->BoneEntities[bone - bones.begin()];
            if (r.all_of<BoneConstraints>(e)) r.patch<BoneConstraints>(e, [&](BoneConstraints &constraints) { constraints.Stack.push_back(added); });
            else r.emplace<BoneConstraints>(e, BoneConstraints{.Stack = {added}});
        }
    }
    auto &weight_buffer = r.Resources.get<GpuBuffers>().MorphWeightBuffer;
    for (const auto &shapes : animation.BlendShapes) {
        for (const auto object : ObjectsOf(by_mesh, shapes.Mesh)) r.emplace<MorphWeightRange>(object, weight_buffer.Allocate(std::span<const float>{shapes.Targets.DefaultWeights}));
    }
}

void KeyChannels(state::Registry &r, Scene &scene, std::span<const state::Entity> objects, std::vector<std::pair<state::Entity, AnimationChannel>> material_channels, std::string name, bool splice) {
    auto &animation = scene.Animation;
    std::vector<std::pair<state::Entity, AnimationChannel>> resolved;
    const auto add = [&](state::Entity e, ChannelTarget target, ChannelField field, std::vector<float> times, std::vector<float> values, const Transform *bone_rest) {
        AnimationChannel out{.Target = target, .Interp = field == ChannelField::Visible ? AnimationInterpolation::Step : AnimationInterpolation::Linear, .Times = {times.begin(), times.end()}, .Values = std::move(values)};
        if (bone_rest) ConvertBoneChannel(out, *bone_rest, true);
        out.Rest.resize(target.Count);
        if (target.Count == 0 || out.Values.size() != out.Times.size() * target.Count || !animation::ReadField(r, e, target, out.Rest)) return;
        resolved.emplace_back(e, std::move(out));
    };
    const auto target_of = [&](state::Entity e, ChannelField field) -> ChannelTarget {
        using animation::Target;
        const bool orthographic = r.all_of<Orthographic>(e);
        switch (field) {
            case ChannelField::Translation: return animation::TransformTargets(r, e)[0];
            case ChannelField::Rotation: return animation::TransformTargets(r, e)[1];
            case ChannelField::Scale: return animation::TransformTargets(r, e)[2];
            case ChannelField::Visible: return {state::Key<Visibility>(), offsetof(Visibility, Visible), 1, ValueKind::Bool};
            case ChannelField::FieldOfView: return Target<&Perspective::FieldOfViewRad>();
            case ChannelField::AspectRatio: return Target<&Perspective::AspectRatio>();
            case ChannelField::NearClip: return orthographic ? Target<&Orthographic::NearClip>() : Target<&Perspective::NearClip>();
            case ChannelField::FarClip: return orthographic ? Target<&Orthographic::FarClip>() : Target<&Perspective::FarClip>();
            case ChannelField::Magnification: return Target<&Orthographic::Mag>();
            case ChannelField::Color: return Target<&SceneLight::Color>();
            case ChannelField::Intensity: return Target<&SceneLight::Intensity>();
            case ChannelField::InnerConeAngle: return Target<&SceneLight::InnerConeAngle>();
            case ChannelField::OuterConeAngle: return Target<&SceneLight::OuterConeAngle>();
            case ChannelField::LightRadius: return Target<&SceneLight::Radius>();
            case ChannelField::LightAngularDiameter: return Target<&SceneLight::AngularDiameter>();
            case ChannelField::Weights: return animation::WeightsTarget(r, e);
        }
        return {};
    };
    for (size_t i = 0; i < scene.Nodes.size(); ++i) {
        auto &node = scene.Nodes[i];
        auto e = objects[i];
        if (e == state::Null || r.all_of<ArmatureModifier>(e)) continue;
        if (node.Local.Reset) r.emplace_or_replace<ResetTransform>(e);
        if (node.Local.Stack) r.emplace_or_replace<TransformStack>(e, std::move(*node.Local.Stack));
        if (!node.Local.Clips.empty()) {
            auto &clips = r.get_or_emplace<AnimationClips>(e);
            for (auto &clip : node.Local.Clips)
                clips.Ensure(clip.Animation).Channels.append_range(clip.Channels | std::views::as_rvalue);
            r.patch<AnimationClips>(e);
        }
        for (auto &ch : node.Tracks) resolved.emplace_back(e, std::move(ch));
    }
    for (auto &channel : animation.Channels) {
        if (const auto e = objects[channel.Owner]; e != state::Null) add(e, target_of(e, channel.Field), channel.Field, std::move(channel.Times), std::move(channel.Values), nullptr);
    }
    for (auto &skeleton : animation.Skeletons) {
        const auto armature_object = objects[skeleton.Node];
        const auto *object = armature_object == state::Null ? nullptr : r.try_get<const ArmatureObject>(armature_object);
        if (!object) continue;
        const auto &armature = r.get<const Armature>(object->Entity);
        std::vector<uint32_t> bone_of_joint(skeleton.Joints.size(), NoIndex);
        for (uint32_t i = 0; i < armature.Bones.size(); ++i) {
            if (const auto joint = armature.Bones[i].JointNodeIndex; joint && *joint < bone_of_joint.size()) bone_of_joint[*joint] = i;
        }
        for (auto &channel : skeleton.Channels) {
            const auto bone = bone_of_joint[channel.Owner];
            if (bone == NoIndex) continue;
            const auto e = object->BoneEntities[bone];
            add(e, target_of(e, channel.Field), channel.Field, std::move(channel.Times), std::move(channel.Values), channel.RestRelative ? nullptr : &armature.Bones[bone].RestLocal);
        }
    }
    const auto by_mesh = animation.BlendShapes.empty() ? std::multimap<uint32_t, state::Entity>{} : ObjectsByMesh(scene, objects);
    for (auto &shapes : animation.BlendShapes) {
        if (!shapes.Weights) continue;
        auto &weights = *shapes.Weights;
        const auto mesh_objects = ObjectsOf(by_mesh, shapes.Mesh);
        for (size_t i = 0; i < mesh_objects.size(); ++i) {
            const auto object = mesh_objects[i];
            if (i + 1 < mesh_objects.size()) add(object, animation::WeightsTarget(r, object), weights.Field, weights.Times, weights.Values, nullptr);
            else add(object, animation::WeightsTarget(r, object), weights.Field, std::move(weights.Times), std::move(weights.Values), nullptr);
        }
    }
    for (auto &[material, channel] : material_channels) {
        channel.Rest.resize(channel.Target.Count);
        if (animation::ReadField(r, material, channel.Target, channel.Rest)) resolved.emplace_back(material, std::move(channel));
    }

    const auto &time = animation.Time;
    if (!resolved.empty()) {
        auto &animations = r.get_or_emplace<Animations>(state::Document);
        const auto index = uint32_t(splice ? std::ranges::find(animations.Names, name) - animations.Names.begin() : animations.Names.size());
        if (index == animations.Names.size()) {
            if (index == 0) animations.Active = 0;
            animations.Names.emplace_back(std::move(name));
        }
        animation::InstallImportedChannels(r, index, resolved);
    }
    if (splice) return;
    // Frame one corresponds to the stage start.
    const double seconds = time.HasRange ? (time.End - time.Start) / time.TimeCodesPerSecond : resolved.empty() ? 0.0 :
                                                                                                                  double(animation::LastKeySeconds(r));
    if (time.HasRange || !resolved.empty()) {
        r.patch<TimelineRange>(state::Document, [&](TimelineRange &range) {
            range.StartFrame = 1;
            range.EndFrame = 1 + int(std::ceil(seconds * time.FramesPerSecond - 1e-6));
            range.Fps = time.FramesPerSecond;
        });
    }
}
} // namespace usd
