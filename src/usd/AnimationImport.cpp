#include "usd/AnimationImport.h"

#include "animation/Clips.h"
#include "animation/Fields.h"
#include "animation/MorphWeights.h"
#include "armature/Armature.h"
#include "armature/ArmatureComponents.h"
#include "object/ObjectOps.h"
#include "render/GpuBuffers.h"
#include "render/ObjectGeometry.h"
#include "scene/SceneGraph.h"
#include "scene/SceneGraphOps.h"
#include "timeline/Timeline.h"

namespace usd {
void AttachDeform(Scene &scene, uint32_t mesh, MeshSource &source) {
    auto &animation = scene.Animation;
    const auto &m = scene.Meshes[mesh];
    if (m.Skin != NoIndex) source.Deform = std::move(animation.Skins[m.Skin].Deform);
    if (m.BlendShapes != NoIndex) {
        auto &targets = animation.BlendShapes[m.BlendShapes].Targets;
        source.Morph = MorphTargetData{.TargetCount = targets.TargetCount, .DefaultWeights = targets.DefaultWeights, .Shapes = std::move(targets.Shapes), .Sparse = std::move(targets.Sparse)};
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
    for (uint32_t j = 0; j < skeleton.Bind.size(); ++j) armature.Bones[j].Bind = ToMat4(skeleton.Bind[j]);
    for (const auto index : skeleton.SkinSlots) {
        const auto &first = animation.Skins[index];
        ArmatureImportedSkin skin{.SkinIndex = first.Slot, .Name = std::string{prim_name}, .GeometryBind = ToMat4(first.GeomBind)};
        const auto joints = first.Joints.empty() ? uint32_t(skeleton.Joints.size()) : uint32_t(first.Joints.size());
        for (uint32_t k = 0; k < joints; ++k) {
            const auto joint = first.Joints.empty() ? int32_t(k) : first.Joints[k];
            skin.OrderedJointNodeIndices.push_back(joint < 0 ? NoIndex : uint32_t(joint));
            skin.InverseBindMatrices.push_back(ToMat4(!first.InverseBinds.empty() ? first.InverseBinds[k] : joint < 0 ? Identity4 :
                                                                                                                        InverseAffine(skeleton.Bind[joint])));
        }
        armature.Skins.push_back(std::move(skin));
    }
    armature.FinalizeStructure();
    return AddArmature(r, data_entity, info);
}

void SkinMeshes(state::Registry &r, const Scene &scene, std::span<const state::Entity> objects) {
    const auto &animation = scene.Animation;

    // Skinned points use skeleton space.
    for (const auto &skin : animation.Skins) {
        const auto object = objects[skin.Node], armature = objects[animation.Skeletons[skin.Skeleton].Node];
        if (object == state::Null || armature == state::Null) continue;
        r.emplace_or_replace<ArmatureModifier>(object, r.get<const ArmatureObject>(armature).Entity, armature, skin.Slot, skin.DualQuaternion);
        r.emplace_or_replace<Transform>(object, Transform{});
        if (ParentOrNull(r, object) != armature) SetParent(r, object, armature);
    }
    for (const auto &skeleton : animation.Skeletons) {
        const auto object = objects[skeleton.Node];
        if (object == state::Null || skeleton.Constraints.empty()) continue;
        const auto *armature = r.try_get<const ArmatureObject>(object);
        if (!armature) continue;
        const auto &bones = r.get<const Armature>(armature->Entity).Bones;
        for (const auto &constraint : skeleton.Constraints) {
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
    for (const auto &shapes : animation.BlendShapes)
        if (objects[shapes.Node] != state::Null) weight_buffer.PlanAdditional(shapes.Names.size());
    weight_buffer.CommitPlanned();
    for (const auto &shapes : animation.BlendShapes) {
        if (const auto object = objects[shapes.Node]; object != state::Null) {
            const auto &names = animation.BlendShapes[scene.Meshes[shapes.Mesh].BlendShapes].Names;
            auto &binding = r.emplace<MorphWeightRange>(object, weight_buffer.Allocate(std::span<const float>{shapes.Targets.DefaultWeights}));
            if (names != shapes.Names) binding.Channels = shapes.Names;
        }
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
        switch (field) {
            case ChannelField::Translation: return animation::TransformTargets(r, e)[0];
            case ChannelField::Rotation: return animation::TransformTargets(r, e)[1];
            case ChannelField::Scale: return animation::TransformTargets(r, e)[2];
            case ChannelField::Visible: return ::animation::Target<&Visibility::Visible>();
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
    for (auto &shapes : animation.BlendShapes) {
        const auto object = objects[shapes.Node];
        if (!shapes.Weights || object == state::Null) continue;
        auto &weights = *shapes.Weights;
        add(object, animation::WeightsTarget(r, object), weights.Field, std::move(weights.Times), std::move(weights.Values), nullptr);
    }
    for (auto &[material, channel] : material_channels) {
        if (channel.Target.WideScalar()) {
            const auto field = animation::FieldData(r, material, channel.Target);
            if (!field) continue;
            channel.WideRest = animation::WideField(channel.Target, field);
        } else {
            channel.Rest.resize(channel.Target.Count);
            if (!animation::ReadField(r, material, channel.Target, channel.Rest)) continue;
        }
        resolved.emplace_back(material, std::move(channel));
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
