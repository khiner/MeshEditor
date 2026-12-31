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
    const auto object = AddArmature(r, data_entity, info);
    const auto &entities = r.get<const ArmatureObject>(object).BoneEntities;
    for (uint32_t j = 0; j < skeleton.BoneNames.size(); ++j) {
        if (GetName(r, entities[j]) == skeleton.BoneNames[j]) continue;
        r.remove<Name>(entities[j]);
        EmplaceUniqueName(r, entities[j], skeleton.BoneNames[j]);
    }
    return object;
}

state::Entity JointBone(const state::Registry &r, state::Entity armature, uint32_t joint) {
    const auto *object = r.try_get<const ArmatureObject>(armature);
    if (!object) return state::Null;
    const auto &bones = r.get<const Armature>(object->Entity).Bones;
    const auto bone = std::ranges::find(bones, std::optional{joint}, &ArmatureBone::JointNodeIndex);
    return bone == bones.end() ? state::Null : object->BoneEntities[bone - bones.begin()];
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
        for (const auto &constraint : skeleton.Constraints) {
            const auto e = JointBone(r, object, constraint.Joint);
            if (e == state::Null) continue;
            const auto target = std::ranges::find(scene.Nodes, constraint.Target, &SceneNode::Path);
            BoneConstraint added{.TargetEntity = target == scene.Nodes.end() ? state::Null : objects[target - scene.Nodes.begin()], .Influence = constraint.Influence};
            if (constraint.Inverse) added.Data = ChildOfData{ToMat4(*constraint.Inverse)};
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

void KeyChannels(state::Registry &r, Scene &scene, std::span<const state::Entity> objects, std::vector<std::pair<state::Entity, AnimationChannel>> resolved, std::string name, bool splice) {
    auto &animation = scene.Animation;
    for (auto &skeleton : animation.Skeletons) {
        const auto e = objects[skeleton.Node];
        if (e == state::Null || skeleton.Tracks.empty()) continue;
        if (const auto *armature = r.try_get<const ArmatureObject>(e))
            for (auto [bone, tracks] : std::views::zip(armature->BoneEntities, skeleton.Tracks))
                for (auto &ch : tracks) resolved.emplace_back(bone, std::move(ch));
    }
    for (auto &shapes : animation.BlendShapes)
        if (shapes.Weights && objects[shapes.Node] != state::Null) resolved.emplace_back(objects[shapes.Node], std::move(*shapes.Weights));

    // Graph inputs, primitive dimensions, bone deltas and weights restore their installed values.
    std::erase_if(resolved, [&](auto &entry) {
        auto &[e, ch] = entry;
        if (ch.Target.Discrete()) ch.Choices().front() = animation::ReadChoice(r, e, ch.Target);
        else if (ch.Target.WideScalar()) {
            const auto *field = animation::FieldData(r, e, ch.Target);
            if (!field) return true;
            ch.WideRest = animation::WideField(ch.Target, field);
        } else {
            ch.Rest.resize(ch.Target.Count);
            return !animation::ReadField(r, e, ch.Target, ch.Rest);
        }
        return false;
    });
    for (size_t i = 0; i < scene.Nodes.size(); ++i) {
        auto &node = scene.Nodes[i];
        auto e = objects[i];
        if (e == state::Null) continue;
        // Skinned geometry follows the skeleton in place of its authored transform.
        const bool skinned = r.all_of<ArmatureModifier>(e);
        for (auto &ch : node.Tracks)
            if (!skinned || ch.Target.Component != state::Key<PosedLocal>()) resolved.emplace_back(e, std::move(ch));
        if (skinned) continue;
        if (node.Local.Reset) r.emplace_or_replace<ResetTransform>(e);
        if (node.Local.Stack) r.emplace_or_replace<TransformStack>(e, std::move(*node.Local.Stack));
        if (!node.Local.Clips.empty()) {
            auto &clips = r.get_or_emplace<AnimationClips>(e);
            for (auto &clip : node.Local.Clips)
                clips.Ensure(clip.Animation).Channels.append_range(clip.Channels | std::views::as_rvalue);
            r.patch<AnimationClips>(e);
        }
    }
    const auto &time = animation.Time;
    if (!resolved.empty()) {
        auto &animations = r.get_or_emplace<Animations>(state::Document);
        const auto index = uint32_t(splice ? std::ranges::find(animations.Names, name) - animations.Names.begin() : animations.Names.size());
        if (index == animations.Names.size()) {
            if (index == 0) animations.Active = 0;
            animations.Names.emplace_back(std::move(name));
        }
        for (auto &[_, clips] : scene.Clips) clips.Animation = index;
        animation::InstallImportedChannels(r, index, resolved);
    }
    if (splice) return;
    // Frame one corresponds to the stage start.
    const double seconds = time.HasRange ? (time.End - time.Start) / time.TimeCodesPerSecond : resolved.empty() ? 0.0 :
                                                                                                                  double(animation::LastKeySeconds(r));
    if (time.HasRange || !resolved.empty()) {
        r.patch<TimelineRange>(state::Document, [&](TimelineRange &range) {
            range.StartFrame = 1;
            range.Fps = time.FramesPerSecond;
        });
        animation::EndTimelineAt(r, seconds);
    }
}
} // namespace usd
