#include "action/Animation.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "animation/MorphWeights.h"
#include "gltf/GltfScene.h"
#include "graph/Graph.h"
#include "mesh/MeshStore.h"
#include "render/GpuBuffers.h"
#include "render/GpuSceneState.h"
#include "render/ObjectGeometry.h"
#include "render/RenderChanges.h"
#include "viewport/ViewportOps.h"

#include "action/Errors.h"
#include "action/ScopeResolve.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "animation/Keying.h"
#include "armature/Armature.h"
#include "armature/ArmatureComponents.h"
#include "gltf/GltfScene.h"
#include "ml/Models.h"
#include "numeric/MatrixMath.h"
#include "project/Assets.h"
#include "timeline/Timeline.h"
#include "viewport/InteractionComponents.h"

namespace action::animation {
namespace {
using ::animation::KeyTarget;

void ChangeShape(state::Registry &r, const EditShape &a) {
    const auto *record = TryRecordOf(r, a.Mesh);
    if (!record) return;
    const auto &shapes = record->Shapes;
    const auto parent = std::ranges::find_if(shapes, [&](const auto &s) { return s.Primary.Id == (a.Parent ? a.Parent : a.Id); });
    if ((a.Remove && !a.Id) || ((a.Id || a.Parent) && parent == shapes.end())) return Fail(r, "Choose an existing shape");
    const auto child = [&](uint32_t id) { return std::ranges::find(parent->Inbetweens, id, &ShapeLayer::Id); };
    if (a.Parent && a.Id && child(a.Id) == parent->Inbetweens.end()) return Fail(r, "Choose a shape in this family");
    const std::string_view name = a.Name ? *a.Name : std::string_view{};
    if (!a.Remove) {
        if (name.empty() || name.size() >= AttributeName{}.size()) return Fail(r, "Enter a shape name of up to 63 bytes");
        const auto duplicate = [&](const ShapeLayer &l) { return l.Id != a.Id && l.Name == name; };
        if (a.Parent) {
            if (!parent->CanInsert(a.Weight, a.Id)) return Fail(r, "Choose a unique threshold other than zero or one");
            if (name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789") != std::string::npos || std::isdigit(static_cast<unsigned char>(name.front()))) return Fail(r, "Use an identifier for the inbetween name");
            if (std::ranges::any_of(parent->Inbetweens, duplicate)) return Fail(r, "Choose a unique inbetween name");
        } else if (std::ranges::any_of(shapes, [&](const auto &s) { return duplicate(s.Primary); })) return Fail(r, "Choose a unique shape name");
    }
    const auto id = a.Id ? a.Id : record->NextShape;
    const auto index = uint32_t(parent - shapes.begin());
    const auto edit = r.get<const ShapeTarget>(state::Document);
    const bool clear = a.Remove && edit.Mesh == a.Mesh && (edit.Id == id || (!a.Parent && child(edit.Id) != parent->Inbetweens.end()));
    const auto node = nodes::AppendNode(r, a.Mesh, graph::KindOf<graph::DefineShape>);
    if (node == state::Null) return;
    r.replace<graph::DefineShape>(node, id, a.Parent, AttributeNameOf(name), a.Weight, a.Remove);
    if (clear) r.replace<ShapeTarget>(state::Document);
    r.emplace_or_replace<MeshLayoutDirty>(a.Mesh);
    if (a.Id && !a.Remove) return;
    if (const auto *layout = r.try_get<const MeshSourceLayout>(a.Mesh); layout && !layout->MorphTangentDeltas.empty() && record->MorphTargetCount) {
        r.patch<MeshSourceLayout>(a.Mesh, [&](auto &data) {
            auto &values = data.MorphTangentDeltas;
            const auto count = values.size() / record->MorphTargetCount;
            if (a.Remove) {
                std::vector<uint32_t> layers;
                parent->EachLayer([&](const auto &l) { if (!a.Parent || l.Id == id) layers.push_back(l.Layer); });
                std::ranges::sort(layers, std::greater{});
                for (auto l : layers) values.erase(values.begin() + count * l, values.begin() + count * (l + 1));
            } else {
                const auto start = values.size();
                values.resize(start + count);
                if (a.Parent) parent->Resolve(a.Weight, [&](auto l, float w) {
                    for (size_t i = 0; i < count; ++i) values[start + i] += values[l * count + i] * w;
                });
            }
        });
    }
    if (a.Parent) return;
    auto &arena = r.Resources.get<GpuBuffers>().MorphWeightBuffer;
    std::vector<state::Entity> users;
    for (const auto [e, geometry] : r.view<const ObjectGeometry>(state::Documents).each())
        if (geometry.Entity == a.Mesh) users.push_back(e);
    arena.ReserveAdditional(users.size() * (shapes.size() + 1));
    const auto resize = [&](auto &items) {
        items.resize(shapes.size());
        if (a.Remove) items.erase(items.begin() + index);
        else items.emplace_back();
    };
    std::vector<float> weights;
    for (const auto object : users) {
        if (a.Remove && shapes.size() == 1) r.remove<MorphWeightRange>(object);
        else {
            auto &binding = r.get_or_emplace<MorphWeightRange>(object);
            if (binding.Weights.Count) weights.assign_range(arena.Get(binding.Weights));
            else weights = record->DefaultMorphWeights;
            resize(weights);
            if (!binding.Channels.empty()) resize(binding.Channels);
            arena.Update(binding.Weights, weights);
            r.patch<MorphWeightRange>(object);
        }
        ::animation::ResizeWeightChannels(r, object, a.Remove ? std::optional{index} : std::nullopt);
    }
}

void ForEachKeyOwner(const state::Registry &r, const Target &target, auto &&fn) {
    if (r.get<const Interaction>(state::Document).Mode == InteractionMode::Pose) {
        ForEachTarget(target, [&] { return FindActiveBone(r); }, [&](auto &&visit) { for (auto e : r.view<const BoneSelection>()) visit(e); }, fn);
    } else {
        ForEachTarget(target, [&] { return FindActiveEntity(r); }, [&](auto &&visit) { ForEachSelectedWith<Transform>(r, visit); }, fn);
    }
}

std::vector<KeyTarget> Targets(const state::Registry &r, const KeyScope &keys) {
    std::vector<KeyTarget> targets;
    ForEachKeyOwner(r, keys.Target, [&](state::Entity e) {
        if (keys.Channel) targets.emplace_back(e, *keys.Channel);
        else {
            if (auto *stack = r.try_get<const TransformStack>(e))
                for (auto &op : stack->Values) targets.emplace_back(e, OpTarget(op));
            for (const auto &target : ::animation::TransformTargets(r, e)) targets.emplace_back(e, target);
        }
    });
    return targets;
}

} // namespace

void Apply(state::Registry &r, const Action &action) {
    std::visit(
        overloaded{
            [&](const InsertKey &a) { ::animation::InsertKeys(r, Targets(r, a.Keys), ::animation::CurrentSeconds(r)); },
            [&](const DeleteKey &a) {
                const double seconds = a.Seconds.value_or(::animation::CurrentSeconds(r));
                ForEachKeyOwner(r, a.Keys.Target, [&](auto e) { ::animation::DeleteKeys(r, e, a.Keys.Channel, seconds); });
            },
            [&](const EditValueClips &a) { Apply(r, a); },
            [&](const EditCurve &a) {
                const auto &[owner, target, index, knot, settings] = *a.Edit;
                auto *clips = r.try_edit<AnimationClips>(owner);
                auto *clip = clips ? clips->Find(r.get<const Animations>(state::Document).Active) : nullptr;
                auto *ch = clip ? clip->Find(target) : nullptr;
                if (!ch || target.Count != 1 || target.Held() || ch->Interp == AnimationInterpolation::CubicSpline) return;
                if (index && *index >= ch->Times.size()) return;
                usd::Curve curve;
                if (auto *source = ch->Curve()) curve = *source;
                else {
                    std::vector<usd::Knot> keys;
                    keys.reserve(ch->Times.size());
                    for (size_t i = 0; i < ch->Times.size(); ++i) {
                        const double value = ch->Wide() ? (*ch->Wide())[i] : ch->Values()[i];
                        // USD holds the preceding sample until a block starts.
                        const bool held = ch->Interp == AnimationInterpolation::Step || ch->Blocked(i + 1);
                        keys.push_back({.Time = ch->Times[i], .Value = value, .Interpolation = ch->Blocked(i) ? 0 : (held ? 1 : 2)});
                    }
                    curve = usd::MakeCurve(keys);
                }
                if (settings) curve = usd::ChangeSettings(curve, *settings);
                if (knot) curve = usd::ChangeKnot(curve, index ? std::optional{ch->Times[*index]} : std::nullopt, &*knot);
                ch->SetCurve(std::move(curve));
                r.patch<AnimationClips>(owner);
            },
            [&](const EditShape &a) { ChangeShape(r, a); },
            [&](const SetWeight &a) {
                if (!std::isfinite(a.Value)) return;
                const auto *w = r.try_get<const MorphWeightRange>(a.Object);
                if (!w || a.Index >= w->Weights.Count) return;
                r.Resources.get<GpuBuffers>().MorphWeightBuffer.GetMutable(w->Weights)[a.Index] = a.Value;
                r.Resources.get<RenderChanges>().MorphWeights.emplace(a.Object);
            },
            [&](const SculptShape &a) {
                const auto *record = TryRecordOf(r, a.Mesh);
                if (!record || (a.Id && !FindLayer(record->Shapes, a.Id))) return;
                if (a.Id && r.get<const Interaction>(state::Document).Mode != InteractionMode::Edit && !SetInteractionMode(r, InteractionMode::Edit)) return;
                const auto prev = r.get<const ShapeTarget>(state::Document);
                if (r.valid(prev.Mesh)) r.emplace_or_replace<MeshLayoutDirty>(prev.Mesh);
                r.replace<ShapeTarget>(state::Document, a.Id ? a.Mesh : state::Null, a.Id);
                r.emplace_or_replace<MeshLayoutDirty>(a.Mesh);
            },
            [&](RecordChanged) { ::animation::RecordChanged(r, ::animation::CurrentSeconds(r)); },
            [&](const AddAnimation &a) {
                r.patch<Animations>(state::Document, [&](auto &animations) {
                    animations.Names.emplace_back(a.Name);
                    animations.Active = uint32_t(animations.Names.size() - 1);
                });
            },
            [&](const RenameAnimation &a) {
                r.patch<Animations>(state::Document, [&](auto &animations) {
                    if (a.Index < animations.Names.size()) animations.Names[a.Index] = a.Name;
                });
            },
            [&](const SelectAnimation &a) {
                const auto &animations = r.get<const Animations>(state::Document);
                if (a.Index >= animations.Names.size()) return;
                if (a.Index != animations.Active) ::animation::RestoreRest(r, animations.Active, a.Index);
                r.patch<Animations>(state::Document, [&](auto &animations) { animations.Active = a.Index; });
                ::animation::EndTimelineAt(r, ::animation::LastKeySeconds(r, a.Index));
                JumpToStartFrame(r);
            },
            [&](const ApplyMotion &a) {
                const auto *object = r.valid(a.Armature) ? r.try_get<const ArmatureObject>(a.Armature) : nullptr;
                const auto *armature = object ? r.try_get<const Armature>(object->Entity) : nullptr;
                if (!armature || object->BoneEntities.size() != armature->Bones.size()) return Fail(r, "A motion applies to an armature");
                const auto motion = gltf::ReadMotion(project::ResolveAsset(r, a.Path));
                if (!motion) return Fail(r, "The motion does not read");
                const size_t keys = motion->Times.size(), joints = motion->Rotations.size() / (keys * 4u);
                if (a.SkinSlot >= armature->JointOrderToBoneIndex.size() || armature->JointOrderToBoneIndex[a.SkinSlot].size() != joints) return Fail(r, "The motion's joints are not the skin's");
                const auto index = uint32_t(r.get_or_emplace<Animations>(state::Document).Names.size());
                std::vector<std::pair<state::Entity, AnimationChannel>> channels;
                const auto add = [&](state::Entity bone, ChannelTarget target, std::vector<float> values) {
                    std::vector<float> rest(target.Count);
                    ::animation::ReadField(r, bone, target, rest);
                    channels.emplace_back(bone, AnimationChannel{.Target = target, .Times = {motion->Times.begin(), motion->Times.end()}, .Keys = std::move(values), .Rest = std::move(rest)});
                };
                for (size_t joint = 0u; joint < joints; ++joint) {
                    const auto b = armature->JointOrderToBoneIndex[a.SkinSlot][joint];
                    if (b == InvalidBoneIndex) continue;
                    const auto &bone = armature->Bones[b];
                    // Joints rotate in the rig's axes and bones in their rest axes, so conjugate each key by the bone's rest world rotation.
                    const quat rest_world = Normalize(ToQuat(ToMat3(bone.RestWorld)));
                    std::vector<float> rotations(keys * 4u);
                    for (size_t key = 0u; key < keys; ++key) {
                        const float *q = &motion->Rotations[(joint * keys + key) * 4u];
                        StoreQuat(&rotations[key * 4u], Normalize(Conjugate(rest_world) * quat{q[3], q[0], q[1], q[2]} * rest_world));
                    }
                    add(object->BoneEntities[b], ::animation::Target<&BoneDelta::Value, &Transform::R>(), std::move(rotations));
                    if (joint != motion->RootJoint || motion->Root.size() != keys * 3u || bone.ParentIndex != InvalidBoneIndex) continue;
                    // Convert the root's position in the rig's axes to a delta from the bone's rest in the rest's axes.
                    add(object->BoneEntities[b], ::animation::Target<&BoneDelta::Value, &Transform::P>(), motion->Root);
                    ConvertBoneChannel(channels.back().second, bone.RestLocal, true);
                }
                if (channels.empty()) return Fail(r, "The motion has no joint of the armature");
                ::animation::InstallImportedChannels(r, index, channels);
                // The install edits existing clips without publishing an update.
                for (const auto &[bone, _] : channels) r.patch<AnimationClips>(bone);
                r.patch<Animations>(state::Document, [&](auto &animations) { animations.Names.emplace_back(a.Name && !a.Name->empty() ? *a.Name : "Motion"); });
                Apply(r, Action{SelectAnimation{index}});
            },
        },
        action
    );
}
} // namespace action::animation
