#include "action/Animation.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "animation/MorphWeights.h"
#include "gltf/GltfScene.h"
#include "graph/AudioGraphs.h"
#include "graph/Graph.h"
#include "graph/ModelResults.h"
#include "mesh/MeshStore.h"
#include "render/GpuBuffers.h"
#include "render/GpuSceneState.h"
#include "render/ObjectGeometry.h"
#include "render/RenderChanges.h"
#include "viewport/ViewportOps.h"

#include "action/ScopeResolve.h"
#include "animation/Clips.h"
#include "animation/Fields.h"
#include "animation/Keying.h"
#include "armature/Armature.h"
#include "armature/ArmatureComponents.h"
#include "ml/Models.h"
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
    const bool pose = r.get<const Interaction>(state::Document).Mode == InteractionMode::Pose;
    // Viewport shortcuts key visible selection. Explicit inspector targets stay editable when hidden.
    ForEachTarget(target, [&] { return pose ? FindActiveBone(r) : FindActiveEntity(r); }, [&](auto &&visit) {
        if (pose) {
            for (auto e : r.view<const BoneSelection>())
                if (VisibleInViewport(r, e)) visit(e);
        } else {
            for (auto e : SelectedIn(r, true))
                if (r.all_of<Transform>(e)) visit(e);
        } }, fn);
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

struct Track {
    state::Entity Owner;
    ChannelTarget Target;
    std::vector<float> Keys;
};
void AddTracks(state::Registry &r, const std::unique_ptr<std::string> &name, const char *default_name, float rate, std::vector<Track> tracks) {
    std::vector<std::pair<state::Entity, AnimationChannel>> channels;
    for (auto &[owner, target, keys] : tracks) {
        auto &channel = channels.emplace_back(owner, AnimationChannel{.Target = target, .Rest = std::vector<float>(target.Count)}).second;
        for (size_t key = 0u; key < keys.size() / target.Count; ++key) channel.Times.push_back(double(key) / rate);
        channel.Keys = std::move(keys);
        ::animation::ReadRest(r, owner, target, channel.Rest);
    }
    const auto index = uint32_t(r.get_or_emplace<Animations>(state::Document).Names.size());
    ::animation::InstallImportedChannels(r, index, channels);
    // The install edits existing clips without publishing an update.
    for (const auto &[owner, _] : channels) r.patch<AnimationClips>(owner);
    r.patch<Animations>(state::Document, [&](auto &animations) { animations.Names.emplace_back(name && !name->empty() ? *name : default_name); });
    Apply(r, Action{SelectAnimation{index}});
}

std::string LettersOf(std::string_view name) {
    std::string letters;
    for (const auto c : name) {
        if (std::isalnum(static_cast<unsigned char>(c))) letters += char(std::tolower(static_cast<unsigned char>(c)));
    }
    return letters;
}
} // namespace

std::vector<std::pair<uint32_t, uint32_t>> FaceTargets(const state::Registry &r, state::Entity object) {
    static const auto shapes = [] {
        std::map<std::string, uint32_t> found;
        for (uint32_t shape = 0u; shape < ml::FaceShapes.size(); ++shape) {
            const auto name = LettersOf(ml::FaceShapes[shape]);
            found.emplace(name, shape);
            for (const std::string_view side : {"left", "right"}) {
                if (name.ends_with(side)) found.emplace(name.substr(0u, name.size() - side.size() + 1u), shape);
            }
        }
        return found;
    }();
    const auto shape_of = [&](std::string_view name) {
        for (;;) {
            const auto found = shapes.find(LettersOf(name));
            const auto end = name.find_first_of(".:|");
            if (found != shapes.end() || end == std::string_view::npos) return found;
            name.remove_prefix(end + 1u);
        }
    };
    const auto *weights = r.valid(object) ? r.try_get<const MorphWeightRange>(object) : nullptr;
    const auto *geometry = weights ? r.try_get<const ObjectGeometry>(object) : nullptr;
    const auto *record = geometry ? TryRecordOf(r, geometry->Entity) : nullptr;
    std::vector<std::pair<uint32_t, uint32_t>> targets;
    for (uint32_t target = 0u; record && target < std::min<size_t>(record->Shapes.size(), weights->Weights.Count); ++target) {
        const bool renamed = target < weights->Channels.size() && !weights->Channels[target].empty();
        const auto shape = shape_of(renamed ? weights->Channels[target] : record->Shapes[target].Primary.Name);
        if (shape != shapes.end()) targets.emplace_back(shape->second, target);
    }
    return targets;
}

void Apply(state::Registry &r, const Action &action) {
    const auto face = [&](const ml::FaceStyle &style, const auto &source, std::string name) {
        if (!graph::RequestFace(r, SelectedIn(r), graph::HeardSoundOf(r, source), style, std::move(name))) Fail(r, "The face animation did not start. The sound may be empty or unreadable, or the objects may have changed.");
    };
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
                const auto &animations = r.get<const Animations>(state::Document);
                ::animation::RestoreRest(r, animations.Active, uint32_t(animations.Names.size()));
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
            [&](const RequestMotion &a) {
                if (!graph::RequestMotion(r, FindActiveEntity(r), a.Prompt, a.Seconds, a.Seed)) Fail(r, "The motion could not start. Check the armature and prompt.");
            },
            [&](const RequestFace &a) { face(a.Style, a.Clip, graph::ClipOutputName(r, a.Clip)); },
            [&](const RequestFaceFile &a) { face(a.Style, a.File, a.File.stem().string()); },
            [&](const RequestVideoMotion &a) {
                if (!graph::RequestVideoMotion(r, FindActiveEntity(r), a.File, a.Motion)) Fail(r, "The animation did not start. The video may be empty or unreadable, or the armature may have changed.");
            },
            [&](const ApplyMotion &a) {
                const auto *object = r.valid(a.Armature) ? r.try_get<const ArmatureObject>(a.Armature) : nullptr;
                const auto *armature = object ? r.try_get<const Armature>(object->Entity) : nullptr;
                if (!armature || object->BoneEntities.size() != armature->Bones.size()) return Fail(r, "A motion applies to an armature");
                const auto motion = ml::ReadMotion(project::ResolveAsset(r, a.Path));
                if (!motion) return Fail(r, "The motion does not read");
                if (std::ranges::any_of(motion->Bones, [&](uint32_t bone) { return bone >= armature->Bones.size(); })) return Fail(r, "The motion's bones are not the armature's");
                const size_t values = motion->Positions.size() / 3u * 4u;
                std::vector<Track> tracks;
                for (size_t b = 0u; b < motion->Bones.size(); ++b) {
                    tracks.emplace_back(object->BoneEntities[motion->Bones[b]], ::animation::Target<&BoneDelta::Value, &Transform::R>(), std::vector<float>{std::from_range, std::span{motion->Rotations}.subspan(b * values, values)});
                }
                tracks.emplace_back(object->BoneEntities[motion->Bones[0]], ::animation::Target<&BoneDelta::Value, &Transform::P>(), motion->Positions);
                AddTracks(r, a.Name, "Motion", ml::MotionRate, std::move(tracks));
            },
            [&](const ApplyFace &a) {
                const auto weights = ml::ReadFace(project::ResolveAsset(r, a.Path));
                if (weights.empty()) return Fail(r, "The face animation does not read");
                std::vector<Track> tracks;
                for (const auto object : a.Objects ? *a.Objects : std::vector<state::Entity>{}) {
                    for (const auto [shape, target] : FaceTargets(r, object)) {
                        tracks.emplace_back(object, WeightTarget(target), std::vector<float>{std::from_range, weights | std::views::drop(shape) | std::views::stride(ml::FaceShapes.size())});
                    }
                }
                if (tracks.empty()) return Fail(r, "A face animation applies to morph targets with the names of ARKit's blend shapes");
                AddTracks(r, a.Name, "Face", ml::FaceRate, std::move(tracks));
            },
        },
        action
    );
}
} // namespace action::animation
