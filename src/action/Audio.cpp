#include "action/Audio.h"
#include "Variant.h"
#include "action/Errors.h"
#include "animation/AnimationData.h"
#include "animation/Keying.h"
#include "audio/AudioOutputConfig.h"
#include "audio/AudioQueries.h"
#include "audio/SoundVertices.h"
#include "editor/AudioIntegration.h"
#include "editor/AudioJobs.h"
#include "graph/AudioGraphs.h"
#include "graph/Graph.h"
#include "mesh/Mesh.h"
#include "render/ObjectGeometry.h"
#include "scene/Entity.h"
#include "state/Registry.h"
#include "viewport/InteractionComponents.h"

namespace action::audio {
namespace {
template<typename T> T Default() { return {}; }
template<> AcousticMaterial Default<AcousticMaterial>() { return materials::acoustic::All.front(); }
template<> ContactSurface Default<ContactSurface>() { return WithPreset({}, surfaces::acoustic::Default); }

template<typename T> void Patch(state::Registry &r, state::Entity e, auto edit) {
    if (r.all_of<T>(e)) r.patch<T>(e, edit);
    else {
        auto value = Default<T>();
        if constexpr (std::same_as<T, ModalSolveSettings>) value = DefaultModalSettings(r, e);
        edit(value);
        r.emplace<T>(e, std::move(value));
    }
}
} // namespace

void Apply(state::Registry &r, const Action &action) {
    const auto target = [&](state::Entity entity) { return entity == state::Null ? FindActiveEntity(r) : entity; };
    const auto choose = [&](state::Entity e, uint32_t vertex) {
        const auto mesh = GetMeshEntity(r, e);
        r.emplace_or_replace<MeshActiveVertex>(mesh, vertex);
        // Edit mode strikes the active vertex of its selection.
        if (r.get<const Interaction>(state::Document).Mode == InteractionMode::Edit && r.get<const EditMode>(state::Document).Value == Element::Vertex) r.emplace_or_replace<MeshActiveElement>(mesh, vertex);
    };
    const auto strike = [&](state::Entity e, AudioStrike hit, std::optional<double> seconds) {
        const auto point = StrikePointAt(r, e, hit.Vertex);
        auto *audio = r.Resources.find<AudioSamples>();
        if (!point || !audio) return;
        hit.Modal = point.Modal;
        if (!hit.Modal) hit.Clip = *point.Sample;
        choose(e, hit.Vertex);
        r.emplace_or_replace<VertexForce>(e, hit.Vertex, 1.f);
        if (r.get<const Animations>(state::Document).Record) {
            hit.Animation = ::animation::EnsureActiveAnimation(r);
            hit.Seconds = seconds.value_or(::animation::CurrentSeconds(r));
            auto &next = audio->NextStrikeOrder;
            if (!next) {
                next = 0;
                for (const auto &[_, prior] : r.view<const AudioStrike>().each()) *next = std::max(*next, prior.Order + 1);
            }
            hit.Order = (*next)++;
            const auto event = r.create();
            r.emplace<AudioStrike>(event, hit);
            audio->Monitored.insert(event);
            // Only an overlapping sample on this placement needs its scheduled cutoff moved.
            if (!hit.Modal && audio->Live->Schedule) {
                const auto frame = AudioFrame(hit.Seconds, audio->Current.Rate);
                audio->Live->Schedule->Visit(frame, frame + 1, [&](const SoundVoice &voice) {
                    if (voice.Vertex != InvalidOffset && voice.Entity == e) audio->Dirty = true;
                });
            }
        }
        audio->Attacks.push_back(std::move(hit));
    };
    std::visit(
        overloaded{
            [&](SetPreview a) { SetAudioPreview(r, a.Entity, a.Vertex); },
            [&](Retrigger a) {
                if (!r.all_of<graph::Clip>(a.Node)) return;
                ++r.Resources.get<AudioSamples>().Retriggers[a.Node];
                graph::InvalidateAudioGraph(r);
            },
            [&](StartModalSolve a) {
                if (!r.valid(a.Entity)) return;
                const auto *settings = r.try_get<const ModalSolveSettings>(a.Entity);
                const auto *material = r.try_get<const AcousticMaterial>(a.Entity);
                LaunchModalSolve(r, a.Entity, settings ? *settings : DefaultModalSettings(r, a.Entity), material ? *material : Default<AcousticMaterial>());
            },
            [&](CancelModalSolve a) { CancelModalSolves(r, a.Entity); },
            [&](const ApplyExciteImpact &a) {
                AudioStrike hit{a.InstanceEntity, a.Node, a.Placement, a.VertexIndex};
                const auto e = StrikeTarget(r, hit);
                if (e == state::Null || !r.all_of<ObjectGeometry>(e)) return;
                strike(e, std::move(hit), a.Seconds);
            },
            [&](ClearExciteImpacts) { r.clear<VertexForce>(); },
            [&](SetStrikeSource a) { r.patch<VertexSamples>(a.Entity, [&](auto &samples) { samples.PreferModal = a.PreferModal; }); },
            [&](const SetExciteVertex &a) {
                const auto e = target(a.Entity);
                r.remove<VertexForce>(e);
                choose(e, a.MeshVertex);
            },
            [&](const StartExcite &a) {
                const auto e = target(a.Entity);
                r.remove<VertexForce>(e);
                strike(e, {.Owner = e, .Vertex = a.Vertex}, a.Seconds);
            },
            [&](const StopExcite &a) { r.remove<VertexForce>(target(a.Entity)); },
            [&](const RemoveModalModel &a) { ::RemoveModalModel(r, target(a.Entity)); },
            [&](const EnsureModalSettings &a) {
                const auto e = target(a.Entity);
                if (!r.all_of<ModalSolveSettings>(e)) r.emplace<ModalSolveSettings>(e, DefaultModalSettings(r, e));
                if (!r.all_of<AcousticMaterial>(e)) r.emplace<AcousticMaterial>(e, Default<AcousticMaterial>());
                if (!r.all_of<ContactSurface>(e)) r.emplace<ContactSurface>(e, Default<ContactSurface>());
            },
            [&](const SetMaterialPreset &a) {
                if (const auto *material = materials::acoustic::Find(a.Name)) {
                    if (a.Striker) r.patch<Striker>(state::Document, [&](auto &s) { s.Material = *material; });
                    else r.emplace_or_replace<AcousticMaterial>(target(a.Entity), *material);
                }
            },
            [&](const SetSurfacePreset &a) {
                for (const auto &preset : surfaces::acoustic::All) {
                    if (a.Name == preset.Name) Patch<ContactSurface>(r, target(a.Entity), [&](auto &s) { s = WithPreset(std::move(s), preset); });
                }
            },
            [&]<typename C, typename F>(const PatchFields<C, F> &a) {
                assert(size_t(a.Offset) + sizeof(F) <= sizeof(C));
                Patch<C>(r, target(a.Entity), [&](C &c) { *reinterpret_cast<F *>(reinterpret_cast<std::byte *>(&c) + a.Offset) = a.Value; });
            },
            [&](const ApplyModalModel &a) { ::ApplyModalModel(r, target(a.SoundEntity), a.Path, *a.Appended); },
            [&](const EditClipRange &a) {
                if (r.all_of<graph::Clip>(a.Entity)) r.patch<graph::Clip>(a.Entity, [&](auto &clip) { clip.Range = a.Range; });
            },
            [&](const SetEmitter &a) {
                if (r.valid(a.Entity)) StoreEmitter(r, a.Entity, *a.Value);
            },
            [&](const DetachEmitter &a) {
                if (!r.valid(a.Entity) || !r.all_of<AudioEmitter>(a.Entity)) return;
                if (auto *clips = r.try_edit<AnimationClips>(a.Entity))
                    ::animation::EraseChannels(r, a.Entity, *clips, [](const auto &ch) { return ch.Target.Component == state::Key<AudioEmitter>(); });
                r.remove<AudioEmitter>(a.Entity);
            },
            [&](const EditStrike &a) {
                if (!r.all_of<AudioStrike>(a.Entity)) return;
                auto &audio = r.Resources.get<AudioSamples>();
                audio.Monitored.erase(a.Entity);
                if (r.get<const AudioStrike>(a.Entity).Modal) audio.Reposition = true;
                if (a.Seconds) r.patch<AudioStrike>(a.Entity, [&](auto &hit) { hit.Seconds = *a.Seconds; });
                else r.destroy(a.Entity);
            },
            [&](const AssignVertexSamples &a) {
                const auto entity = target(a.Entity);
                if (!r.all_of<ObjectGeometry>(entity)) return Fail(r, "The mesh object no longer exists");
                const auto mesh = TryGetMesh(r, GetMeshEntity(r, entity));
                if (!mesh || !a.Clip) return;
                for (const auto v : a.MeshVertices)
                    if (!mesh->vertices().contains({v})) return Fail(r, "A selected vertex no longer exists");
                ::AssignVertexSample(r, entity, a.MeshVertices, *a.Clip);
            },
            [&](const ActivateRealImpactMicrophone &a) { SetImpactMicrophone(r, a.TargetSoundEntity, target(a.Entity)); },
            [&](const RemoveVertexSamples &a) { ::RemoveVertexSamples(r, target(a.Entity), a.MeshVertices); },
            [&](const SetOutputDevice &a) { r.Resources.get<AudioOutputConfig>() = {a.DeviceName, a.SampleRate}; },
        },
        action
    );
}
} // namespace action::audio
