#include "usd/ValueClips.h"
#include "action/Animation.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "animation/Fields.h"
#include "graph/GeometryCache.h"
#include "project/Assets.h"
#include "render/ObjectGeometry.h"
#include "scene/Entity.h"
#include "scene/SceneGraph.h"
#include "timeline/Timeline.h"
#include "usd/SceneImport.h"
#include "usd/VolumeLayer.h"

#include <zpp_bits.h>

namespace usd {
namespace {
using state::Entity;
using state::Null;

void Reference(const state::Registry &r, ClipSets &sets, const ValueClips *prior = nullptr) {
    for (auto &&[i, set] : std::views::enumerate(sets)) {
        // Retiming leaves the stored project references untouched, even for a long sequence.
        if (prior && size_t(i) < prior->Sets.size() && set.Files == prior->Sets[i].Files && set.Manifest == prior->Sets[i].Manifest) continue;
        set.ForEachAsset([&](auto &file) { file = project::AssetReference(r, file).string(); });
    }
}

uint64_t Stamp(const auto &...values) {
    std::vector<std::byte> bytes;
    zpp::bits::out{bytes}(values...).or_throw();
    return store::HashBytes(bytes).A;
}
uint64_t Stamp(const AnimationChannel &ch) {
    const auto keys = [&](const auto &v) { return Stamp(ch.Times, ch.Blocks, ch.Interp, v); };
    if (auto *curve = ch.Curve()) return keys(EncodeCurve(*curve));
    if (auto *wide = ch.Wide()) return keys(*wide);
    return ch.Target.Discrete() ? keys(ch.Choices()) : keys(ch.Values());
}

Entity TrackOwner(const state::Registry &r, Entity e, const ChannelTarget &target) {
    if (!r.valid(e)) return Null;
    if (target.Component == state::Key<CameraPlanes>() || target.Component == state::Key<PosedLocal>() || target.Component == state::Key<Visibility>() || ::animation::FieldData(r, e, target)) return e;
    if (auto mesh = GetMeshEntity(r, e); mesh != Null)
        for (auto node : graph::NodesOf(r, mesh))
            if (::animation::FieldData(r, node, target)) return node;
    return Null;
}

// A cache can inherit multiple sets. Keep shared schedules on the contributing objects.
std::vector<Entity> Owners(const state::Registry &r, Entity e, const std::string &file) {
    std::vector<Entity> owners;
    for (; e != Null; e = ParentOrNull(r, e))
        if (const auto *b = r.try_get<const ValueClips>(e); b && b->File == file) owners.push_back(e);
    return owners;
}

std::optional<uint64_t> CurrentStamp(const state::Registry &r, Entity target, uint32_t animation, const ChannelTarget &field) {
    if (field.Component == state::Key<CameraPlanes>()) {
        if (const auto *p = r.try_get<const CameraPlanes>(target)) return Stamp(p->Default, p->Keys);
    } else if (const auto *clips = r.try_get<const AnimationClips>(target)) {
        if (const auto *clip = clips->Find(animation))
            if (const auto *ch = clip->Find(field)) return Stamp(*ch);
    }
    return {};
}
} // namespace

Entity UnchangedTrackOwner(const state::Registry &r, uint32_t animation, const ValueClips::Track &track) {
    const auto target = TrackOwner(r, track.Object, track.Target);
    return target != Null && CurrentStamp(r, target, animation, track.Target) == track.Hash ? target : Null;
}

ClipSets ResolveClips(const state::Registry &r, ClipSets sets) {
    for (auto &set : sets) set.ForEachAsset([&](auto &file) { file = project::ResolveAsset(r, file).string(); });
    return sets;
}

namespace {
// KeyChannels has already installed the channels on import. Retiming supplies new
// channels from the composed nodes, keeping any local keys stronger than the clip.
void BindTracks(state::Registry &r, ValueClips &binding, Scene &scene, std::span<const Entity> objects, bool retime) {
    for (auto &[suffix, property] : binding.Fields) {
        auto &tracks = property.Tracks;
        const auto [first, last] = scene.ClipTracks.equal_range(binding.Prim + suffix);
        for (const auto &[_, source] : std::ranges::subrange(first, last)) {
            const auto [index, field] = source;
            const auto e = objects[index];
            auto &node = scene.Nodes[index];
            if (std::ranges::any_of(tracks, [&](const auto &t) { return t.Object == e && t.Target == field; })) continue;
            const auto target = TrackOwner(r, e, field);
            if (target == Null) continue;
            if (auto hash = CurrentStamp(r, target, binding.Animation, field)) {
                tracks.push_back({e, field, retime ? 0 : *hash});
            } else if (!retime) continue;
            else if (field.Component == state::Key<CameraPlanes>()) {
                if (!r.all_of<CameraOptics>(e)) continue;
                auto &planes = *std::get<SceneCamera>(node.Content).Planes;
                tracks.push_back({e, field, Stamp(planes.Default, planes.Keys)});
                r.store<CameraPlanes>(e, std::move(planes));
            } else {
                auto *shape = std::get_if<Shape>(&node.Content);
                auto &channels = shape && e != target ? shape->Tracks : node.Tracks;
                auto ch = std::ranges::find(channels, field, &AnimationChannel::Target);
                if (ch == channels.end()) continue;
                if (field.Component == state::Key<PosedLocal>() && node.Local.Stack && !r.all_of<TransformStack>(e))
                    r.emplace<TransformStack>(e, *node.Local.Stack);
                if (r.get<const Animations>(state::Document).Names.empty())
                    r.patch<Animations>(state::Document, [&](auto &animations) { animations.Names.push_back(binding.Sets.front().Name); });
                tracks.push_back({e, field, Stamp(*ch)});
                r.get_or_emplace<AnimationClips>(target).Ensure(binding.Animation).Channels.push_back(std::move(*ch));
                r.patch<AnimationClips>(target);
            }
        }
    }
}
} // namespace

void ImportValueClips(state::Registry &r, Scene &scene, std::span<const Entity> objects, const std::filesystem::path &file, std::span<const VariantChoice> choices) {
    const auto asset = project::AssetReference(r, file).string();
    // A transform clip on the same object must not take ownership of a keyed mesh.
    std::unordered_map<std::string_view, Entity> cached;
    graph::ForEachCacheSource(scene, [&](size_t i, const auto &src) {
        if (src.Samples.HasClips && objects[i] != Null) cached.emplace(src.Samples.Prim, objects[i]);
    });
    for (auto &[index, binding] : scene.Clips) {
        const auto owner = objects[index];
        if (owner == Null) continue;
        binding.File = asset;
        binding.Choices.assign_range(choices);
        Reference(r, binding.Sets);
        BindTracks(r, binding, scene, objects, false);
        r.emplace_or_replace<ValueClips>(owner, std::move(binding));
    }
    if (cached.empty()) return;
    for (const auto [node, link] : r.view<const graph::CacheLink>().each()) {
        if (link.File != asset) continue;
        auto obj = cached.find(link.Prim);
        if (obj == cached.end()) continue;
        auto owners = Owners(r, obj->second, asset);
        if (!owners.empty() && (link.ClipOwners.empty() || !r.valid(link.ClipOwners.front())))
            r.patch<graph::CacheLink>(node, [&](auto &l) { l.ClipOwners = std::move(owners); });
    }
}

std::optional<Stage> OpenClips(const state::Registry &r, const std::filesystem::path &file, std::span<const VariantChoice> choices, std::span<const Entity> owners, bool reload, const ValueClips *edit) {
    std::optional<Stage> stage;
    if (!file.empty()) stage = OpenAsset(file, r.get<const TimelineRange>(state::Document).Fps, choices);
    const auto apply = [&](const ValueClips &b) {
        auto sets = ResolveClips(r, b.Sets);
        if (file.empty() && !stage && !sets.empty()) stage = ClipStage(sets, b.Prim, b.Rate);
        return stage && SetClips(*stage, b.Prim, sets);
    };
    if (edit && !apply(*edit)) return {};
    for (auto owner : owners) {
        const auto *clips = r.try_get<const ValueClips>(owner);
        if (clips && !apply(*clips)) return {};
    }
    if (stage && reload && !Reload(*stage)) return {};
    return stage;
}

void Edit(state::Registry &r, const action::animation::EditValueClips &action) {
    using namespace graph;
    using action::Fail;
    const auto owner = action.Owner;
    if (!r.valid(owner)) return Fail(r, "Choose an object for the clip set");
    const auto *old = r.try_get<const ValueClips>(owner);
    std::map<std::string, std::vector<Entity>> prior;
    if (old)
        for (const auto [node, link] : r.view<const CacheLink>().each())
            if (std::ranges::contains(link.ClipOwners, owner)) prior[link.Prim].push_back(node);
    // Sample every disconnected cache before changing the stage or any of its channels.
    const auto detach = [&]() -> std::expected<void, std::string> {
        std::vector<Entity> freeze, keep;
        for (const auto &[_, nodes] : prior)
            for (auto node : nodes)
                (r.get<const CacheLink>(node).ClipOwners.size() == 1 ? freeze : keep).push_back(node);
        if (auto result = MakeCachesStatic(r, freeze); !result) return result;
        for (auto node : keep) r.patch<CacheLink>(node, [&](auto &link) { std::erase(link.ClipOwners, owner); });
        return {};
    };
    if (action.Sets.empty()) {
        if (auto result = detach(); !result) return Fail(r, result.error());
        r.remove<ValueClips>(owner);
        return;
    }
    ValueClips binding = old ? ValueClips{.File = old->File, .Prim = old->Prim, .Choices = old->Choices, .Origin = old->Origin, .Rate = old->Rate, .Animation = old->Animation} :
                               ValueClips{.Rate = r.get<const TimelineRange>(state::Document).Fps, .Animation = r.get<const Animations>(state::Document).Active};
    binding.Sets = action.Sets;
    Reference(r, binding.Sets, old);
    std::set<std::string_view> names;
    for (auto &set : binding.Sets) {
        if (set.Name.empty() || !names.insert(set.Name).second) return Fail(r, "Each clip set needs a unique name");
        if (set.Files.empty()) return Fail(r, "Choose a clip source");
        if (set.Prim.empty() || set.Active.empty()) {
            const auto first = Open(project::ResolveAsset(r, set.Files.front()));
            if (!first) return Fail(r, "Cannot read " + set.Files.front());
            if (set.Prim.empty()) {
                if (auto root = DefaultPrim(*first)) set.Prim = Path(*root);
                else if (auto roots = Children(Root(*first)); !roots.empty()) set.Prim = Path(roots.front());
            }
            if (set.Active.empty()) {
                const auto t = TimeOf(*first);
                set.Active.push_back({binding.Origin, 0});
                set.Times.push_back({binding.Origin, t.Start});
                if (t.End > t.Start) set.Times.push_back({binding.Origin + (t.End - t.Start) * binding.Rate / t.TimeCodesPerSecond, t.End});
            }
        }
    }
    if (binding.Prim.empty()) binding.Prim = binding.Sets.front().Prim;
    const auto file = project::ResolveAsset(r, binding.File);
    auto ancestors = binding.File.empty() ? std::vector<Entity>{} : Owners(r, ParentOrNull(r, owner), binding.File);
    auto stage = OpenClips(r, file, binding.Choices, ancestors, action.Reload, &binding);
    if (!stage) return Fail(r, "Cannot compose the clip set. Check its sources, prim path, switch times and timing points.");
    auto scene = ReadScene(*stage, binding.Prim, binding.Origin);
    if (!scene) return Fail(r, scene.error());
    auto source = std::ranges::find_if(scene->Clips, [&](const auto &entry) { return entry.second.Prim == binding.Prim; });
    if (source == scene->Clips.end() || source->second.Fields.empty()) return Fail(r, "No clip animation resolves on this prim. Check the source prim and stronger local values.");
    binding.Fields = std::move(source->second.Fields);
    binding.Converted = source->second.Converted;
    const auto objects = MatchObjects(r, *scene, owner, binding.Prim).second;
    struct CacheUpdate {
        Entity Mesh, Node;
        CacheSource Source;
    };
    std::vector<CacheUpdate> links;
    ForEachCacheSource(*scene, [&](size_t i, const CacheSource &src) {
        if (objects[i] == Null || src.Samples.Prim.empty()) return;
        if (auto group = prior.extract(src.Samples.Prim)) {
            for (auto node : group.mapped()) links.emplace_back(Null, node, src);
        } else if (src.Mesh && src.Samples.HasClips) {
            if (auto mesh = GetMeshEntity(r, objects[i]); mesh != Null) links.emplace_back(mesh, Null, src);
        }
    });
    CacheLink cache;
    if (!links.empty()) {
        cache.Revision = CacheRevision(r, *stage, *scene);
        if (auto status = CheckCache(r, cache); !status) return Fail(r, status.error());
    }
    if (auto result = detach(); !result) return Fail(r, result.error());
    for (auto &[mesh, node, src] : links) {
        const auto refresh = [&](CacheLink &link) {
            link.Refresh(src, scene->Animation.Time);
            link.Revision = cache.Revision;
        };
        if (node != Null) r.patch<CacheLink>(node, refresh);
        else {
            node = CreateNode(r, KindOf<GeometryCache>);
            AddToGraph(r, mesh, {node, KindOf<GeometryCache>}, {});
            action::nodes::Apply(r, action::nodes::Action{action::nodes::SetDisplay{mesh, node}});
            CacheLink link{.File = binding.File, .Prim = src.Samples.Prim, .Choices = binding.Choices, .ClipOwners = {owner}};
            link.ClipOwners.append_range(ancestors);
            refresh(link);
            r.emplace<CacheLink>(node, std::move(link));
        }
    }
    // Keep local key edits, including a deleted channel, across later schedule edits.
    if (old)
        for (const auto &[path, property] : old->Fields)
            for (const auto &track : property.Tracks) {
                if (auto target = UnchangedTrackOwner(r, binding.Animation, track); target == Null) {
                    if (auto it = binding.Fields.find(path); it != binding.Fields.end()) it->second.Tracks.push_back(track);
                } else if (track.Target.Component == state::Key<CameraPlanes>()) r.remove<CameraPlanes>(track.Object);
                else r.patch<AnimationClips>(target, [&](auto &v) {
                    std::erase_if(v.Find(binding.Animation)->Channels, [&](const auto &c) { return c.Target == track.Target; });
                });
            }
    BindTracks(r, binding, *scene, objects, true);
    r.emplace_or_replace<ValueClips>(owner, std::move(binding));
}
} // namespace usd

void action::animation::Apply(state::Registry &r, const EditValueClips &action) { usd::Edit(r, action); }
