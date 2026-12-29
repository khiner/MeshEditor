#include "graph/ModelResults.h"

#include "Parallel.h"
#include "TransformMath.h"
#include "action/Animation.h"
#include "action/Emit.h"
#include "action/Errors.h"
#include "action/Nodes.h"
#include "action/Object.h"
#include "armature/Armature.h"
#include "armature/ArmatureComponents.h"
#include "graph/AudioGraphs.h"
#include "graph/Cook.h"
#include "graph/GeometryCache.h"
#include "graph/Graph.h"
#include "graph/MaterialGraphs.h"
#include "graph/OpNodes.h"
#include "image/ImageEncode.h"
#include "mesh/Mesh.h"
#include "mesh/MeshStore.h"
#include "mesh/Neighborhood.h"
#include "metal/Upscale.h"
#include "physics/PhysicsTypes.h"
#include "project/Assets.h"
#include "render/ObjectGeometry.h"
#include "scene/SceneGraph.h"
#include "state/Registry.h"
#include "timeline/Timeline.h"
#include "viewport/FrameState.h"

#include <format>
#include <ranges>

namespace graph {
namespace fs = std::filesystem;

fs::path ModelResultName(std::string_view node, std::string_view inputs, std::string_view extension) {
    const auto hash = store::HashBytes(std::as_bytes(std::span{inputs}));
    return ml::ResultsFolder() / std::format("{}.{}{}", store::Hex(hash), node, extension);
}

ModelResults::Request AnswerRequest(std::string node, std::string prompt, int32_t seed, std::vector<std::byte> picture, mtl::Extent2D size) {
    auto identity = std::format("{}\n{}", seed, prompt);
    if (!picture.empty()) identity += IdentityOf("\n", picture, std::format("\n{}x{}", size.Width, size.Height));
    return {ModelResultName(node, identity, ".txt"), [node, prompt = std::move(prompt), seed, picture = std::move(picture), size](const fs::path &file) {
                const auto answer = ml::Answer(node, prompt, seed, picture, size);
                return answer && WriteValues(file, *answer);
            }};
}

namespace {
// Playback, motion blur and restores cook on the state of the last step, whose requests stay.
bool KeepsRequests(const state::Registry &r) {
    const auto &playback = r.get<const TimelinePlayback>(state::Document);
    return r.DocumentReadOnly || playback.Playing || r.get<const PlaybackFrame>(state::Document).Value != double(playback.CurrentFrame);
}
} // namespace

std::optional<fs::path> HeldModelResult(state::Registry &r, std::span<const state::Entity> path, ModelResults::Request request, std::string_view model) {
    DropModelRequest(r, path);
    const auto name = request.Result.filename();
    if (auto held = HeldResultFile(r, path); held.filename() == name) return held;
    const auto *last = CookedOf<HeldResult>(r, path);
    if (!ml::Installed(model) || (last && last->Failed == name)) return {};
    request.Holder = NodePath{std::from_range, path};
    auto &pending = r.Resources.get<ModelResults>();
    if (KeepsRequests(r)) {
        if (std::ranges::any_of(pending.Requests, [&](const auto &made) { return made.Holder == request.Holder && made.Result == request.Result; })) return fs::path{};
        pending.Missed = true;
        pending.Lost.insert(request.Holder);
    } else pending.Requests.push_back(std::move(request));
    return fs::path{};
}
std::optional<ResultGeometry> TakeResultGeometry(state::Registry &r, const fs::path &held) {
    auto taken = r.Resources.get<ModelResults>().Posted.extract(held);
    return taken ? std::optional{std::move(taken.mapped())} : std::nullopt;
}
void DropModelRequest(state::Registry &r, std::span<const state::Entity> path) {
    if (!KeepsRequests(r)) std::erase_if(r.Resources.get<ModelResults>().Requests, [&](const auto &request) { return !request.Post && std::ranges::equal(request.Holder, path); });
}
fs::path HeldResultFile(const state::Registry &r, std::span<const state::Entity> path) {
    const auto *held = CookedOf<HeldResult>(r, path);
    return held && !held->Path.empty() ? project::ResolveAsset(r, held->Path) : fs::path{};
}

std::vector<float> PositionsOf(const Mesh &mesh) {
    const auto points = VertexPositions(mesh.GetStore(), mesh.GetStoreId(), HandleList(mesh.vertices()));
    const std::span floats{reinterpret_cast<const float *>(points.data()), points.size() * 3u}; // A vec3 is three packed floats.
    return {floats.begin(), floats.end()};
}
void TransformPositions(const Affine &transform, std::span<float> positions) {
    for (auto &point : std::span{reinterpret_cast<vec3 *>(positions.data()), positions.size() / 3u}) point = TransformPoint(transform, point);
}
ml::FacedMesh FacedMeshOf(const Mesh &mesh, bool uvs) {
    const auto &connectivity = mesh.GetConnectivity();
    const auto &store = mesh.GetStore();
    const auto corners = store.GetHandleValues(mesh.GetStoreId(), MeshStore::ElementDomain::Halfedge, store.Arenas().FaceCorners);
    const auto attribute = uvs ? store.FindTexcoords(mesh.GetStoreId(), UvSetName(0)) : InvalidOffset;
    const auto coordinates = attribute != InvalidOffset ? store.AttributeView<vec2>(attribute) : NamedAttributeView<vec2>{};
    ml::FacedMesh faced{.Positions = PositionsOf(mesh)};
    for (const auto f : mesh.faces()) {
        const auto range = connectivity.FaceRange(*f);
        faced.Sizes.push_back(range.y - range.x);
        for (uint32_t h = range.x; h < range.y; ++h) {
            faced.Corners.push_back(mesh.VertexOrdinal(Mesh::VH{corners[h]}));
            if (attribute == InvalidOffset) continue;
            const auto uv = coordinates[h];
            faced.Uvs.insert(faced.Uvs.end(), {uv.x, 1.f - uv.y});
        }
    }
    return faced;
}

namespace {
std::optional<Mesh> FacedMeshObject(const state::Registry &r, state::Entity object) {
    const auto mesh = action::object::GraphMeshOf(r, object);
    const auto drawn = mesh != state::Null ? TryGetMesh(r, mesh) : std::nullopt;
    return drawn && drawn->FaceCount() > 0u ? drawn : std::nullopt;
}
// Choosing a command again computes a result that failed.
bool RequestCommand(state::Registry &r, ModelResults::Request request) {
    auto &results = r.Resources.get<ModelResults>();
    std::erase(results.Failed, request.Result);
    results.Requests.push_back(std::move(request));
    return true;
}
std::span<const ArmatureBone> BonesOf(const state::Registry &r, state::Entity armature) {
    const auto *object = r.valid(armature) && !state::IsDerived(armature) ? r.try_get<const ArmatureObject>(armature) : nullptr;
    const auto *held = object ? r.try_get<const Armature>(object->Entity) : nullptr;
    return held ? std::span{held->Bones} : std::span<const ArmatureBone>{};
}
// -1 for a root
int32_t ParentOf(const ArmatureBone &bone) { return bone.ParentIndex == InvalidBoneIndex ? -1 : int32_t(bone.ParentIndex); }
state::Entity ArmatureOf(const state::Registry &r, state::Entity object) {
    const auto *modifier = r.valid(object) ? r.try_get<const ArmatureModifier>(object) : nullptr;
    return modifier ? modifier->ArmatureObjectEntity : object;
}
} // namespace

bool CanRig(const state::Registry &r, state::Entity object) { return FacedMeshObject(r, object) && !r.all_of<ArmatureModifier>(object) && ml::Installed("mesh2rig"); }
bool CanSkin(const state::Registry &r, state::Entity object, state::Entity armature) { return !BonesOf(r, armature).empty() && CanRig(r, object); }
bool CanPaint(const state::Registry &r, state::Entity object) { return FacedMeshObject(r, object) && ml::Installed("image2mesh"); }

bool RequestRig(state::Registry &r, state::Entity object, state::Entity armature) {
    const bool skins = armature != state::Null;
    if (!(skins ? CanSkin(r, object, armature) : CanRig(r, object))) return false;
    auto mesh = FacedMeshOf(*FacedMeshObject(r, object));
    Affine bind;
    std::vector<int32_t> parents;
    std::vector<float> joints;
    if (skins) {
        const auto owned = r.view<const BodyPoseCache>() | std::ranges::to<std::vector>();
        bind = Inverse(ComposeTransform(r, armature, state::Null, owned)) * ComposeTransform(r, object, state::Null, owned);
        TransformPositions(bind, mesh.Positions);
        for (const auto &bone : BonesOf(r, armature)) {
            parents.push_back(ParentOf(bone));
            joints.insert(joints.end(), {bone.RestWorld[3].x, bone.RestWorld[3].y, bone.RestWorld[3].z});
        }
    }
    return RequestCommand(r, {
                                 ModelResultName("mesh2rig", IdentityOf(mesh, parents, joints), ".glb"),
                                 [mesh = std::move(mesh), parents, joints](const fs::path &file) { return ml::RigMesh(mesh, parents, joints, file); },
                                 {object},
                                 [object, armature, skins](const state::Registry &r) { return skins ? TakesSkin(r, object, armature) : TakesRig(r, object); },
                                 [object, armature, bind, skins](fs::path asset) {
                                     if (skins) action::Post(action::object::ApplySkin{object, armature, std::move(asset), std::make_unique<Affine>(bind)});
                                     else action::Post(action::object::ApplyRig{object, std::move(asset)});
                                 },
                                 skins ? "The rigging model could not bind the mesh to the armature." : "The rigging model could not rig the mesh.",
                             });
}

std::pair<std::vector<int32_t>, std::vector<mat4>> SkeletonOf(const state::Registry &r, state::Entity armature) {
    std::pair<std::vector<int32_t>, std::vector<mat4>> skeleton;
    const auto bones = BonesOf(r, armature);
    for (const auto &bone : bones) {
        const auto parent = ParentOf(bone);
        skeleton.first.push_back(parent);
        skeleton.second.push_back((parent < 0 ? I4 : bones[parent].RestWorld) * ToMatrix(Transform{.P = bone.RestLocal.P, .R = bone.RestLocal.R}));
    }
    return skeleton;
}

bool CanAnimate(const state::Registry &r, state::Entity object, std::string_view model) { return ml::Installed(model) && !SkeletonOf(r, ArmatureOf(r, object)).first.empty(); }

namespace {
// `write` writes the motion of the bones with these parents and rest matrices to a file.
bool RequestMotionOf(state::Registry &r, state::Entity object, std::string_view model, std::string_view inputs, std::string name, auto write, std::string failure) {
    if (!CanAnimate(r, object, model)) return false;
    const auto armature = ArmatureOf(r, object);
    const auto skeleton = SkeletonOf(r, armature);
    return RequestCommand(r, {
                                 ModelResultName(model, IdentityOf(skeleton.first, skeleton.second, "\n", inputs), ".motion"),
                                 [skeleton, write = std::move(write)](const fs::path &file) { return write(skeleton.first, skeleton.second, file); },
                                 {armature},
                                 [armature, skeleton](const state::Registry &r) { return SkeletonOf(r, armature) == skeleton; },
                                 [armature, name = std::move(name)](fs::path asset) { action::Post(action::animation::ApplyMotion{armature, std::move(asset), std::make_unique<std::string>(name)}); },
                                 std::move(failure),
                             });
}
} // namespace

bool RequestMotion(state::Registry &r, state::Entity object, std::string prompt, float seconds, uint32_t seed) {
    if (prompt.empty()) return false;
    seconds = std::clamp(seconds, ml::MinTextMotionSeconds, ml::MaxTextMotionSeconds);
    const auto write = [prompt, seconds, seed](const auto &parents, const auto &rest, const fs::path &file) { return ml::WriteMotion(prompt, seconds, seed, parents, rest, file); };
    return RequestMotionOf(r, object, "text2motion", std::format("{}\n{}\n{}", seconds, seed, prompt), prompt, write, "The motion model could not animate the armature. Its bones may not have a human's layout.");
}

bool RequestVideoMotion(state::Registry &r, state::Entity object, fs::path video, const ml::VideoMotion &inputs) {
    const auto identity = FileIdentity(r, video);
    if (!identity) return false;
    const auto write = [video, inputs](const auto &parents, const auto &rest, const fs::path &file) { return ml::WriteVideoMotion(video, inputs, parents, rest, file); };
    return RequestMotionOf(r, object, "video2motion", std::format("{}\n{}\n{}\n{}\n{}", store::Hex(*identity), inputs.Start, inputs.Seconds, inputs.FieldOfView, inputs.LevelGround), video.stem().string(), write, "The motion model could not animate the armature from the video. The video may be unreadable or show no person, or the armature's bones may not have a human's layout.");
}

std::vector<state::Entity> FacesIn(const state::Registry &r, std::span<const state::Entity> objects) {
    return objects | std::views::filter([&](state::Entity e) { return !state::IsDerived(e) && !action::animation::FaceTargets(r, e).empty(); }) | std::ranges::to<std::vector>();
}

bool RequestFace(state::Registry &r, std::span<const state::Entity> objects, HeardSound sound, const ml::FaceStyle &style, std::string name) {
    const auto faces = FacesIn(r, objects);
    if (!ml::Installed("speech2face") || faces.empty() || sound.Identity.empty()) return false;
    const bool neutral = style.Emotion == ml::FaceEmotion::Neutral;
    return RequestCommand(r, {
                                 ModelResultName("speech2face", std::format("{}\n{}\n{}\n{}\n{}", sound.Identity, uint32_t(style.Identity), uint32_t(style.Emotion), neutral ? 0.f : style.EmotionStrength, style.Strength), ".face"),
                                 [samples = std::move(sound.Samples), style](const fs::path &file) { return ml::WriteFace(samples(), style, file); },
                                 {faces.front()},
                                 [faces](const state::Registry &r) { return !FacesIn(r, faces).empty(); },
                                 [faces, name](fs::path asset) { action::Post(action::animation::ApplyFace{std::make_unique<std::vector<state::Entity>>(faces), std::move(asset), std::make_unique<std::string>(name)}); },
                                 "The face model could not animate the face. The sound may be empty or unreadable.",
                             });
}

bool RequestViewImage(state::Registry &r, std::span<const float> nearness, mtl::Extent2D extent, std::string prompt, uint32_t seed) {
    if (!ml::Installed("text2image") || prompt.empty()) return false;
    // Center the view in an extent that the model draws, with no surface around it, and cut the view's part from the result.
    constexpr auto Side = ml::TextImageSide;
    const float scale = float(Side) / float(std::max(extent.Width, extent.Height));
    const mtl::Extent2D part{std::max(1u, uint32_t(std::round(float(extent.Width) * scale))), std::max(1u, uint32_t(std::round(float(extent.Height) * scale)))};
    const mtl::Extent2D whole{ml::DepthImageSide(part.Width), ml::DepthImageSide(part.Height)};
    const auto left = (whole.Width - part.Width) / 2u, top = (whole.Height - part.Height) / 2u;
    const auto fitted = mtl::Resampled(nearness, extent, part);
    std::vector<std::byte> map(size_t(whole.Width) * whole.Height);
    for (size_t t = 0u; t < fitted.size(); ++t) map[(top + t / part.Width) * whole.Width + left + t % part.Width] = std::byte{ChannelByte(fitted[t], false)};
    return RequestCommand(r, {
                                 ModelResultName("text2image", IdentityOf(std::format("{}\n{}\nview {}x{}\n", seed, prompt, part.Width, part.Height), map), ".png"),
                                 [=, map = std::move(map)](const fs::path &file) {
                                     const auto drawn = ml::TextImage("text2image", prompt, int32_t(seed), {}, map, whole);
                                     if (drawn.empty()) return false;
                                     std::vector<std::byte> view;
                                     for (uint32_t row = top; row < top + part.Height; ++row) view.append_range(std::span{drawn}.subspan((size_t(row) * whole.Width + left) * 4u, part.Width * 4u));
                                     const auto encoded = EncodeImagePngRgba8(view, part.Width, part.Height, "view");
                                     return encoded && WriteValues(file, *encoded);
                                 },
                                 {},
                                 [](const state::Registry &) { return true; },
                                 [prompt](fs::path asset) { action::Post(action::object::AddImage{.Path = std::move(asset), .Name = std::make_unique<std::string>(prompt)}); },
                                 "The image model could not generate an image of the view.",
                             });
}

bool TakesModelResult(const state::Registry &r, state::Entity node) {
    // A model with an audio output runs as the audio plays.
    if (const auto *op = r.try_get<const Op>(node)) return TakesModelResult(op->Node);
    const auto kind = r.get<const GraphNode>(node).Kind;
    return KindSpecs[kind].Model && !std::ranges::any_of(KindSockets(kind).subspan(InputCount[kind]), [](Socket s) { return s.Types == TypeBit(DataType::Audio); });
}
bool TakesModelResult(const state::Registry &r, std::span<const state::Entity> path) {
    SubgraphRef in{&r};
    for (size_t i = 0u; i < path.size(); ++i) {
        const auto *node = in.Registry->valid(path[i]) ? in.Registry->try_get<const GraphNode>(path[i]) : nullptr;
        // A path starts in the graph of a mesh, a material or the audio, and goes on in the subgraph of the node before.
        if (!node || (i == 0u ? r.all_of<Subgraph>(node->Graph) : node->Graph != in.Entity)) return false;
        if (i + 1u == path.size()) return TakesModelResult(*in.Registry, path[i]);
        if (node->Kind != KindOf<SubgraphNode>) return false;
        in = SubgraphOf(*in.Registry, path[i]);
        if (in.Entity == state::Null) return false;
    }
    return false;
}
bool TakesRig(const state::Registry &r, state::Entity object) { return action::object::GraphMeshOf(r, object) != state::Null && !r.all_of<ArmatureModifier>(object); }
bool TakesSkin(const state::Registry &r, state::Entity object, state::Entity armature) { return TakesRig(r, object) && TakesMotion(r, armature); }
bool TakesMotion(const state::Registry &r, state::Entity armature) { return r.valid(armature) && r.all_of<ArmatureObject>(armature); }

bool InvalidateMissingResults(state::Registry &r, bool opened) {
    auto &results = r.Resources.get<ModelResults>();
    results.Committed = true;
    if (r.get<const TimelinePlayback>(state::Document).Playing || !std::exchange(results.Missed, false)) return false;
    const auto misses = [&](const state::Registry &at, const NodePath &path) { return TakesModelResult(at, path.back()) && (opened || !CookedOf<HeldResult>(r, path) || results.Lost.contains(path)); };
    bool any = false;
    const auto invalidate = [&](const CookPlan &plan) {
        for (uint32_t n = 0u; n < plan.Nodes.size(); ++n) {
            const NodePath path{std::from_range, PathOf(plan, n)};
            if (!plan.Demanded[n] || !misses(Authored(r, plan.Nodes[n]), path)) continue;
            InvalidateNode(r, DocumentPath(r, path).back());
            any = true;
        }
    };
    for (const auto [_, plan] : r.view<const CookPlan>().each()) invalidate(plan);
    for (const auto material : MaterialsWithImages(r)) invalidate(MaterialImagePlan(r, material));
    const auto audio = AudioGraphOf(r);
    if (audio == state::Null || !std::ranges::any_of(NodesOf(r, audio), [&](state::Entity node) { return misses(r, {node}); })) return any;
    InvalidateAudioGraph(r);
    return true;
}

bool ComputingModelResults(const state::Registry &r, std::span<const state::Entity> path) {
    const auto &results = r.Resources.get<const ModelResults>();
    const auto counts = [&](const auto &entry) { return std::ranges::starts_with(entry.Holder, path); };
    return std::ranges::any_of(results.Jobs, counts) || std::ranges::any_of(results.Requests, [&](const auto &request) { return (results.Committed || request.Post) && counts(request); });
}

namespace {
std::optional<ModelResults::Computed> HashAndRead(const fs::path &result, const auto &read) {
    const auto mapped = File::Map(result);
    if (!mapped) return {};
    ModelResults::Computed made;
    ParallelFor(read ? 2u : 1u, [&](uint32_t part) {
        if (part) made.Geometry = read(result);
        else made.Hash = store::HashBytes(mapped->Bytes);
    });
    return made;
}
} // namespace

void PollModelResults(state::Registry &r, EventPass pass) {
    if constexpr (ml::ModelNodesBuilt) ml::ReleaseIdleModels();
    auto &results = r.Resources.get<ModelResults>();
    std::erase_if(results.Jobs, [&](auto &job) {
        auto computed = job.Work.Poll();
        if (!computed) return false;
        if (*computed) results.Results.insert_or_assign(job.Result, std::move(**computed));
        else results.Failed.push_back(job.Result);
        return true;
    });
    if (pass != EventPass::Frame) return;
    // An open gesture applies no posted step and may discard one, so post nothing until it ends.
    const bool posts = !r.Resources.get<const FrameState>().GestureOpen;
    // The steps of the last frame that posted are cooked.
    if (posts) results.Posted.clear();
    std::erase_if(results.Requests, [&](ModelResults::Request &request) {
        const auto &[result, compute, holder, takes, post, failure, read] = request;
        if (takes ? !takes(r) : !TakesModelResult(r, holder)) return true;
        if (!post && !results.Committed) return false;
        std::error_code failed;
        if (std::ranges::contains(results.Failed, result)) {
            if (posts && post) action::Fail(r, failure);
            else if (posts) action::Post(action::nodes::FailModelResult{std::make_unique<NodePath>(holder), result.filename().string()});
            return posts;
        }
        if (std::ranges::contains(results.Jobs, result, &ModelResults::Running::Result)) return false;
        const auto run = [&](auto &&work) { results.Jobs.push_back({result, holder, {result.filename().string(), std::move(work)}}); };
        const auto computed = results.Results.find(result);
        const bool known = computed != results.Results.end();
        if (const bool exists = fs::exists(result, failed); !exists || (read && !known)) {
            // Run one computation per holder, so a node whose inputs keep changing computes for its latest.
            if (!exists && std::ranges::contains(results.Jobs, holder, &ModelResults::Running::Holder)) return false;
            if (!exists && !compute) return true;
            run([result, compute = std::move(request.Compute), read, exists](std::monostate) -> std::optional<ModelResults::Computed> {
                if (!exists) {
                    const auto writing = fs::path{result} += ".writing";
                    std::error_code failed;
                    fs::create_directories(result.parent_path(), failed);
                    fs::remove_all(writing, failed);
                    if (!compute(writing)) return {};
                    fs::rename(writing, result, failed);
                    if (failed) return {};
                }
                return HashAndRead(result, read);
            });
            return false;
        }
        if (!posts) return false;
        auto made = known ? std::move(results.Results.extract(computed).mapped()) : HashAndRead(result, read);
        if (!made) return true;
        auto &assets = r.Resources.get<project::Assets>();
        auto stored = assets.Clone(result, made->Hash);
        if (!stored && made->CopyError.empty()) {
            // The next frame finds the asset that this job copies.
            run([result, assets, made = std::move(made)](std::monostate) mutable {
                const auto copied = File::Map(result).and_then([&](const auto &mapped) { return assets.Store(result.filename().string(), mapped.Bytes, made->Hash); });
                if (!copied) made->CopyError = copied.error();
                return std::move(made);
            });
            return false;
        }
        if (stored && made->Geometry) results.Posted.insert_or_assign(assets.Resolve(*stored), std::move(*made->Geometry));
        if (!stored) action::Fail(r, std::format("A model's result does not store: {}", made->CopyError));
        else if (post) post(std::move(*stored));
        else action::Post(action::nodes::ApplyModelResult{std::make_unique<NodePath>(holder), std::move(*stored)});
        return true;
    });
    std::erase_if(results.Results, [&](const auto &computed) { return !std::ranges::contains(results.Requests, computed.first, &ModelResults::Request::Result); });
}
} // namespace graph
