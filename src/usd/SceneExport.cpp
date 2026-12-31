#include "usd/SceneExport.h"
#include "ProcessEvents.h"
#include "audio/ScenePlayback.h"
#include "editor/AudioIntegration.h"
#include "editor/PosedVertex.h"
#include "usd/Audio.h"
#include "usd/Layer.h"
#include "usd/Package.h"
#include "usd/SceneImport.h"
#include "usd/TransformOps.h"
#include "usd/ValueClips.h"

#include "File.h"
#include "Path.h"
#include "Profile.h"
#include "TransformMath.h"
#include "animation/Clips.h"
#include "animation/Evaluate.h"
#include "animation/Keying.h"
#include "animation/MorphWeights.h"
#include "animation/Refine.h"
#include "armature/Armature.h"
#include "armature/ArmatureComponents.h"
#include "audio/AudioSystem.h"
#include "audio/RealImpact.h"
#include "audio/WavWriter.h"
#include "gltf/GltfScene.h"
#include "graph/GeometryCache.h"
#include "graph/MaterialGraphs.h"
#include "graph/MaterialImport.h"
#include "image/ImageEncode.h"
#include "mesh/MeshComponents.h"
#include "mesh/Splats.h"
#include "project/Assets.h"
#include "render/GpuBufferOps.h"
#include "render/MaterialComponents.h"
#include "render/MaterialTextureSchema.h"
#include "render/ObjectGeometry.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "timeline/Timeline.h"
#include "usd/CameraFields.h"
#include "usd/LightFields.h"
#include "usd/ShapeFields.h"
#include "volume/FogVoxels.h"
#include "volume/VolumeEdit.h"

namespace usd {
namespace {
Float3 ToFloat3(vec3 v) { return {v.x, v.y, v.z}; }
Quatf ToQuatf(quat q) { return {{q.x, q.y, q.z}, q.w}; }

constexpr std::array ShadeStorages{UsdStorageBool, UsdStorageInt, UsdStorageFloat, UsdStorageFloat2, UsdStorageFloat3, UsdStorageFloat4, UsdStorageFloat3, UsdStorageFloat4, UsdStorageMatrix3d, UsdStorageMatrix4d, UsdStorageString, UsdStorageAsset};

// The fieldDataType of each vdb::Scalar and the fieldClass of each vdb::GridClass.
constexpr std::array<std::string_view, 6> ScalarTokens{"half", "float", "double", "int", "int64", "bool"};
constexpr std::array<std::string_view, 4> ClassTokens{"unknown", "levelSet", "fogVolume", "staggered"};

std::string_view ShadeTypeName(mx::Type type) {
    if (type == mx::Type::Color3 || type == mx::Type::Color4) return type == mx::Type::Color3 ? "color3f" : "color4f";
    return size_t(type) < ShadeStorages.size() ? StorageNames[ShadeStorages[size_t(type)]] : "token";
}

std::optional<Value> ShadeValue(mx::Type type, const mx::Value &literal) {
    if (const auto *text = std::get_if<std::string>(&literal)) {
        if (type == mx::Type::Filename) return Value{.Type = UsdStorageAsset, .Texts = {*text}, .Resolved = {""}};
        return Value{.Type = type == mx::Type::String ? UsdStorageString : UsdStorageToken, .Texts = {*text}};
    }
    const auto &words = std::get<std::vector<uint32_t>>(literal);
    const auto n = mx::Words(type);
    if (n == 0 || words.size() < n) return {};
    if (type == mx::Type::Boolean) return ScalarValue(words[0] != 0u);
    Value value{.Type = ShadeStorages[size_t(type)]};
    if (type != mx::Type::Matrix33 && type != mx::Type::Matrix44) {
        value.Bytes.resize(n * sizeof(float));
        std::memcpy(value.Bytes.data(), words.data(), value.Bytes.size());
        return value;
    }
    value.Bytes.resize(n * sizeof(double));
    for (uint32_t i = 0; i < n; ++i) {
        const double d = std::bit_cast<float>(words[i]);
        std::memcpy(value.Bytes.data() + i * sizeof(double), &d, sizeof(double));
    }
    return value;
}

// Export terminal generators as intrinsic shapes only at the import tessellation.
std::optional<std::string_view> GprimTypeOf(const state::Registry &r, state::Entity node) {
    const auto kind = r.get<const graph::GraphNode>(node).Kind;
    if (kind == graph::KindOf<primitive::Cube>) {
        // Tolerate floating-point differences in cube side lengths.
        const auto &h = r.get<const primitive::Cube>(node).HalfExtents;
        const auto near = [&](float a) { return std::abs(a - h.x) <= 1e-6f * std::abs(h.x); };
        return near(h.y) && near(h.z) ? std::optional{"Cube"} : std::nullopt;
    }
    if (kind == graph::KindOf<primitive::UVSphere>) {
        const auto &s = r.get<const primitive::UVSphere>(node);
        return s.Slices == ShapeSegments && s.Stacks == ShapeSegments / 2u ? std::optional{"Sphere"} : std::nullopt;
    }
    if (kind == graph::KindOf<primitive::Cylinder>) {
        const auto &c = r.get<const primitive::Cylinder>(node);
        if (c.Slices != ShapeSegments || c.Cap != primitive::Cylinder{}.Cap) return {};
        if (!c.TopRadius) return "Cylinder";
        return *c.TopRadius == 0.f && !animation::ActiveChannel(r, node, {state::Key<primitive::Cylinder>(), offsetof(primitive::Cylinder, TopRadius), 1}) ? "Cone" : "Cylinder_1";
    }
    if (kind == graph::KindOf<primitive::Capsule>) {
        const auto &c = r.get<const primitive::Capsule>(node);
        return c.Slices == ShapeSegments && c.Rings == ShapeSegments / 4u ? std::optional{c.TopRadius ? "Capsule_1" : "Capsule"} : std::nullopt;
    }
    if (kind == graph::KindOf<primitive::Plane>) return r.get<const primitive::Plane>(node).Subdivisions == uvec2{1, 1} ? std::optional{"Plane"} : std::nullopt;
    return {};
}

std::optional<std::string_view> AxisOf(quat rotation) {
    const mat3 m = ToMat3(rotation);
    const auto near = [](vec3 a, vec3 b) { return std::abs(a.x - b.x) < 1e-5f && std::abs(a.y - b.y) < 1e-5f && std::abs(a.z - b.z) < 1e-5f; };
    if (near(m[0], {1, 0, 0}) && near(m[1], {0, 1, 0}) && near(m[2], {0, 0, 1})) return "Y";
    if (near(m[0], {1, 0, 0}) && near(m[1], {0, 0, 1}) && near(m[2], {0, -1, 0})) return "Z";
    if (near(m[0], {0, 0, 1}) && near(m[1], {1, 0, 0}) && near(m[2], {0, 1, 0})) return "X";
    return {};
}

bool VersionedDome(const SceneLight &light) { return light.VersionedDome || light.Pole != DomePole::Scene; }

std::string MeshPrimType(const MeshStore &store, uint32_t id, bool cached) {
    const Mesh mesh{store, id};
    if (const auto shape = store.Points(mesh.GetStoreId())) {
        if (shape->Basis == PointBasis::Points) return "Points";
        if (shape->Basis == PointBasis::Gaussians) return "ParticleField3DGaussianSplat";
        return shape->Basis == PointBasis::Hermite ? "HermiteCurves" : "BasisCurves";
    }
    return mesh.FaceCount() || cached ? "Mesh" : mesh.EdgeCount() ? "BasisCurves" :
                                                                    "Points";
}

// Recognize generators with optional axis alignment and smooth shading from import.
struct GprimShape {
    std::string_view Type;
    state::Entity Generator;
    std::string_view Axis{"Y"};
};
std::optional<GprimShape> ShapeOf(const state::Registry &r, state::Entity mesh_entity) {
    const auto *graph_info = r.try_get<const graph::GeometryGraph>(mesh_entity);
    if (!graph_info || !graph_info->DisplayPath.empty()) return {};
    const auto nodes = graph::NodesOf(r, mesh_entity);
    if (nodes.empty() || graph_info->DisplayNode != nodes.back()) return {};
    const auto type = GprimTypeOf(r, nodes.front());
    if (!type) return {};
    GprimShape shape{.Type = *type, .Generator = nodes.front()};
    auto previous = nodes.front();
    for (size_t i = 1; i < nodes.size(); ++i) {
        const auto node = nodes[i];
        if (r.all_of<graph::NodeBypassed>(node)) continue;
        const auto kind = r.get<const graph::GraphNode>(node).Kind;
        if (kind == graph::KindOf<graph::Op> && r.get<const graph::Op>(node).Node == "constant" && graph::InputOf(r, node, 0).FromNode == state::Null) continue;
        if (kind == graph::KindOf<graph::StoreNamedAttribute>) {
            const auto value = graph::InputOf(r, node, 1).FromNode;
            const auto *op = r.try_get<const graph::Op>(value);
            if (!op || op->Node != "constant" || r.get<const graph::StoreNamedAttribute>(node).Domain != AttributeDomain::Vertex) return {};
        } else if (kind == graph::KindOf<graph::Shade>) {
            const auto &shade = r.get<const graph::Shade>(node);
            if (shade.Mode != graph::ShadeMode::ByAngle || shade.Angle != graph::Shade{}.Angle || shape.Type == "Cube" || shape.Type == "Plane") return {};
        } else if (kind == graph::KindOf<graph::TransformElements>) {
            const auto &t = r.get<const graph::TransformElements>(node);
            if (t.Delta.P != vec3{0} || t.Delta.S != vec3{1} || t.Pivot != vec3{0} || t.Frame != Affine{} || t.Mirror != vec3{0} || shape.Type == "Cube" || shape.Type == "Sphere") return {};
            const auto axis = AxisOf(t.Delta.R);
            if (!axis || shape.Axis != "Y") return {};
            shape.Axis = *axis;
        } else {
            return {};
        }
        if (graph::InputOf(r, node, 0).FromNode != previous) return {};
        previous = node;
    }
    return shape;
}

std::string_view ExtensionOf(MimeType type) {
    switch (type) {
        case MimeType::JPEG: return ".jpg";
        case MimeType::KTX2: return ".ktx2";
        case MimeType::DDS: return ".dds";
        case MimeType::WEBP: return ".webp";
        default: return ".png";
    }
}

struct StrikeTrack {
    SceneStrike Strike;
    std::vector<AudioStrike> Impacts;
    std::vector<std::pair<double, vec3>> Points;
};

// Sample before opening the transient geometry reader. Overlapping sounds share one pose evaluation per time.
std::vector<StrikeTrack> SamplePerformance(state::Registry &r, uint32_t samples) {
    std::vector<StrikeTrack> tracks;
    if (r.view<const AudioStrike>().empty()) return tracks;
    const auto range = r.get<const TimelineRange>(state::Document);
    const auto &audio = r.Resources.get<const AudioSamples>();
    const auto end = range.EndFrame / range.Fps;
    std::map<state::Entity, size_t> bodies;
    std::map<double, std::vector<size_t>> times;
    const auto position = [&](size_t i, double frame) {
        auto &track = tracks[i];
        const auto &[id, target, until] = track.Strike;
        const auto &hit = r.get<const AudioStrike>(id);
        auto point = hit.Modal ? std::optional{vec3{}} : PosedVertex(r, target, hit.Vertex);
        if (!point) return;
        if (hit.Node != InvalidOffset) *point = TransformPoint(*WorldTransformOf(r, target), *point);
        track.Points.emplace_back(frame, *point);
    };
    for (auto strike : SceneStrikes(r, FrameScene(r))) {
        const auto &hit = r.get<const AudioStrike>(strike.Event);
        if (hit.Seconds >= end || hit.Seconds >= strike.Until) continue;
        const auto i = tracks.size();
        if (hit.Modal) {
            const auto [it, inserted] = bodies.try_emplace(strike.Target, i);
            if (!inserted) {
                tracks[it->second].Impacts.push_back(hit);
                continue;
            }
            strike.Until = end;
        }
        tracks.push_back({strike});
        if (hit.Modal) tracks.back().Impacts.push_back(hit);
        const double start = std::max(double(range.StartFrame), 1. + hit.Seconds * range.Fps);
        if (hit.Node == InvalidOffset && (hit.Modal || !r.any_of<MorphWeightRange, ArmatureModifier>(strike.Target))) {
            position(i, start);
            continue;
        }
        double stop = std::min(end, strike.Until);
        if (!hit.Modal) {
            if (const auto clip = audio.Resolve(hit.Clip)) stop = std::min(stop, hit.Seconds + clip.Duration());
        }
        const double last = std::max(start, 1. + stop * range.Fps);
        times[start].push_back(i);
        for (auto step = int64_t(std::floor(start * samples)) + 1; double(step) / samples < last; ++step)
            times[double(step) / samples].push_back(i);
        if (last > start) times[last].push_back(i);
    }
    if (!times.empty()) {
        const auto settled = r.get<const PlaybackFrame>(state::Document).Value;
        for (const auto &[frame, active] : times) {
            EvaluateSceneFrame(r, frame, EventPass::Sample);
            for (auto i : active) position(i, frame);
        }
        EvaluateSceneFrame(r, r.get<const TimelinePlayback>(state::Document).CurrentFrame, EventPass::Render);
        r.edit<PlaybackFrame>(state::Document).Value = settled;
    }
    return tracks;
}

struct Writer {
    const state::Registry &R;
    state::Registry &Mutable; // The same registry, for GPU work
    Layer &S;
    std::span<const StrikeTrack> Performance;
    std::filesystem::path Dir;
    const std::filesystem::path &Destination;
    bool Package;
    uint32_t PreviewSize;
    std::string Error;
    struct Preview {
        state::Entity Material;
        bool ScalarDisplacement;
        struct Use {
            size_t Index;
            std::string Path;
        };
        std::map<state::Entity, Use> Meshes;
    };
    std::map<std::string, Preview> Previews;
    struct Binding {
        state::Entity Material, Mesh;
        uint32_t Slot;
    };
    std::map<std::pair<uint32_t, std::string_view>, Binding> PreviewBindings;
    std::vector<state::Entity> IndexedMaterials; // Material entity by record index.
    std::vector<uint32_t> Order; // Scene order by entity index.
    const SurfaceInputs &Cages;
    uint32_t MeshRecordOf(state::Entity mesh) const {
        const auto cage = Cages.find(mesh);
        return cage == Cages.end() ? *DrawnStoreId(R, mesh) : cage->second;
    }
    std::vector<std::string> Problems{};
    std::map<state::Entity, std::string> Paths{};
    std::set<std::string, std::less<>> Used{};
    std::map<state::Entity, std::string> MaterialPaths{};
    std::vector<state::Entity> MaterialOrder{};
    std::set<state::Entity> DisplayColored{}; // Materials generated from unbound display colors
    std::set<std::string, std::less<>> MaterialScopes{};
    std::map<std::string, uint32_t, std::less<>> NextScopes{}; // First candidate scope per prim name
    std::string UnreadMaterial{}; // Shared surface-free Material prim
    std::set<state::Entity> ColoredMaterials{};
    std::map<std::string, std::string> Files{};
    std::map<std::string, bool> IdentifierOnly{}; // Exclude assets used only as assetInfo source identifiers from packages, as in OpenUSD.
    std::map<state::Entity, std::string> PrototypePaths{};
    std::map<state::Entity, std::string> DormantPaths{};
    std::map<std::string, std::vector<Token>> MaterialVariantSets{};
    std::map<std::string, std::string> ConvertedSounds{}; // Packaged conversions, rendered performances and selected regions
    uint32_t SamplesPerFrame{1};
    double StartCode{0}, CodesPerSecond{24}; // StartCode corresponds to zero seconds.
    std::optional<uint32_t> ActiveAnimation{};

    void Problem(std::string text) {
        if (!std::ranges::contains(Problems, text)) Problems.push_back(std::move(text));
    }

    std::string UniquePath(std::string_view parent, std::string_view name) {
        const auto base = std::format("{}/{}", parent, PrimName(name));
        auto path = base;
        for (uint32_t n = 1; Used.contains(path); ++n) path = std::format("{}_{}", base, n);
        Used.insert(path);
        return path;
    }

    static void WriteArray(AttributeSpec attr, const auto &range, auto project, Time time = {}) {
        using T = std::remove_cvref_t<std::invoke_result_t<decltype(project), std::ranges::range_reference_t<decltype(range)>>>;
        FillArray<T>(attr, range.size(), [&](auto out) { std::ranges::transform(range, out.begin(), project); }, time);
    }

    AttributeSpec Attr(PrimSpec prim, std::string_view name, std::string_view type, bool uniform = false) const { return MakeAttribute(prim, name, type, false, uniform); }
    template<Element T> void Put(PrimSpec prim, std::string_view name, std::string_view type, const T &value, bool uniform = false) const { Set(Attr(prim, name, type, uniform), value); }
    template<Element T> void PutArray(PrimSpec prim, std::string_view name, std::string_view type, std::span<const T> values, bool uniform = false) const { SetArray(Attr(prim, name, type, uniform), values); }
    template<Element T> void PutArray(PrimSpec prim, std::string_view name, std::string_view type, std::initializer_list<T> values, bool uniform = false) const { SetArray(Attr(prim, name, type, uniform), std::span<const T>{values.begin(), values.size()}); }
    void PutToken(PrimSpec prim, std::string_view name, std::string_view token, bool uniform = true) const { Put(prim, name, "token", Token{std::string{token}}, uniform); }
    // Use mesheditor: attributes for values outside USD schemas.
    AttributeSpec Custom(PrimSpec prim, std::string_view name, std::string_view type) const { return MakeAttribute(prim, std::format("{}{}", MeshEditorNamespace, name), type, true, false); }
    template<Element T> void PutCustom(PrimSpec prim, std::string_view name, std::string_view type, const T &value) const { Set(Custom(prim, name, type), value); }
    void Bind(PrimSpec prim, std::string_view relationship, std::span<const std::string> targets) const { SetTargets(MakeRelationship(prim, relationship, false), targets); }
    void Apply(PrimSpec prim, std::span<const std::string> apis) const {
        auto applied = ApiSchemas(prim);
        for (const auto &api : apis) {
            if (!std::ranges::contains(applied, api)) applied.push_back(api);
        }
        SetApiSchemas(prim, applied);
    }
    void Apply(PrimSpec prim, std::string api) const { Apply(prim, std::array{std::move(api)}); }

    double CodeOf(double seconds) const { return StartCode + seconds * CodesPerSecond; }

    const AnimationClip *ClipOf(state::Entity e) const {
        const auto *clips = ActiveAnimation ? R.try_get<const AnimationClips>(e) : nullptr;
        return clips ? clips->Find(*ActiveAnimation) : nullptr;
    }
    auto ChannelsOf(state::Entity e) const {
        return ::ChannelsOf(ClipOf(e)) | std::views::transform([](const auto &ch) { return &ch; });
    }
    const AnimationChannel *ChannelOf(state::Entity e, const ChannelTarget &target) const {
        const auto *clip = ClipOf(e);
        return clip ? clip->Find(target) : nullptr;
    }
    template<typename C> C At(state::Entity e, C value, std::optional<double> seconds = {}) const {
        for (const auto &channel : ::ChannelsOf(ClipOf(e))) animation::ApplyChannel(value, channel, seconds);
        return value;
    }
    // Merge key times for linear USD sampling and keep the last key at duplicate times.
    void ForEachSample(const auto &channels, auto emit, std::vector<double> times = {}) {
        for (const auto *channel : channels) {
            if (!channel || channel->Times.empty()) continue;
            if (std::ranges::adjacent_find(channel->Times) != channel->Times.end()) Problem("Channel keys at the time of their next key are left out");
            animation::AppendTimes(times, *channel);
            if (channel->Interp == AnimationInterpolation::CubicSpline) AddFrames(*channel, times);
        }
        SortUnique(times);
        for (size_t i = 0; i < times.size(); ++i) {
            // A sample immediately before a step can round onto it in time codes.
            const auto code = CodeOf(times[i]);
            const bool coincident = i + 1 < times.size() && code == CodeOf(times[i + 1]);
            emit(times[i], coincident ? std::nextafter(code, -INFINITY) : code);
        }
    }
    void AddFrames(const AnimationChannel &channel, std::vector<double> &times) const {
        const double last = CodeOf(channel.Times.back());
        for (double code = std::floor(CodeOf(channel.Times.front())) + 1; code < last; ++code) times.push_back((code - StartCode) / CodesPerSecond);
    }

    graph::ImageExport Images{Dir, Package};
    struct Sequence {
        std::string Pattern;
        std::set<int64_t> Written;
    };
    std::map<std::string, Sequence> Sequences;
    graph::TileDirectories TileDirectories;

    std::string WriteAsset(std::string_view name, std::span<const std::byte> bytes) {
        const auto asset = Images.WriteAsset(name, bytes);
        if (asset) return *asset;
        Error = std::format("Cannot write {}: {}", name, asset.error());
        return {};
    }

    std::string SequencePath(const std::string &file) {
        auto &sequence = Sequences[file];
        if (sequence.Pattern.empty()) sequence.Pattern = std::format("seq{}_{}", Sequences.size(), std::filesystem::path{InnermostPath(file)}.filename().string());
        auto pattern = std::filesystem::path{sequence.Pattern};
        if (Package && !graph::ImageExport::PackageExtension(pattern)) pattern.replace_extension(".png");
        return "./" + pattern.string();
    }
    void WriteMember(const std::string &file, int64_t frame) {
        auto &sequence = Sequences.at(file);
        if (!sequence.Written.insert(frame).second) return;
        const auto concrete = FrameFile(file, frame);
        const auto copy = [&](const std::string &source, uint32_t tile = 0) {
            auto target = FrameFile(sequence.Pattern, frame);
            if (tile) target.replace(target.find(UdimToken), UdimToken.size(), std::to_string(tile));
            if (const auto asset = MapAsset(source)) WriteAsset(target, asset->Bytes);
            else Problem("Missing sequence member " + source);
        };
        if (!concrete.contains(UdimToken)) return copy(concrete);
        const auto tiles = graph::UdimTiles(concrete, &TileDirectories);
        if (tiles.empty()) Problem("Missing sequence member " + concrete);
        for (const auto &tile : tiles) copy(tile.Path, tile.Number);
    }

    // Return an asset path and copy packaged or embedded files alongside the stage.
    std::string AssetOf(const std::string &file, bool identifier = false) {
        if (file.empty()) return file;
        const auto held = [&](const std::string &asset) {
            auto &only = IdentifierOnly.try_emplace(asset, true).first->second;
            only = only && identifier;
            return asset;
        };
        if (const auto found = Files.find(file); found != Files.end()) return held(found->second);
        std::string asset = file;
        const auto e = ImageOf(file);
        const auto *embedded = e == state::Null ? nullptr : R.try_get<const Image>(e);
        if (embedded && std::holds_alternative<std::vector<std::byte>>(embedded->Source)) {
            auto name = std::filesystem::path{std::string{InnermostPath(embedded->Name)}}.filename().string();
            if (std::filesystem::path{name}.extension().empty()) name += ExtensionOf(embedded->MimeType);
            asset = WriteAsset(name, std::get<std::vector<std::byte>>(embedded->Source));
        } else if (const auto member = MapPackageMember(file)) {
            asset = WriteAsset(InnermostPath(file), member->Bytes);
        } else if (Package && std::filesystem::exists(file)) {
            if (const auto bytes = MapAsset(file)) asset = WriteAsset(std::filesystem::path{file}.filename().string(), bytes->Bytes);
            else Error = std::format("Cannot read {} for the package", file);
        }
        if (const std::filesystem::path path{asset}; !Package && path.is_absolute() && (asset.contains(UdimToken) || IsSequence(asset) || std::filesystem::exists(path))) {
            // Write external paths relative to the stage when both share a directory below the filesystem root.
            const auto from = path.lexically_normal(), dir = std::filesystem::absolute(Dir).lexically_normal();
            const auto top = [](const std::filesystem::path &p) { return std::next(p.begin()) == p.end() ? std::filesystem::path{} : *std::next(p.begin()); };
            if (const auto relative = from.lexically_relative(dir); !relative.empty() && top(from) == top(dir)) {
                asset = relative.string().starts_with("..") ? relative.string() : std::format("./{}", relative.string());
            }
        }
        Files.emplace(file, asset);
        return held(asset);
    }

    // Recover the unit quaternion real part from imaginary components for small rotations beyond float angle precision.
    static Quatd ComposableRotation(quat q) {
        const Quatd components{{q.x, q.y, q.z}, q.w};
        if (ComposesAsComponents(components)) return components;
        const double imaginary = double(q.x) * q.x + double(q.y) * q.y + double(q.z) * q.z;
        return {{q.x, q.y, q.z}, double(q.w) * q.w >= imaginary ? std::copysign(std::sqrt(std::max(0.0, 1 - imaginary)), q.w) : double(q.w)};
    }
    void WriteCurve(AttributeSpec attr, const AnimationChannel &channel, double scale = 1) {
        auto &spec = attr.Owner->Specs[attr.Index];
        spec.Spline = OutputCurve(*channel.Curve(), StartCode, CodesPerSecond, scale, spec.TypeName);
    }
    // An object under a bone is a prim below its armature. A leading operation holds the bone's frame in the skeleton,
    // sampled on frames for other readers, and the joint's token restores the parent on import.
    Token WriteParentJoint(PrimSpec prim, state::Entity bone) {
        const auto armature = R.get<const SubElementOf>(bone).Parent;
        const auto &object = R.get<const ArmatureObject>(armature);
        const auto &bones = R.get<const Armature>(object.Entity).Bones;
        std::vector<uint32_t> chain;
        for (auto i = R.get<const BoneIndex>(bone).Index; i != InvalidBoneIndex; i = bones[i].ParentIndex) chain.push_back(i);
        const auto frame = [&](std::optional<double> seconds) {
            auto m = Identity4;
            for (const auto i : chain) m = Multiply(Compose(ComposeWithDelta(bones[i].RestLocal, At(object.BoneEntities[i], BoneDelta{}, seconds).Value)), m);
            return m;
        };
        std::vector<double> times;
        for (const auto i : chain)
            for (const auto *channel : ChannelsOf(object.BoneEntities[i])) {
                if (channel->Times.empty()) continue;
                animation::AppendTimes(times, *channel);
                AddFrames(*channel, times);
            }
        const Token name{"xformOp:transform:parentJoint"};
        const auto attr = Attr(prim, name.Text, "matrix4d");
        Set(attr, std::bit_cast<Matrix4d>(frame({})));
        ForEachSample(std::span<const AnimationChannel *>{}, [&](double t, double code) { Set(attr, std::bit_cast<Matrix4d>(frame(t)), code); }, std::move(times));
        PutCustom(prim, "parentJoint", "token", SkeletonJoints.at(armature)[chain.front()]);
        return name;
    }
    void WriteTransform(PrimSpec prim, state::Entity e, const Transform &rest, const TransformStack *local = nullptr, bool reset = false, std::span<const AnimationClip> clips = {}) {
        std::vector<Token> order;
        if (reset) order.push_back({"!resetXformStack!"});
        if (const auto parent = e == state::Null ? state::Null : ParentOrNull(R, e); R.all_of<BoneIndex>(parent)) order.push_back(WriteParentJoint(prim, parent));
        const auto *clip = e == state::Null ? nullptr : ClipOf(e);
        for (auto &candidate : clips)
            if (candidate.Animation == ActiveAnimation) clip = &candidate;
        const auto emit = [&](const TransformOp &op, std::span<const double> value, const AnimationChannel *channel, bool field) {
            const auto name = "xformOp:" + op.Name();
            if (field) order.push_back({name});
            const auto attr = Attr(prim, name, OpType(op.Kind, op.Precision));
            const auto write = [&](std::span<const double> v, Time time = {}) {
                if (v.empty()) return;
                if (field && op.Kind == OpKind::Orient) Set(attr, ComposableRotation(quat{float(v[3]), float(v[0]), float(v[1]), float(v[2])}), time);
                else EncodeOp(op, v, [&](const auto &value) { Set(attr, value, time); });
            };
            if (channel && channel->Default == ChannelDefault::Blocked) Block(attr);
            else write(value);
            if (!channel) return;
            if (channel->Curve()) return WriteCurve(attr, *channel);
            std::array<double, 16> sample;
            if (channel->Interp != AnimationInterpolation::Linear) {
                const auto v = std::span{sample}.first(op.Width());
                return WriteSamples(attr, channel, nullptr, false, [&](double t, double code) {
                    if (animation::SampleOperation(*channel, t, v)) write(v, code);
                });
            }
            for (size_t i = 0; i < channel->Times.size(); ++i) {
                const auto t = CodeOf(channel->Times[i]);
                if (channel->Blocked(i)) Block(attr, t);
                else write(channel->Key(i, sample), t);
            }
        };
        if (local) {
            for (auto &op : local->Values) emit(op, op.Default, clip ? clip->Find(OpTarget(op)) : nullptr, false);
            for (auto ref : local->Order) order.push_back({std::string(ref.Inverse ? "!invert!" : "") + "xformOp:" + local->At(ref).Name()});
        }
        const auto field = [&](OpKind kind, bool identity, std::initializer_list<double> value) {
            TransformOp op{uint32_t(CompactOffset(kind)), kind, CompactPrecision(kind)};
            const auto *channel = clip ? clip->Find(OpTarget(op)) : nullptr;
            if (identity && !channel) return;
            if (local)
                for (unsigned i = 1; local->Contains(kind, op.Suffix); ++i) op.Suffix = "object" + std::to_string(i);
            emit(op, value, channel, true);
        };
        field(OpKind::Translate, rest.P == vec3{}, {rest.P.x, rest.P.y, rest.P.z});
        field(OpKind::Orient, rest.R == quat{}, {rest.R.x, rest.R.y, rest.R.z, rest.R.w});
        field(OpKind::Scale, rest.S == vec3{1}, {rest.S.x, rest.S.y, rest.S.z});
        if (!order.empty() || local) PutArray(prim, "xformOpOrder", "token[]", std::span<const Token>{order}, true);
    }

    void WriteVisibility(PrimSpec prim, state::Entity e) {
        const auto *v = R.try_get<const Visibility>(e);
        const auto *channel = ChannelOf(e, animation::Target<&Visibility::Visible>());
        if (channel || v)
            WriteField(prim, "visibility", "token", At(e, v ? *v : Visibility{}), channel, nullptr, [](const Visibility &value) { return Token{value.Visible ? "inherited" : "invisible"}; });
    }

    // USD has a focus distance but no target. Evaluate just the two ancestor chains at export.
    void WriteFocus(PrimSpec prim, state::Entity camera, const CameraOptics &base) {
        const auto *fallback = ChannelOf(camera, animation::Target<&CameraOptics::FocusDistance>());
        std::vector<double> times;
        for (auto root : {camera, base.FocusTarget})
            for (auto e = root; e != state::Null; e = TransformParent(R, e))
                for (auto ch : ChannelsOf(e)) {
                    auto key = ch->Target.Component;
                    if (ch != fallback && key != state::Key<PosedLocal>() && key != state::Key<BoneDelta>()) continue;
                    animation::AppendTimes(times, *ch);
                }
        const auto world = [&](state::Entity e, std::optional<double> time) {
            Affine result;
            for (; e != state::Null; e = TransformParent(R, e)) {
                const auto channels = ::ChannelsOf(time ? ClipOf(e) : nullptr);
                Transform local;
                if (const auto *index = R.try_get<const BoneIndex>(e)) {
                    const auto &object = R.get<const ArmatureObject>(R.get<const SubElementOf>(e).Parent);
                    const auto &bone = R.get<const Armature>(object.Entity).Bones[index->Index];
                    const auto delta = At(e, R.get<const BoneDelta>(e), time);
                    local = ComposeWithDelta(bone.RestLocal, delta.Value);
                } else if (const auto *rest = ComposedLocal(R, e, LocalPose::Authored)) {
                    local = animation::EvaluatePose(rest, channels, time.value_or(0)).value_or(*rest);
                }
                result = ToAffine(local) * result;
                if (const auto *stack = R.try_get<const TransformStack>(e)) result = EvaluateStack(*stack, channels, time.value_or(0)).Value * result;
            }
            return result;
        };
        const auto focus = [&](std::optional<double> time) {
            const auto eye = world(camera, time);
            const float distance = Dot(world(base.FocusTarget, time).P - eye.P, RotationOf(eye) * vec3{0, 0, -1});
            if (distance > 0) return distance;
            auto c = base;
            if (fallback) animation::ApplyChannel(c, *fallback, time);
            return c.FocusDistance;
        };
        const auto attr = Attr(prim, "focusDistance", "float");
        Set(attr, focus({}));
        if (animation::Refine(times, focus, [&](double t, float d) { Set(attr, d, CodeOf(t)); }))
            Problem("Sampled nonlinear target focus for USD interpolation");
    }

    // Keep a single channel's keys in place. Only combined inputs and splines need a new timeline.
    void WriteSamples(AttributeSpec attr, const AnimationChannel *a, const AnimationChannel *b, bool discrete, auto put) {
        const auto &first = a ? *a : *b;
        std::vector<double> merged;
        if ((a && b) || first.Curve() || first.Interp == AnimationInterpolation::CubicSpline) {
            for (const auto *ch : {a, b}) {
                if (!ch) continue;
                // A vector attribute cannot carry one component's scalar spline.
                if (ch->Curve()) animation::RefineCurve<double>(*ch, (R.get<const TimelineRange>(state::Document).EndFrame - 1.) / CodesPerSecond, [&](double t, float) { merged.push_back(t); });
                else merged.append_range(ch->Times);
                if (ch->Interp == AnimationInterpolation::CubicSpline && !ch->Times.empty()) AddFrames(*ch, merged);
            }
            SortUnique(merged);
        }
        const auto &times = merged.empty() ? first.Times : merged;
        const auto held = [](const AnimationChannel *ch) { return ch && (ch->Interp == AnimationInterpolation::Step || ch->Target.Held()); };
        const bool step = !discrete && (held(a) || held(b));
        bool previous_blocked = false;
        for (size_t i = 0; i < times.size(); ++i) {
            const auto t = times[i];
            const auto code = CodeOf(t);
            const auto blocked = [&](const AnimationChannel *ch) { return ch && !ch->Blocks.empty() && ch->Blocked(ch->KeyIndex(t)); };
            if (i && step && !previous_blocked) put(std::nextafter(t, times[i - 1]), std::nextafter(code, CodeOf(times[i - 1])));
            previous_blocked = blocked(a) || blocked(b);
            if (previous_blocked) Block(attr, code);
            else put(t, code);
        }
    }

    // Author a property from one field, or two when USD combines independently keyed values.
    AttributeSpec WriteField(PrimSpec prim, std::string_view name, std::string_view type, const auto &base, const AnimationChannel *a, const AnimationChannel *b, auto value, bool nonlinear = false, double scale = 1) {
        auto attr = MakeAttribute(prim, name, type, name.starts_with(MeshEditorNamespace), false);
        if (a && a->Default == ChannelDefault::Blocked && (!b || b->Default == ChannelDefault::Blocked)) Block(attr);
        else if (!a || b || a->Default == ChannelDefault::Value) Set(attr, value(base));
        if (!a && !b) return attr;
        if (a && a->Curve() && !b && !nonlinear && (type == "float" || type == "double")) {
            WriteCurve(attr, *a, scale);
            return attr;
        }
        const auto sample = [&](double time) {
            auto v = base;
            if (a) animation::ApplyChannel(v, *a, time);
            if (b) animation::ApplyChannel(v, *b, time);
            return value(v);
        };
        const auto &channel = a ? *a : *b;
        if constexpr (std::same_as<decltype(value(base)), float>) {
            if ((b || nonlinear || channel.Interp == AnimationInterpolation::CubicSpline) && channel.Blocks.empty() && (!b || b->Blocks.empty())) {
                std::vector<double> times;
                for (const auto *ch : {a, b})
                    if (ch) animation::AppendTimes(times, *ch);
                if (animation::Refine(times, sample, [&](double t, float v) { Set(attr, v, CodeOf(t)); })) Problem(std::format("Sampled nonlinear {} for USD interpolation", name));
                return attr;
            }
        }
        WriteSamples(attr, a, b, channel.Target.Held(), [&](double t, double code) { Set(attr, sample(t), code); });
        return attr;
    }

    void WriteCamera(PrimSpec prim, state::Entity e) {
        using C = CameraOptics;
        const auto base = At(e, R.get<const C>(e));
        if (!base.Horizontal) PutCustom(prim, "aspectRatio", "float", 0.f);
        if (!std::isfinite(base.FarClip)) PutCustom(prim, "farClip", "float", base.FarClip);

        WriteField(prim, "projection", "token", base, ChannelOf(e, animation::Target<&CameraOptics::Parallel>()), nullptr, [](const C &c) { return Token{c.Parallel ? "orthographic" : "perspective"}; });
        WriteField(prim, "clippingRange", "float2", base, ChannelOf(e, animation::Target<&C::NearClip>()), ChannelOf(e, animation::Target<&C::FarClip>()), [](const C &c) {
            return Float2{c.NearClip, std::isfinite(c.FarClip) ? c.FarClip : float(CameraFarClip)};
        });
        CameraScalars(1, CodesPerSecond, [&]<auto M>(std::string_view name, double scale, auto fallback) {
            if (name == "focusDistance" && base.FocusTarget != state::Null && R.valid(base.FocusTarget)) return WriteFocus(prim, e, base);
            using T = decltype(fallback);
            const auto *key = ChannelOf(e, animation::Target<M>());
            const auto *height = base.Angular && (name == "focalLength" || name == "horizontalAperture") ? ChannelOf(e, animation::Target<&C::HalfHeight>()) : nullptr;
            WriteField(prim, name, std::same_as<T, double> ? "double" : "float", base, key, height, [&](const C &c) {
                const double v = name == "focalLength" ? c.FocalLength() : name == "horizontalAperture" ? c.HalfWidth() :
                                                                                                          c.*M;
                return T(v / scale); }, base.Angular && (name == "focalLength" || name == "horizontalAperture"), 1 / scale);
        });
        if (const auto *planes = R.try_get<const CameraPlanes>(e)) {
            auto attr = Attr(prim, "clippingPlanes", "float4[]");
            const auto put = [&](const auto &list, Time t) {
                std::vector<Float4> values;
                for (const auto &p : list) values.push_back({p.x, p.y, p.z, p.w});
                SetArray(attr, std::span<const Float4>{values}, t);
            };
            put(planes->Default, {});
            for (const auto &[time, list] : planes->Keys) put(list, CodeOf(time));
        }
    }

    std::map<state::Entity, std::string> CollectionGeometry;
    std::map<CollectionKey, std::string> CollectionSites;
    std::map<std::string, const SceneCollection *> SourceCollections;
    bool RenamedCollections{};

    std::string CollectionObject(state::Entity e, bool shape) const {
        if (shape)
            if (const auto at = CollectionGeometry.find(e); at != CollectionGeometry.end()) return at->second;
        if (const auto at = Paths.find(e); at != Paths.end()) return at->second;
        return {};
    }
    std::string ResolveTarget(const CollectionTarget &t, bool shape) const {
        if (t.Set.Owner == state::Null && t.Route.empty()) return t.Path;
        std::string path;
        if (t.Set.Owner != state::Null) {
            const auto it = CollectionSites.find(t.Set);
            if (it == CollectionSites.end()) return {};
            path = it->second;
        }
        for (auto e : std::views::reverse(t.Route)) {
            if (path.empty()) {
                path = CollectionObject(e, shape || !t.Path.empty());
                if (path.empty()) return {};
                continue;
            }
            const auto *instance = R.try_get<const ::Instance>(e);
            if (!instance || !Paths.contains(e)) return {};
            const auto base = PrototypePaths.find(instance->Primary().Subgraph);
            if (base == PrototypePaths.end() || !path.starts_with(base->second + "/")) return {};
            path = Paths.at(e) + path.substr(base->second.size());
        }
        return path + t.Path;
    }
    void WriteCollection(PrimSpec prim, const std::string &path, const std::string &name, CollectionRole role, const Collection &data, const SceneCollection *set) {
        if (set) {
            Apply(prim, "CollectionAPI:" + name);
            if (!set->DisplayName.empty())
                SetMetadata(MakeAttribute(prim, "collection:" + name, "opaque", false, true), "displayName", ScalarValue(set->DisplayName));
        }
        const auto prefix = "collection:" + name + ":";
        if (data.Mode != CollectionMode::Automatic || role == CollectionRole::Colliders) PutToken(prim, prefix + "mode", CollectionModes[uint32_t(data.Mode)]);
        if (data.Expand != Expansion::Prims) PutToken(prim, prefix + "expansionRule", ExpansionRules[uint32_t(data.Expand)]);
        if (data.IncludeRoot) Put(prim, prefix + "includeRoot", "bool", *data.IncludeRoot, true);
        auto fields = data.Transform([&](const CollectionTarget &target) {
            auto value = ResolveTarget(target, data.Expand == Expansion::Exact);
            if (value.empty()) Problem("Collection " + path + ".collection:" + name + " has a target outside the exported scene");
            return value;
        });
        const auto write = [&](const char *field, auto &values) {
            std::erase(values, std::string{});
            if (!values.empty()) Bind(prim, prefix + field, values);
        };
        write("includes", fields.Includes);
        write("excludes", fields.Excludes);
        if (!fields.Expression.empty()) Put(prim, prefix + "membershipExpression", "pathExpression", PathExpression{PrintPattern(fields.Expression, fields.References, path)}, true);
    }
    void WriteCollections() {
        if (R.view<const SceneCollection>().empty() && R.view<const LightLinks>().empty() && R.view<const PassCollections>().empty() && GroupPaths.empty()) return;
        for (const auto &job : Jobs)
            if (job.Geometry != job.Path) CollectionGeometry.emplace(job.Entity, job.Geometry);
        std::string scope;
        auto &sites = CollectionSites;
        for (auto e : R.view<const PassCollections>())
            for (auto role : PassRoles) sites.emplace(CollectionKey{e, role}, CollectionPath(R, {e, role}));
        for (auto e : SortedEntities(R.view<const SceneCollection>())) {
            const auto &set = R.get<const SceneCollection>(e);
            SourceCollections.emplace(CollectionPath(R, {e}, true), &set);
            RenamedCollections |= !set.SourceName.empty() && set.Name != set.SourceName;
            auto path = set.Site;
            if (set.Owner != state::Null) {
                path = CollectionObject(set.Owner, !set.Site.empty());
                if (path.empty()) continue;
                for (const auto &suffix : MaterialSubsetsOf(R, set.Owner).Paths)
                    if (set.Site.ends_with(suffix)) path += suffix;
            } else if (path.empty()) {
                if (scope.empty()) scope = UniquePath("", "Collections");
                path = scope;
            }
            sites.emplace(CollectionKey{e}, path + ".collection:" + set.Name);
        }
        for (const auto &[e, path] : Paths) {
            if (!R.all_of<SceneLight>(e)) continue;
            const auto owner = CollectionObject(e, true);
            sites.emplace(CollectionKey{e, CollectionRole::Receivers}, owner + ".collection:lightLink");
            sites.emplace(CollectionKey{e, CollectionRole::Casters}, owner + ".collection:shadowLink");
        }
        for (const auto &[id, path] : GroupPaths)
            if (const auto *filter = R.try_get<const CollisionFilter>(id); filter && filter->Members)
                sites.emplace(CollectionKey{id, CollectionRole::Colliders}, path + ".collection:colliders");
        for (const auto &[key, property] : sites) {
            const auto *data = DefinitionOf(R, key);
            if (!data || (CollectionDefaultsToAll(key.Role) && *data == Collection{})) continue;
            const auto path = property.substr(0, property.find('.'));
            const auto existing = PrimAt(S, path);
            WriteCollection(existing ? *existing : DefinePrim(S, path, "Scope"), path, std::string{CollectionName(property)}, key.Role, *data, key.Role == CollectionRole::Named ? &R.get<const SceneCollection>(key.Owner) : nullptr);
        }
        for (const auto &[owner, path] : Paths) {
            const auto *bindings = R.try_get<const ObjectMaterialVariants>(owner);
            if (!bindings || bindings->Site.empty()) continue;
            for (auto opinions : bindings->Site | std::views::chunk_by([](const auto &a, const auto &b) { return a.Slot == b.Slot; })) {
                const auto slot = opinions.front().Slot;
                const auto prim = PrimAt(S, slot ? CollectionObject(owner, true) + MaterialSubsetsOf(R, owner).Path(slot) : path);
                if (!prim) continue;
                Apply(*prim, "MaterialBindingAPI");
                std::vector<std::string> order;
                for (const auto &binding : opinions) {
                    std::vector<std::string> targets;
                    if (binding.Set != state::Null) {
                        const auto set = sites.find({binding.Set});
                        if (set == sites.end()) {
                            Problem("Missing collection for " + path + "." + binding.Relationship);
                            continue;
                        }
                        targets.push_back(set->second);
                        order.push_back(binding.Relationship);
                    }
                    if (binding.Material != state::Null && R.valid(binding.Material)) targets.push_back(MaterialPath(binding.Material));
                    const auto rel = MakeRelationship(*prim, binding.Relationship, false);
                    SetTargets(rel, targets);
                    if (binding.Strong) SetMetadata(rel, "bindMaterialAs", ScalarValue(Token{"strongerThanDescendants"}));
                }
                if (order.empty()) continue;
                auto &metadata = S.Specs[prim->Index].Metadata;
                auto &names = metadata.try_emplace("propertyOrder", Value{.Type = UsdStorageTokenList, .IsArray = true}).first->second.Texts;
                auto next = order.begin();
                for (auto &name : names)
                    if (name.starts_with("material:binding:collection:") && next != order.end()) name = *next++;
                names.insert(names.end(), next, order.end());
            }
        }
    }
    void WriteMeshLight(PrimSpec prim, state::Entity e, MaterialSync mode) {
        std::optional<MaterialSync> fallback;
        if (const auto *kept = R.try_get<const KeptPrims>(e)) {
            for (const auto &[path, data] : kept->Prims) {
                if (data.Type != "Mesh") continue;
                const auto api = std::ranges::find_if(data.ApiSchemas, MeshLightSchema);
                if (api == data.ApiSchemas.end()) continue;
                if (data.Properties.contains("light:materialSyncMode")) return;
                fallback = *api == "LightAPI" ? MaterialSync::LightOnly : MaterialSync::TintByMaterialGlow;
                break;
            }
        }
        if (!fallback) Apply(prim, "MeshLightAPI");
        if (mode != fallback) PutToken(prim, "light:materialSyncMode", SyncModes[uint32_t(mode)]);
    }
    void WriteLight(PrimSpec prim, state::Entity e) {
        using L = SceneLight;
        const auto light = At(e, R.get<const L>(e));
        if (light.Type == LightType::Mesh) WriteMeshLight(prim, e, light.Sync);
        bool shaping = false, shadow = false;
        auto write = [&]<auto M>(std::string_view name, std::string_view type, auto convert, bool skip = false, double factor = 1) -> std::optional<AttributeSpec> {
            const auto *ch = ChannelOf(e, animation::Target<M>());
            if (!ch && skip) return {};
            shaping |= name.starts_with("inputs:shaping:");
            shadow |= name.starts_with("inputs:shadow:");
            const auto attr = WriteField(prim, name, type, light, ch, nullptr, [&](const L &l) { return convert(l.*M); }, false, factor);
            if (type == "color3f") SetMetadata(attr, "colorSpace", ScalarValue(Token{"lin_rec709_scene"}));
            return attr;
        };
        LightFields(light, 1, [&]<auto M>(std::string_view name, auto fallback, double scale) {
            const bool optional = name.starts_with("inputs:shaping:") || name.starts_with("inputs:shadow:") || name == "mesheditor:range";
            const bool skip = optional && light.*M == fallback && name != "inputs:shaping:cone:angle" && name != "mesheditor:innerAngle";
            if constexpr (std::same_as<decltype(fallback), vec3>) write.template operator()<M>(name, "color3f", [](vec3 c) { return ToFloat3(c); }, skip);
            else if constexpr (std::same_as<decltype(fallback), bool>) write.template operator()<M>(name, "bool", [](uint32_t b) { return bool(b); }, skip);
            else write.template operator()<M>(name, "float", [&](float f) { return scale == 1 ? f : Solve(double(f) / scale, [&](float x) { return float(x * scale) == f; }); }, skip, 1 / scale);
        });
        if (light.HasCone() && !light.SmoothCone) {
            WriteField(prim, "inputs:shaping:cone:softness", "float", light, ChannelOf(e, animation::Target<&L::InnerConeAngle>()), ChannelOf(e, animation::Target<&L::OuterConeAngle>()), [](const L &l) { return l.OuterConeAngle > 0 ? std::clamp(1 - l.InnerConeAngle / l.OuterConeAngle, 0.f, 1.f) : 0.f; }, true);
        }
        if (const auto *assets = R.try_get<const LightAssets>(e)) {
            const auto asset = [&](const std::string &file) { return AssetPath{file.empty() ? std::string{} : AssetOf(file), ""}; };
            const auto profile = [&](uint32_t i) {
                if (!i) return AssetPath{"", ""};
                const auto file = project::ResolveAsset(R, assets->Profiles.at(i - 1)).string();
                if (!Package) return asset(file);
                Problem("USDZ cannot embed the external photometric profile " + file);
                return AssetPath{file, ""};
            };
            write.template operator()<&L::Profile>("inputs:shaping:ies:file", "asset", profile, !light.Profile);
            if (!assets->Images.empty() && light.UsesImage()) {
                const auto file = [&](uint32_t i) { return i ? ImageFile(R, assets->Images.at(i - 1).ImageEntity) : std::string{}; };
                if (auto map = write.template operator()<&L::Map>("inputs:texture:file", "asset", [&](uint32_t i) { return asset(file(i)); }, !light.Map)) {
                    const auto &space = assets->Images.at(light.Map ? light.Map - 1 : 0).ColorSpace;
                    if (!space.empty()) SetMetadata(*map, "colorSpace", ScalarValue(Token{std::string{mx::ColorInteropName(space)}}));
                    if (auto image = file(light.Map); !image.empty()) PutHeldImage(prim, image);
                }
            }
        }
        if (light.Type == LightType::Dome) {
            write.template operator()<&L::Mapping>("inputs:texture:format", "token", [](uint32_t i) { return Token{std::string{LightMaps[i]}}; });
            if (VersionedDome(light)) Put(prim, "poleAxis", "token", Token{std::string{DomePoles[uint32_t(light.Pole)]}}, true);
        }
        if (shaping) {
            Apply(prim, "ShapingAPI");
            if (!light.HasCone()) Put(prim, "inputs:shaping:cone:angle", "float", 180.f);
        }
        if (shadow) Apply(prim, "ShadowAPI");
    }

    void WriteDome(state::Entity scene) {
        if (!R.all_of<ImageLight>(scene)) return;
        const auto light = At(scene, R.get<const ImageLight>(scene));
        if (std::holds_alternative<PrefilteredImageLight>(light.Source)) return Problem("Image lights of prefiltered cubemaps are left out");
        std::string path = "/Environment";
        if (const auto *kept = R.try_get<const KeptPrims>(scene)) {
            for (const auto &[kept_path, prim] : kept->Prims) {
                if (prim.Type == "DomeLight" || prim.Type == "DomeLight_1") path = kept_path;
            }
        }
        Used.insert(path);
        const auto prim = DefinePrim(S, path, "DomeLight");
        PutCustom(prim, "sceneWorld", "bool", true);
        Apply(prim, "ShadowAPI");
        Put(prim, "inputs:shadow:enable", "bool", false);
        const auto orient = [](const ImageLight &l) { return Normalize(ToQuat(Transpose(ToMat3(l.Rotation)) * DomeToImage)); };
        std::vector<AnimationClip> turns;
        if (const auto *keyed = ChannelOf(scene, animation::Target<&ImageLight::Rotation>())) {
            // Key the prim's orientation at the rotation's key times.
            const TransformOp op{uint32_t(CompactOffset(OpKind::Orient)), OpKind::Orient, CompactPrecision(OpKind::Orient)};
            const bool held = keyed->Interp == AnimationInterpolation::Step;
            AnimationChannel channel{.Target = OpTarget(op), .Interp = held ? AnimationInterpolation::Step : AnimationInterpolation::Linear, .Default = keyed->Default, .Times = keyed->Times, .Blocks = keyed->Blocks};
            auto previous = orient(light);
            for (const auto time : keyed->Times) {
                auto q = orient(At(scene, R.get<const ImageLight>(scene), time));
                if (Dot(previous, q) < 0) q = -q;
                channel.Values().insert(channel.Values().end(), {q.x, q.y, q.z, q.w});
                previous = q;
            }
            turns.push_back({*ActiveAnimation, {std::move(channel)}});
        }
        WriteTransform(prim, state::Null, Transform{.R = orient(light)}, nullptr, false, turns);
        const auto color = WriteField(prim, "inputs:color", "color3f", light, ChannelOf(scene, animation::Target<&ImageLight::Tint>()), nullptr, [](const ImageLight &l) { return ToFloat3(l.Tint); });
        SetMetadata(color, "colorSpace", ScalarValue(Token{"lin_rec709_scene"}));
        const auto *image = std::get_if<LightTexture>(&light.Source);
        if (image) {
            const auto file = ImageFile(R, image->ImageEntity);
            const auto texture = Attr(prim, "inputs:texture:file", "asset");
            Set(texture, AssetPath{AssetOf(file), ""});
            if (!image->ColorSpace.empty()) SetMetadata(texture, "colorSpace", ScalarValue(Token{std::string{mx::ColorInteropName(image->ColorSpace)}}));
            PutHeldImage(prim, file);
        }
        WriteField(prim, "inputs:intensity", "float", light, ChannelOf(scene, animation::Target<&ImageLight::Intensity>()), nullptr, [](const ImageLight &l) { return l.Intensity; });
    }

    state::Entity ImageOf(const std::string &file) const {
        const auto it = Images.ByFile.find(file);
        return it == Images.ByFile.end() ? state::Null : it->second;
    }
    // Preserve distinct image names and embedding outside packages in custom attributes.
    void PutHeldImage(PrimSpec prim, const std::string &file, std::string_view prefix = {}) {
        const auto asset = AssetOf(file);
        const auto e = ImageOf(file);
        if (e == state::Null) return;
        const auto *image = R.try_get<const Image>(e);
        const auto &name = image ? image->Name : R.get<const Udim>(e).Name;
        if (name != std::filesystem::path{std::string{InnermostPath(asset)}}.filename().string()) PutCustom(prim, std::format("{}imageName", prefix), "string", name);
        if (!Package && (image ? std::holds_alternative<std::vector<std::byte>>(image->Source) : R.get<const Udim>(e).Pattern.empty())) PutCustom(prim, std::format("{}imageEmbedded", prefix), "bool", true);
    }

    std::optional<vec4> DisplayColorOf(state::Entity material) const {
        const auto &record = GetMaterials(R)[R.get<const Material>(material).Index];
        if (!record.DisplayFallback || animation::ActiveClip(R, material)) return {};
        return record.BaseColorFactor;
    }

    std::string MaterialPath(state::Entity material) {
        if (const auto found = MaterialPaths.find(material); found != MaterialPaths.end()) return found->second;
        // Share one Material prim for sides differing only in doubleSided.
        // Import creates adjacent materials in single- then double-sided order.
        const auto &m = R.get<const Material>(material);
        const auto &records = GetMaterials(R);
        const bool double_sided = records[m.Index].DoubleSided != 0u;
        if (MaterialOrder.empty()) {
            MaterialOrder = R.view<const Material>() | std::ranges::to<std::vector>();
            std::ranges::sort(MaterialOrder);
        }
        const auto at = std::ranges::lower_bound(MaterialOrder, material);
        const auto other = double_sided ? (at == MaterialOrder.begin() ? state::Null : *std::prev(at)) : (std::next(at) == MaterialOrder.end() ? state::Null : *std::next(at));
        if (const auto found = other == state::Null ? MaterialPaths.end() : MaterialPaths.find(other); found != MaterialPaths.end()) {
            const auto &o = R.get<const Material>(other);
            const auto *source = R.try_get<const MaterialSource>(material), *other_source = R.try_get<const MaterialSource>(other);
            const auto *kept = R.try_get<const KeptPrims>(material), *other_kept = R.try_get<const KeptPrims>(other);
            const auto animated = [&](state::Entity e) {
                const auto *program = R.try_get<const graph::MaterialProgram>(e);
                return ClipOf(e) || (program && std::ranges::any_of(program->Bindings, [&](const auto &binding) { return binding.Channel(R); }));
            };
            auto sided = records[m.Index];
            sided.DoubleSided = records[o.Index].DoubleSided;
            if (o.Name == m.Name && bool(records[o.Index].DoubleSided) != double_sided && std::memcmp(&sided, &records[o.Index], sizeof sided) == 0 && ColoredMaterials.contains(material) == ColoredMaterials.contains(other) &&
                !animated(material) && !animated(other) && graph::MaterialXOf(R, material, sided) == graph::MaterialXOf(R, other, records[o.Index]) &&
                (source && other_source ? *source == *other_source : source == other_source) && (kept && other_kept ? *kept == *other_kept : kept == other_kept)) {
                MaterialPaths.emplace(material, found->second);
                return found->second;
            }
        }
        // Choose the first scope with the material name available.
        std::string path;
        auto &n = NextScopes[PrimName(m.Name)];
        for (; path.empty() || Used.contains(path); ++n) {
            const auto scope = n == 0 ? std::string{"/Materials"} : std::format("/Materials_{}", n);
            if (Used.contains(scope) && !MaterialScopes.contains(scope)) continue;
            if (MaterialScopes.insert(scope).second) {
                DefinePrim(S, scope, "Scope");
                Used.insert(scope);
            }
            path = std::format("{}/{}", scope, PrimName(m.Name));
        }
        Used.insert(path);
        MaterialPaths.emplace(material, path);
        const auto prim = DefinePrim(S, path, "Material");
        PutDisplayName(prim, path, m.Name);
        const auto rest = At(material, records[m.Index]);
        graph::MaterialXAuthoring authoring{.DisplayColor = ColoredMaterials.contains(material)};
        auto document = graph::MaterialXOf(R, material, rest, &Images, &authoring);
        if (!document) {
            Error = std::format("Cannot export material '{}': {}", m.Name, document.error());
            return path;
        }
        WriteNetwork(prim, path, material, *document, authoring);
        if (PreviewSize) {
            if (std::ranges::any_of(authoring.Samples, [](const auto &entry) { return !entry.second.Read; })) Problem(std::format("Preview Surface bakes animated graph inputs of '{}' at the current frame", m.Name));
            const auto &d = document->Displacement;
            if (!d.empty() && d.front().Type == mx::Type::Vector3 && std::holds_alternative<mx::Value>(d.front().Source)) Problem(std::format("Preview Surface omits vector displacement on '{}'", m.Name));
            if (!document->Shader.empty()) Previews.emplace(path, Preview{material, !d.empty() && d.front().Type == mx::Type::Float});
        }
        return path;
    }

    PrimSpec Shader(std::string_view path, std::string_view id) const {
        const auto prim = DefinePrim(S, path, "Shader");
        Put(prim, "info:id", "token", Token{std::string{id}}, true);
        return prim;
    }

    // Write an own node as a node graph of the MaterialX nodes that implement it.
    PrimSpec OwnNode(const std::string &path, uint32_t declaration, const mx::Graph &graph) const {
        const auto &lib = mx::Libraries();
        const auto &d = lib.Declarations[declaration];
        const auto holder = DefinePrim(S, path, "NodeGraph");
        Set(MakeAttribute(holder, OwnNodeName, "token", true, true), Token{d.Name});
        for (const auto &port : d.Inputs) SetValue(Attr(holder, std::format("inputs:{}", port.Name), ShadeTypeName(port.Type)), *ShadeValue(port.Type, port.Default));
        const auto node_path = [&](uint32_t n) { return std::format("{}/{}", path, PrimName(graph.Nodes[n].Name)); };
        const auto put = [&](PrimSpec prim, std::string_view name, mx::Type type, const mx::Source &source) {
            const auto attribute = Attr(prim, name, ShadeTypeName(type));
            if (const auto *value = std::get_if<mx::Value>(&source)) SetValue(attribute, *ShadeValue(type, *value));
            else if (const auto *from = std::get_if<mx::NodeOutput>(&source)) SetConnections(attribute, std::array{std::format("{}.outputs:{}", node_path(from->Node), lib.Declarations[graph.Nodes[from->Node].Declaration].Outputs[from->Output].Name)});
            else SetConnections(attribute, std::array{std::format("{}.inputs:{}", path, d.Inputs[std::get<mx::InterfaceInput>(source).Input].Name)});
        };
        for (uint32_t n = 0; n < graph.Nodes.size(); ++n) {
            const auto &node = graph.Nodes[n];
            const auto prim = Node(node_path(n), node.Declaration);
            for (const auto &input : node.Inputs) {
                const auto &port = lib.Declarations[node.Declaration].Inputs[input.Input];
                put(prim, std::format("inputs:{}", port.Name), port.Type, input.Source);
            }
        }
        for (uint32_t o = 0; o < d.Outputs.size(); ++o) put(holder, std::format("outputs:{}", d.Outputs[o].Name), d.Outputs[o].Type, graph.Outputs[o]);
        return holder;
    }

    PrimSpec Node(const std::string &path, uint32_t declaration) const {
        const auto &lib = mx::Libraries();
        if (const auto *graph = mx::OwnGraph(lib, declaration)) return OwnNode(path, declaration, *graph);
        const auto prim = Shader(path, lib.Declarations[declaration].Name);
        for (const auto &output : lib.Declarations[declaration].Outputs) Attr(prim, std::format("outputs:{}", output.Name), ShadeTypeName(output.Type));
        return prim;
    }

    // Sample varying literals at each key.
    // Omit default texture inputs on graph-free records and write all graph inputs to preserve explicit settings.
    void WriteNetwork(PrimSpec material, const std::string &path, state::Entity entity, const mx::MaterialDocument &document, const graph::MaterialXAuthoring &authoring) {
        const auto *source = R.try_get<const MaterialSource>(entity);
        const auto *metadata = R.try_get<const KeptPrims>(entity);
        const bool ops = R.all_of<graph::MaterialGraph>(entity);
        const auto &lib = mx::Libraries();
        const auto &graph = document.Graph;
        const auto kept = [&](std::string_view key) -> const KeptPrim * {
            if (!metadata) return nullptr;
            const auto found = metadata->Prims.find(std::string{key});
            return found == metadata->Prims.end() ? nullptr : &found->second;
        };
        const auto graph_path = path + "/NG";
        const auto *graph_metadata = kept(MaterialNodeGraphKey);
        if (!graph.Nodes.empty() || graph_metadata) WritePrimMetadata(DefinePrim(S, graph_path, "NodeGraph"), graph_metadata);
        const auto node_path = [&](uint32_t n) { return std::format("{}/{}", graph_path, PrimName(graph.Nodes[n].Name)); };
        const auto output_of = [&](const mx::NodeOutput &from) {
            const auto &outputs = lib.Declarations[graph.Nodes[from.Node].Declaration].Outputs;
            return std::format("{}.outputs:{}", node_path(from.Node), outputs[from.Output].Name);
        };
        const auto &record = GetMaterials(R)[R.get<const Material>(entity).Index];
        const auto &range = R.get<const TimelineRange>(state::Document);
        const auto channel = [&](uint32_t n, std::string_view name) {
            const auto it = authoring.Samples.find({n, name});
            return it == authoring.Samples.end() ? nullptr : it->second.A;
        };
        // Visit only the interval where this held filename is active. The first key extends back to the start.
        const auto write_file = [&](AttributeSpec attr, const std::string &file, uint32_t n, const AnimationChannel *ch = nullptr, size_t i = 0) {
            const bool timed = IsSequence(file);
            const bool copy = (Package || file.ends_with(']')) && (timed || (file.contains(UdimToken) && std::filesystem::path{file}.is_absolute()));
            const auto code = i ? Time{CodeOf(ch->Times[i - 1])} : Time{};
            // UsdUVTexture has no frameoffset, so a shifted origin requires concrete paths.
            const bool shifted = timed && range.StartFrame != 1 && lib.Declarations[graph.Nodes[n].Declaration].Node == "UsdUVTexture";
            if (!attr.Owner && !copy) return;
            const auto path = copy ? SequencePath(file) : AssetOf(file);
            if (attr.Owner) Set(attr, AssetPath{shifted && code ? FrameFile(path, int64_t(std::floor(*code))) : path, ""}, code);
            if (!copy && !shifted) return;
            if (!timed) return WriteMember(file, 0);
            if (ch && !i) return;
            const auto start = i > 1 ? std::max(double(range.StartFrame), *code) : double(range.StartFrame);
            const auto stop = ch && i < ch->Times.size() ? CodeOf(ch->Times[i]) : INFINITY;
            const auto reader = authoring.Readers.find(n);
            const auto member = [&](double frame, double t) {
                const auto f = reader == authoring.Readers.end() ? std::optional{int64_t(std::floor(frame))} : graph::ImageReader{R, reader->second, t}.Member(frame);
                if (f) WriteMember(file, *f);
            };
            for (double frame = std::ceil(start); frame <= range.EndFrame && frame < stop; ++frame) {
                if (shifted && attr.Owner && code != frame) Set(attr, AssetPath{FrameFile(path, int64_t(frame)), ""}, frame);
                if (copy) member(frame, animation::FrameSeconds(R, frame));
            }
            if (!copy) return;
            if (code && *code >= start && *code <= range.EndFrame) member(*code, ch->Times[i - 1]);
            for (auto name : {"frameoffset", "framerange", "frameendaction"}) {
                const auto *driver = channel(n, name);
                if (!driver) continue;
                const auto first = std::ranges::lower_bound(driver->Times, start, {}, [&](double t) { return CodeOf(t); });
                for (auto t = first; t != driver->Times.end() && CodeOf(*t) < stop && CodeOf(*t) <= range.EndFrame; ++t) member(CodeOf(*t), *t);
            }
        };
        const auto animate = [&](AttributeSpec attr, mx::Type type, const graph::MaterialXAuthoring::Field &field, uint32_t n, std::string_view name) {
            const auto &[read, a, b] = field;
            if (a && a->Target.Discrete()) {
                const auto put = [&](size_t i, Time code) {
                    const auto &choice = a->Choices()[i];
                    if (const auto *image = std::get_if<ImageRead>(&choice)) {
                        const auto e = image->ImageEntity;
                        const auto path = R.all_of<Udim>(e) ? Images.WriteTiles(R, e) : std::expected<std::string, std::string>{ImageFile(R, e)};
                        if (!path) {
                            Error = path.error();
                            return;
                        }
                        write_file(attr, *path, n, a, i);
                    } else if (a->Token || name == "sourceColorSpace") Set(attr, Token{std::get<std::string>(choice)}, code);
                    else Set(attr, std::get<std::string>(choice), code);
                };
                if (a->Default == ChannelDefault::Blocked) Block(attr);
                else if (a->Default == ChannelDefault::Value) put(0, {});
                for (size_t i = 0; i < a->Times.size(); ++i) {
                    const auto code = CodeOf(a->Times[i]);
                    if (a->Blocked(i)) Block(attr, code);
                    else put(i + 1, code);
                }
                return;
            }
            const auto put = [&](Time seconds, Time code) {
                if (read) {
                    auto at = record;
                    if (a) animation::ApplyChannel(at, *a, seconds);
                    if (b) animation::ApplyChannel(at, *b, seconds);
                    SetValue(attr, *ShadeValue(type, read(at)), code);
                } else {
                    std::vector<uint32_t> words(a->Target.Count);
                    animation::SampleField(*a, seconds, words.data());
                    SetValue(attr, *ShadeValue(type, mx::Value{std::move(words)}), code);
                }
            };
            if (a && a->Default == ChannelDefault::Blocked && !b) Block(attr);
            else if ((a && a->Default == ChannelDefault::Value) || (b && b->Default == ChannelDefault::Value)) put({}, {});
            if (a && a->Curve() && !b && type == mx::Type::Float) return WriteCurve(attr, *a);
            WriteSamples(attr, a, b, type == mx::Type::Integer || type == mx::Type::Boolean, put);
        };
        struct InterfaceInput {
            unsigned Uses{};
            std::string Name;
        };
        std::map<const AnimationChannel *, InterfaceInput> shared;
        for (const auto &[key, field] : authoring.Samples)
            if (field.A && field.A->Target.Discrete()) ++shared[field.A].Uses;
        uint32_t inputIndex = 0;
        std::vector<std::string> outputs(document.Outputs.size());
        const auto write = [&](PrimSpec prim, uint32_t n, std::string_view name, mx::Type type, const auto &source, const mx::Value *fallback, std::string_view space = {}, bool extension = false) {
            const auto *value = std::get_if<mx::Value>(&source);
            const auto sample = authoring.Samples.find({n, name});
            const bool animated = sample != authoring.Samples.end();
            if (!animated && value && fallback && *value == *fallback) return;
            const auto storage = name == "sourceColorSpace" || (animated && sample->second.A && sample->second.A->Token) ? "token" : ShadeTypeName(type);
            const auto attribute = extension ? Custom(prim, name, storage) : Attr(prim, std::format("inputs:{}", name), storage);
            if (value) {
                if (animated) {
                    const auto *ch = sample->second.A;
                    if (auto it = shared.find(ch); it != shared.end() && it->second.Uses > 1) {
                        auto &target = it->second.Name;
                        if (target.empty()) {
                            target = std::format("inputs:{}_{}", name, inputIndex++);
                            animate(Attr(*PrimAt(S, graph_path), target, storage), type, sample->second, n, name);
                        } else if (type == mx::Type::Filename) {
                            // Another reader can reach different sequence members through its own offset.
                            for (size_t i = 1; i < ch->Choices().size(); ++i) write_file({}, ImageFile(R, std::get<ImageRead>(ch->Choices()[i]).ImageEntity), n, ch, i);
                        }
                        SetConnections(attribute, std::array{graph_path + "." + target});
                    } else animate(attribute, type, sample->second, n, name);
                } else if (auto shade = ShadeValue(type, *value)) {
                    if (type == mx::Type::String && !shade->Texts.front().empty() && (name == "geomprop" || name == "varname" || name.ends_with("_field"))) shade->Texts.front() = PropertyName(shade->Texts.front());
                    if (type == mx::Type::Filename) {
                        PutHeldImage(prim, shade->Texts.front());
                        write_file(attribute, shade->Texts.front(), n);
                    } else SetValue(attribute, *shade);
                }
            } else if constexpr (std::same_as<std::remove_cvref_t<decltype(source)>, mx::Source>) {
                if (const auto *from = std::get_if<mx::NodeOutput>(&source)) SetConnections(attribute, std::array{output_of(*from)});
            } else SetConnections(attribute, std::array{outputs[std::get<uint32_t>(source)]});
            if (!space.empty()) SetMetadata(attribute, "colorSpace", ScalarValue(Token{std::string{space}}));
        };
        for (uint32_t n = 0; n < graph.Nodes.size(); ++n) {
            const auto &node = graph.Nodes[n];
            const auto &d = lib.Declarations[node.Declaration];
            const auto prim = Node(node_path(n), node.Declaration);
            if (const auto metadata = authoring.ShaderMetadata.find(n); metadata != authoring.ShaderMetadata.end()) WritePrimMetadata(prim, metadata->second);
            // The first exported time code opens at display frame one. Keep the sequence on its original member.
            const auto reader = authoring.Readers.find(n);
            const bool shift = range.StartFrame != 1 && (d.Node == "image" || d.Node == "tiledimage") &&
                reader != authoring.Readers.end() && graph::ImageReader{R, reader->second}.UsesSequence();
            for (const auto &[index, source, space] : node.Inputs) {
                const auto &port = d.Inputs[index];
                if (!shift || port.Name != "frameoffset") write(prim, n, port.Name, port.Type, source, ops || !space.empty() ? nullptr : &port.Default, space);
            }
            if (shift) {
                const auto attr = Attr(prim, "inputs:frameoffset", "int");
                const auto *ch = channel(n, "frameoffset");
                const auto put = [&](Time t, Time code) {
                    const auto offset = !t && ch ? int(ch->WideRest) : graph::ImageReader{R, reader->second, t}.Offset();
                    Set(attr, int32_t(offset + int64_t(range.StartFrame) - 1), code);
                };
                put({}, {});
                if (ch) WriteSamples(attr, ch, nullptr, true, put);
            }
            for (const auto &[index, source, _] : node.Extensions) {
                if (d.Node == "UsdUVTexture") {
                    if (authoring.Samples.contains({n, "sourceColorSpace"})) write(prim, n, "sourceColorSpace", mx::Type::String, source, nullptr);
                    else PutToken(prim, "inputs:sourceColorSpace", "auto", false);
                    continue;
                }
                const auto &[name, type] = mx::ExtensionInputs(d.Node)[index];
                write(prim, n, name, type, source, nullptr, {}, true);
            }
        }
        for (uint32_t o = 0; o < document.Outputs.size(); ++o) {
            const auto &[name, type] = document.Outputs[o];
            const auto attribute = Attr(*PrimAt(S, graph_path), std::format("outputs:{}", name), ShadeTypeName(type));
            outputs[o] = std::format("{}.outputs:{}", graph_path, name);
            SetConnections(attribute, std::array{output_of(std::get<mx::NodeOutput>(graph.Outputs[o]))});
        }
        if (!document.Displacement.empty()) {
            const auto disp_path = path + "/Displacement";
            const auto disp = Shader(disp_path, document.Displacement.front().Type == mx::Type::Float ? "ND_displacement_float" : "ND_displacement_vector3");
            for (const auto &s : document.Displacement) write(disp, InvalidOffset, s.Name, s.Type, s.Source, nullptr);
            Attr(disp, "outputs:displacement", "token");
            SetConnections(Attr(material, "outputs:mtlx:displacement", "token"), std::array{disp_path + ".outputs:displacement"});
        }
        if (document.Volume) SetConnections(Attr(material, "outputs:mtlx:volume", "token"), std::array{outputs[*document.Volume]});
        if (document.Shader.empty()) return;
        const auto surface_path = path + "/Surface";
        const auto surface = Shader(surface_path, document.Shader);
        WritePrimMetadata(surface, kept(SurfaceShaderKey));
        Attr(surface, "outputs:out", "token");
        for (const auto &s : document.Surface) write(surface, InvalidOffset, s.Name, s.Type, s.Source, nullptr);
        for (const auto &s : document.Extensions) write(surface, InvalidOffset, s.Name, s.Type, s.Source, nullptr, {}, true);
        // Preserve uncomputed shader values without their connections.
        if (source && source->Shader == document.Shader) {
            for (const auto &kept : source->Inputs) {
                if (kept.Connected) {
                    Problem(std::format("The material {} exports without the connection of its input {}, which it does not compute", document.Name, kept.Name));
                    continue;
                }
                auto type = mx::Type::Boolean;
                while (type != mx::Type::MultiOutput && mx::Name(type) != kept.Type) type = mx::Type(uint32_t(type) + 1u);
                const auto value = type == mx::Type::MultiOutput ? std::nullopt : ShadeValue(type, kept.Words.empty() ? mx::Value{kept.Text} : mx::Value{kept.Words});
                if (value) SetValue(Attr(surface, std::format("inputs:{}", kept.Name), ShadeTypeName(type)), *value);
            }
        }
        std::string output = std::format("{}.outputs:out", surface_path);
        if (graph_metadata && graph.Nodes.empty()) {
            SetConnections(Attr(*PrimAt(S, graph_path), "outputs:surface", "token"), std::array{output});
            output = std::format("{}.outputs:surface", graph_path);
        }
        SetConnections(Attr(material, "outputs:mtlx:surface", "token"), std::array{output});
    }

    std::vector<const AnimationChannel *> MaterialChannels(state::Entity material) const {
        return ChannelsOf(material) | std::views::filter([](const AnimationChannel *c) { return c->Target.Component == animation::StoreOf<PBRMaterial>() && c->Rest.size() == c->Target.Count; }) | std::ranges::to<std::vector>();
    }

    // Use UsdUVTexture for source and baked preview inputs and sample transforms at key times.
    void WritePreview(const std::string &path, const Preview &preview_info, const graph::MaterialBake &bake, const graph::BakedInputs &inputs, bool derived, const PBRMaterial &m, std::span<const std::pair<double, PBRMaterial>> keyed_models) {
        const auto material = *PrimAt(S, path);
        const auto material_entity = preview_info.Material;
        const auto prefix = path + (derived ? "/Local" : "/");
        const auto surface_path = prefix + "PreviewSurface";
        const auto surface = Shader(surface_path, "UsdPreviewSurface");
        Attr(surface, "outputs:surface", "token");
        const auto &ports = SurfaceDeclaration(SurfaceModel::UsdPreview).Inputs;
        // Author a default and samples only when an input differs from its schema default or varies.
        const auto write = [&](PrimSpec prim, std::string_view name, std::string_view type, auto value, bool omit = false) {
            const auto rest = value(m);
            const bool varying = std::ranges::any_of(keyed_models, [&](const auto &k) { return value(k.second) != rest; });
            if (omit && !varying) return;
            const auto attribute = Attr(prim, std::format("inputs:{}", name), type);
            Set(attribute, rest);
            if (varying)
                for (const auto &[code, record] : keyed_models) Set(attribute, value(record), code);
        };
        const auto literal = [&](std::string_view name, std::string_view type, auto value) {
            const auto &port = *std::ranges::find(ports, name, &mx::Port::Name);
            write(surface, name, type, value, graph::MatchesDefault(port, value(m)));
        };
        const auto uvs = TextureUvNames(R);
        const auto primvar = [&](const std::string &reader_path, std::string_view type, const std::string &property, std::optional<Value> fallback = {}) {
            const auto prim = Shader(reader_path, std::format("UsdPrimvarReader_{}", type));
            Put(prim, "inputs:varname", "string", PropertyName(property));
            if (fallback) SetValue(Attr(prim, "inputs:fallback", type), *fallback);
            Attr(prim, "outputs:result", type);
            return reader_path + ".outputs:result";
        };
        std::map<std::string, std::string, std::less<>> readers;
        const auto reader = [&](const std::string &uv) {
            const auto index = readers.size();
            auto [it, first] = readers.try_emplace(uv);
            if (first) it->second = primvar(std::format("{}PrimvarReader{}", prefix, index), "float2", uv);
            return it->second;
        };
        uint32_t textures = 0;
        constexpr std::string_view wrap_tokens[]{"clamp", "black", "mirror", "repeat"};
        const auto identity = [](const TextureInfo &t) { return t.UvOffset == vec2{0} && t.UvScale == vec2{1} && t.UvRotation == 0; };
        // Use UsdTransform2d for any nonidentity sample and match the MaterialX V-up transform.
        uint32_t transforms = 0;
        const auto coordinates = [&](const TextureInfo &t) {
            const auto offset = size_t(reinterpret_cast<const std::byte *>(&t) - reinterpret_cast<const std::byte *>(&m));
            const auto at = [&](const PBRMaterial &record) {
                TextureInfo out;
                std::memcpy(&out, reinterpret_cast<const std::byte *>(&record) + offset, sizeof out);
                return out;
            };
            if (identity(t) && std::ranges::all_of(keyed_models, [&](const auto &k) { return identity(at(k.second)); })) return reader(uvs[t.TexCoord]);
            const auto transform_path = std::format("{}Transform{}", prefix, transforms++);
            const auto prim = Shader(transform_path, "UsdTransform2d");
            SetConnections(Attr(prim, "inputs:in", "float2"), std::array{reader(uvs[t.TexCoord])});
            Attr(prim, "outputs:result", "float2");
            write(prim, "rotation", "float", [&](const auto &record) { return float(at(record).UvRotation * 180 / std::numbers::pi); });
            write(prim, "scale", "float2", [&](const auto &record) { const auto s = at(record).UvScale; return Float2{s.x, s.y}; });
            write(prim, "translation", "float2", [&](const auto &record) {
                const auto x = at(record);
                return Float2{std::sin(x.UvRotation) * x.UvScale.y + x.UvOffset.x, 1.f - std::cos(x.UvRotation) * x.UvScale.y - x.UvOffset.y};
            });
            return std::format("{}.outputs:result", transform_path);
        };
        const auto texture = [&](const std::string &file, const std::string &st, TextureSampling sampling, auto scale, auto bias) {
            const auto texture_path = std::format("{}Texture{}", prefix, textures++);
            const auto prim = Shader(texture_path, "UsdUVTexture");
            Put(prim, "inputs:file", "asset", AssetPath{AssetOf(file), ""});
            PutHeldImage(prim, file);
            PutToken(prim, "inputs:sourceColorSpace", sampling.Srgb ? "sRGB" : "raw", false);
            PutToken(prim, "inputs:wrapS", wrap_tokens[uint32_t(sampling.WrapS)], false);
            PutToken(prim, "inputs:wrapT", wrap_tokens[uint32_t(sampling.WrapT)], false);
            write(prim, "scale", "float4", scale, scale(m) == Float4{1, 1, 1, 1});
            write(prim, "bias", "float4", bias, bias(m) == Float4{});
            SetConnections(Attr(prim, "inputs:st", "float2"), std::array{st});
            return texture_path;
        };
        const auto image_of = [&](const TextureInfo &t) { return t.Slot == InvalidSlot ? std::string{} : ImageFile(R, ImageAt(R, t.Slot)); };
        const auto connect = [&](std::string_view input, std::string_view type, const std::string &texture_path, std::string_view output) {
            Attr(*PrimAt(S, texture_path), std::format("outputs:{}", output), output == "rgb" ? "float3" : "float");
            SetConnections(Attr(surface, std::format("inputs:{}", input), type), std::array{std::format("{}.outputs:{}", texture_path, output)});
        };
        // The MaterialX network keeps the graph. Give preview-only readers its evaluated inputs.
        const auto baked = [&](PbrInput input, std::string_view name, const char *type) {
            if (const auto read = bake.Primvars.find({material_entity, input}); read != bake.Primvars.end()) {
                const auto &[property, field, fallback] = read->second;
                const auto result = primvar(std::format("{}Read_{}", prefix, name), StorageNames[ShadeStorages[size_t(field)]], property, ShadeValue(field, fallback));
                SetConnections(Attr(surface, std::format("inputs:{}", name), type), std::array{result});
                return true;
            }
            const auto factor = [&](const auto &record) { return graph::PreviewScale(input, record); };
            const auto scaled = [&](Float4 value) {
                return [&, value](const auto &record) {
                    auto result = value;
                    for (auto &v : result) v *= factor(record);
                    return result;
                };
            };
            if (const auto read = bake.Textures.find({material_entity, input}); read != bake.Textures.end()) {
                const auto &tile = read->second;
                const auto source = texture(tile.File, reader(tile.Uv), UnpackSampling(tile.Sampling), scaled(tile.Scale), scaled(tile.Bias));
                Put(*PrimAt(S, source), "inputs:fallback", "float4", tile.Fallback);
                connect(name, type, source, tile.Channel);
                return true;
            }
            const auto found = std::ranges::find(inputs, input, &graph::BakedInput::Input);
            if (found == inputs.end()) return false;
            const auto &held = **found;
            const auto &values = held.Texels;
            const bool scalar = held.Components == 1;
            if (held.Width == 1) {
                if (scalar) literal(name, type, [&](const auto &record) { return values[0] * factor(record); });
                else literal(name, type, [&](const auto &record) { const auto s = factor(record); return Float3{values[0]*s, values[1]*s, values[2]*s}; });
                return true;
            }
            if (held.File.empty()) return false;
            Files.try_emplace(held.File, held.File);
            const auto scale = [&](const auto &record) {
                const auto c = held.ApplyBaseFactor ? record.BaseColorFactor : vec4{1};
                const auto s = factor(record);
                return scalar ? Float4{c.w * s, 1, 1, 1} : Float4{c.x * s, c.y * s, c.z * s, 1};
            };
            connect(name, type, texture(held.File, reader(held.Uv), {}, scale, scaled({})), scalar ? "r" : "rgb");
            return true;
        };
        const auto mapped = [&](std::string_view name, const char *type, const TextureInfo &image, std::string_view channel, auto scale, auto bias) {
            const auto file = image_of(image);
            if (file.empty()) return false;
            connect(name, type, texture(file, coordinates(image), UnpackSampling(image.Sampling), scale, bias), channel);
            return true;
        };
        const auto zero = [](const auto &) { return Float4{}; };
        const auto color_input = [&](PbrInput input, const char *name, const TextureInfo &image, auto value) {
            if (baked(input, name, "color3f")) return;
            const auto scale = [&](const auto &x) {
                const auto c = value(x);
                return Float4{c.x, c.y, c.z, 1};
            };
            if (!mapped(name, "color3f", image, "rgb", scale, zero))
                literal(name, "color3f", [&](const auto &x) { const auto c = value(x); return Float3{c.x, c.y, c.z}; });
        };
        const auto scalar = [&](PbrInput input, const TextureChannel &channel, auto value) {
            const auto name = SurfaceInputName(input, SurfaceModel::UsdPreview);
            if (baked(input, name, "float")) return;
            const bool occlusion = input == PbrInput::Occlusion && m.Model != SurfaceModel::UsdPreview;
            const auto uniform = [](float s) { return Float4{s, s, s, s}; };
            const auto scale = [&](const auto &x) { return uniform(value(x)); };
            const auto bias = [&](const auto &x) { return occlusion ? uniform(1 - value(x)) : Float4{}; };
            if (!mapped(name, "float", channel.Texture, std::string_view{"rgba"}.substr(uint32_t(channel.Channel), 1), scale, bias) && !occlusion) literal(name, "float", value);
        };
        SetConnections(Attr(material, "outputs:surface", "token"), std::array{std::format("{}.outputs:surface", surface_path)});
        // Even a mesh without UVs must override any displacement baked for the referenced material.
        if (preview_info.ScalarDisplacement) {
            if (!baked(PbrInput::Displacement, "displacement", "float")) literal("displacement", "float", [](const auto &x) { return x.Displacement * x.DisplacementScale; });
            Attr(surface, "outputs:displacement", "token");
            SetConnections(Attr(material, "outputs:displacement", "token"), std::array{surface_path + ".outputs:displacement"});
        }
        const bool unlit = UnlitSurface(m);
        const bool preview = m.Model == SurfaceModel::UsdPreview;
        color_input(PbrInput::BaseColor, unlit ? "emissiveColor" : "diffuseColor", m.BaseColorTexture, [](const auto &x) { return x.BaseColorFactor * graph::PreviewScale(PbrInput::BaseColor, x); });
        if (preview || m.AlphaMode == MaterialAlphaMode::Mask) literal("opacityThreshold", "float", [](const auto &x) { return x.AlphaCutoff; });
        if (preview || m.AlphaMode != MaterialAlphaMode::Opaque) scalar(PbrInput::Alpha, m.OpacityTexture, [](const auto &x) { return x.BaseColorFactor.w; });
        const auto presence = [preview](const auto &x) { return preview ? x.Presence != 0 : x.AlphaMode == MaterialAlphaMode::Blend; };
        write(surface, "opacityMode", "token", [&](const auto &x) { return Token{presence(x) ? "presence" : "transparent"}; }, !presence(m));
        if (preview) {
            literal("useSpecularWorkflow", "int", [](const auto &x) { return int(x.SpecularWorkflow); });
            color_input(PbrInput::SpecularColor, "specularColor", m.Specular.ColorTexture, [](const auto &x) { return x.Specular.ColorFactor; });
        }
        if (unlit) {
            Put(surface, "inputs:diffuseColor", "color3f", Float3{});
            Put(surface, "inputs:useSpecularWorkflow", "int", 1);
            return;
        }
        scalar(PbrInput::Metallic, m.MetallicTexture, [](const auto &x) { return x.MetallicFactor; });
        scalar(PbrInput::Roughness, m.RoughnessTexture, [](const auto &x) { return x.RoughnessFactor; });
        if (!baked(PbrInput::Normal, "normal", "normal3f"))
            mapped("normal", "normal3f", m.NormalTexture, "rgb", [](const auto &x) { return Float4{2 * x.NormalScale.x, 2 * x.NormalScale.y, 2, 1}; }, [](const auto &x) { return Float4{-x.NormalScale.x, -x.NormalScale.y, -1, 0}; });
        scalar(PbrInput::Occlusion, m.OcclusionTexture, [](const auto &x) { return x.OcclusionStrength; });
        color_input(PbrInput::Emissive, "emissiveColor", m.EmissiveTexture, [&](const auto &x) { return x.EmissiveFactor * graph::PreviewScale(PbrInput::Emissive, x); });
        if (!baked(PbrInput::Ior, "ior", "float")) literal("ior", "float", [](const auto &x) { return x.Ior; });
        scalar(PbrInput::Clearcoat, m.Clearcoat.Texture, [](const auto &x) { return x.Clearcoat.Factor; });
        scalar(PbrInput::ClearcoatRoughness, m.Clearcoat.RoughnessTexture, [](const auto &x) { return x.Clearcoat.RoughnessFactor; });
    }

    void WritePreviews(state::Registry &r) {
        // Bindings select the faces to bake, including subsets assigned by variants.
        std::vector<graph::BakedMaterial> bindings;
        const auto bind = [&](Preview &info, state::Entity mesh) -> graph::BakedMaterial & {
            const auto [it, added] = info.Meshes.try_emplace(mesh, bindings.size());
            if (added) bindings.push_back({info.Material, mesh, {}, {}, ColoredMaterials.contains(info.Material)});
            return bindings[it->second.Index];
        };
        for (const auto &[_, b] : PreviewBindings) bind(Previews.at(MaterialPaths.at(b.Material)), b.Mesh).Slots.push_back(b.Slot);
        for (auto &[_, info] : Previews)
            if (info.Meshes.empty() && (ColoredMaterials.contains(info.Material) || R.all_of<graph::MaterialProgram>(info.Material))) bind(info, state::Null);
        auto bake = graph::BakeMaterialInputs(r, PreviewSize, &Images, std::move(bindings));
        if (!bake.Error.empty()) {
            Error = std::move(bake.Error);
            return;
        }
        for (auto &problem : bake.Unbaked) Problem(std::move(problem));

        // Reference the original graph and override only the universal output when a bake differs.
        for (auto &[path, info] : Previews) {
            const auto m = At(info.Material, GetMaterials(R)[R.get<const Material>(info.Material).Index]);
            const auto channels = MaterialChannels(info.Material);
            std::vector<std::pair<double, PBRMaterial>> keyed_models;
            if (!channels.empty()) {
                // A rotated V-down texture transform has a nonlinear translation in USD.
                std::vector<double> times;
                ForEachTexture(m, [&](const TextureInfo &t) {
                    const auto rotation = animation::TextureTransformTargets(m, t).back().Offset;
                    for (const auto *channel : channels)
                        if (channel->Target.Offset == rotation && !channel->Times.empty() && channel->Interp != AnimationInterpolation::CubicSpline) AddFrames(*channel, times);
                });
                ForEachSample(channels, [&](double t, double code) { keyed_models.emplace_back(code, At(info.Material, m, t)); }, std::move(times));
            }
            const auto &open = m.OpenPbr;
            if (m.Anisotropy.Strength != 0 || m.Transmission.Factor != 0 || open.SubsurfaceWeight != 0 || open.FuzzWeight != 0 || m.Iridescence.Factor != 0 || m.Sheen.ColorFactor != vec3{} || m.GraphInputs & GraphDistribution)
                Problem(std::format("Preview Surface approximates the shading of '{}'. The MaterialX output retains its model", R.get<const Material>(info.Material).Name));
            if (info.Meshes.empty()) WritePreview(path, info, bake, {}, false, m, keyed_models);
            std::map<graph::BakedInputs, std::string> written;
            for (auto &[_, entry] : info.Meshes) {
                auto [it, first] = written.try_emplace(std::move(bake.Materials[entry.Index].Inputs), path);
                if (first) {
                    const bool derived = written.size() > 1;
                    if (derived) {
                        const auto &name = R.get<const Material>(info.Material).Name;
                        it->second = UniquePath("/Materials", PrimName(name) + "_baked");
                        const auto prim = DefinePrim(S, it->second, "Material");
                        PutDisplayName(prim, it->second, name);
                        AddReference(prim, "", path);
                    }
                    WritePreview(it->second, info, bake, it->first, derived, m, keyed_models);
                }
                entry.Path = it->second;
            }
        }
        for (const auto &[site, b] : PreviewBindings) {
            const auto &base = MaterialPaths.at(b.Material);
            const auto &path = Previews.at(base).Meshes.at(b.Mesh).Path;
            if (path != base) Bind(PrimSpec{&S, site.first}, site.second, std::array{path});
        }
    }

    // Preserve document material order through a relationship and unbound sides through a custom attribute.
    void WriteMaterials() {
        const auto materials = IndexedMaterials | std::views::filter([&](state::Entity e) { return e != state::Null && !DisplayColored.contains(e); }) | std::ranges::to<std::vector>();
        std::map<std::string, std::pair<bool, bool>> unbound;
        for (const auto material : materials) {
            if (MaterialPaths.contains(material)) continue;
            auto &[single, double_sided] = unbound[MaterialPath(material)];
            (DoubleSided(material) ? double_sided : single) = true;
        }
        for (const auto &[path, sides] : unbound) PutCustom(*PrimAt(S, path), "unboundSides", "token", Token{sides.first && sides.second ? "both" : sides.second ? "double" :
                                                                                                                                                                   "single"});
        std::vector<std::string> order;
        for (const auto material : materials) {
            if (const auto &path = MaterialPaths.at(material); order.empty() || order.back() != path) order.push_back(path);
        }
        if (!order.empty()) Bind(*PrimAt(S, "/Materials"), "mesheditor:materials", order);
    }

    void BindSurface(PrimSpec prim, std::string_view relationship, Binding binding) {
        const auto material = binding.Material;
        if (material == state::Null) return Bind(prim, relationship, {});
        Bind(prim, relationship, std::array{MaterialPath(material)});
        if (PreviewSize && Previews.contains(MaterialPaths.at(material)) && (ColoredMaterials.contains(material) || R.all_of<graph::MaterialProgram>(material))) PreviewBindings[{prim.Index, relationship}] = binding;
    }

    void BindMaterial(PrimSpec prim, state::Entity material, state::Entity mesh, uint32_t slot = 0) {
        if (material == state::Null || !R.valid(material)) return;
        if (const auto color = DisplayColorOf(material)) {
            DisplayColored.insert(material);
            if (AttributeOf(prim, "primvars:displayColor") || AttributeOf(prim, "primvars:displayOpacity")) {
                // Bind a surface-free Material when the display material of a failed binding ignores the primvars.
                const auto &record = GetMaterials(R)[R.get<const Material>(material).Index];
                if ((!record.MeshColor && AttributeOf(prim, "primvars:displayColor")) || (!record.MeshOpacity && AttributeOf(prim, "primvars:displayOpacity"))) {
                    if (UnreadMaterial.empty()) {
                        UnreadMaterial = UniquePath("", "UnreadMaterial");
                        DefinePrim(S, UnreadMaterial, "Material");
                    }
                    Apply(prim, "MaterialBindingAPI");
                    Bind(prim, "material:binding", std::array{UnreadMaterial});
                }
                return;
            }
            // Omit display colors matching Hydra defaults.
            const bool blends = GetMaterials(R)[R.get<const Material>(material).Index].AlphaMode == MaterialAlphaMode::Blend;
            if (*color == DisplayColorFallback && !blends) return;
            PutArray<Float3>(prim, "primvars:displayColor", "color3f[]", {Float3{color->x, color->y, color->z}});
            if (color->w < 1.f || blends) {
                PutArray<float>(prim, "primvars:displayOpacity", "float[]", {color->w});
            }
            return;
        }
        Apply(prim, "MaterialBindingAPI");
        BindSurface(prim, "material:binding", {material, mesh, slot});
    }
    bool DoubleSided(state::Entity material) const { return material != state::Null && R.valid(material) && GetMaterials(R)[R.get<const Material>(material).Index].DoubleSided != 0u; }
    void WriteSidedness(PrimSpec prim, state::Entity material) {
        if (DoubleSided(material)) Put(prim, "doubleSided", "bool", true, true);
    }

    template<AttributeScalar T> static auto AttributeValueOf(T value) {
        if constexpr (std::same_as<T, vec2>) return std::bit_cast<Float2>(value);
        else if constexpr (std::same_as<T, vec3>) return ToFloat3(value);
        else if constexpr (std::same_as<T, vec4>) return std::bit_cast<Float4>(value);
        else return value;
    }

    static std::string AttributeArrayType(UsdStorage storage, std::string_view name) {
        return storage == UsdStorageFloat3 && name == "displayColor" ? "color3f[]" : std::format("{}[]", StorageNames[storage]);
    }

    AttributeSpec PrimvarAttribute(PrimSpec prim, std::string_view name, std::string_view type, std::string_view interpolation) const {
        const auto attribute = Attr(prim, std::format("primvars:{}", PropertyName(name)), type);
        SetMetadata(attribute, "interpolation", ScalarValue(Token{std::string{interpolation}}));
        return attribute;
    }

    // OpenUSD 26.11 computes plane extents from the default dimensions even at a numeric time.
    void WritePlaneExtent(PrimSpec prim, const GprimShape &shape) {
        const auto e = shape.Generator;
        std::array<const AnimationChannel *, 2> drivers{};
        ShapeFields("Plane", [&](auto, ChannelTarget target, double) { drivers[target.Offset / sizeof(float)] = ChannelOf(e, target); });
        const auto [width, length] = drivers;
        if (!width && !length) return;
        const auto plane = At(e, r_get<primitive::Plane>(e));
        const auto attr = Attr(prim, "extent", "float3[]");
        const auto put = [&](vec2 half, Time time) {
            const auto xy = shape.Axis == "X" ? vec3{0, half.y, half.x} : shape.Axis == "Y" ? vec3{half.x, 0, half.y} :
                                                                                              vec3{half.x, half.y, 0};
            const std::array bounds{ToFloat3(-xy), ToFloat3(xy)};
            SetArray(attr, std::span<const Float3>{bounds}, time);
        };
        put(plane.HalfExtents, {});
        if (std::ranges::none_of(drivers, [](auto *ch) { return ch && (ch->Curve() || !ch->Blocks.empty() || ch->Interp != AnimationInterpolation::Linear); }))
            return WriteSamples(attr, width, length, false, [&](double t, double code) { put(At(e, plane, t).HalfExtents, code); });

        // A non-linear or blocked dimension needs a bound over the entire animation.
        auto half = plane.HalfExtents;
        const auto &range = R.get<const TimelineRange>(state::Document);
        for (int i = 0; i < 2; ++i)
            if (auto *ch = drivers[i]) {
                auto hi = std::max(double(half[i]), ch->CurveFallback);
                if (auto *curve = ch->Curve()) hi = std::max(hi, CurveBound(*curve, (range.StartFrame - 1.) / range.Fps, (range.EndFrame - 1.) / range.Fps));
                else if (auto *wide = ch->Wide()) hi = std::max(hi, std::ranges::max(*wide));
                else hi = std::max(hi, double(std::ranges::max(ch->Values())));
                half[i] = std::nextafter(float(hi), INFINITY);
            }
        put(half, double(range.StartFrame));
    }
    void WriteShape(PrimSpec prim, std::optional<PrimSpec> geometry, state::Entity mesh_entity, const GprimShape &shape) {
        if (geometry) {
            const auto generator = shape.Generator;
            if (shape.Type != "Cube" && shape.Type != "Sphere") PutToken(*geometry, "axis", shape.Axis);
            ShapeFields(shape.Type, [&](std::string_view name, ChannelTarget target, double factor) {
                const auto attr = Attr(*geometry, name, "double");
                const auto *channel = ChannelOf(generator, target);
                if (channel && channel->Default == ChannelDefault::Blocked) Block(attr);
                else if (!channel || channel->Default == ChannelDefault::Value) {
                    float v{};
                    if (channel) animation::SampleField(*channel, {}, &v);
                    else animation::ReadField(R, generator, target, {&v, 1});
                    Set(attr, double(v) / factor);
                }
                if (!channel) return;
                if (channel->Curve()) return WriteCurve(attr, *channel, 1 / factor);
                WriteSamples(attr, channel, nullptr, false, [&](double t, double code) { Set(attr, animation::SampleDouble(*channel, t) / factor, code); });
            });
            if (shape.Type == "Plane") WritePlaneExtent(*geometry, shape);
            // Constant attribute stores leave the generator parametric.
            const auto &store = R.Resources.get<const MeshStore>();
            const auto id = MeshRecordOf(mesh_entity);
            store.ForEachNamedAttribute(id, [&](uint32_t index, const NamedAttribute &entry) {
                const auto name = entry.NameView();
                if (!entry.PublicVertex()) return;
                WithAttributeScalar(entry.Type, [&]<AttributeScalar T>() {
                    auto value = AttributeValueOf(store.AttributeView<T>(index)[*Mesh{store, id}.VertexAt(0)]);
                    const auto type = AttributeArrayType(StorageOf<decltype(value)>, name);
                    PutArray<decltype(value)>(*geometry, std::format("primvars:{}", PropertyName(name)), type, {value});
                });
            });
        }
        const auto materials = MaterialsOf(mesh_entity, R.get<const EvaluatedMesh>(mesh_entity).StoreId);
        const auto material = materials.empty() ? state::Null : materials.front();
        if (shape.Type == "Plane") Put(prim, "doubleSided", "bool", DoubleSided(material), true);
        else WriteSidedness(prim, material);
        if (!VariantBound(mesh_entity, 0)) BindMaterial(prim, material, mesh_entity);
    }
    template<typename T> const T &r_get(state::Entity e) const { return R.get<const T>(e); }
    void PutRound(PrimSpec prim, float bottom, std::optional<float> top, float height, std::string_view axis) const {
        if (top) {
            Put(prim, "radiusBottom", "double", double(bottom));
            Put(prim, "radiusTop", "double", double(*top));
        } else {
            Put(prim, "radius", "double", double(bottom));
        }
        Put(prim, "height", "double", double(height));
        PutToken(prim, "axis", axis);
    }

    // Define prims in entity order on the second pass to preserve sibling creation order.
    enum class Kind : uint8_t { Xform,
                                Mesh,
                                Shape,
                                Camera,
                                Light,
                                Instance,
                                Instancer,
                                Skeleton };
    struct Job {
        state::Entity Entity;
        std::string Path;
        Kind Kind;
        std::vector<state::Entity> Parts{};
        std::string Prototype{};
        std::vector<std::string> Prototypes{};
        std::string Type{};
        std::string Geometry{}; // Nest the gprim under an Xform when the object has children.
        std::string Skeleton{}; // The Skeleton prim of an armature
        uint32_t Copy{};
    };
    std::vector<Job> Jobs{};
    // The scene is one copy and each prototype another. An object of a subgraph in the scene is planned in both,
    // and the prims of a copy refer to the paths of that copy.
    uint32_t Copy{}, Copies{}, Entered{~0u};
    void Enter(uint32_t copy) {
        if (copy == Entered) return;
        Entered = copy;
        for (const auto &job : Jobs) {
            if (job.Copy != copy) continue;
            Paths[job.Entity] = job.Path;
            if (!job.Skeleton.empty()) SkeletonPaths[job.Entity] = job.Skeleton;
        }
    }
    struct InstancerSample {
        PrimSpec Prim;
        const Job &Plan;
        state::Entity Source;
        bool Preserve{true};
    };
    struct SampleBatch {
        std::map<state::Entity, PrimSpec> Meshes;
        std::map<state::Entity, std::pair<PrimSpec, std::string>> Volumes; // With their paths
        std::vector<InstancerSample> Instancers;
    } Frozen, Animated;
    std::map<state::Entity, std::vector<std::pair<PrimSpec, uint32_t>>> AnimatedSubsets;
    std::set<state::Entity> Timed;
    std::set<state::Entity> &Unmapped;

    struct Cache {
        state::Entity Node{state::Null};
        uint32_t Slot{UINT32_MAX};
    };
    std::map<state::Entity, Cache> Caches;
    std::map<state::Entity, std::vector<VoxelGrid>> CachedFields; // Fields at the current frame of each volume that draws a cache's grids unedited

    Cache CacheOf(state::Entity mesh) const {
        const auto it = Caches.find(mesh);
        return it == Caches.end() ? Cache{} : it->second;
    }

    state::Entity PointPrototype(state::Entity object) const {
        const auto *geometry = R.try_get<const ObjectGeometry>(object);
        if (!geometry || !R.valid(geometry->Entity)) return state::Null;
        const auto mesh = geometry->Entity;
        if (const auto *placed = R.try_get<const graph::GraphPlacements>(mesh); placed && !placed->SurfacePreview)
            return placed->Subgraph != state::Null ? placed->Subgraph : placed->MeshEntity;
        // A masked or empty source has no live placement block.
        const auto *g = R.try_get<const graph::GeometryGraph>(mesh);
        if (!g || g->DisplayNode == state::Null || R.all_of<graph::NodeBypassed>(g->DisplayNode)) return state::Null;
        const auto *instancer = R.try_get<const graph::InstanceOnPoints>(g->DisplayNode);
        return instancer && R.valid(instancer->Subgraph) ? instancer->Subgraph : state::Null;
    }

    bool SharedRows(std::span<const state::Entity> parts) const {
        std::set<state::Entity> targets;
        std::set<uint32_t> slots;
        const auto &store = R.Resources.get<const MeshStore>();
        std::map<std::string_view, AttributeType> fields;
        state::Entity owner = state::Null;
        for (auto part : parts) {
            // USD relationship targets must be unique.
            if (Unmapped.contains(part) || !targets.insert(PointPrototype(part)).second) return false;
            const auto mesh = R.get<const ObjectGeometry>(part).Entity;
            // A missing attribute reads the material fallback. Merging incompatible parts
            // into one dense primvar would replace that fallback with zero.
            if (parts.size() > 1) {
                std::map<std::string_view, AttributeType> layout;
                store.ForEachNamedAttribute(MeshRecordOf(mesh), [&](uint32_t, const NamedAttribute &a) {
                    if (a.PublicVertex()) layout.emplace(a.NameView(), a.Type);
                });
                if (part == parts.front()) fields = std::move(layout);
                else if (layout != fields) return false;
            }
            const auto [node, slot] = CacheOf(mesh);
            if (slot == UINT32_MAX) continue;
            const auto controller = graph::CacheController(R, node);
            if (owner != state::Null && owner != controller) return false;
            owner = controller;
            if (!slots.insert(slot).second) return false;
        }
        return slots.empty() || slots.size() == parts.size();
    }

    std::map<state::Entity, std::string> SkeletonPaths{};

    // Use displayName for names altered by USD syntax or sibling conflicts.
    void PutDisplayName(PrimSpec prim, std::string_view path, std::string_view name) const {
        if (path.substr(path.rfind('/') + 1u) != name) SetMetadata(prim, "displayName", ScalarValue(std::string{name}));
    }
    std::set<state::Entity> EmittingMeshes{};
    Kind GeometryKind(state::Entity object) const {
        if (PointPrototype(object) != state::Null) return Kind::Instancer;
        const auto mesh = R.get<const ObjectGeometry>(object).Entity;
        return !EmittingMeshes.contains(mesh) && ShapeOf(R, mesh) ? Kind::Shape : Kind::Mesh;
    }
    bool Skipped(state::Entity e) const {
        return R.any_of<BoneIndex, BoneJoint>(e) || !R.all_of<ObjectKind>(e) || PhysicsFrames.contains(e);
    }
    // Objects under an armature's bones are prims below the armature.
    std::vector<state::Entity> ChildrenOf(state::Entity e) const {
        std::vector<state::Entity> children;
        const auto visit = [&](this const auto &self, state::Entity parent) -> void {
            for (const auto child : ::Children{&R, parent}) {
                if (!Skipped(child)) children.push_back(child);
                else if (R.all_of<BoneIndex>(child)) self(child);
            }
        };
        visit(e);
        return children;
    }
    std::string PathFor(state::Entity e, std::string_view parent) {
        if (const auto found = DormantPaths.find(e); found != DormantPaths.end()) return found->second;
        const auto *path = R.try_get<const PrimPath>(e);
        if (path && path->Value.starts_with('/') && !Used.contains(path->Value)) {
            Used.insert(path->Value);
            return path->Value;
        }
        return UniquePath(parent, path && !path->Value.starts_with('/') ? std::string_view{path->Value}.substr(path->Value.rfind('/') + 1u) : std::string_view{GetName(R, e)});
    }
    // Use prototype-relative keys for native objects.
    const KeptPrim *OwnKept(state::Entity e, const std::string &path) const {
        const auto *kept = R.try_get<const KeptPrims>(e);
        if (!kept) return nullptr;
        if (const auto found = kept->Prims.find(path); found != kept->Prims.end()) return &found->second;
        for (const auto &[below, prim] : kept->Prims) {
            if (!below.starts_with('/') && path.ends_with(below) && path.size() > below.size() && path[path.size() - below.size() - 1u] == '/') return &prim;
        }
        return nullptr;
    }

    // Preserve imported types or use Xform for new objects, keeping typeless prims without transforms.
    std::string KeptTypeOf(state::Entity e, const std::string &path) const {
        if (R.all_of<AudioEmitter>(e)) return "SpatialAudio";
        const auto *own = OwnKept(e, path);
        if (!own || own->Type == "SpatialAudio") return "Xform";
        if (own->Type.empty() && (R.all_of<TransformStack>(e) || R.get<const Transform>(e) != Transform{})) return "Xform";
        return own->Type;
    }

    void Plan(state::Entity e, std::string_view parent, std::optional<std::string> forced = {}) {
        const auto path = forced ? *forced : PathFor(e, parent);
        Paths[e] = path;
        Job job{.Entity = e, .Path = path, .Kind = Kind::Xform, .Copy = Copy};
        const auto kind = R.get<const ObjectKind>(e).Value;
        auto children = ChildrenOf(e);
        if (kind == ObjectType::Armature) {
            job.Kind = Kind::Skeleton;
            // Reuse the nearest Empty as SkelRoot or insert one at the skeleton path.
            Job *root = nullptr;
            for (auto parent = ParentOrNull(R, e); parent != state::Null && !root; parent = ParentOrNull(R, parent)) {
                const auto found = std::ranges::find(Jobs | std::views::reverse, parent, &Job::Entity);
                if (found == Jobs.rend()) break;
                if (found->Kind == Kind::Xform && (found->Type == "Xform" || found->Type == "SkelRoot")) root = &*found;
                else if (found->Kind != Kind::Xform) break;
            }
            if (root) root->Type = "SkelRoot";
            // Import expects armature children below Skeleton.
            job.Type = root ? "Xform" : "SkelRoot";
            job.Skeleton = SkeletonPaths[e] = root ? path : UniquePath(path, "Skeleton");
        } else if (kind == ObjectType::Mesh) {
            job.Kind = GeometryKind(e);
            if (job.Kind == Kind::Instancer) job.Parts = {e};
        } else if (kind == ObjectType::Camera) {
            job.Kind = Kind::Camera;
        } else if (kind == ObjectType::Light) {
            job.Kind = Kind::Light;
        } else if (const auto *instance = R.try_get<const ::Instance>(e)) {
            job.Kind = Kind::Instance;
            job.Type = KeptTypeOf(e, path);
            job.Prototype = PrototypePath(instance->Primary().Subgraph);
            for (const auto &set : instance->Sets) Branches(set, [&](const auto &, auto graph) { PrototypePath(graph); });
        } else if (!children.empty() && std::ranges::all_of(children, [&](state::Entity child) { return PointPrototype(child) != state::Null && !R.any_of<TransformStack, ResetTransform>(child) && R.get<const Transform>(child) == Transform{} && ChildrenOf(child).empty(); })) {
            if (SharedRows(children)) {
                job.Kind = Kind::Instancer;
                job.Parts = std::exchange(children, {});
            } else {
                job.Type = "Xform";
                Problem(std::format("Exported {} as separate instancers to preserve the placements and attributes of each branch", path));
            }
        } else {
            job.Type = KeptTypeOf(e, path);
        }
        // Wrap geometry with children or guide colliders in an Xform and unrigged morph targets in a SkelRoot.
        // Use the object name for unnamed mesh prims.
        const bool gprim = job.Kind == Kind::Mesh || job.Kind == Kind::Shape;
        const bool morph_root = job.Kind == Kind::Mesh && !R.all_of<ArmatureModifier>(e) && R.Resources.get<const MeshStore>().Get(MeshRecordOf(R.get<const ObjectGeometry>(e).Entity)).StoredTargets() > 0u;
        if (morph_root) job.Type = "SkelRoot";
        if (gprim && (!children.empty() || HoldsGuide(e, job.Kind) || morph_root)) {
            if (std::ranges::any_of(children, [&](state::Entity child) { return R.get<const ObjectKind>(child).Value == ObjectType::Mesh; })) Problem("Meshes with child meshes export as an Xform over their gprim, which loads as one more object");
            const auto *mesh_name = R.try_get<const Name>(R.get<const ObjectGeometry>(e).Entity);
            job.Geometry = UniquePath(path, mesh_name && !mesh_name->Value.empty() ? mesh_name->Value : GetName(R, e));
        } else {
            job.Geometry = path;
        }
        std::vector<std::pair<state::Entity, std::string>> prototype_roots;
        for (const auto part : job.Parts) {
            const auto mesh_entity = R.get<const ObjectGeometry>(part).Entity;
            const auto target = PointPrototype(part);
            auto [at, first] = PointPrototypePaths.try_emplace(target);
            if (first) {
                if (R.all_of<graph::SubgraphItems>(target)) at->second = InstancerPrototype(path, target, prototype_roots);
                else {
                    at->second = UniquePath(path, "Prototype");
                    ++Geometries[target].Placements;
                    if (Timed.contains(mesh_entity) && R.all_of<MeshHandle>(target)) Timed.insert(target);
                }
            }
            job.Prototypes.push_back(at->second);
        }
        Jobs.push_back(std::move(job));
        for (const auto child : children) Plan(child, path);
        if (prototype_roots.empty()) return;
        const auto outer = std::exchange(Copy, ++Copies);
        for (const auto &[root, root_path] : prototype_roots) Plan(root, "", root_path);
        Copy = outer;
    }
    // Reserve paths and write references in the same order, with the selected choice first.
    static void Branches(const InstanceVariantSet &set, auto &&visit) {
        visit(set.Selection, set.Selected().Subgraph);
        for (const auto &[name, branch] : set.Variants)
            if (name != set.Selection) visit(name, branch.Subgraph);
    }

    // Plan nested prototype dependencies under class prims.
    void PlanPrototypes() {
        // Export unplaced alternatives with the same geometry, materials and graph evaluation as live objects.
        for (const auto &[e, kept] : R.view<const KeptPrims>().each()) {
            if (!Paths.contains(e)) continue;
            kept.ForEachBranch([&](const auto &path, const VariantBranch &branch) {
                if (R.valid(branch.Prototype) && path == PrimPathOf(R, e)) PrototypePath(branch.Prototype);
                for (const auto &[source, graph] : branch.Subgraphs) {
                    const auto base = PrototypePath(graph) + source.substr(source.rfind('/'));
                    const auto record = [&](this auto &&self, state::Entity object, const std::string &at) -> void {
                        DormantPaths.emplace(object, at);
                        for (const auto child : ChildrenOf(object)) {
                            const auto original = PrimPathOf(R, child);
                            self(child, at + original.substr(original.rfind('/')));
                        }
                    };
                    for (const auto root : RootsOf(graph)) record(root, base);
                }
            });
        }
        for (size_t i = 0; i < Prototypes.size(); ++i) {
            const auto subgraph = Prototypes[i];
            Copy = ++Copies;
            for (const auto root : RootsOf(subgraph)) Plan(root, PrototypePaths.at(subgraph));
        }
    }

    std::string PrototypePath(state::Entity subgraph) {
        if (const auto found = PrototypePaths.find(subgraph); found != PrototypePaths.end()) return found->second;
        const auto path = UniquePath("/Prototypes", GetName(R, subgraph));
        DefinePrim(S, path, "Xform");
        PrototypePaths.emplace(subgraph, path);
        Prototypes.push_back(subgraph);
        return path;
    }
    std::vector<state::Entity> Prototypes{};
    std::vector<state::Entity> RootsOf(state::Entity subgraph) const {
        const auto objects = SubgraphObjects(R, subgraph);
        std::vector<state::Entity> roots;
        for (const auto o : objects) {
            if (!std::ranges::binary_search(objects, ParentObject(R, o)) && !Skipped(o)) roots.push_back(o);
        }
        std::ranges::sort(roots, {}, [&](state::Entity e) { return Order[state::Index(e)]; });
        return roots;
    }

    struct GeometryPlan {
        uint32_t Placements{};
        std::string Source;
        std::vector<state::Entity> Materials;
        std::set<std::string, std::less<>> ElementSets; // Retained GeomSubset names for exporting Bool attributes
    };
    std::map<state::Entity, GeometryPlan> Geometries;

    void PlanGeometrySources() {
        for (const auto [owner, materials] : R.view<const ObjectMaterialVariants>().each()) {
            ForEachMaterialBinding(R, owner, materials, [&](const MaterialBindingSlot &slot, state::Entity material) {
                if (material == state::Null || !R.all_of<Material>(material)) return;
                if (const auto *geometry = R.try_get<const ObjectGeometry>(slot.Object)) Geometries[geometry->Entity].Materials.push_back(material);
            });
        }
        for (const auto &job : Jobs) {
            if (job.Kind == Kind::Mesh || job.Kind == Kind::Shape) ++Geometries[R.get<const ObjectGeometry>(job.Entity).Entity].Placements;
        }
        for (const auto [_, kept, geometry] : R.view<const KeptPrims, const ObjectGeometry>().each()) {
            for (const auto &[path, prim] : kept.Prims) {
                if (prim.Type == "GeomSubset") Geometries[geometry.Entity].ElementSets.insert(path.substr(path.rfind('/') + 1u));
            }
        }
        std::string parent;
        for (auto &[_, geometry] : Geometries) {
            SortUnique(geometry.Materials);
            if (geometry.Placements < 2u) continue;
            if (parent.empty()) {
                parent = UniquePath("", "GeometrySources");
                SetSpecifier(DefinePrim(S, parent, ""), UsdSpecifierClass);
            }
            geometry.Source = UniquePath(parent, "Geometry");
        }
    }

    void Write(const Job &job) {
        Enter(job.Copy);
        const auto e = job.Entity;
        const auto shape = job.Kind == Kind::Shape ? ShapeOf(R, R.get<const ObjectGeometry>(e).Entity) : std::nullopt;
        const auto type = [&]() -> std::string {
            switch (job.Kind) {
                case Kind::Xform: return job.Type;
                case Kind::Mesh: return GeometryType(R.get<const ObjectGeometry>(e).Entity);
                case Kind::Shape: return std::string{shape->Type};
                case Kind::Camera:
                case Kind::Light: return ObjectPrimType(R, e);
                case Kind::Instance: return job.Type;
                case Kind::Instancer: return "PointInstancer";
                case Kind::Skeleton: return SkeletonPaths.at(e) == job.Path ? "Skeleton" : job.Type;
            }
            return "Xform";
        }();
        const bool split = job.Geometry != job.Path;
        const auto object_prim = DefinePrim(S, job.Path, !split ? type : job.Type.empty() ? "Xform" :
                                                                                            job.Type);
        if (const auto *name = R.try_get<const Name>(e)) PutDisplayName(object_prim, job.Path, name->Value);
        if (!R.all_of<ArmatureModifier>(e)) {
            const auto *stack = R.try_get<const TransformStack>(e);
            WriteTransform(object_prim, e, R.get<const Transform>(e), stack, R.all_of<ResetTransform>(e));
        }
        WriteVisibility(object_prim, e);
        if (const auto *voxels = R.try_get<const FogVoxels>(e); voxels && voxels->Size > 0) PutCustom(object_prim, "fogVoxelSize", "float", voxels->Size);
        const auto prim = split ? DefinePrim(S, job.Geometry, type) : object_prim;
        if (split) PutCustom(prim, "partOfParent", "bool", true);
        switch (job.Kind) {
            case Kind::Xform: break;
            case Kind::Mesh:
            case Kind::Shape:
                WriteGeometry(prim, job.Geometry, type, R.get<const ObjectGeometry>(e).Entity, shape, e);
                if (type == "Mesh" && R.all_of<SceneLight>(e)) WriteLight(prim, e);
                break;
            case Kind::Camera: WriteCamera(prim, e); break;
            case Kind::Light: WriteLight(prim, e); break;
            case Kind::Instance:
                SetMetadata(prim, "instanceable", ScalarValue(true));
                if (const auto &instance = R.get<const ::Instance>(e); !instance.Sets.empty()) {
                    std::vector<Token> names;
                    for (const auto &entry : instance.Sets) {
                        const auto set = PrimName(entry.Name);
                        names.push_back(Token{set});
                        Branches(entry, [&](const auto &choice, auto graph) {
                            auto target = PrototypePaths.at(graph);
                            // Give each contribution its own namespace so like-named children do not merge.
                            if (instance.Sets.size() > 1) {
                                const auto wrapper = UniquePath("/Prototypes", set);
                                SetSpecifier(DefinePrim(S, wrapper, "Xform"), UsdSpecifierClass);
                                AddReference(DefinePrim(S, wrapper + "/" + set, "Xform"), "", target);
                                target = wrapper;
                            }
                            AddReference(AddVariant(prim, set, VariantName(choice)), "", target);
                        });
                        SetVariantSelection(prim, set, VariantName(entry.Selection));
                    }
                    SetArray(Custom(prim, "instanceVariantSets", "token[]"), std::span<const Token>{names});
                } else AddReference(prim, "", job.Prototype);
                break;
            case Kind::Instancer: WriteInstancer(prim, job); break;
            case Kind::Skeleton: {
                const auto &skeleton_path = SkeletonPaths.at(e);
                if (skeleton_path == job.Path) {
                    WriteSkeleton(prim, skeleton_path, e);
                } else {
                    const auto skeleton = DefinePrim(S, skeleton_path, "Skeleton");
                    PutCustom(skeleton, "partOfParent", "bool", true);
                    WriteSkeleton(skeleton, skeleton_path, e);
                }
                break;
            }
        }
    }

    void LeaveVolumeOut(const std::string &path) { Problem(std::format("The volume {} is left out because a USDZ package cannot hold volume files. Save a .usd file to export it.", path)); }
    bool IsVolume(state::Entity mesh_entity) const { return CachedFields.contains(mesh_entity) || !R.Resources.get<const MeshStore>().Get(MeshRecordOf(mesh_entity)).Grids.empty(); }
    std::string GeometryType(state::Entity mesh_entity) const {
        if (IsVolume(mesh_entity)) return Package ? "Xform" : "Volume";
        return MeshPrimType(R.Resources.get<const MeshStore>(), MeshRecordOf(mesh_entity), Caches.contains(mesh_entity));
    }

    void WriteGeometry(PrimSpec prim, const std::string &path, const std::string &type, state::Entity mesh_entity, const std::optional<GprimShape> &generator, state::Entity object = state::Null) {
        const bool volume = IsVolume(mesh_entity);
        if (volume && Package) return LeaveVolumeOut(path);
        std::optional<PrimSpec> geometry = prim;
        const auto &source = Geometries.at(mesh_entity).Source;
        if (!source.empty()) {
            AddReference(prim, "", source);
            if (PrimAt(S, source)) geometry.reset();
            else geometry = DefinePrim(S, source, type);
        }
        if (generator) return WriteShape(prim, geometry, mesh_entity, *generator);
        const bool cage = Cages.contains(mesh_entity);
        const auto store_id = MeshRecordOf(mesh_entity);
        if (volume) {
            const auto &fields_path = source.empty() ? path : source;
            const auto cached = CachedFields.find(mesh_entity);
            if (geometry && Timed.contains(mesh_entity)) Animated.Volumes.emplace(mesh_entity, std::pair{*geometry, fields_path});
            else if (geometry) WriteFields(*geometry, fields_path, mesh_entity, std::array{SampleFields({}, cached == CachedFields.end() ? R.Resources.get<const MeshStore>().Get(store_id).Grids : cached->second, fields_path)});
            const auto materials = MaterialsOf(mesh_entity, store_id);
            return BindMaterial(prim, materials.empty() ? state::Null : materials.front(), mesh_entity);
        }
        if (geometry) {
            const auto *link = DirectClipSource(mesh_entity, path);
            if (!R.view<const ValueClips>().empty()) ClipGeometry[path] = link != nullptr;
            const bool clips_only = link && link->ClipsOnly && source.empty();
            if (Timed.contains(mesh_entity) && !clips_only) Animated.Meshes.emplace(mesh_entity, *geometry);
            else WriteMeshData(*geometry, mesh_entity, store_id, cage, clips_only);
        }
        const auto &store = R.Resources.get<const MeshStore>();
        const auto shape = store.Points(store_id);
        const bool splats = store.HasSplats(store_id);
        if (splats && geometry) {
            if (const auto count = store.Splats(store_id).HarmonicCount) Put(*geometry, "radiance:sphericalHarmonicsDegree", "int", int32_t(std::sqrt(count)) - 1, true);
            if (shape->SplatFlags & SplatByDistance) PutToken(*geometry, "sortingModeHint", "cameraDistance");
        } else if (shape && geometry && shape->Basis != PointBasis::Points && shape->Basis != PointBasis::Hermite) {
            const auto basis = shape->Basis;
            PutToken(*geometry, "type", basis == PointBasis::Linear ? "linear" : "cubic");
            if (basis != PointBasis::Linear) PutToken(*geometry, "basis", basis == PointBasis::Bezier ? "bezier" : basis == PointBasis::BSpline ? "bspline" :
                                                                                                                                                  "catmullRom");
            PutToken(*geometry, "wrap", shape->Wrap == CurveWrap::Periodic ? "periodic" : shape->Wrap == CurveWrap::Pinned ? "pinned" :
                                                                                                                             "nonperiodic");
        }
        if (shape && !splats) return WriteSubsets(prim, path, mesh_entity, store_id);
        if (shape || (!Mesh{store, store_id}.FaceCount() && !Caches.contains(mesh_entity))) {
            const auto materials = MaterialsOf(mesh_entity, store_id);
            BindMaterial(prim, materials.empty() ? state::Null : materials.front(), mesh_entity);
            return;
        }
        if (geometry && cage) {
            const auto &plan = R.get<const graph::CookPlan>(mesh_entity);
            auto rules = R.get<const graph::SubdivisionSurface>(graph::TerminalSurface(plan));
            if (!Timed.contains(mesh_entity)) graph::ApplyCacheRules(R, plan, plan.ResultNode, rules);
            PutToken(*geometry, "subdivisionScheme", SubdivisionSchemeTokens[uint32_t(rules.Scheme)]);
            PutToken(*geometry, "interpolateBoundary", BoundaryTokens[uint32_t(rules.Boundary)], false);
            PutToken(*geometry, "faceVaryingLinearInterpolation", FaceVaryingTokens[uint32_t(rules.FaceVarying)], false);
            PutToken(*geometry, "triangleSubdivisionRule", TriangleSubdivisionTokens[uint32_t(rules.Triangles)], false);
            // Export the cage for native refinement and preserve refinement levels separately.
            if (rules.Levels != graph::SubdivisionSurface::Auto) PutCustom(*geometry, "subdivisionLevels", "int", int32_t(rules.Levels));
            if (rules.RenderLevels != graph::SubdivisionSurface::Auto) PutCustom(*geometry, "renderLevels", "int", int32_t(rules.RenderLevels));
            if (!rules.Limit) PutCustom(*geometry, "limitSurface", "bool", false);
            if (!rules.EditCage) PutCustom(*geometry, "editCage", "bool", false);
            if (!Timed.contains(mesh_entity)) WriteSubdivisionAttributes(*geometry, store_id);
        } else if (geometry) {
            PutToken(*geometry, "subdivisionScheme", "none");
            if (graph::TerminalSurface(R, mesh_entity) != state::Null) Problem("A subdivision surface without a valid control mesh exports as polygons");
        }
        WriteSubsets(prim, path, mesh_entity, store_id);
        if (object != state::Null) WriteSkin(prim, path, object, store_id);
    }

    void WriteSubdivisionAttributes(PrimSpec prim, uint32_t store_id) {
        const auto &meshes = R.Resources.get<const MeshStore>();
        const Mesh mesh{meshes, store_id};
        const auto corners = meshes.GetHandleValues(store_id, MeshStore::ElementDomain::Halfedge, meshes.Arenas().FaceCorners);
        if (const auto attribute = FindSubdivisionAttribute(meshes, store_id, EdgeCreaseName); attribute != InvalidOffset) {
            const auto values = meshes.AttributeView<float>(attribute);
            std::vector<int32_t> indices, lengths;
            std::vector<float> sharpness;
            for (const auto e : mesh.edges()) {
                const auto s = values[*e];
                if (s == 0.f) continue;
                const auto [a, b] = EdgeEnds(mesh, corners, *e);
                indices.append_range(std::array{int32_t(a), int32_t(b)});
                lengths.push_back(2);
                sharpness.push_back(s);
            }
            if (!lengths.empty()) {
                PutArray(prim, "creaseIndices", "int[]", std::span<const int32_t>{indices});
                PutArray(prim, "creaseLengths", "int[]", std::span<const int32_t>{lengths});
                PutArray(prim, "creaseSharpnesses", "float[]", std::span<const float>{sharpness});
            }
        }
        if (const auto attribute = FindSubdivisionAttribute(meshes, store_id, VertexCreaseName); attribute != InvalidOffset) {
            const auto values = meshes.AttributeView<float>(attribute);
            std::vector<int32_t> indices;
            std::vector<float> sharpness;
            uint32_t i = 0;
            for (const auto v : mesh.vertices()) {
                if (const auto s = values[*v]; s != 0.f) indices.push_back(int32_t(i)), sharpness.push_back(s);
                ++i;
            }
            if (!indices.empty()) {
                PutArray(prim, "cornerIndices", "int[]", std::span<const int32_t>{indices});
                PutArray(prim, "cornerSharpnesses", "float[]", std::span<const float>{sharpness});
            }
        }
        if (const auto attribute = FindSubdivisionAttribute(meshes, store_id, HoleName); attribute != InvalidOffset) {
            const auto values = meshes.AttributeView<bool>(attribute);
            std::vector<int32_t> holes;
            int32_t i = 0;
            for (const auto f : mesh.faces()) {
                if (values[*f]) holes.push_back(i);
                ++i;
            }
            if (!holes.empty()) PutArray(prim, "holeIndices", "int[]", std::span<const int32_t>{holes});
        }
    }

    struct WrittenGrid : VoxelGrid {
        std::string DataType{}, Class{}; // Tokens of the schema, or empty for a grid that can't be read
    };
    struct FieldSample {
        Time At;
        std::vector<WrittenGrid> Grids; // With the asset paths of their files
        std::array<Float3, 2> Extent;
    };
    struct VolumeFile {
        vdb::File Contents; // Without topologies
        std::vector<std::pair<vdb::Coord, vdb::Coord>> Bounds; // By topology
    };
    std::map<std::string, VolumeFile> VolumeFiles;
    std::unordered_map<store::Hash128, std::string, store::Hash128Hasher> VoxelFiles; // Assets written for grids without files
    std::map<std::pair<state::Entity, std::string>, std::string> FieldPaths; // By volume mesh and field prim name
    // Read the bounds, type and class of an external grid.
    AABB ReadHeader(WrittenGrid &grid) {
        const auto file = project::ResolveAsset(R, grid.File).string();
        auto [it, added] = VolumeFiles.try_emplace(file);
        auto &[contents, bounds] = it->second;
        if (added) {
            const auto mapping = MapAsset(file);
            if (!mapping) return {};
            contents = vdb::Read(mapping->Bytes).value_or(vdb::File{});
            bounds = std::exchange(contents.Topologies, {}) | std::views::transform([](const auto &topology) { return vdb::BoundsOf(topology.Bricks, topology.Tiles); }) | std::ranges::to<std::vector>();
        }
        const auto found = vdb::FindGrid(contents, grid.Grid, grid.Index);
        if (!found) return {};
        const auto &held = contents.Grids[*found];
        const auto &encoding = held.Encoding;
        grid.DataType = encoding.MaskOnly ? "mask" : std::format("{}{}", ScalarTokens[size_t(encoding.Value)], encoding.Components == 3 ? "3" : "");
        grid.Class = ClassTokens[size_t(held.Class)];
        return ::BoundsOf(bounds[held.Topology], numeric::Multiply(grid.Transform, held.Transform));
    }
    // Reference an external file. Write a project's file beside the stage.
    std::string VolumeAsset(const std::string &file, std::string_view name) {
        const auto path = project::ResolveAsset(R, file).string();
        std::error_code ec;
        if (!file.starts_with("asset:/")) return std::filesystem::exists(PackageOf(path), ec) ? AssetOf(path) : file;
        const auto [asset, added] = Files.try_emplace(path);
        if (!added) return asset->second;
        const auto bytes = File::Read(path);
        if (!bytes) return Error = std::format("Cannot read {}: {}", path, bytes.error()), std::string{};
        return asset->second = WriteAsset(std::format("{}.vdb", name), *bytes);
    }
    // Write voxels without a file beside the stage, transformed as their grids are.
    std::string WriteVoxels(std::span<const VoxelGrid> grids, std::string_view name) {
        const auto [asset, added] = VoxelFiles.try_emplace(HashOf(grids | std::views::transform(GridKey) | std::ranges::to<std::vector>()));
        if (!added) return asset->second;
        const auto voxels = WriteVolume(Mutable, {std::from_range, grids});
        if (!voxels) return Error = std::format("Cannot write the voxels of {}", name), std::string{};
        return asset->second = WriteAsset(std::format("{}.vdb", name), *voxels);
    }
    FieldSample SampleFields(Time at, std::vector<VoxelGrid> grids, std::string_view path) {
        const auto name = path.substr(path.rfind('/') + 1);
        const auto &volumes = R.Resources.get<const VolumeStore>();
        std::erase_if(grids, [&](const auto &grid) {
            const bool leaves = grid.File.empty() && !HoldsTransform(volumes, grid);
            if (leaves) Problem(std::format("The volume {} leaves out {} because its scale is too small for a volume file", path, grid.Name));
            return leaves;
        });
        const auto cooked = grids | std::views::filter([](const auto &grid) { return grid.File.empty(); }) | std::ranges::to<std::vector>();
        const auto voxels = cooked.empty() ? std::string{} : WriteVoxels(cooked, at ? std::format("{}.{:04}", name, int64_t(std::floor(*at))) : std::string{name});
        AABB box;
        std::vector<WrittenGrid> written;
        for (const auto &grid : grids) {
            auto &made = written.emplace_back(grid);
            const auto *stored = grid.File.empty() ? FindGrid(volumes, grid.Content) : nullptr;
            Include(box, stored ? ::BoundsOf(volumes, *stored, grid.Transform) : ReadHeader(made));
            if (stored) {
                const auto type = stored->Type;
                made = {{.Name = grid.Name, .File = voxels, .Grid = grid.Name, .Vectors = VectorsOf(volumes, grid)}, type == AttributeType::Vec3 ? "float3" : type == AttributeType::Int ? "int" :
                            type == AttributeType::Bool                                                                                                                                  ? "bool" :
                                                                                                                                                                                           "float",
                        std::string{ClassTokens[size_t(stored->Class)]}};
            } else made.File = VolumeAsset(grid.File, name);
        }
        return {at, std::move(written), {ToFloat3(box.Min), ToFloat3(box.Max)}};
    }
    // Write one prim per field below the volume.
    void WriteFields(PrimSpec prim, const std::string &path, state::Entity mesh_entity, std::span<const FieldSample> samples) {
        // Constant values need no samples. A field blocks its values at samples without it.
        const auto write = [&](PrimSpec site, std::string_view name, std::string_view type, const auto &values, bool held, auto &&set) {
            const auto attr = Attr(site, name, type);
            if (std::ranges::all_of(values, [&](const auto &value) { return value == values.front(); })) return set(attr, *values.front(), Time{});
            for (size_t i = 0; i < values.size(); ++i) {
                if (held && i && values[i] == values[i - 1]) continue;
                if (values[i]) set(attr, *values[i], samples[i].At);
                else detail::Put(attr, Value{}, samples[i].At);
            }
        };
        const auto boxes = samples | std::views::transform([](const FieldSample &sample) { return std::optional{sample.Extent}; }) | std::ranges::to<std::vector>();
        if (std::ranges::any_of(boxes, [](const auto &box) { return (*box)[0][0] <= (*box)[1][0]; }))
            write(prim, "extent", "float3[]", boxes, false, [](auto attr, const auto &box, Time time) { SetArray(attr, std::span<const Float3>{box}, time); });

        std::vector<std::string> names;
        for (const auto &sample : samples)
            for (const auto &grid : sample.Grids)
                if (!std::ranges::contains(names, grid.Name)) names.push_back(grid.Name);
        std::set<std::string> relationships;
        for (const auto &name : names) {
            const auto relationship = std::format("field:{}", PropertyName(name));
            if (!relationships.insert(relationship).second) {
                Problem(std::format("The volume {} leaves out {} because another field is written with its name", path, name));
                continue;
            }
            const auto field_path = UniquePath(path, name);
            FieldPaths.emplace(std::pair{mesh_entity, PrimName(name)}, field_path);
            const auto field = DefinePrim(S, field_path, "OpenVDBAsset");
            Bind(prim, relationship, std::array{field_path});
            const auto read = [&](auto member) {
                return samples | std::views::transform([&](const FieldSample &sample) {
                           const auto grid = std::ranges::find(sample.Grids, name, &VoxelGrid::Name);
                           return grid == sample.Grids.end() ? std::nullopt : std::optional{(*grid).*member};
                       }) |
                    std::ranges::to<std::vector>();
            };
            write(field, "filePath", "asset", read(&VoxelGrid::File), true, [](auto attr, const auto &file, Time time) { Set(attr, AssetPath{file, ""}, time); });
            // Leave out an attribute that has its default value in every grid.
            const auto write_set = [&](std::string_view attribute, std::string_view type, auto member, const auto &unset, bool held, auto &&set) {
                const auto values = read(member);
                const bool any = std::ranges::any_of(values, [&](const auto &value) { return value && *value != unset; });
                if (any) write(field, attribute, type, values, held, set);
                return any;
            };
            write_set("fieldName", "token", &VoxelGrid::Grid, "", true, [](auto attr, const auto &grid, Time time) { Set(attr, Token{grid}, time); });
            write_set("fieldIndex", "int", &VoxelGrid::Index, 0u, true, [](auto attr, uint32_t index, Time time) { Set(attr, int32_t(index), time); });
            for (const auto &[token, member] : {std::pair{"fieldDataType", &WrittenGrid::DataType}, std::pair{"fieldClass", &WrittenGrid::Class}}) {
                // A frame without the grid keeps the type of the others.
                auto values = read(member);
                const auto known = [](const auto &value) { return value && !value->empty(); };
                const auto first = std::ranges::find_if(values, known);
                if (first == values.end()) continue;
                const auto type = *first;
                std::ranges::replace_if(values, std::not_fn(known), type);
                write(field, token, "token", values, true, [](auto attr, const auto &value, Time time) { Set(attr, Token{value}, time); });
            }
            write_set("vectorDataRoleHint", "token", &VoxelGrid::Vectors, vdb::VectorType::Unset, true, [](auto attr, vdb::VectorType type, Time time) { Set(attr, Token{std::string{VectorRoleTokens[size_t(type)]}}, time); });
            if (write_set("xformOp:transform", "matrix4d", &VoxelGrid::Transform, numeric::Identity4, false, [](auto attr, const auto &transform, Time time) { Set(attr, std::bit_cast<Matrix4d>(transform), time); })) {
                PutArray<Token>(field, "xformOpOrder", "token[]", {Token{"xformOp:transform"}}, true);
            }
        }
    }

    // Preserve point order for each prototype's placements.
    std::expected<void, std::string> WriteGeometrySamples(state::Registry &r, bool timed);
    bool WriteSourceMotion(state::Registry &, PrimSpec, state::Entity, SparseArrays &, bool cage = false);
    void WriteInstancer(PrimSpec prim, const Job &job) {
        Bind(prim, "prototypes", job.Prototypes);
        const auto first = job.Parts.front();
        const auto [node, slot] = CacheOf(R.get<const ObjectGeometry>(first).Entity);
        const auto source = slot == UINT32_MAX || Unmapped.contains(first) ? state::Null : graph::CacheController(R, node);
        const bool timed = std::ranges::any_of(job.Parts, [&](auto e) { return Timed.contains(R.get<const ObjectGeometry>(e).Entity); });
        if (!R.view<const ValueClips>().empty()) {
            ClipGeometry[job.Path] = timed && source != state::Null && DirectTiming(source, job.Path) && R.get<const graph::CacheLink>(source).Edits.empty();
        }
        if (timed || source != state::Null) {
            (timed ? Animated : Frozen).Instancers.emplace_back(prim, job, source);
            return;
        }
        std::vector<uint32_t> records;
        std::vector<InstanceRow> rows;
        for (uint32_t i = 0; i < job.Parts.size(); ++i) {
            const auto id = MeshRecordOf(R.get<const ObjectGeometry>(job.Parts[i]).Entity);
            records.push_back(id);
            const auto *part = PlacementsOf(R, job.Parts[i]);
            if (!part) continue;
            const Mesh points{R.Resources.get<const MeshStore>(), id};
            auto v = points.vertices().begin();
            for (const auto &pose : part->Transforms) {
                rows.push_back({{pose, int32_t(i)}, points.VertexCount() ? **v : InvalidOffset});
                if (points.VertexCount()) ++v;
            }
        }
        WritePlacements(prim, rows, records);
    }

    // Visible rows address the cooked point. Masked rows still address the original sample.
    struct InstanceRow : PointInstancer::Placement {
        uint32_t Point{InvalidOffset}, Original{InvalidOffset};
    };

    void WriteInstanceAttributes(PrimSpec prim, std::span<const InstanceRow> rows, std::span<const uint32_t> records, const PointInstancer *source) {
        const auto &store = R.Resources.get<const MeshStore>();
        std::map<std::string_view, const NamedAttribute *> names;
        for (auto id : records)
            store.ForEachNamedAttribute(id, [&](uint32_t, const NamedAttribute &entry) {
                if (entry.PublicVertex()) names.emplace(entry.NameView(), &entry);
            });
        const auto original = source ? std::span{source->Attributes} : std::span<const CustomAttribute>{};
        for (const auto &[name, entry] : names) {
            const auto type = entry->Type;
            const auto held = std::ranges::find_if(original, [&](const auto &a) { return a.Name == entry->Name && a.Type == type; });
            WithAttributeScalar(type, [&]<AttributeScalar T>() {
                const auto values = records | std::views::transform([&](auto id) { return store.VertexAttribute<T>(id, name); }) | std::ranges::to<std::vector>();
                const auto get = [&](const InstanceRow &row) {
                    T value{};
                    if (row.Point != InvalidOffset) {
                        const auto &v = values[row.Slot];
                        if (!v.Values.empty()) value = v[row.Point];
                    } else if (held != original.end() && row.Original != InvalidOffset) {
                        const auto i = held->Interpolation == SurfaceInterpolation::Constant ? 0u : row.Original;
                        std::memcpy(&value, held->Words.data() + size_t(i) * AttributeComponents(type), sizeof(value));
                    }
                    return AttributeValueOf(value);
                };
                const auto array = AttributeArrayType(StorageOf<decltype(get(rows.front()))>, name);
                // Keep a shared value compact until an edit makes it vary. Timed rows need
                // one interpolation for the entire animation, including later point edits.
                const bool shared = !prim.Sampling && entry->Interpolation == SurfaceInterpolation::Constant && !rows.empty() &&
                    std::ranges::all_of(rows, [&, first = get(rows.front())](const auto &row) { return get(row) == first; });
                const auto interpolation = shared ? "constant" : entry->Interpolation == SurfaceInterpolation::Varying ? "varying" :
                                                                                                                         "vertex";
                WriteArray(PrimvarAttribute(prim, name, array, interpolation), shared ? rows.first(1) : rows, get);
            });
        }
    }

    void WritePlacements(PrimSpec prim, std::span<const InstanceRow> rows, std::span<const uint32_t> records, const PointInstancer *source = nullptr) {
        using Row = PointInstancer::Placement;
        WriteInstanceAttributes(prim, rows, records, source);
        const auto write = [&](std::string_view name, std::string_view type, auto get) { WriteArray(Attr(prim, name, type), rows, get); };
        write("protoIndices", "int[]", &Row::Slot);
        write("positions", "point3f[]", [](const Row &row) { return ToFloat3(row.Pose.P); });
        // Animated orientations need one type for the entire sequence.
        std::vector<Quath> halves;
        if (!prim.Sampling) {
            for (const auto &row : rows) {
                const auto h = HalfRotation(row.Pose.R);
                if (!h) break;
                halves.push_back(*h);
            }
        }
        if (!prim.Sampling && halves.size() == rows.size()) PutArray(prim, "orientations", "quath[]", std::span<const Quath>{halves});
        else write("orientationsf", "quatf[]", [](const Row &row) { return LoadableRotation(row.Pose.R); });
        write("scales", "float3[]", [](const Row &row) { return ToFloat3(row.Pose.S); });
        // Filtering rows can change implicit IDs. Keep masks attached to the same placements.
        if (source && (source->HasIds || !std::ranges::equal(rows, std::views::iota(int64_t{0}, int64_t(rows.size())), {}, &Row::Id))) write("ids", "int64[]", &Row::Id);
        else if (prim.Sampling) PutArray<int64_t>(prim, "ids", "int64[]", {});
        if (prim.Sampling || (source && !source->Invisible.empty()))
            PutArray(prim, "invisibleIds", "int64[]", source ? std::span{source->Invisible} : std::span<const int64_t>{});
        if (source) prim.Owner->Specs[prim.Index].InactiveIds = source->Inactive;
    }
    std::map<state::Entity, std::string> PointPrototypePaths;
    // Wrap multiple subgraph roots in a prototype prim.
    std::string InstancerPrototype(const std::string &instancer, state::Entity subgraph, std::vector<std::pair<state::Entity, std::string>> &roots_out) {
        const auto roots = RootsOf(subgraph);
        if (roots.size() == 1u) {
            const auto *path = R.try_get<const PrimPath>(roots.front());
            auto prototype = path && path->Value.starts_with(instancer + "/") && !Used.contains(path->Value) ? path->Value : UniquePath(instancer, GetName(R, roots.front()));
            Used.insert(prototype);
            roots_out.emplace_back(roots.front(), prototype);
            return prototype;
        }
        const auto prototype = UniquePath(instancer, GetName(R, subgraph));
        for (const auto root : roots) roots_out.emplace_back(root, UniquePath(prototype, GetName(R, root)));
        return prototype;
    }

    static std::array<uint32_t, 2> EdgeEnds(const Mesh &mesh, std::span<const uint32_t> corners, uint32_t edge) {
        const auto &c = mesh.GetConnectivity();
        const auto h = c.EdgeHalfedge(edge);
        const auto vertex = [&](Mesh::HH hh) { return mesh.VertexOrdinal(Mesh::VH{corners[*hh]}); };
        return {vertex(c.Previous(h)), vertex(h)};
    }

    // Use bone order for joints and SkelAnimation for bone channels.
    void WriteSkeleton(PrimSpec prim, const std::string &path, state::Entity e) {
        const auto &object = R.get<const ArmatureObject>(e);
        const auto &armature = R.get<const Armature>(object.Entity);
        const auto n = uint32_t(armature.Bones.size());
        std::vector<Token> joints(n);
        std::vector<std::string> joint_paths(n);
        std::set<std::string, std::less<>> taken;
        const auto joint_path = [&](this auto &self, uint32_t i) -> const std::string & {
            if (!joint_paths[i].empty()) return joint_paths[i];
            const auto parent = armature.Bones[i].ParentIndex;
            const auto prefix = parent == InvalidBoneIndex ? std::string{} : self(parent) + "/";
            auto candidate = prefix + PrimName(armature.Bones[i].Name);
            for (uint32_t k = 1; taken.contains(candidate); ++k) candidate = std::format("{}{}_{}", prefix, PrimName(armature.Bones[i].Name), k);
            taken.insert(candidate);
            return joint_paths[i] = std::move(candidate);
        };
        for (uint32_t i = 0; i < n; ++i) joints[i] = {joint_path(i)};
        // Use doubles for exact float recovery after decomposition and inversion.
        // Invert the first skin's matrices, defaulting to identity for missing matrices and rest pose for unskinned bones.
        std::vector<Matrix4> rest(n), bind(n);
        for (uint32_t i = 0; i < n; ++i) {
            const auto parent = armature.Bones[i].ParentIndex;
            rest[i] = Compose(armature.Bones[i].RestLocal);
            bind[i] = parent == InvalidBoneIndex ? rest[i] : Multiply(bind[parent], rest[i]);
        }
        if (!armature.JointOrderToBoneIndex.empty()) {
            const auto &skin = armature.Skins.front();
            for (uint32_t k = 0; k < skin.OrderedJointNodeIndices.size(); ++k) {
                if (const auto bone = armature.JointOrderToBoneIndex[0][k]; bone != InvalidBoneIndex) bind[bone] = k < skin.InverseBindMatrices.size() ? InverseAffine(ToMatrix4(skin.InverseBindMatrices[k])) : Matrix4{Identity4};
            }
        }
        for (uint32_t i = 0; i < n; ++i)
            if (armature.Bones[i].Bind) bind[i] = ToMatrix4(*armature.Bones[i].Bind);
        Binds[e] = bind;
        const auto rest_matrices = rest | std::views::transform([](const Matrix4 &m) { return std::bit_cast<Matrix4d>(m); }) | std::ranges::to<std::vector>();
        const auto bind_matrices = bind | std::views::transform([](const Matrix4 &m) { return std::bit_cast<Matrix4d>(m); }) | std::ranges::to<std::vector>();
        PutArray(prim, "joints", "token[]", std::span<const Token>{joints}, true);
        if (std::ranges::any_of(std::views::iota(0u, n), [&](uint32_t i) { return joint_paths[i].substr(joint_paths[i].rfind('/') + 1u) != armature.Bones[i].Name; })) {
            PutArray(prim, "jointNames", "token[]", std::span<const Token>{armature.Bones | std::views::transform([](const ArmatureBone &bone) { return Token{bone.Name}; }) | std::ranges::to<std::vector>()}, true);
        }
        // A bone entity is named apart from its joint when another entity holds the joint's name.
        if (const auto names = object.BoneEntities | std::views::transform([&](state::Entity bone) { return Token{std::string{GetName(R, bone)}}; }) | std::ranges::to<std::vector>(); !std::ranges::equal(names, armature.Bones, {}, &Token::Text, &ArmatureBone::Name))
            SetArray(Custom(prim, "boneNames", "token[]"), std::span<const Token>{names});
        PutArray(prim, "restTransforms", "matrix4d[]", std::span<const Matrix4d>{rest_matrices}, true);
        // Preserve bone rest transforms separately when decomposition changes them.
        if (std::ranges::any_of(std::views::iota(0u, n), [&](uint32_t i) { return Decompose(rest[i]) != armature.Bones[i].RestLocal; })) {
            SetArray(Custom(prim, "restTranslations", "float3[]"), std::span<const Float3>{armature.Bones | std::views::transform([](const ArmatureBone &bone) { return ToFloat3(bone.RestLocal.P); }) | std::ranges::to<std::vector>()});
            SetArray(Custom(prim, "restRotations", "quatf[]"), std::span<const Quatf>{armature.Bones | std::views::transform([](const ArmatureBone &bone) { return ToQuatf(bone.RestLocal.R); }) | std::ranges::to<std::vector>()});
            SetArray(Custom(prim, "restScales", "float3[]"), std::span<const Float3>{armature.Bones | std::views::transform([](const ArmatureBone &bone) { return ToFloat3(bone.RestLocal.S); }) | std::ranges::to<std::vector>()});
        }
        PutArray(prim, "bindTransforms", "matrix4d[]", std::span<const Matrix4d>{bind_matrices}, true);
        // Preserve constraints in stack order with inverse matrices for Child Of.
        uint32_t constraint_count = 0;
        for (uint32_t i = 0; i < n && i < object.BoneEntities.size(); ++i) {
            const auto *constraints = R.try_get<const BoneConstraints>(object.BoneEntities[i]);
            for (const auto &constraint : constraints ? constraints->Stack : std::vector<BoneConstraint>{}) {
                const auto name = std::format("constraint{}:", constraint_count++);
                PutCustom(prim, name + "joint", "token", joints[i]);
                PutCustom(prim, name + "influence", "float", constraint.Influence);
                if (const auto target = Paths.find(constraint.TargetEntity); target != Paths.end()) Bind(prim, std::format("{}{}target", MeshEditorNamespace, name), std::array{target->second});
                if (const auto *child_of = std::get_if<ChildOfData>(&constraint.Data)) PutCustom(prim, name + "inverseMatrix", "matrix4d", std::bit_cast<Matrix4d>(ToMatrix4(child_of->InverseMatrix)));
            }
        }
        SkeletonJoints[e] = std::move(joints);
        // Sample each transform field at the union of its bone key times or use rest values when unanimated.
        std::array<std::vector<const AnimationChannel *>, 3> keyed;
        for (uint32_t i = 0; i < n && i < object.BoneEntities.size(); ++i) {
            const auto bone = object.BoneEntities[i];
            const auto targets = animation::TransformTargets(R, bone);
            for (uint32_t k = 0; k < 3; ++k)
                if (const auto *channel = ChannelOf(bone, targets[k])) {
                    if (keyed[k].empty()) keyed[k].resize(n);
                    keyed[k][i] = channel;
                }
        }
        if (std::ranges::all_of(keyed, &std::vector<const AnimationChannel *>::empty)) return;
        const auto animation_path = UniquePath(path, "Animation");
        const auto animation = DefinePrim(S, animation_path, "SkelAnimation");
        PutArray(animation, "joints", "token[]", std::span<const Token>{SkeletonJoints[e]}, true);
        // Sample each bone once for both the USD local transform and its full-precision rest-relative value.
        const auto write = [&]<auto M>(unsigned k, std::string_view name, std::string_view type, auto encode, auto encode_delta, std::string_view delta_type) {
            const auto attribute = Attr(animation, name, type);
            const auto &channels = keyed[k];
            std::vector<decltype(encode(Transform{}.*M))> values(n);
            if (channels.empty()) {
                for (uint32_t i = 0; i < n; ++i) values[i] = encode(armature.Bones[i].RestLocal.*M);
                return SetArray(attribute, std::span{std::as_const(values)});
            }
            const auto relative = Custom(animation, name, delta_type);
            std::vector<decltype(encode_delta(Transform{}.*M))> deltas(n);
            std::vector<bool> at_rest(n, true);
            // Joint and sample pairs for the samples a joint takes at the key times of other joints.
            std::vector<int32_t> filled;
            int32_t sample = 0;
            ForEachSample(channels, [&](double t, double code) {
                for (uint32_t i = 0; i < n; ++i) {
                    const auto &local = armature.Bones[i].RestLocal;
                    BoneDelta delta;
                    if (channels[i]) animation::ApplyChannel(delta, *channels[i], t);
                    if (channels[i] && !std::ranges::binary_search(channels[i]->Times, t)) filled.append_range(std::array{int32_t(i), sample});
                    const auto offset = delta.Value.*M;
                    if (offset != Transform{}.*M) at_rest[i] = false;
                    values[i] = encode(channels[i] ? ComposeWithDelta(local, delta.Value).*M : local.*M);
                    deltas[i] = encode_delta(offset);
                }
                SetArray(attribute, std::span{std::as_const(values)}, code);
                SetArray(relative, std::span{std::as_const(deltas)}, code);
                ++sample;
            });
            if (!filled.empty()) SetArray(Custom(animation, std::format("filled:{}", name), "int[]"), std::span<const int32_t>{filled});
            std::vector<Token> explicit_keys;
            for (uint32_t i = 0; i < n; ++i)
                if (channels[i] && at_rest[i]) explicit_keys.push_back(SkeletonJoints[e][i]);
            if (!explicit_keys.empty()) SetArray(Custom(animation, std::format("keyedAtRest:{}", name), "token[]"), std::span<const Token>{explicit_keys});
        };
        write.template operator()<&Transform::P>(0, "translations", "float3[]", ToFloat3, ToFloat3, "float3[]");
        write.template operator()<&Transform::R>(1, "rotations", "quatf[]", ToQuatf, ToQuatf, "quatf[]");
        write.template operator()<&Transform::S>(2, "scales", "half3[]", [](vec3 s) { return Half3{Half(s.x), Half(s.y), Half(s.z)}; }, ToFloat3, "float3[]");
        Apply(prim, "SkelBindingAPI");
        Bind(prim, "skel:animationSource", std::array{animation_path});
    }
    std::map<state::Entity, std::vector<Token>> SkeletonJoints{};
    std::map<state::Entity, std::vector<Matrix4>> Binds{};

    void WriteSkin(PrimSpec prim, const std::string &path, state::Entity object, uint32_t store_id) {
        const auto &meshes = R.Resources.get<const MeshStore>();
        const auto &record = meshes.Get(store_id);
        const auto *modifier = R.try_get<const ArmatureModifier>(object);
        if (!modifier) {
            if (record.StoredTargets() == 0u) return;
            // For blend shapes without an armature, bind a sibling skeleton with one joint at the origin for weights.
            const auto skeleton_path = UniquePath(std::string_view{path}.substr(0, path.rfind('/')), "Skel");
            const auto skeleton = DefinePrim(S, skeleton_path, "Skeleton");
            const std::array joints{Token{"joint1"}};
            const std::array identity{std::bit_cast<Matrix4d>(Identity4)};
            PutArray(skeleton, "joints", "token[]", std::span<const Token>{joints}, true);
            PutArray(skeleton, "restTransforms", "matrix4d[]", std::span<const Matrix4d>{identity}, true);
            PutArray(skeleton, "bindTransforms", "matrix4d[]", std::span<const Matrix4d>{identity}, true);
            SkeletonPaths[object] = skeleton_path;
            Apply(prim, "SkelBindingAPI");
            Bind(prim, "skel:skeleton", std::array{skeleton_path});
            WriteBlendShapes(prim, path, object, store_id, object);
            return;
        }
        const auto skeleton = SkeletonPaths.find(modifier->ArmatureObjectEntity);
        if (skeleton == SkeletonPaths.end()) return;
        const auto &armature = R.get<const Armature>(modifier->ArmatureEntity);
        Apply(prim, "SkelBindingAPI");
        Bind(prim, "skel:skeleton", std::array{skeleton->second});
        if (!record.SkinGroups || modifier->SkinSlot >= armature.Skins.size()) return;
        const auto &skin = armature.Skins[modifier->SkinSlot];
        const auto bone_of = modifier->SkinSlot < armature.JointOrderToBoneIndex.size() ? armature.JointOrderToBoneIndex[modifier->SkinSlot] : std::vector<uint32_t>(skin.OrderedJointNodeIndices.size(), InvalidBoneIndex);
        if (modifier->DualQuaternion) Put(prim, "primvars:skel:skinningMethod", "token", Token{"dualQuaternion"});
        const auto &bind = Binds.at(modifier->ArmatureObjectEntity);
        Matrix4 geom_bind = ToMatrix4(skin.GeometryBind);
        const auto inverse_bind = [&](uint32_t k) { return k < skin.InverseBindMatrices.size() ? skin.InverseBindMatrices[k] : I4; };
        // Write an explicit joint list for nondefault order and index point influences into it.
        const bool listed = !std::ranges::equal(bone_of, std::views::iota(0u, uint32_t(bind.size())));
        if (listed) {
            const auto &tokens = SkeletonJoints.at(modifier->ArmatureObjectEntity);
            PutArray(prim, "skel:joints", "token[]", std::span<const Token>{bone_of | std::views::transform([&](uint32_t bone) { return bone < tokens.size() ? tokens[bone] : Token{}; }) | std::ranges::to<std::vector>()}, true);
        }
        // Preserve explicit inverse bind matrices when recomputing from skeleton and geometry transforms changes values.
        std::vector<mat4> inverse_binds(bone_of.size());
        bool held_inverse_binds = false;
        for (uint32_t k = 0; k < bone_of.size(); ++k) {
            inverse_binds[k] = bone_of[k] == InvalidBoneIndex ? I4 : ToMat4(InverseAffine(bind[bone_of[k]]));
            const auto held = inverse_bind(k);
            if (std::memcmp(&inverse_binds[k], &held, sizeof(mat4)) == 0) continue;
            inverse_binds[k] = held;
            held_inverse_binds = true;
        }
        // glTF can fold a different geometry bind into each skin's inverse binds.
        // Recover the same correction on subsequent USD saves, including after a rest-pose edit.
        if (held_inverse_binds) {
            for (uint32_t k = 0; k < bone_of.size(); ++k) {
                if (bone_of[k] == InvalidBoneIndex) continue;
                const auto correction = Multiply(bind[bone_of[k]], ToMatrix4(inverse_bind(k)));
                if (!std::ranges::equal(correction, Identity4, [](double a, double b) { return std::abs(a - b) < 1.e-6; }))
                    geom_bind = Multiply(correction, geom_bind);
                break;
            }
        }
        if (geom_bind != ToMatrix4(skin.GeometryBind)) Put(prim, "mesheditor:geometryBind", "matrix4d", std::bit_cast<Matrix4d>(ToMatrix4(skin.GeometryBind)));
        if (held_inverse_binds) SetArray(Custom(prim, "inverseBindMatrices", "matrix4d[]"), std::span<const Matrix4d>{inverse_binds | std::views::transform([](const mat4 &m) { return std::bit_cast<Matrix4d>(ToMatrix4(m)); }) | std::ranges::to<std::vector>()});
        const Mesh mesh{meshes, store_id};
        const auto &arenas = meshes.Arenas();
        const auto vertex_count = mesh.VertexCount();
        const auto joint_of = [&](uint32_t joint) { return joint < bone_of.size() ? int32_t(listed ? joint : bone_of[joint]) : 0; };
        const auto groups = record.SkinGroups;
        // Use a common influence count through the last occupied slot across all points.
        uint32_t influences = 1;
        const auto first = vertex_count ? **mesh.vertices().begin() : 0u;
        bool constant = vertex_count > 0;
        for (const auto v : mesh.vertices()) {
            for (uint32_t g = 0; g < groups; ++g) {
                const auto &deform = arenas.Skin.Get(record.Skin, *v, g, groups);
                if (constant) {
                    const auto &initial = arenas.Skin.Get(record.Skin, first, g, groups);
                    constant = initial.Joints == deform.Joints && initial.Weights == deform.Weights;
                }
                for (uint32_t k = 4; k-- > 0 && 4 * g + k >= influences;) {
                    if (joint_of(deform.Joints[k]) != 0 || deform.Weights[k] != 0) influences = 4 * g + k + 1;
                }
            }
        }
        const size_t entries = (constant ? 1 : size_t(vertex_count)) * influences;
        const auto element = [&](AttributeSpec attribute) {
            SetMetadata(attribute, "interpolation", ScalarValue(Token{constant ? "constant" : "vertex"}));
            SetMetadata(attribute, "elementSize", ScalarValue(int32_t(influences)));
            return attribute;
        };
        FillArray<int32_t>(element(Attr(prim, "primvars:skel:jointIndices", "int[]")), entries, [&](std::span<int32_t> out) {
            uint32_t i = 0;
            for (const auto v : mesh.vertices()) {
                for (uint32_t k = 0; k < influences; ++k) out[i * influences + k] = joint_of(arenas.Skin.Get(record.Skin, *v, k / 4u, groups).Joints[k % 4u]);
                if (constant) break;
                ++i;
            }
        });
        FillArray<float>(element(Attr(prim, "primvars:skel:jointWeights", "float[]")), entries, [&](std::span<float> out) {
            uint32_t i = 0;
            std::vector<vec4> weights(groups);
            for (const auto v : mesh.vertices()) {
                for (uint32_t g = 0; g < groups; ++g) weights[g] = arenas.Skin.Get(record.Skin, *v, g, groups).Weights;
                LoadableWeights(weights);
                for (uint32_t k = 0; k < influences; ++k) out[i * influences + k] = weights[k / 4u][k % 4u];
                if (constant) break;
                ++i;
            }
        });
        if (geom_bind != Identity4) Put(prim, "primvars:skel:geomBindTransform", "matrix4d", std::bit_cast<Matrix4d>(geom_bind));
        WriteBlendShapes(prim, path, object, store_id, modifier->ArmatureObjectEntity);
    }

    // Choose the nearest scale yielding exact weights after import renormalization.
    static void LoadableWeights(std::span<vec4> w) {
        if (WeightScale(w) == 1.f) return;
        std::vector<vec4> x(w.size());
        const auto scaled = [&](float inv) {
            for (size_t g = 0; g < w.size(); ++g) {
                for (uint32_t k = 0; k < 4; ++k) x[g][k] = Solve(double(w[g][k]) / inv, [&](float c) { return c * inv == w[g][k]; });
            }
            return std::span<const vec4>{x};
        };
        const auto renormalizes = [&](float inv) {
            const auto y = scaled(inv);
            const float scale = WeightScale(y);
            for (size_t g = 0; g < y.size(); ++g) {
                for (uint32_t k = 0; k < 4; ++k) {
                    if (y[g][k] * scale != w[g][k]) return false;
                }
            }
            return true;
        };
        scaled(Solve(1.0, renormalizes, 8));
        std::ranges::copy(x, w.begin());
    }

    static std::array<float, 4> Normalized(std::array<float, 4> x) {
        const float length = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
        return length > 0 ? std::array{x[0] / length, x[1] / length, x[2] / length, x[3] / length} : std::array{0.f, 0.f, 0.f, 1.f};
    }
    // Search nearby half components for an exact rotation after normalization.
    static std::optional<Quath> HalfRotation(quat q) {
        const std::array target{q.x, q.y, q.z, q.w};
        std::array<std::array<Half, 3>, 4> near;
        for (int k = 0; k < 4; ++k) {
            const auto bits = std::bit_cast<uint16_t>(Half(target[k]));
            near[k] = {Half(target[k]), std::bit_cast<Half>(uint16_t(bits + 1u)), std::bit_cast<Half>(uint16_t(bits - 1u))};
        }
        for (uint32_t c = 0; c < 81u; ++c) {
            const std::array h{near[0][c % 3u], near[1][c / 3u % 3u], near[2][c / 9u % 3u], near[3][c / 27u]};
            if (Normalized({float(h[0]), float(h[1]), float(h[2]), float(h[3])}) == target) return Quath{{h[0], h[1], h[2]}, h[3]};
        }
        return {};
    }
    static Quatf LoadableRotation(quat q) {
        const std::array target{q.x, q.y, q.z, q.w};
        const auto scaled = [&](float length) {
            std::array<float, 4> x;
            for (int k = 0; k < 4; ++k) x[k] = Solve(double(target[k]) * length, [&](float c) { return c / length == target[k]; });
            return x;
        };
        const auto x = scaled(Solve(1.0, [&](float length) { return Normalized(scaled(length)) == target; }, 8));
        return {{x[0], x[1], x[2]}, x[3]};
    }

    void WriteBlendShapes(PrimSpec prim, const std::string &path, state::Entity object, uint32_t store_id, state::Entity armature_object) {
        const auto &meshes = R.Resources.get<const MeshStore>();
        const auto &record = meshes.Get(store_id);
        const auto count = record.StoredTargets();
        if (count == 0) return;
        const Mesh mesh{meshes, store_id};
        std::vector<Token> names;
        auto &used = WeightNames[armature_object];
        const auto *binding = R.try_get<const MorphWeightRange>(object);
        auto &paths = ShapePaths[store_id];
        const auto &layers = meshes.Arenas().Morph;
        for (uint32_t t = 0; t < record.Shapes.size(); ++t) {
            const auto &family = record.Shapes[t];
            const auto &primary = family.Primary;
            const auto &base = binding && t < binding->Channels.size() && !binding->Channels[t].empty() ? binding->Channels[t] : primary.Name;
            std::string token = base;
            for (uint32_t k = 1; !used.insert(token).second; ++k) token = std::format("{}_{}", base, k);
            names.push_back({std::move(token)});
            if (t < paths.size()) continue;
            const auto shape_path = UniquePath(path, primary.Name);
            const auto shape = DefinePrim(S, shape_path, "BlendShape");
            std::vector<int32_t> indices;
            int32_t index = 0;
            for (const auto v : mesh.vertices()) {
                bool any = false;
                family.EachLayer([&](const auto &l) {
                    const auto &d = layers.Get(record.Morph, *v, l.Layer, count);
                    any |= d.PositionDelta != vec3{} || d.NormalDelta != vec3{};
                });
                if (any) indices.push_back(index);
                ++index;
            }
            const bool sparse = !indices.empty() && indices.size() * 4 < mesh.VertexCount() * 3;
            if (sparse) PutArray(shape, "pointIndices", "int[]", std::span<const int32_t>{indices}, true);
            family.EachLayer([&](const ShapeLayer &l) {
                const bool main = l.Layer == primary.Layer;
                const auto name = main ? std::string{"offsets"} : "inbetweens:" + l.Name;
                const auto write = [&](bool normals) {
                    auto attr = Attr(shape, normals ? (main ? "normalOffsets" : name + ":normalOffsets") : name, "vector3f[]", true);
                    if (!main && !normals) SetMetadata(attr, "weight", ScalarValue(l.Weight));
                    FillArray<Float3>(attr, sparse ? indices.size() : mesh.VertexCount(), [&](auto out) {
                        size_t i = 0;
                        int32_t j = 0;
                        for (const auto v : mesh.vertices()) {
                            if (sparse && (i == indices.size() || indices[i] != j++)) continue;
                            const auto &d = layers.Get(record.Morph, *v, l.Layer, count);
                            out[i++] = ToFloat3(normals ? d.NormalDelta : d.PositionDelta);
                        }
                    });
                };
                write(false);
                if (l.Normals) write(true);
            });
            paths.push_back(shape_path);
        }
        PutArray(prim, "skel:blendShapes", "token[]", std::span<const Token>{names}, true);
        Bind(prim, "skel:blendShapeTargets", paths);
        auto defaults = record.DefaultMorphWeights;
        animation::ReadField(R, object, animation::WeightsTarget(R, object), defaults);
        BlendShapes[armature_object].push_back({object, std::move(names), std::move(defaults)});
    }
    std::map<uint32_t, std::vector<std::string>> ShapePaths;
    std::map<state::Entity, std::set<std::string>> WeightNames;
    struct ShapeWeights {
        state::Entity Object;
        std::vector<Token> Names;
        std::vector<float> Defaults;
    };
    std::map<state::Entity, std::vector<ShapeWeights>> BlendShapes{};

    void WriteShapeWeights() {
        for (const auto &[armature_object, shapes] : BlendShapes) {
            const auto &skeleton_path = SkeletonPaths.at(armature_object);
            const auto skeleton = *PrimAt(S, skeleton_path);
            std::string animation_path;
            if (const auto source = RelationshipOf(skeleton, "skel:animationSource")) {
                if (const auto targets = Targets(*source); !targets.empty()) animation_path = targets.front();
            }
            if (animation_path.empty()) {
                animation_path = UniquePath(skeleton_path, "Animation");
                const auto animation = DefinePrim(S, animation_path, "SkelAnimation");
                PutArray(animation, "joints", "token[]", std::span<const Token>{SkeletonJoints[armature_object]}, true);
                Apply(skeleton, "SkelBindingAPI");
                Bind(skeleton, "skel:animationSource", std::array{animation_path});
            }
            const auto animation = *PrimAt(S, animation_path);
            std::vector<Token> names;
            std::vector<float> defaults;
            std::vector<const AnimationChannel *> channels;
            std::vector<size_t> offsets;
            for (const auto &shape : shapes) {
                const auto first = names.size();
                names.append_range(shape.Names);
                defaults.append_range(shape.Defaults);
                defaults.resize(names.size());
                for (const auto *ch : ChannelsOf(shape.Object)) {
                    if (ch->Target.Component != state::Key<MorphWeightRange>()) continue;
                    const auto offset = first + ch->Target.Offset / sizeof(float);
                    if (offset + ch->Target.Count > defaults.size()) continue;
                    if (ch->Rest.size() == ch->Target.Count) std::ranges::copy(ch->Rest, defaults.begin() + offset);
                    channels.push_back(ch);
                    offsets.push_back(offset);
                }
            }
            PutArray(animation, "blendShapes", "token[]", std::span<const Token>{names}, true);
            const auto weights = Attr(animation, "blendShapeWeights", "float[]");
            SetArray(weights, std::span<const float>{defaults});
            auto values = defaults;
            ForEachSample(channels, [&](double time, double code) {
                for (size_t i = 0; i < channels.size(); ++i) animation::EvaluateChannel(*channels[i], time, std::span{values}.subspan(offsets[i], channels[i]->Target.Count));
                SetArray(weights, std::span<const float>{values}, code);
            });
        }
    }

    // Search nearby floats for the closest estimate with an exact round trip.
    static float Solve(double estimate, auto &&reads_back, uint32_t steps = 16) {
        const float nearest = float(estimate);
        if (reads_back(nearest)) return nearest;
        for (float below = nearest, above = nearest; const auto _ : std::views::iota(0u, steps)) {
            below = std::nextafter(below, -INFINITY), above = std::nextafter(above, INFINITY);
            if (reads_back(below)) return below;
            if (reads_back(above)) return above;
        }
        return nearest;
    }
    static float Unscaled(float value, float unit) {
        return Solve(double(value) / unit, [&](float x) { return x * unit == value; });
    }
    static constexpr float Radians = std::numbers::pi_v<float> / 180.f;
    // Distinguish negative zero from the default positive zero.
    static bool Authored(float value) { return value != 0.f || std::signbit(value); }

    // Represent childless frame empties within physics prims.
    std::set<state::Entity> PhysicsFrames{};
    std::map<state::Entity, int32_t> FramePlaces{}; // Sibling or root index excluding graph-generated instances
    bool IsFrame(state::Entity e) const {
        if (e == state::Null || !R.valid(e) || !R.all_of<ObjectKind>(e) || R.get<const ObjectKind>(e).Value != ObjectType::Empty) return false;
        if (R.any_of<PhysicsMotion, ::Instance, TransformStack, ResetTransform>(e)) return false;
        const ::Children children{&R, e};
        return children.begin() == children.end();
    }
    // Use the object's gprim or a guide below an Empty for collider frames.
    void FindPhysicsFrames() {
        for (const auto [e, joint] : R.view<const PhysicsJoint>().each()) {
            if (IsFrame(e)) PhysicsFrames.insert(e);
            if (IsFrame(joint.ConnectedNode)) PhysicsFrames.insert(joint.ConnectedNode);
        }
        for (const auto [e, collider] : R.view<const ColliderShape>().each()) {
            const auto parent = ParentOrNull(R, e);
            if (IsMeshBackedShape(collider.Shape) || parent == state::Null || !R.all_of<ObjectGeometry>(parent) || !IsFrame(e) || PhysicsFrames.contains(e)) continue;
            PhysicsFrames.insert(e);
            if (!OwnedCollider(e, GeometryKind(parent), collider)) PhysicsFrames.erase(e);
        }
        const auto scene = FrameScene(R);
        std::set<state::Entity> parents;
        for (const auto frame : PhysicsFrames) parents.insert(ParentOrNull(R, frame));
        for (const auto parent : parents) {
            int32_t place = 0;
            for (const auto child : ::Children{&R, parent}) {
                if (parent == state::Null && !InScene(R, child, scene)) continue;
                if (PhysicsFrames.contains(child)) FramePlaces.emplace(child, place);
                ++place;
            }
        }
    }

    std::optional<PhysicsShape> GprimCollider(const GprimShape &shape, bool double_sided) const {
        const auto height = [](float h) { return std::max(h, physics::MinShapeHeight); };
        if (shape.Type == "Cube") return physics::Box{vec3{r_get<primitive::Cube>(shape.Generator).HalfExtents.x * 2.f}};
        if (shape.Type == "Sphere") return physics::Sphere{r_get<primitive::UVSphere>(shape.Generator).Radius};
        if (ClipOf(shape.Generator)) return {};
        if (shape.Type.starts_with("Capsule")) {
            const auto &c = r_get<primitive::Capsule>(shape.Generator);
            return physics::Capsule{height(c.Height), c.TopRadius.value_or(c.Radius), c.Radius};
        }
        if (shape.Type == "Cylinder" || shape.Type == "Cone" || shape.Type == "Cylinder_1") {
            const auto &c = r_get<primitive::Cylinder>(shape.Generator);
            return physics::Cylinder{height(c.Height), c.TopRadius.value_or(c.Radius), c.Radius};
        }
        if (shape.Type == "Plane") {
            const auto &p = r_get<primitive::Plane>(shape.Generator);
            return physics::Plane{p.HalfExtents.x * 2.f, p.HalfExtents.y * 2.f, double_sided};
        }
        return {};
    }
    // Match the importer's bounding box or sphere approximation and center.
    std::optional<std::string_view> BoundingApproximation(uint32_t store_id, const ColliderShape &collider) const {
        const auto &meshes = R.Resources.get<const MeshStore>();
        const auto &arenas = meshes.Arenas();
        vec3 low{INFINITY}, high{-INFINITY};
        std::vector<vec3> points;
        arenas.Vertices.ForEach(meshes.Get(store_id).Vertices, [&](ElementHandle, uint32_t address) { points.push_back(arenas.Vertices.Get({address, 1u})[0].Position); });
        for (const auto &p : points) low = Min(low, p), high = Max(high, p);
        const auto center = (low + high) / 2.f;
        if (collider.LocalOffset != center) return {};
        if (const auto *box = std::get_if<physics::Box>(&collider.Shape); box && box->Size == high - low) return "boundingCube";
        if (const auto *sphere = std::get_if<physics::Sphere>(&collider.Shape)) {
            float radius = 0;
            for (const auto &p : points) radius = std::max(radius, Length(p - center));
            if (sphere->Radius == radius) return "boundingSphere";
        }
        return {};
    }

    std::map<state::Entity, std::string> PhysicsMaterialPaths{};
    std::map<state::Entity, std::string> PhysicsPrimPaths{};
    std::vector<std::pair<state::Entity, std::string>> FilteredColliders{};
    std::map<state::Entity, std::string> GroupPaths{};
    std::string PhysicsPath(std::string_view name) {
        if (!Used.contains("/Physics")) {
            DefinePrim(S, "/Physics", "Scope");
            Used.insert("/Physics");
        }
        return UniquePath("/Physics", name);
    }
    std::string PhysicsMaterialPath(state::Entity material) {
        if (const auto found = PhysicsMaterialPaths.find(material); found != PhysicsMaterialPaths.end()) return found->second;
        const auto &m = R.get<const PhysicsMaterial>(material);
        const auto path = PhysicsPath(m.Name.empty() ? "PhysicsMaterial" : m.Name);
        const auto prim = DefinePrim(S, path, "Material");
        PutDisplayName(prim, path, m.Name);
        Apply(prim, "PhysicsMaterialAPI");
        Put(prim, "physics:staticFriction", "float", m.StaticFriction);
        Put(prim, "physics:dynamicFriction", "float", m.DynamicFriction);
        Put(prim, "physics:restitution", "float", m.Restitution);
        // Use custom attributes for combine modes other than the UsdPhysics average.
        if (m.FrictionCombine != PhysicsCombineMode::Average) PutCustom(prim, "frictionCombine", "token", Token{std::string{CombineModeTokens[uint8_t(m.FrictionCombine)]}});
        if (m.RestitutionCombine != PhysicsCombineMode::Average) PutCustom(prim, "restitutionCombine", "token", Token{std::string{CombineModeTokens[uint8_t(m.RestitutionCombine)]}});
        PhysicsMaterialPaths.emplace(material, path);
        return path;
    }

    // Return an approximation token (empty for none) or no value for a separate guide.
    // Use guides for child mesh colliders, transformed shapes and shape mismatches.
    std::optional<std::string_view> OwnedCollider(state::Entity e, Kind kind, const ColliderShape &collider) const {
        const bool frame = PhysicsFrames.contains(e);
        const auto *geometry = R.try_get<const ObjectGeometry>(frame ? ParentOrNull(R, e) : e);
        if (!geometry) return {};
        if (frame && (!R.all_of<Transform>(e) || R.get<const Transform>(e).P != vec3{0} || R.get<const Transform>(e).S != vec3{1})) return {};
        if (kind == Kind::Shape) {
            const auto shape = *ShapeOf(R, geometry->Entity);
            const auto materials = MaterialsOf(geometry->Entity, R.get<const EvaluatedMesh>(geometry->Entity).StoreId);
            const bool double_sided = !materials.empty() && DoubleSided(materials.front());
            if (collider.LocalOffset == vec3{0} && GprimCollider(shape, double_sided) == collider.Shape) return "";
        } else if (kind == Kind::Mesh && !frame) {
            if (std::holds_alternative<physics::ConvexHull>(collider.Shape)) return "convexHull";
            if (std::holds_alternative<physics::TriangleMesh>(collider.Shape)) return "";
            return BoundingApproximation(R.get<const EvaluatedMesh>(geometry->Entity).StoreId, collider);
        }
        return {};
    }
    bool HoldsGuide(state::Entity object, Kind kind) const {
        const auto guide = [&](state::Entity e) {
            const auto *collider = R.try_get<const ColliderShape>(e);
            return collider && !OwnedCollider(e, kind, *collider);
        };
        if (guide(object)) return true;
        return std::ranges::any_of(::Children{&R, object}, [&](state::Entity child) { return PhysicsFrames.contains(child) && guide(child); });
    }

    void WriteCollider(state::Entity e, const ColliderShape &collider) {
        const bool frame = PhysicsFrames.contains(e);
        const auto object = frame ? ParentOrNull(R, e) : e;
        const auto found = Paths.find(object);
        if (found == Paths.end()) return;
        const auto job = std::ranges::find(Jobs, object, &Job::Entity);
        const auto owned = job == Jobs.end() ? std::nullopt : OwnedCollider(e, job->Kind, collider);
        auto path = owned ? job->Geometry : found->second;
        if (!owned) {
            const auto *mesh = collider.MeshEntity != state::Null ? R.try_get<const EvaluatedMesh>(collider.MeshEntity) : nullptr;
            if (IsMeshBackedShape(collider.Shape) && !mesh) return Problem("Mesh colliders without a mesh are left out");
            path = UniquePath(found->second, "Collider");
            const auto type = std::visit(
                [](const auto &s) -> std::string_view {
                    using T = std::decay_t<decltype(s)>;
                    if constexpr (std::is_same_v<T, physics::Box>) return "Cube";
                    else if constexpr (std::is_same_v<T, physics::Sphere>) return "Sphere";
                    else if constexpr (std::is_same_v<T, physics::Capsule>) return s.RadiusTop == s.RadiusBottom ? "Capsule" : "Capsule_1";
                    else if constexpr (std::is_same_v<T, physics::Cylinder>) return s.RadiusTop == 0.f ? "Cone" : s.RadiusTop == s.RadiusBottom ? "Cylinder" :
                                                                                                                                                  "Cylinder_1";
                    else if constexpr (std::is_same_v<T, physics::Plane>) return "Plane";
                    else return "Mesh";
                },
                collider.Shape
            );
            const auto prim = DefinePrim(S, path, type);
            PutToken(prim, "purpose", "guide");
            if (!frame) PutCustom(prim, "partOfParent", "bool", true);
            // Use hull or triangle approximation on the guide mesh.
            if (IsMeshBackedShape(collider.Shape)) {
                WriteMeshData(prim, collider.MeshEntity, mesh->StoreId, false);
                WriteSubsets(prim, path, collider.MeshEntity, mesh->StoreId);
                PutToken(prim, "subdivisionScheme", "none");
                Apply(prim, "PhysicsMeshCollisionAPI");
                PutToken(prim, "physics:approximation", std::holds_alternative<physics::ConvexHull>(collider.Shape) ? "convexHull" : "none");
            }
            // Apply the collider offset in frame space.
            const auto in_frame = frame ? R.get<const Transform>(e) : Transform{};
            Transform transform{.P = in_frame.P + Rotate(in_frame.R, in_frame.S * collider.LocalOffset), .R = in_frame.R, .S = in_frame.S};
            if (const auto *box = std::get_if<physics::Box>(&collider.Shape)) {
                Put(prim, "size", "double", 1.0);
                transform.S *= box->Size;
            } else if (const auto *sphere = std::get_if<physics::Sphere>(&collider.Shape)) {
                Put(prim, "radius", "double", double(sphere->Radius));
            } else if (const auto *capsule = std::get_if<physics::Capsule>(&collider.Shape)) {
                PutRound(prim, capsule->RadiusBottom, capsule->RadiusTop == capsule->RadiusBottom ? std::nullopt : std::optional{capsule->RadiusTop}, capsule->Height, "Y");
            } else if (const auto *cylinder = std::get_if<physics::Cylinder>(&collider.Shape)) {
                PutRound(prim, cylinder->RadiusBottom, cylinder->RadiusTop == 0.f || cylinder->RadiusTop == cylinder->RadiusBottom ? std::nullopt : std::optional{cylinder->RadiusTop}, cylinder->Height, "Y");
            } else if (const auto *plane = std::get_if<physics::Plane>(&collider.Shape)) {
                // Use a million meters for infinite sides and preserve infinity separately.
                Put(prim, "width", "double", double(plane->SizeX.value_or(1e6f)));
                Put(prim, "length", "double", double(plane->SizeZ.value_or(1e6f)));
                if (!plane->SizeX) PutCustom(prim, "width", "double", double(INFINITY));
                if (!plane->SizeZ) PutCustom(prim, "length", "double", double(INFINITY));
                PutToken(prim, "axis", "Y");
                Put(prim, "doubleSided", "bool", plane->DoubleSided, true);
            }
            WriteTransform(prim, state::Null, transform);
        }
        const auto prim = *PrimAt(S, path);
        PhysicsPrimPaths.try_emplace(e, path);
        Apply(prim, "PhysicsCollisionAPI");
        if (owned && !owned->empty()) {
            Apply(prim, "PhysicsMeshCollisionAPI");
            PutToken(prim, "physics:approximation", *owned);
        }
        if (R.all_of<TriggerTag>(e)) PutCustom(prim, "trigger", "bool", true);
        if (const auto *binding = R.try_get<const ColliderMaterial>(e)) {
            if (binding->PhysicsMaterialEntity != state::Null && R.valid(binding->PhysicsMaterialEntity)) {
                Apply(prim, "MaterialBindingAPI");
                Bind(prim, "material:binding:physics", std::array{PhysicsMaterialPath(binding->PhysicsMaterialEntity)});
            }
            if (binding->CollisionFilterEntity != state::Null && R.valid(binding->CollisionFilterEntity)) {
                FilteredColliders.emplace_back(binding->CollisionFilterEntity, path);
            }
        }
    }

    void WriteBody(state::Entity e, const PhysicsMotion &motion) {
        const auto found = Paths.find(e);
        if (found == Paths.end()) return;
        const auto prim = *PrimAt(S, found->second);
        PhysicsPrimPaths.emplace(e, found->second);
        Apply(prim, "PhysicsRigidBodyAPI");
        if (motion.IsKinematic) Put(prim, "physics:kinematicEnabled", "bool", true);
        if (motion.StartsAsleep) Put(prim, "physics:startsAsleep", "bool", true, true);
        if (motion.Mass || motion.CenterOfMass || motion.InertiaDiagonal) {
            Apply(prim, "PhysicsMassAPI");
            // Store infinite mass and inertia with axes separately because UsdPhysics computes zero entries automatically.
            if (motion.Mass) {
                if (*motion.Mass > 0) Put(prim, "physics:mass", "float", *motion.Mass);
                else PutCustom(prim, "mass", "float", *motion.Mass);
            }
            if (motion.CenterOfMass) Put(prim, "physics:centerOfMass", "point3f", ToFloat3(*motion.CenterOfMass));
            if (motion.InertiaDiagonal) {
                const auto inertia = *motion.InertiaDiagonal;
                if (inertia.x > 0 && inertia.y > 0 && inertia.z > 0) {
                    Put(prim, "physics:diagonalInertia", "float3", ToFloat3(inertia));
                    Put(prim, "physics:principalAxes", "quatf", ToQuatf(motion.InertiaOrientation));
                } else {
                    PutCustom(prim, "diagonalInertia", "float3", ToFloat3(inertia));
                    PutCustom(prim, "principalAxes", "quatf", ToQuatf(motion.InertiaOrientation));
                }
            }
        }
        constexpr PhysicsMotion Default{};
        if (motion.GravityFactor != Default.GravityFactor) PutCustom(prim, "gravityFactor", "float", motion.GravityFactor);
        if (motion.LinearDamping != Default.LinearDamping) PutCustom(prim, "linearDamping", "float", motion.LinearDamping);
        if (motion.AngularDamping != Default.AngularDamping) PutCustom(prim, "angularDamping", "float", motion.AngularDamping);
        // Use parent space for velocities and degrees for angular speed.
        if (const auto *velocity = R.try_get<const PhysicsVelocity>(e); velocity && *velocity != PhysicsVelocity{}) {
            const auto rotation = RotationOf(*LocalAffine(R, e));
            const bool turned = rotation != quat{1, 0, 0, 0};
            const auto linear = turned ? Rotate(rotation, velocity->Linear) : velocity->Linear;
            const auto angular = turned ? Rotate(rotation, velocity->Angular) / Radians : vec3{Unscaled(velocity->Angular.x, Radians), Unscaled(velocity->Angular.y, Radians), Unscaled(velocity->Angular.z, Radians)};
            Put(prim, "physics:velocity", "vector3f", ToFloat3(linear));
            Put(prim, "physics:angularVelocity", "vector3f", ToFloat3(angular));
        }
    }

    struct JointSide {
        std::optional<std::string> Body;
        vec3 Position{0};
        quat Rotation{1, 0, 0, 0};
    };
    JointSide SideOf(state::Entity frame) const {
        if (!PhysicsFrames.contains(frame)) return {.Body = Paths.contains(frame) ? std::optional{Paths.at(frame)} : std::nullopt};
        const auto transform = ToTransform(*LocalAffine(R, frame));
        const auto parent = ParentOrNull(R, frame);
        return {.Body = parent != state::Null && Paths.contains(parent) ? std::optional{Paths.at(parent)} : std::nullopt, .Position = transform.P, .Rotation = transform.R};
    }

    std::map<state::Entity, uint32_t> DescriptionJoints{}, SharedDescriptions{}; // Map each description to its joint count and each shared one to its index.
    void WriteJoint(state::Entity owner, const PhysicsJoint &joint) {
        const auto &description = R.get<const JointDescription>(joint.JointDescriptionEntity);
        const auto *kept = R.try_get<const KeptPrims>(owner);
        std::string path, type = "PhysicsJoint";
        if (kept) {
            for (const auto &[kept_path, prim] : kept->Prims) {
                if (IsPhysicsJoint(prim.Type)) path = kept_path, type = prim.Type;
            }
        }
        const auto owner_side = SideOf(owner), connected_side = SideOf(joint.ConnectedNode);
        const auto name = GetName(R, owner);
        if (path.empty() || Used.contains(path)) {
            const auto parent = owner_side.Body ? std::string_view{*owner_side.Body}.substr(0, owner_side.Body->rfind('/')) : std::string_view{};
            path = UniquePath(parent, name);
        } else {
            Used.insert(path);
        }
        // Write limits in import order using type attributes first and API schemas for the remainder.
        std::span<const PhysicsJointLimit> limits{description.Limits};
        const auto locks = [](const PhysicsJointLimit &l, bool linear, std::span<const uint8_t> axes) {
            return (linear ? l.AngularAxes.empty() && std::ranges::equal(l.LinearAxes, axes) : l.LinearAxes.empty() && std::ranges::equal(l.AngularAxes, axes)) && l.Min == 0.f && l.Max == 0.f && !l.Stiffness && l.Damping == 0.f;
        };
        const auto plain = [](const PhysicsJointLimit &l) { return !l.Stiffness && l.Damping == 0.f; };
        const auto others = [](uint8_t axis) { return std::array{uint8_t((axis + 1u) % 3u), uint8_t((axis + 2u) % 3u)}; };
        constexpr std::array<uint8_t, 3> All{0, 1, 2};
        std::optional<uint8_t> axis;
        std::vector<std::pair<std::string_view, float>> attributes;
        const auto take = [&](size_t n) { limits = limits.subspan(n); };
        if (type == "PhysicsFixedJoint" && limits.size() >= 2u && locks(limits[0], true, All) && locks(limits[1], false, All)) {
            take(2);
        } else if ((type == "PhysicsRevoluteJoint" || type == "PhysicsPrismaticJoint") && limits.size() >= 2u) {
            const bool revolute = type == "PhysicsRevoluteJoint";
            for (uint8_t a = 0; a < 3 && !axis; ++a) {
                if (locks(limits[0], !revolute, others(a)) && locks(limits[1], revolute, All)) axis = a;
            }
            if (axis) {
                take(2);
                const auto &l = limits.empty() ? PhysicsJointLimit{} : limits[0];
                if (!limits.empty() && plain(l) && (revolute ? l.LinearAxes.empty() && l.AngularAxes == std::vector{*axis} : l.AngularAxes.empty() && l.LinearAxes == std::vector{*axis})) {
                    const float unit = revolute ? Radians : 1.f;
                    if (l.Min) attributes.emplace_back("physics:lowerLimit", Unscaled(*l.Min, unit));
                    if (l.Max) attributes.emplace_back("physics:upperLimit", Unscaled(*l.Max, unit));
                    take(1);
                }
            } else {
                // Use a generic joint for unsupported limits.
                type = "PhysicsJoint";
            }
        } else if (type == "PhysicsSphericalJoint" && !limits.empty() && locks(limits[0], true, All)) {
            take(1);
            axis = 0;
            if (!limits.empty() && plain(limits[0]) && limits[0].LinearAxes.empty() && !limits[0].Min && limits[0].Max) {
                for (uint8_t a = 0; a < 3; ++a) {
                    if (std::ranges::equal(limits[0].AngularAxes, others(a))) axis = a;
                }
                if (std::ranges::equal(limits[0].AngularAxes, others(*axis))) {
                    const auto cone = Unscaled(*limits[0].Max, Radians);
                    attributes.emplace_back("physics:coneAngle0Limit", cone);
                    attributes.emplace_back("physics:coneAngle1Limit", cone);
                    take(1);
                }
            }
        } else if (type == "PhysicsDistanceJoint") {
            if (!limits.empty() && plain(limits[0]) && limits[0].AngularAxes.empty() && std::ranges::equal(limits[0].LinearAxes, All) && limits[0].Min.value_or(0.f) >= 0.f && limits[0].Max.value_or(0.f) >= 0.f) {
                if (limits[0].Min) attributes.emplace_back("physics:minDistance", *limits[0].Min);
                if (limits[0].Max) attributes.emplace_back("physics:maxDistance", *limits[0].Max);
                take(1);
            }
        } else {
            type = "PhysicsJoint";
        }
        const auto prim = DefinePrim(S, path, type);
        if (axis && (type != "PhysicsSphericalJoint" || *axis != 0)) PutToken(prim, "physics:axis", std::array{"X", "Y", "Z"}[*axis]);
        for (const auto &[attribute, value] : attributes) Put(prim, attribute, "float", value);
        PutDisplayName(prim, path, name);
        // Preserve shared description indices and distinct names.
        if (description.Name != name) PutCustom(prim, "descriptionName", "string", description.Name);
        if (DescriptionJoints.empty()) {
            for (const auto [_, j] : R.view<const PhysicsJoint>().each()) ++DescriptionJoints[j.JointDescriptionEntity];
        }
        if (DescriptionJoints.at(joint.JointDescriptionEntity) > 1u) PutCustom(prim, "description", "int", int32_t(SharedDescriptions.try_emplace(joint.JointDescriptionEntity, uint32_t(SharedDescriptions.size())).first->second));
        // Preserve the connected frame name separately.
        if (PhysicsFrames.contains(joint.ConnectedNode)) {
            if (const auto connected_name = GetName(R, joint.ConnectedNode); connected_name != std::format("{} connected", name)) PutCustom(prim, "connectedName", "string", connected_name);
        }
        // Store frame sibling indices for insertion on import.
        const auto place = [&](state::Entity frame) {
            const auto found = FramePlaces.find(frame);
            return found != FramePlaces.end() ? found->second : -1;
        };
        if (const std::array places{place(owner), place(joint.ConnectedNode)}; places != std::array{-1, -1}) SetArray(Custom(prim, "framePlaces", "int[]"), std::span<const int32_t>{places});
        if (owner_side.Body) Bind(prim, "physics:body0", std::array{*owner_side.Body});
        if (connected_side.Body) Bind(prim, "physics:body1", std::array{*connected_side.Body});
        Put(prim, "physics:localPos0", "point3f", ToFloat3(owner_side.Position));
        Put(prim, "physics:localRot0", "quatf", ToQuatf(owner_side.Rotation));
        Put(prim, "physics:localPos1", "point3f", ToFloat3(connected_side.Position));
        Put(prim, "physics:localRot1", "quatf", ToQuatf(connected_side.Rotation));
        if (joint.EnableCollision) Put(prim, "physics:collisionEnabled", "bool", true);
        if (joint.BreakForce) Put(prim, "physics:breakForce", "float", *joint.BreakForce);
        if (joint.BreakTorque) Put(prim, "physics:breakTorque", "float", *joint.BreakTorque);
        std::vector<std::string> apis;
        for (const auto &l : limits) {
            // Store soft springs per degree of freedom with angular gains per degree.
            const auto write = [&](std::string_view dof, float unit) {
                apis.push_back(std::format("PhysicsLimitAPI:{}", dof));
                if (l.Min) Put(prim, std::format("limit:{}:physics:low", dof), "float", Unscaled(*l.Min, unit));
                if (l.Max) Put(prim, std::format("limit:{}:physics:high", dof), "float", Unscaled(*l.Max, unit));
                const float gain_unit = unit == 1.f ? 1.f : 1.f / Radians;
                if (l.Stiffness) PutCustom(prim, std::format("limit:{}:stiffness", dof), "float", Unscaled(*l.Stiffness, gain_unit));
                if (l.Damping != 0.f) PutCustom(prim, std::format("limit:{}:damping", dof), "float", Unscaled(l.Damping, gain_unit));
            };
            if (l.AngularAxes.empty() && std::ranges::equal(l.LinearAxes, All) && l.Min.value_or(0.f) >= 0.f && l.Min != 0.f) {
                write("distance", 1.f);
                continue;
            }
            for (const auto a : l.LinearAxes) write(DofTokens[a], 1.f);
            for (const auto a : l.AngularAxes) write(DofTokens[3u + a], Radians);
            // Repeat shared ranges per axis and record axis order on the first.
            std::vector<Token> dofs;
            for (const auto a : l.LinearAxes) dofs.push_back({std::string{DofTokens[a]}});
            for (const auto a : l.AngularAxes) dofs.push_back({std::string{DofTokens[3u + a]}});
            if (dofs.size() > 1u) SetArray(Custom(prim, std::format("limit:{}:axes", dofs.front().Text), "token[]"), std::span<const Token>{dofs});
        }
        for (const auto &drive : description.Drives) {
            const bool linear = drive.Type == PhysicsDriveType::Linear;
            const bool own_axis = axis && drive.Axis == *axis && ((type == "PhysicsRevoluteJoint" && !linear) || (type == "PhysicsPrismaticJoint" && linear));
            const auto dof = own_axis ? std::string{linear ? "linear" : "angular"} : std::string{DofTokens[(linear ? 0u : 3u) + drive.Axis]};
            apis.push_back(std::format("PhysicsDriveAPI:{}", dof));
            const auto prefix = std::format("drive:{}:physics:", dof);
            const bool acceleration = drive.Mode == PhysicsDriveMode::Acceleration;
            if (acceleration) PutToken(prim, prefix + "type", "acceleration");
            if (drive.MaxForce != std::numeric_limits<float>::max()) Put(prim, prefix + "maxForce", "float", drive.MaxForce);
            const float target_unit = linear ? 1.f : Radians, gain_unit = linear || acceleration ? 1.f : 1.f / Radians;
            if (Authored(drive.PositionTarget)) Put(prim, prefix + "targetPosition", "float", Unscaled(drive.PositionTarget, target_unit));
            if (Authored(drive.VelocityTarget)) Put(prim, prefix + "targetVelocity", "float", Unscaled(drive.VelocityTarget, target_unit));
            if (Authored(drive.Stiffness)) Put(prim, prefix + "stiffness", "float", Unscaled(drive.Stiffness, gain_unit));
            if (Authored(drive.Damping)) Put(prim, prefix + "damping", "float", Unscaled(drive.Damping, gain_unit));
        }
        if (!apis.empty()) Apply(prim, apis);
    }

    void WritePhysics(state::Entity scene) {
        const auto colliders = R.view<const ColliderShape>();
        const auto bodies = R.view<const PhysicsMotion>();
        const auto joints = R.view<const PhysicsJoint>();
        const auto *kept = R.try_get<const KeptPrims>(scene);
        std::string scene_path;
        if (kept) {
            for (const auto &[path, prim] : kept->Prims) {
                if (prim.Type == "PhysicsScene" && scene_path.empty()) scene_path = path;
            }
        }
        const auto gravity = R.get<const PhysicsSimulationSettings>(state::Document).Gravity;
        if (scene_path.empty() && (!colliders.empty() || !bodies.empty() || !joints.empty() || !R.view<const CollisionSystem>().empty() || !R.view<const CollisionFilter>().empty() || gravity != PhysicsSimulationSettings{}.Gravity)) scene_path = PhysicsPath("PhysicsScene");
        if (!scene_path.empty()) {
            Used.insert(scene_path);
            const auto prim = DefinePrim(S, scene_path, "PhysicsScene");
            const float magnitude = Length(gravity);
            Put(prim, "physics:gravityDirection", "vector3f", ToFloat3(magnitude > 0.f ? gravity / magnitude : vec3{0, -1, 0}));
            Put(prim, "physics:gravityMagnitude", "float", magnitude);
        }
        for (const auto [e, motion] : bodies.each()) WriteBody(e, motion);
        for (const auto [e, collider] : colliders.each()) WriteCollider(e, collider);
        for (const auto [e, joint] : joints.each()) WriteJoint(e, joint);
        WriteCollisionGroups(kept, scene_path);
        for (const auto [e, trigger] : R.view<const TriggerNodes>().each()) WriteTriggerNodes(e, trigger);
        for (const auto [e, exclusions] : R.view<const CollisionExclusions>().each()) WriteExclusions(e, exclusions);
    }

    void WriteExclusions(state::Entity e, const CollisionExclusions &exclusions) {
        const auto found = PhysicsPrimPaths.find(e);
        if (found == PhysicsPrimPaths.end()) return Problem("Collision exclusions of nodes without body or collider prims are left out");
        std::vector<std::string> targets;
        for (const auto node : exclusions.Nodes) {
            if (const auto path = PhysicsPrimPaths.find(node); path != PhysicsPrimPaths.end()) targets.push_back(path->second);
            else Problem("Collision exclusions of nodes without body or collider prims are left out");
        }
        if (targets.empty()) return;
        const auto prim = *PrimAt(S, found->second);
        Apply(prim, "PhysicsFilteredPairsAPI");
        Bind(prim, "physics:filteredPairs", targets);
    }

    // Use custom relationships for compound trigger nodes and filters.
    void WriteTriggerNodes(state::Entity e, const TriggerNodes &trigger) {
        const auto found = Paths.find(e);
        if (found == Paths.end()) return Problem("Compound triggers of objects without prims are left out");
        std::vector<std::string> nodes;
        for (const auto node : trigger.Nodes) {
            if (const auto path = Paths.find(node); path != Paths.end()) nodes.push_back(path->second);
            else Problem("Compound trigger nodes without prims are left out");
        }
        const auto prim = *PrimAt(S, found->second);
        Bind(prim, "mesheditor:triggerNodes", nodes);
        if (const auto group = GroupPaths.find(trigger.CollisionFilterEntity); group != GroupPaths.end()) Bind(prim, "mesheditor:triggerFilter", std::array{group->second});
    }

    // Vertex assignments and non-looping trims reference the whole recording.
    std::string SoundAssetOf(const SampleClip &source) {
        const auto &audio = R.Resources.get<const AudioSamples>();
        if (source.Stem || RealImpact::SampleGroupFromKey(source.File)) return RenderedAudio(source, audio.Source(source));
        const auto file = project::ResolveAsset(R, source.File);
        if (!Package || file.string().contains('[') || graph::ImageExport::PackageExtension(file)) return AssetOf(file.string());
        if (const auto whole = audio.Source(source)) return RenderedAudio(source, whole);
        // An export can start before device playback has finished decoding.
        const auto media = std::make_shared<ClipMedia>(LoadClipMedia(file));
        if (media->Frames()) return RenderedAudio(source, {media, {0, media->Frames()}});
        Problem(std::format("The sound file {} is not written", file.string()));
        return {};
    }

    std::string RenderedAudio(const SampleClip &source, const ClipView &view) {
        if (!view) {
            Error = "Audio export requires the selected recording to be ready";
            return {};
        }
        const auto key = std::format("{}:{}:{}:{}", source.File.string(), source.Stem.value_or(UINT32_MAX), view.Range.First, *view.Range.End);
        auto [held, inserted] = ConvertedSounds.try_emplace(key);
        if (!inserted) return held->second;
        File::TemporaryDirectory tmp{std::filesystem::temp_directory_path()};
        const auto name = std::format("sound-{}.wav", ConvertedSounds.size());
        const auto path = tmp.Path / name;
        if (!WriteClipFrames(path, view)) {
            Error = "Failed to write " + name;
            return {};
        }
        const auto data = MapAsset(path.string());
        if (data) held->second = WriteAsset(name, data->Bytes);
        else Error = data.error();
        return held->second;
    }

    void WriteSound(PrimSpec prim, state::Entity e, AudioEmitter sound, std::string rendered = {}) {
        const auto &audio = R.Resources.get<const AudioSamples>();
        const auto source = audio.Flatten(sound.Clip);
        const auto clip = audio.Resolve(source);
        if (source.File.empty() && rendered.empty()) {
            Error = "A scene sound has no resolved file or Clip output";
            return;
        }
        const bool trimmed = source.Range.First || source.Range.End;
        if (trimmed && !clip) {
            Error = "Empty or unavailable selection in " + source.File.string();
            return;
        }
        const bool render = trimmed && (sound.Loops() || source.Stem || RealImpact::SampleGroupFromKey(source.File));
        const auto asset = !rendered.empty() ? std::move(rendered) : render ? RenderedAudio(source, clip) :
                                                                              SoundAssetOf(source);
        if (trimmed && !render) {
            const auto interval = ScheduleSound(sound, clip.Duration(), 0., INFINITY);
            sound.Mode = SoundMode::OnceToEnd;
            sound.Start = interval.Start;
            sound.End = interval.Stop;
            sound.Offset = double(clip.Range.First) / clip.Media->Rate + interval.Offset;
        }
        Put(prim, "filePath", "asset", AssetPath{asset, ""}, true);
        PutToken(prim, "playbackMode", PlaybackModes[size_t(sound.Mode)]);
        PutToken(prim, "auralMode", sound.Spatial ? "spatial" : "nonSpatial");
        const auto time = [&](std::string_view name, double seconds) {
            auto value = ScalarValue(CodeOf(seconds));
            value.Type = UsdStorageTimeCode;
            SetValue(Attr(prim, name, "timecode", true), value);
        };
        time("startTime", sound.Start);
        time("endTime", sound.End);
        Put(prim, "mediaOffset", "double", sound.Offset, true);
        const auto *gain = e == state::Null ? nullptr : ChannelOf(e, animation::Target<&AudioEmitter::Gain>());
        WriteField(prim, "gain", "double", sound, gain, nullptr, [&](const AudioEmitter &s) { return s.Gain * source.Level; }, false, source.Level);
    }

    void WriteStrikes() {
        const auto *controls = R.try_get<const ModalSoundControls>(state::Document);
        for (const auto &track : Performance) {
            const auto &[id, target, until] = track.Strike;
            const auto &hit = R.get<const AudioStrike>(id);
            if (!Paths.contains(hit.Owner)) continue;
            if (track.Points.empty()) {
                Problem("A recorded strike has no vertex at its playback time");
                continue;
            }
            const auto parent = hit.Node == InvalidOffset ? Paths.at(hit.Owner) : std::string{};
            const auto path = UniquePath(parent, std::format("{}_{}", hit.Modal ? "Performance" : "Strike", state::Integral(id)));
            const auto prim = DefinePrim(S, path, "SpatialAudio");
            const auto first = track.Points.front().second;
            if (std::ranges::all_of(track.Points, [&](const auto &p) { return p.second == first; }))
                WriteTransform(prim, state::Null, Transform{.P = first});
            else {
                PutArray(prim, "xformOpOrder", "token[]", std::span<const Token>{std::array{Token{"xformOp:translate"}}}, true);
                const auto translation = Attr(prim, "xformOp:translate", "float3");
                Set(translation, ToFloat3(first));
                for (const auto &[frame, point] : track.Points) Set(translation, ToFloat3(point), frame);
            }
            if (!hit.Modal) {
                WriteSound(prim, state::Null, hit.Sound(until, controls ? controls->SampleGain : 1.));
                continue;
            }
            constexpr uint32_t rate = 48000;
            const auto count = uint64_t(std::ceil((until - hit.Seconds) * rate));
            const auto performance = RenderModalPerformance(Mutable, target, track.Impacts, hit.Seconds, count, rate);
            if (!performance) {
                Error = performance.error();
                continue;
            }
            const auto name = std::format("body-{}-{}-{}", state::Integral(hit.Owner), hit.Node, hit.Placement);
            const auto asset = RenderedAudio({name}, *performance);
            WriteSound(prim, state::Null, {.Start = hit.Seconds, .Gain = 1. / FullScalePressure}, asset);
        }
    }

    // Write custom audio attributes with mesh-local vertex ordinals.
    void WriteAudio() {
        WriteStrikes();
        for (const auto &[e, path] : Paths) {
            if (const auto *sound = R.try_get<const AudioEmitter>(e)) {
                const auto own = R.get<const ObjectKind>(e).Value == ObjectType::Empty && !R.all_of<::Instance>(e);
                const auto prim = own ? *PrimAt(S, path) : DefinePrim(S, UniquePath(path, "Sound"), "SpatialAudio");
                WriteSound(prim, e, At(e, *sound));
            }
            const auto *material = R.try_get<const AcousticMaterial>(e);
            const auto *surface = R.try_get<const ContactSurface>(e);
            const auto *modes = R.try_get<const ModalModes>(e);
            const auto *mass = R.try_get<const fastfem::MassProperties>(e);
            const auto *gain = R.try_get<const ModalGain>(e);
            const auto *tuning = R.try_get<const ModalTuning>(e);
            const auto *samples = R.try_get<const VertexSamples>(e);
            if (!material && !surface && !modes && !mass && !gain && !tuning && !samples) continue;
            const auto prim = *PrimAt(S, path);
            const auto put = [&]<typename T>(std::string_view name, std::string_view type, const T &value) { PutCustom(prim, name, type, value); };
            const auto put_array = [&]<typename T>(std::string_view name, std::string_view type, std::span<const T> values) { SetArray(Custom(prim, name, type), values); };
            const auto *geometry = R.try_get<const ObjectGeometry>(e);
            const auto mesh = geometry ? TryGetMesh(R, geometry->Entity) : std::nullopt;
            const auto ordinal = [&](uint32_t vertex) { return mesh ? mesh->VertexOrdinal(Mesh::VH{vertex}) : vertex; };
            if (material) {
                put("acousticMaterial:name", "string", material->Name);
                using P = AcousticMaterialProperties;
                for (const auto &[name, field] : std::initializer_list<std::pair<std::string_view, double P::*>>{{"density", &P::Density}, {"youngModulus", &P::YoungModulus}, {"poissonRatio", &P::PoissonRatio}, {"alpha", &P::Alpha}, {"beta", &P::Beta}}) {
                    put(std::format("acousticMaterial:{}", name), "double", material->Properties.*field);
                }
            }
            if (surface) {
                put("contactSurface:name", "string", surface->Name);
                using C = ContactSurface;
                for (const auto &[name, field] : std::initializer_list<std::pair<std::string_view, float C::*>>{{"roughness", &C::Roughness}, {"correlationLength", &C::CorrelationLength}, {"spectralSlope", &C::SpectralSlope}, {"shortWavelength", &C::ShortWavelength}, {"waviness", &C::Waviness}, {"wavinessLength", &C::WavinessLength}, {"sampleSpacing", &C::SampleSpacing}}) {
                    put(std::format("contactSurface:{}", name), "float", surface->*field);
                }
                if (!surface->Profile.empty()) put_array("contactSurface:profile", "float[]", std::span<const float>{surface->Profile});
                if (const auto &texture = surface->NormalTexture; texture && R.valid(texture->ImageEntity)) {
                    put("contactSurface:normalTexture", "asset", AssetPath{AssetOf(ImageFile(R, texture->ImageEntity)), ""});
                    PutHeldImage(prim, ImageFile(R, texture->ImageEntity), "contactSurface:normalTexture:");
                    put("contactSurface:normalTexture:varname", "string", texture->Uv);
                    put("contactSurface:normalTexture:scale", "float", texture->Scale);
                }
            }
            if (modes) {
                put_array("modalModes:frequencies", "float[]", std::span<const float>{modes->Freqs});
                put_array("modalModes:t60s", "float[]", std::span<const float>{modes->T60s});
                const auto positions = modes->Positions | std::views::transform(ToFloat3) | std::ranges::to<std::vector>();
                put_array("modalModes:positions", "point3f[]", std::span<const Float3>{positions});
                const auto shapes = modes->Shapes | std::views::join | std::views::transform(ToFloat3) | std::ranges::to<std::vector>();
                put_array("modalModes:shapes", "vector3f[]", std::span<const Float3>{shapes});
                const auto vertices = modes->Vertices | std::views::transform(ordinal) | std::ranges::to<std::vector>();
                put_array("modalModes:vertices", "uint[]", std::span<const uint32_t>{vertices});
                if (!modes->Indices.empty()) put_array("modalModes:indices", "uint[]", std::span<const uint32_t>{modes->Indices});
                put("modalModes:originalFundamentalFrequency", "float", modes->OriginalFundamentalFreq);
                put("modalModes:bakedScale", "float3", ToFloat3(modes->BakedScale));
            }
            // Match contact mass by scaling solved mass to material density.
            if (mass) {
                const double ratio = ModalDensityRatio(R, e);
                put("massProperties:mass", "double", mass->Mass * ratio);
                put("massProperties:centerOfMass", "point3f", ToFloat3(mass->CenterOfMass));
                put("massProperties:inertiaDiagonal", "float3", ToFloat3(mass->InertiaDiagonal * float(ratio)));
                put("massProperties:inertiaOrientation", "quatf", ToQuatf(mass->InertiaOrientation));
            }
            if (gain) put("modalGain", "float", gain->Value);
            if (tuning) {
                if (tuning->FundamentalFreq) put("modalTuning:fundamentalFrequency", "float", *tuning->FundamentalFreq);
                put("modalTuning:t60Scale", "float", tuning->T60Scale);
            }
            if (samples) {
                std::vector<uint32_t> vertices;
                std::vector<AssetPath> files;
                std::vector<uint64_t> first, end;
                std::vector<float> levels;
                for (const auto &[vertex, local] : samples->Clips) {
                    if (!mesh || !mesh->vertices().contains({vertex})) continue;
                    const auto &audio = R.Resources.get<const AudioSamples>();
                    const auto sample = audio.Flatten(local);
                    if (sample.File.empty()) {
                        Error = "An assigned vertex recording has no resolved file or Clip output";
                        return;
                    }
                    auto file = SoundAssetOf(sample);
                    if (file.empty()) continue;
                    first.push_back(sample.Range.First);
                    end.push_back(sample.Range.End.value_or(UINT64_MAX));
                    levels.push_back(sample.Level);
                    vertices.push_back(ordinal(vertex));
                    files.push_back({std::move(file), ""});
                }
                if (samples->PreferModal) put("vertexSamples:preferModal", "bool", true);
                put_array("vertexSamples:first", "uint64[]", std::span<const uint64_t>{first});
                put_array("vertexSamples:end", "uint64[]", std::span<const uint64_t>{end});
                put_array("vertexSamples:level", "float[]", std::span<const float>{levels});
                put_array("vertexSamples:vertices", "uint[]", std::span<const uint32_t>{vertices});
                put_array("vertexSamples:files", "asset[]", std::span<const AssetPath>{files});
            }
        }
    }

    // Each filter owns one group. Keep direct assignments separate from authored membership rules.
    void WriteCollisionGroups(const KeptPrims *kept, const std::string &scene_path) {
        const auto filters = R.view<const CollisionFilter>();
        if (filters.empty() && R.view<const CollisionSystem>().empty()) return;
        std::map<state::Entity, std::vector<std::string>> direct;
        for (const auto &[filter, path] : FilteredColliders) direct[filter].push_back(path);
        std::map<state::Entity, size_t> uses;
        bool native = direct.empty();
        for (const auto [e, filter] : filters.each()) {
            std::string path = filter.GroupPath;
            if (path.empty() && kept)
                for (const auto &[candidate, prim] : kept->Prims)
                    if (prim.Type == "PhysicsCollisionGroup" && candidate.substr(candidate.rfind('/') + 1u) == PrimName(filter.Name) && !Used.contains(candidate)) path = candidate;
            if (path.empty() || Used.contains(path)) path = PhysicsPath(filter.Name.empty() ? "CollisionFilter" : filter.Name);
            Used.insert(path);
            GroupPaths.emplace(e, path);
            const auto prim = DefinePrim(S, path, "PhysicsCollisionGroup");
            PutDisplayName(prim, path, filter.Name);
            if (const auto found = direct.find(e); found != direct.end()) {
                // A USD list cannot include an expression. Merge a second group so both definitions remain independent.
                auto assignments = prim;
                if (filter.Members) {
                    assignments = DefinePrim(S, UniquePath(path, "Direct"), "PhysicsCollisionGroup");
                    Put(prim, "physics:mergeGroup", "string", path);
                    Put(assignments, "physics:mergeGroup", "string", path);
                    Bind(assignments, "mesheditor:directFilter", std::array{path});
                }
                Bind(assignments, "collection:colliders:includes", found->second);
            }
            if (filter.Members && filter.Systems.size() == 1) ++uses[filter.Systems.front()];
            else native = false;
        }
        // Preserve independent system names, unused systems and multi-system assignments where USD has no equivalent.
        std::vector<state::Entity> systems;
        std::vector<std::string> names;
        for (const auto [system, collision] : R.view<const CollisionSystem>().each()) systems.push_back(system), names.push_back(collision.Name);
        native &= uses.size() == systems.size();
        if (!native)
            if (const auto scene = PrimAt(S, scene_path)) SetArray(Custom(*scene, "collisionSystems", "string[]"), std::span<const std::string>{names});
        const auto indices = [&](std::span<const state::Entity> of) {
            std::vector<int32_t> out;
            for (const auto system : of) {
                if (const auto found = std::ranges::find(systems, system); found != systems.end()) out.push_back(int32_t(found - systems.begin()));
            }
            return out;
        };
        for (const auto [e, filter] : filters.each()) {
            const auto prim = *PrimAt(S, GroupPaths.at(e));
            if (!native) {
                SetArray(Custom(prim, "systems", "int[]"), std::span<const int32_t>{indices(filter.Systems)});
                SetArray(Custom(prim, "collideSystems", "int[]"), std::span<const int32_t>{indices(filter.CollideSystems)});
                PutCustom(prim, "collideMode", "token", Token{std::string{CollideModeTokens[uint8_t(filter.Mode)]}});
            } else {
                const auto system = filter.Systems.front();
                const auto &name = R.get<const CollisionSystem>(system).Name;
                if (uses.at(system) > 1 || filter.Name != name) Put(prim, "physics:mergeGroup", "string", name);
            }
            if (filter.Mode == CollideMode::All) continue;
            if (filter.Mode == CollideMode::Allowlist) Put(prim, "physics:invertFilteredGroups", "bool", true);
            std::vector<std::string> paths;
            for (const auto [other, other_filter] : filters.each())
                if (std::ranges::any_of(other_filter.Systems, [&](state::Entity system) { return std::ranges::contains(filter.CollideSystems, system); }))
                    paths.push_back(GroupPaths.at(other));
            std::ranges::sort(paths);
            Bind(prim, "physics:filteredGroups", paths);
        }
    }

    // Restore retained properties on the exported prim or create a prim of the preserved type.
    // Use stage-relative asset paths and clear unresolved package references.
    // Include nested dictionary paths in metadata keys.
    Value WrittenValue(Value value, std::string_view key = {}) {
        if (value.Type == UsdStorageAsset) {
            for (auto &text : value.Texts) {
                if (text.empty()) continue;
                auto asset = AssetOf(text, key == "assetInfo:identifier");
                if (Package && !asset.starts_with("./")) {
                    Problem(std::format("The kept asset path {} has no file to package and exports empty", text));
                    asset.clear();
                }
                text = std::move(asset);
            }
        }
        for (auto &[entry_key, entry] : value.Entries) entry = WrittenValue(std::move(entry), std::format("{}:{}", key, entry_key));
        return value;
    }

    // Declarations stay on the consuming prim. Local values would be stronger than the clips.
    void WriteClips(PrimSpec prim, const ValueClips &binding, const std::string &path, bool live) {
        auto sets = ResolveClips(R, binding.Sets);
        auto &spec = S.Specs[prim.Index];
        const auto &range = R.get<const TimelineRange>(state::Document);
        std::error_code ec;
        const bool replacing = std::filesystem::exists(Destination, ec);
        const auto source = [&](const std::string &file) {
            if (!replacing || file.empty()) return false;
            return std::filesystem::equivalent(Destination, PackageOf(file), ec);
        };
        for (auto &set : sets) {
            if (source(set.Manifest) || std::ranges::any_of(set.Files, source)) {
                Error = "This file supplies a value clip. Save to another file or detach the clip set.";
                return;
            }
            spec.ClipSets.push_back(set.Name);
            if (set.Times.empty() && (binding.Origin != 1 || binding.Rate != CodesPerSecond)) {
                for (double f : {double(range.StartFrame), double(std::max(range.EndFrame, range.StartFrame + 1))}) {
                    const auto t = binding.Time(f, CodesPerSecond);
                    set.Times.push_back({t, t});
                }
            }
            for (auto *points : {&set.Active, &set.Times})
                for (auto &v : *points) v[0] = binding.Frame(v[0], CodesPerSecond);
        }
        SetMetadata(prim, "clips", WrittenValue(ClipMetadata(sets)));
        for (const auto &[property, field] : binding.Fields) {
            const auto &[type, tracks] = field;
            const auto split = property.find('.');
            const auto suffix = property.substr(0, split);
            const auto name = property.substr(split + 1);
            // A renamed or moved descendant no longer maps to this path in the source.
            const auto target = path + suffix;
            if (live && !suffix.empty() && !PrimAt(S, target)) continue;
            const auto cache = ClipGeometry.find(target);
            if (live && tracks.empty() && cache != ClipGeometry.end() && !cache->second && GeometryProperty(name)) continue;
            const auto dest = Below(prim, suffix);
            auto attr = AttributeOf(dest, name);
            const bool converted = binding.Converted && name != "visibility" && attr && (!tracks.empty() || cache != ClipGeometry.end() || name.starts_with("xformOp:"));
            if (!attr) attr = MakeAttribute(dest, name, type, false, false);
            auto &a = S.Specs[attr->Index];
            if (live && !tracks.empty() && (binding.Animation != ActiveAnimation || !std::ranges::all_of(tracks, [&](const auto &t) { return UnchangedTrackOwner(R, binding.Animation, t) != state::Null; }))) {
                // A bare declaration would resurrect a deleted channel from the clip.
                if (!a.Default && a.Samples.empty() && !a.Spline) Block(*attr);
                continue;
            }
            if (converted) {
                Problem(std::format("Kept converted values local on {}.{}", target, name));
                continue;
            }
            a.TypeName = type;
            a.Default.reset();
            a.Samples.clear();
            a.Spline = {};
        }
    }

    bool DirectTiming(state::Entity node, const std::string &path) const {
        const auto &link = R.get<const graph::CacheLink>(node);
        if (link.ClipOwners.empty()) return false;
        const auto &p = R.get<const graph::GeometryCache>(node);
        if (p.UseSourceTime || p.StartFrame != 1 || p.SourceOffset != 0 || p.Speed != 1 || p.Interpolation != graph::CacheInterpolation::Source) return false;
        for (auto owner : link.ClipOwners) {
            const auto *b = R.try_get<const ValueClips>(owner);
            if (!b || b->Converted || !Paths.contains(owner) || !link.Prim.starts_with(b->Prim) || Paths.at(owner) + link.Prim.substr(b->Prim.size()) != path) return false;
        }
        return true;
    }
    const graph::CacheLink *DirectClipSource(state::Entity mesh, const std::string &path) const {
        const auto node = CacheOf(mesh).Node;
        // A cloud's splats are in another order than its clips.
        if (R.Resources.get<const MeshStore>().HasSplats(MeshRecordOf(mesh))) return nullptr;
        if (node == state::Null || !DirectTiming(node, path)) return nullptr;
        const auto &plan = R.get<const graph::CookPlan>(mesh);
        const auto output = Cages.contains(mesh) ? graph::SurfaceInput(plan) : plan.ResultNode;
        if (output == graph::NoNode || plan.Nodes[output].Entity != node) return nullptr;
        return &R.get<const graph::CacheLink>(node);
    }
    std::map<std::string, bool> ClipGeometry;
    void WritePrimMetadata(PrimSpec prim, const KeptPrim *kept) {
        if (!kept) return;
        if (!kept->ApiSchemas.empty()) Apply(prim, kept->ApiSchemas);
        for (const auto &[key, value] : kept->Metadata) SetMetadata(prim, key, WrittenValue(value, key));
    }

    void WriteProperty(PrimSpec prim, const std::string &name, const KeptProperty &property, auto rebased) {
        if (property.TypeName.empty()) {
            const auto relationship = MakeRelationship(prim, name, property.Custom);
            if (!S.Specs[relationship.Index].Paths) SetTargets(relationship, property.Targets | std::views::transform(rebased) | std::ranges::to<std::vector>());
            for (const auto &[key, value] : property.Metadata) SetMetadata(relationship, key, WrittenValue(value, key));
            return;
        }
        const auto attribute = MakeAttribute(prim, name, property.TypeName, property.Custom, property.Uniform);
        // An unconnected, valueless retained attribute represents a block.
        if (property.Default) SetValue(attribute, WrittenValue(*property.Default));
        else if (property.Samples.empty() && property.Targets.empty() && !S.Specs[attribute.Index].Default && S.Specs[attribute.Index].Samples.empty()) Block(attribute);
        for (const auto &[time, value] : property.Samples) SetValue(attribute, WrittenValue(value), time);
        if (!property.Targets.empty()) SetConnections(attribute, property.Targets | std::views::transform(rebased) | std::ranges::to<std::vector>());
        for (const auto &[key, value] : property.Metadata) SetMetadata(attribute, key, WrittenValue(value, key));
    }

    // Variant opinions are weaker than properties authored directly on a prim.
    // Move edited values into the selected choice and author only differences from
    // the unselected composition for the other choices.
    static PrimSpec Below(PrimSpec root, std::string_view suffix) {
        for (const auto part : suffix | std::views::split('/'))
            if (!part.empty()) root = OverChild(root, std::string_view{part});
        return root;
    }

    static void ConvertSplats(Prim prim, KeptPrim &data, const Conversion &conversion) {
        // Values that hold for all time convert with the first positions, which give their count.
        const Time rest = [&]() -> Time {
            for (const auto name : {"positions", "positionsh"})
                if (const auto held = data.Properties.find(name); held != data.Properties.end() && !held->second.Samples.empty()) return held->second.Samples.begin()->first;
            return {};
        }();
        const auto convert = [&](const std::string &name, std::string_view type, auto read) {
            auto half = data.Properties.extract(name + "h");
            auto &held = half && !data.Properties.contains(name) ? data.Properties.emplace(name, std::move(half.mapped())).first->second : data.Properties[name];
            const auto value = [&](Time time) -> std::optional<Value> {
                const auto splats = ReadSplats(prim, conversion, time, [](std::string) {});
                if (!splats) return {};
                const auto values = read(*splats);
                if (values.empty()) return {};
                return detail::ValueOf(std::span{values}, true);
            };
            held.TypeName = type;
            // The conversion adds a rotation or scale to splats without one.
            if (held.Default || held.Samples.empty()) held.Default = value(held.Samples.empty() ? rest : Time{});
            for (auto &[time, sample] : held.Samples) sample = value(time).value_or(Value{});
            if (!held.Default && held.Samples.empty()) data.Properties.erase(name);
        };
        const auto each = [](const auto &read, uint32_t count, auto project) {
            return std::views::iota(0u, read ? count : 0u) | std::views::transform([&](uint32_t i) { return project(read(i)); }) | std::ranges::to<std::vector>();
        };
        convert("positions", "point3f[]", [&](const SplatSource &s) { return each(s.Position, s.Count, ToFloat3); });
        convert("orientations", "quatf[]", [&](const SplatSource &s) { return each(s.Rotation, s.Count, ToQuatf); });
        convert("scales", "float3[]", [&](const SplatSource &s) { return each(s.Scale, s.Count, ToFloat3); });
        convert("radiance:sphericalHarmonicsCoefficients", "float3[]", [](const SplatSource &s) {
            std::vector<vec3> values(size_t(s.Count) * s.HarmonicCount);
            for (uint32_t i = 0; i < s.Count && s.HarmonicCount; ++i) s.Harmonics(i, std::span{values}.subspan(size_t(i) * s.HarmonicCount, s.HarmonicCount));
            return values | std::views::transform(ToFloat3) | std::ranges::to<std::vector>();
        });
        if (const auto degree = data.Properties.find("radiance:sphericalHarmonicsDegree"); degree != data.Properties.end()) degree->second.Default = ScalarValue(std::min(Get<int32_t>(prim, degree->first).value_or(3), 3));
    }

    static void ConvertBranchPrim(Prim prim, KeptPrim &data, const Conversion &conversion) {
        if (auto order = data.Properties.find("xformOpOrder"); order != data.Properties.end() && order->second.Default) {
            auto &names = order->second.Default->Texts;
            decltype(data.Properties) converted;
            std::map<std::string, std::string> mapped;
            for (auto &token : names) {
                const std::string prefix = token.starts_with("!invert!") ? "!invert!" : "";
                const auto name = token.substr(prefix.size());
                if (auto i = mapped.find(name); i != mapped.end()) {
                    token = prefix + i->second;
                    continue;
                }
                const auto attr = AttributeOf(prim, name);
                if (!attr) continue;
                auto source = ConvertedOp::From(conversion, name, TypeName(*attr));
                if (!source) continue;
                auto property = data.Properties.extract(name);
                if (!property) continue;
                auto &held = property.mapped();
                std::vector<double> v;
                const auto update = [&](Value &dst, Time t) {
                    source->Read(conversion, *attr, t, v);
                    if (!v.empty()) EncodeOp(source->Op, v, [&](const auto &x) { dst = ScalarValue(x); });
                };
                if (held.Default) update(*held.Default, {});
                for (auto &[time, value] : held.Samples) update(value, time);
                property.key() = "xformOp:" + source->Op.Name();
                mapped.emplace(name, property.key());
                token = prefix + property.key();
                converted.insert(std::move(property));
            }
            data.Properties.merge(converted);
        }
        constexpr std::array<std::string_view, 9> Vectors{"points", "normals", "positions", "primvars:normals", "velocities", "accelerations", "angularVelocities", "scales", "extent"};
        const bool splats = IsSplatCloud(prim);
        if (splats) ConvertSplats(prim, data, conversion);
        for (auto &[name, property] : data.Properties) {
            if (splats ? name != "extent" : !std::ranges::contains(Vectors, name)) continue;
            const auto convert = [&](Value &v) {
                if (v.Type != StorageOf<Float3>) return;
                for (size_t i = 0; i + sizeof(Float3) <= v.Bytes.size(); i += sizeof(Float3)) {
                    Float3 p;
                    std::memcpy(&p, v.Bytes.data() + i, sizeof p);
                    p = ToFloat3(name == "scales" ? conversion.ScaleFactors(p) : name.ends_with("normals") || name == "angularVelocities" ? conversion.Direction(p) :
                                                                                                                                            conversion.Point(p));
                    std::memcpy(v.Bytes.data() + i, &p, sizeof p);
                }
                if (std::array<vec3, 2> ends; name == "extent" && v.Bytes.size() == sizeof ends) {
                    std::memcpy(&ends, v.Bytes.data(), sizeof ends);
                    ends = {Min(ends[0], ends[1]), Max(ends[0], ends[1])};
                    std::memcpy(v.Bytes.data(), &ends, sizeof ends);
                }
            };
            if (property.Default) convert(*property.Default);
            for (auto &[_, value] : property.Samples) convert(value);
        }
    }

    using Branch = std::map<std::string, KeptPrim>;
    // Unvisited choices still use source names. Remap references and field names before comparing branches.
    bool RenameCollection(std::string &path) const {
        if (!RenamedCollections) return false;
        const auto it = SourceCollections.find(path);
        if (it == SourceCollections.end() || CollectionName(path) == it->second->Name) return false;
        path.replace(path.find('.') + 1, std::string::npos, "collection:" + it->second->Name);
        return true;
    }

    Branch ReadBranch(Prim root, std::string_view exported_root = {}, const VariantBranch &edits = {}, std::span<const std::string> removed = {}) const {
        const auto time = TimeOf(*root.Owner);
        const auto rootPath = Path(root);
        Branch branch;
        const Conversion conversion{MetersPerUnit(*root.Owner), UpAxis(*root.Owner) == "Z"};
        const auto visit = [&](this auto &&self, Prim prim, const std::string &suffix, std::string prototype, std::string destination) -> void {
            auto &data = branch.emplace(suffix, ComposedPrim(prim)).first->second;
            if (!IsActive(prim)) data.Metadata["active"] = ScalarValue(false);
            if (conversion.Scale != 1 || conversion.ZUp) ConvertBranchPrim(prim, data, conversion);
            const auto owner = rootPath + suffix;
            std::vector<decltype(data.Properties)::node_type> renamed;
            for (auto it = data.Properties.begin(); it != data.Properties.end();) {
                auto current = it++;
                auto &[name, property] = *current;
                // Prototype identifiers are private to the source stage. Keep internal targets local to this branch.
                for (auto &target : property.Targets) {
                    RenameCollection(target);
                    if (!prototype.empty() && target.starts_with(prototype)) target.replace(0, prototype.size(), destination);
                }
                if (RenamedCollections && property.Default && property.Default->Type == UsdStoragePathExpression)
                    for (auto &text : property.Default->Texts) {
                        CollectionFields fields;
                        if (!ParsePattern(text, owner, fields).empty()) continue;
                        bool changed = false;
                        for (auto &ref : fields.References) changed |= RenameCollection(ref);
                        if (changed) text = PrintPattern(fields.Expression, fields.References, owner);
                    }
                if (!property.Samples.empty())
                    for (auto &[code, value] : std::exchange(property.Samples, {}))
                        property.Samples.emplace(StartCode + (code - time.Start) * CodesPerSecond / time.TimeCodesPerSecond, std::move(value));
                if (name.starts_with("collection:")) {
                    const auto group = PropertyGroup(name);
                    auto path = owner + "." + std::string(group);
                    if (edits.Collections.contains(path) || std::ranges::contains(removed, path)) {
                        data.Properties.erase(current);
                        continue;
                    }
                    if (RenameCollection(path)) {
                        auto &node = renamed.emplace_back(data.Properties.extract(current));
                        node.key().replace(0, group.size(), path.substr(owner.size() + 1));
                    }
                }
            }
            for (auto &node : renamed) data.Properties.insert(std::move(node));
            if (auto source = Prototype(prim)) {
                prim = *source;
                prototype = Path(prim) + "/";
                destination = suffix.empty() ? "" : suffix.substr(1) + "/";
            }
            // Material bindings in a composed variant target the same slot names as the exported mesh.
            uint32_t slot = 0;
            for (const auto child : Children(prim)) {
                auto name = PrimIdentifier(child);
                if (!exported_root.empty() && IsSchema(child, "GeomSubset") && IsActive(child) && TokenOf(child, "familyName") == "materialBind" &&
                    !Get<bool>(child, "mesheditor:inheritsMeshMaterial").value_or(false)) {
                    const auto subset = std::format("subset_{}", ++slot);
                    if (!PrimAt(S, exported_root + suffix + "/" + name) && PrimAt(S, exported_root + suffix + "/" + subset)) name = subset;
                }
                self(child, suffix + "/" + name, prototype, destination);
            }
        };
        visit(root, "", {}, {});
        return branch;
    }

    // A transform stack varies as a unit, including operations shared with the base.
    static std::string_view PropertyGroup(std::string_view name) {
        if (name.starts_with("xformOp")) return "xformOp";
        if (name.starts_with("collection:")) {
            const auto split = name.rfind(':');
            if (std::ranges::contains(CollectionProperties, name.substr(split + 1))) return name.substr(0, split);
        }
        return name;
    }
    // A cleared opinion must override a weaker value from the unselected stage.
    void ResetCollectionDefaults(PrimSpec site, const KeptPrim &base, const std::string &group, bool root) {
        for (const auto &[name, _] : base.Properties) {
            if (name.size() <= group.size() || PropertyGroup(name) != group || AttributeOf(site, name) || RelationshipOf(site, name)) continue;
            const auto field = std::string_view(name).substr(group.size() + 1);
            if (field == "includes" || field == "excludes") Bind(site, name, {});
            else if (field == "mode") PutToken(site, name, "automatic", true);
            else if (field == "expansionRule") PutToken(site, name, "expandPrims", true);
            else if (field == "includeRoot") Put(site, name, "bool", root, true);
            else if (field == "membershipExpression") Block(Attr(site, name, "pathExpression", true));
        }
    }
    using ChangedProperties = std::map<std::string, std::set<std::string, std::less<>>>;
    void WriteBranchEdits(PrimSpec variant, const std::string &path, const std::string &target_path, const VariantBranch &edits, const Branch &base, ChangedProperties &changed) {
        for (const auto &[property, rules] : edits.Collections) {
            const auto child = property.substr(0, property.find('.'));
            if (!HasPrefix(child, path)) continue;
            const auto suffix = child.substr(path.size());
            if (!base.contains(suffix) && edits.Subgraphs.contains(child)) continue;
            const auto it = SourceCollections.find(property);
            auto role = it != SourceCollections.end() ? CollectionRole::Named : LightLinkRole(CollectionName(property));
            if (it == SourceCollections.end() && role == CollectionRole::Named) role = PassRole(CollectionName(property));
            if (it == SourceCollections.end() && role == CollectionRole::Named) continue;
            const auto name = it != SourceCollections.end() ? it->second->Name : std::string{CollectionName(property)};
            changed[suffix].insert("collection:" + name);
            const auto site = Below(variant, suffix);
            WriteCollection(site, target_path + suffix, name, role, rules, it != SourceCollections.end() ? it->second : nullptr);
            if (const auto weak = base.find(suffix); weak != base.end())
                ResetCollectionDefaults(site, weak->second, "collection:" + name, CollectionDefaultsToAll(role));
        }
        for (const auto &[child, graph] : edits.Subgraphs) {
            if (!HasPrefix(child, path)) continue;
            const auto suffix = child.substr(path.size());
            const auto &graph_path = PrototypePaths.at(graph);
            if (!base.contains(suffix)) {
                AddReference(Below(variant, suffix.substr(0, suffix.rfind('/'))), "", graph_path);
                continue;
            }
            // A common prim can have a different cooked mesh for each selection.
            AddReference(Below(variant, suffix), "", graph_path + child.substr(child.rfind('/')));
            if (const auto current = PrimAt(S, target_path + suffix)) {
                const auto &live = S.Specs[current->Index];
                for (const auto index : live.Properties) {
                    const auto &name = S.Specs[index].Name;
                    if (GeometryProperty(name)) changed[suffix].insert(name);
                }
            }
        }
        for (const auto &[at, transform] : edits.Transforms) {
            if (!HasPrefix(at, path)) continue;
            const auto suffix = at.substr(path.size());
            changed[suffix].insert("xformOp");
            const auto site = Below(variant, suffix);
            WriteTransform(site, state::Null, transform.Base, transform.Stack ? &*transform.Stack : nullptr, transform.Reset, transform.Clips);
            if (!transform.Stack && !transform.Reset && transform.Clips.empty() && transform.Base == Transform{}) PutArray<Token>(site, "xformOpOrder", "token[]", {}, true);
        }
        for (const auto &[at, visible] : edits.Visibility) {
            if (!HasPrefix(at, path)) continue;
            const auto suffix = at.substr(path.size());
            changed[suffix].insert("visibility");
            PutToken(Below(variant, suffix), "visibility", visible ? "inherited" : "invisible", false);
        }
    }

    std::expected<void, std::string> WriteSourceVariants() {
        auto sets = ObjectVariantSets(R);
        std::erase_if(sets, [](const auto &set) { return set.Kind != VariantKind::Composed; });
        std::set<std::pair<std::string, std::string>> written;
        // Finish nested sets before moving any child into a parent variant.
        std::ranges::stable_sort(sets, std::greater{}, [](const auto &v) { return v.Prim.size(); });
        for (const auto &item : sets) {
            if (!Paths.contains(item.Owner)) continue;
            const auto &file = R.get<const ::Path>(item.Owner).Value;
            const auto &path = item.Prim;
            const auto target_path = item.Instance.empty() ? path : PrototypePaths.at(R.get<const ::Instance>(item.Owner).Primary().Subgraph) + path.substr(item.Instance.size());
            if (!written.emplace(target_path, item.Name).second) continue;
            const auto &definition = *R.get<const KeptPrims>(item.Owner).FindSet(path, item.Name);
            const auto owner = PrimAt(S, target_path);
            if (!owner) return std::unexpected{std::format("Cannot locate variant owner {} in the export", target_path)};
            auto selections = SourceSelections(R, sets, item);
            const auto resolved = project::ResolveAsset(R, file);
            const auto source = Open(resolved, true, selections);
            const auto root = source ? PrimAt(*source, path) : std::nullopt;
            if (!root || !std::ranges::contains(VariantSets(*root), item.Name))
                return std::unexpected{std::format("Cannot export {} on {} without its source {}", item.Name, path, file.string())};
            const auto base = ReadBranch(*root, target_path);
            std::map<std::string, std::string> materials;
            for (const auto &[e, target] : MaterialPaths) {
                const auto *from = R.try_get<const ::Path>(e);
                if (from && from->Value == file && R.all_of<PrimPath>(e)) materials.emplace(R.get<const PrimPath>(e).Value, target);
            }
            const auto remap = [&](const std::string &target) {
                const auto found = materials.find(target);
                return found == materials.end() ? target : found->second;
            };
            const auto include_material = [&](const Stage &stage, const std::string &target) {
                if (target.empty() || materials.contains(target) || PrimAt(S, target)) return;
                const auto material = PrimAt(stage, target);
                if (!material || TypeName(*material) != "Material") return;
                for (const auto &[suffix, data] : ReadBranch(*material)) {
                    const auto dest = DefinePrim(S, target + suffix, data.Type);
                    WritePrimMetadata(dest, &data);
                    for (const auto &[name, value] : data.Properties) WriteProperty(dest, name, value, remap);
                }
            };
            const auto write = [&](PrimSpec site, const std::string &name, const KeptProperty &property, const Stage &stage, const std::string &branch) {
                if (name.starts_with("material:binding")) {
                    for (const auto &target : property.Targets)
                        if (target.starts_with('/')) include_material(stage, target);
                }
                WriteProperty(site, name, property, [&](const auto &target) { return target.starts_with('/') ? remap(target) : Rebased(target, branch); });
            };
            auto &spec = S.Specs[owner->Index];
            const bool instance = item.Instance.empty() && R.all_of<::Instance>(item.Owner) && !spec.References.empty();
            const auto prototype = instance ? spec.References.front().PrimPath : std::string{};
            if (instance && !item.Selection.empty()) spec.References.clear();
            const auto exported = [&](const std::string &name) { return definition.Source(name) != name ? VariantName(name) : name; };
            const auto active = item.Selection.empty() ? *owner : AddVariant(*owner, item.Name, exported(item.Selection));
            if (!item.Selection.empty()) SetVariantSelection(*owner, item.Name, exported(item.Selection));
            ChangedProperties changed;
            std::set<std::string> added;
            const VariantBranch empty;
            for (const auto &[choice, original_name] : definition.Variants) {
                selections.back().Variant = original_name;
                const auto stage = Open(resolved, true, selections);
                const auto at = stage ? PrimAt(*stage, path) : std::nullopt;
                if (!at || VariantSelection(*at, item.Name) != selections.back().Variant)
                    return std::unexpected{std::format("Cannot compose {} = {} on {}", item.Name, choice, path)};
                const bool selected = choice == item.Selection;
                const auto variant = selected ? active : AddVariant(*owner, item.Name, exported(choice));
                const auto saved = definition.Inactive.find(original_name);
                const auto &edits = saved == definition.Inactive.end() ? empty : saved->second;
                WriteBranchEdits(variant, path, target_path, edits, base, changed);
                const bool stored = instance && R.valid(edits.Prototype);
                std::string branch_path;
                if (instance) {
                    branch_path = stored ? PrototypePaths.at(edits.Prototype) : selected ? prototype :
                                                                                           UniquePath("/Prototypes", choice);
                    if (!selected && !stored) SetSpecifier(DefinePrim(S, branch_path, "Xform"), UsdSpecifierClass);
                    AddReference(variant, "", branch_path);
                }
                for (const auto &[suffix, data] : ReadBranch(*at, target_path, edits, definition.RemovedCollections)) {
                    const bool proxy = instance && !suffix.empty();
                    if (proxy && stored) continue;
                    const auto child_path = path + suffix;
                    const auto original = base.find(suffix);
                    // A selection made for a nested set leaves an undefined prim where only this set's variants define one.
                    const auto defined = [&](const Stage &in) { const auto prim = PrimAt(in, child_path); return prim && IsDefined(*prim); };
                    const bool fresh = proxy || original == base.end() || (defined(*stage) && !defined(*source));
                    const bool cached_geometry = !fresh && edits.Subgraphs.contains(child_path);
                    if (!cached_geometry && std::ranges::any_of(edits.Subgraphs, [&](const auto &entry) { return HasPrefix(child_path, entry.first); })) continue;
                    if (fresh && selected) {
                        if (!proxy) added.insert(suffix);
                        continue;
                    }
                    const auto dest = [&] { return proxy ? DefinePrim(S, branch_path + suffix, data.Type) : Below(variant, suffix); };
                    if (fresh) {
                        const auto child = dest();
                        SetSpecifier(child, UsdSpecifierDef);
                        S.Specs[child.Index].TypeName = data.Type;
                        WritePrimMetadata(child, &data);
                    } else {
                        // A collection applied by a choice must disappear with that choice, even if it has no authored fields.
                        for (const auto &api : data.ApiSchemas) {
                            if (!api.starts_with("CollectionAPI:") || std::ranges::contains(original->second.ApiSchemas, api)) continue;
                            auto name = api.substr(14);
                            const auto property = child_path + ".collection:" + name;
                            if (std::ranges::contains(definition.RemovedCollections, property)) continue;
                            if (const auto it = SourceCollections.find(property); it != SourceCollections.end()) name = it->second->Name;
                            else if (selected) continue;
                            const auto schema = "CollectionAPI:" + name;
                            changed[suffix].insert("collection:" + name);
                            Apply(dest(), schema);
                            if (selected)
                                if (const auto live = PrimAt(S, target_path + suffix)) {
                                    auto &apis = S.Specs[live->Index].ApiSchemas;
                                    if (apis && std::erase(*apis, schema) && apis->empty()) apis.reset();
                                }
                        }
                    }
                    const auto output = edits.Outputs.find(child_path);
                    if (output != edits.Outputs.end()) {
                        const auto site = dest();
                        WriteOutput(site, output->second);
                        if (!fresh)
                            for (auto index : S.Specs[site.Index].Properties)
                                changed[suffix].emplace(PropertyGroup(S.Specs[index].Name));
                    }
                    const auto differs = [&](const auto &entry) {
                        const auto &props = original->second.Properties;
                        const auto same = props.find(entry.first);
                        return same == props.end() || same->second != entry.second;
                    };
                    const bool stack = !fresh && std::ranges::any_of(data.Properties, [&](const auto &p) { return p.first.starts_with("xformOp") && differs(p); });
                    for (const auto &entry : data.Properties) {
                        const auto &[name, property] = entry;
                        if (cached_geometry && GeometryProperty(name)) continue;
                        if (output != edits.Outputs.end() && (AttributeOf(dest(), name) || RelationshipOf(dest(), name))) continue;
                        const auto group = PropertyGroup(name);
                        if (group == "xformOp" && edits.Transforms.contains(child_path)) continue;
                        if (group == "visibility" && edits.Visibility.contains(child_path)) continue;
                        if (!fresh) {
                            if (!(group == "xformOp" ? stack : differs(entry))) continue;
                            changed[suffix].emplace(group);
                            if (selected) continue;
                        }
                        const auto site = dest();
                        if (name.starts_with("material:binding")) Apply(site, "MaterialBindingAPI");
                        write(site, name, property, *stage, proxy ? branch_path : target_path);
                    }
                    const auto branchPrim = PrimAt(*stage, child_path);
                    if (!branchPrim) continue;
                    auto sets = ClipSetsOf(*branchPrim);
                    const auto common = PrimAt(*source, child_path);
                    if (sets.empty() || (common && ClipSetsOf(*common) == sets)) continue;
                    const auto site = dest();
                    if (selected) {
                        const auto live = PrimAt(S, target_path + suffix);
                        if (!live) continue;
                        auto &from = S.Specs[live->Index], &to = S.Specs[site.Index];
                        if (auto clips = from.Metadata.extract("clips")) {
                            to.Metadata.insert(std::move(clips));
                            to.ClipSets = std::move(from.ClipSets);
                        }
                    } else if (auto it = edits.Clips.find(child_path); it != edits.Clips.end()) {
                        WriteClips(site, it->second, target_path + suffix, false);
                    } else WriteClips(site, ReadClips(*branchPrim, std::move(sets), TimeOf(*stage), UpAxis(*stage) == "Z" || MetersPerUnit(*stage) != 1), target_path + suffix, false);
                }
            }
            // Reauthor the composed order when variant opinions would bring children ahead of their siblings.
            if (!item.Selection.empty() && (!added.empty() || !S.Specs[active.Index].Prims.empty())) {
                Value order{.Type = UsdStorageTokenList};
                for (const auto child : Children(*root)) order.Texts.push_back(PrimIdentifier(child));
                if (order.Texts.size() > 1) SetMetadata(*owner, "primOrder", order);
            }
            for (const auto &suffix : added) {
                const auto child = PrimAt(S, target_path + suffix);
                if (!child) continue;
                const auto parent = suffix.substr(0, suffix.rfind('/'));
                if (const auto from = PrimAt(S, target_path + parent)) MoveSpec(*from, Below(active, parent), child->Index);
            }
            for (const auto &[suffix, names] : changed) {
                const auto from = PrimAt(S, target_path + suffix);
                if (!from) continue;
                // Keep defaults weaker than variants so blocking a selection restores the base.
                std::optional<PrimSpec> defaults;
                const auto fallback = [&] {
                    if (!defaults) {
                        const auto weak = UniquePath("", "VariantDefaults");
                        defaults = DefinePrim(S, weak, "");
                        SetSpecifier(*defaults, UsdSpecifierClass);
                        AddReference(*from, "", weak);
                    }
                    return *defaults;
                };
                const auto varied = [&](const std::string &name) { return names.contains(PropertyGroup(name)); };
                if (const auto original = base.find(suffix); !item.Selection.empty() && original != base.end()) {
                    for (const auto &[name, property] : original->second.Properties)
                        if (varied(name)) write(fallback(), name, property, *source, target_path);
                }
                const auto properties = S.Specs[from->Index].Properties;
                for (const auto index : properties) {
                    const auto &name = S.Specs[index].Name;
                    if (varied(name)) MoveSpec(*from, item.Selection.empty() ? fallback() : Below(active, suffix), index);
                }
                if (const auto original = base.find(suffix); !item.Selection.empty() && original != base.end())
                    for (const auto &group : names) {
                        if (!group.starts_with("collection:")) continue;
                        const auto source_prim = PrimAt(*source, path + suffix);
                        const bool light = (group == "collection:lightLink" || group == "collection:shadowLink") && source_prim && HasApiSchema(*source_prim, "LightAPI");
                        ResetCollectionDefaults(Below(active, suffix), original->second, group, light || (source_prim && TypeName(*source_prim) == "RenderPass" && CollectionDefaultsToAll(PassRole(group.substr(11)))));
                    }
            }
        }
        return {};
    }

    void WriteOutputs() {
        auto *outputs = R.try_get<const RenderOutputs>(state::Document);
        if (!outputs) return;
        if (!outputs->Active.empty()) SetMetadata(Root(S), "renderSettingsPrimPath", ScalarValue(outputs->Active));
        for (auto e : SortedEntities(R.view<const OutputDefinition>())) {
            const auto &out = R.get<const OutputDefinition>(e);
            const auto &name = out.Path;
            WriteOutput(DefinePrim(S, name, OutputTypes[size_t(out.Kind)]), out);
        }
    }
    void WriteOutput(PrimSpec prim, const OutputDefinition &out) {
        const auto &name = out.Path;
        const auto &f = out.Fields;
        const auto token = [&](const char *key, const auto &value) { if (value) PutToken(prim, key, *value); };
        if (out.Kind == OutputKind::Pass) {
            token("passType", out.PassType);
            if (out.Source) Bind(prim, "renderSource", *out.Source);
            if (out.Command) PutArray(prim, "command", "string[]", std::span<const std::string>{*out.Command}, true);
            if (out.File) {
                auto file = *out.File;
                if (!file.empty()) {
                    const auto resolved = project::ResolveAsset(R, file).string();
                    if (Package && !std::filesystem::exists(resolved) && !MapPackageMember(resolved)) Error = "Missing pass file " + file;
                    if (std::filesystem::exists(resolved) || Package || file.starts_with("asset:/")) file = AssetOf(resolved);
                }
                Put(prim, "fileName", "asset", AssetPath{file, {}}, true);
            }
        } else if (out.Kind == OutputKind::Variable) {
            token("sourceType", out.SourceType);
            token("dataType", out.DataType);
            if (out.SourceName) Put(prim, "sourceName", "string", *out.SourceName, true);
        } else if (out.Kind == OutputKind::Product) {
            token("productType", out.ProductType);
            if (out.ProductName || !out.Names.empty()) {
                const auto attr = Attr(prim, "productName", "token", false);
                if (out.ProductName) Set(attr, Token{*out.ProductName});
                for (const auto &[seconds, key] : out.Names) {
                    if (key) Set(attr, Token{*key}, CodeOf(seconds));
                    else Block(attr, CodeOf(seconds));
                }
            }
        }
        if (out.Links && out.LinkName()) Bind(prim, out.LinkName(), *out.Links);
        if (out.Camera && (out.Camera->size() != 1 || out.Camera->front().contains('.') || f.Camera == state::Null)) Bind(prim, "camera", *out.Camera);
        else if (auto it = Paths.find(f.Camera); it != Paths.end()) Bind(prim, "camera", std::array{it->second});
        else if (f.Camera != state::Null) Problem(std::format("Camera for {} was removed", name));
        if (f.Resolution) Put(prim, "resolution", "int2", *f.Resolution, true);
        if (f.PixelAspect) Put(prim, "pixelAspectRatio", "float", *f.PixelAspect, true);
        if (f.Policy) PutToken(prim, "aspectRatioConformPolicy", ConformNames[size_t(*f.Policy)]);
        if (auto w = f.Window) Put(prim, "dataWindowNDC", "float4", Float4{w->x, w->y, w->z, w->w}, true);
        if (f.DisableDof) Put(prim, "disableDepthOfField", "bool", *f.DisableDof, true);
        if (out.Instantaneous || f.Shutter == ShutterMode::Open)
            Put(prim, "instantaneousShutter", "bool", out.Instantaneous.value_or(true), true);
        if (f.Shutter && f.Shutter != ShutterMode::Open)
            Put(prim, "disableMotionBlur", "bool", f.Shutter == ShutterMode::Current, true);
        for (const auto &[key, type] : out.Blocks) Block(Attr(prim, key, type, key != "productName"), {});
    }
    void WriteKept() {
        // Mesh data may have moved into or out of a partOfParent wrapper.
        // Keep its APIs, input connections and authored metadata with the actual gprim.
        std::map<state::Entity, std::string_view> mesh_paths;
        for (const auto &job : Jobs)
            if (job.Kind == Kind::Mesh && R.all_of<KeptPrims>(job.Entity)) mesh_paths.emplace(job.Entity, job.Geometry);
        std::map<state::Entity, std::string_view> prototype_of;
        for (const auto &[subgraph, prototype] : PrototypePaths) {
            for (const auto object : SubgraphObjects(R, subgraph)) prototype_of.emplace(object, prototype);
        }
        struct Entry {
            std::string Path;
            std::string_view Prototype;
            const KeptPrim *Kept;
        };
        std::vector<Entry> entries;
        for (const auto [entity, kept] : R.view<const KeptPrims>().each()) {
            if (const auto material = MaterialPaths.find(entity); material != MaterialPaths.end()) {
                if (const auto prim = kept.Prims.find(""); prim != kept.Prims.end()) entries.push_back({material->second, {}, &prim->second});
                continue;
            }
            const auto found = prototype_of.find(entity);
            const auto prototype = found == prototype_of.end() ? std::string_view{} : found->second;
            for (const auto &[path, prim] : kept.Prims) {
                if (R.all_of<::Instance>(entity) && path.starts_with(PrimPathOf(R, entity) + "/")) continue;
                if (prim.Type == "OpenVDBAsset") {
                    const auto *geometry = R.try_get<const ObjectGeometry>(entity);
                    const auto field = FieldPaths.find({geometry ? geometry->Entity : state::Null, path.substr(path.rfind('/') + 1)});
                    if (field != FieldPaths.end()) entries.push_back({field->second, prototype, &prim});
                    continue;
                }
                if (const auto mesh = mesh_paths.find(entity); prim.Type == "Mesh" && mesh != mesh_paths.end()) {
                    entries.push_back({std::string{mesh->second}, prototype, &prim});
                } else if (const auto held = DormantPaths.find(entity); held != DormantPaths.end()) {
                    entries.push_back({held->second, prototype, &prim});
                } else entries.push_back({Rebased(path, prototype), prototype, &prim});
            }
        }
        std::ranges::sort(entries, {}, [](const Entry &entry) { return std::string_view{entry.Path}; });
        for (const auto &[path, prototype, kept] : entries) {
            const auto rebased = [prototype](const std::string &t) { return Rebased(t, prototype); };
            if (path.empty()) continue;
            // Skip absent parent paths for omitted or relocated objects.
            if (const auto parent = path.substr(0, path.rfind('/')); !parent.empty() && !PrimAt(S, parent)) {
                Problem(std::format("The kept prim {} has no parent prim and is left out", path));
                continue;
            }
            if (Package && kept->Type == "Volume") LeaveVolumeOut(path);
            if (Package && (kept->Type == "Volume" || kept->Type == "Field3DAsset")) continue;
            const auto found = PrimAt(S, path);
            const auto prim = found && !TypeName(*found).empty() ? *found : DefinePrim(S, path, kept->Type);
            WritePrimMetadata(prim, kept);
            for (const auto &[name, property] : kept->Properties) {
                // The type and class of a field are those of its grid.
                if (kept->Type == "OpenVDBAsset" && AttributeOf(prim, name)) continue;
                WriteProperty(prim, name, property, rebased);
            }
        }
    }
    // Resolve prototype-relative paths beneath the class prim.
    static std::string Rebased(const std::string &path, std::string_view prototype) {
        if (path.starts_with('/')) return path;
        return prototype.empty() ? std::string{} : std::format("{}/{}", prototype, path);
    }

    // Prefer the active variant or the one matching the mesh's own materials.
    std::optional<uint32_t> SelectionOf(state::Entity mesh_entity) const {
        const auto *variants = R.try_get<const ::MaterialVariants>(state::Document);
        const auto *mappings = R.try_get<const MaterialVariantMappings>(mesh_entity);
        if (!variants || !mappings) return {};
        if (variants->Active) return variants->Active;
        for (uint32_t v = 0; v < variants->Names.size(); ++v) {
            bool binds = false, same = true;
            for (size_t p = 0; p < mappings->Mappings.size() && p < mappings->DefaultMaterials.size(); ++p) {
                if (v >= mappings->Mappings[p].size() || !mappings->Mappings[p][v]) continue;
                binds = true;
                same = same && *mappings->Mappings[p][v] == mappings->DefaultMaterials[p];
            }
            if (binds && same) return v;
        }
        return {};
    }
    // Avoid overriding the selected variant with an external binding.
    bool VariantBound(state::Entity mesh_entity, size_t primitive) const {
        const auto selection = SelectionOf(mesh_entity);
        if (!selection) return false;
        const auto &mappings = R.get<const MaterialVariantMappings>(mesh_entity).Mappings;
        return primitive < mappings.size() && *selection < mappings[primitive].size() && mappings[primitive][*selection].has_value();
    }

    std::string SubsetName(state::Entity mesh, size_t slot) const {
        if (const auto *subsets = R.try_get<const MaterialSubsets>(mesh); subsets && !subsets->Path(slot).empty()) return subsets->Path(slot).substr(1);
        return std::format("subset_{}", slot);
    }
    std::string BindingPath(state::Entity mesh, const std::string &gprim, size_t slot) const { return slot == 0u ? gprim : gprim + "/" + SubsetName(mesh, slot); }

    static std::string VariantName(std::string_view name) {
        auto variant = std::string{name};
        for (auto &c : variant) {
            if (!std::isalnum(uint8_t(c)) && c != '_' && c != '|' && c != '-') c = '_';
        }
        return variant;
    }

    // Interpret glTF names as set/variant with default set materialVariant.
    static std::pair<std::string, std::string> VariantOf(std::string_view name) {
        const auto slash = name.find('/');
        if (slash == std::string_view::npos) return {"materialVariant", VariantName(name)};
        return {PrimName(name.substr(0, slash)), VariantName(name.substr(slash + 1u))};
    }

    void WriteVariants() {
        const auto *variants = R.try_get<const ::MaterialVariants>(state::Document);
        if (!variants || variants->Names.empty()) return;
        if (!std::ranges::is_sorted(variants->Names) || std::ranges::any_of(variants->Names, [](const std::string &name) {
                const auto [set, variant] = VariantOf(name);
                return name != std::format("{}/{}", set, variant);
            })) {
            Problem("Material variants load as set and variant names in name order");
        }
        for (const auto &job : Jobs) {
            if (job.Kind != Kind::Mesh && job.Kind != Kind::Shape) continue;
            const auto mesh_entity = R.get<const ObjectGeometry>(job.Entity).Entity;
            const auto *mappings = R.try_get<const MaterialVariantMappings>(mesh_entity);
            if (!mappings) continue;
            const auto prim = *PrimAt(S, job.Geometry);
            // Bind the first primitive on the gprim and others on subsets.
            std::vector<std::string> subsets(mappings->DefaultMaterials.size());
            for (size_t p = 0; p < subsets.size(); ++p) {
                if (auto subset = BindingPath(mesh_entity, job.Geometry, p); PrimAt(S, subset)) subsets[p] = std::move(subset);
            }
            for (uint32_t p = 0; p < mappings->Mappings.size() && p < subsets.size(); ++p) {
                if (!subsets[p].empty() && std::ranges::any_of(mappings->Mappings[p], [](const auto &m) { return m.has_value(); })) Apply(*PrimAt(S, subsets[p]), "MaterialBindingAPI");
            }
            auto &listed = MaterialVariantSets[job.Geometry];
            for (uint32_t v = 0; v < variants->Names.size(); ++v) {
                const auto [set, variant] = VariantOf(variants->Names[v]);
                if (!std::ranges::contains(listed, set, &Token::Text)) listed.push_back({set});
                const auto in_variant = AddVariant(prim, set, variant);
                SetVariantSelection(prim, set, variant);
                for (uint32_t p = 0; p < mappings->Mappings.size() && p < subsets.size(); ++p) {
                    if (v >= mappings->Mappings[p].size() || !mappings->Mappings[p][v] || subsets[p].empty()) continue;
                    const auto target = p == 0 ? in_variant : OverChild(in_variant, SubsetName(mesh_entity, p));
                    // Use an empty binding for the display color variant.
                    const auto material = *mappings->Mappings[p][v];
                    if (DisplayColorOf(material)) Bind(target, "material:binding", {});
                    else BindSurface(target, "material:binding", {material, mesh_entity, p});
                }
            }
            if (const auto selection = SelectionOf(mesh_entity)) {
                const auto [set, variant] = VariantOf(variants->Names[*selection]);
                SetVariantSelection(prim, set, variant);
            }
        }
    }

    void WriteObjectMaterialVariants() {
        if (R.view<const ObjectMaterialVariants>().empty()) return;
        struct Site {
            std::string Path;
            state::Entity Mesh;
        };
        std::map<state::Entity, std::vector<const Job *>> targets;
        for (const auto &job : Jobs) {
            if (job.Kind == Kind::Mesh || job.Kind == Kind::Shape) targets[job.Entity].push_back(&job);
        }
        const auto site = [&](const Job &owner, const MaterialBindingSlot &slot) -> std::optional<Site> {
            const auto *geometry = R.try_get<const ObjectGeometry>(slot.Object);
            const auto jobs = targets.find(slot.Object);
            if (!geometry || jobs == targets.end()) return {};
            for (const auto *target : jobs->second) {
                auto path = BindingPath(geometry->Entity, target->Geometry, slot.Slot);
                if (!PrimAt(S, path)) continue;
                if (path == owner.Path || path.starts_with(owner.Path + "/")) return Site{std::move(path), geometry->Entity};
                if (owner.Kind == Kind::Instance) {
                    const auto &instance = R.get<const ::Instance>(owner.Entity);
                    if (instance.Sets.size() > 1) {
                        for (const auto &set : instance.Sets) {
                            const auto &prefix = PrototypePaths.at(set.Selected().Subgraph);
                            if (path.starts_with(prefix + "/")) return Site{owner.Path + "/" + PrimName(set.Name) + path.substr(prefix.size()), geometry->Entity};
                        }
                        continue;
                    }
                }
                if (!owner.Prototype.empty() && path.starts_with(owner.Prototype + "/")) {
                    return Site{owner.Path + path.substr(owner.Prototype.size()), geometry->Entity};
                }
            }
            return {};
        };
        struct BindingSite {
            std::optional<Binding> Base;
            std::optional<std::vector<std::string>> Previous;
            bool Varied{};
        };
        std::map<std::pair<std::string, std::string_view>, BindingSite> sites;
        const auto binding_of = [&](state::Entity material, state::Entity mesh, const MaterialBindingSlot &key) -> Binding {
            if (material == state::Null || !R.all_of<Material>(material) || (key.Purpose == BindingPurpose::All && DisplayColorOf(material) == DisplayColorFallback)) return {state::Null, mesh};
            return {material, mesh, key.Slot};
        };
        for (const auto &owner : Jobs) {
            const auto *materials = R.try_get<const ObjectMaterialVariants>(owner.Entity);
            if (!materials) continue;
            const auto prim = *PrimAt(S, owner.Path);
            auto &listed = MaterialVariantSets[owner.Path];
            for (const auto &set : materials->Sets) {
                const auto set_name = PrimName(set.Name);
                if (!std::ranges::contains(listed, set_name, &Token::Text)) listed.push_back({set_name});
                const auto variant_name = [](std::string_view value) { return VariantOf(value).second; };
                for (const auto &[name, bindings] : set.Variants) {
                    const auto variant = AddVariant(prim, set_name, variant_name(name));
                    for (const auto &[key, material] : bindings) {
                        const auto target = site(owner, key);
                        if (!target) continue;
                        const auto relationship = MaterialRelationships[uint8_t(key.Purpose)];
                        sites[{target->Path, relationship}].Varied = true;
                        const auto spec = Below(variant, std::string_view{target->Path}.substr(owner.Path.size()));
                        Apply(spec, "MaterialBindingAPI");
                        BindSurface(spec, relationship, binding_of(material, target->Mesh, key));
                    }
                }
                if (!set.Selection.empty()) SetVariantSelection(prim, set_name, variant_name(set.Selection));
            }
            for (const auto &[key, material] : materials->Base) {
                if (const auto target = site(owner, key)) sites[{target->Path, MaterialRelationships[uint8_t(key.Purpose)]}].Base = binding_of(material, target->Mesh, key);
            }
        }
        std::string fallback_scope;
        for (auto &[key, binding] : sites) {
            const auto &[path, relationship] = key;
            const auto existing = PrimAt(S, path);
            if (binding.Varied && existing) {
                if (const auto old = RelationshipOf(*existing, relationship)) {
                    if (auto previous = PreviewBindings.extract({existing->Index, relationship}); previous) {
                        if (!binding.Base) binding.Base = previous.mapped();
                    } else if (!binding.Base) binding.Previous = Targets(*old);
                    EraseRelationship(*existing, relationship);
                }
            }
            if (!binding.Base && !binding.Previous) continue;
            const auto local = existing ? *existing : Below(Root(S), path);
            auto destination = local;
            if (binding.Varied) {
                if (fallback_scope.empty()) {
                    fallback_scope = UniquePath("", "MaterialDefaults");
                    SetSpecifier(DefinePrim(S, fallback_scope, ""), UsdSpecifierClass);
                }
                const auto source_path = UniquePath(fallback_scope, "Binding");
                destination = DefinePrim(S, source_path, "");
                AddReference(local, "", source_path);
            }
            Apply(destination, "MaterialBindingAPI");
            if (binding.Base) BindSurface(destination, relationship, *binding.Base);
            else Bind(destination, relationship, *binding.Previous);
        }
    }

    void WritePointData(PrimSpec prim, PointView view, auto position, vec3 &lo, vec3 &hi) {
        if (view->Basis != PointBasis::Points) WriteArray(Attr(prim, "curveVertexCounts", "int[]"), view.Strands(), [](Strand s) { return int32_t(s.Count); });
        if (view->Ids) WriteArray(Attr(prim, "ids", "int64[]"), view.Ids(), [](uvec2 id) { return std::bit_cast<int64_t>(id); });
        if (view->Tangents) WriteArray(Attr(prim, "tangents", "vector3f[]"), view.Tangents(), [](vec3 v) { return ToFloat3(v); });
        const auto field = [&](PointField f, std::string name, std::string_view type) {
            if (f.Indices || name.starts_with("display")) name = "primvars:" + name;
            if (f.Indices) {
                PutArray(prim, name + ":indices", "int[]", view.Indices(f));
            }
            const auto attr = Attr(prim, name, type);
            static constexpr const char *domains[]{"constant", "uniform", "vertex", "varying"};
            SetMetadata(attr, "interpolation", ScalarValue(Token{domains[uint32_t(f.Domain)]}));
            return attr;
        };
        if (auto f = view->Color; f.Offset) WriteArray(field(f, "displayColor", "color3f[]"), view.Get<vec3>(f.Offset, f.Count), [](vec3 value) { return ToFloat3(value); });
        if (auto f = view->Opacity; f.Offset) WriteArray(field(f, "displayOpacity", "float[]"), view.Get<float>(f.Offset, f.Count), [](float x) { return x; });
        const auto r = view->Radius, n = view->Orientation;
        if (r.Offset) WriteArray(field(r, "widths", "float[]"), view.Get<float>(r.Offset, r.Count), [](float radius) { return 2.f * radius; });
        if (n.Offset) WriteArray(field(n, "normals", "normal3f[]"), view.Get<vec3>(n.Offset, n.Count), [](vec3 v) { return ToFloat3(v); });
        const auto include = [&](vec3 p, float radius) {
            const vec3 pad{std::max(radius, 0.f)};
            lo = Min(lo, p - pad);
            hi = Max(hi, p + pad);
        };
        lo = vec3{std::numeric_limits<float>::max()};
        hi = -lo;
        for (uint32_t i = 0; i < view->Controls; ++i) {
            const auto s = view.Span(i);
            if (!s.Valid) continue;
            const auto radius = view.Hull(r, i, s, DefaultPointRadius);
            const auto h = PositionHull(*view, s, position, [&](uint32_t v) { return view.Tangents()[v]; });
            include(h.A, radius.A);
            if (!view->Curves) continue;
            include(h.B, radius.B);
            include(h.C, radius.C);
            include(h.D, radius.D);
        }
    }

    void WriteSplats(PrimSpec prim, uint32_t store_id, std::span<const uint32_t> splats, auto position, vec3 &lo, vec3 &hi) {
        const auto &meshes = R.Resources.get<const MeshStore>();
        const auto rotations = meshes.VertexAttribute<vec4>(store_id, RotationName);
        const auto scales = meshes.VertexAttribute<vec3>(store_id, ScaleName);
        const auto opacities = meshes.VertexAttribute<float>(store_id, OpacityName);
        const auto rotation = [&](uint32_t v) { return std::bit_cast<quat>(rotations[v]); };
        WriteArray(Attr(prim, "orientations", "quatf[]"), splats, [&](uint32_t v) { return ToQuatf(rotation(v)); });
        WriteArray(Attr(prim, "scales", "float3[]"), splats, [&](uint32_t v) { return ToFloat3(scales[v]); });
        if (!opacities.empty()) WriteArray(Attr(prim, "opacities", "float[]"), splats, [&](uint32_t v) { return opacities[v]; });
        if (const size_t count = meshes.Splats(store_id).HarmonicCount) {
            const auto attribute = Attr(prim, "radiance:sphericalHarmonicsCoefficients", "float3[]");
            if (meshes.Points(store_id)->SplatFlags & SplatLinear) SetMetadata(attribute, "colorSpace", ScalarValue(Token{"lin_rec709_scene"}));
            FillArray<Float3>(attribute, splats.size() * count, [&](std::span<Float3> out) {
                for (uint32_t k = 0; k < count; ++k) {
                    const auto values = meshes.VertexAttribute<vec3>(store_id, HarmonicName(k));
                    for (size_t i = 0; i < splats.size(); ++i) out[i * count + k] = ToFloat3(values[splats[i]]);
                }
            });
        }
        for (const auto v : splats) {
            const auto s = scales[v];
            const auto r = rotation(v);
            const auto x = numeric::Rotate(r, vec3{s.x, 0, 0}), y = numeric::Rotate(r, vec3{0, s.y, 0}), z = numeric::Rotate(r, vec3{0, 0, s.z});
            const auto squares = x * x + y * y + z * z;
            const vec3 reach = vec3{std::sqrt(squares.x), std::sqrt(squares.y), std::sqrt(squares.z)} * SplatExtent;
            lo = Min(lo, position(v) - reach);
            hi = Max(hi, position(v) + reach);
        }
    }

    void WriteMeshData(PrimSpec prim, state::Entity mesh_entity, uint32_t store_id, bool cage, bool clips_only = false) {
        const auto &meshes = R.Resources.get<const MeshStore>();
        const auto &arenas = meshes.Arenas();
        const auto &record = meshes.Get(store_id);
        const Mesh mesh{meshes, store_id};
        const auto &c = mesh.GetConnectivity();
        const auto vertex_count = mesh.VertexCount(), face_count = mesh.FaceCount();
        // Build the USD domain order once. Reuse it for topology, shading and named attributes.
        std::vector<uint32_t> point_vertices, faces, halfedges;
        point_vertices.reserve(vertex_count);
        faces.reserve(face_count);
        halfedges.reserve(mesh.HalfEdgeCount());
        for (const auto v : mesh.vertices()) point_vertices.push_back(*v);
        for (const auto f : mesh.faces()) {
            faces.push_back(*f);
            const auto range = c.FaceRange(*f);
            for (auto h = range.x; h < range.y; ++h) halfedges.push_back(h);
        }
        const auto bounds = arenas.Vertices.HandleBound(record.Vertices);
        std::vector<uint32_t> ordinals;
        if (bounds != vertex_count) {
            ordinals.resize(bounds, InvalidOffset);
            for (uint32_t i = 0; i < vertex_count; ++i) ordinals[point_vertices[i]] = i;
        }
        const auto ordinal = [&](uint32_t h) { return ordinals.empty() ? h : ordinals[h]; };
        const auto vertices = mesh.VertexValues();
        const auto corners = meshes.GetHandleValues(store_id, MeshStore::ElementDomain::Halfedge, arenas.FaceCorners);
        vec3 lo{std::numeric_limits<float>::max()}, hi{-std::numeric_limits<float>::max()};
        const auto shape = meshes.Points(store_id);
        const bool cloud = meshes.HasSplats(store_id);
        const auto points = Attr(prim, cloud ? "positions" : "points", "point3f[]");
        WriteArray(points, point_vertices, [&](uint32_t v) {
            const auto p = vertices[v].Position;
            lo = Min(lo, p);
            hi = Max(hi, p);
            return ToFloat3(p);
        });
        if (cloud) WriteSplats(prim, store_id, point_vertices, [&](uint32_t v) { return vertices[v].Position; }, lo, hi);
        else if (shape) WritePointData(prim, shape, [&](uint32_t i) { return vertices[point_vertices[i]].Position; }, lo, hi);
        if (!clips_only) {
            if (vertex_count) PutArray<Float3>(prim, "extent", "float3[]", {ToFloat3(lo), ToFloat3(hi)});
            else if (shape) PutArray<Float3>(prim, "extent", "float3[]", {});
        }
        if (face_count || (!shape && Caches.contains(mesh_entity))) {
            WriteArray(Attr(prim, "faceVertexCounts", "int[]"), faces, [&](uint32_t f) {
                const auto range = c.FaceRange(f);
                return int32_t(range.y - range.x);
            });
            WriteArray(Attr(prim, "faceVertexIndices", "int[]"), halfedges, [&](uint32_t h) { return int32_t(ordinal(corners[h])); });
        } else if (mesh.EdgeCount()) {
            // Group connected loose edges into linear curves.
            PutToken(prim, "type", "linear");
            std::vector<int32_t> counts;
            std::vector<uint32_t> curve_points;
            std::vector<std::array<uint32_t, 2>> ends;
            for (const auto e : mesh.edges()) ends.push_back(EdgeEnds(mesh, corners, *e));
            // Choose the direction with the most consecutive links.
            uint32_t forward = 0, backward = 0;
            for (size_t k = 1; k < ends.size(); ++k) {
                forward += ends[k - 1][1] == ends[k][0];
                backward += ends[k - 1][0] == ends[k][1];
            }
            if (backward > forward) {
                for (auto &end : ends) std::swap(end[0], end[1]);
            }
            for (const auto [a, b] : ends) {
                if (counts.empty() || curve_points.back() != a) {
                    counts.push_back(1);
                    curve_points.push_back(a);
                }
                ++counts.back();
                curve_points.push_back(b);
            }
            // Write closed runs with at least three points as periodic curves without the repeated endpoint.
            const auto run_starts = [&] {
                std::vector<uint32_t> starts{0u};
                for (const auto count : counts) starts.push_back(starts.back() + uint32_t(count));
                return starts;
            }();
            const bool periodic = !counts.empty() && std::ranges::all_of(std::views::iota(size_t{0}, counts.size()), [&](size_t r) { return counts[r] > 3 && curve_points[run_starts[r]] == curve_points[run_starts[r + 1] - 1u]; });
            if (periodic) {
                for (size_t r = counts.size(); r-- > 0;) {
                    curve_points.erase(curve_points.begin() + run_starts[r + 1] - 1u);
                    --counts[r];
                }
                PutToken(prim, "wrap", "periodic");
            }
            PutArray(prim, "curveVertexCounts", "int[]", std::span<const int32_t>{counts});
            if (curve_points.size() != vertex_count || !std::ranges::equal(curve_points, std::views::iota(0u, vertex_count))) {
                Problem("Loose edges that do not run through their vertices once in order export as curves of their own points, which load as other vertices");
                const auto handles = std::exchange(point_vertices, {});
                for (const auto k : curve_points) point_vertices.push_back(handles[k]);
                WriteArray(points, point_vertices, [&](uint32_t v) { return ToFloat3(vertices[v].Position); });
            }
        }
        const bool polygons = face_count > 0 && !cage;
        if (!face_count && record.HasAuthoredNormals && record.PointNormalCount == vertex_count) {
            const auto normals = meshes.GetHandleValues(store_id, MeshStore::ElementDomain::Vertex, arenas.BaseVertexNormals);
            const auto attribute = Attr(prim, "normals", "normal3f[]");
            SetMetadata(attribute, "interpolation", ScalarValue(Token{"vertex"}));
            WriteArray(attribute, point_vertices, [&](uint32_t v) { return ToFloat3(normals[v]); });
        }
        const auto sharp_faces = meshes.SharpFaces(store_id), sharp_edges = meshes.SharpEdges(store_id);
        const auto flat = [&](uint32_t f) { return sharp_faces.GetOr(f); };
        const bool with_normals = polygons && (record.HasAuthoredNormals || meshes.HasCustomNormals(store_id) || !std::ranges::all_of(faces, flat));
        const auto *authored = R.try_get<const AuthoredCornerNormals>(mesh_entity);
        const bool pending = !prim.Sampling && authored && authored->Corners.size() == halfedges.size() && graph::NodesOf(R, mesh_entity).size() == 1u;
        if (with_normals) {
            const auto attr = Attr(prim, "normals", "normal3f[]");
            SetMetadata(attr, "interpolation", ScalarValue(Token{"faceVarying"}));
            if (pending) WriteArray(attr, authored->Corners, ToFloat3);
            else {
                const auto normals = meshes.GetCornerNormalView(store_id);
                WriteArray(attr, halfedges, [&](uint32_t h) { return ToFloat3(normals[h]); });
            }
        }
        const auto matching = [](const auto &handles, auto test) {
            std::vector<int32_t> indices;
            for (uint32_t i = 0; i < handles.size(); ++i)
                if (test(handles[i])) indices.push_back(int32_t(i));
            return indices;
        };
        // Custom attributes override normal-derived shading on import with flat faces, sharp incoming edges, corner normals and authored status.
        // Pending authored normals reconstruct the same shading.
        if (polygons && !pending && !prim.Sampling) {
            const auto sharp_corners = matching(halfedges, [&](uint32_t h) { return sharp_edges.GetOr(*c.Edge(he::HH{h})); });
            if (with_normals || !sharp_corners.empty()) {
                SetArray(Custom(prim, "flatFaces", "int[]"), std::span<const int32_t>{matching(faces, flat)});
                if (!sharp_corners.empty()) SetArray(Custom(prim, "sharpEdges", "int[]"), std::span<const int32_t>{sharp_corners});
                if (!record.HasAuthoredNormals) PutCustom(prim, "authoredNormals", "bool", false);
                // Preserve custom corner normals pending base-normal derivation.
                const auto held = authored ? std::span<const vec2>{authored->Offsets} : std::span<const vec2>{};
                const auto offsets = meshes.CustomNormals(store_id);
                if (!held.empty() || !offsets.empty()) {
                    WriteArray(Custom(prim, "normalOffsets", "float2[]"), halfedges, [&](uint32_t h) {
                        const auto offset = held.empty() ? offsets[h] : held[h];
                        return Float2{offset.x, offset.y};
                    });
                }
            }
        }
        const auto primvar = [&](std::string_view name, std::string_view type, std::string_view interpolation) {
            return PrimvarAttribute(prim, name, type, interpolation);
        };
        const auto write_corners = [&](std::string_view name, std::string_view type, SurfaceInterpolation mode, auto get) {
            // Reconstruct the authored domain while it can still represent the edited corners.
            if (cage && mode != SurfaceInterpolation::Automatic && mode != SurfaceInterpolation::FaceVarying && !halfedges.empty()) {
                const bool uniform = mode == SurfaceInterpolation::Uniform, constant = mode == SurfaceInterpolation::Constant;
                std::vector<uint32_t> first(constant ? 1u : uniform ? face_count :
                                                                      vertex_count,
                                            InvalidOffset);
                bool agrees = true;
                for (uint32_t fi = 0; fi < face_count && agrees; ++fi) {
                    const auto range = c.FaceRange(faces[fi]);
                    for (uint32_t h = range.x; h < range.y; ++h) {
                        auto &prior = first[constant ? 0u : uniform ? fi :
                                                                      ordinal(corners[h])];
                        if (prior == InvalidOffset) prior = h;
                        else if (get(prior) != get(h)) {
                            agrees = false;
                            break;
                        }
                    }
                }
                if (agrees && !std::ranges::contains(first, InvalidOffset)) return WriteArray(primvar(name, type, constant ? "constant" : uniform ? "uniform" :
                                                                                                          mode == SurfaceInterpolation::Vertex    ? "vertex" :
                                                                                                                                                    "varying"),
                                                                                              first, get);
            }
            const auto attr = primvar(name, type, "faceVarying");
            if (!cage) return WriteArray(attr, halfedges, get);
            const auto i = FindCornerIndices(meshes, store_id, name);
            const auto indices = i != InvalidOffset ? meshes.AttributeView<int32_t>(i) : NamedAttributeView<int32_t>{};
            // A corner edit can split a previously shared value. Preserve coincident but independent values too.
            using Bits = std::array<std::byte, sizeof(get(0))>;
            std::map<std::pair<uint32_t, Bits>, int32_t> ids;
            std::vector<uint32_t> representatives;
            WriteArray(Attr(prim, std::format("primvars:{}:indices", PropertyName(name)), "int[]"), halfedges, [&](uint32_t h) {
                const uint32_t key = i == InvalidOffset ? corners[h] : uint32_t(indices[h]);
                const auto [it, added] = ids.try_emplace(std::pair{key, std::bit_cast<Bits>(get(h))}, int32_t(ids.size()));
                if (added) representatives.push_back(h);
                return it->second;
            });
            WriteArray(attr, representatives, get);
        };
        // Store loose edges as custom point pairs on meshes with faces.
        std::vector<uint32_t> loose_edges;
        if (face_count) {
            for (const auto e : mesh.edges()) {
                if (!c.FaceOf(c.EdgeHalfedge(*e))) loose_edges.push_back(*e);
            }
        }
        if (!loose_edges.empty()) {
            FillArray<int32_t>(Custom(prim, "looseEdges", "int[]"), 2u * loose_edges.size(), [&](std::span<int32_t> out) {
                for (size_t k = 0; k < loose_edges.size(); ++k) {
                    const auto [a, b] = EdgeEnds(mesh, corners, loose_edges[k]);
                    out[2u * k] = int32_t(a);
                    out[2u * k + 1u] = int32_t(b);
                }
            });
        }
        // Write named attributes as primvars except for subdivision creases, holes and GeomSubsets.
        // USD lacks edge interpolation, so store incoming edge values per corner and loose-edge values separately.
        std::vector<Token> edge_primvars;
        const auto plan = Geometries.find(mesh_entity);
        const auto *element_sets = plan != Geometries.end() ? &plan->second.ElementSets : nullptr;
        meshes.ForEachNamedAttribute(store_id, [&](uint32_t attribute, const NamedAttribute &entry) {
            const auto name = entry.NameView();
            if (name.starts_with('.') || (cloud && name == OpacityName) || (cage && IsSubdivisionAttribute(entry))) return;
            if (entry.Domain == AttributeDomain::Edge && face_count == 0) return Problem("Edge attributes of meshes without faces are left out");
            const bool edge = entry.Domain == AttributeDomain::Edge, vertex = entry.Domain == AttributeDomain::Vertex, face = entry.Domain == AttributeDomain::Face;
            const auto &handles = vertex ? point_vertices : face ? faces :
                                                                   halfedges;
            if (entry.Type == AttributeType::Bool && entry.Domain != AttributeDomain::Corner && element_sets && element_sets->contains(name)) {
                const auto values = meshes.AttributeView<bool>(attribute);
                std::vector<int32_t> indices;
                if (!edge) indices = matching(handles, [&](uint32_t h) { return values[h]; });
                else
                    for (const auto e : mesh.edges()) {
                        if (!values[*e]) continue;
                        const auto [a, b] = EdgeEnds(mesh, corners, *e);
                        indices.append_range(std::array{int32_t(a), int32_t(b)});
                    }
                const auto subset = OverChild(prim, name);
                PutToken(subset, "elementType", vertex ? "point" : face ? "face" :
                                                                          "edge");
                PutArray(subset, "indices", "int[]", std::span<const int32_t>{indices});
                return;
            }
            if (edge) edge_primvars.push_back({PropertyName(name)});
            WithAttributeScalar(entry.Type, [&]<AttributeScalar T>() {
                const auto values = meshes.AttributeView<T>(attribute);
                const auto get = [&](uint32_t h) { return AttributeValueOf(values[h]); };
                const auto type = IsTexcoord(entry) ? "texCoord2f[]" : AttributeArrayType(StorageOf<decltype(get(0))>, name);
                if (entry.Domain == AttributeDomain::Corner) return write_corners(name, type, entry.Interpolation, get);
                if (cage && entry.Interpolation == SurfaceInterpolation::Constant && !handles.empty() && std::ranges::all_of(handles, [&](auto h) { return get(h) == get(handles.front()); }))
                    return WriteArray(primvar(name, type, "constant"), std::span{handles}.first(1), get);
                const auto attr = primvar(name, type, vertex ? (entry.Interpolation == SurfaceInterpolation::Varying ? "varying" : "vertex") : face ? "uniform" :
                                                                                                                                                      "faceVarying");
                WriteArray(attr, handles, [&](uint32_t h) { return get(edge ? *c.Edge(he::HH{h}) : h); });
                if (edge && !loose_edges.empty()) WriteArray(Custom(prim, std::format("looseEdges:{}", PropertyName(name)), type), loose_edges, get);
            });
        });
        if (!edge_primvars.empty()) SetArray(Custom(prim, "edgePrimvars", "token[]"), std::span<const Token>{edge_primvars});
    }
    std::vector<state::Entity> MaterialsOf(state::Entity mesh_entity, uint32_t store_id) const {
        const auto &meshes = R.Resources.get<const MeshStore>();
        auto indices = meshes.Arenas().PrimitiveMaterials.Get(meshes.Get(store_id).PrimitiveMaterials);
        // Reuse source primitives when cooking omits the primitive table.
        if (const auto *nodes = R.try_get<const graph::GraphNodes>(mesh_entity); indices.empty() && nodes && nodes->First != state::Null) {
            if (const auto *source = R.try_get<const graph::SourceState>(nodes->First)) indices = meshes.Arenas().PrimitiveMaterials.Get(meshes.Get(source->StoreId).PrimitiveMaterials);
        }
        std::vector<state::Entity> materials;
        for (const auto index : indices) materials.push_back(index < IndexedMaterials.size() ? IndexedMaterials[index] : state::Null);
        if (materials.empty()) {
            if (const auto *assignment = R.try_get<const MeshMaterialAssignment>(mesh_entity)) materials.push_back(assignment->Material);
        }
        return materials;
    }

    std::vector<std::vector<int32_t>> SubsetFaces(uint32_t store_id, size_t count) const {
        const auto &meshes = R.Resources.get<const MeshStore>();
        const auto &record = meshes.Get(store_id);
        const Mesh mesh{meshes, store_id};
        const auto primitives = meshes.FacePrimitives(store_id);
        std::vector<std::vector<int32_t>> faces(count);
        if (const PointView shape{meshes.Arenas().PointData.Get(record.PointData)}) {
            const auto slots = meshes.VertexPrimitives(store_id);
            const bool curves = shape->Basis != PointBasis::Points;
            for (uint32_t i = 0; i < (curves ? shape->Curves : shape->Controls); ++i) {
                const uint32_t p = slots.GetOr(curves ? shape.Strands()[i].First : i);
                if (p && p < faces.size()) faces[p].push_back(int32_t(i));
            }
            return faces;
        }
        int32_t f = 0;
        for (const auto face : mesh.faces()) {
            const uint32_t p = primitives.GetOr(*face);
            if ((p || PreviewSize) && p < faces.size()) faces[p].push_back(f);
            ++f;
        }
        return faces;
    }

    void WriteSubsets(PrimSpec prim, const std::string &path, state::Entity mesh_entity, uint32_t store_id) {
        const auto materials = MaterialsOf(mesh_entity, store_id);
        if (materials.empty()) return;
        WriteSidedness(prim, materials.front());
        if (!VariantBound(mesh_entity, 0)) BindMaterial(prim, materials.front(), mesh_entity);
        if (materials.size() == 1u) return;
        const auto faces = SubsetFaces(store_id, materials.size());
        const bool animated = Timed.contains(mesh_entity);
        // Some readers use only material subsets once any exist. Include faces inheriting the mesh binding.
        const auto shape = R.Resources.get<const MeshStore>().Points(store_id);
        const bool partition = PreviewSize && !shape;
        PutToken(prim, "subsetFamily:materialBind:familyType", partition ? "partition" : "nonOverlapping");
        for (uint32_t p = partition ? 0u : 1u; p < materials.size(); ++p) {
            if (faces[p].empty() && !animated) continue;
            const auto subset_path = UniquePath(path, SubsetName(mesh_entity, p));
            const auto subset = DefinePrim(S, subset_path, "GeomSubset");
            PutToken(subset, "elementType", !shape ? "face" : shape->Basis == PointBasis::Points ? "point" :
                                                                                                   "curve");
            PutToken(subset, "familyName", "materialBind");
            if (animated) AnimatedSubsets[mesh_entity].emplace_back(subset, p);
            PutArray(subset, "indices", "int[]", std::span<const int32_t>{faces[p]});
            if (!p) {
                PutCustom(subset, "inheritsMeshMaterial", "bool", true);
                continue;
            }
            if (!VariantBound(mesh_entity, p)) BindMaterial(subset, materials[p], mesh_entity, p);
            // Preserve differing subset sidedness separately because each gprim has one doubleSided value.
            if (DoubleSided(materials[p]) != DoubleSided(materials.front())) PutCustom(subset, "doubleSided", "bool", DoubleSided(materials[p]));
        }
    }
};

// Keep the original schedules together. Independently reducing a velocity array
// would change the brackets used to compute poses between keys.
bool Writer::WriteSourceMotion(state::Registry &r, PrimSpec destination, state::Entity node, SparseArrays &arrays, bool cage) {
    if (node == state::Null) return true;
    const auto &link = R.get<const graph::CacheLink>(node);
    const auto &p = R.get<const graph::GeometryCache>(node);
    if (p.UseSourceTime || p.Speed <= 0 || p.Interpolation != graph::CacheInterpolation::Source || !link.Edits.empty()) return true;
    auto reader = graph::OpenReader(r, link, p.Interpolation);
    if (!reader) return false;
    const auto &stage = (*reader)->Stage;
    const auto prim = PrimAt(stage, link.Prim);
    if (!prim) return false;
    // A cloud's splats are in another order than its source.
    if (IsSplatCloud(*prim)) return true;
    const Conversion c{.Scale = MetersPerUnit(stage), .ZUp = UpAxis(stage) == "Z"};
    const auto copy = [&]<class T>(std::string_view name, std::string_view output, std::string_view type, auto convert) {
        const auto input = AttributeOf(*prim, name);
        if (!input || !IsAuthored(*input)) return;
        const auto times = TimeSamples(*input);
        const auto value = GetArray<T>(*input);
        if (!value && times.empty()) return;
        const auto attr = Attr(destination, output, type);
        auto &spec = destination.Owner->Specs[attr.Index];
        spec.TypeName = type;
        if (const auto interpolation = MetadataToken(*input, "interpolation")) SetMetadata(attr, "interpolation", ScalarValue(Token{*interpolation}));
        // Native schedules can reuse arrays already spooled by the graph evaluation.
        auto previous = std::exchange(spec.Samples, {});
        auto fallback = std::exchange(spec.Default, {});
        const auto write = [&](const auto &data, Time time) {
            if (!data) {
                detail::Put(attr, Value{}, time);
                return;
            }
            WriteArray(attr, data->Elements, convert, time);
            auto &array = std::get<ArrayValue>(time ? spec.Samples.at(*time) : *spec.Default);
            const auto it = time ? previous.find(*time) : previous.end();
            arrays.Store(array, it != previous.end() ? &it->second : fallback ? &*fallback :
                                                                                nullptr);
        };
        if (value) write(value, {});
        for (const auto t : times) {
            const auto frame = link.FrameAt(p, t, CodesPerSecond);
            write(GetArray<T>(*input, t), frame);
            if (arrays.Failed) break;
        }
    };
    const bool instances = link.Slot != UINT32_MAX;
    if (!instances && !link.PointsOnly) {
        // Keep zero-sharpness entries on an unedited cage. Dropping one changes array interpolation between keys.
        if (cage) {
            for (auto name : {"creaseIndices", "creaseLengths", "cornerIndices"})
                copy.operator()<int32_t>(name, name, "int[]", [](int32_t x) { return x; });
            for (auto name : {"creaseSharpnesses", "cornerSharpnesses"})
                copy.operator()<float>(name, name, "float[]", [](float x) { return x; });
        }
        // Keep the evaluated point and face schedules together when topology changes.
        const auto counts = AttributeOf(*prim, "faceVertexCounts");
        if (counts && !TimeSamples(*counts).empty()) return !arrays.Failed;
    }
    const auto points = instances ? "positions" : "points";
    copy.operator()<Float3>(points, points, "point3f[]", [&](Float3 v) { return ToFloat3(c.Point(v)); });
    copy.operator()<Float3>("velocities", "velocities", "vector3f[]", [&](Float3 v) { return ToFloat3(c.Point(v) * p.Speed); });
    copy.operator()<Float3>("accelerations", "accelerations", "vector3f[]", [&](Float3 v) { return ToFloat3(c.Point(v) * (p.Speed * p.Speed)); });
    if (!instances && !link.PointsOnly) {
        // Winding conversion and material grouping can reorder the corners.
        if (AuthoredToken(*prim, "orientation") == "leftHanded" || std::ranges::any_of(Children(*prim), [](auto child) { return IsSchema(child, "GeomSubset"); })) return !arrays.Failed;
        const auto copy_indices = [&](std::string name) {
            copy.operator()<int32_t>(name, name, "int[]", [](int32_t x) { return x; });
        };
        copy_indices("faceVertexIndices");
        for (const auto &primvar : PrimvarsOf(std::array{*prim})) {
            const auto name = "primvars:" + primvar.Name;
            const auto type = TypeName(primvar.Value);
            if (!AttributeOf(destination, name)) continue;
            if (type == "texCoord2f[]") copy.operator()<Float2>(name, name, type, [](Float2 v) { return v; });
            else if (type == "texCoord2d[]") copy.operator()<Double2>(name, name, type, [](Double2 v) { return v; });
            else continue;
            copy_indices(name + ":indices");
        }
        if (const auto normal = AttributeOf(*prim, "primvars:normals"); normal && IsAuthored(*normal)) {
            if (TypeName(*normal) == "normal3f[]") {
                copy.operator()<Float3>("primvars:normals", "primvars:normals", "normal3f[]", [&](Float3 v) { return c.Rotate(v); });
                copy_indices("primvars:normals:indices");
            }
        } else if (AttributeOf(destination, "normals")) {
            copy.operator()<Float3>("normals", "normals", "normal3f[]", [&](Float3 v) { return c.Rotate(v); });
            auto &metadata = destination.Owner->Specs[AttributeOf(destination, "normals")->Index].Metadata;
            if (const auto a = AttributeOf(*prim, "normals"); a && IsAuthored(*a) && !MetadataToken(*a, "interpolation")) metadata.erase("interpolation");
        }
    }
    if (instances) {
        copy.operator()<Float3>("angularVelocities", "angularVelocities", "vector3f[]", [&](Float3 v) { return ToFloat3(c.Direction(v) * p.Speed); });
        copy.operator()<Float3>("scales", "scales", "float3[]", [&](Float3 v) { return ToFloat3(c.ScaleFactors(v)); });
        if (UsesOrientationsf(*prim)) copy.operator()<Quatf>("orientationsf", "orientationsf", "quatf[]", [&](Quatf v) { return Quatf{c.Rotate(v.Imaginary), v.Real}; });
        else copy.operator()<Quath>("orientations", "orientationsf", "quatf[]", [&](Quath v) {
            return Quatf{c.Rotate(Float3{float(v.Imaginary[0]), float(v.Imaginary[1]), float(v.Imaginary[2])}), float(v.Real)};
        });
        copy.operator()<int32_t>("protoIndices", "protoIndices", "int[]", [](int32_t v) { return v; });
        copy.operator()<int64_t>("ids", "ids", "int64[]", [](int64_t v) { return v; });
    }
    return !arrays.Failed;
}

// Split cubic Source Time segments at extrema before finding every forward
// and reverse crossing of a source key. Tangents use seconds, as in EvaluateChannel.
void ScheduleRetime(const AnimationChannel &channel, const graph::CacheLink &link, double fps, auto &&emit) {
    const bool cubic = channel.Interp == AnimationInterpolation::CubicSpline;
    for (size_t i = 1; i < channel.Times.size(); ++i) {
        const double start = channel.Times[i - 1], duration = double(channel.Times[i]) - start;
        if (duration <= 0 || channel.Interp == AnimationInterpolation::Step) continue;
        const auto key = [&](size_t k) { return double(channel.Values()[cubic ? 3 * k + 1 : k]); };
        const double base = key(i - 1), delta = key(i) - base;
        const double c = cubic ? duration * channel.Values()[3 * i - 1] : delta;
        const double end = cubic ? duration * channel.Values()[3 * i] : delta;
        const double a = c + end - 2 * delta, b = 3 * delta - 2 * c - end;
        const auto code = [&](double u) { return link.Origin + link.Rate * (base + u * (c + u * (b + u * a))); };
        const auto frame = [&](double u) { return 1 + fps * (start + duration * u); };
        std::vector<double> split{0, 1};
        const auto add = [&](double u) {
            if (u > 0 && u < 1) {
                split.push_back(u);
                emit(frame(u), false, code(u));
            }
        };
        const double d = b * b - 3 * a * c;
        if (a != 0 && d >= 0) {
            add((-b + std::sqrt(d)) / (3 * a));
            add((-b - std::sqrt(d)) / (3 * a));
        } else if (b != 0) add(-c / (2 * b));
        std::ranges::sort(split);
        for (size_t j = 1; j < split.size(); ++j) {
            const double from = code(split[j - 1]), to = code(split[j]);
            if (from == to) continue;
            auto it = std::ranges::lower_bound(link.Times, std::min(from, to));
            for (; it != link.Times.end() && *it <= std::max(from, to); ++it) {
                double lo = split[j - 1], hi = split[j];
                for (int k = 0; k < 52; ++k) {
                    const auto mid = (lo + hi) * .5;
                    if ((code(mid) < *it) == (to > from)) lo = mid;
                    else hi = mid;
                }
                emit(frame(hi), to < from, *it);
            }
        }
    }
}

std::expected<void, std::string> Writer::WriteGeometrySamples(state::Registry &r, bool timed) {
    auto &batch = timed ? Animated : Frozen;
    if (batch.Meshes.empty() && batch.Volumes.empty() && batch.Instancers.empty()) return {};
    auto range = R.get<const TimelineRange>(state::Document);
    std::vector<state::Entity> meshes, cages, cached;
    for (const auto &[mesh, prim] : batch.Meshes) {
        meshes.push_back(mesh);
        if (Cages.contains(mesh)) cages.push_back(mesh);
    }
    for (const auto &job : batch.Instancers)
        for (auto e : job.Plan.Parts) meshes.push_back(R.get<const ObjectGeometry>(e).Entity);
    for (const auto e : batch.Volumes | std::views::keys) (CachedFields.contains(e) ? cached : meshes).push_back(e);
    if (!timed) range.EndFrame = range.StartFrame;
    std::set<double> times;
    for (int64_t f = range.StartFrame; f < range.EndFrame; ++f)
        for (uint32_t i = 0; i < SamplesPerFrame; ++i) times.insert(double(f) + double(i) / SamplesPerFrame);
    times.insert(range.EndFrame);
    std::set<state::Entity> scheduled;
    for (auto e : std::array{std::span{meshes}, std::span{cached}} | std::views::join) {
        const auto node = CacheOf(e).Node;
        if (!timed || node == state::Null) continue;
        const auto owner = graph::CacheController(R, node);
        if (!scheduled.insert(owner).second) continue;
        const auto &link = R.get<const graph::CacheLink>(owner);
        const auto &p = R.get<const graph::GeometryCache>(owner);
        // Resolving integer indices into floating-point values must not turn index switches into ramps.
        std::set<double> switches;
        if (link.Slot != UINT32_MAX && p.Interpolation != graph::CacheInterpolation::Held) {
            const auto reader = graph::OpenReader(r, link, p.Interpolation);
            if (!reader) return std::unexpected{reader.error()};
            for (const auto &pv : PrimvarsOf(PrimChain((*reader)->Stage, link.Prim))) {
                if (pv.Indices) switches.insert_range(TimeSamples(*pv.Indices) | std::views::drop(1));
            }
        }
        const auto insert = [&](double frame) {
            if (frame >= range.StartFrame && frame <= range.EndFrame) times.insert(frame);
        };
        const auto knot = [&](double frame, bool reverse, double source) {
            insert(frame);
            if (p.Interpolation == graph::CacheInterpolation::Held || reverse || switches.contains(source)) {
                const float seconds = float((frame - 1) / range.Fps);
                const double step = p.UseSourceTime ? std::max(1.e-5, std::abs(double(seconds)) * 4.e-7 * range.Fps) : 1.e-6;
                insert(frame + (reverse ? step : -step));
            }
        };
        if (p.UseSourceTime) {
            const auto channels = ChannelsOf(owner);
            ForEachSample(channels, [&](double, double code) { insert(code); });
            for (const auto *channel : channels) {
                if (channel->Target.Component == state::Key<graph::GeometryCache>()) ScheduleRetime(channel->Curve() ? animation::LinearCurve<double>(*channel, (range.EndFrame - 1.) / range.Fps) : *channel, link, range.Fps, knot);
            }
        } else if (p.Speed != 0) {
            for (const double t : link.Times)
                knot(link.FrameAt(p, t, range.Fps), p.Speed < 0, t);
        }
    }
    // Read cached fields without decoding their files.
    std::map<state::Entity, std::vector<FieldSample>> fields;
    for (const auto e : cached) {
        for (const auto frame : times) {
            auto sample = graph::FieldsAt(r, CacheOf(e).Node, frame);
            if (!sample) return std::unexpected{sample.error()};
            fields[e].push_back(SampleFields(frame, std::move(*sample), batch.Volumes.at(e).second));
        }
    }
    SparseArrays arrays;
    std::string failure;
    const auto &store = R.Resources.get<const MeshStore>();
    const auto &errors = R.Resources.get<const graph::CacheReaders>().Errors;
    const FrameReader reader{r, meshes, cages};
    for (const auto frame : meshes.empty() ? std::set<double>{} : times) {
        reader.Read(frame, [&](std::span<const uint32_t> records) {
            for (size_t i = 0; i < records.size(); ++i) {
                if (auto it = errors.find(CacheOf(meshes[i]).Node); it != errors.end()) {
                    failure = it->second;
                    return;
                }
                if (records[i] == InvalidOffset) {
                    failure = std::format("Geometry evaluation failed at frame {}", frame);
                    return;
                }
            }
            size_t cursor = 0;
            for (const auto &[e, destination] : batch.Meshes) {
                const auto sample = arrays.At(destination);
                const auto id = records[cursor++];
                const bool cage = Cages.contains(e);
                WriteMeshData(sample, e, id, cage);
                if (cage) {
                    WriteSubdivisionAttributes(sample, id);
                    const auto &plan = R.get<const graph::CookPlan>(e);
                    auto p = R.get<const graph::SubdivisionSurface>(graph::TerminalSurface(plan));
                    if (graph::ApplyCacheRules(R, plan, plan.ResultNode, p)) {
                        const auto token = [&](std::string_view name, std::string_view value) { Set(Attr(destination, name, "token"), Token{std::string{value}}, frame); };
                        token("interpolateBoundary", BoundaryTokens[uint32_t(p.Boundary)]);
                        token("faceVaryingLinearInterpolation", FaceVaryingTokens[uint32_t(p.FaceVarying)]);
                        token("triangleSubdivisionRule", TriangleSubdivisionTokens[uint32_t(p.Triangles)]);
                    }
                }
                if (const auto it = AnimatedSubsets.find(e); it != AnimatedSubsets.end()) {
                    const auto faces = SubsetFaces(id, it->second.back().second + 1u);
                    for (auto [subset, slot] : it->second) {
                        PutArray(arrays.At(subset), "indices", "int[]", std::span<const int32_t>{faces[slot]});
                    }
                }
            }
            for (auto &[destination, job, node, preserve] : batch.Instancers) {
                const auto size = job.Parts.size();
                const auto parts = records.subspan(cursor, size);
                const PointInstancer *source = nullptr;
                if (node != state::Null) {
                    const auto data = graph::ReadInstances(r, node, frame);
                    if (!data) { failure = data.error(); return; }
                    source = *data;
                }
                std::vector<InstanceRow> rows;
                std::vector<int32_t> slots;
                if (source) {
                    rows.reserve(source->Placements.size());
                    for (auto [i, original] : source->Placements | std::views::enumerate)
                        rows.push_back({original, InvalidOffset, uint32_t(i)});
                    slots.resize(source->Points.size(), -1);
                    if (slots.size() != size) preserve = false;
                }
                std::set<int64_t> used;
                int64_t next = 0;
                for (uint32_t p = 0; p < size; ++p, ++cursor) {
                    const Mesh points{store, parts[p]};
                    const PlacementTransforms poses{points};
                    if (!source) {
                        for (auto v : points.vertices()) rows.push_back({{poses[*v], int32_t(p)}, *v});
                        continue;
                    }
                    const auto slot = Caches.at(meshes[cursor]).Slot;
                    const auto keys = store.VertexAttribute<int32_t>(parts[p], graph::CacheRow);
                    if (slot >= slots.size() || (points.VertexCount() && keys.Values.empty())) {
                        Unmapped.insert(job.Parts[p]);
                        failure = "Point edits removed the placement row mapping";
                        return;
                    }
                    slots[slot] = int32_t(p);
                    const auto &visible = source->Points[slot].Rows;
                    // Mark visible rows as removed until claimed. Masked rows retain their original order.
                    for (auto i : visible) rows[i].Slot = -1;
                    if (slot != p || visible.size() != points.VertexCount()) preserve = false;
                    for (auto v : points.vertices()) {
                        const auto pose = poses[*v];
                        const auto key = uint32_t(keys[*v]) - 1u;
                        if (key >= visible.size() || rows[visible[key]].Slot >= 0) {
                            if (used.empty()) {
                                used.insert_range(source->Placements | std::views::transform(&InstanceRow::Id));
                                used.insert_range(source->Invisible);
                                used.insert_range(source->Inactive);
                            }
                            while (used.contains(next)) ++next;
                            rows.push_back({{pose, int32_t(slot), next++}, *v});
                            preserve = false;
                            continue;
                        }
                        auto &row = rows[visible[key]];
                        if (row.Pose.P != pose.P || row.Pose.S != pose.S || std::abs(Dot(row.Pose.R, pose.R)) < 1.f - 1e-6f) preserve = false;
                        row.Slot = int32_t(slot);
                        row.Pose = pose;
                        row.Point = *v;
                    }
                }
                if (source) {
                    for (auto &row : rows) row.Slot = uint32_t(row.Slot) < slots.size() ? slots[row.Slot] : -1;
                    std::erase_if(rows, [](const InstanceRow &row) { return row.Slot < 0; });
                }
                if (!preserve && !ClipGeometry.empty()) ClipGeometry[job.Path] = false;
                WritePlacements(timed ? arrays.At(destination) : destination, rows, parts, source);
            }
            for (; cursor < records.size(); ++cursor) fields[meshes[cursor]].push_back(SampleFields(frame, store.Get(records[cursor]).Grids, batch.Volumes.at(meshes[cursor]).second));
            arrays.FinishFrame(frame); });
        if (arrays.Failed) return std::unexpected{"Unable to spool animated USD arrays. Check temporary disk space."};
        if (!failure.empty()) return std::unexpected{failure};
    }
    for (const auto &[e, destination] : batch.Volumes) WriteFields(destination.first, destination.second, e, fields.at(e));
    if (!timed) return {};
    for (const auto &[mesh, prim] : batch.Meshes) {
        const auto node = CacheOf(mesh).Node;
        if (node == state::Null) continue;
        // A native subdivision surface exports its input cage, so the cache can still supply the original keys.
        const auto &plan = R.get<const graph::CookPlan>(mesh);
        const bool cage = Cages.contains(mesh);
        const auto output = cage ? graph::SurfaceInput(plan) : plan.ResultNode;
        if (output != graph::NoNode && plan.Nodes[output].Entity == node && !WriteSourceMotion(r, prim, node, arrays, cage)) return std::unexpected{"Cannot export source motion"};
    }
    for (const auto &[prim, job, node, preserve] : batch.Instancers) {
        if (preserve && !WriteSourceMotion(r, prim, node, arrays)) return std::unexpected{"Cannot export instancer motion"};
    }
    return {};
}

std::expected<std::vector<std::string>, std::string> Save(const std::filesystem::path &path, state::Registry &r, uint32_t preview_size, const SurfaceInputs &cages, uint32_t samples_per_frame, std::span<const StrikeTrack> performance, std::set<state::Entity> &unmapped) {
    const bool package = path.extension() == ".usdz";
    std::optional<File::TemporaryDirectory> staging;
    if (package && staging.emplace(std::filesystem::temp_directory_path()).Path.empty()) return std::unexpected{"Cannot create USDZ staging directory"};
    const auto dir = package ? staging->Path : path.parent_path();
    Layer stage;
    Writer w{.R = r, .Mutable = r, .S = stage, .Performance = performance, .Dir = dir.empty() ? std::filesystem::path{"."} : dir, .Destination = path, .Package = package, .PreviewSize = preview_size, .IndexedMaterials = MaterialsByIndex(r), .Order = SceneOrder(r), .Cages = cages, .Unmapped = unmapped};
    for (const auto [e, light, geometry] : r.view<const SceneLight, const ObjectGeometry>().each())
        if (light.Type == LightType::Mesh) w.EmittingMeshes.insert(geometry.Entity);
    for (const auto [e, image] : r.view<const Image>().each())
        if (!image.Tile) w.Images.ByFile.try_emplace(ImageFile(r, e), e);
    for (const auto part : unmapped) w.Problem(std::format("Baked placements for {} because its point edits removed source row keys", GetName(r, part)));
    const auto root = Root(stage);
    const auto range = r.get<const TimelineRange>(state::Document);
    w.Timed.insert_range(TimeDependentMeshes(r));
    // Frozen instancers still need their complete source rows, including masks and IDs.
    for (const auto [mesh, reads, plan] : r.view<const graph::TimeReads, const graph::CookPlan>().each()) {
        for (const auto node : graph::CacheNodes(reads, plan)) {
            if (!r.all_of<graph::CacheLink>(node)) continue;
            const auto &link = r.get<const graph::CacheLink>(node);
            if (auto status = graph::CheckCache(r, link); !status) return std::unexpected{std::format("{}: {}", link.Prim, status.error())};
            w.Caches.try_emplace(mesh, node, link.Slot);
            if (link.Slot != UINT32_MAX || plan.ResultNode == graph::NoNode || plan.Nodes[plan.ResultNode].Entity != node) continue;
            if (const auto &record = r.Resources.get<const MeshStore>().Get(*DrawnStoreId(r, mesh)); record.Vertices.Count && record.Grids.empty()) continue;
            if (auto fields = graph::FieldsAt(r, node, r.get<const TimelinePlayback>(state::Document).CurrentFrame); fields && !fields->empty()) w.CachedFields.emplace(mesh, std::move(*fields));
        }
    }
    w.SamplesPerFrame = std::max(1u, samples_per_frame);
    w.StartCode = 1;
    w.CodesPerSecond = range.Fps;
    if (const auto *animations = r.try_get<const Animations>(state::Document); animations && !animations->Names.empty()) w.ActiveAnimation = animations->Active;
    if (const auto *animations = r.try_get<const Animations>(state::Document); animations && animations->Names.size() > 1u) w.Problem("Animations other than the active one are left out");
    if (r.view<const ::Scene>().size() > 1u) w.Problem("Scenes other than the active one are left out");
    if (std::ranges::any_of(r.view<const GltfNode>(state::Documents), [&](state::Entity e) { return !r.any_of<ObjectKind, BoneIndex>(e); })) w.Problem("glTF nodes outside every scene are left out");
    SetMetadata(root, "upAxis", ScalarValue(Token{"Y"}));
    // Use frame numbers as time codes and the timeline as stage range.
    for (const auto &[key, value] : std::initializer_list<std::pair<std::string_view, double>>{{"metersPerUnit", 1}, {"kilogramsPerUnit", 1}, {"timeCodesPerSecond", range.Fps}, {"framesPerSecond", range.Fps}, {"startTimeCode", double(range.StartFrame)}, {"endTimeCode", double(range.EndFrame)}}) SetMetadata(root, key, ScalarValue(value));
    const auto scene = FrameScene(r);
    std::vector<state::Entity> roots;
    for (const auto e : ::Children{&r, state::Null}) {
        if (InScene(r, e, scene) && !w.Skipped(e)) roots.push_back(e);
    }
    w.FindPhysicsFrames();
    // Include the materials that every variant binds to meshes with colors.
    for (const auto [e, evaluated] : r.view<const EvaluatedMesh>().each()) {
        const auto &meshes = r.Resources.get<const MeshStore>();
        const auto shape = meshes.Points(evaluated.StoreId);
        const bool named = std::ranges::any_of(std::array{ColorName, OpacityName}, [&](auto name) { return meshes.FindAttribute(evaluated.StoreId, name) != InvalidOffset; });
        if (!named && !(shape && (shape->Color.Offset || shape->Opacity.Offset))) continue;
        w.ColoredMaterials.insert_range(w.MaterialsOf(e, evaluated.StoreId));
        if (const auto *mappings = r.try_get<const MaterialVariantMappings>(e)) {
            for (const auto &primitive : mappings->Mappings) w.ColoredMaterials.insert_range(primitive | std::views::filter([](const auto &m) { return m.has_value(); }) | std::views::transform([](const auto &m) { return *m; }));
        }
    }
    std::erase_if(roots, [&](state::Entity e) { return w.PhysicsFrames.contains(e); });
    for (const auto e : roots) w.Plan(e, "");
    w.PlanPrototypes();
    w.PlanGeometrySources();
    // Preserve sibling order while defining skeletons before bound meshes.
    // Define prototypes after scene objects because import encounters them through instances.
    std::vector<const Writer::Job *> ordered;
    for (const auto &job : w.Jobs) ordered.push_back(&job);
    std::ranges::stable_sort(ordered, {}, [&](const Writer::Job *job) { return !InScene(r, job->Entity, scene); });
    std::vector<const Writer::Job *> skinned;
    for (const auto *job : ordered) {
        DefinePrim(stage, job->Path, "");
        if (job->Geometry != job->Path) {
            DefinePrim(stage, job->Geometry, "");
        }
        if (r.all_of<ArmatureModifier>(job->Entity)) skinned.push_back(job);
        else w.Write(*job);
    }
    for (const auto *job : skinned) w.Write(*job);
    // Later passes use the copy planned last.
    for (uint32_t copy = 0; copy <= w.Copies; ++copy) w.Enter(copy);
    for (const auto &[mesh, path] : w.PointPrototypePaths) {
        if (r.all_of<graph::SubgraphItems>(mesh)) continue;
        const auto shape = w.EmittingMeshes.contains(mesh) ? std::nullopt : ShapeOf(r, mesh);
        const auto type = shape ? std::string{shape->Type} : w.GeometryType(mesh);
        w.WriteGeometry(DefinePrim(stage, path, type), path, type, mesh, shape);
    }
    for (bool timed : {false, true})
        if (auto result = w.WriteGeometrySamples(r, timed); !result) return std::unexpected{result.error()};
    // Native prototype classes import only through references.
    if (!w.PrototypePaths.empty()) SetSpecifier(*PrimAt(stage, "/Prototypes"), UsdSpecifierClass);
    for (const auto &[subgraph, prototype] : w.PrototypePaths) SetSpecifier(*PrimAt(stage, prototype), UsdSpecifierClass);
    w.WriteDome(scene);
    w.WritePhysics(scene);
    w.WriteAudio();
    w.WriteShapeWeights();
    w.WriteVariants();
    w.WriteObjectMaterialVariants();
    for (const auto &[path, sets] : w.MaterialVariantSets) {
        if (!sets.empty()) SetArray(w.Custom(*PrimAt(stage, path), "materialVariantSets", "token[]"), std::span<const Token>{sets});
    }
    w.WriteMaterials();
    if (!w.Error.empty()) return std::unexpected{w.Error};
    if (preview_size) w.WritePreviews(r);
    w.WriteOutputs();
    w.WriteKept();
    w.WriteCollections();
    for (const auto &[owner, clips] : r.view<const ValueClips>().each())
        if (const auto path = w.Paths.find(owner); path != w.Paths.end())
            if (auto site = PrimAt(stage, path->second)) w.WriteClips(*site, clips, path->second, true);
    if (const auto result = w.WriteSourceVariants(); !result) return std::unexpected{result.error()};
    // An image that the stage reads has an asset path, a sequence or written tiles.
    std::vector<state::Entity> unread;
    AppendDocumentImages(r, unread, true);
    std::erase_if(unread, [&](state::Entity e) {
        const auto file = ImageFile(r, e);
        return w.Files.contains(file) || w.Sequences.contains(file) || w.Images.Patterns.contains(e);
    });
    std::ranges::sort(unread);
    if (roots.empty() && !unread.empty()) w.Problem("Images are left out of a stage without objects");
    if (!roots.empty()) {
        // A scene root can also appear in a prototype planned later.
        const auto &root_path = w.Jobs.front().Path;
        SetMetadata(root, "defaultPrim", ScalarValue(Token{root_path.substr(1u)}));
        // Preserve scene and active animation names on the default prim.
        const auto default_prim = *PrimAt(stage, root_path);
        if (const auto *name = r.try_get<const Name>(scene)) w.PutCustom(default_prim, "scene", "string", name->Value);
        if (const auto *animations = r.try_get<const Animations>(state::Document); animations && animations->Active < animations->Names.size()) w.PutCustom(default_prim, "animation", "string", animations->Names[animations->Active]);
        // Images that nothing in the stage reads stay with the default prim.
        for (uint32_t i = 0; i < unread.size(); ++i) {
            auto written = r.all_of<Udim>(unread[i]) ? w.Images.WriteTiles(r, unread[i]) : std::expected<std::string, std::string>{ImageFile(r, unread[i])};
            if (!written) return std::unexpected{written.error()};
            const auto file = std::move(*written);
            const auto prefix = std::format("image{}:", i);
            w.PutCustom(default_prim, prefix + "file", "asset", AssetPath{w.AssetOf(file), ""});
            w.PutHeldImage(default_prim, file, prefix);
        }
    }
    if (!w.Error.empty()) return std::unexpected{w.Error};
    if (const auto *review = r.Resources.find<const ExportReview>(); review && !w.Problems.empty() && std::filesystem::exists(path) && !review->Confirm(path, w.Problems))
        return std::vector<std::string>{};
    if (!package) {
        if (!Export(stage, path)) return std::unexpected{std::format("The stage is not written to {}", path.string())};
        w.Images.Created.clear();
        return std::move(w.Problems);
    }
    const auto files = w.Images.Created | std::views::filter([&](const auto &file) {
                           const auto found = w.IdentifierOnly.find(std::format("./{}", file.filename().string()));
                           return found == w.IdentifierOnly.end() || !found->second;
                       }) |
        std::ranges::to<std::vector>();
    const bool written = Export(stage, path, files);
    if (!written) return std::unexpected{std::format("The package is not written to {}", path.string())};
    return std::move(w.Problems);
}
} // namespace

std::string ObjectPrimType(const state::Registry &r, state::Entity object) {
    const auto kind = r.get<const ObjectKind>(object).Value;
    if (kind == ObjectType::Camera) return "Camera";
    if (kind == ObjectType::Light) {
        const auto *light = r.try_get<const SceneLight>(object);
        if (!light || light->Type == LightType::Mesh) return "Mesh";
        if (light->Type == LightType::Dome && VersionedDome(*light)) return "DomeLight_1";
        return std::string{LightTypes[uint32_t(light->Type)]};
    }
    if (kind != ObjectType::Mesh) return "Xform";
    const auto *geometry = r.try_get<const ObjectGeometry>(object);
    if (!geometry) return "Mesh";
    const auto mesh = geometry->Entity;
    if (!r.all_of<SceneLight>(object))
        if (const auto shape = ShapeOf(r, mesh)) return std::string{shape->Type};
    const auto id = DrawnStoreId(r, mesh);
    if (!id) return "Mesh";
    const auto &store = r.Resources.get<const MeshStore>();
    if (!store.Get(*id).Grids.empty()) return "Volume";
    return MeshPrimType(store, *id, false);
}

std::expected<std::vector<std::string>, std::string> SaveStage(const std::filesystem::path &path, state::Registry &r, uint32_t samples_per_frame, uint32_t preview_size) {
    const profile::CpuScope scope{"SaveStage"};
    for (const auto [node, link] : r.view<const graph::CacheLink>().each()) {
        std::error_code ec;
        for (const auto &[asset, hash] : link.Revision)
            if (std::filesystem::equivalent(path, project::ResolveAsset(r, asset), ec)) return std::unexpected{"This file supplies live geometry. Save to another file or make the geometry static."};
    }
    std::expected<std::vector<std::string>, std::string> saved;
    const auto performance = SamplePerformance(r, std::max(1u, samples_per_frame));
    ReadSurfaceInputs(r, [&](SurfaceInputs cages) {
        const auto &store = r.Resources.get<const MeshStore>();
        std::erase_if(cages, [&](const auto &entry) {
            const auto [mesh, id] = entry;
            const auto *record = store.TryGet(id);
            return !record || (r.get<const graph::SubdivisionSurface>(graph::TerminalSurface(r, mesh)).Scheme == SubdivisionScheme::Loop && record->TriangleData.Count != Mesh{store, id}.FaceCount());
        });
        std::set<state::Entity> unmapped;
        for (;;) {
            const auto before = unmapped.size();
            saved = Save(path, r, preview_size, cages, samples_per_frame, performance, unmapped);
            if (saved || unmapped.size() == before) break;
        }
    });
    return saved;
}
} // namespace usd
