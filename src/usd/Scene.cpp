#include "usd/Scene.h"
#include "mesh/EdgeKey.h"
#include "mesh/PointGeometry.h"
#include "render/ObjectGeometry.h"
#include "usd/CameraFields.h"
#include "usd/LightFields.h"
#include "usd/ShapeFields.h"
#include "usd/TransformOps.h"

#include "Parallel.h"
#include "TransformMath.h"
#include "gpu/SphericalHarmonics.h"
#include "materialx/Library.h"

namespace usd {
namespace {
template<typename T> T Read(Prim prim, std::string_view name, T fallback, Time time = {}) { return Get<T>(prim, name, time).value_or(fallback); }
template<class T> std::optional<T> ReadValue(Attribute attr, Time time = {}) {
    auto v = Get<T>(attr, time);
    if constexpr (std::same_as<T, double>)
        if (!v) v = Get<float>(attr, time);
    return v;
}

using ArrayValues = std::variant<Array<float>, Array<Float2>, Array<Float3>, Array<Float4>, Array<double>, Array<Double2>, Array<Double3>, Array<Double4>, Array<Half>, Array<Half2>, Array<Half3>, Array<Half4>, Array<int32_t>, Array<bool>, Array<uint8_t>, Array<uint32_t>>;
struct FetchedValues {
    std::optional<ArrayValues> Elements;
    std::vector<double> Single;
    uint32_t Components{1};
    AttributeType Type{AttributeType::Float};

    size_t Count() const {
        return Elements ? std::visit([](const auto &a) { return a.Elements.size(); }, *Elements) : 1u;
    }
    double At(size_t i, uint32_t c) const {
        if (!Elements) return Single[c];
        return std::visit(
            [&](const auto &a) -> double {
                using E = std::remove_cvref_t<decltype(a.Elements[0])>;
                if constexpr (std::is_arithmetic_v<E> || std::is_same_v<E, Half>) return double(a.Elements[i]);
                else return double(a.Elements[i][c]);
            },
            *Elements
        );
    }
};
template<typename T> constexpr uint32_t ComponentsOf = 1;
template<typename T, size_t N> constexpr uint32_t ComponentsOf<std::array<T, N>> = N;

std::optional<FetchedValues> Fetch(Attribute attribute, Time time = {}) {
    const auto type = TypeOf(attribute);
    std::optional<FetchedValues> fetched;
    const auto take = [&]<typename T>() {
        FetchedValues values{.Components = ComponentsOf<T>, .Type = std::is_same_v<T, bool> ? AttributeType::Bool : std::is_integral_v<T> ? AttributeType::Int :
                                                                                                                                            AttributeType::Float};
        if (type.IsArray) {
            auto array = GetArray<T>(attribute, time);
            if (!array) return;
            values.Elements.emplace(std::move(*array));
        } else {
            const auto value = Get<T>(attribute, time);
            if (!value) return;
            if constexpr (ComponentsOf<T> == 1) values.Single = {double(*value)};
            else
                for (const auto component : *value) values.Single.push_back(double(component));
        }
        fetched = std::move(values);
    };
    [&]<typename... T>(std::type_identity<std::variant<Array<T>...>>) { ((type.Type == StorageOf<T> ? take.template operator()<T>() : void()), ...); }(std::type_identity<ArrayValues>{});
    return fetched;
}

enum class Interpolation : uint8_t {
    Constant,
    Uniform,
    Vertex,
    FaceVarying,
};
Interpolation InterpolationOf(std::string_view token) {
    if (token == "uniform") return Interpolation::Uniform;
    if (token == "vertex" || token == "varying") return Interpolation::Vertex;
    if (token == "faceVarying") return Interpolation::FaceVarying;
    return Interpolation::Constant;
}

struct FetchedPrimvar {
    std::string Name;
    bool TexcoordRole{false};
    Interpolation Interpolation;
    uint32_t ElementSize;
    FetchedValues Values;
    std::optional<Array<int32_t>> Indices;
    bool Varying{};
};

std::optional<FetchedPrimvar> FetchPrimvar(const Primvar &primvar, Time time = {}) {
    auto values = Fetch(primvar.Value, time);
    if (!values) return {};
    FetchedPrimvar fetched{.Name = primvar.Name, .TexcoordRole = TypeName(primvar.Value).starts_with("texCoord"), .Interpolation = InterpolationOf(primvar.Interpolation), .ElementSize = std::max(primvar.ElementSize, 1u), .Values = std::move(*values)};
    fetched.Varying = primvar.Interpolation == "varying";
    if (primvar.Indices) fetched.Indices = GetArray<int32_t>(*primvar.Indices, time);
    return fetched;
}

double Exact(const FetchedPrimvar &p, size_t v, uint32_t f) { return p.Values.At(v + f / p.Values.Components, f % p.Values.Components); }
float Component(const FetchedPrimvar &p, size_t v, uint32_t f) { return float(Exact(p, v, f)); }

bool ValidElements(const FetchedPrimvar &p, size_t required) {
    const auto count = p.Values.Count() / p.ElementSize;
    if (!p.Indices) return count >= required && p.Values.Count() % p.ElementSize == 0;
    const auto indices = p.Indices->Elements;
    return indices.size() >= required && std::ranges::all_of(indices.first(required), [count](int32_t i) { return i >= 0 && size_t(i) < count; });
}

uint32_t NumericWord(AttributeType type, double value) {
    if (type == AttributeType::Int) return uint32_t(int64_t(value));
    if (type == AttributeType::Bool) return uint32_t(value != 0);
    return std::bit_cast<uint32_t>(float(value));
}

CustomAttribute NumericAttribute(const FetchedPrimvar &p, uint32_t count, size_t width, AttributeDomain domain, auto expand) {
    const auto n = p.Values.Components * p.ElementSize;
    const auto type = p.Values.Type == AttributeType::Float ? AttributeTypes[width - 1] : p.Values.Type;
    CustomAttribute attribute{.Name = AttributeNameOf(p.Name), .Type = type, .Words = std::vector<uint32_t>(size_t(count) * n), .Domain = domain};
    expand([&](uint32_t e, size_t v) {
        for (uint32_t c = 0; c < n; ++c) attribute.Words[size_t(e) * n + c] = NumericWord(type, Exact(p, v, c));
    });
    return attribute;
}

// A shared primvar contributes its entire value, even for indexed scalar arrays.
// Other point-instancer primvars contribute one elementSize group per source row.
std::optional<CustomAttribute> PointAttribute(const FetchedPrimvar &p, uint32_t rows) {
    const bool shared = p.Interpolation == Interpolation::Uniform || p.Interpolation == Interpolation::Constant;
    const auto groups = shared ? (p.Indices ? p.Indices->Elements.size() : p.Values.Count() / p.ElementSize) : rows;
    const auto width = size_t(p.Values.Components) * p.ElementSize * (shared ? groups : 1u);
    if (p.Name.empty() || p.Name.size() >= sizeof(AttributeName) || !width || width > 4 || (p.Values.Type != AttributeType::Float && width != 1) || !ValidElements(p, groups)) return {};
    auto attribute = NumericAttribute(p, uint32_t(groups), width, AttributeDomain::Vertex, [&](auto write) {
        for (uint32_t i = 0; i < groups; ++i) write(i, size_t(p.Indices ? p.Indices->Elements[i] : i) * p.ElementSize);
    });
    attribute.Interpolation = shared ? SurfaceInterpolation::Constant : p.Varying ? SurfaceInterpolation::Varying :
                                                                                    SurfaceInterpolation::Vertex;
    return attribute;
}

// Fetch geometry arrays on the stage thread for worker conversion.
struct Bracket {
    double Lower, Upper;
    bool operator==(const Bracket &) const = default;
};
std::optional<Bracket> Brackets(Prim prim, std::string_view name, Time time) {
    const auto attr = AttributeOf(prim, name);
    if (!time || !attr) return {};
    Bracket range{};
    if (!Brackets(*attr, *time, range.Lower, range.Upper)) return {};
    return range;
}

struct Motion {
    std::optional<Array<Float3>> Velocity, Acceleration;
    float Seconds{};
    vec3 Point(const Conversion &c, const Float3 &p, size_t i) const {
        auto value = c.Point(p);
        if (Velocity) {
            auto v = c.Point(Velocity->Elements[i]);
            if (Acceleration) v += c.Point(Acceleration->Elements[i]) * (.5f * Seconds);
            value += v * Seconds;
        }
        return value;
    }
};
// UsdGeom motion is evaluated from aligned lower samples, separately from ordinary attribute resolution.
Motion MotionAt(Prim prim, std::string_view property, Time time, size_t count, bool angular = false) {
    const auto velocity = angular ? "angularVelocities" : "velocities";
    if (!time || !count || !AttributeOf(prim, velocity)) return {};
    const auto range = Brackets(prim, property, time);
    if (!range || range != Brackets(prim, velocity, time)) return {};
    auto v = GetArray<Float3>(prim, velocity, range->Lower);
    if (!v || v->Elements.size() != count) return {};
    Motion motion{.Velocity = std::move(v), .Seconds = float((*time - range->Lower) / TimeCodesPerSecond(*prim.Owner))};
    if (!angular && range == Brackets(prim, "accelerations", time)) {
        auto a = GetArray<Float3>(prim, "accelerations", range->Lower);
        if (a && a->Elements.size() == count) motion.Acceleration = std::move(a);
    }
    return motion;
}

// Both the fast position refresh and a full mesh read use the same motion bracket.
std::optional<Array<Float3>> MeshPoints(Prim prim, Time &time, bool motion, Time base, Motion &movement) {
    auto points = GetArray<Float3>(prim, "points", time);
    if (!motion || !time || !points) return points;
    const auto anchor = base.value_or(*time);
    const auto count = points->Elements.size();
    movement = MotionAt(prim, "points", anchor, count);
    if (!movement.Velocity) return points;
    movement.Seconds += float((*time - anchor) / TimeCodesPerSecond(*prim.Owner));
    time = anchor;
    auto lower = GetArray<Float3>(prim, "points", Brackets(prim, "points", anchor)->Lower);
    if (!lower || lower->Elements.size() != count) return {};
    return lower;
}

GeometrySamples SamplesOf(Prim prim, std::span<const Primvar> primvars, bool subdivision = false) {
    GeometrySamples result;
    const auto add = [&](std::optional<Attribute> attr, bool points = false, bool widths = false) {
        if (!attr) return;
        auto times = TimeSamples(*attr);
        if (times.empty()) return;
        result.Times.append_range(times);
        result.PointsOnly &= points;
        result.WidthsOnly &= widths;
        const bool fromClips = !ClipProperty(*attr).empty();
        result.ClipsOnly &= fromClips;
        result.HasClips |= fromClips;
    };
    for (const auto &name : PropertyNames(prim)) {
        static constexpr std::string_view streams[]{"points", "curveVertexCounts", "tangents", "widths", "faceVertexCounts", "faceVertexIndices", "normals", "interpolateBoundary", "faceVaryingLinearInterpolation", "triangleSubdivisionRule", "holeIndices", "creaseIndices", "creaseLengths", "creaseSharpnesses", "cornerIndices", "cornerSharpnesses", "velocities", "accelerations", "positions", "orientations", "orientationsf", "scales", "angularVelocities", "ids", "protoIndices", "invisibleIds"};
        // Subdivision derives its normals from the surface. Authored normals
        // cannot require a new cage or a full attribute sample.
        if (subdivision && name == "normals") continue;
        if (!std::ranges::contains(streams, name) && !std::ranges::contains(SplatNames, name) && !name.starts_with("mesheditor:")) continue;
        add(AttributeOf(prim, name), name == "points" || name == "velocities" || name == "accelerations", name == "widths");
    }
    for (const auto &pv : primvars) {
        if (subdivision && pv.Name == "normals") continue;
        if (pv.Name == "widths") result.WidthsOnly = false;
        add(pv.Value);
        add(pv.Indices);
    }
    for (const auto child : Children(prim))
        if (IsSchema(child, "GeomSubset")) add(AttributeOf(child, "indices"));
    std::ranges::sort(result.Times);
    result.Times.erase(std::unique(result.Times.begin(), result.Times.end()), result.Times.end());
    return result;
}

// A particle field holds each array in float or in half.
template<typename Full, typename Reduced> using Precise = std::variant<Array<Full>, Array<Reduced>>;
size_t SizeOf(const auto &values) {
    return std::visit([](const auto &array) { return array.Elements.size(); }, values);
}
// Prefer a float array with values to a half array, as OpenUSD does.
template<typename Full, typename Reduced> std::optional<Precise<Full, Reduced>> PreciseArray(Prim prim, const std::string &name, Time time) {
    auto full = GetArray<Full>(prim, name, time);
    if (!full || full->Elements.empty())
        if (auto reduced = GetArray<Reduced>(prim, name + "h", time)) return std::move(*reduced);
    if (!full) return {};
    return std::move(*full);
}

struct MeshJob {
    uint32_t Mesh;
    Array<Float3> Points;
    std::optional<SplatSource> Splats{};
    Motion Movement{};
    std::optional<Array<int32_t>> Counts, Indices;
    bool LeftHanded{false};
    PointBasis Basis{};
    CurveWrap Wrap{};
    std::optional<FetchedPrimvar> Normals, Widths;
    std::optional<Array<int64_t>> Ids;
    std::optional<Array<Float3>> Tangents;
    std::vector<FetchedPrimvar> Primvars;
    std::optional<Array<int32_t>> CreaseIndices, CreaseLengths, CornerIndices, Holes;
    std::optional<Array<float>> CreaseSharpness, CornerSharpness;
    std::optional<Array<int32_t>> FlatFaces, SharpEdges; // Flat faces and corners with sharp incoming edges
    std::optional<Array<Float2>> NormalOffsets;
    bool AuthoredNormals{true};
    std::vector<Token> EdgePrimvars; // Face-varying primvars indexed by incoming edge
    std::optional<Array<int32_t>> LooseEdges; // Vertex pairs for loose edges
    std::vector<std::pair<std::string, FetchedValues>> LooseEdgeValues;
    std::vector<std::pair<uint32_t, Array<int32_t>>> SubsetFaces;
    // Convert each subset to a Bool attribute on its element domain.
    struct ElementSet {
        std::string Name;
        AttributeDomain Domain;
        Array<int32_t> Indices; // Faces or points, or point pairs for edges
    };
    std::vector<ElementSet> ElementSets;
    bool DisplayVaries{false}; // An unbound gprim keeps its display primvars because one of them varies.
};

// Append Cylinder_1 and Capsule_1 after ShapeType values.

struct Reader {
    const Stage &S;
    Conversion C;
    Scene Out;
    std::vector<MeshJob> Jobs;
    struct GeometryRead {
        uint32_t Index;
        std::vector<Prim> Chain;
    };
    // Weight repair depends on which joint slots exist, independent of their order in the skeleton.
    using JointSlots = std::pair<size_t, std::vector<uint32_t>>; // Count and missing slots
    std::map<std::string_view, JointSlots> SlotsByPath;
    std::map<std::pair<std::string, JointSlots>, std::vector<GeometryRead>> MeshBySource;
    std::map<std::string, std::vector<GeometryRead>, std::less<>> ShapeBySource;
    std::map<std::string, std::pair<uint32_t, uint32_t>, std::less<>> Gprims;
    std::map<std::string, uint32_t, std::less<>> PrototypeByPath;
    std::map<std::string, uint32_t, std::less<>> ProblemCounts;
    std::vector<Prim> Chain;
    std::unordered_map<int32_t, std::vector<std::string>> Names; // Property names by prim index.
    StageTime Timing;
    Time Sample{}, Base{};
    bool UseMotion{true};
    // Expand instances under or containing a SkelRoot at instance paths for skinning.
    std::vector<SkeletonBinding> Bindings;
    uint32_t SkelRootDepth{0};
    std::set<std::string> Fields; // Prims that volumes read
    std::vector<std::string> FieldPrims;
    std::vector<std::pair<std::string, std::string>> Proxies; // Prototype and instance paths, innermost last
    std::map<std::string, bool, std::less<>> HoldsSkelRoot;
    std::vector<PhysicsPrim> PhysicsPrims;
    std::vector<SoundPrim> SoundPrims;
    std::vector<VariantPrim> VariantPrims;
    std::vector<std::array<std::string, 3>> SkeletalPrims;
    std::string Root;
    bool Reached{false};

    void Problem(std::string text) {
        ++ProblemCounts[std::move(text)];
    }

    // Inherit the nearest model:drawMode.
    // Below groups, apply nondefault modes when model:applyDrawMode is true or unspecified on components.
    std::optional<std::string> AppliedDrawMode(Prim prim) const {
        const auto groups = [](Prim p) {
            const auto kind = MetadataToken(p, "kind");
            return kind == "group" || kind == "assembly";
        };
        const auto kind = MetadataToken(prim, "kind").value_or("");
        if (!(kind == "component" || kind == "model" || groups(prim)) || !std::ranges::all_of(Chain, groups)) return {};
        auto mode = AuthoredToken(prim, "model:drawMode");
        for (auto it = Chain.rbegin(); it != Chain.rend() && (!mode || *mode == "inherited"); ++it) mode = AuthoredToken(*it, "model:drawMode");
        if (!mode || *mode == "inherited" || *mode == "default") return {};
        const auto apply = AttributeOf(prim, "model:applyDrawMode");
        const bool applies = apply && IsAuthored(*apply) ? Get<bool>(*apply).value_or(false) : kind == "component";
        return applies ? mode : std::nullopt;
    }

    // Return proxy paths for expanded instances.
    std::string ProxyPath(std::string path) const {
        for (const auto &[prototype, instance] : std::views::reverse(Proxies)) {
            if (path == prototype || path.starts_with(prototype + "/")) path = instance + path.substr(prototype.size());
        }
        return path;
    }
    bool ReadsAsPrims(Prim prototype) {
        if (SkelRootDepth > 0) return true;
        auto [it, inserted] = HoldsSkelRoot.try_emplace(Path(prototype));
        if (inserted) it->second = std::ranges::any_of(Descendants(prototype), [](Prim p) { return IsSchema(p, "SkelRoot"); });
        return it->second;
    }

    // Read each ordered attribute once. A paired inverse shares the same value and schedule.
    void ReadTransform(Prim prim, uint32_t index) {
        auto &node = Out.Nodes[index];
        // The parent joint counts only below the skeleton that holds it.
        const auto *skeleton = node.Parent == NoIndex ? nullptr : std::get_if<Skeleton>(&Out.Nodes[node.Parent].Content);
        if (const auto joint = skeleton ? Get<Token>(prim, "mesheditor:parentJoint") : std::nullopt) {
            const auto &joints = Out.Animation.Skeletons[skeleton->Index].Joints;
            if (const auto held = std::ranges::find(joints, joint->Text); held != joints.end()) node.ParentJoint = uint32_t(held - joints.begin());
        }
        const auto order = GetArray<Token>(prim, "xformOpOrder");
        const auto ops = order ? EffectiveOrder(*order) : std::span<const Token>{};
        node.Local.Reset = order && ops.size() != order->size();
        // Converted transforms map between two converted bases. Optics and emitters have
        // intrinsic local axes, so restore their frame and cancel it for inheriting children.
        const auto frame = C.ZUp && (TypeName(prim) == "Camera" || std::ranges::contains(LightTypes, TypeName(prim)));
        const auto *parent = C.ZUp && !node.Local.Reset && node.Parent != NoIndex ? &Out.Nodes[node.Parent] : nullptr;
        const auto *light = parent ? Out.LightOf(*parent) : nullptr;
        const bool parent_frame = parent && (std::holds_alternative<SceneCamera>(parent->Content) || (light && light->Value.Type != LightType::Mesh));
        if (ops.empty() && frame == parent_frame) return;
        TransformStack stack;
        std::vector<std::pair<std::string, size_t>> clips;
        std::vector<std::string_view> names;
        bool compact = !frame && !parent_frame && !ops.empty();
        Transform trs;
        int prior = -1;
        for (const auto &token : ops) {
            const auto name = OpProperty(token);
            // The parent bone supplies the frame that this operation holds for other readers.
            if (node.ParentJoint != NoIndex && name == "xformOp:transform:parentJoint") continue;
            const bool inv = name.size() != token.Text.size();
            if (auto seen = std::ranges::find(names, name); seen != names.end()) {
                stack.Order.push_back({uint32_t(seen - names.begin()), inv});
                compact = false;
                continue;
            }
            auto attr = AttributeOf(prim, name);
            if (!attr) {
                Problem(std::format("Missing transform operation {} on {}", name, node.Path));
                continue;
            }
            auto source = ConvertedOp::From(C, name, TypeName(*attr));
            if (!source) {
                Problem(std::format("Unsupported transform operation {} of type {} on {}", name, TypeName(*attr), node.Path));
                continue;
            }
            using enum OpKind;
            auto op = source->Op;
            op.Id = stack.NextId++;
            const auto k = op.Kind;
            const auto width = k == Matrix ? 16 : op.Width();
            if (k <= TranslateZ && C.Scale != 1) op.Precision = OpPrecision::Double;
            source->Read(C, *attr, {}, op.Default);
            AnimationChannel ch{};
            const auto times = TimeSamples(*attr);
            if (op.Default.empty()) ch.Default = DefaultOf(*attr);
            if (width == 1 && times.empty()) ch.SetCurve(ReadCurve(*attr, Timing.Start, Timing.TimeCodesPerSecond, source->Factor));
            ch.Times.reserve(times.size());
            if (!ch.Curve()) {
                if (op.Precision == OpPrecision::Double) ch.Keys.emplace<std::vector<double>>().reserve(times.size() * width);
                else ch.Values().reserve(times.size() * width);
            }
            std::vector<double> v;
            auto projective = [](const auto &a) { return a.size() == 16 && (a[3] != 0 || a[7] != 0 || a[11] != 0 || a[15] != 1); };
            op.Projective = projective(op.Default);

            for (double t : times) {
                source->Read(C, *attr, t, v);
                const auto seconds = Timing.Seconds(t);
                if (!ch.Times.empty() && seconds <= ch.Times.back()) {
                    Problem("Transform key times collide on " + node.Path);
                    continue;
                }
                if (v.empty()) {
                    ch.Blocks.push_back(uint32_t(ch.Times.size()));
                    v.resize(width);
                } else op.Projective |= projective(v);
                ch.Times.push_back(seconds);
                if (auto *wide = ch.Wide()) wide->append_range(v);
                else ch.Values().append_range(v);
            }
            if (op.Projective) Problem("Projective transform retained with affine display on " + node.Path);
            else if (k == Matrix) {
                const auto pack = [](auto &values) {
                    size_t n = 0;
                    for (size_t j = 0; j < values.size(); ++j)
                        if (j % 4 != 3) values[n++] = values[j];
                    values.resize(n);
                };
                pack(op.Default);
                pack(*ch.Wide());
                ch.Wide()->shrink_to_fit();
            }
            // Keep explicit identity operations, nonstandard precisions and any non-TRS ordering editable.
            const int slot = CompactOffset(k);
            compact = compact && !inv && slot > prior && op.Suffix.empty() && !op.Default.empty() && ch.Blocks.empty() &&
                op.Precision == CompactPrecision(k) && (!ch.Times.empty() || op.Default != IdentityValue(k)) &&
                FitsCompact(k, op.Default) && (!ch.Wide() || FitsCompact(k, *ch.Wide()));
            prior = slot;
            if (compact) {
                const auto &a = op.Default;
                if (k == Orient) trs.R = quat{float(a[3]), float(a[0]), float(a[1]), float(a[2])};
                else (k == Translate ? trs.P : trs.S) = vec3{float(a[0]), float(a[1]), float(a[2])};
            }
            names.push_back(name);
            stack.Order.push_back({uint32_t(stack.Values.size()), inv});
            if (!ch.Times.empty()) {
                ch.Target = OpTarget(op);
                if (auto path = ClipProperty(*attr); !path.empty()) clips.emplace_back(std::move(path), node.Tracks.size());
                node.Tracks.push_back(std::move(ch));
            }
            stack.Values.push_back(std::move(op));
        }
        const auto rotate = [&](size_t pos, double degrees) {
            const auto i = stack.Insert(pos, OpKind::RotateX, "upAxis");
            stack.Values[i].Default = {degrees};
        };
        if (parent_frame) rotate(0, 90);
        if (frame) rotate(stack.Order.size(), -90);
        if (compact) {
            node.Local.Base = trs;
            for (auto &ch : node.Tracks) {
                const auto &op = *stack.Find(ch.Target.Offset);
                ch.Target.Offset = CompactOffset(op.Kind);
                if (auto *wide = ch.Wide()) ch.Keys = std::vector<float>(wide->begin(), wide->end());
            }
        } else node.Local.Stack = std::move(stack);
        for (auto &[path, i] : clips) Out.ClipTracks.emplace(std::move(path), Scene::ClipTrack{index, node.Tracks[i].Target});
    }

    // Defer node creation until a descendant requires it.
    struct Pending {
        Prim P;
        Matrix4 Local, World; // World coordinates relative to prototype or stage

        uint32_t Node{NoIndex};
        std::optional<bool> Visible;
        bool Excluded{false}; // Hidden collider from excluded purpose
    };
    std::vector<Pending> Stack;
    uint32_t CurrentPrototype{NoIndex};

    void AddNode(Pending &pending, uint32_t parent) {
        pending.Node = uint32_t(Out.Nodes.size());
        Out.Nodes.push_back({.Path = ProxyPath(Path(pending.P)), .Name = DisplayName(pending.P), .Parent = parent, .Prototype = CurrentPrototype, .Transform = ToMat4(C.Transform(pending.Local)), .Visible = pending.Visible});
        ReadTransform(pending.P, pending.Node);
    }
    uint32_t Ensure(size_t depth) {
        uint32_t parent = NoIndex;
        for (size_t i = 0; i < depth; ++i) {
            if (Stack[i].Node == NoIndex) AddNode(Stack[i], parent);
            parent = Stack[i].Node;
        }
        return parent;
    }

    // Cache property names once per prim per load.
    std::vector<const std::vector<std::string> *> NamesOf(std::span<const Prim> chain) {
        std::vector<const std::vector<std::string> *> names;
        for (const auto prim : chain) {
            auto [it, inserted] = Names.try_emplace(prim.Index);
            if (inserted) it->second = PropertyNames(prim);
            names.push_back(&it->second);
        }
        return names;
    }

    void ReadGprimColors(MeshJob &job, std::span<const Primvar> primvars, std::span<MaterialSlot> slots, Time time = {}) {
        const auto find = [&](std::string_view name) { return std::ranges::find(primvars, name, &Primvar::Name); };
        const auto color = find(ColorName), opacity = find(OpacityName);
        const bool unbound = std::ranges::all_of(slots, [](const MaterialSlot &slot) { return FullMaterialPath(slot).empty(); });
        std::optional<FetchedPrimvar> fetched_color = color != primvars.end() ? FetchPrimvar(*color, time) : std::nullopt, fetched_opacity = opacity != primvars.end() ? FetchPrimvar(*opacity, time) : std::nullopt;
        const auto varies = [&](const auto &it, const std::optional<FetchedPrimvar> &p) {
            return (it != primvars.end() && !TimeSamples(it->Value).empty()) || (p && (p->Interpolation != Interpolation::Constant || !ValidElements(*p, 1)));
        };
        const bool constant = unbound && !varies(color, fetched_color) && !varies(opacity, fetched_opacity);
        job.DisplayVaries = unbound && !constant;
        const auto component = [](const FetchedPrimvar &p, uint32_t c) { return Component(p, p.Indices ? size_t(p.Indices->Elements.front()) * p.ElementSize : 0, c); };
        const uint8_t held = (fetched_color ? DisplayColorBit : 0) | (fetched_opacity ? DisplayOpacityBit : 0);
        for (auto &slot : slots) {
            if (!FullMaterialPath(slot).empty()) {
                slot.HeldDisplay = held;
                continue;
            }
            if (CurrentPrototype != NoIndex) slot.InstanceReads = (DisplayColorBit | DisplayOpacityBit) & ~held;
            if (!constant) slot.DisplayColor = fetched_color ? vec4{1} : DisplayColorFallback;
            else {
                if (fetched_color && fetched_color->Values.Components >= 3u) {
                    for (uint32_t c = 0; c < 3; ++c) slot.DisplayColor[c] = component(*fetched_color, c);
                }
                if (fetched_opacity) slot.DisplayColor.w = component(*fetched_opacity, 0);
            }
        }
        if (constant) return;
        if (fetched_color) job.Primvars.push_back(std::move(*fetched_color));
        if (fetched_opacity) job.Primvars.push_back(std::move(*fetched_opacity));
    }

    std::string PrototypeInstancePath(std::string path) const {
        if (CurrentPrototype != NoIndex) {
            const auto &prototype = Out.Prototypes[CurrentPrototype];
            if (!prototype.InstancePath.empty() && path.starts_with(prototype.Path + "/")) path = prototype.InstancePath + path.substr(prototype.Path.size());
        }
        return path;
    }

    std::string GeometryKey(std::string path) const {
        path = PrototypeInstancePath(std::move(path));
        auto source = GeometrySource(S, path);
        return source.empty() ? path : source;
    }

    bool SameGeometry(std::span<const Prim> source, std::span<const Prim> target) {
        const auto same_attribute = [&](std::optional<Attribute> a, std::optional<Attribute> b) {
            if (!a || !b) return !a && !b;
            if (TypeName(*a) != TypeName(*b) || MetadataToken(*a, "interpolation") != MetadataToken(*b, "interpolation") || MetadataToken(*a, "colorSpace") != MetadataToken(*b, "colorSpace")) return false;
            if (HasSpline(*a) || HasSpline(*b)) return ReadCurve(*a, 0, 1) == ReadCurve(*b, 0, 1) && ValuesEqual(*a, *b);
            const auto times = TimeSamples(*a);
            if (times != TimeSamples(*b) || !ValuesEqual(*a, *b)) return false;
            return std::ranges::all_of(times, [&](Time time) { return ValuesEqual(*a, *b, time); });
        };
        const auto a = source.back(), b = target.back();
        if (TypeName(a) != TypeName(b) || HasApiSchema(a, SurfletKernel) != HasApiSchema(b, SurfletKernel)) return false;
        const auto shape_targets = [](Prim p) {
            const auto rel = RelationshipOf(p, "skel:blendShapeTargets");
            return rel ? Targets(*rel) : std::vector<std::string>{};
        };
        if (shape_targets(a) != shape_targets(b)) return false;
        constexpr std::array attributes{
            "points", "normals", "orientation", "faceVertexCounts", "faceVertexIndices", "curveVertexCounts", "type", "basis", "wrap", "tangents", "ids", "widths", "subdivisionScheme",
            "interpolateBoundary", "faceVaryingLinearInterpolation", "triangleSubdivisionRule", "creaseIndices", "creaseLengths", "creaseSharpnesses",
            "cornerIndices", "cornerSharpnesses", "holeIndices", "size", "radius", "radiusBottom", "radiusTop", "height", "width", "length", "axis",
            "mesheditor:looseEdges", "mesheditor:edgePrimvars", "mesheditor:flatFaces", "mesheditor:sharpEdges", "mesheditor:normalOffsets",
            "mesheditor:authoredNormals", "mesheditor:subdivisionLevels", "mesheditor:renderLevels", "mesheditor:limitSurface", "mesheditor:editCage"
        };
        for (const auto name : attributes) {
            if (!same_attribute(AttributeOf(a, name), AttributeOf(b, name))) return false;
        }
        if (!std::ranges::all_of(SplatNames, [&](auto name) { return same_attribute(AttributeOf(a, name), AttributeOf(b, name)); })) return false;
        const auto primvars = PrimvarsOf(source, NamesOf(source)), other_primvars = PrimvarsOf(target, NamesOf(target));
        // Store bind transforms per placement and joint indices and weights per geometry.
        const auto geometry_primvar = [](const Primvar &p) { return p.Name != "skel:geomBindTransform" && p.Name != "skel:skinningMethod"; };
        if (!std::ranges::equal(primvars | std::views::filter(geometry_primvar), other_primvars | std::views::filter(geometry_primvar), [&](const Primvar &p, const Primvar &q) {
                if (p.Name != q.Name || p.Interpolation != q.Interpolation || p.ElementSize != q.ElementSize || !same_attribute(p.Value, q.Value) || !same_attribute(p.Indices, q.Indices)) return false;
                const auto loose = std::format("mesheditor:looseEdges:{}", p.Name);
                return same_attribute(AttributeOf(a, loose), AttributeOf(b, loose));
            })) return false;
        const auto subsets = [](Prim root) {
            return Children(root) | std::views::filter([](Prim p) { return IsSchema(p, "GeomSubset") && IsActive(p); }) | std::ranges::to<std::vector>();
        };
        return std::ranges::equal(subsets(a), subsets(b), [&](Prim p, Prim q) {
            return PrimIdentifier(p) == PrimIdentifier(q) &&
                same_attribute(AttributeOf(p, "indices"), AttributeOf(q, "indices")) && same_attribute(AttributeOf(p, "elementType"), AttributeOf(q, "elementType")) &&
                same_attribute(AttributeOf(p, "familyName"), AttributeOf(q, "familyName"));
        });
    }

    void ReadSubsets(Prim prim, SceneNode &node, auto &&read) {
        for (const auto child : Children(prim)) {
            if (!IsSchema(child, "GeomSubset") || !IsActive(child)) continue;
            // Use the parent gprim node and retain the subset prim to identify the attribute on export.
            const auto &names = *NamesOf(std::span{&child, 1u}).front();
            auto kept = Keep(child, names);
            if (!Sample) ReadCollections(child, names, kept, false);
            if (HoldsData(kept) || IsElementSet(child)) node.Kept.Prims.emplace(Path(child), std::move(kept));
            read(child);
        }
    }

    // The prims whose transforms place a prim in its stage's root or in the enclosing prototype.
    std::vector<Prim> PlacingPrims(std::string_view path) const {
        std::vector<Prim> prims;
        for (const auto prim : PrimChain(S, path)) {
            if (ResetsTransformStack(prim)) prims.clear();
            prims.push_back(prim);
        }
        return prims;
    }
    Matrix4 WorldAt(std::string_view path, Time time) const {
        auto world = Identity4;
        for (const auto prim : PlacingPrims(path))
            if (const auto local = LocalTransform(prim, time)) world = Multiply(world, std::bit_cast<Matrix4>(local->Rows));
        return world;
    }

    // Read the grid names and files of each field without opening the files.
    bool ReadVolume(Prim prim, SceneNode &node) {
        const auto path = ProxyPath(Path(prim));
        if (path != node.Path) node.GprimPath = path;
        GeometrySamples samples{.Prim = PrototypeInstancePath(path), .PointsOnly = false, .WidthsOnly = false, .ClipsOnly = false};
        struct Target {
            std::string Name, Path;
            Prim Field;
        };
        std::vector<Target> targets;
        for (const auto &property : PropertyNames(prim)) {
            constexpr std::string_view Prefix{"field:"};
            const auto rel = property.starts_with(Prefix) ? RelationshipOf(prim, property) : std::nullopt;
            const auto target = rel.and_then(FieldTarget);
            if (!target) continue;
            const auto field = PrimAt(S, *target);
            Fields.insert(*target);
            if (field && TypeName(*field) == "OpenVDBAsset") {
                targets.emplace_back(property.substr(Prefix.size()), *target, *field);
                continue;
            }
            Problem(std::format("{} field {} is left out because only OpenVDB assets are read", path, property.substr(Prefix.size())));
            if (field) node.Kept.Prims.emplace(*target, Keep(*field, *NamesOf(std::span{&*field, 1u}).front()));
        }
        if (targets.empty()) return false;
        SceneMesh mesh{.Path = path, .Kind = MeshKind::Volume};
        if (!Sample) mesh.Slots.push_back(MaterialSlot{.Opinions = MaterialOpinions(prim), .DoubleSided = false, .Volume = true, .Emission = std::ranges::contains(targets, "emission", &Target::Name)});
        for (const auto &target : targets) {
            const auto &field = target.Field;
            if (Sample) continue;
            for (const auto name : {"filePath", "fieldName", "fieldIndex"})
                if (const auto attribute = AttributeOf(field, name)) samples.Times.append_range(TimeSamples(*attribute));
            // The transforms that place the field in the volume. Those of a shared ancestor move both.
            const auto field_prims = PlacingPrims(target.Path), volume_prims = PlacingPrims(Path(prim));
            const auto [own, volume] = std::ranges::mismatch(field_prims, volume_prims, {}, [](Prim p) { return Path(p); }, [](Prim p) { return Path(p); });
            for (const auto &prims : {std::ranges::subrange(own, field_prims.end()), std::ranges::subrange(volume, volume_prims.end())})
                for (const auto p : prims)
                    for (const auto &name : PropertyNames(p))
                        if (name.starts_with("xformOp:")) samples.Times.append_range(TimeSamples(*AttributeOf(p, name)));
            if (const auto file = AttributeOf(field, "filePath")) {
                const auto hold = [&](Time time) {
                    if (const auto asset = Get<AssetPath>(*file, time); asset && !asset->Resolved.empty()) mesh.FieldFiles.insert(asset->Resolved);
                };
                hold({});
                for (const auto time : TimeSamples(*file)) hold(time);
            }
            // Export finds these by field name.
            if (auto kept = Keep(field, *NamesOf(std::span{&field, 1u}).front()); HoldsData(kept)) node.Kept.Prims.emplace(std::format("{}/{}", Path(prim), PrimName(target.Name)), std::move(kept));
        }
        SortUnique(samples.Times);
        Time time = Sample;
        if (!time && !samples.Times.empty()) time = Timing.HasRange ? Timing.Start : samples.Times.front();
        const auto from_world = InverseAffine(WorldAt(Path(prim), time));
        for (const auto &target : targets) {
            const auto &field = target.Field;
            const auto file = Get<AssetPath>(field, "filePath", time).value_or(AssetPath{});
            auto transform = Multiply(from_world, WorldAt(target.Path, time));
            // Points convert as C p, so the volume's space converts by C alone.
            for (int c = 0; c < 4; ++c) {
                const auto rotated = C.Rotate(std::array{transform[c * 4], transform[c * 4 + 1], transform[c * 4 + 2]});
                for (int k = 0; k < 3; ++k) transform[c * 4 + k] = rotated[k] * C.Scale;
            }
            const auto role = std::ranges::find(VectorRoleTokens, Get<Token>(field, "vectorDataRoleHint", time).value_or(Token{"None"}).Text);
            if (role == VectorRoleTokens.end()) Problem(std::format("{} has an unknown vectorDataRoleHint", target.Path));
            mesh.Fields.push_back({
                .Name = target.Name,
                .Transform = transform,
                .File = file.Resolved.empty() ? file.Authored : file.Resolved,
                .Grid = Get<Token>(field, "fieldName", time).value_or(Token{}).Text,
                .Index = uint32_t(std::max(Get<int32_t>(field, "fieldIndex", time).value_or(0), 0)),
                .Vectors = role == VectorRoleTokens.end() ? vdb::VectorType::Unset : vdb::VectorType(role - VectorRoleTokens.begin()),
            });
        }
        mesh.Samples = std::move(samples);
        node.Content = uint32_t(Out.Meshes.size());
        Out.Meshes.push_back(std::move(mesh));
        return true;
    }

    MaterialSlot ReadSubsetSlot(Prim subset, bool double_sided) {
        // Custom attributes preserve subset sidedness differences.
        return {MaterialOpinions(subset), Read<bool>(subset, "mesheditor:doubleSided", double_sided)};
    }

    bool ReadMesh(Prim prim, SceneNode &node, MeshKind kind) {
        const auto path = ProxyPath(Path(prim));
        const auto node_index = uint32_t(&node - Out.Nodes.data());
        if (path != node.Path) node.GprimPath = path;
        const auto primvars = PrimvarsOf(Chain, NamesOf(Chain));
        const auto scheme = kind == MeshKind::Polygons ? TokenOf(prim, "subdivisionScheme", SubdivisionSchemeTokens[0]) : "none";
        const auto subdivision = std::ranges::find(SubdivisionSchemeTokens, scheme);
        auto samples = !Sample ? SamplesOf(prim, primvars, subdivision != SubdivisionSchemeTokens.end()) : GeometrySamples{};
        if (!samples.Times.empty()) samples.Prim = PrototypeInstancePath(path);
        const auto source = Sample || !samples.Times.empty() ? path : GeometryKey(path);
        const auto slots = SlotsByPath.find(path);
        auto &placements = MeshBySource[{source, slots == SlotsByPath.end() ? JointSlots{} : slots->second}];
        for (const auto &[mesh_index, chain] : placements) {
            if (SameGeometry(chain, Chain)) {
                node.Content = mesh_index;
                const auto &original = Out.Meshes[mesh_index];
                node.SharedSlots = original.Slots;
                const bool double_sided = Read<bool>(prim, "doubleSided", false);
                const auto read_slot = [&](uint32_t index, MaterialSlot binding) {
                    auto &slot = node.SharedSlots[index];
                    slot.Opinions = std::move(binding.Opinions);
                    slot.DoubleSided = binding.DoubleSided;
                };
                read_slot(0u, MaterialSlot{MaterialOpinions(prim), double_sided});
                ReadSubsets(prim, node, [&](Prim child) {
                    const auto subset = std::ranges::find(original.SubsetNames, PrimIdentifier(child));
                    if (subset != original.SubsetNames.end()) read_slot(uint32_t(subset - original.SubsetNames.begin()) + 1u, ReadSubsetSlot(child, double_sided));
                });
                Gprims.insert_or_assign(path, std::pair{mesh_index, node_index});
                return true;
            }
        }
        Time time = Sample;
        if (!time && !samples.Times.empty()) time = Timing.HasRange ? Timing.Start : samples.Times.front();
        Motion movement;
        auto anchor = time;
        auto splats = kind == MeshKind::Splats ? ReadSplats(prim, C, time, [&](std::string text) { Problem(std::move(text)); }) : std::nullopt;
        auto points = splats ? Array<Float3>{} : MeshPoints(prim, anchor, UseMotion, Base, movement);
        if (kind == MeshKind::Polygons) time = anchor;
        if (!points || (kind == MeshKind::Polygons && points->Elements.empty() && samples.Times.empty() && !Sample)) {
            Problem(std::format("{} prims without points are left out", TypeName(prim)));
            return false;
        }
        const auto mesh_index = uint32_t(Out.Meshes.size());
        auto &mesh = Out.Meshes.emplace_back();
        mesh.Path = path;
        mesh.Samples = std::move(samples);
        mesh.Kind = kind;
        MeshJob job{.Mesh = mesh_index, .Points = std::move(*points), .Splats = std::move(splats), .Movement = std::move(movement)};
        if (const auto attr = AttributeOf(prim, "normals"); subdivision == SubdivisionSchemeTokens.end() && ((attr && IsAuthored(*attr)) || std::ranges::contains(primvars, std::string_view{"normals"}, &Primvar::Name))) mesh.Samples.PointsOnly = false;
        job.LeftHanded = AuthoredToken(prim, "orientation") == "leftHanded";
        const bool double_sided = Read<bool>(prim, "doubleSided", false);
        mesh.Slots.push_back(MaterialSlot{MaterialOpinions(prim), double_sided});
        const auto field = [&](std::string_view name) -> std::optional<FetchedPrimvar> {
            if (const auto found = std::ranges::find(primvars, name, &Primvar::Name); found != primvars.end()) return FetchPrimvar(*found, time);
            const auto attr = AttributeOf(prim, name);
            if (!attr || !IsAuthored(*attr)) return {};
            auto values = Fetch(*attr, time);
            if (!values) return {};
            const auto domain = MetadataToken(*attr, "interpolation").value_or("vertex");
            return FetchedPrimvar{.Name = std::string{name}, .Interpolation = InterpolationOf(domain), .ElementSize = 1u, .Values = std::move(*values), .Varying = domain == "varying"};
        };
        if (kind == MeshKind::Polygons) {
            job.Counts = GetArray<int32_t>(prim, "faceVertexCounts", time);
            job.Indices = GetArray<int32_t>(prim, "faceVertexIndices", time);
            // Reversing left-handed winding changes the incoming edge at each corner and requires face-varying edge data.
            if (const auto edge_primvars = AttributeOf(prim, "mesheditor:edgePrimvars"); edge_primvars && !job.LeftHanded) job.EdgePrimvars = GetArray<Token>(*edge_primvars).value_or(std::vector<Token>{});
            job.LooseEdges = GetArray<int32_t>(prim, "mesheditor:looseEdges", time);
            for (const auto &primvar : job.EdgePrimvars) {
                const auto values = AttributeOf(prim, std::format("mesheditor:looseEdges:{}", primvar.Text));
                if (auto fetched = values ? Fetch(*values, time) : std::nullopt) job.LooseEdgeValues.emplace_back(primvar.Text, std::move(*fetched));
            }
            // Return the fallback index for missing or unknown tokens.
            const auto token_index = [&](std::span<const std::string_view> tokens, std::string_view name, uint32_t fallback) {
                const auto found = std::ranges::find(tokens, Read(prim, name, Token{std::string{tokens[fallback]}}, time).Text);
                return found == tokens.end() ? fallback : uint32_t(found - tokens.begin());
            };
            if (subdivision != SubdivisionSchemeTokens.end()) {
                mesh.Subdivision = Subdivision{.Rules = {
                                                   .Scheme = SubdivisionScheme(subdivision - SubdivisionSchemeTokens.begin()),
                                                   .Boundary = BoundaryInterpolation(token_index(BoundaryTokens, "interpolateBoundary", 2)),
                                                   .FaceVarying = FaceVaryingInterpolation(token_index(FaceVaryingTokens, "faceVaryingLinearInterpolation", 2)),
                                                   .Triangles = TriangleSubdivision(token_index(TriangleSubdivisionTokens, "triangleSubdivisionRule", 0)),
                                               },
                                               .Levels = std::min(uint32_t(Read<int32_t>(prim, "mesheditor:subdivisionLevels", 7, time)), 7u),
                                               .RenderLevels = std::min(uint32_t(Read<int32_t>(prim, "mesheditor:renderLevels", 7, time)), 7u),
                                               .Limit = Read<bool>(prim, "mesheditor:limitSurface", true, time),
                                               .EditCage = Read<bool>(prim, "mesheditor:editCage", true, time)};
                mesh.Faceted = mesh.Subdivision->Rules.Scheme == SubdivisionScheme::Bilinear;
                if (!mesh.Samples.Times.empty())
                    for (auto name : {"interpolateBoundary", "faceVaryingLinearInterpolation", "triangleSubdivisionRule"}) {
                        const auto attr = AttributeOf(prim, name);
                        if (attr && HasTimeSamplesOrSpline(*attr)) mesh.Subdivision->AnimatedRules = true;
                    }
                job.CreaseIndices = GetArray<int32_t>(prim, "creaseIndices", time);
                job.CreaseLengths = GetArray<int32_t>(prim, "creaseLengths", time);
                job.CreaseSharpness = GetArray<float>(prim, "creaseSharpnesses", time);
                job.CornerIndices = GetArray<int32_t>(prim, "cornerIndices", time);
                job.CornerSharpness = GetArray<float>(prim, "cornerSharpnesses", time);
                job.Holes = GetArray<int32_t>(prim, "holeIndices", time);
            } else {
                if (scheme != "none") Problem(std::format("Unrecognized subdivision scheme {} on {}", scheme, path));
                // Prefer explicit shading for right-handed meshes because UsdGeomMesh ignores subdivision normals.
                if (!job.LeftHanded) job.FlatFaces = GetArray<int32_t>(prim, "mesheditor:flatFaces", time);
                if (job.FlatFaces) {
                    job.SharpEdges = GetArray<int32_t>(prim, "mesheditor:sharpEdges", time);
                    job.NormalOffsets = GetArray<Float2>(prim, "mesheditor:normalOffsets", time);
                    job.AuthoredNormals = Read<bool>(prim, "mesheditor:authoredNormals", true);
                } else {
                    job.Normals = field("normals");
                    mesh.Faceted = !job.Normals;
                }
            }
        } else if (kind != MeshKind::Splats) {
            job.Normals = field("normals");
            job.Widths = field("widths");
            if (kind == MeshKind::Points) job.Ids = GetArray<int64_t>(prim, "ids", time);
            else {
                job.Counts = GetArray<int32_t>(prim, "curveVertexCounts", time);
                if (TypeName(prim) == "HermiteCurves") {
                    job.Basis = PointBasis::Hermite;
                    job.Tangents = GetArray<Float3>(prim, "tangents", time);
                } else {
                    const auto wrap = TokenOf(prim, "wrap", "nonperiodic");
                    job.Wrap = wrap == "periodic" ? CurveWrap::Periodic : wrap == "pinned" ? CurveWrap::Pinned :
                                                                                             CurveWrap::Open;
                    const auto type = TokenOf(prim, "type", "cubic");
                    const auto basis = TokenOf(prim, "basis", "bezier");
                    if (type == "linear") job.Basis = PointBasis::Linear;
                    else if (type == "cubic") {
                        if (basis == "bezier") job.Basis = PointBasis::Bezier;
                        if (basis == "bspline") job.Basis = PointBasis::BSpline;
                        if (basis == "catmullRom") job.Basis = PointBasis::CatmullRom;
                    }
                    if (wrap != "nonperiodic" && wrap != "periodic" && wrap != "pinned") job.Basis = PointBasis::Points;
                }
                if (!job.Counts || job.Basis == PointBasis::Points) {
                    Out.Meshes.pop_back();
                    Problem(std::format("{} has missing curve counts or an unsupported curve type, basis or wrap", path));
                    return false;
                }
            }
        }
        // Assign one slot per materialBind subset to preserve element order and independent bindings.
        ReadSubsets(prim, node, [&](Prim child) {
            if (IsElementSet(child)) {
                const auto element = TokenOf(child, "elementType", "face");
                if (auto values = GetArray<int32_t>(child, "indices", time)) {
                    job.ElementSets.push_back({PrimIdentifier(child), element == "point" ? AttributeDomain::Vertex : element == "edge" ? AttributeDomain::Edge :
                                                                                                                                         AttributeDomain::Face,
                                               std::move(*values)});
                }
                return;
            }
            if (TokenOf(child, "elementType", "face") != (kind == MeshKind::Polygons ? "face" : kind == MeshKind::Points ? "point" :
                                                                                                                           "curve") ||
                TokenOf(child, "familyName") != "materialBind") return;
            // An ordinary unbound subset can have a binding in another variant.
            if (Read<bool>(child, "mesheditor:inheritsMeshMaterial", false) &&
                std::ranges::none_of(Names.at(child.Index), [](std::string_view name) { return name.starts_with("material:binding"); })) return;
            auto faces = GetArray<int32_t>(child, "indices", time);
            if (!faces) return;
            mesh.Slots.push_back(ReadSubsetSlot(child, double_sided));
            mesh.SubsetNames.push_back(PrimIdentifier(child));
            job.SubsetFaces.emplace_back(uint32_t(mesh.Slots.size() - 1u), std::move(*faces));
        });
        // Only the harmonics color a splat.
        ReadGprimColors(job, kind == MeshKind::Splats ? std::span<const Primvar>{} : primvars, mesh.Slots, time);
        for (const auto &primvar : primvars) {
            if ((kind != MeshKind::Polygons && primvar.Name == "widths") || primvar.Name == "normals" || IsDisplayName(primvar.Name)) continue;
            if (primvar.Name.starts_with("skel:")) continue;
            if (auto fetched = FetchPrimvar(primvar, time)) job.Primvars.push_back(std::move(*fetched));
            else if (const auto storage = TypeOf(primvar.Value).Type; storage != UsdStorageString && storage != UsdStorageToken) Problem(std::format("Primvars of type {} are left out", TypeName(primvar.Value)));
        }
        node.Content = mesh_index;
        Jobs.push_back(std::move(job));
        placements.push_back({mesh_index, Chain});
        Gprims.insert_or_assign(path, std::pair{mesh_index, node_index});
        return true;
    }

    Shape ReadShape(Prim prim, std::string_view type) {
        Shape shape;
        if (const auto axis = AttributeOf(prim, "axis"); axis && HasTimeSamplesOrSpline(*axis)) Problem("Ignored varying uniform axis on " + Path(prim));
        const auto axis = TokenOf(prim, "axis", "Z");
        // Align generator Y with the prim axis and plane dimensions with schema axes.
        std::array<Float3, 3> columns{Float3{1, 0, 0}, Float3{0, 1, 0}, Float3{0, 0, 1}};
        if (axis == "Z") columns = {Float3{1, 0, 0}, Float3{0, 0, 1}, Float3{0, -1, 0}};
        else if (axis == "X") columns = {Float3{0, 0, 1}, Float3{1, 0, 0}, Float3{0, 1, 0}};
        if (type == "Cube" || type == "Sphere") columns = {Float3{1, 0, 0}, Float3{0, 1, 0}, Float3{0, 0, 1}};
        for (uint32_t c = 0; c < 3; ++c) {
            const auto d = C.Direction(columns[c]);
            shape.Orientation[c] = vec3{d.x, d.y, d.z};
        }
        const auto read = [&](auto parameters) {
            ShapeFields(type, [&](std::string_view name, ChannelTarget target, double factor) {
                const auto attr = AttributeOf(prim, name);
                if (!attr) return;
                const auto convert = [scale = C.Scale * factor](double v) { return v * scale; };
                const auto fallback = ScalarFallback(*attr);
                const auto rest = convert(ReadValue<double>(*attr).value_or(fallback));
                animation::WithField(parameters, target, [&](void *field) { *static_cast<float *>(field) = float(rest); });
                ReadTrack(shape.Tracks, *attr, target, rest, convert, fallback);
            });
            shape.Parameters = parameters;
        };
        using namespace primitive;
        if (type == "Cube") read(Cube{});
        else if (type == "Plane") read(Plane{});
        else if (type == "Sphere") read(UVSphere{.Slices = ShapeSegments, .Stacks = ShapeSegments / 2});
        else if (type.starts_with("Capsule")) read(Capsule{.TopRadius = type == "Capsule_1" ? std::optional{.5f} : std::nullopt, .Slices = ShapeSegments, .Rings = ShapeSegments / 4});
        else read(Cylinder{.TopRadius = type == "Cylinder" ? std::nullopt : std::optional{0.f}, .Slices = ShapeSegments});
        shape.Slot = {MaterialOpinions(prim), Read<bool>(prim, "doubleSided", type == "Plane")};
        MeshJob ignored{.Points = {}};
        const auto primvars = PrimvarsOf(Chain, NamesOf(Chain));
        ReadGprimColors(ignored, primvars, {&shape.Slot, 1u});
        for (const auto &pv : primvars) {
            if (IsDisplayName(pv.Name) && FullMaterialPath(shape.Slot).empty()) continue;
            if (auto a = ShapeAttribute(pv)) shape.Attributes.push_back(std::move(*a));
        }
        if (ignored.DisplayVaries) Problem("Shapes take the first value of a displayColor that varies");
        return shape;
    }

    // Keep authored timing, precision and value blocks across all scalar and vector fields.
    template<class T>
    void ReadTrack(std::vector<AnimationChannel> &tracks, Attribute attr, ChannelTarget target, auto rest, auto convert, T fallback) {
        const auto times = TimeSamples(attr);
        if (times.empty() && !HasSpline(attr)) return;
        AnimationChannel ch{.Target = target, .Default = DefaultOf(attr)};
        if constexpr (std::floating_point<T>) {
            ch.CurveFallback = convert(fallback);
            if (times.empty()) ch.SetCurve(ReadCurve(attr, Timing.Start, Timing.TimeCodesPerSecond, double(convert(T(1)))));
        }
        if (target.Held()) ch.Interp = AnimationInterpolation::Step;
        const auto append = [](auto &dst, auto value) {
            if constexpr (std::same_as<decltype(value), vec3>) dst.insert(dst.end(), {value.x, value.y, value.z});
            else dst.push_back(value);
        };
        if constexpr (std::same_as<T, double>) ch.WideRest = rest;
        else append(ch.Rest, rest);
        if (!times.empty()) {
            using Scalar = std::conditional_t<std::same_as<T, double>, double, float>;
            auto &values = ch.Keys.emplace<std::vector<Scalar>>();
            values.reserve(times.size() * target.Count);
            ch.Times.reserve(times.size());
            for (double t : times) {
                const auto v = ReadValue<T>(attr, t);
                if (!v) ch.Blocks.push_back(uint32_t(ch.Times.size()));
                ch.Times.push_back(Timing.Seconds(t));
                append(values, convert(v.value_or(fallback)));
            }
        }
        if (ch.Times.empty()) return;
        if (auto path = ClipProperty(attr); !path.empty()) Out.ClipTracks.emplace(std::move(path), Scene::ClipTrack{Stack.back().Node, target});
        tracks.push_back(std::move(ch));
    }

    template<class T>
    void ReadField(Prim prim, SceneNode &node, std::string_view name, ChannelTarget target, auto &field, auto convert, T fallback) {
        auto attr = AttributeOf(prim, name);
        if (attr && name.starts_with("inputs:") && !Connections(*attr).empty()) {
            const auto source = SourceOf(prim, name);
            if (const auto *input = std::get_if<Property>(&source)) {
                if (input->Name != name || Path(input->Owner) != Path(prim)) attr = AttributeOf(input->Owner, input->Name);
                else Problem(std::format("Unresolved light connection {}.{} uses its local value", node.Path, name));
            } else Problem(std::format("Light connection {}.{} is retained with its local fallback", node.Path, name));
        }
        field = convert(attr ? ReadValue<T>(*attr).value_or(fallback) : fallback);
        if (attr) ReadTrack(node.Tracks, *attr, target, field, convert, fallback);
    }

    void ReadCamera(Prim prim, SceneNode &node) {
        auto &shot = std::get<SceneCamera>(node.Content);
        auto &camera = shot.Optics;
        const auto read = [&](auto &&...args) { ReadField(prim, node, args...); };
        read("projection", animation::Target<&CameraOptics::Parallel>(), camera.Parallel, [](const Token &v) { return v.Text == "orthographic"; }, Token{"perspective"});
        CameraScalars(C.Scale, Timing.TimeCodesPerSecond, [&]<auto M>(std::string_view name, double scale, auto fallback) {
            read(name, animation::Target<M>(), camera.*M, [=](auto v) { return v * scale; }, fallback);
        });
        const Float2 clipping{1, float(CameraFarClip)};
        read("clippingRange", animation::Target<&CameraOptics::NearClip>(), camera.NearClip, [&](auto v) { return v[0] * C.Scale; }, clipping);
        read("clippingRange", animation::Target<&CameraOptics::FarClip>(), camera.FarClip, [&](auto v) { return v[1] * C.Scale; }, clipping);
        if (const auto far = Get<float>(prim, "mesheditor:farClip")) camera.FarClip = *far * C.Scale;
        if (const auto aspect = Get<float>(prim, "mesheditor:aspectRatio"); aspect && *aspect == 0 && !camera.Parallel) {
            camera.Horizontal = 0;
        }
        if (auto a = AttributeOf(prim, "clippingPlanes")) {
            auto planes = [&](Time time) {
                CameraPlanes::List result;
                if (auto array = GetArray<Float4>(*a, time))
                    for (const auto &p : array->Elements) result.push_back({p[0], p[1], p[2], float(p[3] * C.Scale)});
                return result;
            };
            auto times = TimeSamples(*a);
            CameraPlanes data{.Default = planes({})};
            for (double t : times) data.Keys.emplace(Timing.Seconds(t), planes(t));
            if (!times.empty() || !data.Default.empty()) {
                if (auto path = ClipProperty(*a); !path.empty()) Out.ClipTracks.emplace(std::move(path), Scene::ClipTrack{Stack.back().Node, {state::Key<CameraPlanes>()}});
                shot.Planes = std::move(data);
            }
        }
    }

    vec3 LinearColor(Prim prim, std::string_view name, Float3 c) {
        if (const auto attr = AttributeOf(prim, name)) {
            const auto space = ColorSpaceOf(*attr);
            if (const auto linear = mx::ToLinearRec709(mx::SpaceName(space), {c[0], c[1], c[2]})) return {(*linear)[0], (*linear)[1], (*linear)[2]};
            Problem(std::format("Light colors in color space '{}' read as linear Rec. 709", space));
        }
        return {c[0], c[1], c[2]};
    }

    void ReadLight(Prim prim, std::string_view type, SceneNode &node) {
        node.LightIndex = uint32_t(Out.Lights.size());
        auto &data = Out.Lights.emplace_back();
        auto &light = data.Value;
        const auto authored = [&](std::string_view name) {
            auto attr = AttributeOf(prim, name);
            return attr && IsAuthored(*attr);
        };
        // ShapingAPI defaults to a 90° cone. An explicit full sphere lets focus and IES work without a cone.
        const auto angle = AttributeOf(prim, "inputs:shaping:cone:angle");
        const bool cone = authored("inputs:shaping:cone:softness") ||
            (angle && IsAuthored(*angle) ? Get<float>(*angle) != 180.f || HasTimeSamplesOrSpline(*angle) || !Connections(*angle).empty() :
                                           std::ranges::contains(ApiSchemas(prim), "ShapingAPI"));
        light.VersionedDome = type == "DomeLight_1";
        light.Type = type == "Mesh" ? LightType::Mesh : light.VersionedDome ? LightType::Dome :
                                                                              LightType(std::ranges::find(LightTypes, type) - LightTypes);
        if (light.Type == LightType::Mesh) {
            const auto mode = Get<Token>(prim, "light:materialSyncMode");
            const auto it = mode ? std::ranges::find(SyncModes, mode->Text) : std::end(SyncModes);
            if (it != std::end(SyncModes)) light.Sync = MaterialSync(it - SyncModes);
            else {
                Problem(std::format("Unsupported light:materialSyncMode on {}", Path(prim)));
                light.Sync = HasApiSchema(prim, "MeshLightAPI") ? MaterialSync::TintByMaterialGlow : MaterialSync::LightOnly;
            }
            if (const auto id = Get<Token>(prim, "light:shaderId"); id && !id->Text.empty() && id->Text != "MeshLight")
                Problem(std::format("Previewing light shader {} on {} as a mesh light", id->Text, Path(prim)));
        }
        if (light.Type == LightType::Point && cone) light.Type = LightType::Spot;
        light.Cone = cone && light.Type != LightType::Spot;
        light.SmoothCone = cone && !authored("mesheditor:innerAngle");
        light.Circular = light.Type == LightType::Ellipse && !authored("mesheditor:height");
        LightFields(light, C.Scale, [&]<auto M>(std::string_view name, auto fallback, double factor) {
            const auto target = animation::Target<M>();
            if constexpr (std::same_as<decltype(fallback), vec3>)
                ReadField(prim, node, name, target, light.*M, [&](auto c) { return LinearColor(prim, name, c); }, Float3{fallback.x, fallback.y, fallback.z});
            else ReadField(prim, node, name, target, light.*M, [&](auto v) { return v < 0 && (name == "inputs:shadow:distance" || name == "inputs:shadow:falloff") ? double(v) : double(v) * factor; }, fallback);
        });
        const auto asset = [&]<auto M>(std::string_view name, auto &paths) {
            ReadField(prim, node, name, animation::Target<M>(), light.*M, [&](const AssetPath &path) {
                if (path.Authored.empty()) return 0u;
                return LightAssets::Index(paths, path.Resolved.empty() ? path.Authored : path.Resolved); }, AssetPath{});
        };
        asset.template operator()<&SceneLight::Profile>("inputs:shaping:ies:file", data.Profiles);
        if (light.UsesImage()) {
            asset.template operator()<&SceneLight::Map>("inputs:texture:file", data.Images);
            if (const auto texture = AttributeOf(prim, "inputs:texture:file")) data.ColorSpace = mx::SpaceName(ColorSpaceOf(*texture));
            data.Image = HeldImageOf(prim);
        }
        if (light.Type == LightType::Dome) {
            const auto index = [&](std::string_view name, const auto &choices, const Token &v) {
                const auto it = std::ranges::find(choices, v.Text);
                if (it != std::end(choices)) return uint32_t(it - std::begin(choices));
                Problem(std::format("Unknown {} value {}", name, v.Text));
                return 0u;
            };
            ReadField(prim, node, "inputs:texture:format", animation::Target<&SceneLight::Mapping>(), light.Mapping, [&](const Token &v) { return index("inputs:texture:format", LightMaps, v); }, Token{"automatic"});
            if (light.VersionedDome) {
                light.Pole = DomePole(index("poleAxis", DomePoles, Read<Token>(prim, "poleAxis", Token{"scene"})));
                if (light.Pole == DomePole::Scene && C.ZUp) light.Pole = DomePole::Z;
            }
        }
    }

    // Only a static, top-level world can retain scene ownership after an external edit.
    bool SceneWorld(Prim prim) {
        if (Out.DomeLight || !Read<bool>(prim, "mesheditor:sceneWorld", false) || Stack.size() != 1 || CurrentPrototype != NoIndex ||
            Stack.back().Visible == false || !Children(prim).empty() || !VariantSets(prim).empty() || Read<bool>(prim, "inputs:shadow:enable", true)) return false;
        for (const auto &name : PropertyNames(prim)) {
            if (const auto attr = AttributeOf(prim, name); attr && IsAuthored(*attr)) {
                if (HasTimeSamplesOrSpline(*attr) || !Connections(*attr).empty()) return false;
                if (name.starts_with("collection:") || (name.starts_with("inputs:") && name != "inputs:color" && name != "inputs:intensity" && name != "inputs:texture:file" && name != "inputs:shadow:enable")) return false;
            } else if (const auto rel = RelationshipOf(prim, name); rel && IsAuthored(*rel)) return false;
        }
        return true;
    }

    void ReadDome(Prim prim) {
        const auto texture = AttributeOf(prim, "inputs:texture:file");
        const auto file = texture ? Get<AssetPath>(*texture) : std::nullopt;
        const auto space = file && !file->Authored.empty() ? mx::SpaceName(ColorSpaceOf(*texture)) : std::string{};
        if (!std::ranges::contains(mx::LinearRec709Spaces(), space)) Problem(std::format("Dome light texture color space '{}' uses automatic decoding", space));
        const auto &world = Stack.back().World;
        mat3 frame;
        for (int c = 0; c < 3; ++c) frame[c] = Normalize(C.Direction({float(world[c * 4]), float(world[c * 4 + 1]), float(world[c * 4 + 2])}));
        Out.DomeLight = Dome{
            .File = file ? file->Resolved : std::string{},
            .ColorSpace = space,
            .Image = HeldImageOf(prim),
            .Color = LinearColor(prim, "inputs:color", Read<Float3>(prim, "inputs:color", {1, 1, 1})),
            .Intensity = Read<float>(prim, "inputs:intensity", 1),
            .Environment = DomeToImage * Transpose(frame),
            .Kept = {{{Path(prim), Keep(prim, *NamesOf(std::span{&prim, 1u}).front())}}},
        };
        if (file && !file->Authored.empty() && file->Resolved.empty()) Problem(std::format("The dome light texture '{}' does not resolve", file->Authored));
    }

    void ReadPointInstancer(Prim prim, uint32_t node) {
        auto samples = SamplesOf(prim, PrimvarsOf(Chain, NamesOf(Chain)));
        const auto path = PrototypeInstancePath(ProxyPath(Path(prim)));
        const double time = Timing.HasRange || samples.Times.empty() ? Timing.Start : samples.Times.front();
        auto data = SampleInstances(S, path, time, true);
        if (!data) return Problem(std::format("{} {}", path, data.error()));
        PartitionInstances(*data);
        // Row order supplies implicit IDs. Keep a frozen source when splitting by prototype
        // would reorder those IDs or lose explicit IDs or masked rows.
        if (!samples.Times.empty() || data->HasIds || !data->Invisible.empty() || !data->Inactive.empty() ||
            !std::ranges::is_sorted(data->Placements, {}, &PointInstancer::Placement::Slot)) samples.Prim = path;
        data->Samples = std::move(samples);
        const auto relationship = RelationshipOf(prim, "prototypes");
        const auto targets = relationship ? Targets(*relationship) : std::vector<std::string>{};
        for (uint32_t i = 0; i < targets.size(); ++i) {
            auto &part = data->Points[i];
            if (const auto target = PrimAt(S, targets[i])) part.Prototype = PrototypeOf(*target, true, targets[i]);
            else Problem(std::format("Missing prototype {} on {}", targets[i], path));
        }
        std::erase_if(data->Points, [](const auto &part) { return part.Prototype == NoIndex; });
        Out.Nodes[node].Content = std::move(*data);
    }

    void ReadChannels(Prim prim, std::string_view type, uint32_t index) {
        auto &node = Out.Nodes[index];
        if (IsSchema(prim, "Imageable"))
            if (const auto attr = AttributeOf(prim, "visibility"))
                ReadTrack(node.Tracks, *attr, animation::Target<&Visibility::Visible>(), node.Visible.value_or(true), [](const Token &v) { return v.Text != "invisible"; }, Token{"inherited"});
        if (type == "SpatialAudio") {
            double gain{};
            ReadField(prim, node, "gain", animation::Target<&AudioEmitter::Gain>(), gain, [](double g) { return g; }, 1.);
        }
        if (std::holds_alternative<SceneCamera>(node.Content)) ReadCamera(prim, node);
    }

    // Native prototypes use child roots and point prototypes include the root itself.
    // Name native prototypes after the first instance because stage-assigned names vary.
    uint32_t PrototypeOf(Prim prototype, bool is_root, const std::string &named) {
        const auto path = Path(prototype);
        if (const auto found = PrototypeByPath.find(path); found != PrototypeByPath.end()) return found->second;
        const auto index = uint32_t(Out.Prototypes.size());
        PrototypeByPath.emplace(path, index);
        auto instance = is_root ? std::string{} : PrototypeInstancePath(named);
        Out.Prototypes.push_back({.Path = path, .Name = named.substr(named.rfind('/') + 1u), .InstancePath = std::move(instance)});
        auto stack = std::exchange(Stack, {});
        auto chain = std::exchange(Chain, {});
        const auto prototype_before = std::exchange(CurrentPrototype, index);
        const auto first = uint32_t(Out.Nodes.size());
        if (is_root) {
            // Point prototypes inherit material bindings. Placement primvars are resolved at the hit.
            Chain = chain;
            Visit(prototype, true);
        } else {
            Chain.push_back(prototype);
            for (const auto child : Children(prototype)) Visit(child, false);
        }
        for (uint32_t n = first; n < Out.Nodes.size(); ++n) {
            if (Out.Nodes[n].Parent == NoIndex && Out.Nodes[n].Prototype == index) Out.Prototypes[index].Roots.push_back(n);
        }
        CurrentPrototype = prototype_before;
        Chain = std::move(chain);
        Stack = std::move(stack);
        return index;
    }

    bool ReadCollections(Prim prim, const std::vector<std::string> &names, KeptPrim &kept, bool light) {
        const bool binding = std::ranges::any_of(names, [](const auto &name) { return name.starts_with("material:binding:collection:"); });
        if (binding) Out.Bindings.emplace(Path(prim), SiteBindingsOf(prim));
        if (light || kept.Type == "RenderPass" || std::ranges::any_of(kept.ApiSchemas, [](const auto &api) { return api.starts_with("CollectionAPI:"); })) {
            for (auto &[key, fields] : CollectionsOf(prim)) {
                if (const auto error = ValidatePattern(fields.Expression); !error.empty()) Problem(key + ": " + error);
                const std::string name{CollectionName(key)};
                if (kept.Type != "RenderPass" || !IsPassRole(PassRole(name))) std::erase(kept.ApiSchemas, "CollectionAPI:" + name);
                for (const auto suffix : CollectionProperties) kept.Properties.erase("collection:" + name + ":" + std::string(suffix));
                Out.Collections.emplace(key, std::move(fields));
            }
        }
        return binding;
    }

    // Create nodes for unmapped data and preserve non-Xform types.
    void HoldKept(Prim prim, const std::string &type, auto &&node_here, bool unread) {
        const auto &names = *NamesOf(std::span{&prim, 1u}).front();
        auto kept = Keep(prim, names, unread);
        const auto node = Stack.back().Node;
        if (ReadCollections(prim, names, kept, node != NoIndex && Out.Nodes[node].LightIndex != NoIndex)) node_here();
        if (auto sets = ClipSetsOf(prim); !sets.empty()) {
            node_here();
            Out.Clips.emplace(Stack.back().Node, ReadClips(prim, std::move(sets), Timing, C.ZUp || C.Scale != 1));
        }
        // Keep material order on the materials scope outside the object hierarchy.
        if (type == "SpatialAudio" || std::ranges::any_of(names, [](std::string_view name) { return name.starts_with(MeshEditorNamespace) && name != "mesheditor:materials"; })) SoundPrims.push_back({prim, (node_here(), Stack.back().Node)});
        if (std::ranges::contains(names, "mesheditor:fogVoxelSize")) {
            node_here();
            Out.Nodes[Stack.back().Node].FogVoxelSize = Read<float>(prim, "mesheditor:fogVoxelSize", 0) * float(C.Scale);
        }
        const bool typed_content = type == "SpatialAudio" || type == "Xform" || type == "Skeleton" || type == "Mesh" || type == "BasisCurves" || type == "HermiteCurves" || type == "Points" || type == "Volume" || type == "Camera" || IsSplatCloud(prim) || type == "PointInstancer" || std::ranges::contains(ShapeTypes, type) || std::ranges::contains(LightTypes, type);
        if (!VariantSets(prim).empty()) {
            auto path = PrototypeInstancePath(ProxyPath(Path(prim)));
            node_here();
            VariantPrims.push_back({prim, Stack.back().Node, std::move(path)});
        }
        if (HoldsData(kept) || (Stack.back().Node != NoIndex && !typed_content)) node_here().Kept.Prims.emplace(Path(prim), std::move(kept));
        if (IsPhysicsPrim(type, ApiSchemas(prim)) || std::ranges::contains(names, "mesheditor:triggerNodes")) {
            if (CurrentPrototype == NoIndex) PhysicsPrims.push_back({prim, Stack.back().Node, ProxyPath(Path(prim))});
            else Problem("UsdPhysics APIs in instance prototypes are left out");
        }
    }

    // For subtree reads visit only ancestors on the path to the requested root.
    void VisitToward(Prim parent) {
        for (const auto child : Children(parent)) {
            if (Root.empty() || HasPrefix(Root, Path(child))) Visit(child, false);
        }
    }

    // An authored branch set names subgraphs directly. Read each distinct
    // prototype once, without composing a stage for every choice.
    Instance ReadInstance(Prim prim, Prim prototype) {
        if (const auto names = GetArray<Token>(prim, "mesheditor:instanceVariantSets"); names && !names->empty()) {
            std::vector<InstanceSet> sets;
            for (const auto &name : *names) {
                const auto &set = name.Text;
                const auto choices = Variants(prim, set);
                InstanceSet held{set, VariantSelection(prim, set).value_or(""), {}};
                for (const auto &choice : choices) {
                    const auto path = VariantReference(S, Path(prim), set, choice);
                    const auto source = path ? PrimAt(S, *path) : std::nullopt;
                    if (!source || SpecifierOf(*source) != UsdSpecifierClass) break;
                    held.Variants.emplace(choice, PrototypeOf(*source, false, *path));
                }
                if (!held.Variants.contains(held.Selection) || held.Variants.size() != choices.size()) break;
                sets.push_back(std::move(held));
            }
            if (sets.size() == names->size()) return Instance{sets.front().Selected(), std::move(sets)};
        }
        return Instance{PrototypeOf(prototype, false, Path(prim))};
    }

    void Visit(Prim prim, bool prototype_root) {
        if (!IsActive(prim) || SpecifierOf(prim) != UsdSpecifierDef) return;
        const auto type = TypeName(prim);
        if (type == "Material" || type == "Shader" || type == "NodeGraph" || type == "GeomSubset") return;
        // Read only transforms and inherited data above the requested root.
        bool ancestor = false;
        if (!Root.empty() && !Reached) {
            Reached = Path(prim) == Root;
            ancestor = !Reached;
        }
        // Apply skeletons regardless of purpose.
        // Import proxy and guide subtrees only for hidden collider geometry.
        const auto purpose = AuthoredToken(prim, "purpose");
        const bool excluded = type != "Skeleton" && (purpose == "proxy" || purpose == "guide" || (!Stack.empty() && Stack.back().Excluded && !purpose));
        if (excluded && !HasApiSchema(prim, "PhysicsCollisionAPI")) return Problem(std::format("{} prims of purpose {} are left out", type.empty() ? "Typeless" : type, purpose ? *purpose : ComputedPurpose(Chain)));
        if (const auto mode = ancestor ? std::nullopt : AppliedDrawMode(prim)) Problem(std::format("Model draw mode {} is left out, so its models draw their geometry", *mode));
        Chain.push_back(prim);
        const bool skel_root = type == "SkelRoot" && !ancestor;
        if (skel_root) {
            ++SkelRootDepth;
            for (auto &binding : SkeletonBindings(Chain)) {
                binding.Path = ProxyPath(std::move(binding.Path));
                for (auto &target : binding.Targets) {
                    target.Path = ProxyPath(std::move(target.Path));
                    if (!std::ranges::contains(target.SkinPrimvars, "skel:jointIndices", &Primvar::Name)) continue;
                    auto &[count, missing] = SlotsByPath[target.Path];
                    count = target.Joints ? target.Joints->size() : binding.Joints.size();
                    for (uint32_t i = 0; i < target.JointMap.size(); ++i)
                        if (target.JointMap[i] < 0) missing.push_back(i);
                }
                Bindings.push_back(std::move(binding));
            }
        }
        // Apply transform operations even for unknown schemas.
        const auto transform = LocalTransform(prim);
        const bool xformable = transform || IsSchema(prim, "Xformable");
        // Retain the prototype root transform for point placement.
        Matrix4 local = transform ? std::bit_cast<Matrix4>(transform->Rows) : Identity4;
        const Matrix4 parent_world = Stack.empty() || prototype_root ? Identity4 : Stack.back().World;
        Matrix4 world = Multiply(parent_world, local);
        const bool resets = xformable && ResetsTransformStack(prim) && !prototype_root;
        if (resets) {
            world = local;
        }
        std::optional<bool> visible;
        if (excluded) visible = false;
        else if (IsSchema(prim, "Imageable")) visible = AuthoredToken(prim, "visibility").transform([](const auto &v) { return v != "invisible"; });
        Stack.push_back({.P = prim, .Local = local, .World = world, .Visible = visible, .Excluded = excluded});
        if (ancestor) {
            VisitToward(prim);
            Stack.pop_back();
            Chain.pop_back();
            return;
        }
        const auto depth = Stack.size();
        // Merge marked children without transforms into the parent object.
        const bool part_of_parent = !excluded && !resets && local == Identity4 && !prototype_root && depth > 1u && Read<bool>(prim, PartOfParentName, false);
        if (part_of_parent) Stack.back().Node = Ensure(depth - 1u);
        const auto node_here = [&]() -> SceneNode & {
            const auto parent = Ensure(depth - 1u);
            if (Stack.back().Node == NoIndex) AddNode(Stack.back(), prototype_root ? NoIndex : parent);
            return Out.Nodes[Stack.back().Node];
        };
        bool visit_children = true, hold_kept = true;
        // Preserve geometry properties on skipped gprims.
        bool unread = false;
        const auto prototype = Prototype(prim);
        if (CurrentPrototype == NoIndex && !S.ExpandedInstances.empty() && std::ranges::contains(S.ExpandedInstances, Path(prim))) {
            node_here();
            const auto node = Stack.back().Node;
            const auto index = PrototypeOf(prim, false, Path(prim));
            Out.Nodes[node].Content = Instance{index};
            visit_children = false;
        } else if (prototype && ReadsAsPrims(*prototype)) {
            node_here();
            Proxies.emplace_back(Path(*prototype), ProxyPath(Path(prim)));
            for (const auto child : Children(*prototype)) Visit(child, false);
            Proxies.pop_back();
            visit_children = false;
        } else if (prototype) {
            node_here();
            const auto node_index = Stack.back().Node;
            auto instance = ReadInstance(prim, *prototype);
            Out.Nodes[node_index].Content = std::move(instance);
            visit_children = false;
        } else if (type == "Mesh") {
            unread = !ReadMesh(prim, node_here(), MeshKind::Polygons);
            if (!unread && HasApiSchema(prim, "LightAPI")) ReadLight(prim, type, node_here());
        } else if (type == "BasisCurves" || type == "HermiteCurves") {
            unread = !ReadMesh(prim, node_here(), MeshKind::Curves);
        } else if (type == "Points") {
            unread = !ReadMesh(prim, node_here(), MeshKind::Points);
        } else if (IsSplatCloud(prim)) {
            unread = !ReadMesh(prim, node_here(), MeshKind::Splats);
        } else if (type == "Volume") {
            unread = !ReadVolume(prim, node_here());
        } else if (type == "OpenVDBAsset" || type == "Field3DAsset") {
            FieldPrims.push_back(Path(prim));
            visit_children = hold_kept = false;
        } else if (std::ranges::contains(ShapeTypes, type)) {
            auto &node = node_here();
            node.Content = ReadShape(prim, type);
            const auto key = GeometryKey(node.Path);
            auto &placements = ShapeBySource[key];
            const auto same = std::ranges::find_if(placements, [&](const GeometryRead &read) { return SameGeometry(read.Chain, Chain); });
            const auto owner = same == placements.end() ? Stack.back().Node : same->Index;
            if (same == placements.end()) placements.push_back({owner, Chain});
            node.GeometrySource = Out.Nodes[owner].Path;
        } else if (type == "Camera") {
            node_here().Content = SceneCamera{};
        } else if (type == "DomeLight" && SceneWorld(prim)) {
            ReadDome(prim);
            hold_kept = false;
        } else if (std::ranges::contains(LightTypes, type)) {
            ReadLight(prim, type, node_here());
        } else if (type == "PointInstancer") {
            node_here();
            ReadPointInstancer(prim, Stack.back().Node);
            // Draw prototypes only through the instancer and preserve omitted data.
            visit_children = false;
            const auto relationship = RelationshipOf(prim, "prototypes");
            const auto prototype_paths = relationship ? Targets(*relationship) : std::vector<std::string>{};
            std::vector<std::string> used;
            if (const auto *instancer = std::get_if<PointInstancer>(&Out.Nodes[Stack.back().Node].Content)) {
                for (const auto &points : instancer->Points) used.push_back(Out.Prototypes[points.Prototype].Path);
            } else {
                unread = true;
            }
            // Merge prototype ancestors into the instancer and skip unused prototypes and siblings.
            const auto holder = [&](this const auto &self, Prim p) -> void {
                if (!IsActive(p) || SpecifierOf(p) != UsdSpecifierDef) return;
                const auto path = Path(p);
                const auto type = TypeName(p);
                if (std::ranges::contains(prototype_paths, path)) {
                    if (!std::ranges::contains(used, path)) Problem(std::format("{} prims of point instancer prototypes no instance uses are left out", type.empty() ? "Typeless" : type));
                } else if (std::ranges::any_of(prototype_paths, [&](std::string_view prototype) { return prototype.starts_with(path + "/"); })) {
                    if (std::ranges::any_of(used, [&](std::string_view prototype) { return prototype.starts_with(path + "/"); })) Out.Nodes[Stack.back().Node].Kept.Prims.emplace(path, Keep(p, *NamesOf(std::span{&p, 1u}).front()));
                    for (const auto child : Children(p)) self(child);
                } else {
                    Problem(std::format("{} prims below point instancers outside their prototypes are left out", type.empty() ? "Typeless" : type));
                }
            };
            for (const auto child : Children(prim)) {
                const auto child_path = Path(child);
                const bool holds_prototype = std::ranges::any_of(prototype_paths, [&](std::string_view path) { return path == child_path || path.starts_with(child_path + "/"); });
                if (holds_prototype) holder(child);
                else Visit(child, false);
            }
        } else if (type == "Skeleton") {
            const auto node = (node_here(), Stack.back().Node);
            if (auto skeleton = ReadSkeleton(Chain, ProxyPath(Path(prim)), node, C, Timing, [&](std::string text) { Problem(std::move(text)); })) {
                Out.Nodes[node].Content = Skeleton{uint32_t(Out.Animation.Skeletons.size())};
                Out.Animation.Skeletons.push_back(std::move(*skeleton));
            }
        } else if (type == "SkelAnimation" || type == "BlendShape") {
            SkeletalPrims.push_back({type, Path(prim), ProxyPath(Path(prim))});
            visit_children = hold_kept = false;
        } else if (type == "GeometryLight" || type == "PortalLight") {
            Problem(std::format("{} prims are left out", type));
            hold_kept = false;
        } else if (type.starts_with("Physics")) {
            // Represent joints as body frames and physics scenes and collision groups as scene settings.
            if (CurrentPrototype == NoIndex) PhysicsPrims.push_back({prim, NoIndex, ProxyPath(Path(prim))});
            else Problem(std::format("{} prims in instance prototypes are left out", type));
            hold_kept = false;
        } else if (std::ranges::contains(OutputTypes, type)) {
            const auto &names = *NamesOf(std::span{&prim, 1u}).front();
            auto kept = Keep(prim, names, true);
            kept.Type = type;
            ReadCollections(prim, names, kept, false);
            Out.Outputs.emplace(Path(prim), std::move(kept));
            hold_kept = false;
        } else if (type == "Xform" || (type != "Scope" && !type.empty())) {
            // Import bare Xforms and unsupported prims as empties while preserving data.
            node_here();
            if (type != "Xform" && type != "SpatialAudio" && type != "SkelRoot") Problem(std::format("{} prims import as Empties", type));
        }
        if (hold_kept) HoldKept(prim, type, node_here, unread);
        if (visit_children) {
            for (const auto child : Children(prim)) Visit(child, false);
        }
        if (skel_root) --SkelRootDepth;
        if (const auto node = Stack.back().Node; node != NoIndex && !part_of_parent) ReadChannels(prim, type, node);
        Stack.pop_back();
        Chain.pop_back();
    }
};

std::expected<void, std::string> Convert(MeshJob &job, SceneMesh &mesh, const Conversion &C) {
    const auto size = job.Splats ? job.Splats->Count : job.Points.Elements.size();
    if (size > UINT32_MAX) return std::unexpected{"has too many points"};
    const auto point_count = uint32_t(size);
    auto &data = mesh.Data;
    data.Positions.resize(job.Points.Elements.size());
    for (uint32_t i = 0; i < data.Positions.size(); ++i) data.Positions[i] = job.Movement.Point(C, job.Points.Elements[i], i);

    std::vector<uint32_t> face_starts;
    uint32_t face_count = 0, corner_count = 0;
    if (mesh.Kind == MeshKind::Polygons) {
        if (!job.Counts || !job.Indices) return std::unexpected{"has no faces"};
        const auto counts = job.Counts->Elements;
        const auto indices = job.Indices->Elements;
        face_count = uint32_t(counts.size());
        face_starts.reserve(face_count + 1u);
        for (const auto count : counts) {
            if (count < 3) return std::unexpected{"has a face of fewer than three vertices"};
            face_starts.push_back(corner_count);
            if (uint32_t(count) > UINT32_MAX - corner_count) return std::unexpected{"has too many corners"};
            corner_count += uint32_t(count);
        }
        face_starts.push_back(corner_count);
        if (corner_count != indices.size()) return std::unexpected{"has faceVertexCounts that do not sum to its faceVertexIndices"};
        if (std::ranges::any_of(indices, [&](int32_t v) { return v < 0 || uint32_t(v) >= point_count; })) return std::unexpected{"has a face vertex index past its points"};
        const bool triangles = std::ranges::all_of(counts, [](int32_t c) { return c == 3; });
        if (triangles) {
            auto corners = data.AddTriangleCorners(corner_count);
            for (uint32_t f = 0; f < face_count; ++f) {
                for (uint32_t k = 0; k < 3u; ++k) corners[f * 3u + k] = uint32_t(indices[f * 3u + (job.LeftHanded ? 2u - k : k)]);
            }
        } else {
            data.ReserveFaces(face_count, 4u);
            std::vector<uint32_t> loop;
            for (uint32_t f = 0; f < face_count; ++f) {
                const auto n = face_starts[f + 1] - face_starts[f];
                loop.resize(n);
                for (uint32_t k = 0; k < n; ++k) loop[k] = uint32_t(indices[face_starts[f] + (job.LeftHanded ? n - 1u - k : k)]);
                data.AddFace(loop);
            }
        }
        if (job.LooseEdges) {
            const auto ends = job.LooseEdges->Elements;
            if (ends.size() % 2u || std::ranges::any_of(ends, [&](int32_t v) { return v < 0 || uint32_t(v) >= point_count; })) return std::unexpected{"has a loose edge past its points"};
            for (size_t k = 0; k < ends.size(); k += 2u) data.Edges.push_back({uint32_t(ends[k]), uint32_t(ends[k + 1u])});
        }
    } else if (!job.Splats) {
        PointBuilder builder;
        auto &g = builder.Geometry;
        if (auto made = builder.Topology(job.Basis, job.Wrap, point_count, job.Counts ? job.Counts->Elements : std::span<const int32_t>{}); !made) return made;
        if (job.Ids) {
            if (job.Ids->Elements.size() != point_count) return std::unexpected{"requires one id per point"};
            g.Ids = builder.Allocate<uvec2>(point_count);
            std::ranges::transform(job.Ids->Elements, builder.At<uvec2>(g.Ids), [](auto id) { return std::bit_cast<uvec2>(id); });
        }
        if (g.Basis == PointBasis::Hermite) {
            if (!job.Tangents || job.Tangents->Elements.size() != point_count) return std::unexpected{"requires one Hermite tangent per control"};
            g.Tangents = builder.Allocate<vec3>(point_count);
            std::ranges::transform(job.Tangents->Elements, builder.At<vec3>(g.Tangents), [&](auto t) { return C.Point(t); });
        }
        const auto read = [&](const auto &value, PointField &field, auto convert) -> std::expected<void, std::string> {
            if (!value) return {};
            using T = decltype(convert(*value, 0));
            const auto &p = *value;
            if (p.Interpolation == Interpolation::FaceVarying || p.ElementSize != 1 || p.Values.Components != sizeof(T) / 4) return std::unexpected{"has invalid layout for " + p.Name};
            field.Domain = p.Varying ? PointDomain::Varying : PointDomain(p.Interpolation);
            const auto expected = PointFieldSize(field.Domain, g);
            const auto count = p.Values.Count();
            if ((p.Indices ? p.Indices->Elements.size() : count) != expected) return std::unexpected{std::format("requires {} entries for {}", expected, p.Name)};
            if (p.Indices) {
                if (std::ranges::any_of(p.Indices->Elements, [count](int32_t i) { return i < 0 || size_t(i) >= count; })) return std::unexpected{"has invalid indices for " + p.Name};
                field.Indices = builder.Append<int32_t>(p.Indices->Elements);
            }
            field.Offset = builder.Allocate<T>(count);
            field.Count = uint32_t(count);
            auto dst = builder.At<T>(field.Offset);
            for (uint32_t i = 0; i < count; ++i) {
                dst[i] = convert(p, i);
                if constexpr (std::is_same_v<T, float>) {
                    if (!std::isfinite(dst[i]) || dst[i] < 0) return std::unexpected{"has invalid " + p.Name};
                }
            }
            return {};
        };
        if (auto ok = read(job.Normals, g.Orientation, [&](const auto &p, auto i) { return C.Direction(Float3{Component(p, i, 0), Component(p, i, 1), Component(p, i, 2)}); }); !ok) return ok;
        // Named attributes of points and curves hold one value per control.
        const auto packed = [&](const FetchedPrimvar &p) { return IsDisplayName(p.Name) && (job.DisplayVaries || p.Varying || p.Interpolation == Interpolation::Uniform); };
        for (const auto &p : job.Primvars | std::views::filter(packed)) {
            if (p.Name == ColorName) {
                if (auto ok = read(&p, g.Color, [](const auto &p, auto i) { return vec3{float(Component(p, i, 0)), float(Component(p, i, 1)), float(Component(p, i, 2))}; }); !ok) return ok;
            }
            if (p.Name == OpacityName) {
                if (auto ok = read(&p, g.Opacity, [](const auto &p, auto i) { return float(Component(p, i, 0)); }); !ok) return ok;
                if (std::ranges::any_of(std::span{builder.At<float>(g.Opacity.Offset), g.Opacity.Count}, [](float a) { return a < 1; }))
                    for (auto &slot : mesh.Slots) slot.Translucent = FullMaterialPath(slot).empty();
            }
        }
        std::erase_if(job.Primvars, packed);
        if (auto ok = read(job.Widths, g.Radius, [&](const auto &p, auto i) { return float(Component(p, i, 0) * C.Scale * .5); }); !ok) return ok;
        mesh.Attrs.PointData = builder.Finish();
    }
    const auto source_corner = [&](uint32_t f, uint32_t k) {
        const auto n = face_starts[f + 1] - face_starts[f];
        return face_starts[f] + (job.LeftHanded ? n - 1u - k : k);
    };
    const bool polygons = mesh.Kind == MeshKind::Polygons;

    // Return no domain for interpolation unsupported by the mesh type.
    struct Layout {
        uint32_t Count;
        AttributeDomain Domain;
    };
    const auto layout_of = [&](Interpolation interpolation) -> std::optional<Layout> {
        switch (interpolation) {
            case Interpolation::Constant: return Layout{polygons ? face_count : point_count, polygons ? AttributeDomain::Face : AttributeDomain::Vertex};
            case Interpolation::Uniform: return polygons ? std::optional{Layout{face_count, AttributeDomain::Face}} : std::nullopt;
            case Interpolation::Vertex: return Layout{point_count, AttributeDomain::Vertex};
            case Interpolation::FaceVarying: return polygons ? std::optional{Layout{corner_count, AttributeDomain::Corner}} : std::nullopt;
        }
        return {};
    };
    const auto valid_layout = [&](const FetchedPrimvar &p) -> std::optional<Layout> {
        const auto layout = layout_of(p.Interpolation);
        if (!layout) return {};
        if (!ValidElements(p, p.Interpolation == Interpolation::Constant ? 1u : layout->Count)) return {};
        return layout;
    };
    // Expand indexed primvars directly into their destination, including mixed color and opacity domains.
    const auto expand = [&](const FetchedPrimvar &p, Layout target, auto write) {
        const auto emit = [&](uint32_t e, uint32_t i) { write(e, size_t(p.Indices ? p.Indices->Elements[i] : i) * p.ElementSize); };
        if (p.Interpolation == Interpolation::Constant || target.Domain != AttributeDomain::Corner || (p.Interpolation == Interpolation::FaceVarying && !job.LeftHanded)) {
            for (uint32_t e = 0; e < target.Count; ++e) emit(e, p.Interpolation == Interpolation::Constant ? 0u : e);
            return;
        }
        for (uint32_t f = 0; f < face_count; ++f) {
            for (uint32_t e = face_starts[f]; e < face_starts[f + 1]; ++e) {
                if (p.Interpolation == Interpolation::Uniform) emit(e, f);
                else if (p.Interpolation == Interpolation::Vertex) emit(e, data.FaceCorners[e]);
                else emit(e, source_corner(f, e - face_starts[f]));
            }
        }
    };
    const auto semantic = [&](const FetchedPrimvar &p) {
        if (!mesh.Subdivision) return SurfaceInterpolation::Automatic;
        switch (p.Interpolation) {
            case Interpolation::Constant: return SurfaceInterpolation::Constant;
            case Interpolation::Uniform: return SurfaceInterpolation::Uniform;
            case Interpolation::Vertex: return p.Varying ? SurfaceInterpolation::Varying : SurfaceInterpolation::Vertex;
            case Interpolation::FaceVarying: return SurfaceInterpolation::FaceVarying;
        }
    };
    const auto sharing = [&](const FetchedPrimvar &p, Layout layout) {
        std::vector<uint32_t> indices;
        if (mesh.Subdivision && p.Interpolation == Interpolation::FaceVarying) {
            indices.resize(layout.Count);
            expand(p, layout, [&](uint32_t e, size_t v) { indices[e] = uint32_t(v / p.ElementSize); });
        }
        return indices;
    };
    const auto components = [](const FetchedPrimvar &p) { return p.Values.Components * p.ElementSize; };

    if (job.FlatFaces && polygons) {
        HeldShading shading{.FlatFaces = std::vector<uint8_t>(face_count), .SharpEdges = std::vector<uint8_t>(corner_count), .AuthoredNormals = job.AuthoredNormals};
        const auto mark = [](std::span<uint8_t> flags, const std::optional<Array<int32_t>> &indices) {
            for (const auto i : indices ? indices->Elements : std::span<const int32_t>{}) {
                if (i >= 0 && size_t(i) < flags.size()) flags[i] = 1;
            }
        };
        mark(shading.FlatFaces, job.FlatFaces);
        mark(shading.SharpEdges, job.SharpEdges);
        if (job.NormalOffsets && job.NormalOffsets->Elements.size() == corner_count) {
            shading.CornerNormals = job.NormalOffsets->Elements | std::views::transform([](const Float2 &o) { return vec2{o[0], o[1]}; }) | std::ranges::to<std::vector>();
        }
        mesh.Attrs.Shading = std::move(shading);
    }
    const auto direction = [&](const FetchedPrimvar &p, size_t v) { return C.Direction(Float3{Component(p, v, 0), Component(p, v, 1), Component(p, v, 2)}); };
    if (polygons && job.Normals && components(*job.Normals) == 3u) {
        if (const auto layout = valid_layout(*job.Normals)) {
            auto &normals = mesh.Attrs.Normals.emplace(std::vector<vec3>(layout->Count), layout->Domain);
            expand(*job.Normals, *layout, [&](uint32_t e, size_t v) {
                const auto n = direction(*job.Normals, v);
                const float length = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
                normals.Values[e] = length > 0 ? n / length : vec3{0, 0, 1};
            });
        } else mesh.Faceted = true;
    }
    const auto opacity = std::ranges::find(job.Primvars, OpacityName, &FetchedPrimvar::Name);
    if (opacity != job.Primvars.end() && valid_layout(*opacity) && std::ranges::any_of(std::views::iota(size_t{0}, opacity->Values.Count()), [&](size_t v) { return Component(*opacity, v, 0) < 1.f; })) {
        for (auto &slot : mesh.Slots) slot.Translucent = FullMaterialPath(slot).empty();
    }

    // Expand sparse USD edge data in the mesh's incoming corner order, followed by loose edges.
    using EdgeValues = std::unordered_map<uint64_t, uint32_t>;
    const auto edge_attribute = [&](std::string_view name, AttributeType type, const EdgeValues &values) {
        auto &words = mesh.Attrs.Custom.emplace_back(AttributeNameOf(name), type, std::vector<uint32_t>{}, AttributeDomain::Edge).Words;
        words.reserve(corner_count + data.Edges.size());
        const auto append = [&](uint32_t a, uint32_t b) {
            const auto it = values.find(EdgeKey(a, b));
            words.push_back(it == values.end() ? 0u : it->second);
        };
        for (uint32_t f = 0; f < face_count; ++f) {
            const auto face = data.Face(f);
            auto prev = face.back();
            for (auto v : face) append(std::exchange(prev, v), v);
        }
        for (const auto &[a, b] : data.Edges) append(a, b);
    };
    if (mesh.Subdivision && job.CreaseIndices && job.CreaseLengths && job.CreaseSharpness) {
        const auto indices = job.CreaseIndices->Elements;
        const auto lengths = job.CreaseLengths->Elements;
        const auto sharpness = job.CreaseSharpness->Elements;
        const bool per_edge = sharpness.size() + lengths.size() == indices.size();
        if ((per_edge || sharpness.size() == lengths.size()) && std::ranges::all_of(lengths, [](int32_t n) { return n >= 2; }) &&
            std::ranges::fold_left(lengths, size_t{}, std::plus{}) == indices.size() && std::ranges::all_of(indices, [&](int32_t v) { return uint32_t(v) < point_count; })) {
            EdgeValues edges;
            edges.reserve(indices.size() - lengths.size());
            size_t at = 0, segment = 0;
            for (size_t i = 0; i < lengths.size(); ++i) {
                const auto chain = indices.subspan(at, lengths[i]);
                for (size_t j = 1; j < chain.size(); ++j, ++segment)
                    edges[EdgeKey(chain[j - 1], chain[j])] = std::bit_cast<uint32_t>(sharpness[per_edge ? segment : i]);
                at += chain.size();
            }
            if (!edges.empty()) edge_attribute(EdgeCreaseName, AttributeType::Float, edges);
        }
    }
    const auto listed = [&](std::string_view name, AttributeDomain domain, std::span<const int32_t> indices, std::span<const float> weights = {}) {
        const auto count = domain == AttributeDomain::Vertex ? point_count : face_count;
        const auto type = weights.empty() ? AttributeType::Bool : AttributeType::Float;
        auto &words = mesh.Attrs.Custom.emplace_back(AttributeNameOf(name), type, std::vector<uint32_t>(count), domain).Words;
        for (size_t i = 0; i < indices.size(); ++i)
            if (uint32_t(indices[i]) < count) words[indices[i]] = weights.empty() ? 1u : std::bit_cast<uint32_t>(weights[i]);
    };
    if (mesh.Subdivision) {
        if (job.CornerIndices && job.CornerSharpness && !job.CornerIndices->Elements.empty() && job.CornerIndices->Elements.size() == job.CornerSharpness->Elements.size())
            listed(VertexCreaseName, AttributeDomain::Vertex, job.CornerIndices->Elements, job.CornerSharpness->Elements);
        if (job.Holes && !job.Holes->Elements.empty()) listed(HoleName, AttributeDomain::Face, job.Holes->Elements);
    }

    const auto taken = [&](std::string_view name) { return std::ranges::contains(mesh.Attrs.Custom, AttributeNameOf(name), &CustomAttribute::Name); };
    std::vector<std::string> left_out;
    for (const auto &p : job.Primvars) {
        const auto n = components(p);
        const bool integral = p.Values.Type == AttributeType::Int || p.Values.Type == AttributeType::Bool;
        if (p.Name.size() >= sizeof(AttributeName)) {
            left_out.push_back(std::format("the primvar {}, whose name is longer than {} characters", p.Name, sizeof(AttributeName) - 1u));
            continue;
        }
        // Prefer subdivision attributes on name collisions and import other primvars by name.
        if (taken(p.Name)) {
            left_out.push_back(std::format("the primvar {}, whose name conflicts with another attribute", p.Name));
            continue;
        }
        const auto layout = valid_layout(p);
        if (!layout) {
            left_out.push_back(std::format("the primvar {}, whose element count does not match its interpolation", p.Name));
            continue;
        }
        if (n > 4u || (integral && n != 1u)) {
            left_out.push_back(std::format("the primvar {} of {} components", p.Name, n));
            continue;
        }
        const bool tangents = polygons && p.Name == TangentName && n == 4u;
        const auto target = tangents ? Layout{corner_count, AttributeDomain::Corner} : *layout;
        auto attribute = NumericAttribute(p, target.Count, n, target.Domain, [&](auto write) { expand(p, target, write); });
        if (tangents) {
            for (size_t i = 0; i < attribute.Words.size(); i += 4u) {
                Float3 tangent;
                std::memcpy(&tangent, &attribute.Words[i], sizeof tangent);
                const auto t = C.Direction(tangent);
                std::memcpy(&attribute.Words[i], &t, sizeof t);
            }
        }
        if (attribute.Domain == AttributeDomain::Corner && std::ranges::contains(job.EdgePrimvars, p.Name, &Token::Text)) attribute.Domain = AttributeDomain::Edge;
        if (attribute.Domain != AttributeDomain::Edge && !tangents) attribute.Interpolation = semantic(p);
        attribute.OnCorners = tangents || (p.TexcoordRole && attribute.Type == AttributeType::Vec2 && polygons);
        if (attribute.Interpolation == SurfaceInterpolation::FaceVarying) mesh.Attrs.Custom.emplace_back(AttributeNameOf(CornerIndexName(p.Name)), AttributeType::Int, sharing(p, *layout), AttributeDomain::Corner, SurfaceInterpolation::FaceVarying);
        // Append loose-edge values after corners with zero for missing entries.
        if (attribute.Domain == AttributeDomain::Edge && polygons && !data.Edges.empty()) {
            const auto loose = std::ranges::find(job.LooseEdgeValues, p.Name, &std::pair<std::string, FetchedValues>::first);
            const bool held = loose != job.LooseEdgeValues.end() && loose->second.Count() == data.Edges.size() && loose->second.Components == n;
            for (size_t k = 0; k < data.Edges.size(); ++k) {
                for (uint32_t c = 0; c < n; ++c) attribute.Words.push_back(NumericWord(attribute.Type, held ? loose->second.At(k, c) : 0.0));
            }
        }
        mesh.Attrs.Custom.push_back(std::move(attribute));
    }

    for (const auto &set : job.ElementSets) {
        if (set.Name.size() >= sizeof(AttributeName) || taken(set.Name)) {
            left_out.push_back(std::format("the GeomSubset {}, whose name is too long or names another attribute", set.Name));
            continue;
        }
        const auto indices = set.Indices.Elements;
        if (set.Domain == AttributeDomain::Edge) {
            EdgeValues edges;
            for (size_t k = 0; k + 1 < indices.size(); k += 2) edges[EdgeKey(indices[k], indices[k + 1])] = 1u;
            edge_attribute(set.Name, AttributeType::Bool, edges);
        } else listed(set.Name, set.Domain, indices);
    }

    if (!job.SubsetFaces.empty()) {
        const PointView shape{mesh.Attrs.PointData};
        mesh.FaceSlots.assign(polygons ? face_count : point_count, 0u);
        for (const auto &[slot, faces] : job.SubsetFaces) {
            for (const auto face : faces.Elements) {
                if (face < 0) continue;
                if (shape && shape->Basis != PointBasis::Points) {
                    if (uint32_t(face) >= shape->Curves) continue;
                    const auto s = shape.Strands()[face];
                    std::fill_n(mesh.FaceSlots.begin() + s.First, s.Count, slot);
                } else if (size_t(face) < mesh.FaceSlots.size()) mesh.FaceSlots[face] = slot;
            }
        }
    }
    if (job.Splats) {
        mesh.Splats = std::move(job.Splats);
        mesh.Splats->Attributes = std::move(mesh.Attrs.Custom);
    }
    if (!left_out.empty()) {
        std::string text;
        for (const auto &line : left_out) text += (text.empty() ? "" : ", ") + line;
        return std::unexpected{std::format("leaves out {}", text)};
    }
    return {};
}
} // namespace

bool IsSplatCloud(Prim prim) {
    const auto type = TypeName(prim);
    const bool splats = type == "ParticleField3DGaussianSplat";
    return (splats || type == "ParticleField") && !HasApiSchema(prim, "ParticleFieldKernelConstantSurfletAPI") &&
        (splats || HasApiSchema(prim, "ParticleFieldKernelGaussianEllipsoidAPI") || HasApiSchema(prim, SurfletKernel));
}

std::optional<SplatSource> ReadSplats(Prim prim, const Conversion &C, Time time, const std::function<void(std::string)> &problem) {
    const auto positions = PreciseArray<Float3, Half3>(prim, "positions", time);
    if (!positions) return {};
    const auto count = SizeOf(*positions);
    // Ignore an array shorter than the positions and the end of a longer one.
    const auto read = [&]<typename Full, typename Reduced>(std::type_identity<Precise<Full, Reduced>>, const std::string &name, size_t stride = 1) {
        auto values = PreciseArray<Full, Reduced>(prim, name, time);
        if (values && SizeOf(*values) / stride < count) values.reset();
        return values;
    };
    using Vectors = std::type_identity<Precise<Float3, Half3>>;
    // Resolve the array type once for all splats.
    const auto each = [](const auto &values, auto convert) {
        return std::visit([&](const auto &array) -> std::function<decltype(convert(array.Elements[0]))(uint32_t)> { return [array, convert](uint32_t i) { return convert(array.Elements[i]); }; }, values);
    };
    const auto held = [&](const std::string &name, const Precise<Float3, Half3> &values) { return *AttributeOf(prim, std::holds_alternative<Array<Float3>>(values) ? name : name + "h"); };
    const auto point = [C](const auto &p) { return C.Point({float(p[0]), float(p[1]), float(p[2])}); };
    const auto scale = float(C.Scale);
    const vec3 scales{scale, scale, HasApiSchema(prim, SurfletKernel) ? 0.f : scale};

    SplatSource source{.Count = uint32_t(count), .Position = each(*positions, point)};
    if (TokenOf(prim, "sortingModeHint", "zDepth") != "zDepth") source.Flags |= SplatByDistance;
    // The first sample orders the splats of every sample.
    if (const auto times = TimeSamples(held("positions", *positions)); !times.empty() && time != times.front()) {
        if (const auto places = PreciseArray<Float3, Half3>(prim, "positions", times.front()); places && SizeOf(*places) == count) source.Place = each(*places, point);
    }
    if (const auto values = read(std::type_identity<Precise<Quatf, Quath>>{}, "orientations")) source.Rotation = each(*values, [C](const auto &q) { return C.FrameRotation({float(q.Real), float(q.Imaginary[0]), float(q.Imaginary[1]), float(q.Imaginary[2])}); });
    else if (C.ZUp) source.Rotation = [C](uint32_t) { return C.FrameRotation({}); };
    if (const auto values = read(Vectors{}, "scales")) source.Scale = each(*values, [scales](const auto &s) { return vec3{float(s[0]), float(s[1]), float(s[2])} * scales; });
    else if (scales != vec3{1}) source.Scale = [scales](uint32_t) { return scales; };
    if (const auto values = read(std::type_identity<Precise<float, Half>>{}, "opacities")) source.Opacity = each(*values, [](auto a) { return float(a); });

    const auto degree = Read<int32_t>(prim, "radiance:sphericalHarmonicsDegree", 3);
    if (degree < 0) return source;
    const std::string harmonics{"radiance:sphericalHarmonicsCoefficients"};
    const auto stride = (size_t(degree) + 1u) * (size_t(degree) + 1u);
    const auto values = read(Vectors{}, harmonics, stride);
    if (!values) return source;
    const auto space = mx::SpaceName(MetadataToken(held(harmonics, *values), "colorSpace").value_or("sRGB"));
    if (space == mx::SpaceName("lin_rec709_scene")) source.Flags |= SplatLinear;
    else if (space != mx::SrgbTexture) problem(std::format("Splat colors in color space '{}' read as sRGB", space));
    source.HarmonicCount = uint32_t(std::min(stride, size_t(MaxHarmonics)));
    source.Harmonics = std::visit(
        [&](const auto &array) -> decltype(source.Harmonics) {
            return [array, stride, turned = C.ZUp](uint32_t i, std::span<vec3> out) {
                std::ranges::transform(array.Elements.subspan(i * stride, out.size()), out.begin(), [](const auto &c) { return vec3{float(c[0]), float(c[1]), float(c[2])}; });
                if (!turned) return;
                GpuArray<vec3, MaxHarmonics> coefficients{};
                std::ranges::copy(out, &coefficients[0]);
                coefficients = RotateHarmonics(coefficients, uint32_t(out.size()), [](float x, float y, float z) { return vec3{x, -z, y}; });
                std::copy_n(&coefficients[0], out.size(), out.begin());
            };
        },
        *values
    );
    return source;
}

std::optional<CustomAttribute> ShapeAttribute(const Primvar &pv) {
    if (pv.Interpolation != "constant" || !TimeSamples(pv.Value).empty() || (pv.Indices && !TimeSamples(*pv.Indices).empty())) return {};
    const auto fetched = FetchPrimvar(pv);
    return fetched ? PointAttribute(*fetched, 1) : std::nullopt;
}

void PartitionInstances(PointInstancer &data) {
    for (auto &part : data.Points) part.Rows.clear();
    std::set<int64_t> hidden(data.Inactive.begin(), data.Inactive.end());
    hidden.insert_range(data.Invisible);
    for (uint32_t i = 0; i < data.Placements.size(); ++i) {
        const auto &row = data.Placements[i];
        if (uint32_t(row.Slot) < data.Points.size() && !hidden.contains(row.Id)) data.Points[row.Slot].Rows.push_back(i);
    }
}

bool UsesOrientationsf(Prim prim) {
    const auto attr = AttributeOf(prim, "orientationsf");
    if (!attr) return false;
    const auto times = TimeSamples(*attr);
    const auto first = GetArray<Quatf>(*attr, times.empty() ? Time{} : Time{times.front()});
    return first && !first->Elements.empty();
}

std::expected<PointInstancer, std::string> SampleInstances(const Stage &stage, std::string_view path, double time, bool motion, Time base) {
    const auto at = PrimAt(stage, path);
    if (!at || TypeName(*at) != "PointInstancer") return std::unexpected{"is not a PointInstancer"};
    const auto prim = *at;
    const Conversion c{.Scale = MetersPerUnit(stage), .ZUp = UpAxis(stage) == "Z"};
    PointInstancer data;
    if (const auto rel = RelationshipOf(prim, "prototypes")) {
        for (size_t i = 0, count = Targets(*rel).size(); i < count; ++i)
            data.Points.push_back({.Slot = uint32_t(i), .Prototype = NoIndex});
    }
    const auto indices = GetArray<int32_t>(prim, "protoIndices", time);
    const size_t count = indices ? indices->Elements.size() : 0;
    const auto ids = GetArray<int64_t>(prim, "ids", time);
    data.HasIds = ids && !ids->Elements.empty();
    if (data.HasIds && ids->Elements.size() != count) return std::unexpected{"has mismatched ids"};
    if (auto hidden = GetArray<int64_t>(prim, "invisibleIds", time)) data.Invisible.assign_range(hidden->Elements);
    if (auto inactive = Metadata(prim, "inactiveIds"); inactive && inactive->Type == UsdStorageInt64) {
        data.Inactive.resize(inactive->Bytes.size() / sizeof(int64_t));
        if (!data.Inactive.empty()) std::memcpy(data.Inactive.data(), inactive->Bytes.data(), inactive->Bytes.size());
    }
    const bool full = UsesOrientationsf(prim);
    const auto rotation = full ? "orientationsf" : "orientations";
    const double anchor = base.value_or(time);
    auto linear = motion ? MotionAt(prim, "positions", anchor, count) : Motion{};
    auto angular = motion ? MotionAt(prim, rotation, anchor, count, true) : Motion{};
    const auto dt = float((time - anchor) / TimeCodesPerSecond(stage));
    linear.Seconds += dt;
    angular.Seconds += dt;
    // The OpenUSD transform helper uses all three lower samples when either derivative is valid.
    const auto sample = [&](std::string_view name) {
        if (linear.Velocity || angular.Velocity)
            if (const auto range = Brackets(prim, name, anchor)) return range->Lower;
        return time;
    };
    const auto positions = GetArray<Float3>(prim, "positions", sample("positions"));
    if (!indices || !positions || positions->Elements.size() != count || count > UINT32_MAX)
        return std::unexpected{std::format("at code {} needs matching protoIndices and positions. OpenUSD resolved {} indices and {} positions. Check the arrays at that time code.", time, indices ? std::to_string(count) : "no", positions ? std::to_string(positions->Elements.size()) : "no")};
    const auto scales = GetArray<Float3>(prim, "scales", sample("scales"));
    const auto qf = full ? GetArray<Quatf>(prim, rotation, sample(rotation)) : std::nullopt;
    const auto qh = !full ? GetArray<Quath>(prim, rotation, sample(rotation)) : std::nullopt;
    const auto valid = [count](const auto &a) { return a && a->Elements.size() == count; };
    for (const auto &pv : PrimvarsOf(PrimChain(stage, path))) {
        if (const auto fetched = FetchPrimvar(pv, time))
            if (auto a = PointAttribute(*fetched, uint32_t(count))) data.Attributes.push_back(std::move(*a));
    }
    data.Placements.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        quat q{1, 0, 0, 0};
        if (valid(qf)) q = c.Rotation(qf->Elements[i]);
        else if (valid(qh)) {
            const auto &h = qh->Elements[i];
            q = c.Rotation({{float(h.Imaginary[0]), float(h.Imaginary[1]), float(h.Imaginary[2])}, float(h.Real)});
        }
        if (angular.Velocity) {
            const auto axis = c.Rotate(angular.Velocity->Elements[i]);
            const vec3 v{axis[0], axis[1], axis[2]};
            const auto speed = Length(v);
            if (speed > 0) q = numeric::AngleAxis(speed * angular.Seconds * std::numbers::pi_v<float> / 180, v / speed) * q;
        }
        q = Dot(q, q) > 0 ? Normalize(q) : quat{1, 0, 0, 0};
        const ::Transform pose{linear.Point(c, positions->Elements[i], i), q, valid(scales) ? c.ScaleFactors(scales->Elements[i]) : vec3{1}};
        data.Placements.push_back({pose, indices->Elements[i], data.HasIds ? ids->Elements[i] : int64_t(i)});
    }
    return data;
}

bool SamplePoints(const Stage &stage, std::string_view path, Time time, bool motion, std::span<Vertex> vertices, Time base) {
    const auto prim = PrimAt(stage, path);
    if (!prim) return false;
    Motion movement;
    const auto points = MeshPoints(*prim, time, motion, base, movement);
    if (!points || points->Elements.size() != vertices.size()) return false;
    const Conversion c{.Scale = MetersPerUnit(stage), .ZUp = UpAxis(stage) == "Z"};
    for (size_t i = 0; i < vertices.size(); ++i) vertices[i].Position = movement.Point(c, points->Elements[i], i);
    return true;
}

std::expected<SceneMesh, std::string> SampleMesh(const Stage &stage, std::string_view path, double time, bool motion, Time base) {
    Reader reader{.S = stage, .C = {.Scale = MetersPerUnit(stage), .ZUp = UpAxis(stage) == "Z"}, .Timing = {}, .Sample = time, .Base = base, .UseMotion = motion};
    reader.Chain = PrimChain(stage, path);
    reader.Out.Nodes.emplace_back();
    if (reader.Chain.empty()) return std::unexpected{"Missing geometry prim"};
    const auto type = TypeName(reader.Chain.back());
    if (type == "Volume") {
        reader.ReadVolume(reader.Chain.back(), reader.Out.Nodes.front());
        return std::move(reader.Out.Meshes.front());
    }
    const auto kind = type == "Mesh" ? MeshKind::Polygons : type == "Points" ? MeshKind::Points :
        IsSplatCloud(reader.Chain.back())                                    ? MeshKind::Splats :
                                                                               MeshKind::Curves;
    if ((kind == MeshKind::Curves && type != "BasisCurves" && type != "HermiteCurves") || !reader.ReadMesh(reader.Chain.back(), reader.Out.Nodes.front(), kind)) return std::unexpected{"Expected a point-based prim"};
    auto &mesh = reader.Out.Meshes.front();
    if (auto ok = Convert(reader.Jobs.front(), mesh, reader.C); !ok && !ok.error().starts_with("leaves out")) return std::unexpected{ok.error()};
    return std::move(mesh);
}

std::expected<Scene, std::string> ReadScene(const Stage &stage, std::string_view root, std::optional<double> origin) {
    Reader reader{.S = stage, .C = {.Scale = MetersPerUnit(stage), .ZUp = UpAxis(stage) == "Z"}, .Timing = TimeOf(stage), .Root = std::string{root}};
    // A clip edit may move the first sample in a stage with an inferred range.
    if (origin) reader.Timing.Start = *origin;
    reader.Out.Animation.Time = reader.Timing;
    reader.VisitToward(Root(stage));
    if (!root.empty()) {
        for (auto &node : reader.Out.Nodes) node.Dropped |= node.Prototype == NoIndex && !HasPrefix(node.Path, root);
    }
    if (reader.Out.Nodes.empty() && reader.Out.Outputs.empty() && reader.Out.Collections.empty() && !reader.Out.DomeLight) return std::unexpected{std::string{"the stage holds nothing to import"}};
    for (const auto &field : reader.FieldPrims)
        if (!reader.Fields.contains(field)) reader.Problem(std::format("{} is left out because no volume reads it", field));
    // Convert arrays on workers and release them on the stage thread.
    std::vector<std::expected<void, std::string>> converted(reader.Jobs.size());
    ParallelFor(uint32_t(reader.Jobs.size()), [&](uint32_t i) { converted[i] = Convert(reader.Jobs[i], reader.Out.Meshes[reader.Jobs[i].Mesh], reader.C); });
    auto &scene = reader.Out;
    for (uint32_t i = 0; i < converted.size(); ++i) {
        if (converted[i]) continue;
        const auto &job = reader.Jobs[i];
        // Preserve valid meshes even if some primvars fail to convert.
        if (converted[i].error().starts_with("leaves out")) {
            scene.Problems.push_back(std::format("The mesh {} {}", scene.Meshes[job.Mesh].Path, converted[i].error()));
            continue;
        }
        scene.Problems.push_back(std::format("The mesh {} {}, so it is left out", scene.Meshes[job.Mesh].Path, converted[i].error()));
        scene.Meshes[job.Mesh] = SceneMesh{};
        for (auto &node : scene.Nodes) {
            if (const auto *mesh = std::get_if<uint32_t>(&node.Content); mesh && *mesh == job.Mesh) node.Content = std::monostate{};
        }
    }
    reader.Jobs.clear();
    const auto mesh_of = [&](std::string_view path) -> std::optional<MeshRef> {
        const auto found = reader.Gprims.find(path);
        if (found == reader.Gprims.end()) return {};
        const auto [mesh, node] = found->second;
        if (scene.Meshes[mesh].Data.Positions.empty()) return {};
        return MeshRef{mesh, node, uint32_t(scene.Meshes[mesh].Data.Positions.size())};
    };
    ReadSkins(stage, reader.Bindings, mesh_of, reader.C, scene.Animation, [&](std::string text) { reader.Problem(std::move(text)); });
    const auto read = BindingReads(scene.Animation);
    for (const auto &[type, path, read_path] : reader.SkeletalPrims) {
        if (!read.contains(path) && !read.contains(read_path)) reader.Problem(std::format("The {} {} is read by no skeleton or mesh binding, so it is left out", type, path));
    }
    // An unanimated single joint at the origin with no skins or children represents blend weights only.
    for (uint32_t s = 0; s < scene.Animation.Skeletons.size(); ++s) {
        const auto &skeleton = scene.Animation.Skeletons[s];
        const auto of_skeleton = [s](const auto &x) { return x.Skeleton == s; };
        if (!skeleton.SkinSlots.empty() || !std::ranges::any_of(scene.Animation.BlendShapes, of_skeleton)) continue;
        if (skeleton.Joints.size() > 1u || !skeleton.Tracks.empty() || std::ranges::any_of(skeleton.Rest, [](const Transform &t) { return t != Transform{}; })) continue;
        if (std::ranges::contains(scene.Nodes, skeleton.Node, &SceneNode::Parent)) continue;
        scene.Nodes[skeleton.Node].Content = std::monostate{};
        scene.Nodes[skeleton.Node].Dropped = true;
    }
    // Only the geometry source owns vertex blocks. Placement and animation follow each bound node.
    for (uint32_t i = 0; i < scene.Animation.Skins.size(); ++i) {
        const auto &skin = scene.Animation.Skins[i];
        if (!skin.Deform.Joints.empty()) scene.Meshes[skin.Mesh].Skin = i;
    }
    for (uint32_t i = 0; i < scene.Animation.BlendShapes.size(); ++i) {
        const auto &shapes = scene.Animation.BlendShapes[i];
        if (shapes.Targets.TargetCount) scene.Meshes[shapes.Mesh].BlendShapes = i;
    }
    ReadPhysics(stage, reader.C, reader.PhysicsPrims, scene);
    ReadAudio(stage, reader.Timing, reader.C, reader.SoundPrims, scene);
    ReadVariants(stage, reader.VariantPrims, scene);
    for (const auto &[text, count] : reader.ProblemCounts) scene.Problems.push_back(count > 1u ? std::format("{} ({} prims)", text, count) : text);
    return std::move(reader.Out);
}
} // namespace usd
