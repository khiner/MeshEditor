#include "usd/Scene.h"
#include "mesh/PointGeometry.h"
#include "usd/CameraFields.h"
#include "usd/Conversion.h"
#include "usd/Geom.h"
#include "usd/TransformOps.h"

#include "Parallel.h"
#include "TransformMath.h"
#include "materialx/Library.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <numbers>
#include <ranges>
#include <set>
#include <unordered_map>

namespace usd {
namespace {
template<typename T> T Read(Prim prim, std::string_view name, T fallback, Time time = {}) { return Get<T>(prim, name, time).value_or(fallback); }
// Prefer double to float attributes.
double ReadNumber(Prim prim, std::string_view name, double fallback, Time time = {}) {
    const auto attribute = AttributeOf(prim, name);
    if (!attribute) return fallback;
    if (const auto value = Get<double>(*attribute, time)) return *value;
    if (const auto value = Get<float>(*attribute, time)) return *value;
    return fallback;
}

using ArrayValues = std::variant<Array<float>, Array<Float2>, Array<Float3>, Array<Float4>, Array<double>, Array<Double2>, Array<Double3>, Array<Double4>, Array<Half>, Array<Half2>, Array<Half3>, Array<Half4>, Array<int32_t>, Array<bool>, Array<uint8_t>, Array<uint32_t>>;
struct FetchedValues {
    std::optional<ArrayValues> Elements;
    std::vector<float> Single;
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
            if constexpr (ComponentsOf<T> == 1) values.Single = {float(*value)};
            else
                for (const auto component : *value) values.Single.push_back(float(component));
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

// Fetch geometry arrays on the stage thread for worker conversion.
struct Bracket {
    double Lower, Upper;
    bool operator==(const Bracket &) const = default;
};
std::optional<Bracket> Brackets(Prim prim, std::string_view name, Time time) {
    const auto attr = AttributeOf(prim, name);
    if (!time || !attr) return {};
    Bracket range{};
    if (!usd_brackets(prim.Owner->Handle.get(), attr->Index, *time, &range.Lower, &range.Upper)) return {};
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

GeometrySamples SamplesOf(Prim prim, std::span<const Primvar> primvars = {}) {
    GeometrySamples result;
    const auto add = [&](std::optional<Attribute> attr, bool points = false, bool widths = false) {
        if (!attr) return;
        auto times = TimeSamples(*attr);
        if (times.empty()) return;
        result.Times.append_range(times);
        result.PointsOnly &= points;
        result.WidthsOnly &= widths;
    };
    for (const auto &name : PropertyNames(prim)) {
        static constexpr std::string_view streams[]{"points", "curveVertexCounts", "tangents", "widths", "faceVertexCounts", "faceVertexIndices", "normals", "holeIndices", "creaseIndices", "creaseLengths", "creaseSharpnesses", "cornerIndices", "cornerSharpnesses", "velocities", "accelerations", "positions", "orientations", "orientationsf", "scales", "angularVelocities", "ids", "protoIndices", "invisibleIds"};
        if (!std::ranges::contains(streams, name) && !name.starts_with("mesheditor:")) continue;
        add(AttributeOf(prim, name), name == "points" || name == "velocities" || name == "accelerations", name == "widths");
    }
    for (const auto &pv : primvars) {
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

struct MeshJob {
    uint32_t Mesh;
    Array<Float3> Points;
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
        SourceDomain Domain;
        Array<int32_t> Indices; // Faces or points, or point pairs for edges
    };
    std::vector<ElementSet> ElementSets;
    bool DisplayVertexColors{false}; // Map varying displayColor and displayOpacity to Colors0 for unbound or multiplicative materials.
};

// Append Cylinder_1 and Capsule_1 after ShapeType values.
constexpr std::array ShapeTypes{"Cube", "Sphere", "Cylinder", "Cone", "Capsule", "Plane", "Cylinder_1", "Capsule_1"};
constexpr std::array LightTypes{"DistantLight", "SphereLight", "RectLight", "DiskLight", "CylinderLight"};

struct Reader {
    const Stage &S;
    Conversion C;
    Scene Out;
    std::vector<MeshJob> Jobs;
    struct GeometryRead {
        uint32_t Index;
        std::vector<Prim> Chain;
    };
    std::map<std::string, std::vector<GeometryRead>, std::less<>> MeshBySource, ShapeBySource;
    std::map<std::string, std::pair<uint32_t, uint32_t>, std::less<>> Gprims;
    std::map<std::string, uint32_t, std::less<>> PrototypeByPath;
    std::map<std::string, uint32_t, std::less<>> ProblemCounts;
    std::vector<Prim> Chain;
    std::unordered_map<int32_t, std::vector<std::string>> Names; // Property names by prim index.
    StageTime Timing;
    Time Sample{}, Base{};
    bool UseMotion{true};
    bool Sampling{false}; // Sample reads repeat default-time diagnostics.
    // Expand instances under or containing a SkelRoot at instance paths for skinning.
    std::vector<SkeletonBinding> Bindings;
    uint32_t SkelRootDepth{0};
    std::vector<std::pair<std::string, std::string>> Proxies; // Prototype and instance paths, innermost last
    std::map<std::string, bool, std::less<>> HoldsSkelRoot;
    std::vector<PhysicsPrim> PhysicsPrims;
    std::vector<SoundPrim> SoundPrims;
    std::vector<VariantPrim> VariantPrims;
    std::vector<std::array<std::string, 3>> SkeletalPrims;
    std::map<std::string, bool, std::less<>> ColorMultiplied;
    std::vector<std::pair<std::string, uint32_t>> LightPrims;
    std::string DomePath;
    std::string Root;
    bool Reached{false};

    void Problem(std::string text) {
        if (!Sampling) ++ProblemCounts[std::move(text)];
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
    void ReadTransform(Prim prim, SceneNode &node) {
        const auto order = GetArray<Token>(prim, "xformOpOrder");
        if (!order) return;
        TransformStack stack;
        const auto ops = EffectiveOrder(*order);
        node.Local.Reset = ops.size() != order->size();
        std::vector<std::string_view> names;
        bool compact = !ops.empty();
        Transform trs;
        int prior = -1;
        for (const auto &token : ops) {
            const auto name = OpProperty(token);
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
            bool sampled = false;
            const auto times = SampleTimes(std::array{attr}, Timing, sampled);
            if (sampled) Problem("Sampled a transform spline at the display rate on " + node.Path);
            AnimationChannel ch{};
            ch.Times.reserve(times.size());
            if (op.Precision == OpPrecision::Double) ch.Wide.reserve(times.size() * width);
            else ch.Values.reserve(times.size() * width);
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
                if (op.Precision == OpPrecision::Double) ch.Wide.append_range(v);
                else ch.Values.append_range(v);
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
                pack(ch.Wide);
                ch.Wide.shrink_to_fit();
            }
            // Keep explicit identity operations, nonstandard precisions and any non-TRS ordering editable.
            const int slot = CompactOffset(k);
            compact = compact && !inv && slot > prior && op.Suffix.empty() && !op.Default.empty() && ch.Blocks.empty() &&
                op.Precision == CompactPrecision(k) && (!ch.Times.empty() || op.Default != IdentityValue(k)) &&
                FitsCompact(k, op.Default) && FitsCompact(k, ch.Wide);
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
                node.Tracks.push_back(std::move(ch));
            }
            stack.Values.push_back(std::move(op));
        }
        if (compact) {
            node.Local.Base = trs;
            for (auto &ch : node.Tracks) {
                ch.Target.Offset = CompactOffset(stack.Find(ch.Target.Offset)->Kind);
                if (!ch.Wide.empty()) {
                    ch.Values.assign(ch.Wide.begin(), ch.Wide.end());
                    ch.Wide = std::vector<double>{};
                }
            }
        } else node.Local.Stack = std::move(stack);
    }

    // Defer node creation until a descendant requires it.
    struct Pending {
        Prim P;
        Matrix4 Local, World; // World coordinates relative to prototype or stage

        uint32_t Node{NoIndex};
        bool Invisible;
        bool Excluded{false}; // Hidden collider from excluded purpose
    };
    std::vector<Pending> Stack;
    uint32_t CurrentPrototype{NoIndex};

    void AddNode(Pending &pending, uint32_t parent) {
        pending.Node = uint32_t(Out.Nodes.size());
        Out.Nodes.push_back({.Path = ProxyPath(Path(pending.P)), .Name = DisplayName(pending.P), .Parent = parent, .Prototype = CurrentPrototype, .Transform = ToMat4(C.Transform(pending.Local)), .Invisible = pending.Invisible});
        ReadTransform(pending.P, Out.Nodes.back());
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

    MaterialSlot SlotOf(std::span<const Prim> chain, bool double_sided) {
        return {MaterialOpinions(chain, NamesOf(chain)), double_sided};
    }

    std::optional<FetchedPrimvar> FetchPrimvar(const Primvar &primvar, Time time = {}) {
        auto values = Fetch(primvar.Value, time);
        if (!values) return {};
        FetchedPrimvar fetched{.Name = primvar.Name, .TexcoordRole = TypeName(primvar.Value).starts_with("texCoord"), .Interpolation = InterpolationOf(primvar.Interpolation), .ElementSize = std::max(primvar.ElementSize, 1u), .Values = std::move(*values)};
        fetched.Varying = primvar.Interpolation == "varying";
        if (primvar.Indices && IsAuthored(*primvar.Indices)) fetched.Indices = GetArray<int32_t>(*primvar.Indices, time);
        return fetched;
    }

    bool MultipliesDisplayColor(const std::string &material) {
        if (const auto found = ColorMultiplied.find(material); found != ColorMultiplied.end()) return found->second;
        const auto prim = PrimAt(S, material);
        const auto surface = prim ? SurfaceOf(*prim) : std::nullopt;
        bool multiplies = false;
        if (surface) {
            const auto source = SourceOf(surface->Owner, TokenOf(surface->Owner, "info:id") == "ND_surface_unlit" ? "inputs:emission_color" : "inputs:base_color");
            const auto *product = std::get_if<ShaderOutput>(&source);
            const auto factor = product ? SourceOf(product->Owner, "inputs:in2") : InputSource{};
            const auto *reader = std::get_if<ShaderOutput>(&factor);
            const auto geomprop = reader ? AttributeOf(reader->Owner, "inputs:geomprop") : std::nullopt;
            const auto fallback = reader ? AttributeOf(reader->Owner, "inputs:default") : std::nullopt;
            const auto unit = fallback ? Get<Float3>(*fallback) : std::nullopt;
            multiplies = product && TokenOf(product->Owner, "info:id") == "ND_multiply_color3" && reader && TokenOf(reader->Owner, "info:id") == "ND_geompropvalue_color3" && geomprop && Get<std::string>(*geomprop) == "displayColor" && unit && *unit == Float3{1, 1, 1};
        }
        return ColorMultiplied.emplace(material, multiplies).first->second;
    }

    void ReadGprimColors(MeshJob &job, std::span<const Primvar> primvars, std::span<MaterialSlot> slots, Time time = {}) {
        const auto find = [&](std::string_view name) { return std::ranges::find(primvars, name, &Primvar::Name); };
        const auto color = find("displayColor"), opacity = find("displayOpacity");
        const bool unbound = std::ranges::all_of(slots, [](const MaterialSlot &slot) { return FullMaterialPath(slot).empty(); });
        std::optional<FetchedPrimvar> fetched_color = color != primvars.end() ? FetchPrimvar(*color, time) : std::nullopt, fetched_opacity = opacity != primvars.end() ? FetchPrimvar(*opacity, time) : std::nullopt;
        const auto single = [](const std::optional<FetchedPrimvar> &p) { return p && p->Interpolation == Interpolation::Constant && p->Values.Count() >= 1u; };
        // Use the mesh color set when all bound materials multiply by displayColor.
        const bool multiplied = !unbound && (fetched_color || fetched_opacity) && std::ranges::all_of(slots, [&](const MaterialSlot &slot) { return MultipliesDisplayColor(FullMaterialPath(slot)); });
        const auto animated = [&](const auto &it) { return it != primvars.end() && !TimeSamples(it->Value).empty(); };
        if (multiplied || (unbound && (animated(color) || animated(opacity) || (fetched_color && !single(fetched_color)) || (fetched_opacity && !single(fetched_opacity))))) {
            job.DisplayVertexColors = true;
            for (auto &slot : slots) slot.DisplayColor = {1, 1, 1, 1};
        } else if (unbound) {
            for (auto &slot : slots) {
                if (single(fetched_color) && fetched_color->Values.Components >= 3u) slot.DisplayColor = {float(fetched_color->Values.At(0, 0)), float(fetched_color->Values.At(0, 1)), float(fetched_color->Values.At(0, 2)), slot.DisplayColor.w};
                if (single(fetched_opacity)) slot.DisplayColor.w = float(fetched_opacity->Values.At(0, 0));
            }
            return;
        }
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
            if (TypeName(*a) != TypeName(*b) || MetadataToken(*a, "interpolation") != MetadataToken(*b, "interpolation")) return false;
            const auto times = TimeSamples(*a);
            if (times != TimeSamples(*b) || !ValuesEqual(*a, *b)) return false;
            return std::ranges::all_of(times, [&](Time time) { return ValuesEqual(*a, *b, time); });
        };
        const auto a = source.back(), b = target.back();
        if (TypeName(a) != TypeName(b)) return false;
        constexpr std::array attributes{
            "points", "normals", "orientation", "faceVertexCounts", "faceVertexIndices", "curveVertexCounts", "type", "basis", "wrap", "tangents", "ids", "widths", "subdivisionScheme",
            "interpolateBoundary", "faceVaryingLinearInterpolation", "triangleSubdivisionRule", "creaseIndices", "creaseLengths", "creaseSharpnesses",
            "cornerIndices", "cornerSharpnesses", "holeIndices", "size", "radius", "radiusBottom", "radiusTop", "height", "width", "length", "axis",
            "mesheditor:looseEdges", "mesheditor:edgePrimvars", "mesheditor:flatFaces", "mesheditor:sharpEdges", "mesheditor:normalOffsets",
            "mesheditor:authoredNormals", "mesheditor:subdivisionLevels"
        };
        for (const auto name : attributes) {
            if (!same_attribute(AttributeOf(a, name), AttributeOf(b, name))) return false;
        }
        const auto primvars = PrimvarsOf(source, NamesOf(source)), other_primvars = PrimvarsOf(target, NamesOf(target));
        // Store bind transforms per placement and joint indices and weights per geometry.
        const auto geometry_primvar = [](const Primvar &p) { return p.Name != "skel:geomBindTransform"; };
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
            if (auto kept = Keep(child, *NamesOf(std::span{&child, 1u}).front()); HoldsData(kept) || IsElementSet(child)) node.Kept.Prims.emplace(Path(child), std::move(kept));
            read(child);
        }
    }

    MaterialSlot ReadSubsetSlot(Prim subset, bool double_sided) {
        Chain.push_back(subset);
        // Custom attributes preserve subset sidedness differences.
        auto slot = SlotOf(Chain, Read<bool>(subset, "mesheditor:doubleSided", double_sided));
        Chain.pop_back();
        return slot;
    }

    bool ReadMesh(Prim prim, SceneNode &node, MeshKind kind) {
        const auto path = ProxyPath(Path(prim));
        const auto node_index = uint32_t(&node - Out.Nodes.data());
        if (path != node.Path) node.GprimPath = path;
        const auto primvars = PrimvarsOf(Chain, NamesOf(Chain));
        auto samples = !Sample ? SamplesOf(prim, primvars) : GeometrySamples{};
        if (!samples.Times.empty()) samples.Prim = PrototypeInstancePath(path);
        const auto source = Sample || !samples.Times.empty() ? path : GeometryKey(path);
        auto &placements = MeshBySource[source];
        for (const auto &[mesh_index, chain] : placements) {
            if (SameGeometry(chain, Chain)) {
                node.Content = mesh_index;
                const auto &original = Out.Meshes[mesh_index];
                node.SharedSlots = original.Slots;
                const bool double_sided = Read<bool>(prim, "doubleSided", false);
                const auto read_slot = [&](uint32_t index, MaterialSlot binding) {
                    auto &slot = node.SharedSlots[index];
                    binding.DisplayColor = slot.DisplayColor;
                    binding.Translucent = slot.Translucent;
                    slot = std::move(binding);
                };
                read_slot(0u, SlotOf(Chain, double_sided));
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
        auto points = MeshPoints(prim, anchor, UseMotion, Base, movement);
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
        MeshJob job{.Mesh = mesh_index, .Points = std::move(*points), .Movement = std::move(movement)};
        if (const auto attr = AttributeOf(prim, "normals"); (attr && IsAuthored(*attr)) || std::ranges::contains(primvars, std::string_view{"normals"}, &Primvar::Name)) mesh.Samples.PointsOnly = false;
        job.LeftHanded = AuthoredToken(prim, "orientation") == "leftHanded";
        const bool double_sided = Read<bool>(prim, "doubleSided", false);
        mesh.Slots.push_back(SlotOf(Chain, double_sided));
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
                const auto found = std::ranges::find(tokens, TokenOf(prim, name, tokens[fallback]));
                return found == tokens.end() ? fallback : uint32_t(found - tokens.begin());
            };
            const auto scheme = TokenOf(prim, "subdivisionScheme", SubdivisionSchemeTokens[0]);
            if (const auto found = std::ranges::find(SubdivisionSchemeTokens, scheme); found != SubdivisionSchemeTokens.end()) {
                mesh.Subdivision = Subdivision{.Rules = {
                                                   .Scheme = SubdivisionScheme(found - SubdivisionSchemeTokens.begin()),
                                                   .Boundary = BoundaryInterpolation(token_index(BoundaryTokens, "interpolateBoundary", 2)),
                                                   .FaceVarying = FaceVaryingInterpolation(token_index(FaceVaryingTokens, "faceVaryingLinearInterpolation", 2)),
                                                   .Triangles = TriangleSubdivision(token_index(TriangleSubdivisionTokens, "triangleSubdivisionRule", 0)),
                                               },
                                               .Levels = uint32_t(std::max(Read<int32_t>(prim, "mesheditor:subdivisionLevels", 0, time), 0))};
                job.CreaseIndices = GetArray<int32_t>(prim, "creaseIndices", time);
                job.CreaseLengths = GetArray<int32_t>(prim, "creaseLengths", time);
                job.CreaseSharpness = GetArray<float>(prim, "creaseSharpnesses", time);
                job.CornerIndices = GetArray<int32_t>(prim, "cornerIndices", time);
                job.CornerSharpness = GetArray<float>(prim, "cornerSharpnesses", time);
                job.Holes = GetArray<int32_t>(prim, "holeIndices", time);
            } else {
                if (scheme == "loop") Problem("Meshes of the loop subdivision scheme import as their polygons");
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
        } else {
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
                    job.ElementSets.push_back({PrimIdentifier(child), element == "point" ? SourceDomain::Vertex : element == "edge" ? SourceDomain::Edge :
                                                                                                                                      SourceDomain::Face,
                                               std::move(*values)});
                }
                return;
            }
            if (TokenOf(child, "elementType", "face") != (kind == MeshKind::Polygons ? "face" : kind == MeshKind::Points ? "point" :
                                                                                                                           "curve") ||
                TokenOf(child, "familyName") != "materialBind") return;
            auto faces = GetArray<int32_t>(child, "indices", time);
            if (!faces) return;
            mesh.Slots.push_back(ReadSubsetSlot(child, double_sided));
            mesh.SubsetNames.push_back(PrimIdentifier(child));
            job.SubsetFaces.emplace_back(uint32_t(mesh.Slots.size() - 1u), std::move(*faces));
        });
        ReadGprimColors(job, primvars, mesh.Slots, time);
        for (const auto &primvar : primvars) {
            if ((kind != MeshKind::Polygons && primvar.Name == "widths") || primvar.Name == "normals" || primvar.Name == "displayColor" || primvar.Name == "displayOpacity") continue;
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
        const double s = C.Scale;
        const bool two_radii = type == "Cylinder_1" || type == "Capsule_1";
        Shape shape{.Type = type == "Cylinder_1" ? ShapeType::Cylinder : type == "Capsule_1" ? ShapeType::Capsule :
                                                                                               ShapeType(std::ranges::find(ShapeTypes, type) - ShapeTypes.begin())};
        const auto axis = TokenOf(prim, "axis", "Z");
        // Align generator Y with the prim axis and plane dimensions with schema axes.
        std::array<Float3, 3> columns{Float3{1, 0, 0}, Float3{0, 1, 0}, Float3{0, 0, 1}};
        if (axis == "Z") columns = {Float3{1, 0, 0}, Float3{0, 0, 1}, Float3{0, -1, 0}};
        else if (axis == "X") columns = {Float3{0, 0, 1}, Float3{1, 0, 0}, Float3{0, 1, 0}};
        if (shape.Type == ShapeType::Cube || shape.Type == ShapeType::Sphere) columns = {Float3{1, 0, 0}, Float3{0, 1, 0}, Float3{0, 0, 1}};
        for (uint32_t c = 0; c < 3; ++c) {
            const auto d = C.Direction(columns[c]);
            shape.Orientation[c] = vec3{d.x, d.y, d.z};
        }
        switch (shape.Type) {
            case ShapeType::Cube: shape.Size = float(ReadNumber(prim, "size", 2) * s); break;
            case ShapeType::Sphere: shape.Radius = float(ReadNumber(prim, "radius", 1) * s); break;
            case ShapeType::Cylinder:
            case ShapeType::Cone:
                shape.Radius = float(ReadNumber(prim, two_radii ? "radiusBottom" : "radius", 1) * s);
                shape.Height = float(ReadNumber(prim, "height", 2) * s);
                if (two_radii) shape.TopRadius = float(ReadNumber(prim, "radiusTop", 1) * s);
                break;
            case ShapeType::Capsule:
                shape.Radius = float(ReadNumber(prim, two_radii ? "radiusBottom" : "radius", 0.5) * s);
                shape.Height = float(ReadNumber(prim, "height", 1) * s);
                if (two_radii) shape.TopRadius = float(ReadNumber(prim, "radiusTop", 0.5) * s);
                if (shape.TopRadius && *shape.TopRadius != shape.Radius) Problem("Capsules of two radii draw with their bottom radius");
                break;
            case ShapeType::Plane:
                shape.Width = float(ReadNumber(prim, "width", 2) * s);
                shape.Length = float(ReadNumber(prim, "length", 2) * s);
                break;
        }
        shape.Slot = SlotOf(Chain, Read<bool>(prim, "doubleSided", shape.Type == ShapeType::Plane));
        MeshJob ignored{.Points = Array<Float3>{UsdArrayView{}}};
        ReadGprimColors(ignored, PrimvarsOf(Chain, NamesOf(Chain)), {&shape.Slot, 1u});
        if (ignored.DisplayVertexColors) Problem("Shapes take the first value of a displayColor that varies");
        return shape;
    }

    void ReadCamera(Prim prim, SceneNode &node, bool &resampled) {
        auto &shot = std::get<SceneCamera>(node.Content);
        auto &camera = shot.Optics;
        auto read = [&]<class T>(std::string_view name, ChannelTarget target, auto &field, auto convert, T fallback) {
            auto attr = AttributeOf(prim, name);
            const auto get = [&](Time t) { return attr ? Get<T>(*attr, t) : std::nullopt; };
            field = convert(get({}).value_or(fallback));
            if (!attr) return;
            const auto times = SampleTimes(std::array{attr}, Timing, resampled);
            if (times.empty()) return;
            AnimationChannel ch{.Target = target};
            if constexpr (std::same_as<T, double>) ch.WideRest = field;
            else ch.Rest.push_back(float(field));
            for (double t : times) {
                auto v = get(t);
                if (!v) ch.Blocks.push_back(uint32_t(ch.Times.size()));
                ch.Times.push_back(Timing.Seconds(t));
                const auto sample = convert(v.value_or(fallback));
                if constexpr (std::same_as<T, double>) ch.Wide.push_back(sample);
                else ch.Values.push_back(float(sample));
            }
            node.Tracks.push_back(std::move(ch));
        };
        read("projection", animation::ProjectionTarget(), camera.Parallel, [](const Token &v) { return v.Text == "orthographic"; }, Token{"perspective"});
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
            auto times = SampleTimes(std::array{a}, Timing, resampled);
            CameraPlanes data{.Default = planes({})};
            for (double t : times) data.Keys.emplace(Timing.Seconds(t), planes(t));
            if (!times.empty() || !data.Default.empty()) shot.Planes = std::move(data);
        }
    }

    // Convert to linear Rec. 709 and apply the optional temperature tint.
    vec3 LightColor(Prim prim, Time time = {}) {
        auto color = Read<Float3>(prim, "inputs:color", Float3{1, 1, 1}, time);
        if (const auto attribute = AttributeOf(prim, "inputs:color")) {
            const auto space = ColorSpaceOf(prim, *attribute);
            if (const auto converted = mx::ToLinearRec709(mx::SpaceName(space), {color[0], color[1], color[2]})) color = {(*converted)[0], (*converted)[1], (*converted)[2]};
            else Problem(std::format("Light colors in color space '{}' read as linear Rec. 709", space));
        }
        vec3 result{color[0], color[1], color[2]};
        if (Read<bool>(prim, "inputs:enableColorTemperature", false, time)) result = result * BlackbodyColor(Read<float>(prim, "inputs:colorTemperature", 6500, time));
        return result;
    }
    // Return blackbody color at unit luminance in linear Rec. 709.
    static vec3 BlackbodyColor(float kelvin) {
        // Integrate Planck's law using the Wyman, Sloan and Shirley fit to CIE 1931.
        const auto g = [](double x, double mu, double s1, double s2) { const double t = (x - mu) / (x < mu ? s1 : s2); return std::exp(-0.5 * t * t); };
        double X = 0, Y = 0, Z = 0;
        for (double nm = 380; nm <= 780; nm += 5) {
            const double l = nm * 1e-9, planck = 1.0 / (std::pow(l, 5) * (std::exp(0.0143877735 / (l * double(std::max(kelvin, 100.f)))) - 1));
            X += planck * (1.056 * g(nm, 599.8, 37.9, 31.0) + 0.362 * g(nm, 442.0, 16.0, 26.7) - 0.065 * g(nm, 501.1, 20.4, 26.2));
            Y += planck * (0.821 * g(nm, 568.8, 46.9, 40.5) + 0.286 * g(nm, 530.9, 16.3, 31.1));
            Z += planck * (1.217 * g(nm, 437.0, 11.8, 36.0) + 0.681 * g(nm, 459.0, 26.0, 13.8));
        }
        const double r = 3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z, gr = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z, b = 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z;
        return vec3{float(std::max(r, 0.0) / Y), float(std::max(gr, 0.0) / Y), float(std::max(b, 0.0) / Y)};
    }

    double LightRadius(Prim prim, Time time, bool as_point) const {
        return as_point ? 0 : std::max(Read<float>(prim, "inputs:radius", 0.5f, time), 0.f) * C.Scale;
    }
    static float LightAngularDiameter(Prim prim, Time time) {
        return std::clamp(Read<float>(prim, "inputs:angle", 0.53f, time), 0.f, 360.f);
    }

    std::optional<SceneLight> ReadLight(Prim prim, std::string_view type, Time time = {}) {
        const double s = C.Scale;
        const bool normalize = Read<bool>(prim, "inputs:normalize", false, time);
        const double radiance = Read<float>(prim, "inputs:intensity", type == "DistantLight" ? 50000.f : 1.f, time) * std::exp2(Read<float>(prim, "inputs:exposure", 0, time));
        SceneLight light{.Range = float(Read<float>(prim, "mesheditor:range", 0, time) * s), .Color = LightColor(prim, time), .Intensity = 0};
        if (type == "DistantLight") {
            light.Type = LightType::Directional;
            light.AngularDiameter = LightAngularDiameter(prim, time);
            const double half = light.AngularDiameter * std::numbers::pi / 360;
            const double sine = std::sin(half);
            const double factor = half == 0 ? 1 : std::numbers::pi * (half <= std::numbers::pi / 2 ? sine * sine : 2 - sine * sine);
            light.Intensity = float(normalize ? radiance : radiance * factor);
        } else if (type == "SphereLight") {
            const double local_radius = LightRadius(prim, time, Read<bool>(prim, "treatAsPoint", false, time));
            light.Radius = float(local_radius);
            // The projected disc is one quarter of the sphere's surface area.
            light.Intensity = float(normalize && local_radius != 0 ? radiance * 0.25 : radiance);
            if (!normalize && local_radius != 0) {
                auto world = Stack.back().World;
                if (time) {
                    world = Identity4;
                    for (const auto &parent : Stack) {
                        if (ResetsTransformStack(parent.P)) world = Identity4;
                        if (const auto local = LocalTransform(parent.P, time)) world = Multiply(world, std::bit_cast<Matrix4>(local->Rows));
                    }
                }
                // The renderer represents an anisotropically scaled sphere by its largest radius.
                const double scale = std::max({std::hypot(world[0], world[1], world[2]), std::hypot(world[4], world[5], world[6]), std::hypot(world[8], world[9], world[10])});
                const double radius = local_radius * scale;
                light.Intensity = float(radiance * std::numbers::pi * radius * radius);
            }
            const auto cone = AttributeOf(prim, "inputs:shaping:cone:angle");
            if (cone && IsAuthored(*cone)) {
                const double outer = Read<float>(prim, "inputs:shaping:cone:angle", 90, time) * std::numbers::pi / 180;
                if (outer < std::numbers::pi / 2) {
                    light.Type = LightType::Spot;
                    light.OuterConeAngle = float(outer);
                    light.InnerConeAngle = float(outer * (1 - std::clamp(double(Read<float>(prim, "inputs:shaping:cone:softness", 0, time)), 0.0, 1.0)));
                }
            }
        } else if (type == "RectLight" || type == "DiskLight") {
            const bool rect = type == "RectLight";
            const double width = rect ? Read<float>(prim, "inputs:width", 1, time) * s : Read<float>(prim, "inputs:radius", 0.5f, time) * 2 * s;
            const double height = Read<float>(prim, rect ? "inputs:height" : "mesheditor:height", rect ? 1.f : float(width / s), time) * s;
            const double area = rect ? width * height : std::numbers::pi * width * height / 4;
            light.Type = rect ? LightType::Rectangle : LightType::Ellipse;
            light.Size = {float(width), float(height)};
            light.Intensity = float(std::numbers::pi * radiance * (normalize ? 1 : area));
            if (const auto texture = AttributeOf(prim, "inputs:texture:file"); texture && IsAuthored(*texture)) Problem("Rect light textures are left out");
        } else if (type == "CylinderLight") {
            // Approximate cylinder flux with a one-sided rectangle of length × diameter facing -Z.
            const double length = Read<float>(prim, "inputs:length", 1, time) * s, radius = Read<float>(prim, "inputs:radius", 0.5f, time) * s;
            light.Type = LightType::Rectangle;
            light.Size = {float(length), float(2 * radius)};
            light.Intensity = float(std::numbers::pi * radiance * (normalize ? 1 : 2 * std::numbers::pi * radius * length));
            Problem("Cylinder lights import as rectangle lights of the same flux");
        } else {
            return {};
        }
        return light;
    }

    void ReadDome(Prim prim, const std::string &type) {
        if (std::ranges::any_of(Stack, &Pending::Invisible)) return Problem(std::format("Invisible {} prims are left out", type));
        if (Out.DomeLight) return Problem(std::format("{} prims after the first visible dome are left out", type));
        // Use local Y except for DomeLight_1 with an explicit or inherited Z pole.
        const auto pole = type == "DomeLight_1" ? TokenOf(prim, "poleAxis", "scene") : std::string{"Y"};
        const bool pole_z = pole == "Z" || (pole == "scene" && C.ZUp);
        const auto texture = AttributeOf(prim, "inputs:texture:file");
        const auto file = texture ? Get<AssetPath>(*texture) : std::nullopt;
        const auto space = file && !file->Authored.empty() ? mx::SpaceName(ColorSpaceOf(prim, *texture)) : std::string{};
        if (!std::ranges::contains(mx::LinearRec709Spaces(), space)) Problem(std::format("Dome light texture color space '{}' uses automatic decoding", space));
        const auto format = TokenOf(prim, "inputs:texture:format", "automatic");
        if (format != "automatic" && format != "latlong") Problem(std::format("Dome light textures of format {} read as latlong", format));
        // Sample at Ry(90°) R⁻¹ A⁻¹ d for world direction d and dome rotation R.
        // The rotation maps USD longitudes 0 and π/2 at +Z and +X to +X and -Z.
        const auto &world = Stack.back().World;
        std::array<vec3, 3> axes;
        for (int c = 0; c < 3; ++c) axes[c] = Normalize(vec3{float(world[c * 4]), float(world[c * 4 + 1]), float(world[c * 4 + 2])});
        const auto environment = [&](vec3 d) {
            const vec3 usd = C.ZUp ? vec3{d.x, -d.z, d.y} : d;
            const vec3 local{Dot(axes[0], usd), Dot(axes[1], usd), Dot(axes[2], usd)};
            // For Z poles replace Y with Z and Z with -Y.
            const vec3 pole_y = pole_z ? vec3{local.x, local.z, -local.y} : local;
            return vec3{pole_y.z, pole_y.y, -pole_y.x};
        };
        DomePath = Path(prim);
        Out.DomeLight = Dome{
            .File = file ? file->Resolved : std::string{},
            .ColorSpace = space,
            .Image = HeldImageOf(prim),
            .Color = LightColor(prim),
            .Intensity = float(Read<float>(prim, "inputs:intensity", 1) * std::exp2(Read<float>(prim, "inputs:exposure", 0))),
            .Environment = mat3{environment({1, 0, 0}), environment({0, 1, 0}), environment({0, 0, 1})},
            .Kept = {{{Path(prim), Keep(prim, *NamesOf(std::span{&prim, 1u}).front())}}},
        };
        if (file && !file->Authored.empty() && file->Resolved.empty()) Problem(std::format("The dome light texture '{}' does not resolve", file->Authored));
    }

    // Preserve prim membership outside prototypes through node rules.
    Link ReadLink(std::string_view light_path, std::string_view name) {
        const auto membership = LightLinkMembership(S, light_path, name);
        const auto &rules = membership.Rules;
        if (membership.Expressions.empty() && rules.size() == 1u && rules.begin()->first == "/" && rules.begin()->second == Expansion::ExpandPrims) return {};
        Link link{.IncludeRoot = Includes(membership, "/")};
        std::vector<bool> included(Out.Nodes.size());
        for (uint32_t n = 0; n < Out.Nodes.size(); ++n) {
            const auto &node = Out.Nodes[n];
            if (node.Prototype != NoIndex) continue;
            included[n] = Includes(membership, node.Path);
            if (included[n] != (node.Parent == NoIndex ? link.IncludeRoot : bool(included[node.Parent]))) link.Rules.emplace_back(n, included[n]);
        }
        for (const auto &[path, _] : rules) {
            const auto holds = [&](const SceneNode &node) { return (std::holds_alternative<Instance>(node.Content) || std::holds_alternative<PointInstancer>(node.Content)) && path.starts_with(node.Path + "/"); };
            if (std::ranges::any_of(Out.Nodes, holds)) Problem("Light links to prims inside instances are left out");
        }
        return link;
    }
    bool CastsShadows(std::string_view light_path) {
        const auto prim = PrimAt(S, light_path);
        if (!prim) return true;
        const auto enable = AttributeOf(*prim, "inputs:shadow:enable");
        if (enable && !TimeSamples(*enable).empty()) Problem(std::format("Time-varying shadow:enable on {} imports at its default value", light_path));
        if (std::ranges::any_of(std::array{"inputs:shadow:color", "inputs:shadow:distance", "inputs:shadow:falloff", "inputs:shadow:falloffGamma"}, [&](const char *name) {
                const auto attribute = AttributeOf(*prim, name);
                return attribute && IsAuthored(*attribute);
            })) Problem("Light shadow colors, distances and falloffs are left out");
        return Read<bool>(*prim, "inputs:shadow:enable", true);
    }
    void ReadLinks() {
        for (const auto &[path, node] : LightPrims) {
            auto &light = std::get<Light>(Out.Nodes[node].Content);
            light.LightLink = ReadLink(path, "lightLink");
            light.ShadowLink = ReadLink(path, "shadowLink");
            if (Out.Nodes[node].Prototype != NoIndex && (light.LightLink != Link{} || light.ShadowLink != Link{})) {
                Problem("Links of lights in instance prototypes are left out");
                light.LightLink = light.ShadowLink = {};
            }
            if (!CastsShadows(path)) light.ShadowLink = {.IncludeRoot = false};
        }
        if (!Out.DomeLight) return;
        Out.DomeLight->ShadowLink = CastsShadows(DomePath) ? ReadLink(DomePath, "shadowLink") : Link{.IncludeRoot = false};
        if (ReadLink(DomePath, "lightLink") != Link{}) Problem("Dome light light links are left out, so the dome lights every surface");
    }

    void ReadPointInstancer(Prim prim, uint32_t node) {
        auto samples = SamplesOf(prim);
        const auto path = PrototypeInstancePath(ProxyPath(Path(prim)));
        const double time = Timing.HasRange || samples.Times.empty() ? Timing.Start : samples.Times.front();
        auto data = SampleInstances(S, path, time, true);
        if (!data) return Problem(std::format("{} {}", path, data.error()));
        PartitionInstances(*data);
        if (!samples.Times.empty()) samples.Prim = path;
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

    // Sample transform, visibility, camera and light channels at their attribute times.
    void ReadChannels(Prim prim, std::string_view type, uint32_t node) {
        auto &channels = Out.Animation.Channels;
        bool resampled = false;
        const auto add = [&](ChannelField field, std::span<const double> times, std::vector<float> values, std::span<const float> rest, bool keep = false) {
            if (auto channel = MakeChannel(node, field, times, Timing, std::move(values), rest, keep)) channels.push_back(std::move(*channel));
        };
        if (const auto visibility = IsSchema(prim, "Imageable") ? AttributeOf(prim, "visibility") : std::nullopt) {
            const auto times = TimeSamples(*visibility);
            std::vector<float> visible;
            for (const auto t : times) visible.push_back(Get<Token>(*visibility, t).value_or(Token{}).Text == "invisible" ? 0.f : 1.f);
            add(ChannelField::Visible, times, std::move(visible), std::array{Out.Nodes[node].Invisible ? 0.f : 1.f});
        }
        const auto sample = [&](std::initializer_list<std::string_view> names, auto &&read, std::vector<std::optional<Attribute>> attributes = {}) {
            for (const auto name : names) attributes.push_back(AttributeOf(prim, name));
            const auto times = SampleTimes(attributes, Timing, resampled);
            Sampling = true;
            for (const auto t : times) read(t);
            Sampling = false;
            return times;
        };
        const auto &content = Out.Nodes[node].Content;
        if (std::holds_alternative<SceneCamera>(content)) ReadCamera(prim, Out.Nodes[node], resampled);
        else if (const auto *light = std::get_if<Light>(&content)) {
            const auto rest = light->Value;
            std::vector<std::optional<Attribute>> shape_transforms;
            const auto normalization = type == "SphereLight" ? AttributeOf(prim, "inputs:normalize") : std::nullopt;
            if (type == "SphereLight" && (!Read<bool>(prim, "inputs:normalize", false) || (normalization && !TimeSamples(*normalization).empty()))) {
                for (const auto &parent : Stack) {
                    if (ResetsTransformStack(parent.P)) shape_transforms.clear();
                    shape_transforms.append_range(TransformAttributes(parent.P));
                }
            }
            std::vector<float> color, intensity, inner, outer;
            const auto times = sample(
                {"inputs:intensity", "inputs:exposure", "inputs:color", "inputs:enableColorTemperature", "inputs:colorTemperature", "inputs:normalize", "inputs:angle", "inputs:radius", "treatAsPoint", "inputs:width", "inputs:height", "inputs:length", "inputs:shaping:cone:angle", "inputs:shaping:cone:softness"},
                [&](double t) {
                    const auto l = ReadLight(prim, type, t).value_or(rest);
                    color.append_range(std::array{l.Color.x, l.Color.y, l.Color.z});
                    intensity.push_back(l.Intensity);
                    inner.push_back(l.InnerConeAngle);
                    outer.push_back(l.OuterConeAngle);
                },
                std::move(shape_transforms)
            );
            add(ChannelField::Color, times, std::move(color), std::array{rest.Color.x, rest.Color.y, rest.Color.z});
            add(ChannelField::Intensity, times, std::move(intensity), std::array{rest.Intensity});
            if (rest.Type == LightType::Spot) {
                add(ChannelField::InnerConeAngle, times, std::move(inner), std::array{rest.InnerConeAngle});
                add(ChannelField::OuterConeAngle, times, std::move(outer), std::array{rest.OuterConeAngle});
            }
            if (type == "SphereLight") {
                std::vector<float> radius;
                bool has_sphere = !Read<bool>(prim, "treatAsPoint", false);
                const auto size_times = sample({"inputs:radius", "treatAsPoint"}, [&](double t) {
                    const bool as_point = Read<bool>(prim, "treatAsPoint", false, t);
                    radius.push_back(float(LightRadius(prim, t, as_point)));
                    has_sphere |= !as_point;
                });
                if (has_sphere) add(ChannelField::LightRadius, size_times, std::move(radius), std::array{rest.Radius}, true);
            } else if (type == "DistantLight") {
                std::vector<float> angle;
                const auto size_times = sample({"inputs:angle"}, [&](double t) { angle.push_back(LightAngularDiameter(prim, t)); });
                add(ChannelField::LightAngularDiameter, size_times, std::move(angle), std::array{rest.AngularDiameter}, true);
            }
        } else if (std::holds_alternative<Shape>(content)) {
            constexpr std::array names{"size", "radius", "radiusTop", "radiusBottom", "height", "width", "length", "axis"};
            if (std::ranges::any_of(names, [&](const char *name) {
                    const auto attribute = AttributeOf(prim, name);
                    return attribute && HasTimeSamplesOrSpline(*attribute);
                })) Problem(std::format("Time-varying shape parameters on {} import at their default values", Path(prim)));
        }
        if (resampled) Problem("Spline-valued attributes are resampled at each frame of the stage's range");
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
            // Point prototypes inherit primvars and bindings from instancer ancestors.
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

    // Create nodes for unmapped data and preserve non-Xform types.
    void HoldKept(Prim prim, const std::string &type, auto &&node_here, bool unread) {
        const auto &names = *NamesOf(std::span{&prim, 1u}).front();
        auto kept = Keep(prim, names, unread);
        // Keep material order on the materials scope outside the object hierarchy.
        if (std::ranges::any_of(names, [](std::string_view name) { return name.starts_with(MeshEditorNamespace) && name != "mesheditor:materials"; })) SoundPrims.push_back({prim, (node_here(), Stack.back().Node)});
        const bool typed_content = type == "Xform" || type == "Skeleton" || type == "Mesh" || type == "BasisCurves" || type == "HermiteCurves" || type == "Points" || type == "Camera" || type == "PointInstancer" || std::ranges::contains(ShapeTypes, type) || std::ranges::contains(LightTypes, type);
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
                for (auto &target : binding.Targets) target.Path = ProxyPath(std::move(target.Path));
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
        Stack.push_back({.P = prim, .Local = local, .World = world, .Invisible = excluded || (IsSchema(prim, "Imageable") && AuthoredToken(prim, "visibility") == "invisible"), .Excluded = excluded});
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
        } else if (type == "BasisCurves" || type == "HermiteCurves") {
            unread = !ReadMesh(prim, node_here(), MeshKind::Curves);
        } else if (type == "Points") {
            unread = !ReadMesh(prim, node_here(), MeshKind::Points);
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
        } else if (std::ranges::contains(LightTypes, type)) {
            if (auto light = ReadLight(prim, type)) {
                node_here().Content = Light{.Value = *light};
                LightPrims.emplace_back(Path(prim), Stack.back().Node);
            }
        } else if (type == "DomeLight" || type == "DomeLight_1") {
            ReadDome(prim, type);
            hold_kept = false;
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
            if (type == "BlendShape" && std::ranges::any_of(PropertyNames(prim), [](const std::string &name) { return name.starts_with("inbetweens:"); })) Problem("Blend shape inbetweens are left out");
            visit_children = hold_kept = false;
        } else if (type == "GeometryLight" || type == "PortalLight") {
            Problem(std::format("{} prims are left out", type));
            hold_kept = false;
        } else if (type.starts_with("Physics")) {
            // Represent joints as body frames and physics scenes and collision groups as scene settings.
            if (CurrentPrototype == NoIndex) PhysicsPrims.push_back({prim, NoIndex, ProxyPath(Path(prim))});
            else Problem(std::format("{} prims in instance prototypes are left out", type));
            hold_kept = false;
        } else if (type == "Xform" || (type != "Scope" && !type.empty())) {
            // Import bare Xforms and unsupported prims as empties while preserving data.
            node_here();
            if (type != "Xform" && type != "SkelRoot" && type != "RenderSettings" && type != "RenderProduct") Problem(std::format("{} prims import as Empties", type));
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

double Exact(const FetchedPrimvar &p, size_t v, uint32_t f) { return p.Values.At(v + f / p.Values.Components, f % p.Values.Components); }
float Component(const FetchedPrimvar &p, size_t v, uint32_t f) { return float(Exact(p, v, f)); }

std::expected<void, std::string> Convert(MeshJob &job, SceneMesh &mesh, const Conversion &C) {
    if (job.Points.Elements.size() > UINT32_MAX) return std::unexpected{"has too many points"};
    const auto point_count = uint32_t(job.Points.Elements.size());
    auto &data = mesh.Data;
    data.Positions.resize(point_count);
    for (uint32_t i = 0; i < point_count; ++i) data.Positions[i] = job.Movement.Point(C, job.Points.Elements[i], i);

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
    } else {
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
        if (job.DisplayVertexColors) {
            for (const auto &p : job.Primvars) {
                if (p.Name == "displayColor") {
                    if (auto ok = read(&p, g.Color, [](const auto &p, auto i) { return vec3{float(Component(p, i, 0)), float(Component(p, i, 1)), float(Component(p, i, 2))}; }); !ok) return ok;
                }
                if (p.Name == "displayOpacity") {
                    if (auto ok = read(&p, g.Opacity, [](const auto &p, auto i) { return float(Component(p, i, 0)); }); !ok) return ok;
                    if (std::ranges::any_of(std::span{builder.At<float>(g.Opacity.Offset), g.Opacity.Count}, [](float a) { return a < 1; }))
                        for (auto &slot : mesh.Slots) slot.Translucent = true;
                }
            }
            std::erase_if(job.Primvars, [](const auto &p) { return p.Name == "displayColor" || p.Name == "displayOpacity"; });
            job.DisplayVertexColors = false;
        }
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
        SourceDomain Domain;
    };
    const auto layout_of = [&](Interpolation interpolation) -> std::optional<Layout> {
        switch (interpolation) {
            case Interpolation::Constant: return Layout{polygons ? face_count : point_count, polygons ? SourceDomain::Face : SourceDomain::Vertex};
            case Interpolation::Uniform: return polygons ? std::optional{Layout{face_count, SourceDomain::Face}} : std::nullopt;
            case Interpolation::Vertex: return Layout{point_count, SourceDomain::Vertex};
            case Interpolation::FaceVarying: return polygons ? std::optional{Layout{corner_count, SourceDomain::Corner}} : std::nullopt;
        }
        return {};
    };
    const auto valid_layout = [&](const FetchedPrimvar &p) -> std::optional<Layout> {
        const auto layout = layout_of(p.Interpolation);
        if (!layout) return {};
        const auto required = p.Interpolation == Interpolation::Constant ? 1u : layout->Count;
        const auto count = p.Values.Count() / p.ElementSize;
        if (p.Indices) {
            const auto indices = p.Indices->Elements;
            if (indices.size() < required || std::ranges::any_of(indices.first(required), [count](int32_t i) { return i < 0 || size_t(i) >= count; })) return {};
        } else if (count < required || p.Values.Count() % p.ElementSize) return {};
        return layout;
    };
    // Expand indexed primvars directly into their destination, including mixed color and opacity domains.
    const auto expand = [&](const FetchedPrimvar &p, Layout target, auto write) {
        const auto emit = [&](uint32_t e, uint32_t i) { write(e, size_t(p.Indices ? p.Indices->Elements[i] : i) * p.ElementSize); };
        if (p.Interpolation == Interpolation::Constant || target.Domain != SourceDomain::Corner || (p.Interpolation == Interpolation::FaceVarying && !job.LeftHanded)) {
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
            shading.CornerNormals = job.NormalOffsets->Elements | std::views::transform([](const Float2 &o) { return CustomNormal{.Offset = {o[0], o[1]}}; }) | std::ranges::to<std::vector>();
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
    const auto find_primvar = [&](std::string_view name) { return std::ranges::find(job.Primvars, name, &FetchedPrimvar::Name); };
    if (const auto p = find_primvar("tangents"); polygons && p != job.Primvars.end() && components(*p) == 4u) {
        if (const auto layout = valid_layout(*p)) {
            auto &tangents = mesh.Attrs.Tangents.emplace(std::vector<vec4>(layout->Count), layout->Domain);
            expand(*p, *layout, [&](uint32_t e, size_t v) { tangents.Values[e] = vec4{direction(*p, v), Component(*p, v, 3)}; });
            job.Primvars.erase(p);
        }
    }

    // Combine displayColor and displayOpacity in the finer domain.
    if (job.DisplayVertexColors) {
        const auto color = find_primvar("displayColor"), opacity = find_primvar("displayOpacity");
        const auto rgb = color == job.Primvars.end() ? Interpolation::Constant : color->Interpolation;
        const auto alpha = opacity == job.Primvars.end() ? Interpolation::Constant : opacity->Interpolation;
        const bool mixed = polygons && rgb != alpha && rgb != Interpolation::Constant && alpha != Interpolation::Constant;
        if (const auto layout = layout_of(mixed ? Interpolation::FaceVarying : std::max(rgb, alpha))) {
            auto &colors = mesh.Attrs.Colors0.emplace(std::vector<vec4>(layout->Count, vec4{1, 1, 1, 1}), layout->Domain);
            const auto fill = [&](const FetchedPrimvar &p, uint32_t first, uint32_t n) {
                if (!valid_layout(p)) return;
                expand(p, *layout, [&](uint32_t e, size_t v) {
                    for (uint32_t c = 0; c < n; ++c) colors.Values[e][first + c] = Component(p, v, c);
                });
            };
            if (color != job.Primvars.end() && color->Values.Components >= 3u) fill(*color, 0u, 3u);
            if (opacity != job.Primvars.end()) fill(*opacity, 3u, 1u);
            mesh.Attrs.Colors0ComponentCount = opacity != job.Primvars.end() ? 4u : 3u;
            if (opacity != job.Primvars.end() && std::ranges::any_of(colors.Values, [](const vec4 &c) { return c.w < 1.f; })) {
                for (auto &slot : mesh.Slots) slot.Translucent = true;
            }
        }
        std::erase_if(job.Primvars, [](const FetchedPrimvar &p) { return p.Name == "displayColor" || p.Name == "displayOpacity"; });
    }

    if (mesh.Subdivision && job.CreaseIndices && job.CreaseLengths && job.CreaseSharpness) {
        auto &subdivision = *mesh.Subdivision;
        const auto indices = job.CreaseIndices->Elements;
        const auto lengths = job.CreaseLengths->Elements;
        const auto sharpness = job.CreaseSharpness->Elements;
        size_t edges = 0;
        for (const auto length : lengths) edges += size_t(std::max(length - 1, 0));
        const bool per_edge = sharpness.size() == edges && sharpness.size() != lengths.size();
        size_t at = 0, edge = 0;
        for (size_t crease = 0; crease < lengths.size(); ++crease) {
            const auto length = size_t(std::max(lengths[crease], 0));
            if (at + length > indices.size()) break;
            for (size_t k = 1; k < length; ++k, ++edge) {
                const auto a = indices[at + k - 1], b = indices[at + k];
                if (a < 0 || b < 0 || uint32_t(a) >= point_count || uint32_t(b) >= point_count) continue;
                const auto s = per_edge ? sharpness[edge] : crease < sharpness.size() ? sharpness[crease] :
                                                                                        0.f;
                subdivision.CreaseEdges.push_back({uint32_t(a), uint32_t(b)});
                subdivision.CreaseSharpness.push_back(s);
            }
            at += length;
        }
    }
    const bool corners = job.CornerIndices && job.CornerSharpness && !job.CornerIndices->Elements.empty();
    const bool holes = job.Holes && !job.Holes->Elements.empty();

    std::vector<std::string> left_out;
    for (const auto &p : job.Primvars) {
        const auto n = components(p);
        const bool integral = p.Values.Type == AttributeType::Int || p.Values.Type == AttributeType::Bool;
        if (p.Name.size() >= sizeof(AttributeName)) {
            left_out.push_back(std::format("the primvar {}, whose name is longer than {} characters", p.Name, sizeof(AttributeName) - 1u));
            continue;
        }
        // Prefer subdivision attributes on name collisions and import other primvars by name.
        if ((p.Name == EdgeCreaseName && mesh.Subdivision && !mesh.Subdivision->CreaseEdges.empty()) || (p.Name == VertexCreaseName && corners) || (p.Name == HoleName && holes)) {
            left_out.push_back(std::format("the primvar {}, whose name the mesh's subdivision attributes give an attribute", p.Name));
            continue;
        }
        const auto layout = valid_layout(p);
        if (!layout) {
            left_out.push_back(std::format("the primvar {}, whose element count does not match its interpolation", p.Name));
            continue;
        }
        if (n == 2u && !integral) {
            Texcoords texcoords{.Name = p.Name, .Role = p.TexcoordRole, .Values = {std::vector<vec2>(layout->Count), layout->Domain}, .FlippedV = std::vector<float>(layout->Count)};
            expand(p, *layout, [&](uint32_t e, size_t v) {
                texcoords.Values.Values[e] = vec2{Component(p, v, 0), Component(p, v, 1)};
                texcoords.FlippedV[e] = float(1 - Exact(p, v, 1));
            });
            mesh.Texcoords.push_back(std::move(texcoords));
            continue;
        }
        if (n > 4u || (integral && n != 1u)) {
            left_out.push_back(std::format("the primvar {} of {} components", p.Name, n));
            continue;
        }
        const auto type = integral ? p.Values.Type : std::array{AttributeType::Float, AttributeType::Vec2, AttributeType::Vec3, AttributeType::Vec4}[n - 1u];
        const auto word = [type](double value) { return type == AttributeType::Int ? uint32_t(int32_t(value)) : type == AttributeType::Bool ? uint32_t(value != 0) :
                                                                                                                                              std::bit_cast<uint32_t>(float(value)); };
        CustomAttribute attribute{.Name = AttributeNameOf(p.Name), .Type = type, .Words = std::vector<uint32_t>(size_t(layout->Count) * n), .Domain = layout->Domain};
        expand(p, *layout, [&](uint32_t e, size_t v) {
            for (uint32_t c = 0; c < n; ++c) attribute.Words[size_t(e) * n + c] = word(Component(p, v, c));
        });
        if (attribute.Domain == SourceDomain::Corner && std::ranges::contains(job.EdgePrimvars, p.Name, &Token::Text)) attribute.Domain = SourceDomain::Edge;
        // Append loose-edge values after corners with zero for missing entries.
        if (attribute.Domain == SourceDomain::Edge && polygons && !data.Edges.empty()) {
            const auto loose = std::ranges::find(job.LooseEdgeValues, p.Name, &std::pair<std::string, FetchedValues>::first);
            const bool held = loose != job.LooseEdgeValues.end() && loose->second.Count() == data.Edges.size() && loose->second.Components == n;
            for (size_t k = 0; k < data.Edges.size(); ++k) {
                for (uint32_t c = 0; c < n; ++c) attribute.Words.push_back(word(held ? loose->second.At(k, c) : 0.0));
            }
        }
        mesh.Attrs.Custom.push_back(std::move(attribute));
    }

    if (mesh.Subdivision) {
        const auto listed = [&](std::string_view name, AttributeType type, SourceDomain domain, uint32_t count, std::span<const int32_t> indices, auto &&word) {
            CustomAttribute attribute{.Name = AttributeNameOf(name), .Type = type, .Words = std::vector<uint32_t>(count, 0u), .Domain = domain};
            for (size_t i = 0; i < indices.size(); ++i) {
                if (indices[i] >= 0 && uint32_t(indices[i]) < count) attribute.Words[indices[i]] = word(i);
            }
            mesh.Attrs.Custom.push_back(std::move(attribute));
        };
        if (corners) listed(VertexCreaseName, AttributeType::Float, SourceDomain::Vertex, point_count, job.CornerIndices->Elements.first(std::min(job.CornerIndices->Elements.size(), job.CornerSharpness->Elements.size())), [&](size_t i) { return std::bit_cast<uint32_t>(job.CornerSharpness->Elements[i]); });
        if (holes) listed(HoleName, AttributeType::Bool, SourceDomain::Face, face_count, job.Holes->Elements, [](size_t) { return 1u; });
    }

    // Mark listed elements in a Bool attribute, ordering edges by incoming corner then loose edge.
    for (const auto &set : job.ElementSets) {
        const auto taken = [&](std::string_view name) { return std::ranges::any_of(mesh.Attrs.Custom, [&](const CustomAttribute &a) { return std::string_view{a.Name.data(), strnlen(a.Name.data(), a.Name.size())} == name; }) || std::ranges::contains(mesh.Texcoords, name, &Texcoords::Name); };
        if (set.Name.size() >= sizeof(AttributeName) || taken(set.Name)) {
            left_out.push_back(std::format("the GeomSubset {}, whose name is too long or names another attribute", set.Name));
            continue;
        }
        CustomAttribute attribute{.Name = AttributeNameOf(set.Name), .Type = AttributeType::Bool, .Domain = set.Domain};
        if (set.Domain == SourceDomain::Edge) {
            std::set<std::pair<uint32_t, uint32_t>> edges;
            const auto &ends = set.Indices.Elements;
            for (size_t k = 0; k + 1u < ends.size(); k += 2u) {
                if (ends[k] >= 0 && ends[k + 1u] >= 0) edges.insert(std::minmax(uint32_t(ends[k]), uint32_t(ends[k + 1u])));
            }
            const auto listed = [&](uint32_t a, uint32_t b) { return uint32_t(edges.contains(std::minmax(a, b))); };
            attribute.Words.assign(corner_count, 0u);
            const auto indices = job.Indices->Elements;
            for (uint32_t f = 0; f < face_count; ++f) {
                const auto n = face_starts[f + 1] - face_starts[f];
                for (uint32_t k = 0; k < n; ++k) attribute.Words[face_starts[f] + k] = listed(uint32_t(indices[source_corner(f, (k + n - 1u) % n)]), uint32_t(indices[source_corner(f, k)]));
            }
            for (const auto &[a, b] : data.Edges) attribute.Words.push_back(listed(a, b));
        } else {
            const auto count = set.Domain == SourceDomain::Vertex ? point_count : face_count;
            attribute.Words.assign(count, 0u);
            for (const auto i : set.Indices.Elements) {
                if (i >= 0 && uint32_t(i) < count) attribute.Words[i] = 1u;
            }
        }
        mesh.Attrs.Custom.push_back(std::move(attribute));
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
    if (!left_out.empty()) {
        std::string text;
        for (const auto &line : left_out) text += (text.empty() ? "" : ", ") + line;
        return std::unexpected{std::format("leaves out {}", text)};
    }
    return {};
}
} // namespace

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
        return std::unexpected{std::format("at code {} needs matching protoIndices and positions. USDKit resolved {} indices and {} positions. Check the arrays at that time code.", time, indices ? std::to_string(count) : "no", positions ? std::to_string(positions->Elements.size()) : "no")};
    const auto scales = GetArray<Float3>(prim, "scales", sample("scales"));
    const auto qf = full ? GetArray<Quatf>(prim, rotation, sample(rotation)) : std::nullopt;
    const auto qh = !full ? GetArray<Quath>(prim, rotation, sample(rotation)) : std::nullopt;
    const auto valid = [count](const auto &a) { return a && a->Elements.size() == count; };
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

bool SamplePoints(const Stage &stage, std::string_view path, Time time, bool motion, std::span<Vertex> vertices) {
    const auto prim = PrimAt(stage, path);
    if (!prim) return false;
    Motion movement;
    const auto points = MeshPoints(*prim, time, motion, {}, movement);
    if (!points || points->Elements.size() != vertices.size()) return false;
    const Conversion c{.Scale = MetersPerUnit(stage), .ZUp = UpAxis(stage) == "Z"};
    for (size_t i = 0; i < vertices.size(); ++i) vertices[i].Position = movement.Point(c, points->Elements[i], i);
    return true;
}

std::expected<SceneMesh, std::string> SampleMesh(const Stage &stage, std::string_view path, double time, bool motion, Time base) {
    Reader reader{.S = stage, .C = {.Scale = MetersPerUnit(stage), .ZUp = UpAxis(stage) == "Z"}, .Timing = {}, .Sample = time, .Base = base, .UseMotion = motion};
    for (size_t end = 1; end < path.size();) {
        end = path.find('/', end);
        const auto p = PrimAt(stage, path.substr(0, end));
        if (!p) return std::unexpected{"Missing prim"};
        reader.Chain.push_back(*p);
        if (end == path.npos) break;
        ++end;
    }
    reader.Out.Nodes.emplace_back();
    if (reader.Chain.empty()) return std::unexpected{"Missing geometry prim"};
    const auto type = TypeName(reader.Chain.back());
    const auto kind = type == "Mesh" ? MeshKind::Polygons : type == "Points" ? MeshKind::Points :
                                                                               MeshKind::Curves;
    if ((kind == MeshKind::Curves && type != "BasisCurves" && type != "HermiteCurves") || !reader.ReadMesh(reader.Chain.back(), reader.Out.Nodes.front(), kind)) return std::unexpected{"Expected a point-based prim"};
    auto &mesh = reader.Out.Meshes.front();
    if (auto ok = Convert(reader.Jobs.front(), mesh, reader.C); !ok && !ok.error().starts_with("leaves out")) return std::unexpected{ok.error()};
    return std::move(mesh);
}

std::expected<Scene, std::string> ReadScene(const Stage &stage, std::string_view root) {
    Reader reader{.S = stage, .C = {.Scale = MetersPerUnit(stage), .ZUp = UpAxis(stage) == "Z"}, .Timing = TimeOf(stage), .Root = std::string{root}};
    reader.Out.Animation.Time = reader.Timing;
    reader.VisitToward(Root(stage));
    if (!root.empty()) {
        for (auto &node : reader.Out.Nodes) node.Dropped |= node.Prototype == NoIndex && !HasPrefix(node.Path, root);
    }
    if (reader.Out.Nodes.empty() && !reader.Out.DomeLight) return std::unexpected{std::string{"the stage holds nothing to import"}};
    reader.ReadLinks();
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
        if (!std::ranges::any_of(scene.Animation.BlendShapes, of_skeleton) || std::ranges::any_of(scene.Animation.Skins, of_skeleton)) continue;
        if (skeleton.Joints.size() > 1u || !skeleton.Channels.empty() || std::ranges::any_of(skeleton.Rest, [](const Transform &t) { return t != Transform{}; })) continue;
        if (std::ranges::contains(scene.Nodes, skeleton.Node, &SceneNode::Parent)) continue;
        scene.Nodes[skeleton.Node].Content = std::monostate{};
        scene.Nodes[skeleton.Node].Dropped = true;
    }
    // Use the first skin on a shared mesh.
    for (uint32_t k = scene.Animation.Skins.size(); k-- > 0;) scene.Meshes[scene.Animation.Skins[k].Mesh].Skin = k;
    for (uint32_t k = 0; k < scene.Animation.BlendShapes.size(); ++k) scene.Meshes[scene.Animation.BlendShapes[k].Mesh].BlendShapes = k;
    // Skinned meshes use skeleton transforms and omit local transform channels.
    std::erase_if(scene.Animation.Channels, [&](const Channel &channel) {
        const auto *mesh = std::get_if<uint32_t>(&scene.Nodes[channel.Owner].Content);
        return mesh && scene.Meshes[*mesh].Skin != NoIndex && channel.Field <= ChannelField::Scale;
    });
    ReadPhysics(stage, reader.C, reader.PhysicsPrims, scene);
    ReadAudio(stage, reader.C, reader.SoundPrims, scene);
    ReadVariants(stage, reader.VariantPrims, scene);
    for (const auto &[text, count] : reader.ProblemCounts) scene.Problems.push_back(count > 1u ? std::format("{} ({} prims)", text, count) : text);
    return std::move(reader.Out);
}
} // namespace usd
