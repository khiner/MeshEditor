#include "usd/Skel.h"

#include "Parallel.h"

#include <format>
#include <map>
#include <ranges>
#include <set>

namespace usd {
namespace {
constexpr uint32_t NoJoint{~0u};

std::vector<std::string> Tokens(Prim prim, std::string_view name) {
    const auto tokens = GetArray<Token>(prim, name);
    if (!tokens) return {};
    return *tokens | std::views::transform(&Token::Text) | std::ranges::to<std::vector>();
}

// The skeleton joint of each joint of a list, or -1 for one the skeleton lacks.
std::vector<int32_t> JointMap(std::span<const std::string> joints, std::span<const std::string> skeleton_joints) {
    std::map<std::string_view, int32_t> index;
    for (uint32_t j = 0; j < skeleton_joints.size(); ++j) index.emplace(skeleton_joints[j], int32_t(j));
    return joints | std::views::transform([&](const std::string &joint) { const auto found = index.find(joint); return found == index.end() ? -1 : found->second; }) | std::ranges::to<std::vector>();
}

// The animation's local transform channels of each skeleton joint it animates.
// UsdSkel computes no pose from an animation without all of translations, rotations and scales.
void ReadJointChannels(Prim animation, SceneSkeleton &skeleton, const Conversion &C, const StageTime &time, const std::function<void(std::string)> &problem) {
    const auto joints = Tokens(animation, "joints");
    const auto joint_of = JointMap(joints, skeleton.Joints);
    const auto translations = AttributeOf(animation, "translations"), rotations = AttributeOf(animation, "rotations"), scales = AttributeOf(animation, "scales");
    if (!translations || !rotations || !scales || !IsAuthored(*translations) || !IsAuthored(*rotations) || !IsAuthored(*scales)) return;
    // MeshEditor's attributes hold the keyed fields' values relative to the joints' rest transforms at full precision.
    const auto held = [&](std::string_view name) {
        const auto attribute = AttributeOf(animation, std::format("mesheditor:{}", name));
        return attribute && IsAuthored(*attribute) ? attribute : std::nullopt;
    };
    const auto read = [&]<typename T>(Attribute attribute, ChannelField field, bool rest_relative, auto &&convert) {
        auto times = TimeSamples(attribute);
        const bool sampled = !times.empty();
        if (!sampled) times = {time.Start};
        std::vector<std::vector<float>> values(joints.size());
        std::vector<double> kept;
        for (const auto t : times) {
            const auto array = GetArray<T>(attribute, sampled ? Time{t} : Time{});
            if (!array || array->Elements.size() != joints.size()) {
                problem("Skeletal animation samples whose arrays do not match their joints are left out");
                continue;
            }
            kept.push_back(t);
            for (uint32_t a = 0; a < joints.size(); ++a) convert(array->Elements[a], values[a]);
        }
        // MeshEditor's attribute lists the joints whose field is keyed at its rest value.
        const auto at_rest = Tokens(animation, std::format("mesheditor:keyedAtRest:{}", field == ChannelField::Translation ? "translations" : field == ChannelField::Rotation ? "rotations" :
                                                                                                                                                                                "scales"));
        for (uint32_t a = 0; a < joints.size(); ++a) {
            if (joint_of[a] < 0) continue;
            // A joint whose samples are its rest transform at the attribute's precision holds its rest transform.
            const auto &rest = skeleton.Rest[joint_of[a]];
            const auto r = Normalize(rest.R);
            const auto rest_values = rest_relative ? field == ChannelField::Rotation ? std::vector{0.f, 0.f, 0.f, 1.f} : std::vector(3u, field == ChannelField::Scale ? 1.f : 0.f) :
                field == ChannelField::Translation ? std::vector{rest.P.x, rest.P.y, rest.P.z} :
                field == ChannelField::Rotation    ? std::vector{r.x, r.y, r.z, r.w} :
                                                     std::vector{float(Half(rest.S.x)), float(Half(rest.S.y)), float(Half(rest.S.z))};
            if (auto channel = MakeChannel(uint32_t(joint_of[a]), field, kept, time, std::move(values[a]), rest_values, std::ranges::contains(at_rest, joints[a]))) {
                channel->RestRelative = rest_relative;
                skeleton.Channels.push_back(std::move(*channel));
            }
        }
    };
    const auto point = [&](const Float3 &t, std::vector<float> &out) { const auto p = C.Point(t); out.append_range(std::array{p.x, p.y, p.z}); };
    const auto scale = [&](const Float3 &s, std::vector<float> &out) { const auto f = C.ScaleFactors(s); out.append_range(std::array{f.x, f.y, f.z}); };
    if (const auto held_translations = held("translations")) read.template operator()<Float3>(*held_translations, ChannelField::Translation, true, point);
    else read.template operator()<Float3>(*translations, ChannelField::Translation, false, point);
    if (const auto held_rotations = held("rotations")) read.template operator()<Quatf>(*held_rotations, ChannelField::Rotation, true, [&](const Quatf &r, std::vector<float> &out) { const auto q = C.Rotation(r); out.append_range(std::array{q.x, q.y, q.z, q.w}); });
    else read.template operator()<Quatf>(*rotations, ChannelField::Rotation, false, [&](const Quatf &r, std::vector<float> &out) { const auto q = Normalize(C.Rotation(r)); out.append_range(std::array{q.x, q.y, q.z, q.w}); });
    if (const auto held_scales = held("scales")) read.template operator()<Float3>(*held_scales, ChannelField::Scale, true, scale);
    else read.template operator()<Half3>(*scales, ChannelField::Scale, false, [&](const Half3 &s, std::vector<float> &out) { scale({float(s[0]), float(s[1]), float(s[2])}, out); });
}

void ReadBlendShapes(const Stage &stage, const SkinTarget &target, MeshRef mesh, uint32_t skeleton_index, const Conversion &C, SceneAnimation &animation, const std::function<void(std::string)> &problem) {
    const auto &skeleton = animation.Skeletons[skeleton_index];
    auto names = Tokens(target.Target, "skel:blendShapes");
    const auto relationship = RelationshipOf(target.Target, "skel:blendShapeTargets");
    const auto paths = relationship ? Targets(*relationship) : std::vector<std::string>{};
    if (names.empty() && paths.empty()) return;
    if (names.size() != paths.size()) return problem(std::format("The mesh {} names {} blend shapes and targets {}, so its blend shapes are left out", target.Path, names.size(), paths.size()));
    const auto count = uint32_t(names.size()), points = mesh.Points;
    SceneBlendShapes shapes{.Mesh = mesh.Mesh, .Skeleton = skeleton_index, .Names = std::move(names), .Paths = paths, .Targets = {.TargetCount = count, .PositionDeltas = std::vector<vec3>(size_t(count) * points)}};
    for (uint32_t s = 0; s < count; ++s) {
        const auto shape = PrimAt(stage, paths[s]);
        if (!shape || !IsSchema(*shape, "BlendShape")) {
            problem(std::format("The blend shape target {} is no BlendShape prim, so it is left out", paths[s]));
            continue;
        }
        const auto offsets = GetArray<Float3>(*shape, "offsets");
        const auto normals = GetArray<Float3>(*shape, "normalOffsets");
        const auto indices_attribute = AttributeOf(*shape, "pointIndices");
        const auto indices = indices_attribute && IsAuthored(*indices_attribute) ? GetArray<int32_t>(*indices_attribute) : std::nullopt;
        const auto n = indices ? indices->Elements.size() : size_t(points);
        if (!offsets || offsets->Elements.size() != n || (normals && !normals->Elements.empty() && normals->Elements.size() != n) || (indices && std::ranges::any_of(indices->Elements, [&](int32_t i) { return i < 0 || uint32_t(i) >= points; }))) {
            problem(std::format("The blend shape {} has offsets that do not match its points, so it is left out", paths[s]));
            continue;
        }
        const bool with_normals = normals && !normals->Elements.empty();
        if (with_normals && shapes.Targets.NormalDeltas.empty()) shapes.Targets.NormalDeltas.resize(size_t(count) * points);
        for (size_t i = 0; i < n; ++i) {
            const auto at = size_t(s) * points + (indices ? uint32_t(indices->Elements[i]) : i);
            shapes.Targets.PositionDeltas[at] = C.Point(offsets->Elements[i]);
            if (with_normals) shapes.Targets.NormalDeltas[at] = C.Direction(normals->Elements[i]);
        }
    }
    // The weights of the skeleton's animation, by blend shape name, and zero for a blend shape it does not weigh.
    shapes.Targets.DefaultWeights.assign(count, 0.f);
    const auto source = skeleton.Animation.empty() ? std::nullopt : PrimAt(stage, skeleton.Animation);
    const auto weights_attribute = source ? AttributeOf(*source, "blendShapeWeights") : std::nullopt;
    if (weights_attribute) {
        const auto weighed = Tokens(*source, "blendShapes");
        const auto shape_of = JointMap(shapes.Names, weighed);
        const auto weights_at = [&](Time t, std::vector<float> &out) {
            const auto weights = GetArray<float>(*weights_attribute, t);
            if (!weights || weights->Elements.size() != weighed.size()) return false;
            for (const auto a : shape_of) out.push_back(a < 0 ? 0.f : weights->Elements[a]);
            return true;
        };
        if (std::vector<float> defaults; weights_at({}, defaults)) shapes.Targets.DefaultWeights = std::move(defaults);
        std::vector<double> times;
        std::vector<float> values;
        for (const auto t : TimeSamples(*weights_attribute)) {
            if (weights_at(t, values)) times.push_back(t);
        }
        shapes.Weights = MakeChannel(mesh.Mesh, ChannelField::Weights, times, animation.Time, std::move(values), shapes.Targets.DefaultWeights);
    }
    animation.BlendShapes.push_back(std::move(shapes));
}
} // namespace

std::optional<SceneSkeleton> ReadSkeleton(std::span<const Prim> chain, std::string path, uint32_t node, const Conversion &C, const StageTime &time, const std::function<void(std::string)> &problem) {
    const auto prim = chain.back();
    SceneSkeleton skeleton{.Path = std::move(path), .Node = node, .Joints = Tokens(prim, "joints")};
    const auto n = uint32_t(skeleton.Joints.size());
    skeleton.Names = Tokens(prim, "jointNames");
    if (skeleton.Names.size() != n) skeleton.Names = skeleton.Joints | std::views::transform([](const std::string &joint) { return joint.substr(joint.rfind('/') + 1u); }) | std::ranges::to<std::vector>();
    // A joint's parent is the joint of its parent path, and a joint without one is a root.
    skeleton.Parents.assign(n, NoJoint);
    std::map<std::string_view, uint32_t> index;
    for (uint32_t j = 0; j < n; ++j) index.emplace(skeleton.Joints[j], j);
    for (uint32_t j = 0; j < n; ++j) {
        const auto &joint = skeleton.Joints[j];
        const auto slash = joint.rfind('/');
        if (slash == std::string::npos) continue;
        const auto parent = index.find(std::string_view{joint}.substr(0, slash));
        if (parent == index.end()) continue;
        if (parent->second >= j) {
            problem(std::format("The skeleton {} lists a joint before its parent, so it is left out", skeleton.Path));
            return {};
        }
        skeleton.Parents[j] = parent->second;
    }
    const auto matrices = [&](std::string_view name) {
        const auto array = GetArray<Matrix4d>(prim, name);
        if (!array || array->Elements.size() != n) return std::vector<Matrix4>{};
        return array->Elements | std::views::transform([](const Matrix4d &m) { return std::bit_cast<Matrix4>(m.Rows); }) | std::ranges::to<std::vector>();
    };
    auto bind = matrices("bindTransforms"), rest = matrices("restTransforms");
    if (rest.empty()) {
        rest.assign(n, Identity4);
        for (uint32_t j = 0; j < n && !bind.empty(); ++j) rest[j] = skeleton.Parents[j] == NoJoint ? bind[j] : Multiply(InverseAffine(bind[skeleton.Parents[j]]), bind[j]);
    }
    if (bind.empty() && n > 0) {
        problem("Skeletons whose bindTransforms do not match their joints bind at their rest pose");
        bind.resize(n);
        for (uint32_t j = 0; j < n; ++j) bind[j] = skeleton.Parents[j] == NoJoint ? rest[j] : Multiply(bind[skeleton.Parents[j]], rest[j]);
    }
    for (uint32_t j = 0; j < n; ++j) {
        skeleton.Rest.push_back(Decompose(C.Transform(rest[j])));
        skeleton.Bind.push_back(C.Transform(bind[j]));
    }
    // MeshEditor's attributes hold the joints' rest transforms where one differs from its matrix's decomposition.
    const auto held = [&]<typename T>(std::string_view name) {
        const auto array = GetArray<T>(prim, name);
        return array && array->Elements.size() == n ? std::vector<T>{array->Elements.begin(), array->Elements.end()} : std::vector<T>{};
    };
    if (const auto translations = held.template operator()<Float3>("mesheditor:restTranslations"), scales = held.template operator()<Float3>("mesheditor:restScales"); !translations.empty() && !scales.empty()) {
        if (const auto rotations = held.template operator()<Quatf>("mesheditor:restRotations"); !rotations.empty()) {
            for (uint32_t j = 0; j < n; ++j) skeleton.Rest[j] = {.P = C.Point(translations[j]), .R = C.Rotation(rotations[j]), .S = C.ScaleFactors(scales[j])};
        }
    }
    // MeshEditor's attributes hold the joints' constraints.
    for (uint32_t k = 0;; ++k) {
        const auto name = std::format("mesheditor:constraint{}:", k);
        const auto joint = Get<Token>(prim, name + "joint");
        if (!joint) break;
        const auto found = index.find(joint->Text);
        if (found == index.end()) continue;
        const auto matrix = Get<Matrix4d>(prim, name + "inverseMatrix");
        const auto targets = RelationshipOf(prim, name + "target");
        auto target = targets ? Targets(*targets) : std::vector<std::string>{};
        skeleton.Constraints.push_back({
            .Joint = found->second,
            .Target = target.empty() ? std::string{} : std::move(target.front()),
            .Influence = Get<float>(prim, name + "influence").value_or(1.f),
            .Inverse = matrix ? std::optional{C.Transform(std::bit_cast<Matrix4>(matrix->Rows))} : std::nullopt,
        });
    }
    // The animation source is inherited down the hierarchy, and the nearest authored one binds.
    for (const auto ancestor : std::views::reverse(chain)) {
        const auto relationship = RelationshipOf(ancestor, "skel:animationSource");
        if (!relationship || !IsAuthored(*relationship)) continue;
        const auto targets = Targets(*relationship);
        const auto animation = targets.empty() ? std::nullopt : PrimAt(*prim.Owner, targets.front());
        if (animation && IsSchema(*animation, "SkelAnimation")) {
            skeleton.Animation = targets.front();
            ReadJointChannels(*animation, skeleton, C, time, problem);
        }
        break;
    }
    return skeleton;
}

std::set<std::string, std::less<>> BindingReads(const SceneAnimation &animation) {
    std::set<std::string, std::less<>> read;
    for (const auto &skeleton : animation.Skeletons) {
        if (!skeleton.Animation.empty()) read.insert(skeleton.Animation);
    }
    for (const auto &shapes : animation.BlendShapes) read.insert(shapes.Paths.begin(), shapes.Paths.end());
    return read;
}

void ReadSkins(const Stage &stage, std::span<const SkeletonBinding> bindings, const std::function<std::optional<MeshRef>(std::string_view)> &mesh_of, const Conversion &C, SceneAnimation &animation, const std::function<void(std::string)> &problem) {
    // A skin's arrays, fetched on this thread for conversion on a worker.
    struct Job {
        uint32_t Skin;
        Array<int32_t> Indices;
        Array<float> Weights;
        uint32_t Influences; // Per point
        bool Constant;
        std::vector<int32_t> JointMap; // Skeleton joint of each of the target's joints, empty when they match
        uint32_t JointCount, Points;
        bool Unmapped{false}; // Weighs a joint the skeleton lacks
    };
    std::vector<Job> jobs;
    std::set<std::string, std::less<>> skinned;
    std::map<std::string_view, uint32_t> skeleton_by_path;
    for (uint32_t s = 0; s < animation.Skeletons.size(); ++s) skeleton_by_path.emplace(animation.Skeletons[s].Path, s);
    for (const auto &binding : bindings) {
        const auto found = skeleton_by_path.find(binding.Path);
        if (found == skeleton_by_path.end()) continue;
        const auto &skeleton = animation.Skeletons[found->second];
        for (const auto &target : binding.Targets) {
            if (!skinned.insert(target.Path).second) continue;
            const auto mesh = mesh_of(target.Path);
            const auto primvars = PrimvarsOf(std::span{&target.Target, 1u});
            const auto indices = std::ranges::find(primvars, std::string_view{"skel:jointIndices"}, &Primvar::Name), weights = std::ranges::find(primvars, std::string_view{"skel:jointWeights"}, &Primvar::Name);
            if (indices != primvars.end() && weights != primvars.end()) {
                auto index_array = GetArray<int32_t>(indices->Value);
                auto weight_array = GetArray<float>(weights->Value);
                const auto influences = std::max(indices->ElementSize, 1u);
                const bool constant = indices->Interpolation == "constant";
                const size_t expected = constant ? influences : size_t(mesh ? mesh->Points : 0u) * influences;
                if (!mesh) {
                    problem(std::format("{} prims are left out of skinning", TypeName(target.Target)));
                } else if (!index_array || !weight_array || indices->Interpolation != weights->Interpolation || weights->ElementSize != indices->ElementSize || (!constant && indices->Interpolation != "vertex") || index_array->Elements.size() != expected || weight_array->Elements.size() != expected) {
                    problem(std::format("The skinned mesh {} has joint influences that do not match its points, so it is not skinned", target.Path));
                } else {
                    if (TokenOf(target.Target, "primvars:skel:skinningMethod", "classicLinear") == "dualQuaternion") problem("Dual quaternion skinning imports as linear skinning");
                    const auto joint_count = uint32_t(target.Joints ? target.Joints->size() : skeleton.Joints.size());
                    // A mesh that several gprims draw takes the joint influences of the first.
                    if (std::ranges::none_of(animation.Skins, [&](const SceneSkin &skin) { return skin.Mesh == mesh->Mesh; })) {
                        jobs.push_back({uint32_t(animation.Skins.size()), std::move(*index_array), std::move(*weight_array), influences, constant, target.JointMap, joint_count, mesh->Points});
                    }
                    // MeshEditor's attribute holds the skin's inverse bind matrices, which inverting the bind transforms again rounds.
                    const auto inverse_binds = GetArray<Matrix4d>(target.Target, "mesheditor:inverseBindMatrices");
                    animation.Skins.push_back({
                        .Mesh = mesh->Mesh,
                        .Node = mesh->Node,
                        .Skeleton = found->second,
                        .GeomBind = C.Transform(std::bit_cast<Matrix4>(target.GeomBind.Rows)),
                        .Joints = target.JointMap,
                        .InverseBinds = inverse_binds && inverse_binds->Elements.size() == joint_count ? inverse_binds->Elements | std::views::transform([&](const Matrix4d &m) { return C.Transform(std::bit_cast<Matrix4>(m.Rows)); }) | std::ranges::to<std::vector>() : std::vector<Matrix4>{},
                    });
                }
            }
            if (mesh && std::ranges::none_of(animation.BlendShapes, [&](const SceneBlendShapes &shapes) { return shapes.Mesh == mesh->Mesh; })) ReadBlendShapes(stage, target, *mesh, found->second, C, animation, problem);
        }
    }
    // Each point keeps its influences on the skin's joints in order, and constant influences repeat at every point.
    ParallelFor(uint32_t(jobs.size()), [&](uint32_t i) {
        auto &job = jobs[i];
        auto &deform = animation.Skins[job.Skin].Deform;
        deform.Groups = (job.Influences + 3u) / 4u;
        deform.Joints.assign(size_t(job.Points) * deform.Groups, uvec4{0});
        deform.Weights.assign(size_t(job.Points) * deform.Groups, vec4{0});
        for (uint32_t p = 0; p < job.Points; ++p) {
            const size_t from = job.Constant ? 0u : size_t(p) * job.Influences, to = size_t(p) * deform.Groups;
            uint32_t n = 0;
            for (uint32_t k = 0; k < job.Influences; ++k) {
                const auto joint = job.Indices.Elements[from + k];
                const auto weight = job.Weights.Elements[from + k];
                if (SkeletonJoint(joint, job.JointCount, job.JointMap) >= 0) {
                    deform.Joints[to + n / 4u][n % 4u] = uint32_t(joint);
                    deform.Weights[to + n / 4u][n % 4u] = weight;
                    ++n;
                } else {
                    job.Unmapped |= weight != 0.f;
                }
            }
            NormalizeWeights(std::span{deform.Weights}.subspan(to, deform.Groups));
        }
    });
    for (const auto &job : jobs) {
        if (job.Unmapped) problem("Weights on joints a skinned mesh's skeleton lacks are left out");
    }
}
} // namespace usd
