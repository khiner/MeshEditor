#include "usd/Skel.h"

#include "Parallel.h"
#include "animation/Fields.h"
#include "animation/MorphWeights.h"
#include "armature/Armature.h"
#include "armature/ArmatureComponents.h"

#include <format>

namespace usd {
namespace {
constexpr uint32_t NoJoint{~0u};

std::vector<std::string> Tokens(Prim prim, std::string_view name) {
    const auto tokens = GetArray<Token>(prim, name);
    if (!tokens) return {};
    return *tokens | std::views::transform(&Token::Text) | std::ranges::to<std::vector>();
}

std::vector<int32_t> JointMap(std::span<const std::string> joints, std::span<const std::string> skeleton_joints) {
    std::map<std::string_view, int32_t> index;
    for (uint32_t j = 0; j < skeleton_joints.size(); ++j) index.emplace(skeleton_joints[j], int32_t(j));
    return joints | std::views::transform([&](const std::string &joint) { const auto found = index.find(joint); return found == index.end() ? -1 : found->second; }) | std::ranges::to<std::vector>();
}

// Skip channels padded with the rest value to fill a USD array.
bool AtRest(std::span<const float> values, std::span<const float> rest) {
    for (size_t i = 0; i < values.size(); ++i)
        if (values[i] != rest[i % rest.size()]) return false;
    return true;
}

// UsdSkel requires translation, rotation and scale channels together.
void ReadJointChannels(Prim animation, SceneSkeleton &skeleton, const Conversion &C, const StageTime &time, const std::function<void(std::string)> &problem) {
    const auto joints = Tokens(animation, "joints");
    const auto joint_of = JointMap(joints, skeleton.Joints);
    const auto translations = AttributeOf(animation, "translations"), rotations = AttributeOf(animation, "rotations"), scales = AttributeOf(animation, "scales");
    if (!translations || !rotations || !scales || !IsAuthored(*translations) || !IsAuthored(*rotations) || !IsAuthored(*scales)) return;
    const auto read = [&]<typename T, auto M>(Attribute attribute, std::string_view name, bool relative, auto convert) {
        using Words = std::array<float, sizeof(Transform{}.*M) / sizeof(float)>;
        const auto target = animation::Target<&BoneDelta::Value, M>();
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
            kept.push_back(time.Seconds(t));
            for (uint32_t a = 0; a < joints.size(); ++a) values[a].append_range(std::bit_cast<Words>(convert(array->Elements[a])));
        }
        if (kept.empty()) return;
        const auto keyed = Tokens(animation, std::format("mesheditor:keyedAtRest:{}", name));
        // Drop the samples that export filled in at the key times of other joints.
        std::vector<std::vector<uint32_t>> filled(joints.size());
        if (const auto pairs = GetArray<int32_t>(animation, std::format("mesheditor:filled:{}", name)); pairs && kept.size() == times.size()) {
            const auto &e = pairs->Elements;
            for (size_t i = 0; i + 1u < e.size(); i += 2u)
                if (uint32_t(e[i]) < joints.size() && uint32_t(e[i + 1u]) < kept.size()) filled[e[i]].push_back(uint32_t(e[i + 1u]));
        }
        const auto own = [&](uint32_t a, const auto &all, size_t width) {
            std::remove_cvref_t<decltype(all)> held;
            for (size_t sample = 0; sample < kept.size(); ++sample)
                if (!std::ranges::binary_search(filled[a], uint32_t(sample))) held.insert(held.end(), all.begin() + sample * width, all.begin() + (sample + 1u) * width);
            return held;
        };
        for (uint32_t a = 0; a < joints.size(); ++a) {
            const auto j = joint_of[a];
            if (j < 0) continue;
            auto rest = relative ? Transform{}.*M : skeleton.Rest[j].*M;
            if constexpr (std::same_as<T, Quatf>) rest = Normalize(rest);
            if constexpr (std::same_as<T, Half3>)
                for (unsigned i = 0; i < 3; ++i) rest[i] = float(Half(rest[i]));
            if (AtRest(values[a], std::bit_cast<Words>(rest)) && !std::ranges::contains(keyed, joints[a])) continue;
            if (skeleton.Tracks.empty()) skeleton.Tracks.resize(skeleton.Joints.size());
            auto &ch = skeleton.Tracks[j].emplace_back(AnimationChannel{.Target = target, .Times = own(a, kept, 1u), .Keys = own(a, values[a], std::tuple_size_v<Words>)});
            if (!relative) ConvertBoneChannel(ch, skeleton.Rest[j], true);
        }
    };
    // MeshEditor exports full-precision rest-relative keys alongside the USD arrays.
    const auto held = [&](std::string_view name) {
        const auto attr = AttributeOf(animation, std::format("mesheditor:{}", name));
        return attr && IsAuthored(*attr) ? attr : std::nullopt;
    };
    const auto p = held("translations"), r = held("rotations"), s = held("scales");
    read.template operator()<Float3, &Transform::P>(p.value_or(*translations), "translations", bool(p), [&](auto v) { return C.Point(v); });
    read.template operator()<Quatf, &Transform::R>(r.value_or(*rotations), "rotations", bool(r), [&](auto v) { return r ? C.Rotation(v) : Normalize(C.Rotation(v)); });
    const auto scale = [&](auto v) { return C.ScaleFactors({float(v[0]), float(v[1]), float(v[2])}); };
    if (s) read.template operator()<Float3, &Transform::S>(*s, "scales", true, scale);
    else read.template operator()<Half3, &Transform::S>(*scales, "scales", false, scale);
}

void ReadBlendShapes(const Stage &stage, const SkinTarget &target, MeshRef mesh, std::set<uint32_t> &shaped, uint32_t skeleton_index, const Conversion &C, SceneAnimation &animation, const std::function<void(std::string)> &problem) {
    const auto &skeleton = animation.Skeletons[skeleton_index];
    auto names = Tokens(target.Target, "skel:blendShapes");
    const auto relationship = RelationshipOf(target.Target, "skel:blendShapeTargets");
    const auto paths = relationship ? Targets(*relationship) : std::vector<std::string>{};
    if (names.empty() && paths.empty()) return;
    if (names.size() != paths.size()) return problem(std::format("The mesh {} names {} blend shapes and targets {}, so its blend shapes are left out", target.Path, names.size(), paths.size()));
    const auto count = uint32_t(names.size()), points = mesh.Points;
    SceneBlendShapes shapes{.Mesh = mesh.Mesh, .Skeleton = skeleton_index, .Node = mesh.Node, .Names = std::move(names), .Paths = paths};
    auto &data = shapes.Targets;
    // Geometry is shared. The binding's animation source and channel order belong to the object.
    if (shaped.insert(mesh.Mesh).second) {
        for (uint32_t s = 0; s < count; ++s) {
            auto &family = data.Shapes.emplace_back();
            family.Primary = {s + 1, s, shapes.Names[s]};
            const auto shape = PrimAt(stage, paths[s]);
            const auto invalid = [&](std::string_view name) { problem(std::format("Invalid blend shape {}.{} on {}", paths[s], name, target.Path)); };
            if (!shape || !IsSchema(*shape, "BlendShape")) {
                invalid("offsets");
                continue;
            }
            const auto index_attr = AttributeOf(*shape, "pointIndices");
            const bool indexed = index_attr && IsAuthored(*index_attr);
            const auto indices = indexed ? GetArray<int32_t>(*index_attr) : std::nullopt;
            if (indexed && (!indices || std::ranges::any_of(indices->Elements, [&](int32_t i) { return uint32_t(i) >= points; }))) {
                invalid("pointIndices");
                continue;
            }
            const auto n = indices && !indices->Elements.empty() ? indices->Elements.size() : size_t(points);
            const auto read = [&](ShapeLayer &layer, const std::string &name) {
                const auto offsets = GetArray<Float3>(*shape, name);
                const auto normals = GetArray<Float3>(*shape, name == "offsets" ? "normalOffsets" : name + ":normalOffsets");
                if (!offsets || offsets->Elements.size() != n || (normals && !normals->Elements.empty() && normals->Elements.size() != n)) {
                    invalid(name);
                    return false;
                }
                layer.Normals = normals && !normals->Elements.empty();
                auto &sparse = data.Sparse.emplace_back();
                sparse.Layer = layer.Layer;
                if (indices) sparse.Indices.assign_range(indices->Elements);
                sparse.Values.reserve(n);
                const auto finite = [](vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); };
                for (size_t i = 0; i < n; ++i) {
                    const auto &d = sparse.Values.emplace_back(C.Point(offsets->Elements[i]), layer.Normals ? C.Direction(normals->Elements[i]) : vec3{});
                    if (!finite(d.PositionDelta) || !finite(d.NormalDelta)) {
                        data.Sparse.pop_back();
                        invalid(name);
                        return false;
                    }
                }
                return true;
            };
            if (!read(family.Primary, "offsets")) continue;
            for (const auto &name : PropertyNames(*shape)) {
                if (!name.starts_with("inbetweens:") || (name.ends_with(":normalOffsets") && name != "inbetweens:normalOffsets")) continue;
                const auto attr = AttributeOf(*shape, name);
                if (!attr) continue;
                const auto meta = Metadata(*attr, "weight");
                if (!meta || meta->Type != UsdStorageFloat || meta->Bytes.size() != sizeof(float)) {
                    invalid(name);
                    continue;
                }
                float w;
                std::memcpy(&w, meta->Bytes.data(), sizeof(w));
                if (!family.CanInsert(w)) {
                    invalid(name);
                    continue;
                }
                const auto l = count + data.TargetCount;
                ShapeLayer layer{l + 1, l, name.substr(11), w};
                if (read(layer, name)) {
                    family.Inbetweens.push_back(std::move(layer));
                    ++data.TargetCount;
                }
            }
            std::ranges::sort(family.Inbetweens, {}, &ShapeLayer::Weight);
        }
        data.TargetCount += count;
    }
    // Map blend weights by name with zero for missing shapes.
    shapes.Targets.DefaultWeights.assign(count, 0.f);
    const auto source = skeleton.Animation.empty() ? std::nullopt : PrimAt(stage, skeleton.Animation);
    const auto weights_attribute = source ? AttributeOf(*source, "blendShapeWeights") : std::nullopt;
    if (weights_attribute) {
        const auto weighed = Tokens(*source, "blendShapes");
        const auto shape_of = JointMap(shapes.Names, weighed);
        const auto weights_at = [&](Time t, std::vector<float> &out) {
            const auto weights = GetArray<float>(*weights_attribute, t);
            if (!weights || weights->Elements.size() != weighed.size() || !std::ranges::all_of(weights->Elements, [](float v) { return std::isfinite(v); })) return false;
            for (const auto a : shape_of) out.push_back(a < 0 ? 0.f : weights->Elements[a]);
            return true;
        };
        if (std::vector<float> defaults; weights_at({}, defaults)) shapes.Targets.DefaultWeights = std::move(defaults);
        std::vector<double> times;
        std::vector<float> values;
        for (const auto t : TimeSamples(*weights_attribute)) {
            if (weights_at(t, values)) times.push_back(animation.Time.Seconds(t));
        }
        if (!AtRest(values, shapes.Targets.DefaultWeights))
            shapes.Weights = AnimationChannel{.Target = {state::Key<MorphWeightRange>(), 0, uint16_t(count)}, .Times = std::move(times), .Keys = std::move(values)};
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
    if (auto names = Tokens(prim, "mesheditor:boneNames"); names.size() == n) skeleton.BoneNames = std::move(names);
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
    // Prefer preserved rest transforms to rounded matrix decompositions.
    const auto held = [&]<typename T>(std::string_view name) {
        const auto array = GetArray<T>(prim, name);
        return array && array->Elements.size() == n ? std::vector<T>{array->Elements.begin(), array->Elements.end()} : std::vector<T>{};
    };
    if (const auto translations = held.template operator()<Float3>("mesheditor:restTranslations"), scales = held.template operator()<Float3>("mesheditor:restScales"); !translations.empty() && !scales.empty()) {
        if (const auto rotations = held.template operator()<Quatf>("mesheditor:restRotations"); !rotations.empty()) {
            for (uint32_t j = 0; j < n; ++j) skeleton.Rest[j] = {.P = C.Point(translations[j]), .R = C.Rotation(rotations[j]), .S = C.ScaleFactors(scales[j])};
        }
    }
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
    // Inherit the nearest authored animation source.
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
    struct Job {
        uint32_t Skin;
        Array<int32_t> Indices;
        Array<float> Weights;
        std::optional<Array<int32_t>> IndexMap, WeightMap;
        uint32_t Influences;
        uint32_t JointCount, Points;
        std::string_view Path;
        bool Unmapped{}, Repaired{};
    };
    std::vector<Job> jobs;
    std::set<std::string, std::less<>> skinned;
    std::map<std::string_view, uint32_t> skeleton_by_path;
    for (uint32_t s = 0; s < animation.Skeletons.size(); ++s) skeleton_by_path.emplace(animation.Skeletons[s].Path, s);
    std::set<uint32_t> meshes, shaped;
    for (const auto &binding : bindings) {
        const auto found = skeleton_by_path.find(binding.Path);
        if (found == skeleton_by_path.end()) continue;
        const auto &skeleton = animation.Skeletons[found->second];
        for (const auto &target : binding.Targets) {
            if (!skinned.insert(target.Path).second) continue;
            const auto mesh = mesh_of(target.Path);
            const auto &primvars = target.SkinPrimvars;
            const auto indices = std::ranges::find(primvars, std::string_view{"skel:jointIndices"}, &Primvar::Name), weights = std::ranges::find(primvars, std::string_view{"skel:jointWeights"}, &Primvar::Name);
            if ((indices == primvars.end()) != (weights == primvars.end())) problem(std::format("Incomplete joint influences on {}", target.Path));
            if (indices != primvars.end() && weights != primvars.end()) {
                auto index_array = GetArray<int32_t>(indices->Value);
                auto weight_array = GetArray<float>(weights->Value);
                const auto influences = std::max(indices->ElementSize, 1u);
                const bool constant = indices->Interpolation == "constant";
                const size_t expected = constant ? influences : size_t(mesh ? mesh->Points : 0u) * influences;
                auto index_map = indices->Indices ? GetArray<int32_t>(*indices->Indices) : std::nullopt;
                auto weight_map = weights->Indices ? GetArray<int32_t>(*weights->Indices) : std::nullopt;
                const auto valid = [&](const auto &values, const auto &map) {
                    if (!values) return false;
                    const size_t n = values->Elements.size();
                    if (!map) return n == expected;
                    return n % influences == 0 && map->Elements.size() == expected / influences &&
                        std::ranges::all_of(map->Elements, [&](int32_t j) { return j >= 0 && size_t(j) < n / influences; });
                };
                if (!mesh) {
                    problem(std::format("{} prims are left out of skinning", TypeName(target.Target)));
                } else if ((target.Joints && target.Joints->empty()) || indices->Interpolation != weights->Interpolation || weights->ElementSize != indices->ElementSize || (!constant && indices->Interpolation != "vertex") || !valid(index_array, index_map) || !valid(weight_array, weight_map)) {
                    problem(std::format("The skinned mesh {} has joint influences that do not match its points, so it is not skinned", target.Path));
                } else {
                    const auto method_attr = std::ranges::find(primvars, "skel:skinningMethod", &Primvar::Name);
                    const auto method = method_attr == primvars.end() ? std::string{"classicLinear"} : Get<Token>(method_attr->Value).value_or(Token{"classicLinear"}).Text;
                    if (method != "classicLinear" && method != "dualQuaternion") problem(std::format("Unknown skinning method {} on {}, using linear", method, target.Path));
                    const auto joint_count = uint32_t(target.Joints ? target.Joints->size() : skeleton.Joints.size());
                    if (meshes.insert(mesh->Mesh).second) {
                        jobs.push_back({uint32_t(animation.Skins.size()), std::move(*index_array), std::move(*weight_array), std::move(index_map), std::move(weight_map), influences, joint_count, constant ? 1u : mesh->Points, target.Path});
                    }
                    // Avoid inversion rounding by using preserved inverse bind matrices.
                    const auto inverse_binds = GetArray<Matrix4d>(target.Target, "mesheditor:inverseBindMatrices");
                    animation.Skins.push_back({
                        .Mesh = mesh->Mesh,
                        .Node = mesh->Node,
                        .Skeleton = found->second,
                        .GeomBind = C.Transform(std::bit_cast<Matrix4>(Get<Matrix4d>(target.Target, "mesheditor:geometryBind").value_or(target.GeomBind).Rows)),
                        .DualQuaternion = method == "dualQuaternion",
                        .Joints = target.JointMap,
                        .InverseBinds = inverse_binds && inverse_binds->Elements.size() == joint_count ? inverse_binds->Elements | std::views::transform([&](const Matrix4d &m) { return C.Transform(std::bit_cast<Matrix4>(m.Rows)); }) | std::ranges::to<std::vector>() : std::vector<Matrix4>{},
                    });
                }
            }
            if (mesh) ReadBlendShapes(stage, target, *mesh, shaped, found->second, C, animation, problem);
        }
    }
    for (uint32_t i = 0; i < animation.Skins.size(); ++i) {
        auto &skin = animation.Skins[i];
        auto &list = animation.Skeletons[skin.Skeleton].SkinSlots;
        const auto at = std::ranges::find_if(list, [&](auto j) {
            const auto &other = animation.Skins[j];
            return other.GeomBind == skin.GeomBind && other.Joints == skin.Joints && other.InverseBinds == skin.InverseBinds;
        });
        skin.Slot = uint32_t(at - list.begin());
        if (at == list.end()) list.push_back(i);
    }
    // Keep constant influences compact until creating editable vertex layers.
    ParallelFor(uint32_t(jobs.size()), [&](uint32_t i) {
        auto &job = jobs[i];
        auto &skin = animation.Skins[job.Skin];
        auto &deform = skin.Deform;
        deform.Groups = (job.Influences + 3u) / 4u;
        deform.Joints.assign(size_t(job.Points) * deform.Groups, uvec4{0});
        deform.Weights.assign(size_t(job.Points) * deform.Groups, vec4{0});
        for (uint32_t p = 0; p < job.Points; ++p) {
            const auto from = [&](const auto &map) { return (map ? size_t(map->Elements[p]) : p) * job.Influences; };
            const auto ji = from(job.IndexMap), wi = from(job.WeightMap), to = size_t(p) * deform.Groups;
            uint32_t n = 0;
            for (uint32_t k = 0; k < job.Influences; ++k) {
                const auto joint = job.Indices.Elements[ji + k];
                const auto weight = job.Weights.Elements[wi + k];
                if (!std::isfinite(weight) || weight < -std::numeric_limits<float>::epsilon()) {
                    job.Repaired = true;
                    continue;
                }
                if (SkeletonJoint(joint, job.JointCount, skin.Joints) >= 0) {
                    deform.Joints[to + n / 4u][n % 4u] = uint32_t(joint);
                    deform.Weights[to + n / 4u][n % 4u] = weight;
                    ++n;
                } else {
                    job.Unmapped |= weight != 0.f;
                }
            }
            const auto point = std::span{deform.Weights}.subspan(to, deform.Groups);
            const float scale = WeightScale(point);
            if (scale != 1) {
                job.Repaired = true;
                for (auto &w : point) w *= scale;
            }
        }
    });
    for (const auto &job : jobs) {
        if (job.Unmapped) problem(std::format("Weights on missing joints of {} are left out", job.Path));
        if (job.Repaired) problem(std::format("Invalid or unnormalized weights on {} were repaired", job.Path));
    }
}
} // namespace usd
