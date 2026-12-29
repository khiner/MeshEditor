#include "ml/Retarget.h"

#include "File.h"
#include "numeric/MatrixMath.h"

#include <limits>
#include <print>
#include <ranges>
#include <sstream>

namespace ml {
namespace {
using numeric::mat3;
constexpr uint32_t None{~0u};
// Of the model's toe joint over the floor, in a planted foot
constexpr float PlantedToeHeight{.02f};

std::vector<float> Along(std::span<const vec3> at, std::span<const uint32_t> path) {
    std::vector<float> along{0.f};
    for (size_t i = 1u; i < path.size(); ++i) along.push_back(along.back() + Distance(at[path[i - 1u]], at[path[i]]));
    return along;
}

struct Tree {
    std::vector<vec3> At;
    std::vector<uint32_t> Parents; // None for a root
    std::vector<std::vector<uint32_t>> Children;
    std::vector<uint32_t> Next; // The child on the longest path below, or None
    std::vector<float> Reach; // That path's length
    std::vector<vec3> Middle; // Of the joint and all below it

    float Span(uint32_t a, uint32_t b) const { return Distance(At[a], At[b]); }
    // Several chains of similar length leave the joint, as fingers leave a wrist.
    bool Splits(uint32_t joint) const {
        return std::ranges::count_if(Children[joint], [&](uint32_t child) { return Next[child] != None && Span(joint, child) + Reach[child] >= .5f * Reach[joint]; }) > 1;
    }
    std::vector<uint32_t> Chain(uint32_t joint) const {
        std::vector<uint32_t> chain;
        for (; joint != None; joint = Next[joint]) chain.push_back(joint);
        return chain;
    }
};

std::optional<Tree> TreeOf(std::span<const int32_t> parents, std::span<const mat4> rest) {
    const size_t bones = parents.size();
    Tree tree{.Parents = {parents.begin(), parents.end()}, .Children = std::vector<std::vector<uint32_t>>(bones), .Next = std::vector(bones, None), .Reach = std::vector(bones, 0.f)};
    for (const auto &bone : rest) tree.At.emplace_back(bone[3].x, bone[3].y, bone[3].z);
    tree.Middle = tree.At;
    std::vector<uint32_t> counts(bones, 1u);
    for (uint32_t bone = uint32_t(bones); bone-- > 0u;) {
        if (parents[bone] >= int32_t(bone) || !Finite(tree.At[bone])) return {};
        const vec3 sum = tree.Middle[bone];
        tree.Middle[bone] = sum / float(counts[bone]);
        const auto parent = tree.Parents[bone];
        if (parent == None) continue;
        tree.Middle[parent] += sum, counts[parent] += counts[bone];
        tree.Children[parent].push_back(bone);
        if (const float reach = tree.Span(parent, bone) + tree.Reach[bone]; tree.Next[parent] == None || reach > tree.Reach[parent]) tree.Next[parent] = bone, tree.Reach[parent] = reach;
    }
    return tree;
}

// The joints that bound a limb's two long bones. A short arm has no End. After is the chain's joint past End.
struct Limb {
    uint32_t Upper, Lower, End{None}, After{None};
    std::vector<uint32_t> Chain;
};
std::array<vec3, 2> BonesOf(std::span<const vec3> at, const Limb &limb) { return {at[limb.Lower] - at[limb.Upper], limb.End == None ? vec3{} : at[limb.End] - at[limb.Lower]}; }
float LengthOf(std::span<const vec3> at, const Limb &limb) {
    const auto [upper, lower] = BonesOf(at, limb);
    return Length(upper) + Length(lower);
}
// Three joints of the chain whose two bones are straight and within a quarter of `ratio` in length, with the least before them and the most after.
// The limits before and after skip twist joints, a collar or hip joint and a hand or foot.
Limb LimbOf(const Tree &tree, uint32_t joint, float ratio, bool arm) {
    const auto chain = tree.Chain(joint);
    const auto before = Along(tree.At, chain);
    const float lead = arm ? .8f : .5f;
    Limb limb{.Upper = chain[0], .Lower = chain[1], .Chain = chain};
    std::tuple least{std::numeric_limits<float>::max(), size_t{0u}, size_t{0u}, 0.f};
    for (size_t e = 1u; e < chain.size(); ++e) {
        // No joint past a split is the limb's.
        for (size_t w = e + 1u; w < chain.size() && !tree.Splits(chain[w - 1u]); ++w) {
            for (size_t s = 0u; s < e; ++s) {
                const float upper = tree.Span(chain[s], chain[e]), lower = tree.Span(chain[e], chain[w]);
                if (!(upper > 0.f && lower > 0.f)) continue;
                const float off = std::abs(std::log(upper / lower / ratio));
                const float bent = (before[w] - before[s]) / (upper + lower) - 1.f;
                const float cost = std::max(off - std::log(1.25f), 0.f) + std::max(bent - .05f, 0.f) + std::max(before[s] / upper - lead, 0.f) + std::max((before.back() - before[w]) / lower - 1.5f, 0.f);
                if (const std::tuple found{cost, chain.size() - s, w, off}; found < least) {
                    const auto after = size_t(std::ranges::upper_bound(before, before[w]) - before.begin());
                    least = found, limb.Upper = chain[s], limb.Lower = chain[e], limb.End = chain[w], limb.After = after < chain.size() ? chain[after] : None;
                }
            }
        }
    }
    if (arm && limb.End == chain.back()) {
        const auto from = tree.Parents[limb.End];
        const vec3 bone = tree.At[limb.End] - tree.At[from];
        // One of several ends that leave a joint together, such as claws, stays with the others. A twist joint is on the bone.
        const bool claws = std::ranges::any_of(tree.Children[from], [&](uint32_t child) { return Length(Cross(tree.At[child] - tree.At[from], bone)) > .05f * Dot(bone, bone); });
        // Bones of too different lengths are a collar and an upper arm.
        const bool collar = !claws && std::get<0>(least) > .4f;
        if (collar) limb.Upper = limb.Lower, limb.Lower = limb.End;
        if (claws || collar) limb.End = None;
    }
    return limb;
}

struct Body {
    std::vector<uint32_t> Spine, Neck; // Up to the chest, and from the chest to the head
    std::array<Limb, 2> Arms, Legs; // Left, then right
    mat3 Axes; // Columns: the body's left, up and forward
};

// A character is modeled along its space's axes even when its rest pose leans or turns.
vec3 Snapped(vec3 direction) {
    for (uint32_t axis = 0u; axis < 3u; ++axis) {
        if (std::abs(direction[axis]) < .94f) continue;
        vec3 snapped{};
        snapped[axis] = std::copysign(1.f, direction[axis]);
        return snapped;
    }
    return direction;
}

// Legs are two similar chains from one joint that run the same way, which sets down. The chest is a joint above them with a chain to each side that ends above the ankles.
std::optional<Body> BodyOf(const Tree &tree, float arm_ratio, float leg_ratio) {
    struct Pair {
        uint32_t Above, A, B;
        float Reach;
    };
    std::vector<Pair> pairs;
    const auto bends = [&](uint32_t joint) { return tree.Next[joint] != None && tree.Next[tree.Next[joint]] != None; };
    for (uint32_t joint = 0u; joint < tree.At.size(); ++joint) {
        const auto &children = tree.Children[joint];
        for (auto a = children.begin(); a != children.end(); ++a) {
            for (auto b = a + 1; b != children.end(); ++b) {
                const auto [low, high] = std::minmax(tree.Reach[*a], tree.Reach[*b]);
                if (bends(*a) && bends(*b) && low >= .75f * high) pairs.push_back({joint, *a, *b, low});
            }
        }
    }
    // Arms can also pair, so try each pair as the legs, longest first.
    std::ranges::stable_sort(pairs, std::greater{}, &Pair::Reach);
    for (const auto &pair : pairs) {
        const std::array legs{LimbOf(tree, pair.A, leg_ratio, false), LimbOf(tree, pair.B, leg_ratio, false)};
        if (legs[0].End == None || legs[1].End == None) continue;
        const auto down = [&](const Limb &leg) { return Normalize(tree.At[leg.End] - tree.At[leg.Upper]); };
        if (!(Dot(down(legs[0]), down(legs[1])) >= .7f)) continue;
        const vec3 up = Snapped(-Normalize(down(legs[0]) + down(legs[1])));
        const auto middle = [&](const Limb &limb) { return (tree.At[limb.Upper] + tree.At[limb.Lower] + tree.At[limb.End]) / 3.f; };
        const float leg_length = (LengthOf(tree.At, legs[0]) + LengthOf(tree.At, legs[1])) * .5f;
        vec3 across = middle(legs[0]) - middle(legs[1]);
        across -= up * Dot(across, up);
        if (!(Length(across) > 1e-3f * leg_length)) continue;
        across = Normalize(across);
        const vec3 ankles = (tree.At[legs[0].End] + tree.At[legs[1].End]) * .5f;
        const auto grounded = [&](uint32_t joint) { return !(Dot(tree.At[joint] - ankles, up) > .3f * leg_length); };

        // A root above the hips can hold the pelvis and the spine as two children.
        for (uint32_t root = pair.Above, below = None; root != None; below = root, root = tree.Parents[root]) {
            const auto skipped = [&](uint32_t child) { return child == below || child == pair.A || child == pair.B; };
            // How far a chain is to the left, or zero along the middle, as a neck, a tail or a cape is
            const auto side_of = [&](uint32_t joint, uint32_t child) {
                const float side = Dot(tree.Middle[child] - tree.At[joint], across);
                return std::abs(side) < .1f * (tree.Span(joint, child) + tree.Reach[child]) ? 0.f : side;
            };
            Body body{.Legs = legs};
            uint32_t chest = None;
            float best = 0.f;
            std::vector<uint32_t> trunk{root};
            for (size_t i = 0u; i < trunk.size(); ++i) {
                const auto joint = trunk[i];
                std::array first{None, None};
                std::array scores{0.f, 0.f};
                for (const auto child : tree.Children[joint]) {
                    if (skipped(child)) continue;
                    trunk.push_back(child);
                    const float side = side_of(joint, child);
                    const auto chain = tree.Chain(child);
                    // A quadruped's front legs reach the ground.
                    if (chain.size() < 2u || side == 0.f || std::ranges::any_of(chain, grounded)) continue;
                    // Hair, wings and cloth also hang in pairs, without fingers.
                    const bool hand = std::ranges::any_of(chain, [&](uint32_t link) { return tree.Splits(link); });
                    const float score = (tree.Span(joint, child) + tree.Reach[child]) * (hand ? 2.f : 1.f);
                    if (const size_t s = side<0.f; score> scores[s]) first[s] = child, scores[s] = score;
                }
                const float score = std::min(scores[0], scores[1]);
                if (!(score > best)) continue;
                std::array arms{LimbOf(tree, first[0], arm_ratio, true), LimbOf(tree, first[1], arm_ratio, true)};
                // A quadruped's spine runs level, a spider's legs leave its body at one height as a cape's sides leave the chest, and two fingers are far from the other hand.
                const vec3 rise = (tree.At[arms[0].Upper] + tree.At[arms[1].Upper] - tree.At[pair.A] - tree.At[pair.B]) * .5f;
                if (Dot(rise, up) >= std::max(.7f * Length(rise), .25f * leg_length) && Length(rise) <= 5.f * leg_length) chest = joint, best = score, body.Arms = std::move(arms);
            }
            if (chest == None) continue;
            // A second pair of legs outside of the body is a quadruped's.
            const auto within = [&](uint32_t joint) {
                while (joint != root && joint != None) joint = tree.Parents[joint];
                return joint == root;
            };
            if (std::ranges::any_of(pairs, [&](const Pair &other) { return other.Reach >= .75f * pair.Reach && !within(other.Above) && grounded(tree.Chain(other.A).back()) && grounded(tree.Chain(other.B).back()); })) break;

            // The head is on a joint's highest chain along the middle: at its first joint with several children, or else the last with any.
            const auto neck_of = [&](uint32_t joint) {
                std::vector<uint32_t> neck{joint};
                float top = 0.f;
                for (const auto child : tree.Children[joint]) {
                    if (skipped(child) || side_of(joint, child) != 0.f || side_of(chest, child) != 0.f) continue;
                    auto chain = tree.Chain(child);
                    const float height = std::ranges::max(chain | std::views::transform([&](uint32_t link) { return Dot(tree.At[link] - tree.At[joint], up); }));
                    if (!(height > top)) continue;
                    top = height;
                    const auto head = std::ranges::find_if(chain, [&](uint32_t link) { return tree.Children[link].size() > 1u || !bends(link); });
                    chain.erase(head + 1, chain.end());
                    neck = {joint};
                    neck.append_range(chain);
                }
                return neck;
            };
            body.Neck = neck_of(chest);
            // Where one arm leaves the spine above the other, its chain starts with the rest of the spine, and the neck leaves the end of that.
            for (auto &arm : body.Arms) {
                for (size_t i = 0u; body.Neck.size() == 1u && arm.Chain[i] != arm.Upper; ++i) {
                    body.Neck = neck_of(arm.Chain[i]);
                    if (body.Neck.size() == 1u) continue;
                    chest = arm.Chain[i];
                    arm.Chain.erase(arm.Chain.begin(), arm.Chain.begin() + ptrdiff_t(i) + 1);
                }
            }
            for (auto joint = chest; joint != tree.Parents[root]; joint = tree.Parents[joint]) body.Spine.insert(body.Spine.begin(), joint);

            // Knees and feet point forward and elbows back. A flat skeleton faces as glTF's does when upright.
            vec3 forward = Cross(across, up);
            float faces = 0.f;
            for (const auto &leg : legs) faces += Dot(tree.At[leg.Lower] - (tree.At[leg.Upper] + tree.At[leg.End]) * .5f + tree.At[leg.Chain.back()] - tree.At[leg.End], forward) / leg_length;
            for (const auto &arm : body.Arms) {
                if (arm.End != None) faces += Dot((tree.At[arm.Upper] + tree.At[arm.End]) * .5f - tree.At[arm.Lower], forward) / LengthOf(tree.At, arm);
            }
            if (std::abs(faces) < 1e-3f) faces = Dot(Rotation({0.f, 1.f, 0.f}, up) * vec3{0.f, 0.f, 1.f}, forward);
            if (faces < 0.f) {
                forward = -forward;
                std::swap(body.Legs[0], body.Legs[1]);
                std::swap(body.Arms[0], body.Arms[1]);
            }
            forward = Snapped(forward);
            forward = Normalize(forward - up * Dot(forward, up));
            body.Axes = {Cross(up, forward), up, forward};
            return body;
        }
    }
    return {};
}

// The least move from the origin into both balls, or to the nearest point to both where they are apart.
vec3 Into(const std::array<vec3, 2> &centers, const std::array<float, 2> &radii) {
    for (size_t ball = 0u; ball < 2u; ++ball) {
        const float far = Length(centers[ball]);
        const vec3 moved = far > radii[ball] ? centers[ball] * (1.f - radii[ball] / far) : vec3{};
        if (Length(moved - centers[1u - ball]) <= radii[1u - ball] * (1.f + 1e-5f)) return moved;
    }
    const vec3 between = centers[1] - centers[0];
    const float apart = Length(between), along = (apart * apart + radii[0] * radii[0] - radii[1] * radii[1]) / (2.f * apart);
    const vec3 axis = between / apart, middle = centers[0] + axis * along, out = -middle + axis * Dot(middle, axis);
    return middle + out * (std::sqrt(std::max(radii[0] * radii[0] - along * along, 0.f)) / std::max(Length(out), 1e-9f));
}
} // namespace

Pose PoseOf(std::span<const Joint> skeleton, std::span<const quat> turns, vec3 root) {
    Pose pose;
    for (size_t j = 0u; j < skeleton.size(); ++j) {
        const auto &[_, parent, offset] = skeleton[j];
        pose.At.push_back(parent < 0 ? root : pose.At[size_t(parent)] + pose.Turned[size_t(parent)] * offset);
        pose.Turned.push_back(Normalize(parent < 0 ? turns[j] : pose.Turned[size_t(parent)] * turns[j]));
    }
    return pose;
}

bool Retarget(std::span<const Joint> skeleton, std::span<const quat> rotations, std::span<const vec3> root, std::span<const int32_t> parents, std::span<const mat4> rest, const std::filesystem::path &file) {
    const auto unfit = [] { return Failed("The motion model cannot animate the armature", "its bones do not have a human's layout"); };
    const size_t joints = skeleton.size(), bones = parents.size(), keys = root.size();
    if (rest.size() != bones || rotations.size() != keys * joints) return unfit();
    const auto bones_tree = TreeOf(parents, rest);
    if (!bones_tree) return unfit();
    const auto &tree = *bones_tree;

    bool named = true;
    const auto joint = [&](const std::string &name) {
        const auto found = std::ranges::find(skeleton, name, &Joint::Name);
        named &= found != skeleton.end();
        return uint32_t(found - skeleton.begin());
    };
    const uint32_t hips = joint("Hips"), upper_chest = joint("Chest");
    Body model{.Spine = {hips, joint("Spine1"), joint("Spine2"), upper_chest}, .Neck = {upper_chest, joint("Neck1"), joint("Neck2"), joint("Head")}};
    for (const auto &[side, name] : {std::pair{0u, std::string{"Left"}}, {1u, "Right"}}) {
        model.Arms[side] = {.Upper = joint(name + "Arm"), .Lower = joint(name + "ForeArm"), .End = joint(name + "Hand"), .Chain = {joint(name + "Shoulder")}};
        model.Legs[side] = {.Upper = joint(name + "Leg"), .Lower = joint(name + "Shin"), .End = joint(name + "Foot"), .After = joint(name + "ToeBase")};
    }
    if (!named) return unfit();
    const auto at = PoseOf(skeleton, std::vector<quat>(joints), {}).At;
    const auto ratio = [&](const Limb &limb) {
        const auto [upper, lower] = BonesOf(at, limb);
        return Length(upper) / Length(lower);
    };
    const auto body = BodyOf(tree, ratio(model.Arms[0]), ratio(model.Legs[0]));
    if (!body) return unfit();

    // Each driven bone turns from rest by its joints' turn from rest, after Align turns the bone's rest direction to the joint's.
    struct Drive {
        uint32_t Bone, From, To;
        float Blend;
        quat Align;
        mat3 Frame{}; // The bone's rest axes, without the scale of the bones above it
    };
    std::vector<Drive> drives;
    const auto drive = [&](uint32_t bone, uint32_t by, quat align = {}) {
        if (bone != None) drives.push_back({bone, by, by, 0.f, align});
    };
    // Each bone of a path after its first takes the turn at its place along the joints, by length.
    const auto follow = [&](std::span<const uint32_t> path, std::span<const uint32_t> knots) {
        const auto along = Along(tree.At, path), placed = Along(at, knots);
        for (size_t i = 1u; i < path.size(); ++i) {
            const float place = i + 1u < path.size() && along.back() > 0.f ? along[i] / along.back() * placed.back() : placed.back();
            size_t k = 1u;
            while (k + 1u < knots.size() && placed[k] < place) ++k;
            drives.push_back({path[i], knots[k - 1u], knots[k], std::clamp((place - placed[k - 1u]) / (placed[k] - placed[k - 1u]), 0.f, 1.f), {}});
        }
    };
    drive(body->Spine[0], hips);
    follow(body->Spine, model.Spine);
    follow(body->Neck, model.Neck);
    const mat3 to_model = Transpose(body->Axes);
    // The spine, head, collars and feet keep their rest shape. An arm or leg is first straightened to the model's, bone by bone.
    for (size_t side = 0u; side < 2u; ++side) {
        for (const bool leg : {false, true}) {
            const auto &own = (leg ? body->Legs : body->Arms)[side], &by = (leg ? model.Legs : model.Arms)[side];
            const auto own_bones = BonesOf(tree.At, own), by_bones = BonesOf(at, by);
            const auto align = [&](quat before, size_t bone) { return Normalize(Rotation(before * Normalize(to_model * own_bones[bone]), Normalize(by_bones[bone])) * before); };
            const quat upper = align({}, 0u), lower = own.End == None ? upper : align(upper, 1u);
            if (!leg && own.Chain[0] != own.Upper) drive(own.Chain[0], by.Chain[0]);
            drive(own.Upper, by.Upper, upper);
            drive(own.Lower, by.Lower, lower);
            drive(own.End, by.End, leg ? quat{} : lower);
            if (leg) drive(own.After, by.After);
        }
    }

    Motion motion;
    std::vector<uint32_t> drive_of(bones, None);
    for (auto &driven : drives) {
        const mat3 axes = ToMat3(rest[driven.Bone]);
        driven.Frame = {Normalize(axes[0]), Normalize(axes[1]), Normalize(axes[2])};
        // A scale of zero above a bone leaves it without axes.
        if (!(std::abs(Determinant(driven.Frame)) > 1e-6f)) return unfit();
        drive_of[driven.Bone] = uint32_t(motion.Bones.size());
        motion.Bones.push_back(driven.Bone);
    }
    motion.Rotations.resize(drives.size() * keys * 4u);
    auto *deltas = reinterpret_cast<quat *>(motion.Rotations.data());

    const mat3 to_delta = Inverse(ToMat3(rest[body->Spine[0]]));
    // The hips' middle and the ankles go where the model's do: travel from the first key in leg lengths, and height above a planted ankle.
    const auto &[left, right] = body->Legs;
    const auto &[model_left, model_right] = model.Legs;
    const vec3 middle = (tree.At[left.Upper] + tree.At[right.Upper]) * .5f, pivot = tree.At[body->Spine[0]];
    const vec3 ground = middle + body->Axes[1] * Dot((tree.At[left.End] + tree.At[right.End]) * .5f - middle, body->Axes[1]);
    const vec3 model_middle = (at[model_left.Upper] + at[model_right.Upper]) * .5f;
    const float scale = (LengthOf(tree.At, left) + LengthOf(tree.At, right)) / (LengthOf(at, model_left) + LengthOf(at, model_right));
    const float model_ankle = PlantedToeHeight + (at[model_left.End].y - at[model_left.After].y + at[model_right.End].y - at[model_right.After].y) * .5f;

    const quat axes = ToQuat(body->Axes);
    std::vector<quat> turns(bones), bends(bones);
    std::array<vec3, 2> ankles; // Each from its hip, in the model's axes
    vec3 start;
    for (size_t key = 0u; key < keys; ++key) {
        const auto [posed, turned] = PoseOf(skeleton, rotations.subspan(key * joints, joints), root[key]);
        const vec3 model_at = (posed[model_left.Upper] + posed[model_right.Upper]) * .5f;
        if (key == 0u) start = model_at;
        const auto placed = [&](vec3 model) { return vec3{model.x - start.x, model.y - model_ankle, model.z - start.z} * scale; };
        // An ankle is at the model's, moved aside along the foot by the difference in hip width.
        for (size_t side = 0u; side < 2u; ++side) {
            const auto &leg = model.Legs[side];
            const vec3 hip = to_model * (tree.At[body->Legs[side].Upper] - middle), aside = turned[leg.End] * vec3{1.f, 0.f, 0.f};
            const float flat = std::hypot(aside.x, aside.z);
            ankles[side] = placed(posed[leg.End]) - placed(model_at) - turned[hips] * hip;
            if (flat > 1e-3f) ankles[side] += vec3{aside.x, 0.f, aside.z} * ((hip.x - (at[leg.Upper].x - model_middle.x) * scale) / flat);
        }
        // The hips move the least that brings both ankles within reach, as in Kovar et al., "Footskate Cleanup for Motion Capture Editing".
        const vec3 moved = Into(ankles, {LengthOf(tree.At, left), LengthOf(tree.At, right)});
        const vec3 position = to_delta * (ground + body->Axes * (placed(model_at) + moved) - axes * turned[hips] * Conjugate(axes) * (middle - pivot) - pivot);
        motion.Positions.insert(motion.Positions.end(), {position.x, position.y, position.z});
        // Bones of other relative lengths bend a limb more or less than the model's, in its plane. An arm's end is as far from its first joint as the model's, in limb lengths.
        std::ranges::fill(bends, quat{});
        for (size_t side = 0u; side < 2u; ++side) {
            for (const bool leg : {false, true}) {
                const auto &own = (leg ? body->Legs : body->Arms)[side], &by = (leg ? model.Legs : model.Arms)[side];
                if (own.End == None) continue;
                const auto [model_upper, model_lower] = BonesOf(posed, by);
                const float upper = tree.Span(own.Upper, own.Lower), lower = tree.Span(own.Lower, own.End);
                const vec3 reach = leg ? ankles[side] - moved : (model_upper + model_lower) * ((upper + lower) / (Length(model_upper) + Length(model_lower)));
                const float far = std::clamp(Length(reach), std::abs(upper - lower), upper + lower);
                const vec3 along = reach / Length(reach), bend = model_upper - along * Dot(model_upper, along);
                if (!(far > 0.f) || !(Length(bend) > 1e-5f)) continue;
                const float cosine = std::clamp((upper * upper + far * far - lower * lower) / (2.f * upper * far), -1.f, 1.f);
                const vec3 to_lower = along * cosine + Normalize(bend) * std::sqrt(1.f - cosine * cosine);
                bends[own.Upper] = Rotation(Normalize(model_upper), to_lower);
                bends[own.Lower] = Rotation(Normalize(model_lower), Normalize(along * far - to_lower * upper));
            }
        }
        for (size_t bone = 0u; bone < bones; ++bone) {
            const auto d = drive_of[bone];
            const quat parent = tree.Parents[bone] == None ? quat{} : turns[tree.Parents[bone]];
            turns[bone] = parent;
            if (d == None) continue;
            const auto &[_, from, to, blend, align, frame] = drives[d];
            turns[bone] = Normalize(axes * bends[bone] * Slerp(turned[from], turned[to], blend) * align * Conjugate(axes));
            auto *delta = &deltas[d * keys + key];
            *delta = Normalize(ToQuat(Inverse(frame) * ToMat3(Conjugate(parent) * turns[bone]) * frame));
            // Keys interpolate along the shorter arc.
            if (key > 0u && Dot(delta[0], delta[-1]) < 0.f) *delta = -*delta;
        }
    }
    const uint32_t counts[]{uint32_t(motion.Bones.size()), uint32_t(keys)};
    return file.empty() || WriteRuns(file, std::array{std::as_bytes(std::span<const uint32_t>{counts}), std::as_bytes(std::span{motion.Bones}), std::as_bytes(std::span{motion.Rotations}), std::as_bytes(std::span{motion.Positions})});
}

// File format: one joint per line, as name, parent and offset.
std::vector<Joint> ReadSkeleton(const std::filesystem::path &file) {
    std::istringstream lines{File::ReadAsString(file).value_or("")};
    std::vector<Joint> skeleton;
    for (Joint joint; lines >> joint.Name >> joint.Parent >> joint.Offset[0] >> joint.Offset[1] >> joint.Offset[2]; skeleton.push_back(joint)) {
        if (joint.Parent >= int32_t(skeleton.size())) return {};
    }
    return skeleton;
}

bool Failed(const char *what, const char *error) {
    std::println(stderr, "{}: {}", what, error);
    return false;
}
} // namespace ml
