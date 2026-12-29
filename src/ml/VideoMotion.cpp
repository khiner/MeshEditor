#include "ml/CameraTurns.h"
#include "ml/Compiled.h"
#include "ml/Geometry.h"
#include "ml/Retarget.h"

#include "Parallel.h"
#include "VideoReader.h"
#include "metal/Upscale.h"
#include "numeric/MatrixMath.h"

#include <future>
#include <ranges>

// MeshEditorML's models/gem-x/export.py describes the functions' inputs and outputs.
namespace ml {
using numeric::AngleAxis, numeric::mat3, numeric::vec2, numeric::vec4;
namespace {
constexpr int CropSide{256}, PointColumns{192}, FrameFeatures{1024}, FrameValues{655};
constexpr size_t Joints{77};
// The batches that the image networks have traces for. A clip's last keys take the small one if they fit it.
constexpr size_t SmallBatch{8}, PointsBatch{16}, BodyBatch{24};
// Of a frame's values. The joints' turns are at the start, without the first joint's.
constexpr size_t CameraTurnAt{640}, WorldTurnAt{646}, VelocityAt{652};
// The joints whose contacts with the ground the model predicts: each ankle and toe joint, then the wrists
constexpr std::array ContactJoints{"LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase", "LeftHand", "RightHand"};
constexpr size_t Contacts{ContactJoints.size()};

// A square around the person
struct Crop {
    vec2 Middle;
    float Side;

    bool operator==(const Crop &) const = default;
};

// The boxes of the person who takes up the most of the video, with those between and around them where no box was found. Empty without a person.
// Each frame's box is one of those found or none, and the sequence has the greatest sum of areas less the cost of its jumps.
std::vector<vec4> PersonBoxes(std::span<const std::vector<vec4>> people) {
    constexpr uint32_t None{~0u}, Recent{90};
    constexpr float LongAbsence{1.f};
    struct Found {
        vec4 Box;
        vec2 Middle, Size;
        uint32_t Frame, Before{None};
        float Sum{0.f};
    };
    std::vector<Found> found;
    float largest = 0.f;
    for (uint32_t frame = 0u; frame < people.size(); ++frame) {
        for (const auto &box : people[frame]) {
            const vec2 from{box}, to{box.z, box.w}, size = to - from;
            if (!(size.x > 0.f && size.y > 0.f)) continue;
            found.push_back({box, (from + to) * .5f, size, frame});
            largest = std::max(largest, size.x * size.y);
        }
    }
    if (found.empty()) return {};
    // Of the boxes that are not recent, only the one with the greatest sum can come before another.
    uint32_t best = 0u, earlier = 0u;
    for (uint32_t i = 0u, recent = 0u; i < found.size(); ++i) {
        auto &here = found[i];
        for (; found[recent].Frame + Recent < here.Frame; ++recent) {
            if (found[recent].Sum > found[earlier].Sum) earlier = recent;
        }
        for (uint32_t j = earlier; found[j].Frame < here.Frame; j = std::max(j + 1u, recent)) {
            const auto &last = found[j];
            const vec2 larger = Max(last.Size, here.Size);
            // The box of one person moves and changes this much between frames.
            const float still = .3f + .05f * float(here.Frame - last.Frame);
            const float jump = j < recent ? LongAbsence : 2.f * std::max(Distance(last.Middle, here.Middle) / std::max(larger.x, larger.y) - still, 0.f) + std::max(std::abs(std::log(here.Size.y / last.Size.y)) - .5f, 0.f);
            if (const float sum = last.Sum - jump; sum > here.Sum) here.Sum = sum, here.Before = j;
        }
        // Each frame counts, so that a person far from the camera is followed too.
        here.Sum += .5f + .5f * here.Size.x * here.Size.y / largest;
        if (here.Sum > found[best].Sum) best = i;
    }
    std::vector<std::optional<vec4>> boxes(people.size());
    for (uint32_t i = best; i != None; i = found[i].Before) boxes[found[i].Frame] = found[i].Box;
    return Filled(boxes);
}

// The mean of each value and those within `reach` of it, with the values at the ends repeated: by the weights of a Gaussian, or equal ones without a deviation
template<typename T> std::vector<T> Smoothed(const std::vector<T> &values, int reach, float deviation = INFINITY) {
    const int last = int(values.size()) - 1;
    std::vector<T> smoothed;
    for (int i = 0; i <= last; ++i) {
        T sum{};
        float weights = 0.f;
        for (int off = -reach; off <= reach; ++off) {
            const float weight = std::exp(-.5f * float(off * off) / (deviation * deviation));
            sum += values[size_t(std::clamp(i + off, 0, last))] * weight, weights += weight;
        }
        smoothed.push_back(sum / weights);
    }
    return smoothed;
}

// The square crops that the networks trained on
std::vector<Crop> CropsOf(std::vector<vec4> boxes, vec2 picture) {
    const vec2 last = picture - 1.f;
    for (auto &box : boxes) box = Clamp(box, vec4{}, vec4{last.x, last.y, last.x, last.y});
    std::vector<Crop> crops;
    for (const auto &box : Smoothed(boxes, 2)) {
        crops.push_back({{(box.x + box.z) * .5f, (box.y + box.w) * .5f}, 1.2f * std::max(box.w - box.y, (box.z - box.x) / .75f)});
    }
    return crops;
}

// The people in a video's pictures, searched as far as their crops are needed
struct PeopleSearch {
    // The crop of the followed person at each key, of the first `count` keys at least or all of the video's. Empty while no person is found.
    std::vector<Crop> Crops(size_t count) {
        // The Neural Engine takes half as long for two pictures at once.
        std::array<DecodedImage, 2> pictures;
        std::array<uint32_t, 2> shown{}; // The keys that each is for
        std::array<std::future<std::vector<vec4>>, 2> found;
        const auto take = [&](size_t i) {
            if (shown[i] > 0u) People.insert(People.end(), shown[i], found[i].get());
        };
        size_t i = 0u;
        for (; !Ended && People.size() < count; i ^= 1u) {
            take(i);
            auto &picture = pictures[i];
            shown[i] = Video.Next(picture);
            Ended = shown[i] == 0u;
            if (Ended) continue;
            Size = {picture.Width, picture.Height};
            found[i] = std::async(std::launch::async, [&picture] { return PeopleBoxes(picture.Pixels, {picture.Width, picture.Height}); });
        }
        take(i), take(i ^ 1u);
        return CropsOf(PersonBoxes(People), Size);
    }

    VideoReader Video;
    std::vector<std::vector<vec4>> People{}; // At each key searched
    vec2 Size{}; // Of a picture
    bool Ended{false};
};

// Three channels from 0 to 1, black outside of the picture. The crop is `texels` texels wide, of which the middle `columns` are written, and its left and top edges are the centers of its first texels.
void WriteCrop(const DecodedImage &picture, const Crop &crop, float texels, int columns, std::span<vec3> out) {
    const float step = crop.Side / texels, left = crop.Middle.x - crop.Side * .5f + step * float((CropSide - columns) / 2), top = crop.Middle.y - crop.Side * .5f;
    const auto *pixels = reinterpret_cast<const uint8_t *>(picture.Pixels.data());
    ParallelEach(out.size(), [&](size_t i) {
        out[i] = mtl::Bilinear(left + step * float(i % size_t(columns)), top + step * float(i / size_t(columns)), [&](int column, int row) {
            if (column < 0 || row < 0 || column >= int(picture.Width) || row >= int(picture.Height)) return vec3{};
            const auto *texel = pixels + (size_t(row) * picture.Width + size_t(column)) * 4u;
            return vec3{texel[0], texel[1], texel[2]} / 255.f;
        });
    });
}

// Whether a position is on the person, whose limbs are about this wide for half the side of the crop
std::function<bool(vec2)> PersonAt(std::span<const vec3> points, const Crop &crop, std::span<const Joint> skeleton) {
    constexpr float Sure{.5f}, Width{.24f};
    std::vector<std::array<vec2, 2>> limbs;
    for (size_t joint = 1u; joint < skeleton.size(); ++joint) {
        const auto &point = points[joint], &parent = points[size_t(skeleton[joint].Parent)];
        if (point.z > Sure && parent.z > Sure) limbs.push_back({point, parent});
    }
    return [limbs = std::move(limbs), crop](vec2 position) {
        const vec2 at = (position - crop.Middle) / (crop.Side * .5f);
        // The points of a person who is hardly seen do not cover them.
        if (limbs.size() < 6u) return std::abs(at.x) < 1.f && std::abs(at.y) < 1.f;
        return std::ranges::any_of(limbs, [&](const auto &limb) {
            const vec2 along = limb[1] - limb[0], from = at - limb[0];
            return Distance(from, along * std::clamp(Dot(from, along) / std::max(Dot(along, along), 1e-6f), 0.f, 1.f)) < Width;
        });
    };
}

// An image network's values for the crop at each key. The network is then freed.
// `crops_from` returns the crops of all keys, or at least those of the three batches from a key. `places` has the second input's row of each key, or is empty.
// Call `read` with each picture and the first key that shows it, on the thread that prepares a batch while the GPU computes the one before.
std::vector<float> RunCrops(std::string_view name, size_t batch, VideoReader video, auto &&crops_from, float texels, int columns, std::vector<vec3> places, auto &&read) {
    const size_t size = size_t(CropSide) * size_t(columns);
    DecodedImage picture;
    uint32_t shown = 0u; // The keys that the picture is still for
    size_t known = 0u; // The crops so far
    // Empty if the video cannot be read
    const auto prepared = [&](size_t first) -> std::vector<vec3> {
        const auto crops = crops_from(first);
        known = crops.size();
        if (known <= first) return {};
        // A short clip takes less memory in small batches, and the last keys take less time than in a batch that they do not fill.
        const size_t count = known <= batch || known - first + SmallBatch <= batch ? SmallBatch : batch;
        std::vector<vec3> rows(count * size);
        for (size_t key = first; key < std::min(first + count, known); ++key, --shown) {
            if (shown == 0u) {
                shown = video.Next(picture);
                if (shown == 0u) return {};
                read(key, picture);
            }
            WriteCrop(picture, crops[key], texels, columns, std::span{rows}.subspan((key - first) * size, size));
        }
        return rows;
    };
    if (!places.empty()) places.resize(places.size() + batch);
    auto next = std::async(std::launch::async, prepared, size_t{0u});
    next.wait(); // It finds the clip's length.
    // A batch frees more than the default limit keeps, and each new buffer costs time. One or two batches gain too little for the memory.
    const size_t kept = known < 3u * batch ? 0u : MediumCacheBytes;
    return Run([&] -> std::vector<float> {
        const ScopedFunction network{name};
        std::vector<float> all;
        std::optional<mx::array> computing;
        size_t end = 0u;
        for (size_t first = 0u; next.valid(); first = end) {
            const auto rows = next.get();
            if (rows.empty()) return {};
            const int count = int(rows.size() / size);
            end = first + size_t(count);
            if (end < known) next = std::async(std::launch::async, prepared, end);
            // A smaller batch cannot use the kept buffers.
            if (size_t(count) < batch) mx::clear_cache();
            std::vector inputs{mx::array{Floats(rows).data(), {count, CropSide, columns, 3}}};
            if (!places.empty()) inputs.push_back(View(Floats(places).subspan(first * 3u), {count, 3}));
            auto values = network.Call(inputs).at(0);
            mx::async_eval(values);
            if (computing) all.append_range(Values(*computing));
            computing = std::move(values);
        }
        all.append_range(Values(*computing));
        // Without those that fill the last batch
        all.resize(all.size() / end * known);
        return all;
    },
               kept);
}

// The first two rows of a rotation
quat TurnOf(const float *rows) {
    const auto given = Points({rows, 6u});
    const vec3 across = Normalize(given[0]), up = Normalize(given[1] - across * Dot(across, given[1]));
    return ToQuat(Transpose(mat3{across, up, Cross(across, up)}));
}

struct Take {
    std::vector<Joint> Skeleton;
    std::array<size_t, Contacts> Grounded; // The joints of the contacts
    std::vector<quat> Turns; // Per key then joint, each relative to its parent
    std::vector<vec3> Root;

    std::span<quat> Key(size_t key) { return std::span{Turns}.subspan(key * Joints, Joints); }
    Pose PoseAt(size_t key) { return PoseOf(Skeleton, Key(key), Root[key]); }
};

// Add up the person's velocities along a frame with +Y up and the camera's first view along -Z, which turns about +Y with the camera.
void Travel(Take &take, std::span<const float> values, std::span<const quat> turns) {
    std::vector<float> angles;
    for (size_t key = 0u; key < turns.size(); ++key) {
        const auto *row = &values[key * FrameValues];
        const quat from_camera = TurnOf(row + WorldTurnAt) * Conjugate(TurnOf(row + CameraTurnAt));
        const vec3 ahead{0.f, 0.f, 1.f}, view = from_camera * ahead, next = from_camera * Conjugate(turns[key]) * ahead;
        angles.push_back(std::atan2(next.z * view.x - next.x * view.z, next.x * view.x + next.z * view.z));
    }
    angles = Smoothed(angles, 12, 3.f);
    // The model's frame has gravity along +Y and the view along +Z.
    const quat upright{0.f, 1.f, 0.f, 0.f};
    float angle = 0.f;
    vec3 at{};
    for (size_t key = 0u; key < turns.size(); ++key) {
        if (key > 0u) angle -= angles[key];
        const auto *row = &values[key * FrameValues];
        const quat turn = Normalize(upright * AngleAxis(angle, {0.f, 1.f, 0.f}) * TurnOf(row + WorldTurnAt));
        take.Key(key)[0] = turn;
        take.Root.push_back(at);
        at += turn * Points({row + VelocityAt, 3u})[0];
    }
}

// Take the motion of still joints out of the body's path over the ground, and put the ground at zero height.
// The path's height drifts. On level ground, it is the height that puts the lowest joint on the ground at each key that a still joint near it supports.
void HoldRoot(Take &take, std::span<const float> contacts, bool level_ground) {
    constexpr float Near{.2f}, HeightDeviation{2.f}, PathDeviation{3.f};
    const size_t keys = take.Root.size();
    std::vector<vec3> held;
    std::vector<float> low;
    std::vector<std::optional<float>> supported(keys);
    Pose before;
    for (size_t key = 0u; key < keys; ++key) {
        auto pose = take.PoseAt(key);
        low.push_back(std::ranges::min(pose.At, {}, &vec3::y).y);
        vec3 slid{};
        float weights = 0.f;
        for (size_t c = 0u; key > 0u && c < Contacts; ++c) {
            const float logit = contacts[(key - 1u) * Contacts + c];
            if (!(logit > 0.f)) continue;
            // The logits are at most about ten.
            const float weight = std::exp(std::min(logit, 30.f));
            const vec3 at = pose.At[take.Grounded[c]];
            slid += (at - before.At[take.Grounded[c]]) * weight, weights += weight;
            if (level_ground && at.y < low[key] + Near) supported[key] = low[key];
        }
        held.push_back(key == 0u ? take.Root[0] : held.back() + take.Root[key] - take.Root[key - 1u] - (weights > 0.f ? slid / weights : vec3{}));
        before = std::move(pose);
    }
    auto ground = Filled(supported, std::ranges::min(low));
    for (size_t key = 0u; key < keys; ++key) ground[key] = std::min(ground[key], low[key]);
    ground = Smoothed(ground, 8, HeightDeviation);
    const auto path = Smoothed(held, 12, PathDeviation);
    for (size_t key = 0u; key < keys; ++key) take.Root[key] = {path[key].x, take.Root[key].y - ground[key], path[key].z};
}

// Turn the joints above a limb's last contact, but for the one that the limb hangs from, to bring those at contacts toward `targets`, by cyclic coordinate descent as the reference does.
void Bend(Take &take, size_t key, size_t last, std::span<const vec3, Contacts> targets) {
    constexpr int Passes{2};
    std::array<size_t, 5> limb{};
    limb.back() = take.Grounded[last];
    for (size_t i = limb.size() - 1u; i > 0u; --i) limb[i - 1u] = size_t(take.Skeleton[limb[i]].Parent);
    for (int pass = 0; pass < Passes; ++pass) {
        for (size_t i = 1u; i + 1u < limb.size(); ++i) {
            const auto pose = take.PoseAt(key);
            const vec3 at = pose.At[limb[i]];
            const quat own = pose.Turned[limb[i]];
            std::optional<quat> turned;
            for (size_t c = 0u; c < Contacts; ++c) {
                if (!std::ranges::contains(limb | std::views::drop(i + 1u), take.Grounded[c])) continue;
                const vec3 from = pose.At[take.Grounded[c]] - at, to = targets[c] - at;
                if (!(Length(from) > 1e-6f && Length(to) > 1e-6f)) continue;
                const quat toward = Slerp(own, Rotation(Normalize(from), Normalize(to)) * own, float(i + 1u) / float(limb.size()));
                turned = turned ? Slerp(*turned, toward, .5f) : toward;
            }
            if (turned) take.Key(key)[limb[i]] = Normalize(Conjugate(pose.Turned[limb[i - 1u]]) * *turned);
        }
    }
}

// Keep a joint where it was in the key before by how sure its contact is.
void HoldContacts(Take &take, std::span<const float> contacts) {
    std::array<vec3, Contacts> targets;
    for (size_t key = 0u; key < take.Root.size(); ++key) {
        const auto pose = take.PoseAt(key);
        for (size_t c = 0u; c < Contacts; ++c) {
            const float held = key == 0u ? 0.f : 1.f / (1.f + std::exp(-contacts[(key - 1u) * Contacts + c]));
            targets[c] = Mix(pose.At[take.Grounded[c]], targets[c], held);
        }
        for (const size_t last : {1u, 3u, 4u, 5u}) Bend(take, key, last, targets);
    }
}
} // namespace

bool WriteVideoMotion(const std::filesystem::path &video, const VideoMotion &inputs, std::span<const int32_t> parents, std::span<const mat4> rest, const std::filesystem::path &file) {
    constexpr auto Unread = "The motion model cannot read the video";
    const auto skeleton = ReadSkeleton(FileOf("video2motion", ".skeleton"));
    // Without keys, to fail before the model runs
    if (skeleton.size() != Joints || !Retarget(skeleton, {}, {}, parents, rest)) return false;
    const auto reader = [&] { return VideoReader{video, inputs.Start, std::clamp(inputs.Seconds, MinVideoMotionSeconds, MaxVideoMotionSeconds), MotionRate}; };

    PeopleSearch people{reader()};
    // Search for each batch while the GPU computes the one before, and take the crops that the keys so far give. Those of later keys seldom change them.
    constexpr size_t Ahead{32};
    const auto begun = std::async(std::launch::async, [&] { people.Crops(PointsBatch + Ahead); }); // While the second reader opens
    std::vector<Crop> tried;
    const auto crops_so_far = [&](size_t first) {
        begun.wait();
        auto crops = people.Crops(first + PointsBatch + Ahead);
        if (crops.empty()) crops = people.Crops(SIZE_MAX);
        tried.resize(first);
        tried.append_range(crops | std::views::drop(first));
        return crops;
    };
    const auto points_of = [&](auto &&crops_from) { return RunCrops("video2motion.points.mlx", PointsBatch, reader(), crops_from, CropSide - 1.f, PointColumns, {}, [](size_t, const DecodedImage &) {}); };
    auto points = points_of(crops_so_far);
    const auto crops = people.Crops(SIZE_MAX);
    const size_t keys = people.People.size();
    if (keys < 2u) return Failed(Unread, "it does not decode, or it ends before the start time");
    if (crops.empty()) return Failed(Unread, "it shows no person");
    if (points.size() != keys * Joints * 3u) return false;
    size_t changed = keys; // The keys up to the last one that was tried with another crop
    while (changed > 0u && tried[changed - 1u] == crops[changed - 1u]) --changed;
    if (changed > 0u) {
        const auto again = points_of([&](size_t) { return std::span{crops}.first(changed); });
        if (again.empty()) return false;
        std::ranges::copy(again, points.begin());
    }

    // Decode the video for each network, so that only one network is in memory.
    const vec2 size = people.Size;
    const float focal = Length(size) * .5f / std::tan(inputs.FieldOfView * .5f);
    std::vector<vec3> places;
    for (const auto &[middle, side] : crops) places.emplace_back((middle - size * .5f) / focal, side / focal);
    CameraTurns camera{focal};
    std::vector<size_t> starts; // The first key of each picture
    const auto follow = [&](size_t key, const DecodedImage &picture) {
        starts.push_back(key);
        camera.Add(picture, PersonAt(Points(points).subspan(key * Joints, Joints), crops[key], skeleton));
    };
    const auto features = RunCrops("video2motion.body.mlx", BodyBatch, reader(), [&](size_t) { return std::span{crops}; }, float(CropSide), CropSide, places, follow);
    if (features.size() != keys * FrameFeatures) return false;

    // From each key to the next. The camera is still while a picture is shown.
    std::vector<quat> turns(keys);
    starts.push_back(keys);
    for (size_t i = 0u; const auto turn : camera.Turns()) turns[starts[++i] - 1u] = turn;
    std::vector<vec3> rotated;
    for (const auto turn : turns) {
        const mat3 rows = Transpose(ToMat3(turn));
        rotated.append_range(std::array{rows[0], rows[1]});
    }
    const auto moved = Run([&] {
        const int count = int(keys);
        return FunctionOf("video2motion.motion.mlx")({View<float>(points, {count, int(Joints), 3}), View(Floats(places), {count, 3}), View(Floats(rotated), {count, 6}), View<float>(features, {count, FrameFeatures})}) | std::views::transform([](const mx::array &values) { return Values(values); }) | std::ranges::to<std::vector>();
    });
    if (moved.size() != 3u) return false;
    const auto &values = moved[0], &contacts = moved[1], &offsets = moved[2];
    if (values.size() != keys * FrameValues || contacts.size() != keys * Contacts || offsets.size() != Joints * 3u) return false;
    if (!std::ranges::all_of(moved | std::views::join, [](float value) { return std::isfinite(value); })) return false;

    Take take{.Skeleton = skeleton, .Turns = std::vector<quat>(keys * Joints)};
    for (size_t joint = 0u; joint < Joints; ++joint) take.Skeleton[joint].Offset = Points(offsets)[joint];
    for (size_t key = 0u; key < keys; ++key) {
        for (size_t joint = 1u; joint < Joints; ++joint) take.Key(key)[joint] = TurnOf(&values[key * FrameValues + (joint - 1u) * 6u]);
    }
    std::ranges::transform(ContactJoints, take.Grounded.begin(), [&](const char *name) { return size_t(std::ranges::find(skeleton, name, &Joint::Name) - skeleton.begin()); });
    Travel(take, values, turns);
    HoldRoot(take, contacts, inputs.LevelGround);
    HoldContacts(take, contacts);
    return Retarget(take.Skeleton, take.Turns, take.Root, parents, rest, file);
}
} // namespace ml
