#include "gltf/TransformExport.h"
#include "TransformMath.h"
#include "animation/Refine.h"
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

namespace gltf {
fastgltf::TRS Trs(const Transform &t) {
    return {.translation = std::bit_cast<fastgltf::math::fvec3>(t.P), .rotation = std::bit_cast<fastgltf::math::fquat>(t.R), .scale = std::bit_cast<fastgltf::math::fvec3>(t.S)};
}

namespace {
// A sheared affine is two valid glTF nodes: translation * U * signed scale, followed by V transpose.
// Keep the right basis continuous across samples when singular values cross or become equal.
struct Factors {
    Transform Outer;
    quat Inner;
};
Factors Factor(Affine m, quat previous = {}) {
    const auto basis = ToMat3(previous);
    const Affine aligned{m.Linear * Transpose(basis), m.P};
    const auto t = ToTransform(aligned);
    if (SameLinear(ToAffine(t).Linear, aligned.Linear)) return {t, previous};
    int n = 3, count = 24, info = 0;
    char all = 'A';
    mat3 u, vt;
    vec3 scale;
    float work[24];
    sgesvd_(&all, &all, &n, &n, &m.Linear[0].x, &n, &scale.x, &u[0].x, &n, &vt[0].x, &n, work, &count, &info);
    if (info != 0) return {t, previous};
    const auto axes = Transpose(vt), prior = Transpose(basis);
    std::array<int, 3> order{0, 1, 2}, best = order;
    float score = -1;
    do {
        float sum = 0;
        for (int i = 0; i < 3; ++i) sum += std::abs(Dot(axes[order[i]], prior[i]));
        if (sum > score) {
            score = sum;
            best = order;
        }
    } while (std::next_permutation(order.begin(), order.end()));
    mat3 left, right;
    vec3 s;
    for (int i = 0; i < 3; ++i) {
        const int j = best[i];
        const float sign = Dot(axes[j], prior[i]) < 0 ? -1.f : 1.f;
        left[i] = sign * u[j];
        right[i] = sign * axes[j];
        s[i] = scale[j];
    }
    if (Determinant(right) < 0) {
        right[0] = -right[0];
        left[0] = -left[0];
    }
    if (Determinant(left) < 0) {
        left[0] = -left[0];
        s.x = -s.x;
    }
    return {{m.P, Normalize(ToQuat(left)), s}, Normalize(ToQuat(Transpose(right)))};
}

// Retain key times and subdivide turns before converting from angles to shortest-path quaternions.
std::vector<double> SampleTimes(const TransformOp &op, const AnimationChannel &ch, bool inverse, double fps, bool &sampled) {
    const bool euler = IsAngle(op.Kind);
    const bool nonlinear = op.Kind == OpKind::Matrix || (inverse && op.Kind == OpKind::Scale) || ch.Interp == AnimationInterpolation::CubicSpline || HasEulerOrder(op.Kind);
    std::vector<double> times;
    times.reserve(ch.Times.size());
    // glTF key times are floats. Keep the last key when two times round to the same float.
    const auto append = [&](double t) {
        if (times.empty() || float(t) > float(times.back())) times.push_back(t);
        else {
            sampled = true;
            times.back() = t;
        }
    };
    for (size_t i = 0; i < ch.Times.size(); ++i) {
        const double end = ch.Times[i];
        if (i && ch.Interp != AnimationInterpolation::Step && (ch.Blocked(i) || ch.Blocked(i - 1))) {
            // A block holds the preceding pose until the boundary, then clears the operation.
            sampled = true;
            const float before = std::nextafter(float(end), -INFINITY);
            if (before > float(times.back())) append(before);
        } else if (i && ch.Interp != AnimationInterpolation::Step) {
            const double start = ch.Times[i - 1];
            double steps = nonlinear ? std::ceil((end - start) * fps) : 1;
            if (euler) {
                std::array<double, 16> a, b;
                const auto from = ch.Key(i - 1, a), to = ch.Key(i, b);
                double degrees = 0;
                for (size_t j = 0; j < from.size(); ++j) degrees += std::abs(from[j] - to[j]);
                steps = std::max(steps, std::ceil(degrees / 90.));
            }
            sampled |= nonlinear || steps > 65536;
            steps = std::min(steps, 65536.);
            for (int k = 1; k < steps; ++k) append(std::lerp(start, end, k / steps));
        }
        append(end);
    }
    return times;
}
} // namespace

size_t TransformExport::Add(size_t index, const Transform &rest, const TransformStack &stack, const AnimationClips *clips, double fps, double end, const Write &write) {
    const auto animations = clips ? std::span{clips->Clips} : std::span<const AnimationClip>{};
    const TransformKeys keys{clips};
    for (auto &op : stack.Values) Projective |= op.Projective;
    size_t child = index;
    const auto parent = [&](const Transform &t) {
        auto &node = Parents.emplace_back();
        node.transform = Trs(t);
        node.children.emplace_back(child);
        child = First + Parents.size() - 1;
        return child;
    };
    if (!keys.Operations) {
        const auto offset = EvaluateStack(stack).Value;
        const auto local = offset * ToAffine(rest);
        if (!keys.Base() && SameLinear(ToAffine(ToTransform(local)).Linear, local.Linear)) return index;
        const auto parts = Factor(offset);
        if (parts.Inner != quat{}) parent({.R = parts.Inner});
        parent(parts.Outer);
        return child;
    }
    // Keep the original node for its mesh, skin, ordinary channels and descendants.
    // A linked inverse reads the same keys and occupies its own place in the chain.
    for (auto ref : stack.Order | std::views::reverse) {
        const auto &op = stack.At(ref);
        const bool matrix = op.Kind == OpKind::Matrix;
        const bool scale = op.Kind >= OpKind::Scale && op.Kind <= OpKind::ScaleZ;
        const auto evaluate = [&](std::span<const double> v, quat prior) {
            const auto m = op.Evaluate(v, ref.Inverse);
            if (matrix) return Factor(m, prior);
            if (scale) return Factors{{.S = {m.Linear[0].x, m.Linear[1].y, m.Linear[2].z}}, {}};
            return Factors{{.P = m.P, .R = Normalize(ToQuat(m.Linear))}, {}};
        };
        const auto init = evaluate(op.Default, quat{});
        const auto inner = matrix ? parent({.R = init.Inner}) : 0;
        const auto outer = parent(init.Outer);
        for (auto &clip : animations) {
            auto *ch = clip.Find(OpTarget(op));
            if (!ch || ch->Times.empty()) continue;
            AnimationChannel track{};
            track.Interp = ch->Interp == AnimationInterpolation::Step ? AnimationInterpolation::Step : AnimationInterpolation::Linear;
            if (ch->Curve()) {
                Sampled = true;
                auto linear = animation::LinearCurve<float>(*ch, end, op.Default.empty() ? 0 : op.Default.front());
                track.Times = SampleTimes(op, linear, ref.Inverse, fps, Sampled);
            } else track.Times = SampleTimes(op, *ch, ref.Inverse, fps, Sampled);
            // Write each sample directly into its output channels, keeping only the previous rotations.
            using enum fastgltf::AnimationPath;
            const bool translate = op.Kind <= OpKind::TranslateZ, rotate = op.Kind >= OpKind::RotateX;
            std::vector<float> p, q, s, inner_q;
            auto previous = init;
            const auto append = [&](auto &out, auto &value, quat prior = {}) {
                constexpr auto width = sizeof(value) / sizeof(float);
                if (out.empty()) out.reserve(track.Times.size() * width);
                if constexpr (std::same_as<decltype(value), quat &>)
                    if (Dot(prior, value) < 0) value = -value;
                for (unsigned i = 0; i < width; ++i) out.push_back(value[i]);
            };
            for (double time : track.Times) {
                std::array<double, 16> v;
                auto sample = evaluate(op.Sample(*ch, time, v), previous.Inner);
                if (matrix || translate) append(p, sample.Outer.P);
                if (rotate) append(q, sample.Outer.R, previous.Outer.R);
                if (matrix || scale) append(s, sample.Outer.S);
                if (matrix) append(inner_q, sample.Inner, previous.Inner);
                previous = sample;
            }
            const auto emit = [&](size_t node, fastgltf::AnimationPath path, auto &values) {
                if (values.empty()) return;
                track.Target.Count = path == Rotation ? 4 : 3;
                track.Values() = std::move(values);
                write(clip.Animation, {.nodeIndex = node, .path = path}, track);
            };
            emit(outer, Translation, p);
            emit(outer, Scale, s);
            emit(outer, Rotation, q);
            emit(inner, Rotation, inner_q);
        }
    }
    return child;
}
} // namespace gltf
