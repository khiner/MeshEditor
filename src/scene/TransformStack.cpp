#include "TransformMath.h"
#include "animation/Clips.h"
#include "numeric/Affine64.h"
#include "scene/SceneGraph.h"
#include "scene/WorldTransform.h"
#include "state/Registry.h"
#include <cmath>
#include <numbers>

TransformKeys::TransformKeys(const AnimationClips *clips) {
    if (!clips) return;
    for (auto &clip : clips->Clips)
        for (auto &ch : clip.Channels) {
            if (ch.Target.Component != state::Key<PosedLocal>()) continue;
            switch (ch.Target.Offset) {
                case offsetof(Transform, P): Position = true; break;
                case offsetof(Transform, R): Rotation = true; break;
                case offsetof(Transform, S): Scale = true; break;
                default: Operations = true; break;
            }
        }
}

uint32_t TransformStack::Insert(size_t position, OpKind kind, std::string_view suffix) {
    std::string name{suffix};
    for (unsigned i = 1; Contains(kind, name); ++i) name = std::string(suffix.empty() ? "op" : suffix) + std::to_string(i);
    Values.push_back({NextId++, kind, OpPrecision::Double, std::move(name), IdentityValue(kind)});
    const auto index = uint32_t(Values.size() - 1);
    Order.insert(Order.begin() + position, OpRef{index});
    return index;
}
namespace {
using namespace numeric;
Matrix4 Operation(OpKind k, std::span<const double> v, bool inv, bool *singular = nullptr) {
    using enum OpKind;
    Matrix4 m = Identity4;
    if (v.empty()) return m;
    if (k == Matrix) m = ExpandMatrix(v);
    else if (k == Translate || k == Scale) {
        for (int i = 0; i < 3; ++i) m[k == Translate ? 12 + i : 5 * i] = v[i];
    } else if (k <= TranslateZ) m[12 + int(k) - int(TranslateX)] = v[0];
    else if (k <= ScaleZ) {
        // OpenUSD applies the inverse flag to the scalar before building a single-axis scale.
        m[5 * (int(k) - int(ScaleX))] = inv ? -v[0] : v[0];
        return m;
    } else if (k == Orient) {
        const auto w = std::clamp(v[3], -1., 1.);
        const auto d = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        const auto f = d ? std::sqrt((1 - w * w) / d) : 0.;
        m = Rotation4(v[0] * f, v[1] * f, v[2] * f, w);
    } else {
        for (char axis : OpNames[int(k)].substr(6)) {
            const int a = axis - 'X', i = (a + 1) % 3, j = (a + 2) % 3;
            const double rad = v[v.size() == 1 ? 0 : a] * std::numbers::pi / 180;
            auto rotation = Identity4;
            rotation[5 * i] = rotation[5 * j] = std::cos(rad);
            rotation[4 * i + j] = std::sin(rad);
            rotation[4 * j + i] = -rotation[4 * i + j];
            m = Multiply(rotation, m);
        }
    }
    return inv ? InverseAffine(m, singular) : m;
}
Affine MatrixAffine(const Matrix4 &m) {
    Affine result;
    for (int i = 0; i < 12; ++i) {
        const float x = float(m[i + i / 3]);
        if (!std::isfinite(x)) return {};
        if (i < 9) result.Linear[i / 3][i % 3] = x;
        else result.P[i - 9] = x;
    }
    return result;
}
} // namespace

Affine TransformOp::Evaluate(std::span<const double> value, bool inverse) const {
    return MatrixAffine(Operation(Kind, value, inverse));
}

std::span<const double> TransformOp::Sample(const AnimationChannel &ch, double seconds, std::array<double, 16> &scratch) const {
    const auto out = std::span{scratch}.first(Width());
    if (!animation::SampleOperation(ch, seconds, out)) return {};
    if (Precision == OpPrecision::Half)
        for (auto &x : out) x = _Float16(x);
    return out;
}
StackPose EvaluateStack(const TransformStack &stack, std::span<const AnimationChannel> channels, double seconds, const UnkeyedPose *pending) {
    // Map persistent IDs to the ordered value rows without searching the clip for every operation.
    struct Data {
        std::array<double, 16> Scratch;
        std::span<const double> Value;
    };
    // Retain scratch space across owners and frames. Each linked pair samples its value only once.
    thread_local std::vector<Data> data;
    const auto n = stack.Values.size();
    if (data.size() < n) data.resize(n);
    for (size_t i = 0; i < n; ++i) data[i].Value = stack.Values[i].Default;
    for (auto &ch : channels) {
        if (!StackChannel(ch.Target)) continue;
        if (auto *op = stack.Find(ch.Target.Offset)) {
            auto &row = data[op - stack.Values.data()];
            row.Value = op->Sample(ch, seconds, row.Scratch);
        }
    }
    if (pending)
        for (auto &edit : pending->Edits)
            if (auto *op = stack.Find(edit.Id)) data[op - stack.Values.data()].Value = edit.Value;
    StackPose pose;
    if (!stack.Order.empty() && stack.Order.back().Inverse && CommonLayout(stack)) {
        const auto v = data[stack.Order.back().Index].Value;
        if (!v.empty()) pose.Pivot = vec3{float(v[0]), float(v[1]), float(v[2])};
    }
    auto m = numeric::Identity4;
    for (size_t i = 0; i < stack.Order.size(); ++i) {
        auto [index, inverse] = stack.Order[i];
        if (i + 1 < stack.Order.size() && stack.Order[i + 1] == OpRef{index, !inverse}) {
            ++i;
            continue;
        }
        m = numeric::Multiply(m, Operation(stack.Values[index].Kind, data[index].Value, inverse, &pose.SingularInverse));
    }
    pose.Value = MatrixAffine(m);
    return pose;
}
std::vector<double> OpValue(const state::Registry &r, state::Entity e, const TransformOp &op, double seconds) {
    std::array<double, 16> scratch;
    if (const auto *pending = r.try_get<const UnkeyedPose>(e))
        if (auto *edit = pending->Find(op.Id)) return edit->Value;
    const auto *channel = animation::ActiveChannel(r, e, OpTarget(op));
    if (!channel) return op.Default;
    auto v = op.Sample(*channel, seconds, scratch);
    return {v.begin(), v.end()};
}
void SetUnkeyed(state::Registry &r, state::Entity e, uint32_t id, std::span<const double> value) {
    auto &pending = r.get_or_emplace<UnkeyedPose>(e);
    auto *edit = pending.Find(id);
    if (!edit) edit = &pending.Edits.emplace_back(id);
    edit->Value.assign_range(value);
    r.patch<UnkeyedPose>(e);
}
void SetOpValue(state::Registry &r, state::Entity e, uint32_t id, std::vector<double> value) {
    const auto *op = r.get<const TransformStack>(e).Find(id);
    if (!op || value.size() != op->Width()) return;
    for (auto &x : value) {
        if (op->Precision == OpPrecision::Float) x = float(x);
        if (op->Precision == OpPrecision::Half) x = _Float16(x);
        if (!std::isfinite(x)) return;
    }
    if (animation::ActiveChannel(r, e, OpTarget(*op))) SetUnkeyed(r, e, id, value);
    else r.patch<TransformStack>(e, [&](auto &s) { s.Find(id)->Default = std::move(value); });
}
void ClearOpEdit(state::Registry &r, state::Entity e, uint32_t id) {
    auto *p = r.try_edit<UnkeyedPose>(e);
    if (!p || !std::erase_if(p->Edits, [&](auto &v) { return v.Id == id; })) return;
    if (p->Edits.empty()) r.remove<UnkeyedPose>(e);
    else r.patch<UnkeyedPose>(e);
}

std::optional<CommonOps> CommonLayout(const TransformStack &s) {
    auto order = std::span{s.Order};
    CommonOps layout;
    if (!order.empty() && order.back().Inverse) {
        layout.Pivot = &s.At(order.back());
        if (layout.Pivot->Kind != OpKind::Translate) return {};
        order = order.first(order.size() - 1);
    }
    const auto take = [&](OpKind first, OpKind last) -> const TransformOp * {
        if (order.empty() || order.front().Inverse) return nullptr;
        const auto *op = &s.At(order.front());
        if (op->Kind < first || op->Kind > last) return nullptr;
        order = order.subspan(1);
        return op;
    };
    using enum OpKind;
    layout.Translation = take(Translate, Translate);
    if (layout.Pivot) {
        if (layout.Translation == layout.Pivot) layout.Translation = nullptr;
        else if (take(Translate, Translate) != layout.Pivot) return {};
    }
    layout.Rotation = take(RotateX, Orient);
    layout.Scale = take(Scale, Scale);
    if (!order.empty()) return {};
    return layout;
}

namespace {
mat3 LinearOf(OpKind kind, std::span<const double> value) {
    return MatrixAffine(Operation(kind, value, false)).Linear;
}
bool IsRotation(const mat3 &m) { return Determinant(m) > 0 && SameLinear(Transpose(m) * m, mat3{1.f}); }
bool SetRotation(OpKind kind, const mat3 &delta, const mat3 &goal, vec3 turn, std::vector<double> &q) {
    if (!IsRotation(goal)) return false;
    if (kind == OpKind::Orient) {
        const auto v = Normalize(ToQuat(goal));
        q = {v.x, v.y, v.z, v.w};
    } else if (q.size() == 1) {
        const int i = (int(kind) - int(OpKind::RotateX) + 1) % 3;
        const double a = std::atan2(delta[i][(i + 1) % 3], delta[i][i]);
        const double cycle = 2 * std::numbers::pi;
        const double hint = turn[(i + 2) % 3];
        q[0] += (a + cycle * std::round((hint - a) / cycle)) * 180 / std::numbers::pi;
    } else {
        const auto axes = OpNames[int(kind)].substr(6);
        // Locate the constrained axis before extracting Euler angles. A matrix alone loses whole turns.
        mat3 basis{1.f};
        if (turn != vec3{})
            for (char axis : axes | std::views::reverse) {
                const int c = axis - 'X';
                const double projection = Dot(basis[c], turn);
                if (std::abs(projection) >= Length(turn) * (1. - 1.e-6)) {
                    const auto before = q[c];
                    q[c] += projection * 180 / std::numbers::pi;
                    if (SameLinear(LinearOf(kind, q), goal)) return true;
                    q[c] = before;
                }
                basis = basis * LinearOf(OpKind(int(OpKind::RotateX) + c), std::span{&q[c], 1});
            }
        const int i = axes[0] - 'X', j = axes[1] - 'X', k = axes[2] - 'X';
        const double sign = (i + 1) % 3 == j ? 1 : -1;
        const auto near = [&](double a, int c) { return q[c] + std::remainder(a * 180 / std::numbers::pi - q[c], 360.); };
        q[i] = near(std::atan2(sign * goal[j][k], goal[k][k]), i);
        q[j] = near(std::asin(std::clamp(-sign * goal[i][k], -1., 1.)), j);
        q[k] = near(std::atan2(sign * goal[i][j], goal[i][i]), k);
    }
    return SameLinear(LinearOf(kind, q), goal);
}
bool EditCommon(state::Registry &r, state::Entity e, const CommonOps &layout, const Affine &delta, double seconds, vec3 turn) {
    const auto read = [&](const TransformOp *op, OpKind fallback = OpKind::Translate) {
        if (!op) return IdentityValue(fallback);
        auto v = OpValue(r, e, *op, seconds);
        return v.empty() ? IdentityValue(op->Kind) : std::move(v);
    };
    const bool rotate = delta.Linear != mat3{1.f};
    if (rotate || turn != vec3{}) {
        auto *rotation = layout.Rotation;
        const auto kind = rotation ? rotation->Kind : OpKind::Orient;
        auto q = read(rotation, kind);
        const auto rot = LinearOf(kind, q);
        const auto goal = delta.Linear * rot;
        auto factor = Transpose(rot) * goal;
        mat3 diagonal{0.f};
        for (int i = 0; i < 3; ++i) diagonal[i][i] = factor[i][i];
        if (SameLinear(factor, diagonal) && turn == vec3{} && layout.Scale && (!rotation || Determinant(factor) < 0 || (factor[0].x >= 0 && factor[1].y >= 0 && factor[2].z >= 0))) {
            auto scale = read(layout.Scale);
            for (int i = 0; i < 3; ++i) scale[i] *= factor[i][i];
            SetOpValue(r, e, layout.Scale->Id, std::move(scale));
        } else {
            if (!rotation || !SetRotation(kind, delta.Linear, goal, turn, q)) return false;
            SetOpValue(r, e, rotation->Id, std::move(q));
        }
    }
    auto shift = delta.P;
    if (!rotate && shift == vec3{}) return true;
    auto t = read(layout.Translation);
    if (rotate) {
        const auto p = read(layout.Pivot);
        const vec3 center{float(t[0] + p[0]), float(t[1] + p[1]), float(t[2] + p[2])};
        shift = TransformPoint(delta, center) - center;
        if (Length(shift) <= 2.e-6f * std::max(1.f, Length(center))) return true;
    }
    if (layout.Translation) {
        for (int i = 0; i < 3; ++i) t[i] += shift[i];
        SetOpValue(r, e, layout.Translation->Id, std::move(t));
    } else {
        r.patch<TransformStack>(e, [&](auto &stack) {
            const auto index = stack.Insert(0, OpKind::Translate, stack.Contains(OpKind::Translate, "") ? "position" : "");
            stack.Values[index].Default = {shift.x, shift.y, shift.z};
        });
    }
    return true;
}

// Leave keyed fields intact across every clip. Only uniform scale commutes with an animated rotation.
bool OffsetTrs(Transform &t, const Affine &delta, TransformKeys keys) {
    if (keys.Position) return false;
    if (delta.Linear == mat3{1.f}) {
        t.P += delta.P;
        return true;
    }
    t.P = TransformPoint(delta, t.P);
    if (keys.Rotation) {
        const float k = keys.Scale ? 1.f : delta.Linear[0][0];
        if (!SameLinear(delta.Linear, mat3{k})) return false;
        t.S *= k;
        return true;
    }
    const auto basis = ToMat3(Normalize(t.R));
    const auto linear = delta.Linear * basis;
    if (IsRotation(keys.Scale ? delta.Linear : linear)) {
        t.R = Normalize(keys.Scale ? ToQuat(delta.Linear) * t.R : ToQuat(linear));
        return true;
    }
    if (keys.Scale) return false;
    // Prefer the object's existing signed axes when a scale edit has several equivalent TRS decompositions.
    const Affine goal{delta.Linear * ToAffine(t).Linear, t.P};
    const auto factor = Transpose(basis) * linear;
    for (int i = 0; i < 3; ++i) t.S[i] *= factor[i][i];
    if (SameLinear(ToAffine(t).Linear, goal.Linear)) return true;
    t = ToTransform(goal);
    return SameLinear(ToAffine(t).Linear, goal.Linear);
}

// Factor only the leading independent TRS operations. Leave the rest of the stack in its original order.
bool OffsetPrefix(state::Registry &r, state::Entity e, const TransformStack *stack, Affine goal, auto independent) {
    constexpr std::array kinds{OpKind::Translate, OpKind::Orient, OpKind::Scale};
    std::array<uint32_t, 3> slots{UINT32_MAX, UINT32_MAX, UINT32_MAX};
    if (stack) {
        auto order = std::span{stack->Order};
        for (unsigned i = 0; i < kinds.size() && !order.empty(); ++i) {
            const auto ref = order.front();
            const auto &op = stack->At(ref);
            if (op.Kind != kinds[i]) continue;
            if (!independent(ref) || op.Precision != OpPrecision::Double || op.Default.empty()) break;
            slots[i] = ref.Index;
            order = order.subspan(1);
            goal = goal * op.Evaluate(op.Default, false);
        }
    }
    auto t = ToTransform(goal);
    if (!SameLinear(ToAffine(t).Linear, goal.Linear)) return false;
    if (SameLinear(ToMat3(t.R), goal.Linear)) t.S = vec3{1};
    auto &s = r.get_or_emplace<TransformStack>(e);
    unsigned pos = 0;
    const auto store = [&](int i, bool identity, std::initializer_list<double> value) {
        auto index = slots[i];
        if (index == UINT32_MAX) {
            if (identity) return;
            index = s.Insert(pos, kinds[i], "offset");
        }
        s.Values[index].Default = value;
        ++pos;
    };
    store(0, t.P == vec3{}, {t.P.x, t.P.y, t.P.z});
    store(1, t.R == quat{}, {t.R.x, t.R.y, t.R.z, t.R.w});
    store(2, t.S == vec3{1}, {t.S.x, t.S.y, t.S.z});
    r.patch<TransformStack>(e);
    return true;
}
} // namespace

void OffsetLocal(state::Registry &r, state::Entity e, const Affine &delta, double seconds, vec3 turn, bool keepWorld) {
    if (delta == Affine{} && turn == vec3{}) return;
    const auto *clips = keepWorld ? r.try_get<const AnimationClips>(e) : nullptr;
    const TransformKeys keys{clips};
    const auto *s = r.try_get<const TransformStack>(e);
    if (s) {
        if (!keys.Operations)
            if (auto layout = CommonLayout(*s); layout && EditCommon(r, e, *layout, delta, seconds, turn)) return;
    } else if (const auto *local = ComposedLocal(r, e, keys.Base() ? LocalPose::Authored : LocalPose::Evaluated)) {
        auto t = *local;
        if (OffsetTrs(t, delta, keys)) {
            if (keys.Base()) r.replace<Transform>(e, t);
            else CommitEditedLocal(r, e, t);
            return;
        }
    }
    const auto independent = [&](OpRef ref) {
        if (ref.Inverse || std::ranges::count(s->Order, ref.Index, &OpRef::Index) != 1) return false;
        return !clips || std::ranges::none_of(clips->Clips, [&](auto &clip) { return clip.Find(OpTarget(s->At(ref))); });
    };
    const bool reuse = s && !s->Order.empty() && s->At(s->Order.front()).Kind == OpKind::Matrix && independent(s->Order.front());
    if (keepWorld && !reuse && OffsetPrefix(r, e, s, delta, independent)) return;
    auto &stack = r.get_or_emplace<TransformStack>(e);
    if (!reuse) stack.Insert(0, OpKind::Matrix, "offset");
    const auto *op = &stack.At(stack.Order.front());
    auto value = OpValue(r, e, *op, seconds);
    auto m = Operation(OpKind::Matrix, value, false);
    auto d = numeric::Identity4;
    for (int i = 0; i < 12; ++i) d[i + i / 3] = i < 9 ? delta.Linear[i / 3][i % 3] : delta.P[i - 9];
    auto result = numeric::Multiply(d, m);
    value.resize(op->Width());
    for (size_t i = 0; i < value.size(); ++i) value[i] = result[value.size() == 16 ? i : i + i / 3];
    SetOpValue(r, e, op->Id, std::move(value));
}
