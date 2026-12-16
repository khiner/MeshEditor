#pragma once
#include "animation/AnimationData.h"
#include "gpu/Transform.h"
#include "scene/SceneSchema.h"
#include "state/Entity.h"
#include <span>

enum class OpKind : uint8_t {
    Translate,
    TranslateX,
    TranslateY,
    TranslateZ,
    Scale,
    ScaleX,
    ScaleY,
    ScaleZ,
    RotateX,
    RotateY,
    RotateZ,
    RotateXYZ,
    RotateXZY,
    RotateYXZ,
    RotateYZX,
    RotateZXY,
    RotateZYX,
    Orient,
    Matrix
};
inline constexpr std::string_view OpNames[]{"translate", "translateX", "translateY", "translateZ", "scale", "scaleX", "scaleY", "scaleZ", "rotateX", "rotateY", "rotateZ", "rotateXYZ", "rotateXZY", "rotateYXZ", "rotateYZX", "rotateZXY", "rotateZYX", "orient", "transform"};
enum class OpPrecision : uint8_t { Half,
                                   Float,
                                   Double };
inline bool IsAngle(OpKind k) { return k >= OpKind::RotateX && k <= OpKind::RotateZYX; }
inline bool HasEulerOrder(OpKind k) { return k >= OpKind::RotateXYZ && k <= OpKind::RotateZYX; }
inline uint16_t OpWidth(OpKind k) {
    using enum OpKind;
    if (k == Matrix) return 12;
    if (k == Orient) return 4;
    return k == Translate || k == Scale || k >= RotateXYZ ? 3 : 1;
}
inline bool StackChannel(const ChannelTarget &target) {
    return target.Component == state::Key<PosedLocal>() && target.Offset >= sizeof(Transform);
}
struct TransformKeys {
    bool Position{}, Rotation{}, Scale{}, Operations{};
    bool Base() const { return Position || Rotation || Scale; }
    explicit TransformKeys(const AnimationClips *);
};
struct TransformOp {
    uint32_t Id;
    OpKind Kind;
    OpPrecision Precision;
    std::string Suffix;
    std::vector<double> Default;
    bool Projective{};
    uint16_t Width() const { return Kind == OpKind::Matrix && Projective ? 16 : OpWidth(Kind); }
    std::string Name() const { return std::string(OpNames[int(Kind)]) + (Suffix.empty() ? "" : ":" + Suffix); }
    Affine Evaluate(std::span<const double>, bool inverse) const;
    std::span<const double> Sample(const AnimationChannel &, double seconds, std::array<double, 16> &) const;
    bool operator==(const TransformOp &) const = default;
};
struct OpRef {
    uint32_t Index;
    bool Inverse{};
    bool operator==(const OpRef &) const = default;
};
// Additional operations compose between the parent and the object’s ordinary local Transform.
struct TransformStack {
    std::vector<TransformOp> Values;
    std::vector<OpRef> Order;
    uint32_t NextId{sizeof(Transform)};
    auto *Find(this auto &s, uint32_t id) {
        auto it = std::ranges::lower_bound(s.Values, id, {}, &TransformOp::Id);
        return it != s.Values.end() && it->Id == id ? &*it : nullptr;
    }
    auto &At(this auto &s, OpRef ref) { return s.Values[ref.Index]; }
    bool Paired(OpRef ref) const { return std::ranges::contains(Order, OpRef{ref.Index, !ref.Inverse}); }
    bool Contains(OpKind kind, std::string_view suffix) const {
        return std::ranges::any_of(Values, [&](const auto &op) { return op.Kind == kind && op.Suffix == suffix; });
    }
    uint32_t Insert(size_t position, OpKind, std::string_view suffix = {});
    bool operator==(const TransformStack &) const = default;
};
// Manual edits follow the channel ID across changes to the operation order.
struct UnkeyedPose {
    struct Edit {
        uint32_t Id;
        std::vector<double> Value;
    };
    std::vector<Edit> Edits;
    auto *Find(this auto &self, uint32_t id) {
        const auto it = std::ranges::find(self.Edits, id, &Edit::Id);
        return it == self.Edits.end() ? nullptr : &*it;
    }
};
struct ResetTransform {};
struct StackPose {
    Affine Value;
    std::optional<vec3> Pivot;
    bool SingularInverse{};
    bool operator==(const StackPose &) const = default;
};
struct CommonOps {
    const TransformOp *Translation{}, *Pivot{}, *Rotation{}, *Scale{};
};
std::optional<CommonOps> CommonLayout(const TransformStack &);
inline ChannelTarget OpTarget(const TransformOp &op) {
    return {state::Key<PosedLocal>(), op.Id, op.Width(), op.Kind == OpKind::Orient ? ValueKind::Quaternion : ValueKind::Float};
}
inline std::vector<double> IdentityValue(OpKind k) {
    using enum OpKind;
    std::vector<double> v(OpWidth(k), k >= Scale && k <= ScaleZ ? 1 : 0);
    if (k == Matrix) v[0] = v[4] = v[8] = 1;
    if (k == Orient) v[3] = 1;
    return v;
}
StackPose EvaluateStack(const TransformStack &, std::span<const AnimationChannel> channels = {}, double seconds = 0, const UnkeyedPose *pending = nullptr);
std::vector<double> OpValue(const state::Registry &, state::Entity, const TransformOp &, double);
void SetUnkeyed(state::Registry &, state::Entity, uint32_t, std::span<const double>);
void SetOpValue(state::Registry &, state::Entity, uint32_t, std::vector<double>);
void ClearOpEdit(state::Registry &, state::Entity, uint32_t);
