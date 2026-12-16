#pragma once
#include "scene/TransformStack.h"
#include "usd/Conversion.h"
namespace usd {
// Use the same USD element type for validation, reading and writing.
decltype(auto) WithOpType(OpKind kind, OpPrecision precision, auto fn) {
    if (kind == OpKind::Matrix) return fn.template operator()<Matrix4d, double>();
    const auto typed = [&]<class T>() -> decltype(auto) {
        if (kind == OpKind::Orient) return fn.template operator()<Quat<T>, T>();
        if (OpWidth(kind) == 1) return fn.template operator()<T, T>();
        return fn.template operator()<std::array<T, 3>, T>();
    };
    if (precision == OpPrecision::Double) return typed.template operator()<double>();
    if (precision == OpPrecision::Float) return typed.template operator()<float>();
    return typed.template operator()<Half>();
}
inline std::string_view OpType(OpKind kind, OpPrecision precision) {
    return WithOpType(kind, precision, []<class T, class> { return StorageNames[StorageOf<T>]; });
}
inline int CompactOffset(OpKind kind) {
    if (kind == OpKind::Translate) return offsetof(Transform, P);
    if (kind == OpKind::Orient) return offsetof(Transform, R);
    if (kind == OpKind::Scale) return offsetof(Transform, S);
    return -1;
}
inline OpPrecision CompactPrecision(OpKind kind) {
    return kind == OpKind::Scale ? OpPrecision::Float : OpPrecision::Double;
}
// The writer can reconstruct a unit rotation's real component even when it rounds to one in float.
inline bool FitsCompact(OpKind kind, std::span<const double> values) {
    const auto exact = [](double x) { return double(float(x)) == x; };
    if (kind != OpKind::Orient) return std::ranges::all_of(values, exact);
    for (auto v = values; !v.empty(); v = v.subspan(4)) {
        if (!std::ranges::all_of(v.first(3), exact) || !ComposesAsComponents({{v[0], v[1], v[2]}, v[3]})) return false;
        const double imaginary = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if (!exact(v[3]) && std::abs(v[3]) != std::sqrt(std::max(0., 1 - imaginary))) return false;
    }
    return true;
}
struct ConvertedOp {
    TransformOp Op;
    double Factor;
    static std::optional<ConvertedOp> From(const Conversion &C, std::string_view name, std::string_view type) {
        if (!name.starts_with("xformOp:")) return {};
        const auto token = name.substr(8);
        const auto end = token.find(':');
        const auto kind = std::ranges::find(OpNames, token.substr(0, end));
        if (kind == std::end(OpNames)) return {};
        using enum OpKind;
        auto k = OpKind(kind - OpNames);
        const auto precision = type.starts_with("half") || type == "quath" ? OpPrecision::Half : type.starts_with("float") || type == "quatf" ? OpPrecision::Float :
                                                                                                                                                OpPrecision::Double;
        if (type != OpType(k, precision)) return {};
        double factor = k <= TranslateZ ? C.Scale : 1.;
        if (C.ZUp && (OpWidth(k) == 1 || HasEulerOrder(k))) {
            if (OpWidth(k) == 1 && kind->back() == 'Y' && k != ScaleY) factor = -factor;
            auto mapped = std::string(*kind);
            for (char &c : mapped)
                if (c == 'Y' || c == 'Z') c = c == 'Y' ? 'Z' : 'Y';
            k = OpKind(std::ranges::find(OpNames, mapped) - OpNames);
        }
        return ConvertedOp{{0, k, precision, end == token.npos ? "" : std::string(token.substr(end + 1))}, factor};
    }
    void Read(const Conversion &C, Attribute attr, Time t, std::vector<double> &out) const {
        out.clear();
        WithOpType(Op.Kind, Op.Precision, [&]<class T, class Scalar> {
            const auto v = Get<T>(attr, t);
            if (!v) return;
            if constexpr (std::same_as<T, Matrix4d>) out.assign_range(C.Transform(v->Rows));
            else if constexpr (std::same_as<T, Quat<Scalar>>) {
                const auto a = C.Rotate(v->Imaginary);
                out = {a[0], a[1], a[2], v->Real};
            } else if constexpr (std::same_as<T, std::array<Scalar, 3>>) {
                auto a = C.Rotate(*v);
                if (Op.Kind == OpKind::Scale && C.ZUp) a[2] = -a[2];
                out = {a[0] * Factor, a[1] * Factor, a[2] * Factor};
            } else out = {double(*v) * Factor};
        });
    }
};
inline void EncodeOp(const TransformOp &op, std::span<const double> v, auto put) {
    WithOpType(op.Kind, op.Precision, [&]<class T, class Scalar> {
        if constexpr (std::same_as<T, Matrix4d>) put(Matrix4d{numeric::ExpandMatrix(v)});
        else if constexpr (std::same_as<T, Quat<Scalar>>) put(T{{Scalar(v[0]), Scalar(v[1]), Scalar(v[2])}, Scalar(v[3])});
        else if constexpr (std::same_as<T, std::array<Scalar, 3>>) put(T{Scalar(v[0]), Scalar(v[1]), Scalar(v[2])});
        else put(T(v[0]));
    });
}
} // namespace usd
