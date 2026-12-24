#pragma once

#include "gpu/MorphTargetVertex.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <ranges>
#include <string>
#include <vector>

struct ShapeLayer {
    uint32_t Id{}, Layer{};
    std::string Name;
    float Weight{1};
    bool Normals{};
};

struct BlendShape {
    ShapeLayer Primary;
    std::vector<ShapeLayer> Inbetweens;

    void EachLayer(this auto &self, auto fn) {
        fn(self.Primary);
        for (auto &v : self.Inbetweens) fn(v);
    }

    bool CanInsert(float w, uint32_t except = 0) const {
        return std::isfinite(w) && std::abs(w) > 1e-6f && std::abs(w - 1) > 1e-6f &&
            std::ranges::none_of(Inbetweens, [&](const auto &v) { return v.Id != except && std::abs(v.Weight - w) <= 1e-6f; });
    }

    // The implicit neutral point and the primary participate in extrapolation too.
    void Resolve(float w, auto emit) const {
        if (Inbetweens.empty()) {
            if (w != 0) emit(Primary.Layer, w);
            return;
        }
        const ShapeLayer neutral{.Weight = 0};
        const ShapeLayer *a = nullptr, *b = nullptr, *prev = nullptr;
        const auto visit = [&](const ShapeLayer &v) {
            if (prev && (!b || b->Weight <= w)) {
                a = prev;
                b = &v;
            }
            prev = &v;
        };
        auto it = Inbetweens.begin();
        for (; it != Inbetweens.end() && it->Weight < 0; ++it) visit(*it);
        visit(neutral);
        for (; it != Inbetweens.end() && it->Weight < 1; ++it) visit(*it);
        visit(Primary);
        for (; it != Inbetweens.end(); ++it) visit(*it);
        const float alpha = (w - a->Weight) / (b->Weight - a->Weight);
        if (a != &neutral && std::abs(1 - alpha) > 1e-6f) emit(a->Layer, 1 - alpha);
        if (b != &neutral && std::abs(alpha) > 1e-6f) emit(b->Layer, alpha);
    }
};

inline const ShapeLayer *FindLayer(std::span<const BlendShape> shapes, uint32_t id) {
    for (const auto &shape : shapes) {
        if (shape.Primary.Id == id) return &shape.Primary;
        for (const auto &l : shape.Inbetweens)
            if (l.Id == id) return &l;
    }
    return nullptr;
}

inline void ResolveShapes(std::span<const BlendShape> shapes, std::span<const float> weights, auto emit) {
    for (const auto &[shape, weight] : std::views::zip(shapes, weights))
        if (weight != 0) shape.Resolve(weight, emit);
}

struct MorphLayerSource {
    uint32_t Layer;
    std::vector<int32_t> Indices;
    std::vector<MorphTargetVertex> Values;
};

inline std::string DefaultTargetName(uint32_t target) { return std::format("Shape{}", target); }

struct MorphTargetData {
    uint32_t TargetCount{0};
    // Store all vertex deltas of one target before the next.
    std::vector<vec3> PositionDeltas;
    std::vector<vec3> NormalDeltas;
    std::vector<vec3> TangentDeltas;

    std::vector<float> DefaultWeights;
    std::vector<std::string> Names; // By target, without Shapes. An empty or missing name gets a default.
    std::vector<BlendShape> Shapes;
    std::vector<MorphLayerSource> Sparse;
};
