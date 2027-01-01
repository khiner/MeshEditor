#pragma once

#include "gpu/Types.h"
#ifndef __METAL_VERSION__
#include <cmath>
#endif

// Decrease finite sharpness by one per level and treat values of 10 or more as infinite.
inline float TopoChildSharpness(float sharpness) {
    if (sharpness >= 10.f) return 10.f;
    return sharpness > 1.f ? sharpness - 1.f : 0.f;
}

enum class TopoVertexRule : uint32_t {
    Smooth,
    Dart,
    Crease,
    Corner,
};
inline TopoVertexRule TopoRuleOf(float sharpness, uint32_t sharp_edges) {
    if (sharpness > 0.f || sharp_edges > 2u) return TopoVertexRule::Corner;
    if (sharp_edges == 2u) return TopoVertexRule::Crease;
    return sharp_edges ? TopoVertexRule::Dart : TopoVertexRule::Smooth;
}

// Blend Catmull-Clark smooth, crease and corner weights for the vertex, incident edges, faces and crease edge pairs.
// Blend parent and child masks by fractional sharpness when sharpness decays to zero at this level.
struct TopoVertexMask {
    float Vertex, Smooth, Faces;
    float Neighbor;
    uint32_t Ends[4];
    float EndWeight[2];
    float FaceWeight() const { return Smooth / (Faces * Faces); }
    float EdgeWeight(uint32_t h) const { return Neighbor + (h == Ends[0] || h == Ends[1] ? EndWeight[0] : 0.f) + (h == Ends[2] || h == Ends[3] ? EndWeight[1] : 0.f); }
};

// Edge identities are local to the caller. A mask uses the same edges for all continuous fields.
struct SubdivisionFan {
    uint32_t Sharp, ChildSharp, Transitions;
    float TransitionSum;
    uint32_t Ends[4];
    void Add(uint32_t h, float s) {
        if (s <= 0.f) return;
        if (Sharp < 2u) Ends[Sharp] = h;
        ++Sharp;
        if (TopoChildSharpness(s) > 0.f) {
            if (ChildSharp < 2u) Ends[2u + ChildSharp] = h;
            ++ChildSharp;
        } else {
            TransitionSum += s;
            ++Transitions;
        }
    }
    TopoVertexMask Mask(uint32_t faces, float sharpness, bool limit, float beta = 0.f) const {
        TopoVertexMask mask{0.f, 0.f, float(faces), 0.f, {Ends[0], Ends[1], Ends[2], Ends[3]}, {0.f, 0.f}};
        const auto parent = TopoRuleOf(sharpness, Sharp);
        const auto child = TopoRuleOf(TopoChildSharpness(sharpness), ChildSharp);
        const bool transition = !limit && parent != child && parent != TopoVertexRule::Smooth && parent != TopoVertexRule::Dart;
        const bool corner = sharpness > 0.f && sharpness <= 1.f;
        const float weight = transition ? (TransitionSum + (corner ? sharpness : 0.f)) / float(Transitions + uint32_t(corner)) : 1.f;
        const auto add = [&](TopoVertexRule rule, float w, uint32_t crease) {
            if (rule == TopoVertexRule::Smooth || rule == TopoVertexRule::Dart) {
                if (beta > 0.f) {
                    const float ring = limit ? beta / (beta + .375f) : beta;
                    mask.Vertex += w * (1.f - ring);
                    mask.Neighbor += w * ring / mask.Faces;
                } else if (limit) {
                    // Express the limit ring (center n², neighbors 4, diagonals 1) in terms of quad means.
                    const float f = 1.f / (mask.Faces + 5.f);
                    mask.Vertex = (mask.Faces - 1.f) * f;
                    mask.Neighbor = 2.f * f / mask.Faces;
                    mask.Smooth = 4.f * f * mask.Faces;
                } else {
                    mask.Vertex += w * (mask.Faces - 2.f) / mask.Faces;
                    mask.Smooth += w;
                    mask.Neighbor += w / (mask.Faces * mask.Faces);
                }
            } else if (rule == TopoVertexRule::Crease) {
                const float neighbor = limit ? 1.f / 6.f : .125f;
                mask.Vertex += w * (1.f - 2.f * neighbor);
                mask.EndWeight[crease] += w * neighbor;
            } else {
                mask.Vertex += w;
            }
        };
        add(parent, weight, 0u);
        if (weight < 1.f) add(child, 1.f - weight, 1u);
        return mask;
    }
};

// One distinct face-varying value around a vertex. A break at either end of
// an edge starts a span, even if this end has the same value on both sides.
struct SubdivisionSpan {
    uint32_t First, Last, Size, Starts;
    float Sharp, Hold, Sum;
    uint32_t Transitions;

    bool Pinned(bool corners) const { return Starts > 1 || Sharp >= 10.f || (corners && Size == 1); }

    // Only creases surviving the last fully sharp step contribute to its blend.
    void Crease(float s) {
        if (s <= Hold) return;
        if (s > Sharp) Sharp = s;
        if (s > Hold + 1.f) {
            Hold = ceil(s) - 1.f;
            Transitions = 0;
            Sum = 0.f;
        }
        Sum += s - Hold;
        ++Transitions;
    }
    float Blend() const { return Transitions ? Sum / float(Transitions) : 0.f; }
};

inline float SubdivisionFaceWeight(bool smoothTriangles, bool a, bool b, float sharpness) {
    const float face = smoothTriangles ? .5f * ((a ? .47f : .25f) + (b ? .47f : .25f)) : .25f;
    return sharpness >= 1.f ? 0.f : (1.f - (sharpness > 0.f ? sharpness : 0.f)) * face;
}
