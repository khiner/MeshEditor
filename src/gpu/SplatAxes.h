#pragma once

#include "gpu/Types.h"
#ifndef __METAL_VERSION__
#include "numeric/VectorMath.h"

#include <cmath>
// Metal's functions of these names
namespace numeric {
inline float dot(vec3 a, vec3 b) { return Dot(a, b); }
inline vec3 cross(vec3 a, vec3 b) { return Cross(a, b); }
inline vec3 normalize(vec3 v) { return Normalize(v); }
} // namespace numeric
#endif

// The axes of the ellipsoid that a linear map makes from the unit sphere: the columns of a rotation, and their lengths.
template<class Vector> struct SplatAxes {
    GpuArray<Vector, 3> Columns;
    Vector Lengths;
};
template<class Vector> inline SplatAxes<Vector> OrthogonalAxes(Vector a, Vector b, Vector c) {
    const float size = sqrt(fmax(dot(a, a), fmax(dot(b, b), dot(c, c))));
    if (!(size > 0.f)) return {{{Vector{1.f, 0.f, 0.f}, Vector{0.f, 1.f, 0.f}, Vector{0.f, 0.f, 1.f}}}, Vector{0.f, 0.f, 0.f}};
    a = a / size, b = b / size, c = c / size;
    // Jacobi rotations make each pair of columns orthogonal. Each step turns the first two and moves on to the next pair.
    bool turns = true;
    for (uint32_t sweep = 0u; sweep < 6u && turns; ++sweep) {
        turns = false;
        for (uint32_t pair = 0u; pair < 3u; ++pair) {
            const float along = dot(a, b), aa = dot(a, a), bb = dot(b, b);
            Vector turned = a;
            if (fabs(along) > 1e-7f * sqrt(aa * bb)) {
                turns = true;
                const float tau = (bb - aa) / (2.f * along);
                const float t = copysign(1.f, tau) / (fabs(tau) + sqrt(1.f + tau * tau));
                const float cosine = 1.f / sqrt(1.f + t * t), sine = t * cosine;
                turned = a * cosine - b * sine;
                b = a * sine + b * cosine;
            }
            a = b;
            b = c;
            c = turned;
        }
    }
    GpuArray<Vector, 3> axes{{a, b, c}};
    const Vector lengths{sqrt(dot(a, a)), sqrt(dot(b, b)), sqrt(dot(c, c))};
    // Build the rotation from the longest axis, since a flat splat has axes without a direction.
    const uint32_t first = lengths.x >= lengths.y && lengths.x >= lengths.z ? 0u : lengths.y >= lengths.z ? 1u :
                                                                                                            2u;
    const uint32_t second = (first + 1u) % 3u, third = (first + 2u) % 3u;
    const Vector along = normalize(axes[first]);
    const bool swapped = lengths[third] > lengths[second];
    Vector side = axes[swapped ? third : second];
    side = side - along * dot(along, side);
    if (!(dot(side, side) > 1e-20f)) side = cross(along, fabs(along.y) < .9f ? Vector{0.f, 1.f, 0.f} : Vector{1.f, 0.f, 0.f});
    side = normalize(side);
    axes[first] = along;
    axes[second] = swapped ? cross(side, along) : side;
    axes[third] = cross(along, axes[second]);
    return {axes, lengths * size};
}
