#pragma once

#include "image/ImageDecode.h"
#include "metal/Extent2D.h"
#include "numeric/QuaternionMath.h"

#include <functional>
#include <optional>
#include <vector>

namespace ml {
// A picture's brightness from 0 to 1
struct GrayImage {
    // Between texels, whose centers are at whole numbers. The position must be within the image.
    float At(float x, float y) const;

    mtl::Extent2D Extent;
    std::vector<float> Values;
    int Scale{1}; // The picture's texels per texel
};

// Put each missing value between those around it, or repeat the nearest at the ends. All are `otherwise` where none is known.
template<typename T> std::vector<T> Filled(const std::vector<std::optional<T>> &values, T otherwise = {}) {
    std::vector<T> filled;
    for (size_t i = 0u; i < values.size(); ++i) {
        size_t before = i, after = i;
        while (before > 0u && !values[before]) --before;
        while (after + 1u < values.size() && !values[after]) ++after;
        const T from = values[before].value_or(values[after].value_or(otherwise)), to = values[after].value_or(from);
        const float part = after > before ? float(i - before) / float(after - before) : 0.f;
        if constexpr (std::same_as<T, numeric::quat>) filled.push_back(Slerp(from, to, part));
        else filled.push_back(numeric::Mix(from, to, part));
    }
    return filled;
}

// Follow corners of a video's background from each frame to the next, for how the camera turns.
// It turns by the rotation that most corners move by. A corner on something that moves is an outlier. A camera that moves past something near appears to turn.
struct CameraTurns {
    // `focal` is the focal length in the picture's texels.
    explicit CameraTurns(float focal) : Focal{focal} {}

    // `hides` returns whether a position in the picture is on the person.
    void Add(const DecodedImage &, const std::function<bool(numeric::vec2)> &hides);
    // From each frame to the next, and for the last frame the one before. A turn that could not be measured is between those around it.
    std::vector<numeric::quat> Turns() const;

private:
    float Focal;
    std::vector<GrayImage> Pyramid; // Of the last frame, each level half the one before
    std::vector<numeric::vec2> Corners;
    std::vector<std::optional<numeric::quat>> Measured;
};
} // namespace ml
