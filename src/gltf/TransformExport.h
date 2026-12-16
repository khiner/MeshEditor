#pragma once
#include "scene/TransformStack.h"
#include <fastgltf/types.hpp>
#include <functional>

namespace gltf {
fastgltf::TRS Trs(const Transform &);
// Parent nodes hold operations that cannot be folded into the object's ordinary glTF TRS.
struct TransformExport {
    size_t First;
    std::vector<fastgltf::Node> Parents;
    bool Sampled{}, Projective{};
    using Write = std::function<void(size_t, fastgltf::AnimationChannel, const AnimationChannel &)>;
    size_t Add(size_t, const Transform &, const TransformStack &, const AnimationClips *, double fps, const Write &);
};
} // namespace gltf
