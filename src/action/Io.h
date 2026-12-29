#pragma once

#include "action/Emit.h"
#include "state/Entity.h"

#include <filesystem>

namespace action::io {
struct LoadDefaultScene {};

// An image file adds an object with an Image to Object node, or an Image to Splats node with Splats.
struct Load {
    std::filesystem::path Path;
    bool Splats{};
};
struct LoadGltf {
    std::filesystem::path Path;
};
// Bake graph inputs into square textures of BakeSize, or of the size of the images a graph reads if smaller, and report each fallback to stored material values.
struct SaveGltf {
    std::filesystem::path Path;
    uint32_t BakeSize{1024};
};
// Write MaterialX networks and add universal Preview Surface outputs only for a nonzero bake resolution.
struct SaveUsd {
    std::filesystem::path Path;
    uint32_t SamplesPerFrame{1};
    uint32_t PreviewSize{};
};
struct SaveMaterialX {
    state::Entity Material;
    std::filesystem::path Path;
};
struct LoadRealImpact {
    std::filesystem::path Path;
};
// Record the initial document state from an empty scene so projects created without an imported scene can replay.
struct LoadEmptyScene {};

using Action = std::variant<LoadDefaultScene, Load, LoadGltf, SaveGltf, SaveUsd, LoadRealImpact, LoadEmptyScene, SaveMaterialX>;

// Run GPU work synchronously and report failures through action::Errors.
void Apply(state::Registry &, const Action &);
} // namespace action::io
namespace action {
void Append(Destination, io::Action);
}
