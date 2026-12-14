#pragma once

#include "action/Emit.h"
#include "state/Entity.h"

#include <filesystem>

namespace action::io {
struct LoadDefaultScene {};

struct Load {
    std::filesystem::path Path;
};
struct LoadGltf {
    std::filesystem::path Path;
};
// Bake graph inputs into BakeSize square textures and report each fallback to stored material values.
struct SaveGltf {
    std::filesystem::path Path;
    uint32_t BakeSize{1024};
};
// Choose USD format by extension, bake graph inputs as in SaveGltf and report approximated or omitted values.
struct SaveUsd {
    std::filesystem::path Path;
    uint32_t SamplesPerFrame{1};
    uint32_t BakeSize{1024};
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
