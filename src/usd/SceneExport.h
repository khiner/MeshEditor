#pragma once

#include "state/Entity.h"

#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace graph {
struct BakedMaterial;
}

namespace usd {
// Export the current scene in meters with Y up, using the path extension for format and packaging referenced images for USDZ.
// Use baked graph inputs for UsdPreviewSurface and restore mesh storage exactly after copying subdivision cages.
// Return omissions and approximations.
std::expected<std::vector<std::string>, std::string> SaveStage(const std::filesystem::path &, state::Registry &, std::span<const graph::BakedMaterial> baked = {});
} // namespace usd
