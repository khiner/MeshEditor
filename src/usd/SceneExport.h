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
// Writes the frame's scene as a stage in meters with Y up, in the format of the path's extension.
// A `.usdz` package holds the stage with the files of the images it reads.
// The baked inputs of graph materials feed their UsdPreviewSurface shaders.
// A refining Subdivision Surface's cage is its input's kept geometry, which the save copies into mesh storage and then restores mesh storage exactly.
// Returns what the stage holds only approximately or not at all.
std::expected<std::vector<std::string>, std::string> SaveStage(const std::filesystem::path &, state::Registry &, std::span<const graph::BakedMaterial> baked = {});
} // namespace usd
