#pragma once

#include "state/Entity.h"
#include "usd/UsdSchema.h"

#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace graph {
struct MaterialBake;
}

namespace usd {
// Installed by the windowed editor to review omissions before replacing a file.
struct ExportReview {
    bool (*Confirm)(const std::filesystem::path &, std::span<const std::string>);
};

// Export the current scene in meters with Y up, using the path extension for format and packaging referenced images for USDZ.
// Use baked graph inputs for UsdPreviewSurface and restore mesh storage exactly after copying subdivision cages.
// Return omissions and approximations.
std::expected<std::vector<std::string>, std::string> SaveStage(const std::filesystem::path &, state::Registry &, const graph::MaterialBake &, uint32_t samples_per_frame);
} // namespace usd
