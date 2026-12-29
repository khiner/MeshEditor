#pragma once

#include "state/Entity.h"
#include "usd/UsdSchema.h"

#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace usd {
// Return the USD prim type for the current object before export-specific overrides.
std::string ObjectPrimType(const state::Registry &, state::Entity);

// Installed by the windowed editor to review omissions before replacing a file.
struct ExportReview {
    bool (*Confirm)(const std::filesystem::path &, std::span<const std::string>);
};

// Export the current scene in meters with Y up, using the path extension for format and packaging referenced images for USDZ.
// A nonzero preview size adds a universal UsdPreviewSurface fallback and controls its generated textures.
// Return omissions and approximations.
std::expected<std::vector<std::string>, std::string> SaveStage(const std::filesystem::path &, state::Registry &, uint32_t samples_per_frame, uint32_t preview_size);
} // namespace usd
