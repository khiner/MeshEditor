#pragma once

#include "usd/Stage.h"

namespace usd {
// Open a stage file, or an OpenVDB file as a stage of one volume with a field per grid.
// An OpenVDB file whose name ends in a number is one frame of the sequence of files beside it, with its number as time code.
// Append a message per grid that can't be read.
std::optional<Stage> OpenAsset(const std::filesystem::path &, double sequence_rate, std::span<const VariantChoice> = {}, std::vector<std::string> *problems = nullptr);
} // namespace usd
