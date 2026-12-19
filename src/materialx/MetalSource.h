#pragma once

#include "materialx/Library.h"

namespace mx {
// Emit declarations first, then guarded definitions and dependencies in library order.
std::string MetalSource(const Library &, std::span<const uint32_t> definitions, std::string_view declarations = {}, std::string_view guard = "MX_DEFINITION");

// Emit a numeric operation in declaration order and collect its Metal dependencies.
std::string Call(const Library &lib, uint32_t declaration, std::span<const std::string> arguments, std::span<const std::string> results, std::vector<uint32_t> &definitions);
} // namespace mx
