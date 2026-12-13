#pragma once

#include "materialx/Library.h"

namespace mx {
// Emit declarations first, then guarded definitions and dependencies in library order.
std::string MetalSource(const Library &, std::span<const uint32_t> definitions, std::string_view declarations = {});

// Return a Metal statement using declaration order for both arguments and output variables in results.
std::string Call(const Declaration &, const InlineExpression &, std::span<const std::string> arguments, std::span<const std::string> results);
std::string Call(const Declaration &, const FunctionCall &, std::span<const std::string> arguments, std::span<const std::string> results);
} // namespace mx
