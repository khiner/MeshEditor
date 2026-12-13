#pragma once
#include "gpu/ElementWork.h"
#include "state/Entity.h"
#include <span>

namespace mtl {
struct ComputeChain;
} // namespace mtl

// Publish compact prefixes in sorted block order using chain scratch.
void EncodeSortElementWork(state::Registry &, mtl::ComputeChain &, std::span<const ElementWork>);
uint32_t SortElementWorkWords(uint32_t capacity);
