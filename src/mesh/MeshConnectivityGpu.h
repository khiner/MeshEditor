#pragma once

#include <span>

#include "state/Entity.h"

// Call CreateMeshSource and finish welding each store ID before building connectivity and render triangles.
void BuildConnectivityNow(state::Registry &, std::span<const uint32_t> store_ids);
