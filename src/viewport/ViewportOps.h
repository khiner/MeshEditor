#pragma once

#include "gpu/InteractionMode.h"

#include "state/Entity.h"

// Returns false if the requested interaction mode is unavailable.
bool SetInteractionMode(state::Registry &, InteractionMode);

void Delete(const state::Registry &);
void Duplicate(const state::Registry &);
