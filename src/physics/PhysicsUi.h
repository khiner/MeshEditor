#pragma once

#include "state/Entity.h"

namespace ui {
template<auto...> struct Edit;
}
namespace physics_ui {
bool RenderResourceProperties(state::Registry &, state::Entity);
void RenderSimulation(state::Registry &);
void RenderEntityProperties(ui::Edit<>, state::Entity);
} // namespace physics_ui
