#pragma once

#include "state/Slot.h"

namespace action {
struct DragFieldStart;
struct Errors;
struct Reports;

using ActionSchema = state::Schema<state::ActionBase, state::ActionCount, DragFieldStart, Errors, Reports>;
} // namespace action
template<typename T>
    requires action::ActionSchema::Has<T>
inline constexpr state::TypeId state::Slot<T> = action::ActionSchema::Of<T>();
