#pragma once

#include "state/Slot.h"

struct PendingObjectRemovals;
struct PendingSlots;

using ObjectSchema = state::Schema<state::ObjectBase, state::ObjectCount, PendingObjectRemovals, PendingSlots>;
template<typename T>
    requires ObjectSchema::Has<T>
inline constexpr state::TypeId state::Slot<T> = ObjectSchema::Of<T>();
