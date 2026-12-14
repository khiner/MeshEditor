#pragma once

#include "state/Slot.h"

namespace usd {
struct KeptPrims;
struct PrimPath;
struct ExportReview;
} // namespace usd

using UsdSchema = state::Schema<state::UsdBase, state::UsdCount, usd::KeptPrims, usd::PrimPath, usd::ExportReview>;
template<typename T>
    requires UsdSchema::Has<T>
inline constexpr state::TypeId state::Slot<T> = UsdSchema::Of<T>();
