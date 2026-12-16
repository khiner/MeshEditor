#pragma once
#include "numeric/Serialize.h"

#include "viewport/ViewCameraOps.h"

// Excludes inactive variant storage and transient animation state from the serialized representation.
constexpr auto serialize(auto &archive, const ViewCamera &v) { return archive(v.Data, v.Target, v.Distance, v.Orientation, v.PixelAspect, v.Tilt); }
constexpr auto serialize(auto &archive, ViewCamera &v) { return archive(v.Data, v.Target, v.Distance, v.Orientation, v.PixelAspect, v.Tilt); }

// Encode the look-through camera beside the active view and restore an optional saved camera into a copy of that view.
template<typename S>
    requires std::same_as<std::remove_const_t<S>, ViewCameraState>
constexpr zpp::bits::errc serialize(auto &archive, S &state) {
    bool saved = state.LookThroughSaved.has_value();
    if (const auto result = archive(state.Active, state.LookThrough, state.Output, saved); zpp::bits::failure(result)) return result;
    if constexpr (std::remove_reference_t<decltype(archive)>::kind() == zpp::bits::kind::in) {
        if (saved) state.LookThroughSaved.emplace(state.Active);
        else state.LookThroughSaved.reset();
    }
    return saved ? archive(*state.LookThroughSaved) : zpp::bits::errc{};
}
