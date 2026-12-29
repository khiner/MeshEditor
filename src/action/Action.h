#pragma once

// Include action/Emit.h and the relevant domain headers to emit or post actions.
// CMake enables MESHEDITOR_FULL_ACTION only for project/ProjectActions.cpp, project/HistoryUi.cpp and tests.
#ifndef MESHEDITOR_FULL_ACTION
#error "Include the action's domain header, not action/Action.h. See the comment above this check."
#endif

#include "TypeList.h"
#include "Variant.h"
#include "action/Animation.h"
#include "action/Audio.h"
#include "action/Bone.h"
#include "action/Io.h"
#include "action/Mesh.h"
#include "action/Nodes.h"
#include "action/Object.h"
#include "action/Physics.h"
#include "action/Scene.h"
#include "action/Selection.h"
#include "action/Timeline.h"
#include "action/View.h"

namespace action {
using Action = std::variant<
    Core,
    selection::Action, object::Action, view::Action,
    physics::Action, audio::Action, bone::Action, timeline::Action, io::Action, animation::Action, mesh::Action, nodes::Action, scene::Action>;

static_assert(sizeof(Action) <= 64, "Keep actions at or below 64 bytes");

template<typename L>
inline constexpr size_t DomainIndex = []<size_t... Is>(std::index_sequence<Is...>) {
    size_t index = std::variant_size_v<Action>;
    (void)((is_variant_member_v<L, std::variant_alternative_t<Is, Action>> && (index = Is, true)) || ...);
    return index;
}(std::make_index_sequence<std::variant_size_v<Action>>{});

template<typename L> Action MakeAction(L &&leaf) {
    using Leaf = std::decay_t<L>;
    constexpr auto D = DomainIndex<Leaf>;
    static_assert(D < std::variant_size_v<Action>, "Type is not a leaf action of any domain.");
    return Action{std::in_place_index<D>, std::variant_alternative_t<D, Action>{std::in_place_type<Leaf>, std::forward<L>(leaf)}};
}

// Panel changes have no component events. Posted controls share the frame's event pass.
template<typename T> inline constexpr bool PanelOnly = InTypeList<T, TypeList<view::SetPanelVisible, view::SetPropertySearch, view::EnterGraph, view::EnterAudioGraph, view::NavigateCanvas, view::InspectNode, view::MarkReportsRead, timeline::ShowEditor, timeline::SelectPoint, timeline::FitEditor>>;

// A viewport's existence and scene are document edits. Its view settings are live workspace state.
template<typename T> inline constexpr bool Live = PanelOnly<T> ||
    (requires(const T &a) { a.Viewport; } && !InTypeList<T, TypeList<view::SetViewportScene, view::RemoveViewport, view::AddViewDepth, view::RequestViewImage>>) ||
    InTypeList<T, TypeList<view::PinObject, view::LatchTransform, view::StopCameraMotion, view::RecompileShaders, scene::Browse, scene::ExpandObject, scene::SetOutlinerSearch, timeline::EnterPresentation, audio::SetPreview, audio::Retrigger, audio::CancelModalSolve>>;

// Run exports and job requests only on committed data. Record the worker result separately.
template<typename T> inline constexpr bool Recordable = !Live<T> && !InTypeList<T, TypeList<io::SaveGltf, io::SaveUsd, io::SaveMaterialX, audio::SetOutputDevice, audio::StartModalSolve, object::RequestRig, object::RequestSkin, animation::RequestMotion, animation::RequestFace, animation::RequestFaceFile, animation::RequestVideoMotion, view::AddViewDepth, view::RequestViewImage>>;

template<typename A, typename F> decltype(auto) VisitLeaf(A &&a, F &&fn) {
    return std::visit([&](auto &&domain) { return std::visit(fn, domain); }, std::forward<A>(a));
}

inline bool IsRecordable(const Action &a) {
    if (const auto *core = std::get_if<Core>(&a)) return IsRecordable(*core);
    return VisitLeaf(a, []<typename L>(const L &) { return Recordable<L>; });
}

// Restart each preview step at the stage base unless PatchesPreview permits reuse.
inline bool IsPreview(const Action &a) {
    if (const auto *v = std::get_if<view::Action>(&a)) return std::holds_alternative<view::TransformElements>(*v);
    const auto *m = std::get_if<mesh::Action>(&a);
    return m && std::visit([](const auto &l) { return !mesh::Places(l); }, *m);
}
// Reuse nodes appended by the first step except for identity transforms, which restore the stage base.
inline bool PatchesPreview(const Action &a) {
    if (const auto *v = std::get_if<view::Action>(&a)) {
        const auto *transform = std::get_if<view::TransformElements>(v);
        return transform && transform->Delta != Transform{};
    }
    const auto *m = std::get_if<mesh::Action>(&a);
    return m && mesh::Patches(*m);
}
} // namespace action
