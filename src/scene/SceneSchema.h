#pragma once

#include "state/Slot.h"

struct Instance;
struct InstanceChanges;
struct PlacedEntities;
struct CameraOptics;
struct CameraPlanes;
struct RenderOutputs;
struct OutputDefinition;
struct PassCollections;
struct Path;
struct EntityNameCounts;
struct Name;
struct Scene;
struct SceneMembership;
struct Selected;
struct Active;
struct MeshActiveElement;
struct MeshActiveVertex;
struct SubElementOf;
struct ScaleLocked;
struct ObjectKind;
struct SceneChanges;
struct SceneParent;
struct SceneChildren;
struct WorldTransform;
struct PosedLocal;
struct UnkeyedPose;
struct TransformStack;
struct StackPose;
struct ResetTransform;
struct SceneCollection;
struct CollectionView;
struct ViewportFilters;

using SceneSchema = state::Schema<state::SceneBase, state::SceneCount, CameraOptics, CameraPlanes, RenderOutputs, OutputDefinition, PassCollections, Path, EntityNameCounts, Name, Scene, SceneMembership, Selected, Active, MeshActiveElement, MeshActiveVertex, SubElementOf, ScaleLocked, ObjectKind, SceneChanges, SceneParent, SceneChildren, WorldTransform, PosedLocal, Instance, InstanceChanges, PlacedEntities, UnkeyedPose, TransformStack, StackPose, ResetTransform, SceneCollection, CollectionView, ViewportFilters>;
template<typename T>
    requires SceneSchema::Has<T>
inline constexpr state::TypeId state::Slot<T> = SceneSchema::Of<T>();
template<> inline constexpr bool state::Shown<Path> = true;
template<> inline constexpr bool state::Shown<Name> = true;
template<> inline constexpr bool state::Shown<ScaleLocked> = true;
template<> inline constexpr bool state::Shown<ObjectKind> = true;
template<> inline constexpr bool state::Shown<CameraOptics> = true;
template<> inline constexpr bool state::Shown<CameraPlanes> = true;
template<> inline constexpr bool state::Shown<UnkeyedPose> = true;
template<> inline constexpr bool state::Shown<TransformStack> = true;
template<> inline constexpr bool state::Shown<ResetTransform> = true;
