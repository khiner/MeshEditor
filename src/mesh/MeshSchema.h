#pragma once

#include "state/Slot.h"

struct MeshChanges;
struct RenderInstance;
struct ModelsBuffer;
struct VertexStoreId;
struct MeshHandle;
struct EvaluatedMesh;
struct AuthoredCornerNormals;
struct ObjectExtrasTag;
struct MeshPipelines;
struct MeshStore;
struct MeshEntities;
struct TetBuffers;
namespace primitive {
struct Plane;
struct Circle;
struct Cube;
struct IcoSphere;
struct UVSphere;
struct QuadSphere;
struct Torus;
struct Cylinder;
struct Capsule;
struct Points;
struct Curve;
} // namespace primitive

using MeshSchema = state::Schema<state::MeshBase, state::MeshCount, MeshChanges, RenderInstance, ModelsBuffer, VertexStoreId, MeshHandle, EvaluatedMesh, AuthoredCornerNormals, ObjectExtrasTag, MeshPipelines, MeshStore, MeshEntities, primitive::Plane, primitive::Circle, primitive::Cube, primitive::IcoSphere, primitive::UVSphere, primitive::QuadSphere, primitive::Torus, primitive::Cylinder, primitive::Capsule, primitive::Points, primitive::Curve, TetBuffers>;
template<typename T>
    requires MeshSchema::Has<T>
inline constexpr state::TypeId state::Slot<T> = MeshSchema::Of<T>();
