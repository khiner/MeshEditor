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

using MeshSchema = state::Schema<state::MeshBase, state::MeshCount, MeshChanges, RenderInstance, ModelsBuffer, VertexStoreId, MeshHandle, EvaluatedMesh, AuthoredCornerNormals, ObjectExtrasTag, MeshPipelines, MeshStore, MeshEntities, TetBuffers>;
template<typename T>
    requires MeshSchema::Has<T>
inline constexpr state::TypeId state::Slot<T> = MeshSchema::Of<T>();
