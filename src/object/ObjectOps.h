#pragma once

#include "mesh/PrimitiveType.h"
#include "object/ObjectCreateInfo.h"
#include "render/LightComponents.h"
#include "scene/Entity.h"

#include <expected>
#include <filesystem>

struct Armature;
struct MeshStore;

// These operations are idempotent.
void Show(state::Registry &, state::Entity);
void Hide(state::Registry &, state::Entity);
// Propagate effective visibility changes through descendants using Visibility and the parent's Hidden state.
void ApplyVisibility(state::Registry &, state::Entity);

void ApplySelectBehavior(state::Registry &, state::Entity, MeshObjectCreateInfo::SelectBehavior);
// Select only loaded objects and activate the first in scene order by priority (camera, mesh, armature, root empty, other).
void SelectLoadedObjects(state::Registry &, std::span<const state::Entity> objects);

// Return the mesh for this store record.
// Its Source node captures the record at the end of the history step.
state::Entity AddMeshData(state::Registry &, uint32_t store_id);
// Objects created without a parent join the frame's scene.
// Callers apply SelectBehavior after entity creation.
std::pair<state::Entity, state::Entity> AddMesh(state::Registry &, uint32_t store_id, const MeshObjectCreateInfo &);
// Return the mesh and object with the primitive generator at the graph root.
// Default to the primitive name.
std::pair<state::Entity, state::Entity> AddMeshPrimitive(state::Registry &, const PrimitiveParameters &, const MeshObjectCreateInfo &);
std::pair<state::Entity, state::Entity> AddVolumeBox(state::Registry &, const MeshObjectCreateInfo &);
state::Entity AddMeshObject(state::Registry &, state::Entity mesh_entity, const MeshObjectCreateInfo &);

state::Entity CreateExtrasObject(state::Registry &, ObjectType, const ObjectCreateInfo &, std::string_view default_name);

state::Entity AddEmpty(state::Registry &, const ObjectCreateInfo &);
state::Entity AddCamera(state::Registry &, const ObjectCreateInfo &, const CameraOptics &);
state::Entity AddLight(state::Registry &, const ObjectCreateInfo &, std::optional<SceneLight> = {});
// Use new armature data for a null data_entity.
state::Entity AddArmature(state::Registry &, state::Entity data_entity, const ObjectCreateInfo &);

std::expected<std::pair<state::Entity, state::Entity>, std::string> ImportMesh(state::Registry &, const std::filesystem::path &, const MeshObjectCreateInfo &, bool deduplicate = false);

void RequestImportMesh(state::Registry &, std::filesystem::path, MeshObjectCreateInfo);

void Destroy(state::Registry &, state::Entity);
// A subtree replacement redirects collection routes to new identities after import.
void Destroy(state::Registry &, std::span<const state::Entity>, std::span<const state::Entity> replacing = {});
void ProcessObjectRemovals(state::Registry &);
void ClearMeshes(state::Registry &);

state::Entity CreateBoneEntity(state::Registry &, state::Entity arm_obj_entity, const Armature &, uint32_t bone_index, state::Entity parent_entity, float display_scale);
void CreateBoneJoints(state::Registry &, state::Entity arm_obj_entity, state::Entity bone_entity, state::Entity joint_entity);
void CreateBoneEntities(state::Registry &, MeshStore &, state::Entity arm_obj_entity, state::Entity arm_data_entity);
