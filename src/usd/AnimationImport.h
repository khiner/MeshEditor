#pragma once

#include "animation/AnimationData.h"
#include "mesh/MeshCreate.h"
#include "object/ObjectCreateInfo.h"
#include "usd/Scene.h"

// The document writes of a scene's skeletons, skins, blend shapes and channels.
namespace usd {
// Moves the mesh's skin and its blend shapes into the source as deform data and morph targets.
void AttachDeform(Scene &, uint32_t mesh, MeshSource &);
// An armature object of the skeleton's joints, with a skin for each distinct geomBindTransform, joint list and inverse bind matrices of the meshes it skins, named after the skeleton's prim.
state::Entity AddSkeleton(state::Registry &, const SceneAnimation &, uint32_t skeleton, const ObjectCreateInfo &, std::string_view prim_name);
// Parents each skinned mesh object to its skeleton's armature with its skin, constrains the bones of the skeletons' constraints, and gives each blend shape mesh object its weights.
void SkinMeshes(state::Registry &, const Scene &, std::span<const state::Entity> objects);
// Moves the scene's channels and the entities' material channels into a new animation of the name as keys, and sets the timeline to the stage's range.
// A splice moves them into the animation of the name it finds, and leaves the timeline as it is.
void KeyChannels(state::Registry &, Scene &, std::span<const state::Entity> objects, std::vector<std::pair<state::Entity, AnimationChannel>> material_channels, std::string name, bool splice);
} // namespace usd
