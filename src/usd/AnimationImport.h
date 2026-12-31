#pragma once

#include "mesh/MeshCreate.h"
#include "object/ObjectCreateInfo.h"
#include "usd/Scene.h"

namespace usd {
// Move skin and blend shapes to source deform data and morph targets.
void AttachDeform(Scene &, uint32_t mesh, MeshSource &);
// Name the armature after the skeleton prim and distinguish skins by geomBindTransform, joint list and inverse bind matrices.
state::Entity AddSkeleton(state::Registry &, const SceneAnimation &, uint32_t skeleton, const ObjectCreateInfo &, std::string_view prim_name);
// The bone entity of an imported skeleton's joint, or null when `armature` holds no such bone.
state::Entity JointBone(const state::Registry &, state::Entity armature, uint32_t joint);
// Parent meshes to their skeletons, set bone constraints and assign blend weights.
void SkinMeshes(state::Registry &, const Scene &, std::span<const state::Entity> objects);
// Create the named animation from scene and material channels and set the timeline to the stage range.
// Splicing reuses the named animation and preserves the timeline.
void KeyChannels(state::Registry &, Scene &, std::span<const state::Entity> objects, std::vector<std::pair<state::Entity, AnimationChannel>> resolved, std::string name, bool splice);
} // namespace usd
