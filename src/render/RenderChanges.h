#pragma once

#include "state/DirtySet.h"

// Render instance, material, lighting, and environment change sets, bound by RegisterSceneComponentHandlers.
struct RenderChanges {
    state::DirtySet Geometry; // Refresh render instances only when their geometry changes.
    state::DirtySet InstanceVisibility;
    state::DirtySet InstanceCreated;
    state::DirtySet InstanceDestroyed;
    state::DirtySet Materials;
    state::DirtySet ActiveMaterialVariant, ObjectMaterials, SceneLight, LightLayout;
    state::DirtySet Textures; // Update for image and material changes or changed op image reads.
    state::DirtySet MorphWeights;
    state::DirtySet SceneLighting;
    state::DirtySet CameraLens;
    state::DirtySet FogVoxels;
};
