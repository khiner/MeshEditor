#pragma once
#include "punctual.metal"

inline LightRecord MeshLightAt(const thread Scene &scene, uint i) {
    return LightBindingAt(scene.B, scene.View, i);
}

// The mesh prefix is ordered by instance slot. Neither the object ID nor the material identifies a light.
inline uint MeshLightIndex(const thread Scene &scene, uint instance) {
    if (instance == InvalidOffset) return InvalidOffset;
    const uint count = scene.View.MeshLightCount;
    const uint i = PartitionPoint(count, [&](uint k) { return MeshLightAt(scene, k).Instance.Transform < instance; });
    return i < count && MeshLightAt(scene, i).Instance.Transform == instance ? i : InvalidOffset;
}
inline MaterialSync MeshLightMode(device const LightSource &s, uint index, device const PBRMaterial &m) {
    return !index || m.DisplayFallback ? MaterialSync::LightOnly : MaterialSync(s.Pole);
}
inline bool LightOnlyAt(const thread Scene &scene, uint index, uint material) {
    return index != InvalidOffset && MeshLightMode(MeshLightAt(scene, index).Source, material, scene.Materials(scene.View.MaterialSlot)[material]) == MaterialSync::LightOnly;
}
inline bool LightOnly(const thread Scene &scene, uint instance, uint material) {
    return LightOnlyAt(scene, MeshLightIndex(scene, instance), material);
}
