#pragma once

#include "state/Slot.h"

struct GltfNode;
struct SourceIndex;
struct MeshSourceLayout;
namespace gltf {
struct SourceAssets;
struct MaterialSourceMeta;
struct ImageSourceMeta;
} // namespace gltf

using GltfSchema = state::Schema<state::GltfBase, state::GltfCount, GltfNode, SourceIndex, MeshSourceLayout, gltf::SourceAssets, gltf::MaterialSourceMeta, gltf::ImageSourceMeta>;
template<typename T>
    requires GltfSchema::Has<T>
inline constexpr state::TypeId state::Slot<T> = GltfSchema::Of<T>();
