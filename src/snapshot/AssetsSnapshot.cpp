#include "gltf/GltfScene.h"
#include "render/Image.h"
#include "render/MaterialComponents.h"
#include "snapshot/SnapshotRegistration.h"

namespace snapshot::detail {

void RegisterAssets(Tables &tables) {
    Classify(tables, TypeList<Material, MaterialPreview, MaterialVariants, MaterialVariantMappings, Image, PbrMeshFeatures, GltfNode, SourceIndex, MeshSourceLayout, gltf::SourceAssets, gltf::MaterialSourceMeta, gltf::ImageSourceMeta>{}, TypeList<>{}, TypeList<>{});
}
} // namespace snapshot::detail
