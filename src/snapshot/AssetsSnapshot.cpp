#include "gltf/GltfScene.h"
#include "render/Image.h"
#include "render/MaterialComponents.h"
#include "snapshot/SnapshotRegistration.h"
#include "usd/Kept.h"

namespace snapshot::detail {

void RegisterAssets(Tables &tables) {
    Classify(tables, TypeList<Material, MaterialPreview, TextureUvs, MaterialSource, MaterialVariants, ObjectMaterialVariants, MaterialVariantMappings, MaterialSubsets, Image, Udim, GltfNode, SourceIndex, MeshSourceLayout, gltf::SourceAssets, gltf::MaterialSourceMeta, gltf::ImageSourceMeta, usd::KeptPrims, usd::PrimPath, usd::ValueClips>{}, TypeList<>{}, TypeList<>{});
}
} // namespace snapshot::detail
