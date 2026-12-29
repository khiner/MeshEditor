#pragma once

#include "state/Slot.h"

struct GpuBuffers;
struct PosedLayout;
struct MeshDisplacement;
struct MeshEditWork;
struct MeshVertexOverlays;
struct BoundsRun;
struct TalliedRecord;
struct MeshletPositionsDirty;
struct ClusterLodDirty;
struct ClusterLodDemand;
struct MeshDisplayDirty;
struct MeshLayoutDirty;
struct MeshBoundsDirty;
struct GpuSceneState;
struct ObjectGeometry;
struct Hidden;
struct Visibility;
struct SceneLight;
struct LightAssets;
struct LightLinks;
struct ImageLight;
struct SceneBuffers;
struct MaterialRecords;
struct ShadingOwner;
struct PatternPasses;
struct SplatPasses;
struct EeveeLut;
struct Material;
struct MaterialPreview;
struct TextureUvs;
struct MaterialSource;
struct MeshMaterialAssignment;
struct MeshMaterialSlotSelection;
struct MaterialVariants;
struct ObjectMaterialVariants;
struct MaterialVariantMappings;
struct MaterialSubsets;
struct Pipelines;
struct RenderChanges;
struct ActiveSamplerAnisotropy;
struct TextureStore;
struct EnvironmentStore;
struct Image;
struct Udim;
struct EmbeddedImageNames;
struct ViewportRenderResources;
struct MaterialPatterns;

using RenderSchema = state::Schema<state::RenderBase, state::RenderCount, GpuBuffers, PosedLayout, MeshDisplacement, MeshEditWork, MeshVertexOverlays, BoundsRun, TalliedRecord, MeshletPositionsDirty, ClusterLodDirty, ClusterLodDemand, MeshDisplayDirty, MeshLayoutDirty, MeshBoundsDirty, GpuSceneState, ObjectGeometry, Hidden, Visibility, SceneLight, LightAssets, LightLinks, ImageLight, Material, MaterialPreview, TextureUvs, MaterialSource, MeshMaterialAssignment, MeshMaterialSlotSelection, MaterialVariants, ObjectMaterialVariants, MaterialVariantMappings, Pipelines, RenderChanges, ActiveSamplerAnisotropy, TextureStore, EnvironmentStore, Image, EmbeddedImageNames, ViewportRenderResources, MaterialPatterns, SceneBuffers, PatternPasses, SplatPasses, EeveeLut, MaterialRecords, ShadingOwner, Udim, MaterialSubsets>;
template<typename T>
    requires RenderSchema::Has<T>
inline constexpr state::TypeId state::Slot<T> = RenderSchema::Of<T>();
template<> inline constexpr bool state::Shown<ObjectGeometry> = true;
template<> inline constexpr bool state::Shown<Visibility> = true;
template<> inline constexpr bool state::Shown<SceneLight> = true;
