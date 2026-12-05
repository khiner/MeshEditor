#pragma once

#include "state/Slot.h"

struct GpuBuffers;
struct PosedLayout;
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
struct ImageLight;
struct SceneBuffers;
struct MaterialRecords;
struct ShadingOwner;
struct PatternPasses;
struct EeveeLut;
struct Material;
struct MaterialPreview;
struct MeshMaterialAssignment;
struct MeshMaterialSlotSelection;
struct MaterialVariants;
struct MaterialVariantMappings;
struct PbrMeshFeatures;
struct Pipelines;
struct RenderChanges;
struct ActiveSamplerAnisotropy;
struct TextureStore;
struct EnvironmentStore;
struct Image;
struct ViewportRenderResources;
struct MaterialPatterns;

using RenderSchema = state::Schema<state::RenderBase, state::RenderCount, GpuBuffers, PosedLayout, MeshEditWork, MeshVertexOverlays, BoundsRun, TalliedRecord, MeshletPositionsDirty, ClusterLodDirty, ClusterLodDemand, MeshDisplayDirty, MeshLayoutDirty, MeshBoundsDirty, GpuSceneState, ObjectGeometry, Hidden, Visibility, SceneLight, ImageLight, Material, MaterialPreview, MeshMaterialAssignment, MeshMaterialSlotSelection, MaterialVariants, MaterialVariantMappings, PbrMeshFeatures, Pipelines, RenderChanges, ActiveSamplerAnisotropy, TextureStore, EnvironmentStore, Image, ViewportRenderResources, MaterialPatterns, SceneBuffers, PatternPasses, EeveeLut, MaterialRecords, ShadingOwner>;
template<typename T>
    requires RenderSchema::Has<T>
inline constexpr state::TypeId state::Slot<T> = RenderSchema::Of<T>();
