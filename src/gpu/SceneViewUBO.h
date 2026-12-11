#pragma once

#include "gpu/BackfaceCullingMode.h"
#include "gpu/DebugChannel.h"
#include "gpu/Element.h"
#include "gpu/IblSamplers.h"
#include "gpu/InteractionMode.h"

struct SceneViewUBO {
    mat4 ViewProj DEFAULT();
    mat3 ViewRotation DEFAULT();
    vec3 CameraPosition DEFAULT();
    float CameraNear DEFAULT();
    float CameraFar DEFAULT();
    float RayMaxRoughness DEFAULT(0.5f);
    uint32_t RaySamples DEFAULT(1u);
    uint32_t RayStep DEFAULT(2u);
    uint32_t RayFrame DEFAULT();
    uint32_t RayFastGI DEFAULT();
    float RayGiDistance DEFAULT(10);
    float RayGiThickness DEFAULT(.1f);
    uint32_t RayReflections DEFAULT();
    uint32_t RayActive DEFAULT();
    uint32_t RayInstanceCount DEFAULT();
    uint32_t RayTransmissionShadows DEFAULT();
    uint32_t LightCount DEFAULT();
    uint32_t LightSlot DEFAULT();
    // The link cell bit of each instance slot, or zero for an instance no link excludes.
    uint32_t InstanceLinkSlot DEFAULT(InvalidSlot);
    // The link cells the environment's shadow link excludes, which environment light passes through.
    uint32_t EnvironmentShadowCells DEFAULT();
    uint32_t UseSceneLightsRender DEFAULT();
    BackfaceCullingMode BackfaceCulling DEFAULT(BackfaceCullingMode::None);
    vec3 EnvIntensity DEFAULT(); // In each linear color channel
    float Exposure DEFAULT();
    mat3 EnvRotation DEFAULT();
    float BackgroundBlur DEFAULT();
    float WorldOpacity DEFAULT();
    IblSamplers Ibl DEFAULT();
    InteractionMode InteractionMode DEFAULT();
    Element EditElement DEFAULT();
    uint32_t IsTransforming DEFAULT();
    vec3 PendingPivot DEFAULT();
    vec3 PendingTranslation DEFAULT();
    quat PendingRotation DEFAULT(1, 0, 0, 0);
    vec3 PendingScale DEFAULT();
    float ScreenPixelScale DEFAULT();
    vec2 ViewportSize DEFAULT();
    // Cluster LOD error threshold in pixels.
    // Zero selects original geometry.
    float LodErrorPixels DEFAULT();
    uint32_t EdgeSharpnessSlot DEFAULT();
    uint32_t FaceSharpnessSlot DEFAULT();
    // Derived base normals indexed by draw vertex and face offsets.
    uint32_t BaseVertexNormalSlot DEFAULT();
    uint32_t BaseFaceNormalSlot DEFAULT();
    uint32_t FaceTriangleStartSlot DEFAULT();
    uint32_t ArmatureDeformSlot DEFAULT();
    uint32_t MorphWeightsSlot DEFAULT();
    uint32_t PosedPositionSlot DEFAULT();
    uint32_t PosedPositionNodesSlot DEFAULT();
    uint32_t PosedVertexNormalSlot DEFAULT();
    uint32_t PosedVertexNormalNodesSlot DEFAULT();
    uint32_t PosedSectorNodesSlot DEFAULT();
    uint32_t PosedSectorValuesSlot DEFAULT();
    uint32_t PosedFaceNormalSlot DEFAULT();
    uint32_t PosedFaceNormalNodesSlot DEFAULT();
    // Weighted authored morph-normal deltas keyed by canonical vertex.
    uint32_t PosedMorphNormalDeltaSlot DEFAULT();
    uint32_t PosedMorphNormalNodesSlot DEFAULT();
    uint32_t ModelSlotOverride DEFAULT(InvalidSlot);
    uint32_t MaterialSlot DEFAULT();
    uint32_t InstanceMaterialSlot DEFAULT(InvalidSlot);
    uint32_t PrimitiveMaterialSlot DEFAULT();
    uint32_t MeshRecordSlot DEFAULT();
    uint32_t InstanceRecordSlot DEFAULT();
    uint32_t InstanceStateSlot DEFAULT(InvalidSlot);
    uint32_t BoneXRay DEFAULT();
    float XRayAlpha DEFAULT(1);
    // Scales overlay coverage behind the scene surface.
    float OverlayBehindOpacity DEFAULT();
    uint32_t SceneDepthSamplerSlot DEFAULT(InvalidSlot);
    uint32_t ShowOverlays DEFAULT();
    uint32_t ShowExtras DEFAULT();
    uint32_t ShowBoundingBoxes DEFAULT();
    uint32_t ShowTetWireframe DEFAULT();
    // The stored depth of the view target's plane in an orthographic view.
    float TargetDepth DEFAULT();
    // An overlay that tests the scene depth in its shader draws at stored depth `depth * EarlyDepthScale + EarlyDepthOffset`, a fixed number of pixel footprints nearer.
    // The hardware depth test then rejects only its fragments that lie farther than that behind the scene, before their shader runs.
    float EarlyDepthScale DEFAULT(1);
    float EarlyDepthOffset DEFAULT();
    uint32_t TransmissionFramebufferSamplerSlot DEFAULT(InvalidSlot);
    uint32_t TransmissionFramebufferMipCount DEFAULT();
    uint32_t UseRealTransmission DEFAULT();
    DebugChannel DebugChannel DEFAULT();
    // The object id of the camera the view looks through, whose overlay draws only its frame, or zero.
    uint32_t LookThroughObjectId DEFAULT();
    // The instance flags that pin an instance to original source geometry in this view.
    uint32_t LodPinFlags DEFAULT();
    uint32_t LightTileSlot DEFAULT(InvalidSlot);
    vec2 LightTileViewport DEFAULT();
    uint32_t RayShadowSamples DEFAULT(1u);
    // The weight of the frame's sample in the means of the raster refinement frames' shadowed light and transparent light, or zero once the means hold every frame's.
    float ShadowSampleWeight DEFAULT();
    uint32_t RayAreaLightSlot DEFAULT(InvalidSlot);
    // The width of the rows of the view's pixels, which index their pattern words and fragment lists.
    uint32_t PixelWidth DEFAULT();
    // While a material in view computes inputs: the MaterialPattern of each material by record index, the pattern word buffer, its words per pixel, and the timeline frame and time the programs read.
    // The listed ray samples' words begin at the ring's first word, and the listed fragments' words at the fragment words' first word.
    uint32_t PatternSlot DEFAULT(InvalidSlot);
    uint32_t PatternWordSlot DEFAULT(InvalidSlot);
    uint32_t PatternStride DEFAULT();
    float PatternFrame DEFAULT(), PatternTime DEFAULT();
    uint32_t PatternRing DEFAULT(), PatternFragmentWords DEFAULT();
    // With fragment lists: their buffer, laid out as `FragmentListHeader` describes, the word of its first entry, and how many entries it holds.
    uint32_t FragmentListSlot DEFAULT(InvalidSlot);
    uint32_t FragmentEntries DEFAULT(), FragmentCapacity DEFAULT();
};
