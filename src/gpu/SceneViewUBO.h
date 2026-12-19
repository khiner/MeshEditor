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
    vec2 CameraSlope DEFAULT(); // Camera-space direction at the center of the frame, with Z equal to -1.
    uvec2 NoiseOrigin DEFAULT(); // Full-frame top-left coordinates modulo the blue-noise tile size.
    uint32_t ClipPlaneSlot DEFAULT(InvalidSlot), ClipPlaneOffset DEFAULT(), ClipPlaneCount DEFAULT();
    vec3 ClipOrigin DEFAULT();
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
    uint32_t LightCount DEFAULT(), DomeStart DEFAULT();
    uint32_t LightSlot DEFAULT();
    uint32_t LightSourceSlot DEFAULT();
    uint32_t SampleLighting DEFAULT(), LightStrata DEFAULT(1);
    uint32_t InstanceLinkSlot DEFAULT(InvalidSlot);
    uint32_t WorldDistribution DEFAULT(InvalidSlot);
    uint32_t LightOffset DEFAULT();
    BackfaceCullingMode BackfaceCulling DEFAULT(BackfaceCullingMode::None);
    vec3 EnvIntensity DEFAULT(); // In each linear color channel
    float Exposure DEFAULT();
    mat3 EnvRotation DEFAULT();
    float BackgroundBlur DEFAULT();
    float WorldOpacity DEFAULT();
    IblSamplers Ibl DEFAULT();
    InteractionMode InteractionMode DEFAULT();
    Element EditElement DEFAULT();
    uint32_t EditingPositions DEFAULT();
    float ScreenPixelScale DEFAULT();
    vec2 ViewportSize DEFAULT();
    // Cluster LOD error threshold in pixels, with zero for original geometry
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
    uint32_t ModelSlot DEFAULT(InvalidSlot);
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
    // Bias stored depth by a fixed number of pixel footprints toward the camera for overlays with shader depth tests.
    // Hardware rejects only fragments farther behind the scene than this bias.
    float EarlyDepthScale DEFAULT(1);
    float EarlyDepthOffset DEFAULT();
    uint32_t TransmissionFramebufferSamplerSlot DEFAULT(InvalidSlot);
    uint32_t TransmissionFramebufferMipCount DEFAULT();
    uint32_t UseRealTransmission DEFAULT();
    DebugChannel DebugChannel DEFAULT();
    // Camera ID for a frame-only overlay, or zero
    uint32_t LookThroughObjectId DEFAULT();
    // The instance flags that pin an instance to original source geometry in this view.
    uint32_t LodPinFlags DEFAULT();
    uint32_t LightTileSlot DEFAULT(InvalidSlot);
    vec2 LightTileViewport DEFAULT();
    uint32_t RayShadowSamples DEFAULT(1u);
    // Raster refinement sample weight for shadowed and transparent light means, zero after the final sample
    float ShadowSampleWeight DEFAULT();
    uint32_t RayAreaLightSlot DEFAULT(InvalidSlot);
    // Pixel stride for pattern words and fragment lists
    uint32_t PixelWidth DEFAULT();
    // Index MaterialPattern by record and supply frame and time for computed inputs.
    // Ray sample words start at the ring base and listed fragment words at the fragment base.
    uint32_t PatternSlot DEFAULT(InvalidSlot);
    uint32_t PatternWordSlot DEFAULT(InvalidSlot);
    uint32_t PatternStride DEFAULT();
    uint32_t PatternBase DEFAULT(), PatternCapacity DEFAULT();
    float PatternFrame DEFAULT(), PatternTime DEFAULT();
    uint32_t PatternRing DEFAULT(), PatternFragmentWords DEFAULT();
    // See FragmentListHeader for the buffer layout.
    uint32_t FragmentListSlot DEFAULT(InvalidSlot);
    uint32_t FragmentEntries DEFAULT(), FragmentCapacity DEFAULT();
};
