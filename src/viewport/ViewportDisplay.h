#pragma once

#include "Field.h"
#include "gpu/DebugChannel.h"
#include "gpu/InteractionMode.h"

#include "viewport/ViewportSchema.h"

#include <string>

enum class ViewportShadingMode : uint8_t {
    Wireframe,
    Solid,
    MaterialPreview,
    Rendered,
};

enum class AnisotropicFilterLevel : uint8_t {
    Off,
    X2,
    X4,
    X8,
    X16
};

// Levels are consecutive powers of two from Off->1 through X16->16.
constexpr float ToMaxAnisotropy(AnisotropicFilterLevel level) { return float(1u << unsigned(level)); }

struct AnisotropicFilter {
    AnisotropicFilterLevel Value{AnisotropicFilterLevel::X16};
};
template<> inline constexpr field::SpecTable<AnisotropicFilter> Specs<AnisotropicFilter>{
    {&AnisotropicFilter::Value, {.Label = "Anisotropic filtering", .Help = "Highest anisotropic filtering level. Higher levels sharpen textures viewed at grazing angles."}},
};

enum class MotionBlurMethod : uint8_t {
    Fast,
    FullSampling,
};

struct MotionBlur {
    float Shutter{0.5f};
    uint8_t Steps{16};
    MotionBlurMethod Method{MotionBlurMethod::Fast};
    bool operator==(const MotionBlur &) const = default;
};
template<> inline constexpr field::SpecTable<MotionBlur> Specs<MotionBlur>{
    {&MotionBlur::Shutter, {.Min = 0, .Max = 2, .Unit = FieldUnit::Frames, .Label = "Shutter", .Help = "Time the shutter stays open"}},
    {&MotionBlur::Steps, {.Min = 1, .Max = 64, .Label = "Samples", .Help = "Number of renders across the shutter with Full Sampling. More samples reduce stepping."}},
    {&MotionBlur::Method, {.Help = "Fast blurs one render with motion vectors and approximates changing visibility, reflections, and lighting. Full Sampling renders across the shutter at higher cost."}},
};

struct ViewportOverlays {
    bool Grid{true}, Extras{true}, Bones{true}, Origins{true}, OutlineSelected{true}, Statistics{true};
    bool operator==(const ViewportOverlays &) const = default;
};
template<> inline constexpr field::SpecTable<ViewportOverlays> Specs<ViewportOverlays>{
    {&ViewportOverlays::Grid, {.Help = "Ground grid and world axes"}},
    {&ViewportOverlays::Extras, {.Help = "Camera, light, empty, and collider wires"}},
    {&ViewportOverlays::Bones, {.Help = "Armature bones"}},
    {&ViewportOverlays::Origins, {.Help = "Origin points of selected and active objects"}},
    {&ViewportOverlays::OutlineSelected, {.Help = "Outline around selected objects"}},
    {&ViewportOverlays::Statistics, {.Help = "Count of the selected elements in Edit mode"}},
};

struct SelectionOverlays {
    bool VertexNormals{false}, FaceNormals{false}, BoundingBoxes{false}, TetWireframe{false};
    bool operator==(const SelectionOverlays &) const = default;
};
template<> inline constexpr field::SpecTable<SelectionOverlays> Specs<SelectionOverlays>{
    {&SelectionOverlays::VertexNormals, {.Help = "Normal line at each vertex of selected meshes"}},
    {&SelectionOverlays::FaceNormals, {.Help = "Normal line at each face center of selected meshes"}},
    {&SelectionOverlays::BoundingBoxes, {.Help = "Bounding box of each selected mesh"}},
    {&SelectionOverlays::TetWireframe, {.Help = "Edges of the tetrahedral mesh of each selected object that has one"}},
};

enum class RayTracingResolution : uint8_t { Full = 1,
                                            Half = 2,
                                            Quarter = 4 };

enum class DiffuseLighting : uint8_t { Environment,
                                       FastGI,
                                       RayTraced };

struct RayTracingSettings {
    bool Enabled{false};
    bool Reflections{true};
    DiffuseLighting Diffuse{DiffuseLighting::Environment};
    float FastGiDistance{10.f}, FastGiThickness{.1f};
    RayTracingResolution FastGiResolution{RayTracingResolution::Half};
    uint32_t RefinementFrames{64};
    uint8_t Samples{1};
    float MaxRoughness{0.5f};
    RayTracingResolution Resolution{RayTracingResolution::Half};
    bool Denoise{true};
    bool operator==(const RayTracingSettings &) const = default;
};
template<> inline constexpr field::SpecTable<RayTracingSettings> Specs<RayTracingSettings>{
    {&RayTracingSettings::MaxRoughness, {.Min = 0, .Max = 1, .Label = "Reflection roughness", .Help = "Fade rough reflections into environment lighting. One traces every roughness; lower values save rays."}},
    {&RayTracingSettings::Resolution, {.Help = "Indirect and glass ray grid. Higher resolution preserves finer refracted detail. Direct lighting, polished opaque reflections, and geometry boundaries retain full resolution."}},
    {&RayTracingSettings::Enabled, {.Label = "Ray tracing", .Help = "Ray traced surface lighting and glass refraction"}},
    {&RayTracingSettings::Reflections, {.Help = "Trace opaque surface reflections, including objects outside the view. Glass always traces reflection and transmission."}},
    {&RayTracingSettings::Diffuse, {.Label = "Indirect lighting", .Help = "Environment lighting, fast screen-space diffuse and rough lighting, or a hardware-traced diffuse bounce. Fast GI cannot see offscreen or hidden surfaces."}},
    {&RayTracingSettings::FastGiResolution, {.Label = "Fast GI resolution", .Help = "Screen-space indirect lighting grid, independent of the glass and reflection ray grid"}},
    {&RayTracingSettings::RefinementFrames, {.Min = 1, .Max = 4096, .Label = "Refinement frames", .Help = "Frames accumulated before a stationary viewport stops rendering. More frames improve convergence without increasing the samples per frame."}},
    {&RayTracingSettings::FastGiDistance, {.Min = .01f, .Max = 1000.f, .Label = "Fast GI distance", .Help = "Screen-space search radius in scene units"}},
    {&RayTracingSettings::FastGiThickness, {.Min = 0.f, .Max = 10.f, .Label = "Fast GI thickness", .Help = "Minimum screen-space occluder thickness in scene units"}},
    {&RayTracingSettings::Denoise, {.Help = "Spatial reconstruction, temporal accumulation, and variance-guided filtering. Disable to inspect raw samples."}},
    {&RayTracingSettings::Samples, {.Min = 1, .Max = 64, .Help = "Indirect and glass samples per pixel. Higher values reduce noise at greater render cost."}},
};

// Trace shadows in both raster and ray-traced shading.
struct ShadowSettings {
    bool Enabled{true};
    uint8_t Samples{1};
    uint32_t RefinementFrames{16};
    bool Transmission{true};
    bool operator==(const ShadowSettings &) const = default;
};
template<> inline constexpr field::SpecTable<ShadowSettings> Specs<ShadowSettings>{
    {&ShadowSettings::Enabled, {.Label = "Shadows", .Help = "Trace shadow rays toward scene lights"}},
    {&ShadowSettings::Samples, {.Min = 1, .Max = 64, .Label = "Shadow samples", .Help = "Rays per sized light for each surface sample. More rays reduce soft-shadow noise."}},
    {&ShadowSettings::RefinementFrames, {.Min = 1, .Max = 4096, .Label = "Shadow refinement frames", .Help = "Frames a stationary raster viewport averages soft shadows over before it stops rendering. More frames give smoother soft shadows."}},
    {&ShadowSettings::Transmission, {.Label = "Transmitted shadows", .Help = "Approximate glass attenuation along straight shadow rays. Does not bend light or focus caustics."}},
};

enum class VolumeBoxes : uint8_t { None,
                                   Bounds,
                                   Bricks };
enum class VolumeSliceAxis : uint8_t { X,
                                       Y,
                                       Z };

struct VolumeDisplay {
    float Density{1.f};
    bool Slice{false};
    VolumeSliceAxis SliceAxis{VolumeSliceAxis::Z};
    float SlicePosition{0.5f};
    VolumeBoxes Boxes{VolumeBoxes::None};
    bool operator==(const VolumeDisplay &) const = default;
};
template<> inline constexpr field::SpecTable<VolumeDisplay> Specs<VolumeDisplay>{
    {&VolumeDisplay::Density, {.Min = 0, .Max = 100, .Label = "Density", .Help = "Multiplier on the density of volumes in Solid shading"}},
    {&VolumeDisplay::Slice, {.Help = "Show one plane through each volume in Solid shading"}},
    {&VolumeDisplay::SliceAxis, {.Label = "Axis", .Help = "Local axis perpendicular to the slice"}},
    {&VolumeDisplay::SlicePosition, {.Min = 0, .Max = 1, .Label = "Position", .Help = "Position of the slice across the volume's bounds"}},
    {&VolumeDisplay::Boxes, {.Help = "Wire boxes around each volume or around each of its bricks of 8 voxels per side. Wireframe shading always draws the bounds."}},
};

// Changes require command-buffer recording.
struct ViewportDisplay {
    ViewportShadingMode ViewportShading{ViewportShadingMode::Solid};
    ViewportShadingMode FillMode{ViewportShadingMode::Solid};
    bool ShowOverlays{true};
    ViewportOverlays Overlays;
    SelectionOverlays Selection;
    VolumeDisplay Volumes;
    // Screen-space LOD error in pixels, zero for original geometry
    float LodErrorPixels{1.f};
    DebugChannel DebugChannel{DebugChannel::None};
    std::optional<MotionBlur> MotionBlur;
    bool SampleCamera{true};
    RayTracingSettings RayTracing;
    ShadowSettings Shadows;
    bool XRaySolid{false}, XRayWireframe{true};
    float XRayAlpha{0.5f}, XRayAlphaWireframe{0.f};
    bool BackfaceCulling{false};
    bool operator==(const ViewportDisplay &) const = default;
};
template<> inline constexpr field::SpecTable<ViewportDisplay> Specs<ViewportDisplay>{
    {&ViewportDisplay::ViewportShading, {.Help = "Wireframe and Solid shade with the workspace lights, Material Preview with a studio environment, and Rendered with the scene lights"}},
    {&ViewportDisplay::FillMode, {.Help = "Shading restored when wireframe is toggled off"}},
    {&ViewportDisplay::ShowOverlays, {.Help = "Draw the viewport and selection overlays"}},
    {&ViewportDisplay::Overlays, {.Help = "Overlays drawn in the viewport"}},
    {&ViewportDisplay::Selection, {.Label = "Selection overlays", .Help = "Overlays drawn on selected objects"}},
    {&ViewportDisplay::Volumes, {.Help = "Display of volumes in the viewport"}},
    {&ViewportDisplay::LodErrorPixels, {.Unit = FieldUnit::Pixels, .Label = "LOD error", .Help = "Largest screen-space level-of-detail error. Zero renders the original geometry."}},
    {&ViewportDisplay::DebugChannel, {.Help = "Material or geometry channel shown in place of the shaded color"}},
    {&ViewportDisplay::SampleCamera, {.Label = "Sample camera", .Help = "Preview the camera shutter and aperture. Turn off for a sharp view while editing."}},
    {&ViewportDisplay::MotionBlur, {.Help = "Blur of moving objects across the shutter interval. Absent disables it."}},
    {&ViewportDisplay::RayTracing, {.Label = "Ray tracing"}},
    {&ViewportDisplay::Shadows, {.Help = "Shadows of scene lights in Material Preview and Rendered shading"}},
    {&ViewportDisplay::XRaySolid, {.Label = "X-ray solid", .Help = "See through surfaces in Solid shading"}},
    {&ViewportDisplay::XRayWireframe, {.Label = "X-ray wireframe", .Help = "See through surfaces in Wireframe shading"}},
    {&ViewportDisplay::XRayAlpha, {.Min = 0, .Max = 1, .Label = "X-ray opacity", .Help = "Surface opacity with X-ray in Solid shading"}},
    {&ViewportDisplay::XRayAlphaWireframe, {.Min = 0, .Max = 1, .Label = "X-ray wireframe opacity", .Help = "Surface opacity with X-ray in Wireframe shading"}},
    {&ViewportDisplay::BackfaceCulling, {.Label = "Backface Culling", .Help = "Hide back-facing surfaces in Solid shading, regardless of material sidedness"}},
};

// Wireframe and Solid shade with the workspace lights and support X-ray display.
constexpr bool WorkbenchShading(ViewportShadingMode mode) { return mode == ViewportShadingMode::Wireframe || mode == ViewportShadingMode::Solid; }
// Edit selection follows the X-ray flag directly.
constexpr bool XRayFlag(const ViewportDisplay &d) { return d.ViewportShading == ViewportShadingMode::Wireframe ? d.XRayWireframe : d.XRaySolid; }
constexpr float XRayOpacity(const ViewportDisplay &d) { return d.ViewportShading == ViewportShadingMode::Wireframe ? d.XRayAlphaWireframe : d.XRayAlpha; }
// Require workbench shading and opacity below one for X-ray display.
constexpr bool XRayActive(const ViewportDisplay &d) { return WorkbenchShading(d.ViewportShading) && XRayFlag(d) && XRayOpacity(d) < 1.f; }
// X-ray display fades them by its opacity, and Edit mode with the flag draws back wires at half strength, as in Blender.
constexpr float OverlayBehindOpacity(const ViewportDisplay &d, InteractionMode mode) {
    if (XRayActive(d)) return 1.f - XRayOpacity(d);
    return mode == InteractionMode::Edit && XRayFlag(d) ? 0.5f : 0.f;
}

constexpr MotionBlur EffectiveMotionBlur(const ViewportDisplay &d) { return d.MotionBlur.value_or(MotionBlur{}); }
constexpr uint32_t MotionBlurSteps(const ViewportDisplay &d) { return std::clamp(uint32_t(EffectiveMotionBlur(d).Steps), 1u, 64u); }

struct PBRViewportLighting {
    bool UseSceneLights, UseSceneWorld;
    float EnvIntensity, EnvRotationDegrees;
    float BackgroundBlur{0.5f}, WorldOpacity{0.f};
    // Sample a mipmapped scene framebuffer at the refracted exit point for transmission.
    bool RealTransmission{true};
    // Scales linear color by 2^EV before tone mapping.
    float ExposureEV{0.f};
    bool operator==(const PBRViewportLighting &) const = default;
};
// Clamp exposure to ±10 EV for finite scaling.
template<> inline constexpr field::SpecTable<PBRViewportLighting> Specs<PBRViewportLighting>{
    {&PBRViewportLighting::UseSceneLights, {.Label = "Scene lights", .Help = "Use the scene's direct lights, including area lights"}},
    {&PBRViewportLighting::UseSceneWorld, {.Label = "Scene world", .Help = "Use the scene's image light and visible dome lights in place of the studio environment"}},
    {&PBRViewportLighting::EnvIntensity, {.Min = 0, .Max = 2, .Label = "Intensity", .Help = "Multiplier on the studio environment's lighting"}},
    {&PBRViewportLighting::EnvRotationDegrees, {.Min = -180, .Max = 180, .Unit = FieldUnit::Degrees, .Label = "Rotation", .Help = "Rotation of the studio environment about the vertical axis"}},
    {&PBRViewportLighting::BackgroundBlur, {.Min = 0, .Max = 1, .Label = "Blur", .Help = "Blur of the background environment"}},
    {&PBRViewportLighting::WorldOpacity, {.Min = 0, .Max = 1, .Label = "World opacity", .Help = "Opacity of the background environment"}},
    {&PBRViewportLighting::RealTransmission, {.Label = "Real transmission", .Help = "Sample transmission from a pre-rendered scene image instead of the image-based light"}},
    {&PBRViewportLighting::ExposureEV, {.Min = -10, .Max = 10, .Unit = FieldUnit::Stops, .Label = "Exposure", .Help = "Scales linear color by 2^EV before tone mapping"}},
};

struct MaterialPreviewLighting {
    PBRViewportLighting Value{false, false, 1.f, 0.f};
    bool operator==(const MaterialPreviewLighting &) const = default;
};
struct RenderedLighting {
    PBRViewportLighting Value{true, true, 1.f, 0.f};
    bool operator==(const RenderedLighting &) const = default;
};

// Identify studio HDRIs by name for stability across directory scans.
struct StudioEnvironment {
    std::string Name{"forest"};
    bool operator==(const StudioEnvironment &) const = default;
};
