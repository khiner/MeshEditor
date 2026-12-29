#pragma once

#include "mesh/Splats.h"
#include "ml/Models.h"
#include "numeric/quat.h"
#include "numeric/vec2.h"
#include "numeric/vec3.h"

// Everything but SceneDepth and SplatDepth uses MeshEditor's axes: x right, y up, z toward the viewer, so a camera looks along its own -z.
namespace ml {
struct ImageCamera {
    numeric::vec3 Place;
    numeric::quat Turn; // From the camera's axes to the scene's
    numeric::vec2 Fov; // Vertical and horizontal, in radians
};
inline constexpr uint32_t SceneCameraFloats{sizeof(ImageCamera) / sizeof(float)};

// The most images of one scene that each model is exported for
inline constexpr uint32_t SceneViews{8u}, SplatViews{16u};
inline size_t SceneEstimateFloats(Extent2D grid, uint32_t views) { return size_t(views) * (2u * size_t(grid.Width) * grid.Height + SceneCameraFloats); }
// `estimate` receives every image's depth, row by row from the top and up to one scale for the scene, then every image's confidence from 0 to 1, then every image's camera.
// Cameras here use the model's axes, x right, y down, z away from the viewer: `given` is empty or from ModelCameras, and the estimated ones are in the reference image's camera frame.
// With `metres`, one image on the normal model's grid: depth in metres (zero for no surface), the mask as confidence, and an unrotated camera at the origin with a given camera's field of view, unless that is zero, or a fitted one of the grid's aspect.
MODEL_FUNCTION(bool SceneDepth(std::span<const float> pictures, Extent2D grid, uint32_t views, std::span<const ImageCamera> given, bool metres, std::span<float> estimate));
// The cameras that end an estimate
inline std::span<const ImageCamera> EstimatedCameras(std::span<const float> estimate, size_t views) { return {reinterpret_cast<const ImageCamera *>(estimate.last(views * SceneCameraFloats).data()), views}; }
// In the first camera's frame and the model's axes, with positions divided by the median distance from it (at least 0.1), as the model's code scales them
std::vector<ImageCamera> ModelCameras(std::span<const ImageCamera> cameras);
// Vertical and horizontal, from the vertical one. `aspect` is width over height.
inline numeric::vec2 FieldsOfView(float down, float aspect) { return {down, 2.f * std::atan(std::tan(.5f * down) * aspect)}; }

struct SceneMesh : ColoredMesh {
    std::vector<float> Confidence; // Per vertex, from 0 to 1
    std::vector<int32_t> View; // Per vertex: index of its image
    std::vector<numeric::vec2> Coordinates; // Per vertex: position in its image, from the lower left
};
// A vertex at each texel of each image, at the texel's depth along its camera ray, and two triangles between each four neighboring texels.
// A triangle whose corner depths differ by more than 1/25 of the nearest is omitted, as is a vertex of no triangle.
// `pictures` and `estimate` are SceneDepth's.
// `cameras` holds a known camera per image, or is empty and receives the estimated cameras in the frame of the first image's camera.
// With known cameras, depths are scaled by the spread of the known positions about their centroid over that of the estimated positions.
SceneMesh SceneSurfaces(std::span<const float> pictures, Extent2D grid, std::span<const float> estimate, std::vector<ImageCamera> &cameras);

// SceneDepth's estimate, and 38 values of a splat at each texel. MeshEditorML's models/depth-anything-3-giant/export.py lists them.
struct SplatEstimate {
    std::vector<float> Scene;
    std::vector<_Float16> Splats;
};
MODEL_FUNCTION(std::optional<SplatEstimate> SplatDepth(std::span<const float> pictures, Extent2D grid, uint32_t views, std::span<const ImageCamera> given));
// A splat at each texel of each image whose splat has at least the minimum opacity, near the texel's depth along its camera ray. `cameras` are SceneSurfaces'.
SplatSource SceneSplats(SplatEstimate estimate, Extent2D grid, std::vector<ImageCamera> &cameras, float minimum_opacity);

// The vertical field of view of one image of width over height `aspect`, as SceneDepth estimates it in metres, or that of a 30 mm lens on 36 by 24 mm film without that model
float EstimatedFov(std::span<const float> picture, Extent2D grid, float aspect);
inline constexpr uint32_t SplatImageSide{1536};
// The scene an image shows, in metres in its camera's frame, as sRGB splats.
// `picture` is the image stretched to a square of side SplatImageSide, linear with four floats a texel, `aspect` its width over height and `fov` its vertical field of view. The field of view changes only the depth of the scene.
MODEL_FUNCTION(std::optional<SplatSource> ImageSplats(std::span<const float> picture, float aspect, float fov));

// The header and the rows of the cameras as an element of a binary PLY file
std::pair<std::string, std::vector<float>> CameraElement(std::span<const ImageCamera> cameras);
// The last `count` cameras of the file, or none if it is too short
std::vector<ImageCamera> ReadCameras(const std::filesystem::path &file, size_t count);
} // namespace ml
