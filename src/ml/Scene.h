#pragma once

#include "ml/Models.h"
#include "numeric/quat.h"
#include "numeric/vec2.h"
#include "numeric/vec3.h"

// Everything but SceneDepth uses MeshEditor's axes: x right, y up, z toward the viewer, so a camera looks along its own -z.
namespace ml {
struct ImageCamera {
    numeric::vec3 Place;
    numeric::quat Turn; // From the camera's axes to the scene's
    numeric::vec2 Fov; // Vertical and horizontal, in radians
};
inline constexpr uint32_t SceneCameraFloats{sizeof(ImageCamera) / sizeof(float)};

inline constexpr uint32_t SceneViews{8u};
inline size_t SceneEstimateFloats(Extent2D grid, uint32_t views) { return size_t(views) * (2u * size_t(grid.Width) * grid.Height + SceneCameraFloats); }
// `estimate` receives every image's depth, row by row from the top and up to one scale for the scene, then every image's confidence from 0 to 1, then every image's camera.
// Cameras here use the model's axes, x right, y down, z away from the viewer: `given` is empty or from ModelCameras, and the estimated ones are in the reference image's camera frame.
// With `metres`, one image on the normal model's grid: depth in metres (zero for no surface), the mask as confidence, and an unrotated camera at the origin fitted with a given camera's vertical field of view.
MODEL_FUNCTION(bool SceneDepth(std::span<const float> pictures, Extent2D grid, uint32_t views, std::span<const ImageCamera> given, bool metres, std::span<float> estimate));
// In the first camera's frame and the model's axes, with positions divided by the median distance from it (at least 0.1), as the model's code scales them
std::vector<ImageCamera> ModelCameras(std::span<const ImageCamera> cameras);
// `aspect` is width over height.
inline float FovAcross(float down, float aspect) { return 2.f * std::atan(std::tan(.5f * down) * aspect); }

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
} // namespace ml
