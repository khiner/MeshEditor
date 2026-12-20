#include "CameraTypes.h"
#include "Path.h"
#include "animation/AnimationData.h"
#include "animation/MorphWeights.h"
#include "mesh/MeshComponents.h"
#include "render/GpuBuffers.h"
#include "render/GpuSceneState.h"
#include "render/LightComponents.h"
#include "render/ObjectGeometry.h"
#include "scene/Entity.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "snapshot/SnapshotRegistration.h"
#include "timeline/Timeline.h"
#include "timeline/TimelineTheme.h"

namespace snapshot::detail {

void RegisterScene(Tables &tables) {
    Classify(
        tables,
        TypeList<
            Instance, Transform, SceneLight, LightAssets, LightLinks, Name, Selected, Active, ObjectKind, Scene, SceneMembership, SubElementOf,
            ScaleLocked, ObjectGeometry, Hidden, SceneParent, SceneChildren, ObjectExtrasTag, Path, CameraOptics, CameraPlanes, RenderOutputs, TimelineRange,
            TimelinePlayback, TimelineNavigation, TimelineView, TimelineTheme, AnimationClips, Animations, MorphWeightRange, ImageLight, Visibility, UnkeyedPose, TransformStack, ResetTransform>{},
        TypeList<>{},
        TypeList<
            StackPose, PlacedEntities, RenderInstance, WorldTransform, ModelsBuffer, LastEvaluatedFrame, PlaybackFrame,
            PosedLayout, MeshDisplacement, MeshEditWork, MeshVertexOverlays, BoundsRun, TalliedRecord,
            MeshletPositionsDirty, ClusterLodDirty, ClusterLodDemand, MeshDisplayDirty, MeshLayoutDirty, MeshBoundsDirty, SceneBuffers>{}
    );
}
} // namespace snapshot::detail
