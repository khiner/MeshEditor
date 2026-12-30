#include "CameraTypes.h"
#include "Path.h"
#include "animation/MorphWeights.h"
#include "mesh/MeshComponents.h"
#include "render/GpuBuffers.h"
#include "render/GpuSceneState.h"
#include "render/LightComponents.h"
#include "render/ObjectGeometry.h"
#include "scene/Instance.h"
#include "scene/SceneGraph.h"
#include "snapshot/SnapshotRegistration.h"
#include "timeline/Timeline.h"
#include "timeline/TimelineTheme.h"
#include "volume/FogVoxels.h"
#include "volume/MeshVolume.h"

namespace snapshot::detail {
void RegisterScene(Tables &tables) {
    Classify(
        tables,
        TypeList<
            Instance, Transform, SceneLight, LightAssets, LightLinks, SceneCollection, ViewportFilters, Name, Selected, Active, ObjectKind, Scene, SceneMembership, SubElementOf,
            ScaleLocked, ObjectGeometry, SceneParent, SceneChildren, ObjectExtrasTag, Path, CameraOptics, CameraPlanes, RenderOutputs, OutputDefinition, PassCollections, TimelineRange,
            TimelinePlayback, TimelineNavigation, TimelineView, TimelineTheme, AnimationClips, Animations, MorphWeightRange, ImageLight, Visibility, UnkeyedPose, TransformStack, ResetTransform, FogVoxels>{},
        TypeList<CollectionView>{},
        TypeList<
            Hidden, StackPose, PlacedEntities, RenderInstance, WorldTransform, ModelsBuffer, LastEvaluatedFrame, PlaybackFrame,
            PosedLayout, MeshDisplacement, MeshEditWork, MeshVertexOverlays, BoundsRun, TalliedRecord,
            MeshletPositionsDirty, ClusterLodDirty, ClusterLodDemand, MeshDisplayDirty, MeshLayoutDirty, MeshBoundsDirty, SceneBuffers, MeshVolume>{}
    );
}
} // namespace snapshot::detail
