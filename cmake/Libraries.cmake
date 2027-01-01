add_library(mesheditor_headers INTERFACE)
target_include_directories(mesheditor_headers INTERFACE "${CMAKE_SOURCE_DIR}/src")
target_include_directories(mesheditor_headers SYSTEM INTERFACE
    "${CMAKE_SOURCE_DIR}/lib/FastFEM/include"
    "${CMAKE_SOURCE_DIR}/lib/FastFEM/src"
)
target_compile_definitions(mesheditor_headers INTERFACE
    $<$<CONFIG:Debug>:DEBUG_BUILD>
    $<$<CONFIG:Release>:RELEASE_BUILD>
    $<$<BOOL:${MESHEDITOR_SURFACE_AUDIO}>:SURFACE_AUDIO>
    $<$<BOOL:${MESHEDITOR_ML}>:ML_MODELS>
    $<$<BOOL:${MESHEDITOR_PROFILE}>:PROFILE_BUILD>)

add_library(mesheditor_serialization INTERFACE)
target_include_directories(mesheditor_serialization SYSTEM INTERFACE "${CMAKE_SOURCE_DIR}/lib/zpp_bits")
target_compile_definitions(mesheditor_serialization INTERFACE ZPP_BITS_AUTODETECT_MEMBERS_MODE=1)

function(mesheditor_compile_policy target)
    # Keep -fno-delete-null-pointer-checks to prevent LLVM from deleting code around metal-cpp's release of a null NS::SharedPtr.
    target_compile_options(${target} PRIVATE
        -Wall -Wextra -Wno-missing-field-initializers -Wno-missing-designated-field-initializers -Wno-elaborated-enum-base -fno-rtti -fno-delete-null-pointer-checks -O2)
    set_target_properties(${target} PROPERTIES CXX_STANDARD 26 OBJCXX_STANDARD 26)
    target_link_libraries(${target} PUBLIC mesheditor_headers)
endfunction()

function(mesheditor_library target)
    add_library(${target} STATIC ${ARGN})
    mesheditor_compile_policy(${target})
endfunction()

mesheditor_library(MeshEditorProjectStore
    src/RangeAllocator.cpp
    src/state/Registry.cpp
    src/project/EntityStore.cpp
    src/project/ComponentPool.cpp
    src/project/WorkspacePool.cpp
    src/project/store/Records.cpp
    src/project/store/RecordPage.cpp
    src/project/store/LiveTrie.cpp
    src/project/store/History.cpp)
target_link_libraries(MeshEditorProjectStore PUBLIC mesheditor_serialization)

mesheditor_library(mesheditor_support src/File.cpp src/Paths.cpp src/Compress.cpp src/project/Assets.cpp)
target_include_directories(mesheditor_support SYSTEM PRIVATE lib/basis_universal/zstd)
target_link_libraries(mesheditor_support PRIVATE basisu_transcoder)

mesheditor_library(MeshEditorUsd src/usd/Layer.cpp src/usd/LayerUsda.cpp src/usd/LayerUsdc.cpp src/usd/LayerUsdz.cpp src/usd/Geom.cpp src/usd/Scene.cpp src/usd/Skel.cpp src/usd/Kept.cpp src/usd/Physics.cpp src/usd/Audio.cpp src/usd/Variants.cpp)
add_dependencies(MeshEditorUsd usd_m)
target_link_libraries(MeshEditorUsd PRIVATE mesheditor_support compression MeshEditorMaterialX)
target_link_options(MeshEditorUsd INTERFACE "LINKER:-delay_library,$<TARGET_FILE:usd_m>" "LINKER:-rpath,@executable_path" "LINKER:-rpath,@executable_path/..")

mesheditor_library(MeshEditorMaterialX
    src/materialx/Flatten.cpp
    src/materialx/Library.cpp
    src/materialx/MetalSource.cpp
    src/materialx/Xml.cpp
)
target_link_libraries(MeshEditorMaterialX PRIVATE mesheditor_support)

mesheditor_library(mesheditor_image_codecs src/image/ImageDecode.cpp src/image/ImageEncode.cpp)
target_include_directories(mesheditor_image_codecs SYSTEM PRIVATE lib/lunasvg/plutovg/source)
target_link_libraries(mesheditor_image_codecs PRIVATE mesheditor_support webp basisu_transcoder AppleEXR z "-framework Accelerate" "-framework CoreGraphics" "-framework ImageIO")

add_library(mesheditor_imgui STATIC
    lib/imgui/imgui.cpp lib/imgui/imgui_draw.cpp lib/imgui/imgui_tables.cpp
    lib/imgui/imgui_widgets.cpp lib/imgui/imgui_demo.cpp lib/imgui/misc/cpp/imgui_stdlib.cpp
    lib/imgui/backends/imgui_impl_osx.mm)
target_include_directories(mesheditor_imgui SYSTEM PUBLIC lib/imgui lib/imgui/backends lib/imgui/misc/cpp lib/metal-cpp)
target_compile_definitions(mesheditor_imgui PUBLIC IMGUI_DEFINE_MATH_OPERATORS)
target_compile_options(mesheditor_imgui PRIVATE -O2 -w)
target_link_libraries(mesheditor_imgui PRIVATE "-framework Metal" "-framework AppKit" "-framework QuartzCore" "-framework GameController")
add_library(mesheditor_implot STATIC lib/implot/implot.cpp lib/implot/implot_items.cpp lib/implot/implot_demo.cpp)
target_include_directories(mesheditor_implot SYSTEM PUBLIC lib/implot)
target_compile_options(mesheditor_implot PRIVATE -O2 -w)
# Numeric types used by the audio plots and the bundled ImPlot demo.
target_compile_definitions(mesheditor_implot PRIVATE "IMPLOT_CUSTOM_NUMERIC_TYPES=(ImS8)(ImS32)(ImU32)(float)(double)")
target_link_libraries(mesheditor_implot PUBLIC mesheditor_imgui)

mesheditor_library(MeshEditorMetal
    src/metal/Bindless.cpp
    src/metal/Buffer.cpp
    src/metal/Dispatch.cpp
    src/metal/Image.cpp
    src/metal/ImGuiRenderer.cpp
    src/metal/MetalContext.cpp
    src/metal/MetalCppImpl.cpp
    src/metal/Mipmaps.cpp
    src/metal/MslSource.cpp
    src/metal/PassChain.cpp
    src/metal/PassTimer.cpp
    src/metal/Program.cpp
    src/metal/RenderTarget.cpp
    src/metal/Shader.cpp
    src/metal/SparseBuffer.cpp
    src/metal/PhysicalPages.cpp
)

mesheditor_library(MeshEditorMesh
    src/volume/Vdb.cpp
    src/volume/VolumeStore.cpp
    src/volume/VolumeConvert.cpp
    src/volume/VolumeEdit.cpp
    src/mesh/Mesh.cpp
    src/mesh/MeshClone.cpp
    src/mesh/MeshCreate.cpp
    src/mesh/NormalDeriveGpu.cpp
    src/mesh/CornerClassificationGpu.cpp
    src/mesh/SelectionUpdateGpu.cpp
    src/mesh/SelectionIndex.cpp
    src/mesh/MeshConnectivityGpu.cpp
    src/mesh/VertexFanBuild.cpp
    src/mesh/MeshClosure.cpp
    src/mesh/RecalculateNormals.cpp
    src/mesh/Unwrap.cpp
    src/mesh/BeautifyFaces.cpp
    src/mesh/EdgeSlide.cpp
    src/mesh/EdgeChains.cpp
    src/mesh/Flatten.cpp
    src/mesh/Unsubdivide.cpp
    src/mesh/Partition.cpp
    src/mesh/Simplify.cpp
    src/mesh/AttributeFields.cpp
    src/mesh/ConvexHull.cpp
    src/mesh/BoundaryLoops.cpp
    src/mesh/SelectedChains.cpp
    src/mesh/Neighborhood.cpp
    src/mesh/Minkowski.cpp
    src/mesh/Region.cpp
    src/mesh/SnapSymmetry.cpp
    src/mesh/EditVisibility.cpp
    src/mesh/ConnectivityEditWork.cpp
    src/mesh/PageFootprint.cpp
    src/mesh/ConnectivityWritePages.cpp
    src/mesh/TopologyReadView.cpp
    src/mesh/TopologyWritePages.cpp
    src/mesh/TopologyOutputHandles.cpp
    src/mesh/ElementWorkSort.cpp
    src/mesh/MeshPipelines.cpp
    src/mesh/ScratchPasses.cpp
    src/mesh/MeshStore.cpp
    src/mesh/MeshStores.cpp
    src/mesh/MeshTopology.cpp
    src/mesh/TopologyOperations.cpp
    src/mesh/PositionOperations.cpp
    src/mesh/SharpnessOperations.cpp
    src/mesh/GeometryRefresh.cpp
    src/mesh/MeshTopologyLayout.cpp
    src/mesh/SpatialFaceWork.cpp
    src/mesh/BooleanWork.cpp
    src/mesh/Primitives.cpp
    src/mesh/Splats.cpp
    src/mesh/VertexWeldGpu.cpp
)

mesheditor_library(MeshEditorOps src/ops/Compile.cpp src/ops/Evaluate.cpp src/ops/TextureGraph.cpp)

mesheditor_library(MeshEditorScene
    src/animation/Clips.cpp
    src/scene/TransformStack.cpp
    src/armature/Armature.cpp
    src/scene/Defaults.cpp
    src/scene/Entity.cpp
    src/scene/ObjectCreation.cpp
    src/scene/RotationUi.cpp
    src/scene/Placed.cpp
    src/scene/SceneGraph.cpp
    src/selection/Selection.cpp
    src/viewport/RenderExtent.cpp
    src/viewport/ViewCamera.cpp
    src/viewport/ViewCameraOps.cpp
)

mesheditor_library(MeshEditorRender
    src/render/AdaptiveSurface.cpp
    src/animation/Evaluate.cpp
    src/animation/Fields.cpp
    src/render/ClusterLod.cpp
    src/render/ClusterLodRepair.cpp
    src/render/SplatLod.cpp
    src/render/GpuBufferOps.cpp
    src/render/MaterialPatterns.cpp
    src/render/Materials.cpp
    src/render/GpuScene.cpp
    src/render/MeshletPatchWork.cpp
    src/render/LodNodeRefit.cpp
    src/render/MeshTopologyRepair.cpp
    src/render/MeshletOwners.cpp
    src/render/MeshletStorage.cpp
    src/render/MeshletBuildGpu.cpp
    src/render/SurfaceQuery.cpp
    src/render/MeshletBoundsRefit.cpp
    src/render/RayTracingScene.cpp
    src/render/Pipelines.cpp
    src/render/RenderStores.cpp
    src/render/RenderTargets.cpp
    src/render/SceneUpdates.cpp
    src/render/Image.cpp
    src/render/Textures.cpp
    src/render/Photometry.cpp
    src/render/ViewportSubmission.cpp
    src/selection/SelectionGpu.cpp
    src/selection/SelectionState.cpp
    src/viewport/SurfaceFrame.cpp
    src/viewport/ViewportRenderGpu.cpp
    src/viewport/SplatRender.cpp
    src/viewport/VolumeRender.cpp
)

mesheditor_library(MeshEditorPhysics
    src/physics/ColliderUpdate.cpp
    src/physics/PhysicsStores.cpp
    src/physics/PhysicsSystem.cpp
    src/physics/RbpBody.cpp
    src/physics/RbpShape.cpp
)

# Collider cooking triggers the same LLVM miscompile during vector growth as RigidBodyPhysics.
set_source_files_properties(src/physics/PhysicsSystem.cpp src/physics/RbpShape.cpp PROPERTIES COMPILE_OPTIONS -O1)

mesheditor_library(MeshEditorAudio
    src/audio/AudioDevice.cpp
    src/audio/AudioClip.cpp
    src/audio/AudioFile.cpp
    src/audio/AudioGraphRender.cpp
    src/audio/AudioOutputConfig.cpp
    src/audio/AudioRender.cpp
    src/audio/ScenePlayback.cpp
    src/audio/AudioStores.cpp
    src/audio/ContactDynamics.cpp
    src/audio/ContactModel.cpp
    src/audio/Fft.cpp
    src/audio/FftAnalysis.cpp
    src/audio/ModalAudio.cpp
    src/audio/ModalModelFile.cpp
    src/audio/ModalSolve.cpp
    src/audio/WorkerStream.cpp
)

mesheditor_library(MeshEditorAssets
    src/assets/MaterialImport.cpp
    src/assets/MeshImport.cpp
    src/audio/RealImpact.cpp
    src/gltf/GltfScene.cpp
    src/gltf/AnimationPointers.cpp
    src/gltf/GltfExport.cpp
    src/gltf/TransformExport.cpp
)

mesheditor_library(MeshEditorEditor
    src/project/Project.cpp
    src/project/ProjectActions.cpp
    src/ProcessEvents.cpp
    src/action/Animation.cpp
    src/action/Audio.cpp
    src/action/Bone.cpp
    src/action/Core.cpp
    src/action/Errors.cpp
    src/action/Io.cpp
    src/usd/SceneExport.cpp
    src/usd/SceneImport.cpp
    src/usd/AnimationImport.cpp
    src/usd/ValueClips.cpp
    src/usd/VolumeLayer.cpp
    src/usd/PhysicsImport.cpp
    src/usd/AudioImport.cpp
    src/project/Sessions.cpp
    src/action/Mesh.cpp
    src/action/Nodes.cpp
    src/action/Object.cpp
    src/action/Physics.cpp
    src/action/Scene.cpp
    src/scene/Collections.cpp
    src/action/Selection.cpp
    src/action/Timeline.cpp
    src/action/View.cpp
    src/animation/Keying.cpp
    src/editor/AudioExcitation.cpp
    src/editor/AudioIntegration.cpp
    src/editor/PosedVertex.cpp
    src/editor/Engine.cpp
    src/editor/Timeline.cpp
    src/object/ObjectOps.cpp
    src/graph/Cook.cpp
    src/graph/PointOperations.cpp
    src/graph/GeometryCache.cpp
    src/graph/Plan.cpp
    src/graph/Subgraph.cpp
    src/graph/BuiltinSubgraphs.cpp
    src/graph/MaterialGraphs.cpp
    src/graph/MeshVolumes.cpp
    src/graph/MaterialImport.cpp
    src/graph/AudioGraphs.cpp
    src/graph/ModelResults.cpp
    src/graph/ItemGraph.cpp
    src/graph/OpNodes.cpp
    src/graph/SceneReferences.cpp
    src/scene/Instance.cpp
    src/snapshot/ArmatureSnapshot.cpp
    src/snapshot/AssetsSnapshot.cpp
    src/snapshot/AudioSnapshot.cpp
    src/snapshot/MeshSnapshot.cpp
    src/snapshot/PhysicsSnapshot.cpp
    src/snapshot/SceneComponentsSnapshot.cpp
    src/snapshot/ViewportSnapshot.cpp
    src/snapshot/SnapshotRoles.cpp
    src/snapshot/Workspace.cpp
    src/VideoRecorder.mm
    src/viewport/MaterialPreview.cpp
    src/viewport/Products.cpp
    src/viewport/Viewport.cpp
    src/viewport/ViewportOps.cpp
)

mesheditor_library(MeshEditorUi
    src/project/HistoryUi.cpp
    src/WorkspaceState.cpp
    src/timeline/TimelineUi.cpp
    src/timeline/ValueClipsUi.cpp
    src/audio/AudioDeviceUi.cpp
    src/audio/AudioUi.cpp
    src/gizmo/TransformGizmo.cpp
    src/physics/PhysicsUi.cpp
    src/graph/NodeEditor.cpp
    src/graph/SceneNodes.cpp
    src/render/SvgResource.cpp
    src/scene/SceneControlsUi.cpp
    src/scene/CollectionUi.cpp
    src/ui/FieldEdit.cpp
    src/ui/InterfaceUi.cpp
    src/ui/ReportsUi.cpp
    src/ui/MacBackend.mm
    src/viewport/ViewportIcons.cpp
    src/viewport/ViewportPresent.cpp
    src/viewport/ViewportUi.cpp
)


mesheditor_library(MeshEditorPlatform
    src/FileDialog.mm
    src/MacPlatform.mm
)

if(MESHEDITOR_PROFILE)
    target_sources(MeshEditorMetal PRIVATE src/Profile.cpp)
endif()

if(MESHEDITOR_SURFACE_AUDIO)
    target_sources(MeshEditorAudio PRIVATE src/audio/surface/SurfaceModel.cpp)
    target_sources(MeshEditorEditor PRIVATE src/audio/surface/SurfaceAudio.cpp)
    target_sources(MeshEditorUi PRIVATE src/audio/surface/SurfaceUi.cpp)
else()
    target_sources(MeshEditorAudio PRIVATE src/audio/SurfaceContactAbsent.cpp)
    target_sources(MeshEditorUi PRIVATE src/audio/SurfaceUiAbsent.cpp)
endif()

mesheditor_library(MeshEditorModels src/ml/Folders.cpp src/ml/Results.cpp src/ml/Scene.cpp src/ml/VoiceIsolation.cpp)
target_link_libraries(MeshEditorModels PRIVATE "-framework AudioToolbox")
if(MESHEDITOR_ML)
    find_package(MLX CONFIG REQUIRED)
    foreach(library llama mtmd espeak-ng whisper ggml)
        find_library(${library}_LIBRARY ${library} REQUIRED)
        target_link_libraries(MeshEditorModels PRIVATE ${${library}_LIBRARY})
    endforeach()
    find_path(LLAMA_INCLUDE_DIR llama.h REQUIRED)
    find_path(WHISPER_INCLUDE_DIR whisper.h REQUIRED)
    target_sources(MeshEditorModels PRIVATE src/ml/AudioModels.cpp src/ml/CameraTurns.cpp src/ml/ClipTokens.cpp src/ml/Compiled.cpp src/ml/Denoise.cpp src/ml/Face.cpp src/ml/Glb.cpp src/ml/ImageMesh.cpp src/ml/ImageSplats.cpp src/ml/Language.cpp src/ml/Mask.cpp src/ml/Models.cpp src/ml/MusicStream.cpp src/ml/Parts.cpp src/ml/Quads.cpp src/ml/Retarget.cpp src/ml/Rig.cpp src/ml/Speech.cpp src/ml/Subject.mm src/ml/VideoMotion.cpp src/ml/VoiceCloning.cpp src/ml/VoiceConversion.cpp src/ml/Voxels.cpp)
    target_sources(mesheditor_image_codecs PRIVATE src/VideoReader.mm)
    target_link_libraries(mesheditor_image_codecs PRIVATE "-framework AVFoundation" "-framework CoreMedia" "-framework CoreVideo" "-framework Foundation" "-framework VideoToolbox")
    target_sources(MeshEditorMetal PRIVATE src/metal/Upscale.cpp)
    target_link_libraries(MeshEditorMetal PRIVATE "-framework MetalFX")
    # MLX's compile needs RTTI for the function it receives, which this file creates.
    set_source_files_properties(src/ml/Compiled.cpp PROPERTIES COMPILE_OPTIONS -frtti)
    target_include_directories(MeshEditorModels SYSTEM PRIVATE ${MLX_INCLUDE_DIRS} ${LLAMA_INCLUDE_DIR} ${WHISPER_INCLUDE_DIR})
    target_link_libraries(MeshEditorModels PRIVATE mlx simdjson::simdjson mesheditor_image_codecs FastFEM::FastFEM icucore "-framework Accelerate" "-framework Vision" "-framework CoreImage" "-framework CoreVideo" "-framework Foundation")
endif()

target_include_directories(MeshEditorMetal SYSTEM PUBLIC lib/metal-cpp)
target_link_libraries(MeshEditorMetal PUBLIC MeshEditorProjectStore mesheditor_support mesheditor_imgui PRIVATE "-framework Metal" "-framework Foundation" "-framework QuartzCore")
target_link_libraries(MeshEditorMesh PUBLIC MeshEditorMetal PRIVATE compression meshoptimizer mesheditor_serialization)
target_link_libraries(MeshEditorOps PUBLIC MeshEditorMesh MeshEditorMaterialX)
target_link_libraries(MeshEditorScene PUBLIC MeshEditorMesh)
target_link_libraries(MeshEditorRender PUBLIC MeshEditorScene PRIVATE MeshEditorMaterialX meshoptimizer mesheditor_image_codecs basisu_transcoder)
target_link_libraries(MeshEditorPhysics PUBLIC MeshEditorScene PRIVATE rbp)
target_include_directories(MeshEditorPhysics PRIVATE ${PROJECT_SOURCE_DIR}/lib/RigidBodyPhysics/tools)
target_link_libraries(MeshEditorAudio PUBLIC MeshEditorScene PRIVATE MeshEditorModels mesheditor_serialization FastFEM::FastFEM "-framework Accelerate" "-framework AudioToolbox" "-framework AudioUnit" "-framework CoreAudio")
target_link_libraries(MeshEditorAssets PUBLIC MeshEditorRender PRIVATE "-framework Accelerate" meshoptimizer MeshEditorAudio fastgltf::fastgltf simdjson::simdjson tinyobjloader tinyply mesheditor_image_codecs)
target_include_directories(MeshEditorAssets SYSTEM PRIVATE lib/tinyobjloader lib/tinyply/source)
target_include_directories(MeshEditorEditor SYSTEM PUBLIC lib/readerwriterqueue)
target_link_libraries(MeshEditorEditor PUBLIC MeshEditorProjectStore mesheditor_serialization MeshEditorAssets MeshEditorPhysics MeshEditorAudio MeshEditorOps MeshEditorUsd PRIVATE MeshEditorModels)
target_link_libraries(MeshEditorEditor PRIVATE "-framework AVFoundation" "-framework CoreMedia" "-framework CoreVideo" "-framework VideoToolbox")
target_link_libraries(MeshEditorPlatform PUBLIC MeshEditorMetal PRIVATE "-framework AppKit" "-framework UniformTypeIdentifiers" "-framework GameController")
target_link_libraries(MeshEditorUi PUBLIC MeshEditorEditor MeshEditorPlatform mesheditor_implot PRIVATE lunasvg)
target_include_directories(MeshEditorUi SYSTEM PUBLIC lib/imspinner)
# Limit recompilation of the full action variant in action/Action.h to these files.
set_source_files_properties(src/project/ProjectActions.cpp src/project/HistoryUi.cpp PROPERTIES COMPILE_DEFINITIONS MESHEDITOR_FULL_ACTION)
set_source_files_properties(src/FileDialog.mm src/MacPlatform.mm src/VideoReader.mm src/VideoRecorder.mm src/ml/Subject.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
set_property(SOURCE src/project/Sessions.cpp APPEND PROPERTY COMPILE_DEFINITIONS RESTORE_SESSION_RETAIN=${RESTORE_SESSION_RETAIN})
