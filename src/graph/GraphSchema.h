#pragma once

#include "TypeList.h"
#include "state/Slot.h"

struct CookCount;
struct TimeCooks;
namespace action::mesh {
struct Delete;
struct Merge;
struct Duplicate;
struct Split;
struct Dissolve;
struct Subdivide;
struct SplitFaces;
struct Simplify;
struct TrisToQuads;
struct Poke;
struct FlipNormals;
struct RecalculateNormals;
struct EdgeSplit;
struct Inset;
struct Solidify;
struct Wireframe;
struct ConvexHull;
struct Bevel;
struct SmoothVertices;
struct ShrinkFatten;
struct Randomize;
struct SpaceEvenly;
struct RelaxEdgeLoops;
struct CurveBetweenSelected;
struct Circularize;
struct MakePlanarFaces;
struct SnapSymmetry;
struct ConnectVertices;
struct Fill;
struct BridgeEdgeLoops;
struct GridFill;
struct EdgeRotate;
struct BeautifyFaces;
struct Unsubdivide;
struct CycleCornerAttribute;
struct SetRadius;
struct SetCurveTangent;
struct ReverseCurves;
struct SubdivideCurve;
} // namespace action::mesh
namespace primitive {
struct Plane;
struct Circle;
struct Cube;
struct IcoSphere;
struct UVSphere;
struct QuadSphere;
struct Torus;
struct Cylinder;
struct Capsule;
struct Points;
struct Curve;
} // namespace primitive
namespace graph {
struct CookChanges;
struct NodeTheme;
struct Source;
struct GeometryCache;
struct CacheLink;
struct CacheReaders;
struct Join;
struct Boolean;
struct StoreNamedAttribute;
struct Capture;
struct DefineShape;
struct SetPosition;
struct TransformElements;
struct ToSphere;
struct PushPull;
struct Shear;
struct Warp;
struct Extrude;
struct Bisect;
struct Bend;
struct VertexSlide;
struct EdgeSlide;
struct Flatten;
struct MarkSharp;
struct Knife;
struct Shade;
struct Minkowski;
struct Project;
struct SubdivisionSurface;
struct LevelSet;
struct ImageToMesh;
struct ImagesToScene;
struct ImageToSplats;
struct ImagesToSplats;
struct MeshToQuads;
struct VolumeBox;
struct MeshToVolume;
struct PointsToVolume;
struct VolumeToMesh;
struct VolumeToPoints;
struct ResampleVolume;
struct SmoothVolume;
struct ClipVolume;
struct ActivateVoxels;
struct DeactivateVoxels;
struct AdvectVolume;
struct OffsetLevelSet;
struct CombineVolumes;
struct DifferentiateVolume;
struct SampleVolume;
struct Skin;
struct Unwrap;
struct MeshToTexture;
struct MeshToParts;
struct SmoothSurface;
struct StoreSelection;
struct Bake;
struct MeshToImage;
struct CurveToPoints;
struct CurveToMesh;
struct PointsToCurves;
struct MeshToPoints;
struct InstanceOnPoints;
struct RealizeInstances;
struct ObjectInfo;
struct GraphNode;
struct NodeInputs;
struct GeometryGraph;
struct GraphNodes;
struct MaterialGraph;
struct AudioGraph;
struct AudioGraphChanges;
struct Tone;
struct Noise;
struct Clip;
struct SeparateStems;
struct ConvertVoice;
struct Distort;
struct IsolateVoice;
struct TransferTimbre;
struct AudioOutput;
struct TextToSpeech;
struct TextToText;
struct SpeechToText;
struct TextToSoundEffect;
struct TextToMusic;
struct TextToMusicStream;
struct HeldResult;
struct ModelResults;
struct MaterialGraphChanges;
struct MaterialProgram;
struct MaterialVolume;
struct Surface;
struct GraphActive;
struct NodeBypassed;
struct GraphChanges;
struct GraphLayout;
struct ItemNode;
struct SubgraphItems;
struct SubgraphNode;
struct SubgraphInterface;
struct Subgraph;
struct GraphPlacements;
struct GraphOwnedMesh;
struct InlineSelection;
struct PublishSelection;
struct AppendedNode;
struct StartParameters;
struct NodeError;
template<typename T> struct Inner;
struct SourceState;
struct NodeResult;
struct NodeTopology;
struct NodeHandle;
struct OperationHandle;
struct SelectionEditing;
struct BooleanPlacement;
struct StagedNode;
struct Op;
struct OpValueBlock;
struct BuiltinSubgraphLiterals;
struct CookPass;
struct PendingSources;
struct CookTime;
struct OccurrenceImages;
struct CookPlan;
struct TimeReads;
struct TexcoordWriters;

// A node's kind is its parameter component's index in this list.
using NodeKinds = TypeList<
    Source, GeometryCache, Join, Boolean, Minkowski,
    primitive::Plane, primitive::Circle, primitive::Cube, primitive::IcoSphere, primitive::UVSphere, primitive::QuadSphere, primitive::Torus, primitive::Cylinder, primitive::Capsule, primitive::Points, primitive::Curve, LevelSet, ImageToMesh, ImagesToScene, ImageToSplats, ImagesToSplats, MeshToQuads,
    VolumeBox, MeshToVolume, PointsToVolume, VolumeToMesh, VolumeToPoints,
    ResampleVolume, SmoothVolume, ClipVolume, ActivateVoxels, DeactivateVoxels, AdvectVolume, OffsetLevelSet, CombineVolumes, DifferentiateVolume, SampleVolume,
    action::mesh::Delete, action::mesh::Merge, Extrude, action::mesh::Duplicate, action::mesh::Split, action::mesh::Dissolve,
    action::mesh::Subdivide, SubdivisionSurface, SmoothSurface, action::mesh::SplitFaces, action::mesh::TrisToQuads, action::mesh::Poke, action::mesh::FlipNormals, action::mesh::EdgeSplit,
    action::mesh::Inset, action::mesh::Solidify, action::mesh::Wireframe, action::mesh::Bevel, action::mesh::SmoothVertices, action::mesh::ShrinkFatten,
    action::mesh::Randomize, action::mesh::SpaceEvenly, action::mesh::RelaxEdgeLoops, action::mesh::CurveBetweenSelected, action::mesh::Circularize,
    action::mesh::MakePlanarFaces, Flatten, ToSphere, PushPull, Shear, Warp, Bend, VertexSlide, EdgeSlide, action::mesh::SnapSymmetry,
    Bisect, Project,
    action::mesh::ConvexHull, action::mesh::Simplify, action::mesh::RecalculateNormals, action::mesh::ConnectVertices, action::mesh::Fill, action::mesh::BridgeEdgeLoops, action::mesh::GridFill,
    action::mesh::EdgeRotate, action::mesh::BeautifyFaces, action::mesh::Unsubdivide, Knife, action::mesh::CycleCornerAttribute, MarkSharp, Shade, TransformElements, Skin, Unwrap, MeshToTexture, MeshToParts,
    StoreNamedAttribute, Capture, StoreSelection, Bake, MeshToImage, SetPosition,
    action::mesh::SetRadius, action::mesh::ReverseCurves, action::mesh::SubdivideCurve, CurveToPoints, CurveToMesh, PointsToCurves, action::mesh::SetCurveTangent, MeshToPoints, InstanceOnPoints, RealizeInstances, ObjectInfo, SubgraphNode, Op, Surface, DefineShape,
    Tone, Noise, Clip, Distort, AudioOutput, TextToSpeech, TextToText, TextToMusic, SpeechToText, TextToSoundEffect, SeparateStems, IsolateVoice, TextToMusicStream, TransferTimbre, ConvertVoice>;
} // namespace graph

using GraphSchema = decltype(state::SchemaOf<state::GraphBase, state::GraphCount>(Concat(graph::NodeKinds{}, TypeList<graph::CookChanges, graph::GraphChanges, graph::CookPass, graph::PendingSources, graph::CookTime, graph::OccurrenceImages, CookCount, TimeCooks, graph::NodeTheme, graph::CacheLink, graph::CacheReaders, graph::GraphNode, graph::NodeInputs, graph::GeometryGraph, graph::GraphNodes, graph::GraphActive, graph::NodeBypassed, graph::GraphLayout, graph::ItemNode, graph::SubgraphItems, graph::SubgraphInterface, graph::Subgraph, graph::GraphPlacements, graph::GraphOwnedMesh, graph::InlineSelection, graph::PublishSelection, graph::AppendedNode, graph::StartParameters, graph::NodeError, graph::Inner<graph::NodeError>, graph::SourceState, graph::NodeResult, graph::Inner<graph::NodeResult>, graph::NodeTopology, graph::Inner<graph::NodeTopology>, graph::NodeHandle, graph::Inner<graph::NodeHandle>, graph::OperationHandle, graph::SelectionEditing, graph::BooleanPlacement, graph::Inner<graph::BooleanPlacement>, graph::StagedNode, graph::CookPlan, graph::TimeReads, graph::TexcoordWriters, graph::OpValueBlock, graph::BuiltinSubgraphLiterals, graph::MaterialGraph, graph::MaterialGraphChanges, graph::MaterialProgram, graph::MaterialVolume, graph::HeldResult, graph::Inner<graph::HeldResult>, graph::ModelResults, graph::AudioGraph, graph::AudioGraphChanges>{})));
template<typename T>
    requires GraphSchema::Has<T>
inline constexpr state::TypeId state::Slot<T> = GraphSchema::Of<T>();
