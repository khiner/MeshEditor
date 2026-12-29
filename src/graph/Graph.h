#pragma once

#include "gpu/SurfaceInputs.h"
#include "graph/InlineSelection.h"
#include "graph/ItemGraph.h"

#include "TypeList.h"
#include "action/Core.h"
#include "action/Mesh.h"
#include "audio/AudioSamples.h"
#include "gpu/Transform.h"
#include "gpu/VolumeEdit.h"
#include "graph/BuiltinSubgraphs.h"
#include "graph/NumericValue.h"
#include "mesh/Minkowski.h"
#include "mesh/PrimitiveType.h"
#include "project/store/Hash.h"
#include "render/Image.h"
#include "scene/Entity.h"

#include <filesystem>

namespace mx {
enum class Type : uint8_t;
} // namespace mx

namespace graph {
struct Source {};
enum class CacheInterpolation : uint8_t { Source,
                                          Linear,
                                          Held };
struct GeometryCache {
    float StartFrame{1}, Speed{1}, SourceOffset{}, SourceTime{};
    CacheInterpolation Interpolation{};
    bool UseSourceTime{};
};
struct Join {};

// Combine closed meshes or coplanar regions in link order in Mesh 1's space.
// Use Space and each source object's world transform for placement except for local Mesh 2 inputs.
struct Boolean {
    BooleanOperation Operation{BooleanOperation::Difference};
    state::Entity Space{state::Null};
};

// Use closed surfaces in graph space or regions on parallel planes with Mesh 2's plane through the origin.
struct Minkowski {
    MinkowskiOperation Operation{MinkowskiOperation::Sum};
};

// Extract the surface of the Value field at Level, with larger values inside, and close it at the sides of the box.
// The voxels stretch to fit the box.
struct LevelSet {
    vec3 Min{-1, -1, -1}, Max{1, 1, 1};
    float VoxelSize{.05f};
    float Level{};
};

struct ImageToMesh {
    uint32_t Seed{};
};

struct ImagesToScene {
    bool Metres{};
};

struct ImageToSplats {
    float FieldOfView{}; // Vertical, or zero for the image's own
};

struct ImagesToSplats {
    float MinimumOpacity{.01f};
};

struct MeshToQuads {
    uint32_t Seed{};
};

enum class VolumeType : uint8_t { Fog,
                                  LevelSet };
// Store Density as the grid `density` at voxels with centers in the box.
struct VolumeBox {
    float Density{1};
    vec3 Min{-1, -1, -1}, Max{1, 1, 1};
    float VoxelSize{};
};
// Store the fog `density` or the level set `surface` inside a closed mesh or the spheres of points.
struct MeshToVolume {
    VolumeType Type{};
    float VoxelSize{}, Density{1}, Falloff{.1f};
};
struct PointsToVolume {
    VolumeType Type{};
    float VoxelSize{}, Density{1}, Falloff{.1f};
};
// An unnamed grid is the volume's first with numbers.
struct VolumeToMesh {
    AttributeName Grid{};
    float Threshold{.1f};
};
enum class ScatterMode : uint8_t { Random,
                                   Grid };
struct VolumeToPoints {
    ScatterMode Mode{};
    AttributeName Grid{};
    float Density{100};
    uint32_t Seed{};
    float Spacing{.1f}, Threshold{.1f}, Radius{.02f};
};
// These nodes edit the grids of their volume. Without a name, they edit every grid that they can.
struct ResampleVolume {
    AttributeName Grid{};
    float VoxelSize{};
};
struct SmoothVolume {
    AttributeName Grid{};
    float Radius{.1f};
};
struct ClipVolume {
    AttributeName Grid{};
    vec3 Min{-1, -1, -1}, Max{1, 1, 1};
    bool Invert{};
};
struct ActivateVoxels {
    AttributeName Grid{};
    uint32_t Voxels{1};
};
struct DeactivateVoxels {
    AttributeName Grid{};
    float Tolerance{};
};
struct AdvectVolume {
    AttributeName Grid{}, Velocity{};
    float Time{.1f};
    uint32_t Steps{1};
};
struct OffsetLevelSet {
    AttributeName Grid{};
    float Distance{.1f};
};
// These nodes read one grid of each volume, or the first that they can without a name.
struct CombineVolumes {
    VolumeCombine Operation{VolumeCombine::Union};
    AttributeName Grid{}, OtherGrid{};
};
struct DifferentiateVolume {
    VolumeDerivative Operation{VolumeDerivative::Gradient};
    AttributeName Grid{}, Name{};
};
struct SampleVolume {
    AttributeName Grid{}, Name{};
    AttributeDomain Domain{AttributeDomain::Vertex};
};

using Generators = TypeList<primitive::Plane, primitive::Circle, primitive::Cube, primitive::IcoSphere, primitive::UVSphere, primitive::QuadSphere, primitive::Torus, primitive::Cylinder, primitive::Capsule, primitive::Points, primitive::Curve>;
template<typename K>
concept Generator = InTypeList<K, Generators>;

struct StoreNamedAttribute {
    AttributeName Name{};
    AttributeDomain Domain{AttributeDomain::Vertex};
};

// Evaluate Value on the input domain and pass the captured field along with the geometry.
struct Capture {
    AttributeDomain Domain{AttributeDomain::Vertex};
};

// Store a Boolean mask on the linked attribute's domain or the inline selection's edit domain.
struct StoreSelection {
    AttributeName Name{};
};

// Sample the UvMap layout at texel centers and extend the nearest triangle by Margin texels, with zero beyond.
struct Bake {
    std::string UvMap{"st"};
    uint32_t Width{1024}, Height{1024};
    uint32_t Margin{16};
};

// Draw the input's faces as seen from the first point of the Camera input, or from a view that fits them.
// Rotation turns the fitted view about the input, and an unturned view looks along -z with y up.
struct MeshToImage {
    uint32_t Width{1024}, Height{1024};
    float Fov{.7f};
    quat Rotation{1, 0, 0, 0};
};

struct DefineShape {
    uint32_t Id{}, Parent{};
    AttributeName Name{};
    float Weight{1};
    bool Remove{};
};

struct SetPosition {
    bool Offset{true};
    uint32_t Shape{};
};

// Apply Delta about Pivot in Frame space to selected vertices or all vertices by default.
// A nonzero Mirror specifies a plane normal for reflection through Pivot before Delta.
struct TransformElements {
    Transform Delta{};
    vec3 Pivot{};
    Affine Frame{};
    vec3 Mirror{};
    bool AlignHandles{};
    uint32_t Shape{};
};

// Frame maps mesh-local positions into the coordinate space for these operations.

// A zero radius uses the mean distance from selected vertices to Center.
struct ToSphere {
    float Factor{1.f};
    vec3 Center{};
    float Radius{0.f};
    Affine Frame{};
};
struct PushPull {
    float Distance{0.1f};
    vec3 Center{};
    Affine Frame{};
};
// Move the selected vertices along Direction by tan(Angle) times their offset from Center along Cross(Direction, Normal).
struct Shear {
    float Angle{0.2f};
    vec3 Center{}, Direction{1, 0, 0}, Normal{0, 0, 1};
    Affine Frame{};
};
// Divide Angle and displacement evenly across Steps about Axis through Center.
// Scale the region normal, each element normal or Offset by OffsetScale.
struct Extrude {
    action::mesh::ExtrudeMode Mode{};
    vec3 Offset{};
    float OffsetScale{};
    bool AlongNormals{true};
    uint32_t Steps{1};
    float Angle{};
    vec3 Axis{0, 0, 1}, Center{};
};
struct Bisect {
    vec3 Point{}, Normal{1, 0, 0};
    bool ClearInner{}, ClearOuter{};
};
struct SubdivisionSurface {
    static constexpr uint32_t Auto = 7;
    uint32_t Levels{Auto}, RenderLevels{Auto};
    bool Limit{true}, EditCage{true}, CacheRules{};
    SubdivisionScheme Scheme{SubdivisionScheme::CatmullClark};
    BoundaryInterpolation Boundary{BoundaryInterpolation::EdgeOnly};
    FaceVaryingInterpolation FaceVarying{FaceVaryingInterpolation::Boundaries};
    TriangleSubdivision Triangles{TriangleSubdivision::CatmullClark};
};
// Add Cuts vertices per edge on patches interpolating shading normals, with creases at flat faces and sharp edges.
// Requires a closed mesh.
struct SmoothSurface {
    uint32_t Cuts{2};
};
// Project along Normal onto the plane through Point and emit one face per outline loop.
struct Project {
    vec3 Point{}, Normal{0, 0, 1};
};
// AutoRange computes Min and Max from the selected vertices after OffsetAngle.
struct Warp {
    float Angle{2 * std::numbers::pi_v<float>}, OffsetAngle{0.f};
    vec3 Center{};
    bool AutoRange{true};
    float Min{-1.f}, Max{1.f};
    quat Orientation{};
    Affine Frame{};
};
// Bend along the rolled X axis of Orientation from Center over Radius units.
// Clamp fixes the start side and rigidly rotates the end side.
struct Bend {
    float Angle{0.78539816f}, Radius{1.f}, OffsetAngle{0.f};
    vec3 Center{};
    bool Clamp{true};
    quat Orientation{};
    Affine Frame{};
};
// Slide along the incident edge nearest Direction.
// Even uses the selected Reference edge length or that of the first selected vertex.
struct VertexSlide {
    float Factor{0.5f};
    vec3 Direction{1, 0, 0};
    uint32_t Reference{InvalidOffset};
    bool Even{false}, Flipped{false}, Clamp{true};
    Affine Frame{};
};
// Slide chains across adjacent faces toward Direction at the selected Reference or first selected vertex.
// Even uses the reference rail length.
struct EdgeSlide {
    float Factor{0.5f};
    vec3 Direction{1, 0, 0};
    uint32_t Reference{InvalidOffset};
    bool Even{false}, Flipped{false}, Clamp{true};
    Affine Frame{};
};
// Flatten face regions and remaining edge components independently in view or local coordinates.
struct Flatten {
    action::mesh::FlattenMethod Method{action::mesh::FlattenMethod::LeastSquares};
    float Factor{1.f};
    vec3 ViewNormal{0, 0, 1};
    bool X{true}, Y{true}, Z{true};
    Affine Frame{};
};

// Sharp sets flat shading on faces, marks edges directly or marks all edges incident to selected vertices.
struct MarkSharp {
    bool Sharp{true};
};

// Split crossing edges at the projected fractional distance in Extent pixels.
// ViewProjection maps Frame space to clip space.
struct Knife {
    vec2 Start{}, End{}, Extent{1, 1};
    mat4 ViewProjection{1.f};
    Affine Frame{};
};

// Smooth shading clears sharp marks unless angle-based shading marks edges above the face normal threshold.
enum class ShadeMode : uint8_t { Flat,
                                 Smooth,
                                 ByAngle };
struct Shade {
    ShadeMode Mode{ShadeMode::Smooth};
    float Angle{std::numbers::pi_v<float> / 6.f};
};

struct Unwrap {
    uint32_t Padding{4};
    float Angle{.78539816f};
};

struct MeshToTexture {
    uint32_t Seed{};
};

// The model joins face groups one pair at a time, and the last Count - 1 joins are skipped.
struct MeshToParts {
    uint32_t Count{8};
};

// HeldResult names the rig, whose joints index the armature of the object's ArmatureModifier.
struct Skin {
    Affine Frame{};
};

// Instances use face-less point records with per-point rotation and scale attributes.
inline constexpr std::string_view InstanceRotation = ".instance.rotation", InstanceScale = ".instance.scale";

using action::mesh::ReverseCurves;
using action::mesh::SetCurveTangent;
using action::mesh::SetRadius;
using action::mesh::SubdivideCurve;
struct CurveToPoints {
    uint32_t Resolution{8};
};
struct CurveToMesh {
    uint32_t Resolution{8}, Sides{8};
};
struct PointsToCurves {
    bool Cyclic{};
};

// A camera is a point with a Vec4 `rotation`, which Instance on Points reads as a rotation, and a Float `fov`, the vertical field of view in radians.
// The camera looks along its local z away from the viewer, with y up.
inline constexpr std::string_view CameraRotation = "rotation", CameraFov = "fov";
struct MeshToPoints {};

struct InstanceOnPoints {
    state::Entity Subgraph{state::Null};
    vec3 Scale{1, 1, 1};
    quat Rotation{1, 0, 0, 0};
};

struct RealizeInstances {};

// Emit the object's mesh in its local space, or nothing for a missing mesh or this graph's own mesh.
struct ObjectInfo {
    state::Entity Object{state::Null};
};

struct Tone {
    float Frequency{220.f};
    float Level{.25f};
};
struct Noise {
    float Level{.1f};
};
struct Clip {
    std::filesystem::path File;
    ClipRange Range;
    bool Loop{false};
    float Level{1.f};
};
struct SeparateStems {
    std::filesystem::path File;
};
struct ConvertVoice {
    std::filesystem::path Speech;
    std::filesystem::path Voice;
};
enum class SpeechVoice : uint8_t { Heart,
                                   Michael,
                                   Emma,
                                   George };
// In the order of ml::SpeechLanguages
enum class SpeechLanguage : uint8_t { English,
                                      German,
                                      Spanish,
                                      French,
                                      Italian,
                                      Polish,
                                      Portuguese };
struct TextToSpeech {
    std::string Text;
    SpeechVoice Voice{};
    std::filesystem::path VoiceClip;
    std::string ClipWords;
    SpeechLanguage Language{};
    uint32_t Seed{};
};
struct TextToMusic {
    std::string Description;
    float Seconds{20.f};
    uint32_t Seed{};
};
struct TextToSoundEffect {
    std::string Description;
    float Seconds{5.f};
    uint32_t Seed{};
};
struct TextToMusicStream {
    std::string Prompt;
    std::filesystem::path File;
    float FileShare{.5f};
    bool Drums{true};
    float PromptGuidance{3.f};
    float DrumGuidance{1.f};
    float Temperature{1.3f};
    uint32_t TopK{40u};
    uint32_t Seed{};
    float Level{1.f};
};
struct TextToText {
    std::string Prompt;
    std::string Context;
    uint32_t Seed{};
};
struct SpeechToText {
    std::filesystem::path File;
};
enum class Pedal : uint8_t { BluesDriver,
                             TubeScreamer,
                             Rat };
struct Distort {
    graph::Pedal Pedal{};
    float Level{1.f};
};
struct IsolateVoice {
    bool HighQuality{false};
    float Mix{1.f};
};
enum class Timbre : uint8_t { Guitar,
                              SopranoSaxophone,
                              Organ,
                              OrganShortDelay,
                              BachOrgan,
                              ResonatorPiano,
                              Singing,
                              Audiobooks,
                              AudiobookSpeaker,
                              ReadSpeech,
                              MixedVoices,
                              Birds,
                              PlumaBirds,
                              DawnChorus,
                              Water,
                              HumpbackWhales,
                              MarineMammals,
                              Magnets,
                              LargeEnsembles };
struct TransferTimbre {
    graph::Timbre Timbre{};
    float Mix{1.f};
    float Variation{1.f};
};
struct AudioOutput {
    float Level{1.f};
};

// Surface inputs follow gltf_pbr in PbrInput order.
// Links replace the material's combined factor and texture at each surface point.
struct Surface {};

template<typename K> inline constexpr auto ObjectInput = nullptr;
template<> inline constexpr auto ObjectInput<ObjectInfo> = &ObjectInfo::Object;
template<> inline constexpr auto ObjectInput<Boolean> = &Boolean::Space;
template<> inline constexpr auto ObjectInput<InstanceOnPoints> = &InstanceOnPoints::Subgraph;

using DataTypes = uint32_t;
constexpr DataTypes TypeBit(DataType type) { return DataTypes(1u << uint32_t(type)); }
inline constexpr DataTypes NumericTypes = TypeBit(DataType::Float) | TypeBit(DataType::Vec2) | TypeBit(DataType::Vec3) | TypeBit(DataType::Vec4) | TypeBit(DataType::Color3) | TypeBit(DataType::Color4) | TypeBit(DataType::Int) | TypeBit(DataType::Bool);
inline constexpr DataTypes MatrixTypes = TypeBit(DataType::Matrix33) | TypeBit(DataType::Matrix44);
inline constexpr DataTypes ResultTypes = TypeBit(DataType::Geometry) | TypeBit(DataType::Instances);

constexpr AttributeType StorageOf(DataType type) {
    switch (type) {
        case DataType::Float: return AttributeType::Float;
        case DataType::Vec2: return AttributeType::Vec2;
        case DataType::Vec3:
        case DataType::Color3: return AttributeType::Vec3;
        case DataType::Vec4:
        case DataType::Color4: return AttributeType::Vec4;
        case DataType::Int: return AttributeType::Int;
        case DataType::Bool: return AttributeType::Bool;
        case DataType::Matrix33:
        case DataType::Matrix44:
        case DataType::Geometry:
        case DataType::Instances:
        case DataType::Image:
        case DataType::Bsdf:
        case DataType::Vdf:
        case DataType::VolumeShader:
        case DataType::Edf:
        case DataType::String:
        case DataType::Audio:
        case DataType::Clip:
        case DataType::Reference: break;
    }
    std::unreachable();
}
constexpr DataType DataTypeOf(AttributeType type) {
    switch (type) {
        case AttributeType::Float: return DataType::Float;
        case AttributeType::Vec2: return DataType::Vec2;
        case AttributeType::Vec3: return DataType::Vec3;
        case AttributeType::Vec4: return DataType::Vec4;
        case AttributeType::Int: return DataType::Int;
        case AttributeType::Bool: return DataType::Bool;
    }
    std::unreachable();
}

// Input port overrides apply only to this subgraph instance.
struct SubgraphNodePort {
    uint16_t PortId{};
    SocketLink Source{};
    std::optional<NumericValue> Value{};
    // An unlinked selection port overrides each reader's inline selection.
    std::optional<InlineSelection> Selection{};
    std::optional<std::string> Text{};
};
// Persist only ports with local state, sorted by ID.
struct SubgraphNode {
    SubgraphId SubgraphId{state::Null};
    std::vector<SubgraphNodePort> Ports;
};
inline state::Entity UserSubgraph(const SubgraphId &id) {
    const auto *entity = std::get_if<state::Entity>(&id);
    return entity ? *entity : state::Null;
}

// Resolve MaterialX declarations from input types and use Output for ambiguous results.
// Literals stores types only, with values in the graph's op value block.
// Index document images by unlinked input name.
struct Op {
    std::string Node;
    std::optional<mx::Type> Output;
    std::map<std::string, mx::Type, std::less<>> Literals;
    std::map<std::string, std::string, std::less<>> Texts;
    std::map<std::string, ImageRead, std::less<>> Images;
    // Multiple readers can use the same animated node graph input. Editing a reader gives it a local value.
    std::map<std::string, SocketLink, std::less<>> Shared;
};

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
    SetRadius, ReverseCurves, SubdivideCurve, CurveToPoints, CurveToMesh, PointsToCurves, SetCurveTangent, MeshToPoints, InstanceOnPoints, RealizeInstances, ObjectInfo, SubgraphNode, Op, Surface, DefineShape,
    Tone, Noise, Clip, Distort, AudioOutput, TextToSpeech, TextToText, TextToMusic, SpeechToText, TextToSoundEffect, SeparateStems, IsolateVoice, TextToMusicStream, TransferTimbre, ConvertVoice>;
// Kinds whose fields are parameters
template<typename K>
concept Parameterized = field::Walkable<K> && !InTypeList<K, TypeList<GeometryCache, Op, SubgraphNode>>;
template<typename F>
concept TextParameter = std::same_as<F, std::string> || std::same_as<F, std::filesystem::path>;
template<typename K>
concept Operated = requires { requires std::is_enum_v<decltype(K::Operation)>; };

enum class SocketDirection : uint8_t { In,
                                       Out };

// A parameter socket names its field by declaration index, and a nested field's member by both indices.
inline constexpr uint8_t NoField = UINT8_MAX;
inline constexpr size_t MaxParameterFields = 16u;
struct Socket {
    DataTypes Types;
    SocketDirection Direction;
    // Varying sockets produce or accept one value per element.
    bool Varies{};
    bool Reads{};
    const char *Name{}; // Null derives the label from socket types
    uint8_t Field{NoField};
    uint8_t Member{NoField};
    bool Multi{}; // Ordered links
    bool Selection{}; // Default to the inline selection
    bool Called{}; // Evaluate the program at each moved vertex
    DataTypes Converts{}; // Types the input takes by conversion
    constexpr bool Carries(uint8_t field, uint8_t member) const { return Field == field && Member == member; }
    bool operator==(const Socket &) const = default;
};

namespace detail {
using enum SocketDirection;
inline constexpr bool Single{false}, Varying{true};

inline constexpr DataTypes Bool{TypeBit(DataType::Bool)}, Int{TypeBit(DataType::Int)}, Float{TypeBit(DataType::Float)}, Vec3{TypeBit(DataType::Vec3)}, Vec4{TypeBit(DataType::Vec4)};
inline constexpr DataTypes Geometry{TypeBit(DataType::Geometry)}, Instances{TypeBit(DataType::Instances)}, Image{TypeBit(DataType::Image)}, String{TypeBit(DataType::String)}, Audio{TypeBit(DataType::Audio)}, Clip{TypeBit(DataType::Clip)};
inline constexpr DataTypes ImageValues = Float | TypeBit(DataType::Vec2) | Vec3 | Vec4 | TypeBit(DataType::Color3) | TypeBit(DataType::Color4);

constexpr Socket Many(Socket socket) {
    socket.Multi = true;
    return socket;
}
inline constexpr Socket SelectionSocket{.Types = Bool, .Direction = In, .Varies = true, .Selection = true};

inline constexpr Socket SourceSockets[]{{Geometry, Out}};
inline constexpr Socket JoinSockets[]{Many({Geometry, In, Single, true}), {Geometry, Out}};
inline constexpr Socket BooleanSockets[]{{Geometry, In, Single, true, "Mesh 1"}, Many({Geometry, In, Single, true, "Mesh 2"}), {Geometry, Out}, {Bool, Out, Varying, false, "Intersection"}, {Bool, Out, Varying, false, "Mesh 2"}};
inline constexpr Socket MinkowskiSockets[]{{Geometry, In, Single, true, "Mesh 1"}, {Geometry, In, Single, true, "Mesh 2"}, {Geometry, Out}};
inline constexpr Socket OperatorSockets[]{{Geometry, In}, SelectionSocket, {Geometry, Out}};
// Each Boolean output marks one set of created elements.
constexpr Socket Created(const char *name) { return {Bool, Out, Varying, false, name}; }
inline constexpr Socket ExtrudeSockets[]{{Geometry, In}, SelectionSocket, {Geometry, Out}, Created("Top"), Created("Side")};
inline constexpr Socket InsetSockets[]{{Geometry, In}, SelectionSocket, {Geometry, Out}, Created("Inner"), Created("Rim")};
inline constexpr Socket CylinderSockets[]{{Geometry, Out}, Created("Top"), Created("Bottom"), Created("Side")};
inline constexpr Socket BevelSockets[]{{Geometry, In}, SelectionSocket, {Geometry, Out}, Created("Vertex Face"), Created("Edge Face"), Created("Outer Edge"), Created("Mid Edge")};
inline constexpr Socket PokeSockets[]{{Geometry, In}, SelectionSocket, {Geometry, Out}, Created("Center")};
inline constexpr Socket CutSockets[]{{Geometry, In}, SelectionSocket, {Geometry, Out}, Created("Cut")};
inline constexpr Socket KnifeSockets[]{{Geometry, In}, {Geometry, Out}, Created("Cut")};
inline constexpr Socket FillSockets[]{{Geometry, In}, SelectionSocket, {Geometry, Out}, Created("Fill")};
inline constexpr Socket HullSockets[]{{Geometry, In}, SelectionSocket, {Geometry, Out}, Created("Hull")};
inline constexpr Socket DuplicateSockets[]{{Geometry, In}, SelectionSocket, {Geometry, Out}, Created("Copies")};
inline constexpr Socket SolidifySockets[]{{Geometry, In}, SelectionSocket, {Geometry, Out}, Created("Shell"), Created("Rim")};
inline constexpr Socket LevelSetSockets[]{{Float, In, Varying, false, "Value"}, {Geometry, Out}};
inline constexpr Socket ImageToMeshSockets[]{{Image, In}, {Geometry, Out}};
inline constexpr Socket ImageToSplatsSockets[]{{Image, In}, {Geometry, Out}, {Geometry, Out, Single, false, "Cameras"}};
inline constexpr Socket SceneSockets[]{Many({Image, In, Single, false, "Images"}), {Geometry, In, Single, true, "Cameras"}, {Geometry, Out}, {Geometry, Out, Single, false, "Cameras"}};
inline constexpr Socket StoreSockets[]{{Geometry, In}, {NumericTypes, In, Varying, false, "Value"}, {Geometry, Out}};
inline constexpr Socket CaptureSockets[]{{Geometry, In}, {NumericTypes, In, Varying, false, "Value"}, {Geometry, Out}, {NumericTypes, Out, Varying, false, "Value"}};
inline constexpr Socket BakeSockets[]{{Geometry, In, Single, true}, {ImageValues, In, Varying, false, "Value"}, {Image, Out}};
inline constexpr Socket MeshToImageSockets[]{{Geometry, In, Single, true, "Mesh"}, {Geometry, In, Single, true, "Camera"}, {ImageValues, In, Varying, false, "Value"}, {Image, Out, Single, false, "Depth"}, {Image, Out, Single, false, "Normal"}, {Image, Out, Single, false, "Value"}};
inline constexpr Socket SetPositionSockets[]{{Geometry, In}, {.Types = Vec3, .Direction = In, .Varies = Varying, .Name = "Position", .Called = true}, SelectionSocket, {Geometry, Out}};
inline constexpr Socket StrandSockets[]{{Geometry, In}, {Int, In, Varying, false, "Group ID"}, {Float, In, Varying, false, "Weight"}, {Geometry, Out}};
inline constexpr Socket PointsSockets[]{{Geometry, In}, {Geometry, Out, Single, false, "Points"}};
inline constexpr Socket WholeSockets[]{{Geometry, In}, {Geometry, Out}};
inline constexpr Socket VolumeSockets[]{{Geometry, Out, Single, false, "Volume"}};
inline constexpr Socket MeshToVolumeSockets[]{{Geometry, In, Single, false, "Mesh"}, {Geometry, Out, Single, false, "Volume"}};
inline constexpr Socket PointsToVolumeSockets[]{{Geometry, In, Single, false, "Points"}, {Geometry, Out, Single, false, "Volume"}};
inline constexpr Socket VolumeToMeshSockets[]{{Geometry, In, Single, false, "Volume"}, {Geometry, Out, Single, false, "Mesh"}};
inline constexpr Socket VolumeToPointsSockets[]{{Geometry, In, Single, false, "Volume"}, {Geometry, Out, Single, false, "Points"}};
inline constexpr Socket EditVolumeSockets[]{{Geometry, In, Single, false, "Volume"}, {Geometry, Out, Single, false, "Volume"}};
inline constexpr Socket CombineVolumesSockets[]{{Geometry, In, Single, false, "Volume 1"}, {Geometry, In, Single, true, "Volume 2"}, {Geometry, Out, Single, false, "Volume"}};
inline constexpr Socket SampleVolumeSockets[]{{Geometry, In}, {Geometry, In, Single, true, "Volume"}, {Vec3, In, Varying, false, "Position"}, {Geometry, Out}};
inline constexpr Socket MeshToTextureSockets[]{{Geometry, In}, {Image, In}, {Geometry, Out}};
inline constexpr Socket InstanceSockets[]{{Geometry, In, Single, false, "Points"}, {Geometry, In, Single, true, "Instance"}, {Instances, Out}};
inline constexpr Socket RealizeSockets[]{{Instances, In, Single, true}, {Geometry, Out}};
// Broadcast a scalar to all color components and copy color components to normals.
inline constexpr DataTypes Color3{Float | Vec3 | TypeBit(DataType::Color3)}, Normal3{Vec3 | TypeBit(DataType::Color3)};
inline constexpr Socket AudioSourceSockets[]{{Audio, Out}};
inline constexpr Socket AudioInput{.Types = Audio | Clip, .Direction = In, .Converts = Clip};
inline constexpr Socket ClipSockets[]{{Clip, Out}};
// In the model's stem order
inline constexpr Socket SeparateSockets[]{{Clip, Out, Single, false, "Drums"}, {Clip, Out, Single, false, "Bass"}, {Clip, Out, Single, false, "Other"}, {Clip, Out, Single, false, "Vocals"}};
inline constexpr Socket AudioEffectSockets[]{AudioInput, {Audio, Out}};
inline constexpr Socket AudioOutputSockets[]{Many(AudioInput)};
inline constexpr Socket StringSockets[]{{String, Out}};
inline constexpr Socket SurfaceSockets[]{
#define SURFACE_INPUT(id, shape, gltf, open, usd, ...) {(std::string_view{usd} == "displacement" ? Float | Vec3 : shape), In, Varying, false, sizeof(gltf) > 1 ? gltf : sizeof(open) > 1 ? open : \
                                                                                                                                                                                           usd},
    SURFACE_INPUTS(SURFACE_INPUT)
#undef SURFACE_INPUT
        {TypeBit(DataType::Bsdf), In, Varying, false, "bsdf"},
    {TypeBit(DataType::Edf), In, Varying, false, "edf"},
    {TypeBit(DataType::VolumeShader), In, Varying, false, "volume"},
};
inline constexpr uint16_t BsdfSocket = std::size(SurfaceSockets) - 3u, EdfSocket = BsdfSocket + 1u, VolumeSocket = EdfSocket + 1u;

} // namespace detail

enum class KindGroup : uint8_t { Sources,
                                 Operators,
                                 Combine,
                                 Attributes,
                                 Math,
                                 Generators,
                                 Instances,
                                 Volumes,
                                 Audio,
                                 Materials };
// Evaluate linked selections on the operator's domain.
struct KindSpec {
    std::span<const Socket> Sockets{detail::OperatorSockets};
    KindGroup Group{KindGroup::Operators};
    Element Natural{Element::Vertex};
    bool Added{true};
    bool Model{false}; // Runs a model MeshEditorML installs
    const char *Help{};
};
template<typename K> inline constexpr KindSpec Kind{};
template<> inline constexpr KindSpec Kind<Source>{.Sockets = detail::SourceSockets, .Group = KindGroup::Sources, .Help = "Emits the mesh's source geometry"};
template<> inline constexpr KindSpec Kind<GeometryCache>{.Sockets = detail::SourceSockets, .Group = KindGroup::Sources, .Help = "Reads animated geometry from an external USD prim"};
template<> inline constexpr KindSpec Kind<Join>{.Sockets = detail::JoinSockets, .Group = KindGroup::Combine, .Help = "Joins every linked geometry into one mesh, in link order"};
template<> inline constexpr KindSpec Kind<Boolean>{.Sockets = detail::BooleanSockets, .Group = KindGroup::Combine, .Help = "Combines Mesh 1 with each Mesh 2 in turn by union, difference, or intersection. The inputs are closed meshes or regions on one plane."};
template<> inline constexpr KindSpec Kind<Minkowski>{.Sockets = detail::MinkowskiSockets, .Group = KindGroup::Combine, .Help = "Sweeps one closed mesh or region by another, dilating or eroding it"};
template<> inline constexpr KindSpec Kind<primitive::Points>{.Sockets = detail::SourceSockets, .Group = KindGroup::Generators, .Help = "Generates a row of particles"};
template<> inline constexpr KindSpec Kind<primitive::Curve>{.Sockets = detail::SourceSockets, .Group = KindGroup::Generators, .Help = "Generates an editable strand"};
template<> inline constexpr KindSpec Kind<primitive::Plane>{.Sockets = detail::SourceSockets, .Group = KindGroup::Generators, .Help = "Generates a grid of quads in the XZ plane, facing +Y"};
template<> inline constexpr KindSpec Kind<primitive::Circle>{.Sockets = detail::SourceSockets, .Group = KindGroup::Generators, .Help = "Generates a circle in the XZ plane, facing +Y"};
template<> inline constexpr KindSpec Kind<primitive::Cube>{.Sockets = detail::SourceSockets, .Group = KindGroup::Generators, .Help = "Generates a box centered on the origin"};
template<> inline constexpr KindSpec Kind<primitive::IcoSphere>{.Sockets = detail::SourceSockets, .Group = KindGroup::Generators, .Help = "Generates a sphere by subdividing an icosahedron"};
template<> inline constexpr KindSpec Kind<primitive::UVSphere>{.Sockets = detail::SourceSockets, .Group = KindGroup::Generators, .Help = "Generates a sphere of slices around the Y axis and stacks along it"};
template<> inline constexpr KindSpec Kind<primitive::QuadSphere>{.Sockets = detail::SourceSockets, .Group = KindGroup::Generators, .Help = "Generates a sphere of quads by mapping a subdivided cube onto it"};
template<> inline constexpr KindSpec Kind<primitive::Torus>{.Sockets = detail::SourceSockets, .Group = KindGroup::Generators, .Help = "Generates a torus around the Y axis"};
template<> inline constexpr KindSpec Kind<primitive::Cylinder>{.Sockets = detail::CylinderSockets, .Group = KindGroup::Generators, .Help = "Generates a cylinder, frustum or cone along the Y axis, centered on the origin"};
template<> inline constexpr KindSpec Kind<primitive::Capsule>{.Sockets = detail::SourceSockets, .Group = KindGroup::Generators, .Help = "Generates a cylinder capped by hemispheres along the Y axis, centered on the origin"};
template<> inline constexpr KindSpec Kind<LevelSet>{.Sockets = detail::LevelSetSockets, .Group = KindGroup::Generators, .Help = "Extracts the surface where a field crosses a level inside a box"};
template<> inline constexpr KindSpec Kind<ImageToMesh>{.Sockets = detail::ImageToMeshSockets, .Group = KindGroup::Generators, .Model = true, .Help = "Makes a mesh of the object an image shows, with a model"};
template<> inline constexpr KindSpec Kind<ImagesToScene>{.Sockets = detail::SceneSockets, .Group = KindGroup::Generators, .Model = true, .Help = "Makes a mesh of the scene in one to eight images, or in one image in metres, and a point at each camera, with a model"};
template<> inline constexpr KindSpec Kind<ImageToSplats>{.Sockets = detail::ImageToSplatsSockets, .Group = KindGroup::Generators, .Model = true, .Help = "Makes a cloud of Gaussian splats of the scene in one image, in metres in front of a camera at the origin, and a point at that camera, with a model"};
template<> inline constexpr KindSpec Kind<ImagesToSplats>{.Sockets = detail::SceneSockets, .Group = KindGroup::Generators, .Model = true, .Help = "Makes a cloud of Gaussian splats of the scene in one to sixteen images, and a point at each camera, with a model"};
template<> inline constexpr KindSpec Kind<MeshToQuads>{.Sockets = detail::WholeSockets, .Model = true, .Help = "Lays quads out over the surface, with a model"};
template<> inline constexpr KindSpec Kind<VolumeBox>{.Sockets = detail::VolumeSockets, .Group = KindGroup::Volumes, .Help = "Fills a box with fog. A linked field gives each voxel its density."};
template<> inline constexpr KindSpec Kind<MeshToVolume>{.Sockets = detail::MeshToVolumeSockets, .Group = KindGroup::Volumes, .Help = "Fills a closed mesh with fog, or stores the distance to its surface as a level set"};
template<> inline constexpr KindSpec Kind<PointsToVolume>{.Sockets = detail::PointsToVolumeSockets, .Group = KindGroup::Volumes, .Help = "Fills the spheres of points with fog, or stores the distance to their surface as a level set"};
template<> inline constexpr KindSpec Kind<VolumeToMesh>{.Sockets = detail::VolumeToMeshSockets, .Group = KindGroup::Volumes, .Help = "Makes the closed surface where a grid crosses the threshold, with one quad for each pair of adjacent voxels on different sides"};
template<> inline constexpr KindSpec Kind<VolumeToPoints>{.Sockets = detail::VolumeToPointsSockets, .Group = KindGroup::Volumes, .Help = "Places points inside a volume, at random by density or on a regular grid"};
template<> inline constexpr KindSpec Kind<ResampleVolume>{.Sockets = detail::EditVolumeSockets, .Group = KindGroup::Volumes, .Help = "Stores grids with another voxel size. Larger voxels hold the mean of the values they cover."};
template<> inline constexpr KindSpec Kind<SmoothVolume>{.Sockets = detail::EditVolumeSockets, .Group = KindGroup::Volumes, .Help = "Averages the values around each voxel, weighted by a Gaussian. A level set's distances are measured again after it."};
template<> inline constexpr KindSpec Kind<ClipVolume>{.Sockets = detail::EditVolumeSockets, .Group = KindGroup::Volumes, .Help = "Removes the part of a volume outside a box, or inside it"};
template<> inline constexpr KindSpec Kind<ActivateVoxels>{.Sockets = detail::EditVolumeSockets, .Group = KindGroup::Volumes, .Help = "Makes the voxels around the active ones active, with the values they have. Fields are evaluated at active voxels only."};
template<> inline constexpr KindSpec Kind<DeactivateVoxels>{.Sockets = detail::EditVolumeSockets, .Group = KindGroup::Volumes, .Help = "Makes the voxels with values close to the background value inactive and gives them that value"};
template<> inline constexpr KindSpec Kind<AdvectVolume>{.Sockets = detail::EditVolumeSockets, .Group = KindGroup::Volumes, .Help = "Moves grids along a velocity grid of the same volume"};
template<> inline constexpr KindSpec Kind<OffsetLevelSet>{.Sockets = detail::EditVolumeSockets, .Group = KindGroup::Volumes, .Help = "Moves the surface of a level set outward or inward"};
template<> inline constexpr KindSpec Kind<CombineVolumes>{.Sockets = detail::CombineVolumesSockets, .Group = KindGroup::Volumes, .Help = "Combines a grid of Volume 1 with a grid of Volume 2 at the voxels of the first. Union, Intersection and Difference need level sets."};
template<> inline constexpr KindSpec Kind<DifferentiateVolume>{.Sockets = detail::EditVolumeSockets, .Group = KindGroup::Volumes, .Help = "Stores a derivative of a grid as a new grid. Gradient needs a grid of numbers, Divergence and Curl need a grid of vectors, and Laplacian takes both."};
template<> inline constexpr KindSpec Kind<SampleVolume>{.Sockets = detail::SampleVolumeSockets, .Group = KindGroup::Volumes, .Help = "Stores the value of a volume's grid at each element's position, or at the Position input, as an attribute"};
template<> inline constexpr KindSpec Kind<action::mesh::Delete>{.Help = "Deletes the selected vertices, edges, or faces"};
template<> inline constexpr KindSpec Kind<action::mesh::Merge>{.Help = "Merges the selected vertices into one, or merges nearby pairs"};
template<> inline constexpr KindSpec Kind<Extrude>{.Sockets = detail::ExtrudeSockets, .Help = "Extrudes the selected elements in steps, rotating about an axis and moving by the offset, joined to the geometry they came from"};
template<> inline constexpr KindSpec Kind<action::mesh::Duplicate>{.Sockets = detail::DuplicateSockets, .Help = "Duplicates the selected faces in place onto copied vertices"};
template<> inline constexpr KindSpec Kind<action::mesh::Split>{.Help = "Disconnects the selected faces from the unselected geometry around them"};
template<> inline constexpr KindSpec Kind<action::mesh::Dissolve>{.Help = "Removes the selected elements and joins the faces around them"};
template<> inline constexpr KindSpec Kind<action::mesh::Subdivide>{.Sockets = detail::CutSockets, .Natural = Element::Edge, .Help = "Cuts the selected edges and splits their faces into smaller faces"};
template<> inline constexpr KindSpec Kind<SubdivisionSurface>{.Sockets = detail::WholeSockets, .Help = "Refines the whole mesh by uniform subdivision, creased by the crease_edge and crease_vert attributes, without the faces the hole attribute marks"};
template<> inline constexpr KindSpec Kind<SmoothSurface>{.Sockets = detail::WholeSockets, .Help = "Refines a closed mesh onto smooth patches through its shading normals, so flat-shaded faces and sharp edges stay creased"};
template<> inline constexpr KindSpec Kind<action::mesh::SplitFaces>{.Natural = Element::Face, .Help = "Splits the selected faces until each part is a triangle, is convex, or is planar within Angle"};
template<> inline constexpr KindSpec Kind<action::mesh::TrisToQuads>{.Natural = Element::Face, .Help = "Joins pairs of selected triangles into quads"};
template<> inline constexpr KindSpec Kind<action::mesh::Poke>{.Sockets = detail::PokeSockets, .Natural = Element::Face, .Help = "Fans each selected face around a new center vertex"};
template<> inline constexpr KindSpec Kind<action::mesh::FlipNormals>{.Natural = Element::Face, .Help = "Reverses the winding and normals of the selected faces"};
template<> inline constexpr KindSpec Kind<action::mesh::EdgeSplit>{.Natural = Element::Edge, .Help = "Splits the mesh along the selected edges, disconnecting the faces on either side"};
template<> inline constexpr KindSpec Kind<action::mesh::Inset>{.Sockets = detail::InsetSockets, .Natural = Element::Face, .Help = "Insets the selected faces, as one region or each face on its own"};
template<> inline constexpr KindSpec Kind<action::mesh::Solidify>{.Sockets = detail::SolidifySockets, .Natural = Element::Face, .Help = "Thickens the selected faces into a shell, with a rim along the region boundary"};
template<> inline constexpr KindSpec Kind<action::mesh::Wireframe>{.Natural = Element::Face, .Help = "Builds solid struts along the edges of the selected faces"};
template<> inline constexpr KindSpec Kind<action::mesh::Bevel>{.Sockets = detail::BevelSockets, .Help = "Bevels the selected edges or vertices"};
template<> inline constexpr KindSpec Kind<action::mesh::SmoothVertices>{.Help = "Moves the selected vertices toward the mean of their edge neighbors"};
template<> inline constexpr KindSpec Kind<action::mesh::ShrinkFatten>{.Help = "Moves the selected vertices along their normals"};
template<> inline constexpr KindSpec Kind<action::mesh::Randomize>{.Help = "Offsets the selected vertices by repeatable random amounts"};
template<> inline constexpr KindSpec Kind<action::mesh::SpaceEvenly>{.Natural = Element::Edge, .Help = "Spaces the vertices of the selected edge chains evenly along them"};
template<> inline constexpr KindSpec Kind<action::mesh::RelaxEdgeLoops>{.Natural = Element::Edge, .Help = "Smooths the selected edge chains, keeping their open endpoints and junctions"};
template<> inline constexpr KindSpec Kind<action::mesh::CurveBetweenSelected>{.Help = "Moves the unselected loop vertices onto a curve through the selected ones"};
template<> inline constexpr KindSpec Kind<action::mesh::Circularize>{.Natural = Element::Edge, .Help = "Fits the selected boundaries and wire chains to circles"};
template<> inline constexpr KindSpec Kind<action::mesh::MakePlanarFaces>{.Natural = Element::Face, .Help = "Flattens the selected faces toward their planes"};
template<> inline constexpr KindSpec Kind<Flatten>{.Help = "Flattens the selected face regions and edge chains onto planes"};
template<> inline constexpr KindSpec Kind<ToSphere>{.Help = "Blends the selected vertices toward a sphere around Center"};
template<> inline constexpr KindSpec Kind<PushPull>{.Help = "Moves the selected vertices toward or away from Center"};
template<> inline constexpr KindSpec Kind<Shear>{.Help = "Shears the selected vertices along Direction"};
template<> inline constexpr KindSpec Kind<Warp>{.Help = "Warps the selected vertices around Center"};
template<> inline constexpr KindSpec Kind<Bend>{.Help = "Bends the selected vertices from Center"};
template<> inline constexpr KindSpec Kind<VertexSlide>{.Help = "Slides each selected vertex along its incident edge nearest Direction"};
template<> inline constexpr KindSpec Kind<EdgeSlide>{.Natural = Element::Edge, .Help = "Slides the selected edge chains along their adjacent faces"};
template<> inline constexpr KindSpec Kind<action::mesh::SnapSymmetry>{.Help = "Snaps the selected vertices to their mirrored partners across an axis plane"};
template<> inline constexpr KindSpec Kind<Bisect>{.Sockets = detail::CutSockets, .Help = "Cuts the mesh along a plane and deletes the vertices beyond it on the cleared sides"};
template<> inline constexpr KindSpec Kind<Project>{.Sockets = detail::WholeSockets, .Help = "Leaves the outline of the mesh seen along a direction, as a region on a plane"};
template<> inline constexpr KindSpec Kind<action::mesh::ConvexHull>{.Sockets = detail::HullSockets, .Help = "Replaces the selection with the convex hull of the selected vertices"};
template<> inline constexpr KindSpec Kind<action::mesh::Simplify>{.Help = "Collapses edges within a tolerance, then toward a triangle ratio"};
template<> inline constexpr KindSpec Kind<action::mesh::RecalculateNormals>{.Natural = Element::Face, .Help = "Makes the selected faces' normals point outside each closed surface they belong to"};
template<> inline constexpr KindSpec Kind<action::mesh::ConnectVertices>{.Sockets = detail::CutSockets, .Help = "Splits faces along chords between their consecutive selected vertices"};
template<> inline constexpr KindSpec Kind<action::mesh::Fill>{.Sockets = detail::FillSockets, .Natural = Element::Edge, .Help = "Creates an edge from two selected vertices, fills the selected loops of at most Sides edges, or forms a face from the selected points"};
template<> inline constexpr KindSpec Kind<action::mesh::BridgeEdgeLoops>{.Sockets = detail::FillSockets, .Natural = Element::Edge, .Help = "Bridges two selected edge loops or chains with a strip of faces"};
template<> inline constexpr KindSpec Kind<action::mesh::GridFill>{.Sockets = detail::FillSockets, .Natural = Element::Edge, .Help = "Fills one selected closed loop with a grid of quads"};
template<> inline constexpr KindSpec Kind<action::mesh::EdgeRotate>{.Natural = Element::Edge, .Help = "Rotates each selected edge between its two faces"};
template<> inline constexpr KindSpec Kind<action::mesh::BeautifyFaces>{.Natural = Element::Face, .Help = "Rearranges the selected triangles into more evenly shaped ones"};
template<> inline constexpr KindSpec Kind<action::mesh::Unsubdivide>{.Help = "Reverses subdivision by removing alternate selected vertices of regular regions"};
template<> inline constexpr KindSpec Kind<Knife>{.Sockets = detail::KnifeSockets, .Help = "Cuts every edge whose projection in a view crosses a screen segment"};
template<> inline constexpr KindSpec Kind<action::mesh::CycleCornerAttribute>{.Natural = Element::Face, .Help = "Shifts or reverses the UVs or colors around the corners of the selected faces"};
template<> inline constexpr KindSpec Kind<MarkSharp>{.Natural = Element::Edge, .Help = "Marks the selected edges sharp or smooth, or shades the selected faces flat or smooth"};
template<> inline constexpr KindSpec Kind<DefineShape>{.Sockets = detail::WholeSockets, .Added = false, .Help = "Adds, changes or removes a blend shape or inbetween on the control mesh"};
template<> inline constexpr KindSpec Kind<Shade>{.Sockets = detail::WholeSockets, .Help = "Shades every face flat, smooth, or smooth with sharp edges where adjacent faces meet at more than Angle"};
template<> inline constexpr KindSpec Kind<Unwrap>{.Sockets = detail::WholeSockets, .Group = KindGroup::Attributes, .Help = "Lays the faces out flat in a unit square, as texture coordinate set 0"};
template<> inline constexpr KindSpec Kind<MeshToTexture>{.Sockets = detail::MeshToTextureSockets, .Group = KindGroup::Attributes, .Model = true, .Help = "Paints the geometry's base color, metallic and roughness as textures from an image of the object, with a model"};
template<> inline constexpr KindSpec Kind<MeshToParts>{.Sockets = detail::WholeSockets, .Group = KindGroup::Attributes, .Model = true, .Help = "Stores each face's part of the object among Count as the Int attribute `part`, with a model"};
template<> inline constexpr KindSpec Kind<Skin>{.Sockets = detail::WholeSockets, .Added = false, .Help = "Copies the joints and weights of a rig's nearest vertex to each vertex"};
template<> inline constexpr KindSpec Kind<TransformElements>{.Help = "Moves, rotates, and scales the selected vertices, all by default, around a pivot, after reflecting them across a mirror plane through it"};
template<> inline constexpr KindSpec Kind<StoreNamedAttribute>{.Sockets = detail::StoreSockets, .Group = KindGroup::Attributes, .Help = "Writes the Value input to the named attribute of the geometry"};
template<> inline constexpr KindSpec Kind<Capture>{.Sockets = detail::CaptureSockets, .Group = KindGroup::Attributes, .Help = "Holds the Value input as the geometry has it here, which the Value output gives to the nodes after it"};
template<> inline constexpr KindSpec Kind<StoreSelection>{.Group = KindGroup::Attributes, .Help = "Writes the selection to the named Boolean attribute of the geometry"};
template<> inline constexpr KindSpec Kind<Bake>{.Sockets = detail::BakeSockets, .Group = KindGroup::Attributes, .Help = "Stores the Value field over the geometry's UV layout in an image"};
template<> inline constexpr KindSpec Kind<MeshToImage>{.Sockets = detail::MeshToImageSockets, .Group = KindGroup::Attributes, .Help = "Draws the mesh from a camera to images of its depth, its normals and the Value field"};
template<> inline constexpr KindSpec Kind<SetPosition>{.Sockets = detail::SetPositionSockets, .Group = KindGroup::Attributes, .Help = "Sets or offsets the selected vertices' positions from a vector attribute"};
template<> inline constexpr KindSpec Kind<SetRadius>{.Help = "Sets the radius of selected points or controls"};
template<> inline constexpr KindSpec Kind<SetCurveTangent>{.Help = "Sets the tangent at each selected Hermite control"};
template<> inline constexpr KindSpec Kind<ReverseCurves>{.Help = "Reverses strands containing selected controls"};
template<> inline constexpr KindSpec Kind<SubdivideCurve>{.Help = "Splits each selected linear or Bezier span at Factor, retaining the shape"};
template<> inline constexpr KindSpec Kind<CurveToPoints>{.Sockets = detail::PointsSockets, .Help = "Samples points along each strand"};
template<> inline constexpr KindSpec Kind<CurveToMesh>{.Sockets = detail::WholeSockets, .Help = "Sweeps a polygon profile along each strand"};
template<> inline constexpr KindSpec Kind<PointsToCurves>{.Sockets = detail::StrandSockets, .Help = "Connects each group of two or more points in ascending weight order. Ties keep their input order."};
template<> inline constexpr KindSpec Kind<MeshToPoints>{.Sockets = detail::PointsSockets, .Group = KindGroup::Instances, .Help = "Emits the input's vertices as points"};
template<> inline constexpr KindSpec Kind<InstanceOnPoints>{.Sockets = detail::InstanceSockets, .Group = KindGroup::Instances, .Help = "Places an instance of the second input at each point of the first"};
template<> inline constexpr KindSpec Kind<RealizeInstances>{.Sockets = detail::RealizeSockets, .Group = KindGroup::Instances, .Help = "Emits a copy of the instance geometry for each instance, placed by its transform"};
template<> inline constexpr KindSpec Kind<ObjectInfo>{.Sockets = detail::SourceSockets, .Group = KindGroup::Sources, .Help = "Emits another object's mesh in that mesh's local space"};
// Subgraphs define the sockets of op and subgraph nodes.
template<> inline constexpr KindSpec Kind<SubgraphNode>{.Sockets = {}, .Help = "Uses a subgraph, whose ports are its inputs and outputs"};
template<> inline constexpr KindSpec Kind<Op>{.Sockets = {}, .Group = KindGroup::Math, .Added = false, .Help = "Evaluates a MaterialX node on its inputs"};
template<> inline constexpr KindSpec Kind<Surface>{.Sockets = detail::SurfaceSockets, .Added = false, .Help = "Computes the material's linked inputs at each surface point, and the material's own values set the rest. Linked values override the corresponding controls."};
template<> inline constexpr KindSpec Kind<Tone>{.Sockets = detail::AudioSourceSockets, .Group = KindGroup::Audio, .Help = "Generates a sine tone"};
template<> inline constexpr KindSpec Kind<Noise>{.Sockets = detail::AudioSourceSockets, .Group = KindGroup::Audio, .Help = "Generates white noise"};
template<> inline constexpr KindSpec Kind<Clip>{.Sockets = detail::ClipSockets, .Group = KindGroup::Audio, .Help = "Trims, loops and scales an audio file or a linked clip"};
template<> inline constexpr KindSpec Kind<SeparateStems>{.Sockets = detail::SeparateSockets, .Group = KindGroup::Audio, .Model = true, .Help = "Separates a clip into drums, bass, other and vocals, with a model"};
template<> inline constexpr KindSpec Kind<ConvertVoice>{.Sockets = detail::ClipSockets, .Group = KindGroup::Audio, .Model = true, .Help = "Speaks a clip's words in the voice of another clip, with a model"};
template<> inline constexpr KindSpec Kind<TextToSpeech>{.Sockets = detail::ClipSockets, .Group = KindGroup::Audio, .Model = true, .Help = "Speaks a text, with a model"};
template<> inline constexpr KindSpec Kind<TextToMusic>{.Sockets = detail::ClipSockets, .Group = KindGroup::Audio, .Model = true, .Help = "Makes music for a description, with a model"};
template<> inline constexpr KindSpec Kind<TextToSoundEffect>{.Sockets = detail::ClipSockets, .Group = KindGroup::Audio, .Model = true, .Help = "Makes a sound effect for a description, with a model"};
template<> inline constexpr KindSpec Kind<TextToMusicStream>{.Sockets = detail::AudioSourceSockets, .Group = KindGroup::Audio, .Model = true, .Help = "Plays endless music that follows its prompt as it changes, with a model"};
template<> inline constexpr KindSpec Kind<TextToText>{.Sockets = detail::StringSockets, .Group = KindGroup::Audio, .Model = true, .Help = "Answers a prompt, followed by a context, with a language model"};
template<> inline constexpr KindSpec Kind<SpeechToText>{.Sockets = detail::StringSockets, .Group = KindGroup::Audio, .Model = true, .Help = "Transcribes the words spoken in a clip, with a model"};
template<> inline constexpr KindSpec Kind<Distort>{.Sockets = detail::AudioEffectSockets, .Group = KindGroup::Audio, .Model = true, .Help = "Runs its input through a model of an overdrive pedal"};
template<> inline constexpr KindSpec Kind<IsolateVoice>{.Sockets = detail::AudioEffectSockets, .Group = KindGroup::Audio, .Help = "Isolates the voice in its input, with the system's sound isolation"};
template<> inline constexpr KindSpec Kind<TransferTimbre>{.Sockets = detail::AudioEffectSockets, .Group = KindGroup::Audio, .Model = true, .Help = "Plays its input in the timbre of an instrument, a voice or a place, with a model"};
template<> inline constexpr KindSpec Kind<AudioOutput>{.Sockets = detail::AudioOutputSockets, .Group = KindGroup::Audio, .Added = false, .Help = "Plays the sum of its inputs through the output device"};
inline constexpr auto KindSpecs = []<typename... Ks>(TypeList<Ks...>) { return std::array{Kind<Ks>...}; }(NodeKinds{});

namespace detail {
template<typename F> constexpr DataTypes TypesOf() {
    if constexpr (std::same_as<F, float>) return Float;
    else if constexpr (std::same_as<F, uint32_t>) return Int;
    else if constexpr (std::same_as<F, bool>) return Bool;
    else if constexpr (std::same_as<F, vec3>) return Vec3;
    else if constexpr (std::same_as<F, quat>) return Vec4;
    else return 0u;
}

template<typename T, size_t J> inline constexpr auto MemberLabel = field::Label<T, J>;
template<> inline constexpr auto MemberLabel<Transform, 0> = field::fixed_string{"Position"};
template<> inline constexpr auto MemberLabel<Transform, 1> = field::fixed_string{"Rotation"};
template<> inline constexpr auto MemberLabel<Transform, 2> = field::fixed_string{"Scale"};

template<size_t A, size_t B> consteval auto Spaced(field::fixed_string<A> a, field::fixed_string<B> b) {
    field::fixed_string<A + B> out{};
    for (size_t i = 0u; i + 1u < A; ++i) out.Chars[i] = a.Chars[i];
    out.Chars[A - 1u] = ' ';
    for (size_t i = 0u; i + 1u < B; ++i) out.Chars[A + i] = b.Chars[i];
    return out;
}
template<typename K, size_t I, typename F, size_t J> inline constexpr auto NestedLabel = Spaced(field::Label<K, I>, MemberLabel<F, J>);

template<typename K> inline constexpr field::Table<K, DataTypes> PerElement{};
template<> inline constexpr field::Table<Extrude, DataTypes> PerElement<Extrude>{
    {&Extrude::Offset, Vec3},
    {&Extrude::OffsetScale, Float},
};
template<> inline constexpr field::Table<action::mesh::Bevel, DataTypes> PerElement<action::mesh::Bevel>{{&action::mesh::Bevel::Width, Float}};
template<> inline constexpr field::Table<action::mesh::Poke, DataTypes> PerElement<action::mesh::Poke>{{&action::mesh::Poke::Offset, Float}};
template<> inline constexpr field::Table<action::mesh::Solidify, DataTypes> PerElement<action::mesh::Solidify>{{&action::mesh::Solidify::Thickness, Float}};
template<> inline constexpr field::Table<action::mesh::Wireframe, DataTypes> PerElement<action::mesh::Wireframe>{{&action::mesh::Wireframe::Thickness, Float}};
template<> inline constexpr field::Table<action::mesh::Inset, DataTypes> PerElement<action::mesh::Inset>{
    {&action::mesh::Inset::Thickness, Float},
    {&action::mesh::Inset::Depth, Float},
};
template<> inline constexpr field::Table<action::mesh::ShrinkFatten, DataTypes> PerElement<action::mesh::ShrinkFatten>{{&action::mesh::ShrinkFatten::Distance, Float}};
template<> inline constexpr field::Table<action::mesh::SmoothVertices, DataTypes> PerElement<action::mesh::SmoothVertices>{{&action::mesh::SmoothVertices::Factor, Float}};
template<> inline constexpr field::Table<action::mesh::Randomize, DataTypes> PerElement<action::mesh::Randomize>{{&action::mesh::Randomize::Amount, Float}};
// Position edits can evaluate varying inputs directly at moved vertices.
template<typename K>
concept EditsPositions = InTypeList<K, TypeList<SetPosition, TransformElements, ToSphere, PushPull, Shear, Warp, Bend, VertexSlide, EdgeSlide, Flatten, action::mesh::SmoothVertices, action::mesh::ShrinkFatten, action::mesh::Randomize, action::mesh::SpaceEvenly, action::mesh::RelaxEdgeLoops, action::mesh::CurveBetweenSelected, action::mesh::Circularize, action::mesh::MakePlanarFaces, action::mesh::SnapSymmetry>>;
template<> inline constexpr field::Table<VolumeBox, DataTypes> PerElement<VolumeBox>{{&VolumeBox::Density, Float}};
template<> inline constexpr field::Table<InstanceOnPoints, DataTypes> PerElement<InstanceOnPoints>{
    {&InstanceOnPoints::Scale, Vec3},
    {&InstanceOnPoints::Rotation, Vec4},
};

template<typename K> inline constexpr auto KindSocketTable = [] {
    constexpr auto fixed = Kind<K>.Sockets;
    std::array<Socket, fixed.size() + MaxParameterFields> all{};
    size_t n = 0u;
    for (const auto &socket : fixed) {
        if (socket.Direction == In) all[n++] = socket;
    }
    if constexpr (Parameterized<K>) {
        field::ForEachIndex<K>([&]<size_t I> {
            using F = field::At<K, I>::Field;
            constexpr auto types = std::same_as<F, std::string> ? String : TypesOf<F>();
            if constexpr (std::same_as<F, std::filesystem::path>) {
                all[n++] = {.Types = Clip | String, .Direction = In, .Name = field::Label<K, I>.c_str(), .Field = uint8_t(I), .Converts = String};
            } else if constexpr (types != 0u) {
                constexpr auto per_element = PerElement<K>.ByIndex[I];
                all[n++] = {.Types = per_element ? per_element : types, .Direction = In, .Varies = per_element != 0, .Name = field::Label<K, I>.c_str(), .Field = uint8_t(I), .Called = per_element != 0 && EditsPositions<K>};
            } else if constexpr (field::Walkable<F>) {
                field::ForEachIndex<F>([&]<size_t J> {
                    constexpr auto nested_types = TypesOf<typename field::At<F, J>::Field>();
                    if constexpr (nested_types != 0u) all[n++] = {nested_types, In, Single, false, NestedLabel<K, I, F, J>.c_str(), uint8_t(I), uint8_t(J)};
                });
            }
        });
    }
    for (const auto &socket : fixed) {
        if (socket.Direction == Out) all[n++] = socket;
    }
    return std::pair{all, n};
}();

template<typename K> constexpr std::span<const Socket> SocketsOf() { return std::span{KindSocketTable<K>.first}.first(KindSocketTable<K>.second); }
template<typename... Ks> constexpr auto PerKind(TypeList<Ks...>, auto &&value) {
    return std::array<uint16_t, sizeof...(Ks)>{uint16_t(value.template operator()<Ks>())...};
}
} // namespace detail

inline constexpr auto SocketCount = detail::PerKind(NodeKinds{}, []<typename K> { return detail::SocketsOf<K>().size(); });
inline constexpr auto InputCount = detail::PerKind(NodeKinds{}, []<typename K> {
    return std::ranges::count(detail::SocketsOf<K>(), SocketDirection::In, &Socket::Direction);
});
inline constexpr auto GeneratorKind = detail::PerKind(NodeKinds{}, []<typename K> { return Generator<K>; });
// Kinds that change only vertex positions.
inline constexpr auto PositionKind = detail::PerKind(NodeKinds{}, []<typename K> { return detail::EditsPositions<K>; });

inline constexpr uint16_t KindCount = uint16_t(SocketCount.size());
inline constexpr size_t MaxInputs = std::ranges::max(InputCount);

inline constexpr uint16_t NoSocket = UINT16_MAX;
inline constexpr auto MultiInput = detail::PerKind(NodeKinds{}, []<typename K> {
    constexpr auto sockets = detail::SocketsOf<K>();
    static_assert(std::ranges::count(sockets, true, &Socket::Multi) <= 1, "A node kind has at most one multi-input socket");
    const auto found = std::ranges::find(sockets, true, &Socket::Multi);
    return found == sockets.end() ? NoSocket : uint16_t(found - sockets.begin());
});
// Reserve one slot per input and append extra links in order after these slots.
constexpr uint16_t FieldOutput(uint16_t kind, uint32_t i = 0u) { return uint16_t(InputCount[kind] + 1u + i); }
constexpr uint16_t SlotSocket(uint16_t kind, uint16_t slot) { return MultiInput[kind] != NoSocket && slot >= InputCount[kind] ? MultiInput[kind] : slot; }
constexpr uint16_t SlotOf(uint16_t kind, uint16_t socket, uint16_t index) { return index == 0u ? socket : uint16_t(InputCount[kind] + index - 1u); }
constexpr uint16_t NextMultiSlot(uint16_t kind, uint16_t slot) { return slot < InputCount[kind] ? InputCount[kind] : uint16_t(slot + 1u); }

// Each kind's sockets start at SocketFirst[kind] in Sockets, inputs first.
inline constexpr auto SocketFirst = [] {
    std::array<uint16_t, KindCount + 1u> first{};
    for (uint16_t k = 0u; k < KindCount; ++k) first[k + 1u] = first[k] + SocketCount[k];
    return first;
}();

inline constexpr auto Sockets = []<typename... Ks>(TypeList<Ks...>) {
    std::array<Socket, SocketFirst.back()> all{};
    auto *it = all.begin();
    ((it = std::ranges::copy(detail::SocketsOf<Ks>(), it).out), ...);
    return all;
}(NodeKinds{});

constexpr std::span<const Socket> KindSockets(uint16_t kind) { return std::span{Sockets}.subspan(SocketFirst[kind], SocketCount[kind]); }

template<typename P, size_t I, size_t J> inline constexpr auto NestedSpec = [] {
    auto spec = Spec<typename field::At<P, I>::Field, J>;
    if (!spec.Bounded()) {
        spec.Min = Spec<P, I>.Min;
        spec.Max = Spec<P, I>.Max;
    }
    if (!spec.Help) spec.Help = Spec<P, I>.Help;
    return spec;
}();
// Visit (value, spec) and inherit missing bounds or help from the enclosing field.
constexpr void VisitSocketParameter(auto &parameters, Socket socket, auto &&visit) {
    using P = std::remove_cvref_t<decltype(parameters)>;
    if constexpr (field::Walkable<P>) {
        field::ForEach(parameters, [&]<size_t I>(auto &member, std::integral_constant<size_t, I>) {
            if (socket.Field != I) return;
            using F = std::remove_cvref_t<decltype(member)>;
            if constexpr (detail::TypesOf<F>() != 0u) {
                if (socket.Member == NoField) visit(member, Spec<P, I>);
            } else if constexpr (field::Walkable<F>) {
                field::ForEach(member, [&]<size_t J>(auto &nested, std::integral_constant<size_t, J>) {
                    if constexpr (detail::TypesOf<std::remove_cvref_t<decltype(nested)>>() != 0u) {
                        if (socket.Member == J) visit(nested, NestedSpec<P, I, J>);
                    }
                });
            }
        });
    }
}
// Interpret unsigned fields as signed MaterialX integers and clamp to the field range.
void AssignSocketParameter(auto &parameters, Socket socket, const AttributeValue &words) {
    VisitSocketParameter(parameters, socket, [&]<typename F>(F &value, const FieldSpec &spec) {
        if constexpr (std::same_as<F, uint32_t>) {
            value = F(std::clamp<int64_t>(std::bit_cast<int32_t>(words[0]), action::LowerBound<F>(spec), action::UpperBound<F>(spec)));
        } else {
            std::memcpy(&value, words.data(), sizeof(value));
            if constexpr (action::ScalarField<F> || action::VectorField<F>) value = action::ClampField(value, spec);
        }
    });
}

constexpr std::pair<uint16_t, uint16_t> ParameterRange(uint16_t kind) {
    return {uint16_t(std::ranges::count(KindSockets(kind).first(InputCount[kind]), NoField, &Socket::Field)), InputCount[kind]};
}

// Group uniform parameters in a tray only when there are several.
constexpr bool InTray(uint16_t kind, uint16_t socket) {
    const auto sockets = KindSockets(kind).first(InputCount[kind]);
    const auto setting = [](Socket s) { return s.Field != NoField && !s.Varies && (s.Types & NumericTypes); };
    return socket < sockets.size() && setting(sockets[socket]) && std::ranges::count_if(sockets, setting) > 1;
}

template<typename K> inline constexpr uint16_t KindOf = []<typename... Ks>(TypeList<Ks...>) {
    uint16_t index = 0u, found = KindCount;
    ((found = std::same_as<K, Ks> ? index : found, ++index), ...);
    return found;
}(NodeKinds{});
template<auto M, auto... Nested> inline constexpr uint16_t ParameterSocket = [] {
    constexpr uint8_t member = [] { if constexpr (sizeof...(Nested) == 0u) return NoField; else return uint8_t(field::IndexOf<Nested...[0]>); }();
    constexpr auto sockets = KindSockets(KindOf<field::Owner<M>>);
    constexpr auto socket = uint16_t(std::ranges::find_if(sockets, [](Socket s) { return s.Carries(uint8_t(field::IndexOf<M>), member); }) - sockets.begin());
    static_assert(socket < sockets.size(), "The field is not a parameter socket of its node kind");
    return socket;
}();

struct HandleSpec {
    uint16_t Kind;
    const char *Label;
    uint64_t Fields;
    bool Reads(Socket socket) const { return socket.Field < 64 && (Fields & (uint64_t{1} << socket.Field)); }
};
template<auto... Members> inline constexpr uint64_t HandleFields = ((uint64_t{1} << field::IndexOf<Members>) | ...);
// Indexed by HandleParameter.
inline constexpr std::array HandleSpecs{
    HandleSpec{KindOf<TransformElements>, "Transform", HandleFields<&TransformElements::Delta>},
    HandleSpec{KindOf<Extrude>, "Offset", HandleFields<&Extrude::Offset, &Extrude::OffsetScale, &Extrude::AlongNormals>},
    HandleSpec{KindOf<Extrude>, "Offset Scale", HandleFields<&Extrude::OffsetScale>},
    HandleSpec{KindOf<action::mesh::Bevel>, "Width", HandleFields<&action::mesh::Bevel::Width>},
    HandleSpec{KindOf<action::mesh::Inset>, "Thickness", HandleFields<&action::mesh::Inset::Thickness>},
    HandleSpec{KindOf<action::mesh::Inset>, "Depth", HandleFields<&action::mesh::Inset::Depth>},
};

// Require a common type and support for variation on varying connections.
// Inside subgraphs, selection ports can link only to selection inputs because each reader supplies its own default.
constexpr bool Links(Socket from, Socket to) { return (from.Types & to.Types) && (!from.Varies || to.Varies) && (!from.Selection || to.Selection); }

void VisitKind(uint16_t kind, auto &&f) {
    [&]<typename... Ks>(TypeList<Ks...>) {
        uint16_t index = 0u;
        (void)((index++ == kind && (f.template operator()<Ks>(), true)) || ...);
    }(NodeKinds{});
}

// Evaluate the occurrence at `path` and report whether it supports a handle.
bool PrepareOperationHandle(state::Registry &, state::Entity mesh_entity, std::span<const state::Entity> path, state::Entity node);
// Return a new record containing the input geometry for this occurrence.
uint32_t SelectionInput(state::Registry &, state::Entity mesh_entity, std::span<const state::Entity> path, state::Entity node, uint16_t slot);
// Return the nodes of the mesh's plan that edits appended.
std::vector<state::Entity> AppendedNodes(const state::Registry &, state::Entity mesh_entity);
// Return the listed vertices that a node's input geometry has and its output lacks at the current frame.
std::vector<uint32_t> RemovedVertices(state::Registry &, state::Entity mesh_entity, std::span<const state::Entity> nodes, std::span<const uint32_t> vertices);
// Return whether the faces or vertex count of a generator differ from those of its start parameters.
bool TopologyEdited(const state::Registry &, state::Entity generator);
void SetMeshSelection(state::Registry &, state::Entity mesh, const InlineSelection *);
Element NaturalDomainOf(const state::Registry &, state::Entity node);

void ForEachKind(auto &&f) {
    [&]<typename... Ks>(TypeList<Ks...>) { (f.template operator()<Ks>(), ...); }(NodeKinds{});
}

inline constexpr uint32_t NoNode = UINT32_MAX;

// NoNode denotes a top-level parent.
// Resolve built-in node IDs in the built-in registry.
struct NodeRecord {
    state::Entity Entity;
    uint16_t Kind;
    uint32_t Parent{NoNode};
    bool InBuiltinSubgraph{};
    bool operator==(const NodeRecord &) const = default;
};

// Next follows authoring order within the mesh or subgraph identified by Graph.
struct GraphNode {
    state::Entity Graph{state::Null};
    state::Entity Next{state::Null};
    uint16_t Kind{};
};
// List enclosing subgraph nodes outermost first, followed by the node itself.
using NodePath = std::vector<state::Entity>;

// Inherit types and selection behavior from the exposed socket.
// Only output ports have internal sources and inputs without defaults use the exposed socket's unlinked value.
struct SubgraphPort {
    uint16_t Id{};
    std::string Name;
    DataTypes Types{};
    bool Selection{};
    SocketDirection Direction{SocketDirection::In};
    PortBinding Binding;
    std::optional<NumericValue> Default;
    SocketLink &Source() { return std::get<SocketLink>(Binding); }
    const SocketLink &Source() const { return std::get<SocketLink>(Binding); }
};
inline bool ReadsDefault(const SubgraphPort &port) { return port.Direction == SocketDirection::In && (port.Types & NumericTypes) && !port.Selection; }
inline bool ReadsText(const SubgraphPort &port) { return port.Direction == SocketDirection::In && port.Types == TypeBit(DataType::String); }
struct SubgraphInterface {
    uint32_t NextId{};
    std::vector<SubgraphPort> Ports;
};
// Persist authoring order on the mesh, subgraph or material entity.
struct GraphNodes {
    state::Entity First{state::Null}, Last{state::Null};
    bool operator==(const GraphNodes &) const = default;
};
// Store geometry and material nodes in GraphNodes and scene and document items in SubgraphItems.
struct Subgraph {};
// A material graph requires exactly one Surface node.
struct MaterialGraph {};
struct AudioGraph {};
// A project asset, or the name of the last result if it failed. A name holds the hash of the inputs.
struct HeldResult {
    std::filesystem::path Path;
    std::string Failed;
    bool operator==(const HeldResult &) const = default;
};
struct SubgraphRef {
    const state::Registry *Registry{};
    state::Entity Entity{state::Null};
};
// Share one built-in registry per session.
const state::Registry &BuiltinSubgraphRegistry();
SubgraphRef BuiltinSubgraph(BuiltinSubgraphId);
SubgraphRef SubgraphOf(const state::Registry &, state::Entity node);
// Use the built-in registry for the remainder of a path after entering a built-in subgraph.
const state::Registry &RegistryAt(const state::Registry &, std::span<const state::Entity> path);
// The path before its first built-in subgraph, whose nodes are entities of another registry
std::span<const state::Entity> DocumentPath(const state::Registry &, std::span<const state::Entity> path);
state::Entity FirstNode(const state::Registry &, state::Entity graph);
std::vector<state::Entity> NodesOf(const state::Registry &, state::Entity graph);
// Include direct matches and nested uses.
bool Uses(const state::Registry &, state::Entity graph, state::Entity subgraph);
bool TakesOnlyOps(const state::Registry &, state::Entity graph);
bool HoldsOnlyOps(SubgraphRef);
// Return transitive (subgraph, mesh) pairs in subgraph order.
std::vector<std::pair<state::Entity, state::Entity>> SubgraphUses(const state::Registry &);
// Return the mesh itself or all meshes that use the subgraph.
std::vector<state::Entity> MeshesUsing(const state::Registry &, std::span<const std::pair<state::Entity, state::Entity>> uses, state::Entity graph);
std::vector<state::Entity> MeshesUsing(const state::Registry &, state::Entity graph);
// Return the listed meshes and those that read them through Object Info nodes, also through other readers, in ascending order.
std::vector<state::Entity> WithReaders(const state::Registry &, std::vector<state::Entity> meshes);
const SubgraphNodePort *NodePortOf(const state::Registry &, state::Entity node, uint16_t port);
std::string SubgraphNodeName(const state::Registry &, state::Entity node);
void AddToGraph(state::Registry &, state::Entity graph, NodeRecord, std::vector<SocketLink> links);
void OrderGraph(state::Registry &, state::Entity graph, std::span<const state::Entity> nodes);
// A new empty user subgraph with a unique name.
state::Entity CreateSubgraph(state::Registry &, std::string_view name);
state::Entity CreateSubgraphNode(state::Registry &, state::Entity graph, SubgraphId);
bool IsNodeGraph(const state::Registry &, state::Entity);
state::Entity SurfaceNodeOf(const state::Registry &, state::Entity material);
struct NodeCopies {
    std::vector<std::pair<state::Entity, state::Entity>> Items;
    state::Entity operator()(state::Entity source) const;
};
using LinkMap = std::function<SocketLink(SocketLink)>;
// Copy components except graph position and input links.
// Redirect port links to copies and use `link` for external targets.
NodeCopies CopyNodes(state::Registry &, const state::Registry &from, std::span<const state::Entity> originals, const LinkMap &link);
// Redirect input links to copies and map external targets through `link`.
std::vector<SocketLink> CopiedInputs(const state::Registry &from, state::Entity node, const NodeCopies &, const LinkMap &link);
// Append copies in authoring order and include their op literals in the value layout.
NodeCopies CopyInto(state::Registry &, state::Entity graph, const state::Registry &from, std::span<const state::Entity> originals, const LinkMap &link);
// In every use of the copies' graph
void CopyHeldResults(state::Registry &, const NodeCopies &);
void DropHeldResults(state::Registry &, const std::function<bool(state::Entity)> &matches);
// Rewrite cached occurrences, model results and their requests, record tips and display paths across all meshes from the first document node that matches.
void RewritePaths(state::Registry &, const std::function<bool(state::Entity)> &matches, const std::function<void(NodePath &, NodePath::iterator)> &rewrite_at);

struct SocketEdit {
    state::Entity Node;
    uint16_t Socket;
    SocketLink Source;
};
// Resolve links to the producing socket and occurrence.
// Unlinked numeric ports supply constants, unlinked string ports the subgraph node's own text, and selection overrides identify their subgraph node and port.
struct ResolvedSocket {
    NodePath Path;
    const state::Registry *Registry{};
    SocketLink Source;
    std::optional<NumericValue> Constant;
    std::optional<std::string> Text;
    state::Entity SelectionUse{state::Null};
    uint16_t SelectionPort{};
    bool Cycle{};
    // Identify the subgraph occurrence and port supplying Constant.
    state::Entity ValueUse{state::Null};
    uint16_t ValuePort{};
};
state::Entity GraphOf(const state::Registry &, state::Entity node);
const SubgraphPort *PortOf(const state::Registry &, state::Entity use, uint16_t port);
const SubgraphInterface *InterfaceOf(const state::Registry &, state::Entity use);
// Outward sockets expose resolved sources and inward sockets accept any value.
// Validate links against downstream inputs and treat internal input ports as scalar sources.
Socket PortSocket(const state::Registry &, state::Entity use, const SubgraphPort &, SocketDirection facing);
Socket SocketOf(const state::Registry &, state::Entity node, uint16_t socket);
// Use fixed sockets for ordinary nodes and uniform subgraph outputs for op nodes.
std::span<const Socket> SocketsOf(const state::Registry &, state::Entity node);
std::optional<uint16_t> GeometryInput(const state::Registry &, state::Entity node);
uint16_t InputCountOf(const state::Registry &, state::Entity node);
// Map extra slots to the multi-input socket and subgraph slots to port IDs.
uint16_t SlotSocketOf(const state::Registry &, state::Entity node, uint16_t slot);
// Visit a snapshot of links as `f(slot, link)` to allow input changes during traversal.
// Use port IDs for subgraph nodes.
void ForEachInput(const state::Registry &, state::Entity node, const std::function<void(uint16_t slot, SocketLink)> &f);
// Visit input links as `f(node, slot, link)` before subgraph output sources.
void ForEachGraphInput(const state::Registry &, state::Entity graph, const std::function<void(state::Entity node, uint16_t slot, SocketLink)> &f);
SocketLink InputOf(const state::Registry &, state::Entity node, uint16_t slot);
// A null link in a multi-input socket's slot removes that link from the socket's list.
void SetInput(state::Registry &, state::Entity node, uint16_t slot, SocketLink);
// Insert at `index` or append, moving any existing link from the same source.
void InsertInput(state::Registry &, state::Entity node, SocketLink, uint16_t index);
std::vector<SocketLink> InputLinks(const state::Registry &, state::Entity node, uint16_t socket);
// Resolve within the innermost subgraph or the source node's graph for an empty path.
ResolvedSocket ResolveSocket(const state::Registry &, NodePath path, SocketLink, bool bypass = false, const SocketEdit * = nullptr);
inline ResolvedSocket ResolveSocket(const state::Registry &r, SocketLink link, bool bypass = false, const SocketEdit *edit = nullptr) { return ResolveSocket(r, NodePath{}, link, bypass, edit); }
std::optional<uint16_t> SubgraphBypassInput(const state::Registry &, state::Entity, uint16_t output);
std::optional<NumericValue> ParameterDefault(const state::Registry &, state::Entity node, uint16_t socket);

// Require distinct non-null multi-input links unless the socket is empty.
struct NodeInputs {
    std::vector<SocketLink> Links;
};
std::vector<SocketLink> NormalizedInputs(uint16_t kind, std::vector<SocketLink>);

// The output socket carrying a node's geometry or instances, which the mesh draws when the node is displayed, or none.
constexpr std::optional<uint16_t> ResultSocket(uint16_t kind) {
    const auto sockets = KindSockets(kind);
    for (uint16_t s = InputCount[kind]; s < uint16_t(sockets.size()); ++s) {
        if (sockets[s].Types & ResultTypes) return s;
    }
    return {};
}

// DisplayPath runs from the mesh graph to the subgraph containing DisplayNode.
struct GeometryGraph {
    state::Entity DisplayNode{state::Null};
    std::optional<uint16_t> DisplayPort;
    std::vector<state::Entity> DisplayPath;
    bool operator==(const GeometryGraph &) const = default;
};

std::optional<uint16_t> ResultSocket(const state::Registry &, state::Entity);
SocketLink DisplayLink(const state::Registry &, const GeometryGraph &);
NodePath DisplayedPath(const GeometryGraph &);

struct NodeBypassed {};

// The output socket an input reads by node index in its plan, or NoNode when unlinked.
struct NodeLink {
    uint32_t FromNode{NoNode};
    uint16_t FromSocket{};
    bool operator==(const NodeLink &) const = default;
};
// SelectionUse identifies the subgraph node overriding an unlinked selection port.
struct PlanLink {
    uint32_t FromNode{NoNode};
    uint16_t FromSocket{};
    std::optional<NumericValue> Constant;
    std::optional<std::string> Text;
    uint32_t SelectionUse{NoNode};
    uint16_t SelectionPort{};
    bool operator==(const PlanLink &) const = default;
};
// Plan reuse requires unchanged position, bypass, subgraph, links, presence of port values and selections, and port texts.
struct SubgraphShape {
    state::Entity Graph, Next;
    SubgraphId SubgraphId;
    bool Bypassed;
    std::vector<std::tuple<uint16_t, SocketLink, bool, bool, std::optional<std::string>>> Ports;
    bool operator==(const SubgraphShape &) const = default;
};
// Use identifies the occurrence supplying an unlinked port's override or default.
struct PortRead {
    uint32_t Input, Use;
    uint16_t Port;
};
// Expand subgraphs immediately after their nodes and resolve inputs through ports without allocating subgraph sockets.
struct CookPlan {
    uint64_t Revision{};
    std::vector<Socket> ViewSockets; // Op output variation depends on links
    std::vector<NodeRecord> Nodes; // In authoring order
    std::vector<uint32_t> ByEntity; // Node indices by parent, then entity
    std::vector<state::Entity> Paths; // Occurrences indexed by PathFirst
    std::vector<uint32_t> PathFirst;
    std::vector<PlanLink> Inputs;
    uint32_t DisplayNode{NoNode}, ResultNode{NoNode};
    std::vector<uint32_t> Order; // Dependency order
    std::vector<uint32_t> InputFirst, SocketFirst; // Input and socket offsets with terminal totals
    std::vector<uint32_t> Consumers; // The inputs reading each socket slot
    std::vector<bool> Demanded;
    std::vector<state::Entity> Subgraphs; // Sorted transitive dependencies
    std::vector<PortRead> PortReads;
    std::vector<std::pair<uint32_t, SubgraphShape>> SubgraphNodes; // Top-level subgraph nodes and their shapes
};
// Store required frame and time readers by plan index on the mesh.
struct TimeReads {
    std::vector<uint32_t> Frame, Time;
};
// Write texture coordinates for all generators when a material reads it or another graph reads the mesh.
// Otherwise write only for generators with required downstream UV readers.
struct TexcoordWriters {
    bool All;
    std::vector<NodePath> Occurrences;
};
inline const state::Registry &Authored(const state::Registry &r, const NodeRecord &node) { return node.InBuiltinSubgraph ? BuiltinSubgraphRegistry() : r; }
// Plan with unconnected subgraph inputs and leave display and result binding to Compile.
CookPlan Plan(const state::Registry &, state::Entity graph, bool bypass = false, const SocketEdit * = nullptr);
CookPlan Compile(const state::Registry &, state::Entity graph);
// Return the plan with updated port values or none if other plan inputs changed.
std::optional<CookPlan> Revalued(const state::Registry &, const CookPlan &, std::span<const state::Entity> changed);
bool ObjectReferencesAcyclic(const state::Registry &, std::span<const state::Entity> nodes, state::Entity object, state::Entity additional_reader = state::Null, std::optional<std::pair<state::Entity, state::Entity>> binding = {});
void BindDisplay(const state::Registry &, const GeometryGraph &, CookPlan &);
// Mark transitive dependencies and count required readers per socket.
void Demand(CookPlan &, std::span<const uint32_t> nodes);
inline state::Entity TerminalSurface(const CookPlan &plan) {
    if (plan.ResultNode == NoNode) return state::Null;
    const auto &node = plan.Nodes[plan.ResultNode];
    return node.Kind == KindOf<SubdivisionSurface> && !node.InBuiltinSubgraph ? node.Entity : state::Null;
}
inline uint16_t InputsOf(const CookPlan &plan, uint32_t node) { return uint16_t(plan.InputFirst[node + 1] - plan.InputFirst[node]); }
inline std::span<const Socket> NodeSockets(const CookPlan &plan, uint32_t node) {
    return plan.ViewSockets.empty() ? KindSockets(plan.Nodes[node].Kind) : std::span{plan.ViewSockets}.subspan(plan.SocketFirst[node], plan.SocketFirst[node + 1] - plan.SocketFirst[node]);
}
inline std::span<const PlanLink> NodeLinks(const CookPlan &plan, uint32_t node) { return std::span{plan.Inputs}.subspan(plan.InputFirst[node], InputsOf(plan, node)); }
inline uint32_t SurfaceInput(const CookPlan &plan) { return TerminalSurface(plan) == state::Null ? NoNode : NodeLinks(plan, plan.ResultNode).front().FromNode; }
state::Entity TerminalSurface(const state::Registry &, state::Entity mesh);
std::optional<uint16_t> BypassInput(uint16_t kind);
state::Entity ActiveNodeOf(const state::Registry &, state::Entity graph);
// Orders the nodes by parent, entity and index, and lists each node's occurrence.
void IndexNodes(CookPlan &);
// Use NoNode for top-level lookup or a missing node and return the first match for duplicate boundary entities.
uint32_t IndexOf(const CookPlan &, uint32_t parent, state::Entity);
inline uint32_t IndexOf(const CookPlan &plan, state::Entity node) { return IndexOf(plan, NoNode, node); }
uint32_t IndexOf(const CookPlan &, std::span<const state::Entity> path);
inline std::span<const state::Entity> PathOf(const CookPlan &plan, uint32_t node) { return std::span{plan.Paths}.subspan(plan.PathFirst[node], plan.PathFirst[node + 1] - plan.PathFirst[node]); }
inline NodePath KeyOf(const CookPlan &plan, uint32_t node) { return {std::from_range, PathOf(plan, node)}; }

// Visit each (source, reader) edge twice and preserve input order among ready nodes.
// Omit cycles and their dependents.
std::vector<uint32_t> DependencyOrder(uint32_t count, auto &&edges) {
    std::vector<uint32_t> pending(count), first(count + 1u);
    edges([&](uint32_t source, uint32_t reader) { ++pending[reader]; ++first[source + 1u]; });
    for (uint32_t n = 0; n < count; ++n) first[n + 1u] += first[n];
    std::vector<uint32_t> readers(first.back());
    auto fill = first;
    edges([&](uint32_t source, uint32_t reader) { readers[fill[source]++] = reader; });
    std::vector<uint32_t> order;
    order.reserve(count);
    for (uint32_t n = 0; n < count; ++n)
        if (!pending[n]) order.push_back(n);
    for (size_t i = 0; i < order.size(); ++i)
        for (uint32_t at = first[order[i]]; at < first[order[i] + 1u]; ++at)
            if (!--pending[readers[at]]) order.push_back(readers[at]);
    return order;
}

std::vector<bool> Upstream(std::span<const uint32_t> first, auto inputs, uint32_t node, auto &&follows) {
    std::vector<bool> marked(first.empty() ? 0u : first.size() - 1u);
    if (node == NoNode) return marked;
    marked[node] = true;
    for (std::vector<uint32_t> stack{node}; !stack.empty();) {
        const auto n = stack.back();
        stack.pop_back();
        for (uint32_t i = first[n]; i < first[n + 1u]; ++i) {
            if (const auto from = inputs[i].FromNode; from != NoNode && !marked[from] && follows(from)) {
                marked[from] = true;
                stack.push_back(from);
            }
        }
    }
    return marked;
}
inline std::vector<bool> Upstream(const CookPlan &plan, uint32_t node, auto &&follows) { return Upstream(plan.InputFirst, std::span{plan.Inputs}, node, follows); }
// Include all downstream readers.
inline std::vector<bool> Downstream(const CookPlan &plan, std::vector<bool> marked) {
    for (const auto n : plan.Order) {
        for (const auto &link : NodeLinks(plan, n)) marked[n] = marked[n] || (link.FromNode != NoNode && marked[link.FromNode]);
    }
    return marked;
}

inline std::optional<uint16_t> MainSocket(uint16_t kind, SocketDirection direction) {
    const auto sockets = KindSockets(kind);
    for (uint16_t s = 0u; s < uint16_t(sockets.size()); ++s) {
        if (sockets[s].Types == TypeBit(DataType::Geometry) && sockets[s].Direction == direction) return s;
    }
    return {};
}

// Persist placements on the mesh relative to each object that draws it.
struct GraphPlacements {
    state::Entity Subgraph{state::Null}, MeshEntity{state::Null};
    std::vector<Transform> Transforms;
    std::vector<int64_t> SourceIds{};
    bool SurfacePreview{};
    bool operator==(const GraphPlacements &) const = default;
};

// Destroy the unnamed mesh when instancing stops or the graph disappears.
// It has no separate object or transform.
struct GraphOwnedMesh {
    state::Entity MeshEntity;
};

struct PublishSelection {}; // Select the operator's output for viewport edits
struct AppendedNode {}; // Added after the displayed node by an edit. Copies of the node lack it.
// The values that an open edit first overwrote in a generator's parameters, in write order.
struct StartParameters {
    struct Field {
        uint16_t Offset;
        std::vector<std::byte> Bytes;
    };
    std::vector<Field> Fields;
};

state::Entity CreateNode(state::Registry &, uint16_t kind);
// Replace the graph with one displayed, active and selected root.
void RootGraph(state::Registry &, state::Entity mesh_entity, state::Entity root, uint16_t kind);

// Faulted nodes pass through their input, as do unchanged nodes and nodes without geometry.
enum class NodeFault : uint8_t {
    Selection,
    Parameter,
    Attribute, // An attribute input is missing or has the wrong type or domain
    NeedsTriangles,
    TooLarge,
    NotClosed,
    NotCoplanar, // A region input's face edges leave the first region's plane
    Empty,
    NoMesh, // An Object Info node refers to no mesh it can read, or an Instance input is unlinked
    Unresolved, // No matching declaration for these input types
    NoValue, // An op node's output is a string, filename, shader or material
    Unavailable, // Unavailable data on the consumer domain
    Coordinates, // A filter's input field reads more than one set of texture coordinates
    Ambiguous, // Ambiguous source across multiple domains
    Unstored, // Missing attribute storage type on the consumer domain
    OutputLimit, // Too many outputs for one evaluation
    GridLimit, // Too many grids for one field
    Mismatch, // Incompatible type or varying output connected to a scalar input
    NeedsMesh,
    NeedsPoints,
    NeedsVolume, // The input has no grid of numbers with the given name
    NeedsLevelSet,
    NeedsVectors, // The input has no grid of vectors with the given name
    Domain, // Volumes have voxels, and other geometry has the other domains
    JoinedGrids, // A volume is joined with a mesh, or two volumes have grids of one name
    NotFound, // Use the default for a missing or mistyped geompropvalue attribute
    Model, // Model not installed or failed
};

// A zero hash indicates pending geometry in StoreId until step end.
// A missing record denotes empty geometry.
struct SourceState {
    store::Hash128 State{};
    uint32_t StoreId{InvalidOffset};
    bool operator==(const SourceState &) const = default;
};
// Input identifies the preceding result or is empty at the root.
// The last node uses the live record with a pending zero state.
// Outputs hashes hidden attributes or is zero for none.
// Room is set if the saved state leaves room for the elements that later nodes add.
struct NodeResult {
    NodePath Input{};
    store::Hash128 State{};
    uint32_t StoreId{InvalidOffset};
    store::Hash128 Outputs{};
    bool Room{};
    std::vector<store::Hash128> Voxels{}; // Reuse needs the volume store to hold these contents
    bool operator==(const NodeResult &) const = default;
};
// Cache topology before applying scalar offsets and key it by selection, other topology parameters and hidden outputs.
// Preserve placed vertex handles and the region normal for extrusion.
struct NodeTopology {
    store::Hash128 State{}, Selection{}, Topology{}, Outputs{};
    vec3 RegionNormal{};
    std::vector<ExtrusionSource> Extruded;
    std::vector<uint32_t> Placed;
    bool Room{}; // As in NodeResult
    bool operator==(const NodeTopology &) const = default;
};
struct NodeHandle {
    vec3 Center{}, Normal{};
    bool operator==(const NodeHandle &) const = default;
};
// Graph identifies the occurrence's mesh and Mesh the edited input.
// Omit Port for inline selections.
struct SelectionEditing {
    state::Entity Node, Graph, Mesh, Placement;
    InteractionMode PriorMode;
    Element PriorElement;
    std::optional<InlineSelection> PriorSelection;
    std::optional<uint16_t> Port;
};
// Path lists enclosing subgraph nodes in the object's mesh graph.
struct OperationHandle {
    state::Entity Node{state::Null}, Object{state::Null};
    HandleParameter Parameter{};
    NodePath Path{};
};
// Reevaluate a moving Boolean operand only when its transform relative to Mesh 1 changes.
// A null operand uses graph space.
struct OperandPlacement {
    state::Entity Operand{state::Null};
    mat4 ToFirst{1.f};
    bool operator==(const OperandPlacement &) const = default;
};
struct BooleanPlacement {
    std::vector<OperandPlacement> Operands; // One per Mesh 2 link, in link order
    bool operator==(const BooleanPlacement &) const = default;
};
// Persist results and extrusion data for chained nodes, faults and handles per occurrence and placements per Boolean.
struct NodeError {
    NodeFault Fault;
    bool operator==(const NodeError &) const = default;
};
struct PathOrder {
    using is_transparent = void;
    bool operator()(std::span<const state::Entity> a, std::span<const state::Entity> b) const { return std::ranges::lexicographical_compare(a, b); }
};
// Index nested occurrences by the path relative to this subgraph node.
template<typename T> struct Inner {
    std::map<NodePath, T, PathOrder> Values;
};
using OccurrenceStates = TypeList<NodeError, NodeResult, NodeTopology, NodeHandle, BooleanPlacement>;
template<typename T> const T *CookedOf(const auto &r, std::span<const state::Entity> path) {
    if (path.size() == 1u) return r.template try_get<const T>(path.front());
    const auto *held = r.template try_get<const Inner<T>>(path.front());
    if (!held) return nullptr;
    const auto found = held->Values.find(path.subspan(1u));
    return found != held->Values.end() ? &found->second : nullptr;
}
// A built-in subgraph's node has the first fault of the occurrences inside it.
const NodeFault *FaultAt(const state::Registry &, std::span<const state::Entity> path);
// Write changed values only as engine updates outside Apply.
template<typename T> void Keep(auto &r, std::span<const state::Entity> path, T value) {
    if (const auto *held = CookedOf<T>(r, path); held && *held == value) return;
    if (path.size() == 1u) return void(r.template emplace_or_replace<T>(path.front(), std::move(value)));
    if (!r.template all_of<Inner<T>>(path.front())) r.template emplace<Inner<T>>(path.front());
    r.template patch<Inner<T>>(path.front(), [&](auto &kept) { kept.Values.insert_or_assign(NodePath{path.begin() + 1, path.end()}, std::move(value)); });
}
template<typename... T> void Drop(auto &r, std::span<const state::Entity> path) {
    const auto drop = [&]<typename D> {
        if (!CookedOf<D>(r, path)) return;
        if (path.size() == 1u) r.template remove<D>(path.front());
        else if (r.template get<const Inner<D>>(path.front()).Values.size() == 1u) r.template remove<Inner<D>>(path.front());
        else r.template patch<Inner<D>>(path.front(), [&](auto &kept) { kept.Values.erase(kept.Values.find(path.subspan(1u))); });
    };
    (drop.template operator()<T>(), ...);
}
// Copies, so an edit of each may follow.
template<typename T> std::vector<std::pair<NodePath, T>> OccurrencesOf(const auto &r) {
    std::vector<std::pair<NodePath, T>> held;
    for (const auto node : SortedEntities(r.template view<const T>())) held.emplace_back(NodePath{node}, r.template get<const T>(node));
    for (const auto use : SortedEntities(r.template view<const Inner<T>>())) {
        for (const auto &[key, value] : r.template get<const Inner<T>>(use).Values) {
            NodePath path{use};
            path.append_range(key);
            held.emplace_back(std::move(path), value);
        }
    }
    return held;
}
struct StagedNode {}; // Preview node editable by subsequent steps

// Word ranges distinguish op literals, port constants, nested literals and field defaults.
enum class OpSlotKind : uint8_t { Literal,
                                  Constant,
                                  Copy,
                                  Read };
struct OpSlot {
    NodePath Node;
    std::string Input;
    mx::Type Type;
    OpSlotKind Kind;
    uint32_t Offset; // In words from the block's start
    bool operator==(const OpSlot &) const = default;
};
// Store op values in plan order on meshes and group literals by node on subgraphs.
struct OpValueBlock {
    Range Block;
    std::vector<OpSlot> Slots;
};
// Copy built-in literals by node and input into each occurrence's value block.
struct BuiltinSubgraphLiterals {
    std::map<std::pair<state::Entity, std::string>, std::vector<uint32_t>> Words;
};
} // namespace graph

template<> inline constexpr field::SpecTable<graph::Boolean> Specs<graph::Boolean>{
    {&graph::Boolean::Operation, {.Help = "Set operation applied to Mesh 1 and each Mesh 2 in turn. Difference subtracts every Mesh 2 from Mesh 1."}},
    {&graph::Boolean::Space, {.Help = "Object whose world transform places Mesh 1 and whose local space the result is in, or none to leave Mesh 1 in place. Each Mesh 2 is placed by the object its geometry came from."}},
};
template<> inline constexpr field::SpecTable<graph::Minkowski> Specs<graph::Minkowski>{{&graph::Minkowski::Operation, {.Help = "Sum sweeps Mesh 1 by Mesh 2, and Difference erodes Mesh 1 by it. Two regions sweep in Mesh 1's plane, with Mesh 2's plane through the origin."}}};
template<> inline constexpr field::SpecTable<graph::Unwrap> Specs<graph::Unwrap>{
    {&graph::Unwrap::Padding, {.Max = 64, .Help = "Texels between charts in an atlas of 1024 a side, so a filtered texture does not read another chart at a chart's edge"}},
    {&graph::Unwrap::Angle, {.Min = 0, .Max = 1.5, .Unit = FieldUnit::Radians, .Help = "Widest angle between a face's normal and its chart's. A wider angle makes fewer, more stretched charts."}},
};
template<> inline constexpr field::SpecTable<graph::MeshToTexture> Specs<graph::MeshToTexture>{{&graph::MeshToTexture::Seed, {.Help = "Each seed makes other textures"}}};
template<> inline constexpr field::SpecTable<graph::Skin> Specs<graph::Skin>{{&graph::Skin::Frame, {.Help = "Transform from mesh-local positions into the space of the rig's vertices"}}};
template<> inline constexpr field::SpecTable<graph::ImagesToScene> Specs<graph::ImagesToScene>{{&graph::ImagesToScene::Metres, {.Help = "Make the scene in metres from one image. Otherwise its scale is the depth model's own, or the known cameras'."}}};
template<> inline constexpr field::SpecTable<graph::ImageToSplats> Specs<graph::ImageToSplats>{{&graph::ImageToSplats::FieldOfView, {.Min = 0, .Max = 3.1, .Unit = FieldUnit::Radians, .Help = "The vertical field of view of the image's camera, or zero for the one that a photo's metadata states, or without it one estimated from the image. The wider it is, the shallower the scene."}}};
template<> inline constexpr field::SpecTable<graph::ImagesToSplats> Specs<graph::ImagesToSplats>{{&graph::ImagesToSplats::MinimumOpacity, {.Min = 0, .Max = 1, .Speed = .001f, .Help = "Leave out splats that are less opaque than this. Zero keeps every splat."}}};
template<> inline constexpr field::SpecTable<graph::MeshToParts> Specs<graph::MeshToParts>{{&graph::MeshToParts::Count, {.Min = 1, .SoftMax = 32, .Help = "Number of parts, at most one per face"}}};
template<> inline constexpr field::SpecTable<graph::MeshToQuads> Specs<graph::MeshToQuads>{{&graph::MeshToQuads::Seed, {.Help = "Each seed makes another layout"}}};
template<> inline constexpr field::SpecTable<graph::ImageToMesh> Specs<graph::ImageToMesh>{{&graph::ImageToMesh::Seed, {.Help = "Each seed makes another mesh"}}};
inline constexpr FieldSpec VoxelSizeSpec{.Min = 0, .Speed = .001f, .Unit = FieldUnit::Meters, .Help = "Width of a voxel in local space. Zero puts 64 voxels along the longest side."};
template<> inline constexpr field::SpecTable<graph::LevelSet> Specs<graph::LevelSet>{
    {&graph::LevelSet::Min, {.Speed = 0.01f, .Help = "Lower corner of the box, in local space. The surface closes at its sides."}},
    {&graph::LevelSet::Max, {.Speed = 0.01f, .Help = "Upper corner of the box, in local space"}},
    {&graph::LevelSet::VoxelSize, VoxelSizeSpec},
    {&graph::LevelSet::Level, {.Speed = 0.01f, .Help = "Value the surface is extracted at, with larger values inside"}},
};
inline constexpr FieldSpec GridNameSpec{.Help = "Name of the grid to read. Without a name, the first grid of numbers is read."};
inline constexpr FieldSpec GridThresholdSpec{.Speed = .01f, .Help = "Values above this are inside the volume. The surface of a level set is always at zero."};
template<> inline constexpr field::SpecTable<graph::VolumeBox> Specs<graph::VolumeBox>{
    {&graph::VolumeBox::Density, {.Min = 0, .Speed = .01f, .Help = "Density of the fog"}},
    {&graph::VolumeBox::Min, {.Speed = .01f, .Unit = FieldUnit::Meters, .Help = "Lower corner of the box, in local space"}},
    {&graph::VolumeBox::Max, {.Speed = .01f, .Unit = FieldUnit::Meters, .Help = "Upper corner of the box, in local space"}},
    {&graph::VolumeBox::VoxelSize, VoxelSizeSpec},
};
template<typename Node> inline constexpr field::SpecTable<Node> ToVolumeSpecs{
    {&Node::Type, {.Help = "Store fog in the grid `density`, or the distance to the surface in the grid `surface`"}},
    {&Node::VoxelSize, VoxelSizeSpec},
    {&Node::Density, {.Min = 0, .Speed = .01f, .Help = "Density of the fog, away from its edge"}},
    {&Node::Falloff, {.Min = 0, .Speed = .001f, .Unit = FieldUnit::Meters, .Help = "Distance from the surface over which the fog's density rises from zero"}},
};
template<> inline constexpr auto Specs<graph::MeshToVolume> = ToVolumeSpecs<graph::MeshToVolume>;
template<> inline constexpr auto Specs<graph::PointsToVolume> = ToVolumeSpecs<graph::PointsToVolume>;
template<> inline constexpr field::SpecTable<graph::VolumeToMesh> Specs<graph::VolumeToMesh>{
    {&graph::VolumeToMesh::Grid, GridNameSpec},
    {&graph::VolumeToMesh::Threshold, GridThresholdSpec},
};
template<> inline constexpr field::SpecTable<graph::VolumeToPoints> Specs<graph::VolumeToPoints>{
    {&graph::VolumeToPoints::Mode, {.Help = "Place points at random, or at multiples of Spacing"}},
    {&graph::VolumeToPoints::Grid, GridNameSpec},
    {&graph::VolumeToPoints::Density, {.Min = 0, .Speed = 1, .Help = "Number of random points per cubic metre where the grid's value is one. A level set has the value one inside."}},
    {&graph::VolumeToPoints::Seed, {.Help = "Each seed places other random points"}},
    {&graph::VolumeToPoints::Spacing, {.Min = 1e-4f, .Speed = .001f, .Unit = FieldUnit::Meters, .Help = "Distance between the points of a regular grid"}},
    {&graph::VolumeToPoints::Threshold, {.Speed = .01f, .Help = "A regular grid has points where the values are above this, or inside a level set"}},
    {&graph::VolumeToPoints::Radius, {.Min = 0, .Speed = .001f, .Unit = FieldUnit::Meters, .Help = "Radius of each point"}},
};
inline constexpr FieldSpec EditedGridSpec{.Help = "Name of the grid to edit. Without a name, every grid that the node takes is edited."};
template<> inline constexpr field::SpecTable<graph::ResampleVolume> Specs<graph::ResampleVolume>{
    {&graph::ResampleVolume::Grid, EditedGridSpec},
    {&graph::ResampleVolume::VoxelSize, VoxelSizeSpec},
};
template<> inline constexpr field::SpecTable<graph::SmoothVolume> Specs<graph::SmoothVolume>{
    {&graph::SmoothVolume::Grid, EditedGridSpec},
    {&graph::SmoothVolume::Radius, {.Min = 0, .Speed = .001f, .Unit = FieldUnit::Meters, .Help = "Largest distance along each axis of the voxels that are averaged. A radius below the voxel size changes nothing."}},
};
template<> inline constexpr field::SpecTable<graph::ClipVolume> Specs<graph::ClipVolume>{
    {&graph::ClipVolume::Grid, EditedGridSpec},
    {&graph::ClipVolume::Min, {.Speed = .01f, .Unit = FieldUnit::Meters, .Help = "Lower corner of the box, in local space"}},
    {&graph::ClipVolume::Max, {.Speed = .01f, .Unit = FieldUnit::Meters, .Help = "Upper corner of the box, in local space"}},
    {&graph::ClipVolume::Invert, {.Help = "Remove the part inside the box"}},
};
template<> inline constexpr field::SpecTable<graph::ActivateVoxels> Specs<graph::ActivateVoxels>{
    {&graph::ActivateVoxels::Grid, EditedGridSpec},
    {&graph::ActivateVoxels::Voxels, {.Min = 0, .Max = 256, .Help = "Largest distance along each axis from an active voxel, in voxels"}},
};
template<> inline constexpr field::SpecTable<graph::DeactivateVoxels> Specs<graph::DeactivateVoxels>{
    {&graph::DeactivateVoxels::Grid, EditedGridSpec},
    {&graph::DeactivateVoxels::Tolerance, {.Min = 0, .Speed = .001f, .Help = "Largest difference from the background value"}},
};
template<> inline constexpr field::SpecTable<graph::AdvectVolume> Specs<graph::AdvectVolume>{
    {&graph::AdvectVolume::Grid, EditedGridSpec},
    {&graph::AdvectVolume::Velocity, {.Help = "Name of the grid of vectors to move along, in metres per second. Without a name, the grid `velocity` or `vel` is read."}},
    {&graph::AdvectVolume::Time, {.Speed = .001f, .Unit = FieldUnit::Seconds, .Help = "Time to move for. A negative time moves against the velocity."}},
    {&graph::AdvectVolume::Steps, {.Min = 1, .Max = 256, .Help = "Number of equal steps in time. More steps follow curved paths more closely."}},
};
template<> inline constexpr field::SpecTable<graph::OffsetLevelSet> Specs<graph::OffsetLevelSet>{
    {&graph::OffsetLevelSet::Grid, EditedGridSpec},
    {&graph::OffsetLevelSet::Distance, {.Speed = .001f, .Unit = FieldUnit::Meters, .Help = "Distance to move the surface outward. A negative distance moves it inward."}},
};
template<> inline constexpr field::SpecTable<graph::CombineVolumes> Specs<graph::CombineVolumes>{
    {&graph::CombineVolumes::Operation, {.Help = "Set operation on two level sets, or arithmetic on the values of two grids"}},
    {&graph::CombineVolumes::Grid, {.Help = "Name of the grid of Volume 1 to replace with the result. Without a name, the first grid that the operation takes is replaced."}},
    {&graph::CombineVolumes::OtherGrid, {.Help = "Name of the grid of Volume 2 to read. Without a name, the grid with the first one's name is read, or else the first that the operation takes."}},
};
template<> inline constexpr field::SpecTable<graph::DifferentiateVolume> Specs<graph::DifferentiateVolume>{
    {&graph::DifferentiateVolume::Operation, {.Help = "Derivative to store, in units of the grid's values per metre, or per square metre for Laplacian"}},
    {&graph::DifferentiateVolume::Grid, {.Help = "Name of the grid to read. Without a name, the first grid that has this derivative is read."}},
    {&graph::DifferentiateVolume::Name, {.Help = "Name of the grid to write. Without a name, the grid is named after the operation."}},
};
template<> inline constexpr field::SpecTable<graph::SampleVolume> Specs<graph::SampleVolume>{
    {&graph::SampleVolume::Grid, {.Help = "Name of the grid to read. Without a name, the volume's first grid is read."}},
    {&graph::SampleVolume::Name, {.Help = "Name of the attribute to write. Without a name, the attribute has the grid's name."}},
    {&graph::SampleVolume::Domain, {.Help = "Element domain the values are stored on. The voxels of a volume are the Voxel domain."}},
};
template<> inline constexpr field::SpecTable<graph::StoreNamedAttribute> Specs<graph::StoreNamedAttribute>{
    {&graph::StoreNamedAttribute::Name, {.Help = "Name of the attribute to write. An existing attribute with this name is replaced."}},
    {&graph::StoreNamedAttribute::Domain, {.Help = "Element domain the value is evaluated on and stored on. A field of another domain converts to it. On the Voxel domain of a volume, the attribute is a grid."}},
};
template<> inline constexpr field::SpecTable<graph::Capture> Specs<graph::Capture>{{&graph::Capture::Domain, {.Help = "Element domain the value is evaluated on and held on. A field of another domain converts to it. Voxel is the domain of volumes."}}};
template<> inline constexpr field::SpecTable<graph::StoreSelection> Specs<graph::StoreSelection>{{&graph::StoreSelection::Name, {.Help = "Name of the Boolean attribute to write. An existing attribute with this name is replaced."}}};
template<> inline constexpr field::SpecTable<graph::Bake> Specs<graph::Bake>{
    {&graph::Bake::UvMap, {.Label = "UV map", .Help = "Name of the texture coordinates whose layout places the texels on the geometry"}},
    {&graph::Bake::Width, {.Min = 1, .Max = 16384, .Help = "Texels along U"}},
    {&graph::Bake::Height, {.Min = 1, .Max = 16384, .Help = "Texels along V"}},
    {&graph::Bake::Margin, {.Min = 0, .Max = 4096, .SoftMin = 0, .SoftMax = 64, .Help = "Distance in texels past the layout's edges over which texels extend the field from the nearest point of the nearest triangle, so filtered lookups near seams read no empty texels"}},
};
template<> inline constexpr field::SpecTable<graph::MeshToImage> Specs<graph::MeshToImage>{
    {&graph::MeshToImage::Width, {.Min = 1, .Max = 16384, .Help = "Texels across"}},
    {&graph::MeshToImage::Height, {.Min = 1, .Max = 16384, .Help = "Texels down"}},
    {&graph::MeshToImage::Fov, {.Min = .0174533f, .Max = 3.12414f, .Unit = FieldUnit::Radians, .Label = "Field of view", .Help = "Vertical view angle of the view that fits the mesh. A linked camera has its own."}},
    {&graph::MeshToImage::Rotation, {.Help = "Turns the view that fits the mesh, which otherwise looks along -Z with Y up. A linked camera has its own rotation."}},
};
template<> inline constexpr field::SpecTable<graph::SetRadius> Specs<graph::SetRadius>{{&graph::SetRadius::Radius, {.Min = 0, .Max = 100, .Speed = .001f, .Unit = FieldUnit::Meters, .Help = "Distance from the center to the surface"}}};
template<> inline constexpr field::SpecTable<graph::SetCurveTangent> Specs<graph::SetCurveTangent>{{&graph::SetCurveTangent::Tangent, {.Help = "Derivative at each selected Hermite control"}}};
template<> inline constexpr field::SpecTable<graph::SubdivideCurve> Specs<graph::SubdivideCurve>{{&graph::SubdivideCurve::Factor, {.Min = .001f, .Max = .999f, .Help = "Parameter of the split within each span"}}};
template<> inline constexpr field::SpecTable<graph::CurveToPoints> Specs<graph::CurveToPoints>{{&graph::CurveToPoints::Resolution, {.Min = 1, .Max = 256, .Help = "Intervals per span"}}};
template<> inline constexpr field::SpecTable<graph::CurveToMesh> Specs<graph::CurveToMesh>{
    {&graph::CurveToMesh::Resolution, {.Min = 1, .Max = 256, .Help = "Intervals per span"}},
    {&graph::CurveToMesh::Sides, {.Min = 3, .Max = 128, .Help = "Sides of the circular profile"}},
};
template<> inline constexpr field::SpecTable<graph::PointsToCurves> Specs<graph::PointsToCurves>{{&graph::PointsToCurves::Cyclic, {.Help = "Close the strand by connecting its last point to its first"}}};
template<> inline constexpr field::SpecTable<graph::SeparateStems> Specs<graph::SeparateStems>{{&graph::SeparateStems::File, {.Help = "Audio file to separate while no clip is linked. The outputs are empty until the model ends.", .Files = AudioFileExtensions}}};
template<> inline constexpr field::SpecTable<graph::ConvertVoice> Specs<graph::ConvertVoice>{
    {&graph::ConvertVoice::Speech, {.Help = "Audio file of the speech to convert while no clip is linked. The result keeps its timing and level, in one channel. Singing, music and other sounds do not convert well. The node's clip is empty until the model ends.", .Files = AudioFileExtensions}},
    {&graph::ConvertVoice::Voice, {.Help = "Audio file of the voice to speak in while no clip is linked. Five seconds or more of one person without music or noise work best, and all of it is used.", .Files = AudioFileExtensions}},
};
template<> inline constexpr field::SpecTable<graph::SpeechToText> Specs<graph::SpeechToText>{{&graph::SpeechToText::File, {.Help = "Audio file to transcribe while no clip is linked. The node's text is empty until the model ends.", .Files = AudioFileExtensions}}};
template<> inline constexpr field::SpecTable<graph::Tone> Specs<graph::Tone>{
    {&graph::Tone::Frequency, {.Min = 20, .Max = 20000, .Unit = FieldUnit::Hertz, .Scale = FieldScale::Logarithmic}},
    {&graph::Tone::Level, {.Min = 0, .Max = 1, .Help = "Peak of the tone, where one is the device's full scale"}},
};
template<> inline constexpr field::SpecTable<graph::Noise> Specs<graph::Noise>{{&graph::Noise::Level, {.Min = 0, .Max = 1, .Help = "Peak of the noise, where one is the device's full scale"}}};
template<> inline constexpr field::SpecTable<graph::Clip> Specs<graph::Clip>{
    {&graph::Clip::File, {.Help = "Audio file to play while no clip is linked", .Files = AudioFileExtensions}},
    {&graph::Clip::Loop, {.Help = "Repeat the clip when it ends"}},
    {&graph::Clip::Level, {.Min = 0, .Max = 4, .Help = "Gain on the clip's samples"}},
};

template<> inline constexpr field::SpecTable<graph::TextToSpeech> Specs<graph::TextToSpeech>{
    {&graph::TextToSpeech::Text, {.Help = "Words to speak. A linked audio input plays each sentence as the model finishes it."}},
    {&graph::TextToSpeech::Voice, {.Help = "Heart and Michael are American, and Emma and George British. They speak English, and a voice clip replaces them."}},
    {&graph::TextToSpeech::VoiceClip, {.Help = "Audio file of a voice to speak in while no clip is linked, with another model. It takes 3 to 10 seconds of one person, and copies the accent, manner, level and any noise. Of a longer clip it takes up to 10 seconds between two pauses. Use only the voice of someone who agreed to it.", .Files = AudioFileExtensions}},
    {&graph::TextToSpeech::ClipWords, {.Help = "The exact words of a voice clip of up to 10 seconds. Without them, or for a longer clip, the Speech to Text model writes them."}},
    {&graph::TextToSpeech::Language, {.Help = "The text's language, for a voice clip"}},
    {&graph::TextToSpeech::Seed, {.Help = "With a voice clip, each seed speaks the text another way"}},
};
template<> inline constexpr field::SpecTable<graph::TextToSoundEffect> Specs<graph::TextToSoundEffect>{
    {&graph::TextToSoundEffect::Description, {.Help = "What makes the sound, and where. The node's clip is empty until the model ends."}},
    {&graph::TextToSoundEffect::Seconds, {.Min = 1, .Max = 20, .Help = "Rounds to 1, 2, 5, 10 or 20 seconds"}},
    {&graph::TextToSoundEffect::Seed, {.Help = "Each seed makes another sound"}},
};
template<> inline constexpr field::SpecTable<graph::TextToMusic> Specs<graph::TextToMusic>{
    {&graph::TextToMusic::Description, {.Help = "Style, instruments and mood of the music. The node's clip is empty until the model ends."}},
    {&graph::TextToMusic::Seconds, {.Min = 10, .Max = 60, .Help = "Rounds to 10, 20, 30 or 60 seconds"}},
    {&graph::TextToMusic::Seed, {.Help = "Each seed makes another piece"}},
};
template<> inline constexpr field::SpecTable<graph::TextToMusicStream> Specs<graph::TextToMusicStream>{
    {&graph::TextToMusicStream::Prompt, {.Help = "Style, instruments and mood of the music, which follows a change within about a quarter of a second. The model chooses while it is empty and there is no file or clip."}},
    {&graph::TextToMusicStream::File, {.Help = "Audio file whose style the music takes, while no clip is linked", .Files = AudioFileExtensions}},
    {&graph::TextToMusicStream::FileShare, {.Min = 0, .Max = 1, .Help = "Share of the file's or clip's style when there is also a prompt"}},
    {&graph::TextToMusicStream::Drums, {.Help = "Whether the music may have drums"}},
    {&graph::TextToMusicStream::PromptGuidance, {.Min = -1, .Max = 7, .Help = "How closely the music follows the prompt and the clip's style"}},
    {&graph::TextToMusicStream::DrumGuidance, {.Min = -1, .Max = 7, .Help = "How closely the music follows Drums when it is off"}},
    {&graph::TextToMusicStream::Temperature, {.Min = 0, .Max = 3, .Help = "Higher values make the music less predictable"}},
    {&graph::TextToMusicStream::TopK, {.Min = 1, .Max = 1024, .Help = "Number of the most likely sounds the model picks each next one from"}},
    {&graph::TextToMusicStream::Seed, {.Help = "Each seed makes another performance. A change starts the music again."}},
    {&graph::TextToMusicStream::Level, {.Min = 0, .Max = 4, .Help = "Gain on the music"}},
};
template<> inline constexpr field::SpecTable<graph::TextToText> Specs<graph::TextToText>{
    {&graph::TextToText::Prompt, {.Help = "Question or instruction for the model. The node's text is empty until the model ends."}},
    {&graph::TextToText::Context, {.Help = "Text appended to the prompt"}},
    {&graph::TextToText::Seed, {.Help = "Zero for the most likely answer, and any other seed for a sampled one"}},
};
template<> inline constexpr field::SpecTable<graph::IsolateVoice> Specs<graph::IsolateVoice>{
    {&graph::IsolateVoice::HighQuality, {.Help = "Use the larger of the system's two networks, which delays the output by 93 ms rather than 56"}},
    {&graph::IsolateVoice::Mix, {.Min = 0, .Max = 1, .Help = "Share of the isolated voice in the output"}},
};
template<> inline constexpr field::SpecTable<graph::Distort> Specs<graph::Distort>{
    {&graph::Distort::Pedal, {.Help = "Pedal to emulate, each at one fixed setting"}},
    {&graph::Distort::Level, {.Min = 0, .Max = 4, .Help = "Gain on the pedal's output"}},
};
template<> inline constexpr field::SpecTable<graph::TransferTimbre> Specs<graph::TransferTimbre>{
    {&graph::TransferTimbre::Timbre, {.Help = "Timbre to play the input in, each a network trained on recordings of it. Organ Short Delay and Dawn Chorus delay the output less than the others."}},
    {&graph::TransferTimbre::Mix, {.Min = 0, .Max = 1, .Help = "Share of the timbre in the output. The input's share has the same delay."}},
    {&graph::TransferTimbre::Variation, {.Min = 0, .Max = 2, .Help = "How much of the sound is left to chance. At 0 the timbre follows the input only."}},
};
template<> inline constexpr field::SpecTable<graph::AudioOutput> Specs<graph::AudioOutput>{{&graph::AudioOutput::Level, {.Min = 0, .Max = 1, .Help = "Gain on the sum of the inputs"}}};
template<> inline constexpr field::SpecTable<graph::SetPosition> Specs<graph::SetPosition>{{&graph::SetPosition::Offset, {.Help = "Offset each selected vertex by the Position input instead of replacing its position"}}};
template<> inline constexpr field::SpecTable<graph::TransformElements> Specs<graph::TransformElements>{
    {&graph::TransformElements::Delta, {.Help = "Translation, rotation, and scale applied to the selected vertices, all by default, around Pivot"}},
    {&graph::TransformElements::Pivot, {.Help = "Center of rotation and scale in Frame space, in local units"}},
    {&graph::TransformElements::Frame, {.Help = "Transform from mesh-local positions into the space Delta applies in"}},
    {&graph::TransformElements::Mirror, {.Speed = 0.01f, .Help = "Normal of the plane through Pivot the selected vertices reflect across before Delta, in Frame space. A zero normal reflects nothing."}},
    {&graph::TransformElements::AlignHandles, {.Help = "Keep an opposite Bezier handle aligned while preserving its length"}},
};
template<> inline constexpr field::SpecTable<graph::ToSphere> Specs<graph::ToSphere>{
    {&graph::ToSphere::Factor, {.Min = 0, .Max = 1, .Speed = 0.01f}},
    {&graph::ToSphere::Center, {.Speed = 0.01f, .Help = "Sphere center in Frame space"}},
    {&graph::ToSphere::Radius, {.Min = 0, .Speed = 0.01f, .Help = "Distance from Center the vertices blend toward, in local units. Zero takes the selected vertices' mean distance."}},
    {&graph::ToSphere::Frame, {.Help = "Transform from mesh-local positions into the space the operation applies in"}},
};
template<> inline constexpr field::SpecTable<graph::PushPull> Specs<graph::PushPull>{
    {&graph::PushPull::Center, {.Speed = 0.01f, .Help = "Point the vertices move toward, in Frame space"}},
    {&graph::PushPull::Frame, {.Help = "Transform from mesh-local positions into the space the operation applies in"}},
};
template<> inline constexpr field::SpecTable<graph::Shear> Specs<graph::Shear>{
    {&graph::Shear::Angle, {.Min = -2 * std::numbers::pi_v<float>, .Max = 2 * std::numbers::pi_v<float>, .Unit = FieldUnit::Radians}},
    {&graph::Shear::Center, {.Speed = 0.01f, .Help = "Point on the shear plane, in Frame space"}},
    {&graph::Shear::Direction, {.Speed = 0.01f, .Help = "Displacement direction in Frame space"}},
    {&graph::Shear::Normal, {.Speed = 0.01f, .Help = "Shear plane normal in Frame space"}},
    {&graph::Shear::Frame, {.Help = "Transform from mesh-local positions into the space the operation applies in"}},
};
template<> inline constexpr field::SpecTable<graph::Warp> Specs<graph::Warp>{
    {&graph::Warp::Angle, {.Unit = FieldUnit::Radians}},
    {&graph::Warp::OffsetAngle, {.Unit = FieldUnit::Radians}},
    {&graph::Warp::Center, {.Speed = 0.01f, .Help = "Warp center in Frame space"}},
    {&graph::Warp::Orientation, {.Help = "Rotation of the warp plane in Frame space"}},
    {&graph::Warp::Frame, {.Help = "Transform from mesh-local positions into the space the operation applies in"}},
};
template<> inline constexpr field::SpecTable<graph::Bend> Specs<graph::Bend>{
    {&graph::Bend::Angle, {.Unit = FieldUnit::Radians}},
    {&graph::Bend::OffsetAngle, {.Unit = FieldUnit::Radians}},
    {&graph::Bend::Center, {.Speed = 0.01f, .Help = "Bend start in Frame space"}},
    {&graph::Bend::Orientation, {.Help = "Rotation of the bend plane in Frame space"}},
    {&graph::Bend::Frame, {.Help = "Transform from mesh-local positions into the space the operation applies in"}},
};
template<> inline constexpr field::SpecTable<graph::VertexSlide> Specs<graph::VertexSlide>{
    {&graph::VertexSlide::Direction, {.Speed = 0.01f, .Help = "Direction in Frame space that chooses each vertex's edge"}},
    {&graph::VertexSlide::Reference, {.Help = "Vertex the even slide measures from, or the first selected vertex"}},
    {&graph::VertexSlide::Frame, {.Help = "Transform from mesh-local positions into the space the operation applies in"}},
};
template<> inline constexpr field::SpecTable<graph::EdgeSlide> Specs<graph::EdgeSlide>{
    {&graph::EdgeSlide::Direction, {.Speed = 0.01f, .Help = "Direction in Frame space that chooses the positive side"}},
    {&graph::EdgeSlide::Reference, {.Help = "Handle of the vertex where Direction chooses the positive side, or the maximum for the first selected vertex"}},
    {&graph::EdgeSlide::Frame, {.Help = "Transform from mesh-local positions into the space the operation applies in"}},
};
template<> inline constexpr field::SpecTable<graph::Flatten> Specs<graph::Flatten>{
    {&graph::Flatten::Factor, {.Min = 0, .Max = 1}},
    {&graph::Flatten::ViewNormal, {.Speed = 0.01f, .Help = "Flattening direction of the View method, in Frame space"}},
    {&graph::Flatten::Frame, {.Help = "Transform from mesh-local positions into the space the operation applies in"}},
};
template<> inline constexpr field::SpecTable<graph::MarkSharp> Specs<graph::MarkSharp>{{&graph::MarkSharp::Sharp, {.Help = "Mark the elements sharp, or clear their marks"}}};
template<> inline constexpr field::SpecTable<graph::Knife> Specs<graph::Knife>{
    {&graph::Knife::Start, {.Speed = 1.f, .Help = "First end of the cut segment, in view pixels from the top left"}},
    {&graph::Knife::End, {.Speed = 1.f, .Help = "Second end of the cut segment, in view pixels from the top left"}},
    {&graph::Knife::Extent, {.Min = 1, .Speed = 1.f, .Help = "Width and height of the view in pixels"}},
    {&graph::Knife::ViewProjection, {.Help = "Transform from Frame space into the view's clip space"}},
    {&graph::Knife::Frame, {.Help = "Transform from mesh-local positions into the space ViewProjection projects"}},
};
template<> inline constexpr field::SpecTable<graph::Shade> Specs<graph::Shade>{
    {&graph::Shade::Mode, {.Help = "Shade every face flat, smooth with no sharp marks, or smooth with sharp marks where faces meet above Angle"}},
    {&graph::Shade::Angle, {.Min = 0, .Max = std::numbers::pi, .Unit = FieldUnit::Radians, .Help = "Largest angle between adjacent face normals that shades smooth"}},
};
template<> inline constexpr field::SpecTable<graph::InstanceOnPoints> Specs<graph::InstanceOnPoints>{
    {&graph::InstanceOnPoints::Subgraph, {.Help = "Scene subgraph that an instance at each point shows. When empty, use the Instance geometry input."}},
    {&graph::InstanceOnPoints::Scale, {.Help = "Scale of each instance while the Scale input is unlinked"}},
    {&graph::InstanceOnPoints::Rotation, {.Help = "Rotation of each instance while the Rotation input is unlinked"}},
};
template<> inline constexpr field::SpecTable<graph::ObjectInfo> Specs<graph::ObjectInfo>{{&graph::ObjectInfo::Object, {.Help = "Object whose mesh the node emits. The object this graph edits is not allowed."}}};

template<> inline constexpr field::SpecTable<graph::Extrude> Specs<graph::Extrude>{
    {&graph::Extrude::Mode, field::SpecOf<&action::mesh::Extrude::Mode>},
    {&graph::Extrude::Offset, field::SpecOf<&action::mesh::Extrude::Offset>},
    {&graph::Extrude::OffsetScale, field::SpecOf<&action::mesh::Extrude::OffsetScale>},
    {&graph::Extrude::AlongNormals, field::SpecOf<&action::mesh::Extrude::AlongNormals>},
    {&graph::Extrude::Steps, field::SpecOf<&action::mesh::Revolve::Steps>},
    {&graph::Extrude::Angle, field::SpecOf<&action::mesh::Revolve::Angle>},
    {&graph::Extrude::Axis, field::SpecOf<&action::mesh::Revolve::Axis>},
    {&graph::Extrude::Center, field::SpecOf<&action::mesh::Revolve::Center>},
};
template<> inline constexpr field::SpecTable<graph::SubdivisionSurface> Specs<graph::SubdivisionSurface>{
    {&graph::SubdivisionSurface::Levels, {.Min = 0, .Max = 7, .Label = "Viewport Levels", .Help = "Auto chooses detail within the scene budget. Zero displays the cage."}},
    {&graph::SubdivisionSurface::RenderLevels, {.Min = 0, .Max = 7, .Label = "Render Levels", .Help = "Use the viewport setting or override the final capture detail."}},
    {&graph::SubdivisionSurface::CacheRules, {.Widget = FieldWidget::Checkbox, .Label = "Use animated rules", .Help = "Read animated boundary, face-varying and triangle rules from the Geometry Cache at its current time."}},
    {&graph::SubdivisionSurface::Limit, {.Widget = FieldWidget::Checkbox, .Label = "Limit Surface", .Help = "Place refined vertices on the smooth limit surface."}},
    {&graph::SubdivisionSurface::EditCage, {.Widget = FieldWidget::Checkbox, .Label = "Edit Cage", .Help = "Insert mesh edits before subdivision while displaying the smooth surface."}},
    {&graph::SubdivisionSurface::Scheme, {.Help = "Catmull-Clark smooths polygons. Loop smooths triangles. Bilinear splits faces without smoothing."}},
    {&graph::SubdivisionSurface::Boundary, {.Help = "Drop the faces at boundary vertices, crease the boundary edges, or crease the edges and keep each corner of one face in place"}},
    {&graph::SubdivisionSurface::FaceVarying, {.Help = "Choose where texture coordinates and other corner values stay linear instead of smoothing across faces"}},
    {&graph::SubdivisionSurface::Triangles, {.Help = "Weigh the edges of triangles like those of quads, or smooth the shape of triangles"}},
};
template<> inline constexpr field::SpecTable<graph::SmoothSurface> Specs<graph::SmoothSurface>{{&graph::SmoothSurface::Cuts, {.Min = 1, .Max = 16, .Help = "Number of new vertices along each edge"}}};
template<> inline constexpr field::SpecTable<graph::Project> Specs<graph::Project>{
    {&graph::Project::Point, {.Speed = 0.01f, .Help = "Point on the plane the outline lies on, in local space"}},
    {&graph::Project::Normal, {.Speed = 0.01f, .Help = "Direction the mesh is seen along, and the plane's normal, in local space"}},
};
template<> inline constexpr field::SpecTable<graph::Bisect> Specs<graph::Bisect>{
    {&graph::Bisect::Point, field::SpecOf<&action::mesh::Bisect::Point>},
    {&graph::Bisect::Normal, field::SpecOf<&action::mesh::Bisect::Normal>},
    {&graph::Bisect::ClearInner, field::SpecOf<&action::mesh::Bisect::ClearInner>},
    {&graph::Bisect::ClearOuter, field::SpecOf<&action::mesh::Bisect::ClearOuter>},
};
